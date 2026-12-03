//! Process-owned GPU execution (Issue #2588).
//!
//! The evolution process never enters a GPU driver for a process lifecycle.
//! A child cannot dispatch until it is registered and receives a complete
//! request frame. Closure revokes registration and kills owned children.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use crate::analysis::gpu::admission::{LifecycleEntry, admit_with};
use crate::config::GpuMode;
use crate::ffi_types::{DiscoveryError, AnalyzeParallelOutput};

struct Process {
    lifecycle_id: u64,
    child: Mutex<Child>,
    cancelled: AtomicU8,
    allocated: AtomicU64,
}

static CHILDREN: OnceLock<Mutex<HashMap<u64, Arc<Process>>>> = OnceLock::new();
static NEXT: AtomicU64 = AtomicU64::new(1);

fn children() -> MutexGuard<'static, HashMap<u64, Arc<Process>>> {
    CHILDREN
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

impl Process {
    fn child(&self) -> MutexGuard<'_, Child> {
        self.child.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn stop(&self, reason: u8) {
        // Memory pressure and lifecycle closure take precedence over a normal
        // cancellation. The process is owned until the caller reaps it.
        self.cancelled.fetch_max(reason, Ordering::AcqRel);
        let _ = self.child().kill();
    }
}

/// Stop only children belonging to the closing lifecycle.
pub(crate) fn stop_lifecycle(id: u64) {
    for process in children().values() {
        if process.lifecycle_id == id {
            process.stop(3);
        }
    }
}

/// Preserve the host's process-wide cancellation API across isolated calls.
pub(crate) fn cancel_all(memory_pressure: bool) {
    for process in children().values() {
        process.stop(if memory_pressure { 2 } else { 1 });
    }
}

/// Sum the latest child allocator samples without blocking on a pipe.
pub(crate) fn allocated_bytes() -> u64 {
    children().values().fold(0_u64, |total, process| {
        total.saturating_add(process.allocated.load(Ordering::Relaxed))
    })
}

struct OwnedProcess {
    ticket: u64,
    process: Arc<Process>,
}

impl Drop for OwnedProcess {
    fn drop(&mut self) {
        // On every early return, including a failed write, kill and reap.
        // Never hold the registry lock while waiting for exit.
        let _ = self.process.child().kill();
        // Never wait with the child mutex held: closure must be able to
        // signal another kill even if the OS has not reaped this child.
        loop {
            match self.process.child().try_wait() {
                Ok(None) => {}
                Ok(Some(_)) | Err(_) => break,
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        children().remove(&self.ticket);
    }
}

fn closed(id: u64) -> anyhow::Error {
    DiscoveryError::GpuLifecycleClosed { lifecycle_id: id }.into()
}

fn cancellation_result(reason: u8, id: u64, operation: &str) -> Result<String> {
    if reason == 3 {
        return Err(closed(id));
    }
    if operation == "analyze" {
        let mut output = AnalyzeParallelOutput::failure(&DiscoveryError::Cancelled.into());
        output.cancelled = Some(true);
        output.memory_pressure_cancelled = (reason == 2).then_some(true);
        return Ok(serde_json::to_string(&output)?);
    }
    Err(DiscoveryError::Cancelled.into())
}

/// Execute one GPU request in a version-matched subprocess. There is no
/// fallback to in-process GPU work, even if the executable is unavailable.
pub(crate) fn run(entry: &Arc<LifecycleEntry>, operation: &str, input: &str) -> Result<String> {
    let id = entry.id();
    // The child itself evaluates the operator's GPU mode. The permit here
    // tracks the entire process lifetime, not a local driver operation.
    let _permit = admit_with(&GpuMode::Auto, Some(Arc::clone(entry)), "GPU subprocess")
        .map_err(|refusal| refusal.into_discovery_error())?;
    let executable = entry.process_executable().context("GPU process executable missing")?;
    let mut child = Command::new(executable)
        .args(["gpu-worker-supervised", env!("CARGO_PKG_VERSION"), operation])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("start Discovery GPU subprocess")?;
    let mut stdin = child.stdin.take().expect("piped child stdin");
    let mut stdout = child.stdout.take().expect("piped child stdout");
    let stderr = child.stderr.take().expect("piped child stderr");
    let ticket = NEXT.fetch_add(1, Ordering::Relaxed);
    let process = Arc::new(Process {
        lifecycle_id: id,
        child: Mutex::new(child),
        cancelled: AtomicU8::new(0),
        allocated: AtomicU64::new(0),
    });
    let owned = OwnedProcess { ticket, process: Arc::clone(&process) };
    // Closure and registration share the lifecycle lock. A child spawned
    // during closure receives no authorisation and is killed by the guard.
    entry.register_process(|| {
        children().insert(ticket, Arc::clone(&process));
    }).map_err(|refusal| refusal.into_discovery_error())?;

    let telemetry = Arc::clone(&process);
    let diagnostics = std::thread::spawn(move || {
        for line in BufReader::new(stderr).lines().map_while(std::result::Result::ok) {
            if let Some(bytes) = line.strip_prefix("DISCOVERY_GPU_ALLOCATED ")
                && let Ok(bytes) = bytes.parse::<u64>()
            {
                telemetry.allocated.store(bytes, Ordering::Relaxed);
            } else {
                eprintln!("{line}");
            }
        }
    });

    let result = (|| -> Result<String> {
        stdin.write_all(&u64::try_from(input.len())?.to_le_bytes())?;
        stdin.write_all(input.as_bytes())?;
        stdin.flush()?;
        let mut response = String::new();
        stdout.read_to_string(&mut response)?;
        let status = loop {
            if let Some(status) = process.child().try_wait()? {
                break status;
            }
            std::thread::sleep(Duration::from_millis(10));
        };
        if !status.success() {
            bail!("Discovery GPU subprocess exited with {status}");
        }
        // Reject non-JSON output rather than passing corrupted data to FFI.
        let _: serde_json::Value = serde_json::from_str(&response)?;
        Ok(response)
    })();

    // Keep stdin open until the child has returned. EOF is cancellation.
    drop(stdin);
    drop(owned);
    let reason = process.cancelled.load(Ordering::Acquire);
    let _ = diagnostics.join();
    if reason != 0 {
        return cancellation_result(reason, id, operation);
    }
    result
}
