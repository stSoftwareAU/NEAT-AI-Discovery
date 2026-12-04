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

use crate::analysis::gpu::admission::{GpuAdmissionRefusal, LifecycleEntry, admit_with};
use crate::analysis::target_failure_tracker::TargetFailureTracker;
use crate::config::GpuMode;
use crate::ffi_types::{AnalyzeParallelOutput, DiscoveryError};
use anyhow::{Context, Result, bail};

struct Process {
    lifecycle_id: u64,
    child: Mutex<Option<Child>>,
    cancelled: AtomicU8,
    allocated: AtomicU64,
    resident: AtomicU64,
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
    fn child(&self) -> MutexGuard<'_, Option<Child>> {
        self.child.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn stop(&self, reason: u8) {
        // Memory pressure and lifecycle closure take precedence over a normal
        // cancellation. The process is owned until the caller reaps it.
        self.cancelled.fetch_max(reason, Ordering::AcqRel);
        if let Some(child) = self.child().as_mut() {
            let _ = child.kill();
        }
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

/// Sum the last resident-memory samples for owned children.
pub(crate) fn resident_bytes() -> u64 {
    children().values().fold(0_u64, |total, process| {
        total.saturating_add(process.resident.load(Ordering::Relaxed))
    })
}

struct OwnedProcess {
    ticket: u64,
    process: Arc<Process>,
}

// A wait error is not evidence of exit. Keep the ownership and lifecycle
// permit until the OS confirms that the child has been reaped.
fn child_exit_confirmed(status: std::io::Result<Option<std::process::ExitStatus>>) -> bool {
    matches!(status, Ok(Some(_)))
}

impl Drop for OwnedProcess {
    fn drop(&mut self) {
        // On every early return, including a failed write, kill and reap.
        // Never hold the registry lock while waiting for exit.
        if let Some(child) = self.process.child().as_mut() {
            let _ = child.kill();
        }
        // Never wait with the child mutex held: closure must be able to
        // signal another kill even if the OS has not reaped this child.
        loop {
            let pending = {
                let mut child = self.process.child();
                child
                    .as_mut()
                    .is_some_and(|child| !child_exit_confirmed(child.try_wait()))
            };
            if !pending {
                break;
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
        // A forcibly cancelled child cannot return partial candidates. Match
        // the normal cancellation verdict instead of treating it as a driver
        // failure or counting it as a successful search with no candidates.
        output.success = true;
        output.error = None;
        output.error_kind = None;
        output.retryable = None;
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
        .map_err(GpuAdmissionRefusal::into_discovery_error)?;
    let executable = entry
        .process_executable()
        .context("GPU process executable missing")?;
    // Register before spawning so a cancellation during spawn cannot miss
    // this request. A child receives no frame until its handle is owned.
    let ticket = NEXT.fetch_add(1, Ordering::Relaxed);
    let process = Arc::new(Process {
        lifecycle_id: id,
        child: Mutex::new(None),
        cancelled: AtomicU8::new(0),
        allocated: AtomicU64::new(0),
        resident: AtomicU64::new(0),
    });
    let owned = OwnedProcess {
        ticket,
        process: Arc::clone(&process),
    };
    entry
        .register_process(|| {
            children().insert(ticket, Arc::clone(&process));
        })
        .map_err(GpuAdmissionRefusal::into_discovery_error)?;

    // Serialize passes only within this lifecycle, so two children cannot
    // overwrite each other's cooldown epochs. Closure never takes this lock;
    // queued passes are registered and can be cancelled without spawning.
    let mut tracker = (operation == "analyze").then(|| {
        entry
            .target_tracker
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    });
    let reason = process.cancelled.load(Ordering::Acquire);
    if reason != 0 {
        return cancellation_result(reason, id, operation);
    }
    let frame = match tracker.as_deref_mut() {
        Some(state) => {
            serde_json::to_string(&(input, state.get_or_insert_with(TargetFailureTracker::new)))?
        }
        None => input.to_owned(),
    };
    let mut child = Command::new(executable)
        .args([
            "gpu-worker-supervised",
            env!("CARGO_PKG_VERSION"),
            operation,
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("start Discovery GPU subprocess")?;
    let mut stdin = child.stdin.take().expect("piped child stdin");
    let mut stdout = child.stdout.take().expect("piped child stdout");
    let stderr = child.stderr.take().expect("piped child stderr");
    *process.child() = Some(child);
    let reason = process.cancelled.load(Ordering::Acquire);
    if reason != 0 {
        return cancellation_result(reason, id, operation);
    }

    let telemetry = Arc::clone(&process);
    let diagnostics = std::thread::spawn(move || {
        for line in BufReader::new(stderr)
            .lines()
            .map_while(std::result::Result::ok)
        {
            if let Some(sample) = line.strip_prefix("DISCOVERY_GPU_MEMORY ")
                && let Some((allocated, resident)) = sample.split_once(' ')
                && let Ok(allocated) = allocated.parse::<u64>()
                && let Ok(resident) = resident.parse::<u64>()
            {
                telemetry.allocated.store(allocated, Ordering::Relaxed);
                telemetry.resident.store(resident, Ordering::Relaxed);
            } else {
                eprintln!("{line}");
            }
        }
    });

    let result = (|| -> Result<String> {
        stdin.write_all(&u64::try_from(frame.len())?.to_le_bytes())?;
        stdin.write_all(frame.as_bytes())?;
        stdin.flush()?;
        let mut response = String::new();
        stdout.read_to_string(&mut response)?;
        let status = loop {
            if let Some(status) = process.child().as_mut().expect("owned child").try_wait()? {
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
    let response = result?;
    if let Some(state) = tracker.as_deref_mut() {
        let (json, updated): (String, TargetFailureTracker) = serde_json::from_str(&response)?;
        // The private transport must not alter the public FFI response.
        let _: serde_json::Value = serde_json::from_str(&json)?;
        *state = Some(updated);
        Ok(json)
    } else {
        Ok(response)
    }
}

#[cfg(test)]
mod tests {
    use super::child_exit_confirmed;

    #[test]
    fn wait_error_is_not_confirmation_of_child_exit() {
        assert!(!child_exit_confirmed(Err(std::io::Error::from(
            std::io::ErrorKind::Interrupted,
        ))));
        assert!(!child_exit_confirmed(Ok(None)));
    }
}
