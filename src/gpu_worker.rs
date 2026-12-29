//! The program that runs one GPU request in a process of its own (Issue #2588).
//!
//! `src/bin/neat_ai_discovery.rs` is that program for this crate. NEAT-AI's Rust
//! library links this crate and ships its own (stSoftwareAU/NEAT-AI#4471), so
//! the work is here and not in the program.
//!
//! The supervisor owns the child before sending an explicit length-prefixed
//! request. EOF is cancellation, never authorisation.
//! Stdout is exclusively the existing native JSON response; diagnostics go
//! to stderr. The child has its own allocator, driver and cancellation state.

use std::io::{self, Read, Write};

use anyhow::{Context, Result, bail};

use crate::analysis::target_failure_tracker::{TargetFailureTracker, global_tracker};
use crate::ffi_internal::{analyze_parallel_internal, check_gpu_available_internal};

// On Linux, use the current resident set. On macOS, the OS high-water mark
// is a conservative fallback. Allocator usage is the cross-platform floor.
fn resident_bytes(allocated: u64) -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(status) = std::fs::read_to_string("/proc/self/status")
            && let Some(line) = status.lines().find(|line| line.starts_with("VmRSS:"))
            && let Some(kib) = line.split_whitespace().nth(1)
            && let Ok(kib) = kib.parse::<u64>()
        {
            return allocated.max(kib.saturating_mul(1024));
        }
    }
    #[cfg(target_os = "macos")]
    {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
        // SAFETY: getrusage writes a valid rusage to the supplied writable pointer
        // on success. No fields are read on failure.
        if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } == 0 {
            // SAFETY: getrusage returned success and initialised the structure.
            let usage = unsafe { usage.assume_init() };
            if let Ok(bytes) = u64::try_from(usage.ru_maxrss) {
                return allocated.max(bytes);
            }
        }
    }
    allocated
}

/// Runs one GPU request, as the program that a process-owned lifecycle starts.
///
/// `args` are the program's arguments without its own name. The version that
/// they must name is this crate's, whichever program calls this, so a host that
/// links this crate can ship a worker that always matches it.
///
/// The request comes from stdin and the answer goes to stdout. The process
/// belongs to that request: it exits when stdin closes, so a program calls this
/// last and does nothing else.
///
/// # Errors
///
/// Fails on arguments that name another version or an unknown operation, on an
/// incomplete request, and when the answer cannot be written.
pub fn run(mut args: impl ExactSizeIterator<Item = String>) -> Result<()> {
    let command = args.next();
    let version = env!("CARGO_PKG_VERSION");
    if command.as_deref() == Some("--version") && args.len() == 0 {
        writeln!(io::stdout().lock(), "neat_ai_discovery {version}")?;
        return Ok(());
    }

    let supervised = command.as_deref() == Some("gpu-worker-supervised");
    if command.as_deref() != Some("gpu-worker") && !supervised {
        bail!("expected gpu-worker <library-version> <probe|analyze>");
    }
    if args.next().as_deref() != Some(version) {
        bail!("Discovery GPU worker version does not match its supervisor");
    }
    let operation = args.next();
    if args.len() != 0 || !matches!(operation.as_deref(), Some("probe" | "analyze")) {
        bail!("expected exactly one GPU operation: probe or analyze");
    }

    // A complete frame is required even for the empty probe request.
    // Keep the pipe open afterwards so loss of the supervisor terminates
    // the child even while a driver call is wedged.
    let mut stdin = io::stdin();
    let mut length = [0_u8; 8];
    stdin
        .read_exact(&mut length)
        .context("read GPU worker request length")?;
    let length = u64::from_le_bytes(length);
    let mut input = String::new();
    let received = stdin
        .by_ref()
        .take(length)
        .read_to_string(&mut input)
        .context("read GPU worker request")?;
    if received as u64 != length {
        bail!("incomplete GPU worker request");
    }
    std::thread::spawn(move || {
        let mut signal = [0_u8; 1];
        let _ = stdin.read(&mut signal);
        std::process::exit(1);
    });
    crate::observability::init_tracing();
    if supervised {
        // Separate telemetry stream from stdout's native JSON response.
        std::thread::spawn(|| {
            loop {
                std::thread::sleep(std::time::Duration::from_millis(250));
                let bytes = crate::ffi::discovery_memory_usage_bytes();
                eprintln!("DISCOVERY_GPU_MEMORY {bytes} {}", resident_bytes(bytes));
            }
        });
    }

    let response = match operation.as_deref() {
        Some("probe") if input.is_empty() => check_gpu_available_internal()?,
        Some("probe") => bail!("GPU probe requires empty stdin"),
        Some("analyze") if supervised => {
            // The host owns this lifecycle's last completed pass state. Restore
            // it before the real orchestrator advances the epoch, and return
            // the updated state only with a completed response.
            let (request, tracker): (String, TargetFailureTracker) = serde_json::from_str(&input)?;
            *global_tracker()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = tracker;
            let response = analyze_parallel_internal(&request)?;
            let tracker = global_tracker()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            serde_json::to_string(&(response, &*tracker))?
        }
        Some("analyze") => analyze_parallel_internal(&input)?,
        _ => unreachable!("validated operation"),
    };
    let mut stdout = io::stdout().lock();
    writeln!(stdout, "{response}")?;
    stdout.flush()?;
    Ok(())
}
