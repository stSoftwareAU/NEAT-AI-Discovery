//! One-request GPU subprocess entry point (Issue #2588).
//!
//! The supervisor owns the child before sending an explicit length-prefixed
//! request. EOF is cancellation, never authorisation.
//! Stdout is exclusively the existing native JSON response; diagnostics go
//! to stderr. The child has its own allocator, driver and cancellation state.

use std::io::{self, Read, Write};

use anyhow::{Context, Result, bail};
use neat_ai_discovery::{analyze_parallel_internal, check_gpu_available_internal};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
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
    neat_ai_discovery::observability::init_tracing();
    if supervised {
        // Separate telemetry stream from stdout's native JSON response.
        std::thread::spawn(|| loop {
            std::thread::sleep(std::time::Duration::from_millis(250));
            let bytes = neat_ai_discovery::ffi::discovery_memory_usage_bytes();
            eprintln!("DISCOVERY_GPU_ALLOCATED {bytes}");
        });
    }

    let response = match operation.as_deref() {
        Some("probe") if input.is_empty() => check_gpu_available_internal()?,
        Some("probe") => bail!("GPU probe requires empty stdin"),
        Some("analyze") => analyze_parallel_internal(&input)?,
        _ => unreachable!("validated operation"),
    };
    let mut stdout = io::stdout().lock();
    writeln!(stdout, "{response}")?;
    stdout.flush()?;
    Ok(())
}
