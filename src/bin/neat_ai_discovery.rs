//! One-request GPU subprocess entry point (Issue #2588).
//!
//! The supervisor sends input over stdin and closes the pipe only after it
//! owns the child. No driver work occurs before EOF or version verification.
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

    if command.as_deref() != Some("gpu-worker") {
        bail!("expected gpu-worker <library-version> <probe|analyze>");
    }
    if args.next().as_deref() != Some(version) {
        bail!("Discovery GPU worker version does not match its supervisor");
    }
    let operation = args.next();
    if args.len() != 0 || !matches!(operation.as_deref(), Some("probe" | "analyze")) {
        bail!("expected exactly one GPU operation: probe or analyze");
    }

    // The parent owns the process before it releases this request. Reading
    // through EOF also prevents partially written JSON from reaching native
    // analysis. The existing native entry point owns JSON validation.
    let mut input = String::new();
    io::stdin()
        .read_to_string(&mut input)
        .context("read GPU worker request")?;
    neat_ai_discovery::observability::init_tracing();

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
