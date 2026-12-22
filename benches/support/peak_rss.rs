//! Peak resident memory of one call, for benches (Issues #2614, #2615).
//!
//! The library installs its own `#[global_allocator]` (`src/lib.rs`), and a
//! binary may have only one, so a bench that links the crate cannot count
//! allocations. These helpers read the kernel's resident-set high-water mark
//! (`VmHWM`) instead. The figure is page-granular, so small calls may read 0,
//! and allocator reuse can hide a short-lived buffer. Non-Linux hosts print
//! `peak_extra_kib=unavailable`.
//!
//! Include with `#[path = "support/peak_rss.rs"] mod peak_rss;`.

/// Resets the kernel's peak-RSS mark (`VmHWM`) to the current RSS. Linux only;
/// elsewhere the write fails and is ignored.
fn reset_peak_rss() {
    let _ = std::fs::write("/proc/self/clear_refs", "5");
}

/// Reads a `kB` field such as `VmRSS` or `VmHWM` from `/proc/self/status`.
/// `None` when procfs is unavailable.
fn read_status_kib(field: &str) -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status
        .lines()
        .find_map(|line| line.strip_prefix(field)?.strip_prefix(':'))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

/// Runs `routine` once and prints `PEAK <label> peak_extra_kib=<kib>`: the rise
/// in `VmHWM` above the `VmRSS` read just before the call. Prints `unavailable`
/// when procfs cannot be read, so the bench still completes.
pub fn peak_run<O>(label: &str, routine: impl FnOnce() -> O) -> O {
    reset_peak_rss();
    let rss_before = read_status_kib("VmRSS");
    let out = routine();
    let extra = match (read_status_kib("VmHWM"), rss_before) {
        (Some(hwm), Some(before)) => hwm.saturating_sub(before).to_string(),
        _ => "unavailable".to_string(),
    };
    println!("PEAK {label} peak_extra_kib={extra}");
    out
}
