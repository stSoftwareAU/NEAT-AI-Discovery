//! Issue #2616: peak heap memory of the redundant-path fan-in selection.
//!
//! Reports the peak live heap bytes above a baseline, as seen by the crate's
//! own tracking allocator (the `#[global_allocator]` installed in `lib.rs`, read
//! through `discovery_memory_usage_bytes`), for three variants:
//! - `pre_change`: a verbatim copy of the pre-change selection (full stable
//!   sort).
//! - `head`: the current scan with an already-elapsed deadline, so it filters
//!   and ranks the fan-in and stops before any pair is evaluated.
//! - `enclosing`: the full current scan with no deadline (head code only).
//!
//! Run with `cargo bench --bench issue_2616_redundant_path_memory`. A second
//! table of allocator call counts is added when run under glibc's malloc
//! debug library:
//!
//! `LD_PRELOAD=libc_malloc_debug.so.0 MALLOC_TRACE=/tmp/issue_2616_mtrace.log cargo bench --bench issue_2616_redundant_path_memory`
//!
//! Method: the fixture is built first. A sampler thread spins reading the live
//! byte counter and records the maximum; the main thread reads a baseline,
//! runs the operation repeatedly, then stops the sampler. Each configuration
//! is run five times and the min / median / max of the extra peak are printed.
//!
//! Limitations:
//! - The sampler can miss a very short-lived peak, so the figures are a lower
//!   bound on the true peak.
//! - Allocation call counts come from glibc's `mtrace()` (Linux, glibc only),
//!   which logs every heap call between `mtrace()` and `muntrace()` once
//!   `libc_malloc_debug.so.0` is preloaded and `MALLOC_TRACE` names the log.
//!   Each configuration is warmed up once untraced, then traced for three
//!   runs of a single call, and the `+` (allocation), `>` (realloc) and `-`
//!   (free) lines are counted. Counts cover every allocator call on all
//!   threads in the traced window. The bench is single-threaded while tracing
//!   (no sampler thread runs then). The `head` count includes the scan's
//!   `candidates` `Vec::with_capacity(64)` allocation, made before the first
//!   deadline check. Without the preload (or off glibc) the counts are
//!   reported as not measured.
//! - The pre-change `sort_by` is the allocating stable sort in `alloc`, which
//!   needs a scratch buffer. The current `select_nth_unstable_by` and
//!   `sort_unstable_by_key` are `core::slice` methods, and `core` cannot
//!   allocate, so they work in place.
//!
//! Nothing is asserted. Command-line arguments (cargo passes `--bench`) are
//! ignored. Correctness is covered by
//! `src/analysis/detection/redundant_path_selection_tests.rs`.

use neat_ai_discovery::analysis::detection::redundant_path::detect_redundant_paths_with_deadline;
use neat_ai_discovery::ffi::discovery_memory_usage_bytes;
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::SystemTime;

#[path = "issue_2616_support/mod.rs"]
mod support;
use neat_ai_discovery::analysis::detection::redundant_path::ExistingPathContribution;
use support::{Weights, paths, pre_change_select};

const SEED: u64 = 0x2616_2616_2616_2616;
const RUNS: usize = 5;

/// Run one call of the named variant. Shared by the peak and count tables.
fn run_variant(variant: &str, fixture: &[ExistingPathContribution]) {
    match variant {
        "pre_change" => {
            drop(black_box(pre_change_select(black_box(fixture))));
        }
        "head" => {
            drop(black_box(detect_redundant_paths_with_deadline(
                "target",
                black_box(fixture),
                1.0,
                &Some(SystemTime::UNIX_EPOCH),
            )));
        }
        _ => {
            drop(black_box(detect_redundant_paths_with_deadline(
                "target",
                black_box(fixture),
                1.0,
                &None,
            )));
        }
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod alloc_trace {
    //! Allocator call counts via glibc `mtrace()`.

    unsafe extern "C" {
        fn mtrace();
        fn muntrace();
    }

    /// Allocator call counts within one traced window.
    #[derive(Clone, Copy, PartialEq, Eq)]
    pub struct Counts {
        pub allocs: u64,
        pub reallocs: u64,
        pub frees: u64,
    }

    /// Outcome of a traced run.
    pub enum Traced {
        Counts(Counts),
        /// Tracing unavailable, with the reason.
        Skipped(String),
    }

    fn parse(log: &str) -> Option<Counts> {
        let mut counts = Counts {
            allocs: 0,
            reallocs: 0,
            frees: 0,
        };
        let mut inside = false;
        let mut started = false;
        for line in log.lines() {
            let line = line.trim();
            if line.starts_with("= Start") {
                inside = true;
                started = true;
                continue;
            }
            if line.starts_with("= End") {
                inside = false;
                continue;
            }
            if !inside {
                continue;
            }
            let mut tokens = line.split_whitespace();
            if tokens.next() != Some("@") {
                continue;
            }
            match tokens.find(|t| matches!(*t, "+" | "-" | "<" | ">")) {
                Some("+") => counts.allocs += 1,
                Some(">") => counts.reallocs += 1,
                Some("-") => counts.frees += 1,
                _ => {}
            }
        }
        started.then_some(counts)
    }

    /// Warm `op` up untraced, then trace one further call and count the heap
    /// calls it makes.
    pub fn trace<F: FnMut()>(mut op: F) -> Traced {
        let Some(path) = std::env::var_os("MALLOC_TRACE") else {
            return Traced::Skipped("MALLOC_TRACE is not set".to_string());
        };
        // A log left by an earlier run must never be reported as fresh counts.
        match std::fs::remove_file(&path) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Traced::Skipped(format!("cannot remove stale trace log: {e}")),
        }
        op();
        // SAFETY: `mtrace` takes no arguments and only opens the log named by
        // `MALLOC_TRACE`. It is a no-op without the preloaded debug library.
        unsafe { mtrace() };
        op();
        // SAFETY: `muntrace` takes no arguments and closes the log opened by
        // the preceding `mtrace` call.
        unsafe { muntrace() };
        match std::fs::read_to_string(&path) {
            Ok(log) => match parse(&log) {
                Some(counts) => Traced::Counts(counts),
                None => Traced::Skipped(
                    "trace log has no `= Start` line (debug library not preloaded)".to_string(),
                ),
            },
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Traced::Skipped(
                "trace log was not written (debug library not preloaded)".to_string(),
            ),
            Err(e) => Traced::Skipped(format!("cannot read trace log: {e}")),
        }
    }
}

/// Print the allocator call count table, or one line saying why not.
fn print_counts(fixtures: &[(Weights, usize, Vec<ExistingPathContribution>)]) {
    const COMMAND: &str = "LD_PRELOAD=libc_malloc_debug.so.0 \
MALLOC_TRACE=/tmp/issue_2616_mtrace.log cargo bench --bench issue_2616_redundant_path_memory";
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        use alloc_trace::{Counts, Traced, trace};
        println!();
        println!(
            "Issue #2616 redundant-path allocator calls per call (glibc mtrace, all threads, \
             3 traced runs per row)"
        );
        println!(
            "{:<11} {:<7} {:>7} {:>9} {:>9} {:>9} {:>7}",
            "variant", "weights", "n", "allocs", "reallocs", "frees", "stable"
        );
        let mut rows = Vec::new();
        for (weights, n, fixture) in fixtures {
            for variant in ["pre_change", "head", "enclosing"] {
                let mut runs: Vec<Counts> = Vec::new();
                for _ in 0..3 {
                    match trace(|| run_variant(variant, fixture)) {
                        Traced::Counts(c) => runs.push(c),
                        Traced::Skipped(reason) => {
                            println!(
                                "Allocation counts were not measured ({reason}). Measure with: {COMMAND}"
                            );
                            return;
                        }
                    }
                }
                let first = runs[0];
                let stable = if runs.iter().all(|c| *c == first) {
                    "yes".to_string()
                } else {
                    let lo = runs.iter().map(|c| c.allocs).min().unwrap_or(0);
                    let hi = runs.iter().map(|c| c.allocs).max().unwrap_or(0);
                    format!("no {lo}-{hi}")
                };
                rows.push(format!(
                    "{:<11} {:<7} {:>7} {:>9} {:>9} {:>9} {:>7}",
                    variant,
                    weights.label(),
                    n,
                    first.allocs,
                    first.reallocs,
                    first.frees,
                    stable
                ));
            }
        }
        for row in rows {
            println!("{row}");
        }
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    {
        let _ = fixtures;
        println!(
            "Allocation counts were not measured (mtrace needs glibc). On glibc Linux measure with: {COMMAND}"
        );
    }
}

/// Measure the peak live bytes above baseline while `op` runs `repeats` times.
fn measure<F: FnMut()>(repeats: usize, mut op: F) -> u64 {
    let ready = AtomicBool::new(false);
    let start = AtomicBool::new(false);
    let stop = AtomicBool::new(false);
    let max = AtomicU64::new(0);
    let mut baseline = 0;
    std::thread::scope(|scope| {
        scope.spawn(|| {
            ready.store(true, Ordering::Release);
            while !start.load(Ordering::Acquire) {
                std::hint::spin_loop();
            }
            while !stop.load(Ordering::Acquire) {
                max.fetch_max(discovery_memory_usage_bytes(), Ordering::Relaxed);
                std::hint::spin_loop();
            }
        });
        while !ready.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
        baseline = discovery_memory_usage_bytes();
        max.store(baseline, Ordering::Relaxed);
        start.store(true, Ordering::Release);
        for _ in 0..repeats {
            op();
        }
        stop.store(true, Ordering::Release);
    });
    max.load(Ordering::Relaxed).saturating_sub(baseline)
}

fn main() {
    println!(
        "Issue #2616 redundant-path memory: peak live heap bytes above baseline \
         (crate tracking allocator, sampled by a spinning thread, lower bound), \
         {RUNS} runs per row"
    );
    println!(
        "{:<11} {:<7} {:>7} {:>7} {:>13} {:>13} {:>13}",
        "variant", "weights", "n", "repeats", "min_bytes", "median_bytes", "max_bytes"
    );
    // Initialise the lazily-created registry behind the counter before sampling.
    black_box(discovery_memory_usage_bytes());
    let mut fixtures = Vec::new();
    for weights in [Weights::Random, Weights::Tied] {
        for n in [65usize, 256, 1_024, 10_000, 100_000] {
            let fixture = paths(n, weights, SEED);
            let repeats = if n <= 1_024 { 500 } else { 50 };
            for variant in ["pre_change", "head", "enclosing"] {
                let mut peaks = [0u64; RUNS];
                for peak in &mut peaks {
                    *peak = measure(repeats, || run_variant(variant, &fixture));
                }
                peaks.sort_unstable();
                println!(
                    "{:<11} {:<7} {:>7} {:>7} {:>13} {:>13} {:>13}",
                    variant,
                    weights.label(),
                    n,
                    repeats,
                    peaks[0],
                    peaks[RUNS / 2],
                    peaks[RUNS - 1]
                );
            }
            fixtures.push((weights, n, fixture));
        }
    }
    print_counts(&fixtures);
}
