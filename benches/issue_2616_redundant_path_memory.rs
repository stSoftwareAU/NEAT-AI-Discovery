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
//! Run with `cargo bench --bench issue_2616_redundant_path_memory`.
//!
//! Method: the fixture is built first. A sampler thread spins reading the live
//! byte counter and records the maximum; the main thread reads a baseline,
//! runs the operation repeatedly, then stops the sampler. Each configuration
//! is run five times and the min / median / max of the extra peak are printed.
//!
//! Limitations:
//! - The sampler can miss a very short-lived peak, so the figures are a lower
//!   bound on the true peak.
//! - Allocation call counts are not measured: the tracking allocator only
//!   exposes live bytes.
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
use support::{Weights, paths, pre_change_select};

const SEED: u64 = 0x2616_2616_2616_2616;
const RUNS: usize = 5;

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
    for weights in [Weights::Random, Weights::Tied] {
        for n in [65usize, 256, 1_024, 10_000, 100_000] {
            let fixture = paths(n, weights, SEED);
            let repeats = if n <= 1_024 { 500 } else { 50 };
            for variant in ["pre_change", "head", "enclosing"] {
                let mut peaks = [0u64; RUNS];
                for peak in &mut peaks {
                    *peak = match variant {
                        "pre_change" => measure(repeats, || {
                            drop(black_box(pre_change_select(black_box(&fixture))));
                        }),
                        "head" => measure(repeats, || {
                            drop(black_box(detect_redundant_paths_with_deadline(
                                "target",
                                black_box(&fixture),
                                1.0,
                                &Some(SystemTime::UNIX_EPOCH),
                            )));
                        }),
                        _ => measure(repeats, || {
                            drop(black_box(detect_redundant_paths_with_deadline(
                                "target",
                                black_box(&fixture),
                                1.0,
                                &None,
                            )));
                        }),
                    };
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
        }
    }
}
