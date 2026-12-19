//! Issue #2614: partial selection versus full sort + truncate.
//!
//! Measures `rank_input_scores`, the fan-in candidate cap, hierarchical focus
//! selection and the plain `select_top_k_by` helper against the pre-change
//! full-sort references in `tests/issue_2614_support`. A deterministic report
//! of comparator calls prints first, then the criterion timings run.
//!
//! Run with:
//! `cargo bench --bench issue_2614_partial_selection -- --warm-up-time 1 --measurement-time 3`

#![allow(clippy::cast_precision_loss)]
#![allow(clippy::cast_possible_truncation)]

#[path = "../tests/issue_2614_support/mod.rs"]
mod support;

use criterion::{BatchSize, BenchmarkId, Criterion};
use neat_ai_discovery::CreatureJson;
use neat_ai_discovery::analysis::recommendation::fan_in::{
    MAX_FAN_IN_CANDIDATES, MAX_INPUTS_PER_TARGET, cap_fan_in_candidates, rank_input_scores,
};
use neat_ai_discovery::analysis::utils::top_k::select_top_k_by;
use neat_ai_discovery::focus::{AllocationStrategy, hierarchical_focus_selection};
use std::cell::Cell;
use std::collections::HashMap;
use std::hint::black_box;

use support::{
    SplitMix64, fan_in_candidates, focus_layers, reference_cap_fan_in_candidates,
    reference_hierarchical_focus_selection, reference_rank_input_scores, scored_inputs,
};

// ---------------------------------------------------------------------------
// Shared fixtures
// ---------------------------------------------------------------------------

type Scored<'a> = Vec<(&'a str, f32, HashMap<u32, f32>)>;

fn rank_input<'a>(scores: &'a [(String, f32)]) -> Scored<'a> {
    scores
        .iter()
        .map(|(u, c)| (u.as_str(), *c, HashMap::new()))
        .collect()
}

fn empty_creature() -> CreatureJson {
    CreatureJson {
        neurons: Vec::new(),
        synapses: Vec::new(),
        input: 0,
        output: 0,
    }
}

const RANK_SIZES: [usize; 6] = [8, 16, 32, 100, 1000, 10_000];
const CAP_SIZES: [usize; 5] = [8, 31, 100, 1000, 10_000];
const FOCUS_SIZES: [usize; 4] = [8, 100, 1000, 10_000];
const TOP_K_SIZES: [usize; 5] = [8, 100, 1000, 4096, 10_000];
const FOCUS_LAYERS: usize = 4;
const NARROW: usize = 10;

fn broad(n: usize) -> usize {
    (n / 2).max(1)
}

// ---------------------------------------------------------------------------
// Deterministic report
// ---------------------------------------------------------------------------
//
// The library crate installs its own `#[global_allocator]` (a private
// `TrackingAlloc` in `src/lib.rs`), so a second counting allocator cannot be
// linked into a bench binary. The report therefore counts comparator calls
// only, which is deterministic and is the work the change removes.

fn print_row(workload: &str, size: &str, reference: u64, partial: u64) {
    println!("{workload:<22} {size:<16} {reference:>12} {partial:>12}");
}

/// Comparator calls for `sort_by` + `truncate` versus `select_top_k_by`.
fn count_calls<T: Clone>(
    items: &[T],
    k: usize,
    order: impl Fn(&T, &T) -> std::cmp::Ordering,
) -> (u64, u64) {
    let calls = Cell::new(0u64);
    let counted = |a: &T, b: &T| {
        calls.set(calls.get() + 1);
        order(a, b)
    };

    let mut full = items.to_vec();
    full.sort_by(counted);
    full.truncate(k);
    black_box(&full);
    let reference = calls.replace(0);

    black_box(select_top_k_by(items.to_vec(), k, counted));
    (reference, calls.get())
}

fn report() {
    println!("Issue #2614 report: comparator calls per single call");
    println!(
        "{:<22} {:<16} {:>12} {:>12}",
        "workload", "size", "reference", "partial"
    );

    for &n in &RANK_SIZES {
        let scores = scored_inputs(1, n, 8);
        let (r, p) = count_calls(&scores, MAX_INPUTS_PER_TARGET, |a, b| {
            b.1.abs().total_cmp(&a.1.abs()).then_with(|| a.0.cmp(&b.0))
        });
        print_row("rank_input_scores", &format!("n={n}"), r, p);
    }

    for &n in &CAP_SIZES {
        let candidates = fan_in_candidates(1, n);
        let (r, p) = count_calls(&candidates, MAX_FAN_IN_CANDIDATES, |a, b| {
            b.estimated_improvement
                .total_cmp(&a.estimated_improvement)
                .then_with(|| a.target_uuid.cmp(&b.target_uuid))
                .then_with(|| a.input_uuids.cmp(&b.input_uuids))
        });
        print_row("fan_in_candidate_cap", &format!("n={n}"), r, p);
    }

    for &n in &TOP_K_SIZES {
        let data = top_k_data(n);
        for k in [MAX_INPUTS_PER_TARGET, broad(n)] {
            let (r, p) = count_calls(&data, k, |a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            print_row("select_top_k", &format!("n={n},k={k}"), r, p);
        }
    }
    println!();
}

fn top_k_data(n: usize) -> Vec<(u32, u32)> {
    let mut rng = SplitMix64::new(7);
    (0..n).map(|i| (rng.below(16) as u32, i as u32)).collect()
}

// ---------------------------------------------------------------------------
// Criterion groups
// ---------------------------------------------------------------------------

fn bench_rank_input_scores(c: &mut Criterion) {
    let mut group = c.benchmark_group("rank_input_scores");
    for &n in &RANK_SIZES {
        let scores = scored_inputs(1, n, 8);
        group.bench_with_input(BenchmarkId::new("reference", n), &scores, |b, s| {
            b.iter_batched(
                || rank_input(s),
                |input| black_box(reference_rank_input_scores(input)),
                BatchSize::SmallInput,
            );
        });
        group.bench_with_input(BenchmarkId::new("partial", n), &scores, |b, s| {
            b.iter_batched(
                || rank_input(s),
                |input| black_box(rank_input_scores(input)),
                BatchSize::SmallInput,
            );
        });
    }
    group.finish();
}

fn bench_fan_in_candidate_cap(c: &mut Criterion) {
    let mut group = c.benchmark_group("fan_in_candidate_cap");
    for &n in &CAP_SIZES {
        let candidates = fan_in_candidates(1, n);
        group.bench_with_input(BenchmarkId::new("reference", n), &candidates, |b, cs| {
            b.iter_batched(
                || cs.clone(),
                |input| black_box(reference_cap_fan_in_candidates(input)),
                BatchSize::SmallInput,
            );
        });
        group.bench_with_input(BenchmarkId::new("partial", n), &candidates, |b, cs| {
            b.iter_batched(
                || cs.clone(),
                |input| black_box(cap_fan_in_candidates(input)),
                BatchSize::SmallInput,
            );
        });
    }
    group.finish();
}

fn bench_focus_selection(c: &mut Criterion) {
    let mut group = c.benchmark_group("focus_selection");
    let creature = empty_creature();
    for &n in &FOCUS_SIZES {
        let (layers, scores) = focus_layers(1, n, FOCUS_LAYERS);
        for (label, max_focus) in [("narrow", NARROW), ("broad", broad(n))] {
            // Inputs are only borrowed, so there is nothing to batch.
            group.bench_function(format!("reference/{label}/{n}"), |b| {
                b.iter(|| {
                    black_box(reference_hierarchical_focus_selection(
                        &creature,
                        black_box(&layers),
                        max_focus,
                        AllocationStrategy::Proportional,
                        black_box(&scores),
                    ))
                });
            });
            group.bench_function(format!("partial/{label}/{n}"), |b| {
                b.iter(|| {
                    black_box(hierarchical_focus_selection(
                        &creature,
                        black_box(&layers),
                        max_focus,
                        AllocationStrategy::Proportional,
                        black_box(&scores),
                    ))
                });
            });
        }
    }
    group.finish();
}

fn bench_select_top_k(c: &mut Criterion) {
    let mut group = c.benchmark_group("select_top_k");
    for &n in &TOP_K_SIZES {
        let data = top_k_data(n);
        for k in [MAX_INPUTS_PER_TARGET, broad(n)] {
            let id = format!("n={n},k={k}");
            group.bench_with_input(BenchmarkId::new("reference", &id), &data, |b, d| {
                b.iter_batched(
                    || d.clone(),
                    |mut v| {
                        v.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                        v.truncate(k);
                        black_box(v)
                    },
                    BatchSize::SmallInput,
                );
            });
            group.bench_with_input(BenchmarkId::new("partial", &id), &data, |b, d| {
                b.iter_batched(
                    || d.clone(),
                    |v| {
                        black_box(select_top_k_by(v, k, |a, b| {
                            b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                        }))
                    },
                    BatchSize::SmallInput,
                );
            });
        }
    }
    group.finish();
}

fn main() {
    report();
    let mut criterion = Criterion::default().configure_from_args();
    bench_rank_input_scores(&mut criterion);
    bench_fan_in_candidate_cap(&mut criterion);
    bench_focus_selection(&mut criterion);
    bench_select_top_k(&mut criterion);
    criterion.final_summary();
}
