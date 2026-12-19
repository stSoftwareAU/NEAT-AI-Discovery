//! Issue #2616: redundant-path fan-in selection benchmark.
//!
//! Groups:
//! - `issue_2616_selection`: the filtering and ranking step, comparing a
//!   verbatim copy of the pre-change full sort (`pre_change`) with the current
//!   partial selection (`head`). `head` is measured through the public scan
//!   with an already-elapsed deadline, so it stops before any pair is
//!   evaluated.
//! - `issue_2616_pair_evaluation`: pair evaluation alone, on exactly 64 valid
//!   paths so the fan-in cap never fires.
//!
//! Run with `cargo bench --bench issue_2616_redundant_path_selection`.
//! Timings are indicative only and are never asserted. Correctness is covered
//! by `src/analysis/detection/redundant_path_selection_tests.rs`.

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use neat_ai_discovery::analysis::detection::redundant_path::{
    ExistingPathContribution, MAX_REDUNDANT_PATH_FAN_IN, detect_redundant_paths_with_deadline,
};
use std::hint::black_box;
use std::time::{Duration, SystemTime};

#[path = "issue_2616_support/mod.rs"]
mod support;
use support::{Weights, paths};

const SEED: u64 = 0x2616_2616_2616_2616;

/// An already-elapsed deadline: the scan filters and ranks the fan-in, then
/// its first pair-loop deadline check returns before any pair is evaluated.
/// `head` therefore also times one clock read and the early return, which
/// slightly overstates its cost, so the comparison is conservative.
const ELAPSED: Option<SystemTime> = Some(SystemTime::UNIX_EPOCH);

fn pre_change_select(
    paths: &[ExistingPathContribution],
) -> (Vec<(usize, &ExistingPathContribution)>, usize) {
    let mut valid: Vec<(usize, &ExistingPathContribution)> = paths
        .iter()
        .enumerate()
        .filter(|(_, p)| p.samples.len() >= 30)
        .collect();
    let paths_skipped = valid.len().saturating_sub(MAX_REDUNDANT_PATH_FAN_IN);
    if paths_skipped > 0 {
        valid.sort_by(|(_, a), (_, b)| b.existing_weight.abs().total_cmp(&a.existing_weight.abs()));
        valid.truncate(MAX_REDUNDANT_PATH_FAN_IN);
        valid.sort_by_key(|(i, _)| *i);
    }
    (valid, paths_skipped)
}

fn bench_selection(c: &mut Criterion) {
    let mut group = c.benchmark_group("issue_2616_selection");
    group
        .sample_size(20)
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(3));
    for weights in [Weights::Random, Weights::Tied] {
        for n in [65usize, 80, 256, 1_024, 10_000, 100_000] {
            let fixture = paths(n, weights, SEED);
            let id = format!("{}/{n}", weights.label());
            group.bench_with_input(BenchmarkId::new("pre_change", &id), &fixture, |b, f| {
                b.iter(|| black_box(pre_change_select(black_box(f))));
            });
            group.bench_with_input(BenchmarkId::new("head", &id), &fixture, |b, f| {
                b.iter(|| {
                    black_box(detect_redundant_paths_with_deadline(
                        "target",
                        black_box(f),
                        1.0,
                        &ELAPSED,
                    ))
                });
            });
        }
    }
    group.finish();
}

fn bench_pair_evaluation(c: &mut Criterion) {
    let mut group = c.benchmark_group("issue_2616_pair_evaluation");
    group
        .sample_size(20)
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(3));
    for weights in [Weights::Random, Weights::Tied] {
        let fixture: Vec<ExistingPathContribution> =
            paths(MAX_REDUNDANT_PATH_FAN_IN, weights, SEED)
                .into_iter()
                .filter(|p| p.samples.len() >= 30)
                .collect();
        group.bench_function(weights.label(), |b| {
            b.iter(|| {
                black_box(detect_redundant_paths_with_deadline(
                    "target",
                    black_box(&fixture),
                    1.0,
                    &None,
                ))
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench_selection, bench_pair_evaluation);
criterion_main!(benches);
