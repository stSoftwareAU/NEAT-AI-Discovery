//! Issue #2616: enclosing redundant-path scan benchmark.
//!
//! Group `issue_2616_enclosing` times the whole
//! `detect_redundant_paths_with_deadline` scan as the fan-in grows.
//!
//! This bench deliberately uses only API that exists on the pre-change base so
//! the same file can be compared before and after the change with
//! `--save-baseline` / `--baseline`.
//!
//! Run with `cargo bench --bench issue_2616_redundant_path_enclosing`.
//! Timings are indicative only and are never asserted.

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use neat_ai_discovery::analysis::detection::redundant_path::detect_redundant_paths_with_deadline;
use std::hint::black_box;
use std::time::Duration;

#[path = "issue_2616_support/mod.rs"]
mod support;
use support::{Weights, paths};

const SEED: u64 = 0x2616_2616_2616_2616;

fn bench_enclosing(c: &mut Criterion) {
    let mut group = c.benchmark_group("issue_2616_enclosing");
    group
        .sample_size(20)
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(3));
    for weights in [Weights::Random, Weights::Tied] {
        for n in [65usize, 256, 1_024, 10_000, 100_000] {
            let fixture = paths(n, weights, SEED);
            group.bench_with_input(
                BenchmarkId::from_parameter(format!("{}/{n}", weights.label())),
                &fixture,
                |b, f| {
                    b.iter(|| {
                        black_box(detect_redundant_paths_with_deadline(
                            "target",
                            black_box(f),
                            1.0,
                            &None,
                        ))
                    });
                },
            );
        }
    }
    group.finish();
}

criterion_group!(benches, bench_enclosing);
criterion_main!(benches);
