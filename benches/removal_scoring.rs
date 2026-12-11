//! Issue #2596: the cost of the loss-aware scorer per existing synapse
//! (removal scoring = `compute_synapse_improvement_and_count` with the weight
//! negated), at several recorded-sample counts.
//!
//! Run with `cargo bench --bench removal_scoring`. The numbers feed
//! `docs/analysis/removal-ablation-ranking-2593.md`.

#![allow(clippy::cast_precision_loss)] // Benchmark sample generation uses small integer counts.

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use neat_ai_discovery::analysis::samples::HelpfulSample;
use neat_ai_discovery::analysis::synapse::compute_synapse_improvement_and_count;
use std::hint::black_box;

/// Deterministic synthetic samples: a sine-shaped activation series against
/// a residual with a fixed sign pattern, covering all three sign branches of
/// the scorer's inner loop.
fn create_test_samples(count: usize) -> Vec<HelpfulSample> {
    (0..count)
        .map(|i| {
            let phase = i as f32 / count as f32 * std::f32::consts::PI * 4.0;
            let activation = phase.sin();
            let avg_error = match i % 3 {
                0 => 0.5 * phase.cos(),
                1 => -0.3 * phase.cos(),
                _ => 0.0,
            };
            HelpfulSample {
                activation,
                avg_error,
                target_value: Some(avg_error),
                target_activation: Some(activation),
            }
        })
        .collect()
}

fn removal_scoring(c: &mut Criterion) {
    let mut group = c.benchmark_group("removal_scoring_per_synapse");
    for &sample_count in &[100usize, 1_000, 10_000, 100_000] {
        let samples = create_test_samples(sample_count);
        let baseline_error_sq: f32 = samples.iter().map(|s| s.avg_error * s.avg_error).sum();
        let weight = 0.7f32;
        group.bench_with_input(
            BenchmarkId::new("value_domain", sample_count),
            &sample_count,
            |b, _| {
                b.iter(|| {
                    black_box(compute_synapse_improvement_and_count(
                        black_box(&samples),
                        -weight,
                        baseline_error_sq,
                        None,
                    ))
                });
            },
        );
        // ACTIVATION-domain path (TANH target simulation), the other branch
        // the removal scorer exercises on saturating targets.
        group.bench_with_input(
            BenchmarkId::new("tanh_activation_domain", sample_count),
            &sample_count,
            |b, _| {
                b.iter(|| {
                    black_box(compute_synapse_improvement_and_count(
                        black_box(&samples),
                        -weight,
                        baseline_error_sq,
                        Some("TANH"),
                    ))
                });
            },
        );
    }
    group.finish();
}

criterion_group!(benches, removal_scoring);
criterion_main!(benches);
