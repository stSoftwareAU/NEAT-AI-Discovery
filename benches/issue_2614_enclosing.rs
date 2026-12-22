//! Issue #2614: enclosing-function benchmarks for before/after comparison.
//!
//! Times `detect_fan_in_candidates` (one target, many qualifying inputs) and
//! `compute_network_layers` + `hierarchical_focus_selection` on synthetic
//! creatures. It uses only APIs that exist both before and after the change, so
//! the same file builds against either `src/`; swap `src/` to compare.
//!
//! Before timing, each workload runs once untimed and prints a `PEAK` line: the
//! rise in the process's resident-set high-water mark during that call
//! (`benches/support/peak_rss.rs`). Allocation counts are not possible here,
//! because the library's own `#[global_allocator]` rules out a counting one.
//!
//! Run with:
//! `cargo bench --bench issue_2614_enclosing -- --warm-up-time 1 --measurement-time 3`

#![allow(clippy::cast_precision_loss)]
#![allow(clippy::cast_possible_truncation)]

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use neat_ai_discovery::analysis::recommendation::fan_in::detect_fan_in_candidates;
use neat_ai_discovery::focus::{
    AllocationStrategy, compute_network_layers, hierarchical_focus_selection,
};
use neat_ai_discovery::types::DiscoverRecord;
use neat_ai_discovery::{CreatureJson, NeuronJson, SynapseJson};
#[path = "support/peak_rss.rs"]
mod peak_rss;
use peak_rss::peak_run;
use std::collections::HashMap;
use std::hint::black_box;

const SAMPLES: u32 = 40;

/// Deterministic value in `[-1, 1)` from an index pair (integer hash).
fn noise(a: u64, b: u64) -> f32 {
    let mut z = a
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(b.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    z = (z ^ (z >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 27;
    ((z >> 40) as f32 / (1u64 << 23) as f32) - 1.0
}

fn neuron(uuid: String, neuron_type: &str) -> NeuronJson {
    NeuronJson {
        uuid,
        neuron_type: neuron_type.to_string(),
        squash: "IDENTITY".to_string(),
        bias: 0.0,
    }
}

fn record(uuid: &str, obs_index: u32, activation: f32, error: f32) -> DiscoverRecord {
    DiscoverRecord {
        obs_index,
        neuron_uuid: uuid.to_string(),
        value: Some(activation),
        activation,
        errors: vec![error],
    }
}

/// One output target plus `n` inputs whose activations track the target error
/// with a per-input amount of noise, so most qualify with distinct strengths.
fn fan_in_fixture(n: usize) -> (CreatureJson, Vec<(String, Vec<DiscoverRecord>)>) {
    let errors: Vec<f32> = (0..SAMPLES).map(|j| noise(0, u64::from(j)) * 4.0).collect();
    let mut neurons: Vec<NeuronJson> = (0..n)
        .map(|i| neuron(format!("in-{i:05}"), "input"))
        .collect();
    neurons.push(neuron("out-0".to_string(), "output"));

    let mut records = vec![(
        "out-0".to_string(),
        (0..SAMPLES)
            .zip(&errors)
            .map(|(j, &e)| record("out-0", j, 0.5, e))
            .collect(),
    )];
    for i in 0..n {
        let uuid = format!("in-{i:05}");
        let spread = 0.2 + 3.0 * (i as f32 / n as f32);
        let recs = (0..SAMPLES)
            .zip(&errors)
            .map(|(j, &e)| {
                let a = e + spread * noise(i as u64 + 1, u64::from(j));
                record(&uuid, j, a, 0.0)
            })
            .collect();
        records.push((uuid, recs));
    }
    (
        CreatureJson {
            neurons,
            synapses: Vec::new(),
            input: n,
            output: 1,
        },
        records,
    )
}

fn bench_fan_in_detection(c: &mut Criterion) {
    let mut group = c.benchmark_group("fan_in_detection");
    for &n in &[8usize, 64, 256, 1024, 4096, 10_000] {
        let (creature, records) = fan_in_fixture(n);
        peak_run(&format!("stage=fan_in_detection n={n}"), || {
            detect_fan_in_candidates(&creature, &records, &None)
        });
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| {
                black_box(detect_fan_in_candidates(
                    black_box(&creature),
                    black_box(&records),
                    &None,
                ))
            });
        });
    }
    group.finish();
}

/// Inputs, `HIDDEN_LAYERS` layers of `n / HIDDEN_LAYERS` hidden neurons (each
/// fed by two earlier neurons) and two outputs, in forward-only order.
const HIDDEN_LAYERS: usize = 5;
const INPUTS: usize = 8;

fn layered_creature(n: usize) -> (CreatureJson, HashMap<String, f32>) {
    let per_layer = (n / HIDDEN_LAYERS).max(1);
    let mut neurons: Vec<NeuronJson> = (0..INPUTS)
        .map(|i| neuron(format!("in-{i}"), "input"))
        .collect();
    let mut synapses = Vec::new();
    let mut scores = HashMap::new();
    let mut previous: Vec<String> = neurons.iter().map(|x| x.uuid.clone()).collect();

    let edge = |from: &str, to: &str| SynapseJson {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight: 0.5,
        synapse_type: None,
    };

    for layer in 0..HIDDEN_LAYERS {
        let mut current = Vec::with_capacity(per_layer);
        for i in 0..per_layer {
            let uuid = format!("h-{layer}-{i:05}");
            for k in 0..2 {
                synapses.push(edge(&previous[(i * 2 + k) % previous.len()], &uuid));
            }
            scores.insert(uuid.clone(), (noise(layer as u64, i as u64) * 4.0).round());
            neurons.push(neuron(uuid.clone(), "hidden"));
            current.push(uuid);
        }
        previous = current;
    }
    for o in 0..2 {
        let uuid = format!("out-{o}");
        for k in 0..2 {
            synapses.push(edge(&previous[(o * 2 + k) % previous.len()], &uuid));
        }
        neurons.push(neuron(uuid, "output"));
    }

    (
        CreatureJson {
            neurons,
            synapses,
            input: INPUTS,
            output: 2,
        },
        scores,
    )
}

fn bench_focus_enclosing(c: &mut Criterion) {
    let mut group = c.benchmark_group("focus_enclosing");
    for &n in &[100usize, 1000, 10_000] {
        let (creature, scores) = layered_creature(n);
        for (label, max_focus) in [("narrow", 10), ("broad", n / 2)] {
            peak_run(&format!("stage=focus_enclosing {label} n={n}"), || {
                let layers = compute_network_layers(&creature);
                hierarchical_focus_selection(
                    &creature,
                    &layers,
                    max_focus,
                    AllocationStrategy::Proportional,
                    &scores,
                )
            });
            group.bench_function(format!("{label}/{n}"), |b| {
                b.iter(|| {
                    let layers = compute_network_layers(black_box(&creature));
                    black_box(hierarchical_focus_selection(
                        &creature,
                        &layers,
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

criterion_group!(benches, bench_fan_in_detection, bench_focus_enclosing);
criterion_main!(benches);
