//! Issue #2634 — identical input and seed give an identical response.
//!
//! The whole response is compared, not only the candidates: a rejection count or
//! a diagnostic that moves between runs is work that was done differently.
//!
//! The last tests need no GPU. A fresh `HashMap` iterates in a fresh order, so
//! repeating a call inside one process shows what a repeated run would.

#![allow(clippy::cast_precision_loss)] // Synthetic activations from loop counters.

#[path = "common/recorded_run.rs"]
mod recorded_run;

use neat_ai_discovery::CreatureJson;
use neat_ai_discovery::analysis::candidate_clustering::{ClusterableCandidate, cluster_candidates};
use neat_ai_discovery::analysis::detection::stats::pearson_correlation_hashmaps;
use neat_ai_discovery::analysis::target_failure_tracker::reset_global_tracker;
use neat_ai_discovery::focus::compute_impacts_public;
use recorded_run::Fixture;
use serde_json::{Value, json};
use serial_test::serial;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Debug;

/// One run on `threads` threads, as a first run in a fresh process would go,
/// without the fields that are times.
fn run(fixture: &Fixture, request: &Value, threads: usize) -> Value {
    reset_global_tracker();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("thread pool");
    let mut response = pool.install(|| fixture.analyse(request.clone()));
    for (experiment, time) in [
        ("moduleRanking", "elapsedMs"),
        ("evidenceFusion", "elapsedMs"),
        ("evidenceFusion", "conversionUs"),
    ] {
        response["experiments"][experiment]
            .as_object_mut()
            .expect("the experiment's record")
            .remove(time)
            .expect("an elapsed time");
    }
    response
}

/// Each field whose value differs, by path.
fn differences(path: &str, a: &Value, b: &Value, found: &mut Vec<String>) {
    match (a, b) {
        (Value::Object(a), Value::Object(b)) if a.keys().eq(b.keys()) => {
            for (key, value) in a {
                differences(&format!("{path}.{key}"), value, &b[key], found);
            }
        }
        (Value::Array(a), Value::Array(b)) if a.len() == b.len() => {
            for (i, (a, b)) in a.iter().zip(b).enumerate() {
                differences(&format!("{path}[{i}]"), a, b, found);
            }
        }
        _ if a != b => found.push(path.to_string()),
        _ => {}
    }
}

fn assert_repeats(test: &str, outputs: usize, request: &Value) {
    let Some(fixture) = Fixture::new(test, outputs) else {
        return;
    };
    let first = run(&fixture, request, 1);
    let candidates = first["coordinatedStructuralCandidates"]
        .as_array()
        .expect("a candidate list");
    assert!(!candidates.is_empty(), "nothing to compare");
    for threads in [1, 4, 4] {
        let mut found = Vec::new();
        differences("", &first, &run(&fixture, request, threads), &mut found);
        assert!(found.is_empty(), "{threads} threads, {request}: {found:#?}");
    }
}

/// The limit cuts through candidates of equal gain, so which of them return
/// depends on their order as well.
#[test]
#[serial]
fn a_seeded_run_repeats_under_a_limit() {
    assert_repeats("a_seeded_run_repeats_under_a_limit", 1, &json!({}));
}

#[test]
#[serial]
fn a_seeded_run_repeats_with_every_candidate_returned() {
    let request = json!({"maxSynapseCandidates": 1000});
    assert_repeats(
        "a_seeded_run_repeats_with_every_candidate_returned",
        1,
        &request,
    );
}

/// NEAT-AI always sets a deadline, which orders the candidates another way.
#[test]
#[serial]
fn a_seeded_run_repeats_with_a_deadline_and_neuron_analysis() {
    let request = json!({"analysisDeadlineMs": 600_000, "includeNeuronAnalysis": true});
    assert_repeats(
        "a_seeded_run_repeats_with_a_deadline_and_neuron_analysis",
        1,
        &request,
    );
}

/// More targets than `TARGETS_PER_WAVE`, so later ones start from what earlier
/// ones learned.
#[test]
#[serial]
fn a_seeded_run_repeats_when_targets_learn_from_each_other() {
    let outputs = neat_ai_discovery::analysis::constants::TARGETS_PER_WAVE;
    let request = json!({"includeNeuronAnalysis": true});
    assert_repeats(
        "a_seeded_run_repeats_when_targets_learn_from_each_other",
        outputs,
        &request,
    );
}

const REPEATS: usize = 50;

fn assert_same_every_time<T: PartialEq + Debug>(compute: impl Fn() -> T) {
    let first = compute();
    for _ in 1..REPEATS {
        assert_eq!(first, compute());
    }
}

#[test]
fn a_correlation_does_not_depend_on_the_order_a_map_is_walked() {
    let activations = |scale: f32| -> HashMap<u32, f32> {
        (0..200)
            .map(|i: u32| {
                (
                    i,
                    (i as f32 * scale).sin() * 10.0_f32.powi(i.cast_signed() % 5),
                )
            })
            .collect()
    };
    assert_same_every_time(|| {
        pearson_correlation_hashmaps(&activations(0.37), &activations(0.41), 2).to_bits()
    });
}

#[test]
fn clusters_of_equal_gain_keep_one_order() {
    let candidates: Vec<ClusterableCandidate> = (0..20)
        .map(|i| ClusterableCandidate {
            from_neuron_uuid: format!("input-{}", i % 2),
            to_neuron_uuid: format!("h-{}", i / 2),
            expected_improvement: 0.5,
            neuron_type: "input".to_string(),
        })
        .collect();
    assert_same_every_time(|| {
        let clusters = cluster_candidates(&candidates);
        assert_eq!(clusters.len(), 10);
        clusters
            .into_iter()
            .map(|cluster| cluster.representative_to_uuid)
            .collect::<Vec<_>>()
    });
}

/// Inside a cycle an impact depends on which neuron the walk enters first.
#[test]
fn impacts_in_a_cycle_do_not_depend_on_which_thread_gets_there_first() {
    const HIDDEN: usize = 40;
    let neurons: Vec<Value> = (0..HIDDEN)
        .map(|i| json!({"uuid": format!("h-{i}"), "type": "hidden", "squash": "TANH", "bias": 0.0}))
        .chain([json!({"uuid": "output-0", "type": "output", "squash": "IDENTITY", "bias": 0.0})])
        .collect();
    let synapses: Vec<Value> = (0..HIDDEN)
        .flat_map(|i| {
            [
                (format!("h-{}", (i + 1) % HIDDEN), 0.9),
                ("output-0".to_string(), 0.01 * (i + 1) as f32),
            ]
            .map(|(to, weight)| {
                json!({"fromUUID": format!("h-{i}"), "toUUID": to, "weight": weight})
            })
        })
        .collect();
    let creature: CreatureJson = serde_json::from_value(
        json!({"input": 1, "output": 1, "neurons": neurons, "synapses": synapses}),
    )
    .expect("a creature");
    assert_same_every_time(|| -> BTreeMap<String, u32> {
        compute_impacts_public(&creature)
            .into_iter()
            .map(|(uuid, impact)| (uuid, impact.to_bits()))
            .collect()
    });
}
