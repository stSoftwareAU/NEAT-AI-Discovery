//! Issue #2637: the sentinel detectors must judge an input by the output neurons'
//! errors at the same `obs_index`, because the recorder writes inputs with none.

#![allow(clippy::cast_precision_loss)] // Sample numbers are small.

mod common;

use common::{output, synapse};
use neat_ai_discovery::analysis::cache::RecordCache;
use neat_ai_discovery::analysis::detection::observation_range::detect_observation_ranges;
use neat_ai_discovery::analysis::detection::sentinel_gating::{
    detect_sentinel_gating_candidates, sentinel_gating_to_coordinated_candidates,
};
use neat_ai_discovery::record::record_discovery_data;
use neat_ai_discovery::types::DiscoverRecord;
use neat_ai_discovery::{
    CoordinatedStructuralOpJson, CreatureJson, NeuronData, RecordDiscoveryInput, TrainingRecord,
};
use serial_test::serial;

const SAMPLES: u32 = 64;

/// Half the observations at the sentinel `-1.0`, half well clear of it.
fn activation(obs: u32) -> f32 {
    if obs < 32 {
        -1.0
    } else {
        0.5 + (obs - 32) as f32 / 64.0
    }
}

fn swing(obs: u32) -> f32 {
    if obs.is_multiple_of(2) { 0.5 } else { -0.5 }
}

fn steady_at_sentinel(obs: u32) -> f32 {
    if obs < 32 { 0.1 } else { swing(obs) }
}

fn steady_elsewhere(obs: u32) -> f32 {
    if obs < 32 { swing(obs) } else { 0.1 }
}

/// A production-shaped creature: an `input` count and no listed input neurons.
fn creature(outputs: &[&str]) -> CreatureJson {
    CreatureJson {
        neurons: outputs
            .iter()
            .map(|uuid| output(uuid, "IDENTITY"))
            .collect(),
        synapses: outputs
            .iter()
            .map(|uuid| synapse("input-0", uuid, 1.0))
            .collect(),
        input: 1,
        output: outputs.len(),
    }
}

/// The input as the recorder writes it: activations, no errors.
fn input() -> (String, Vec<DiscoverRecord>) {
    input_from(activation)
}

fn input_from(f: impl Fn(u32) -> f32) -> (String, Vec<DiscoverRecord>) {
    let records = (0..SAMPLES)
        .map(|obs| {
            let a = f(obs);
            DiscoverRecord::new(obs, "input-0".to_string(), Some(a), a, Vec::new())
        })
        .collect();
    ("input-0".to_string(), records)
}

/// An output's records over `observations`, with `errors` for each of them.
fn out(
    uuid: &str,
    observations: impl IntoIterator<Item = u32>,
    errors: impl Fn(u32) -> Vec<f32>,
) -> (String, Vec<DiscoverRecord>) {
    let records = observations
        .into_iter()
        .map(|obs| DiscoverRecord::new(obs, uuid.to_string(), Some(0.0), 0.0, errors(obs)))
        .collect();
    (uuid.to_string(), records)
}

/// The sample counts each detector reports: `(ranges, gating)`.
fn detect(
    creature: &CreatureJson,
    records: &[(String, Vec<DiscoverRecord>)],
) -> (Vec<usize>, Vec<usize>) {
    let ranges = detect_observation_ranges(creature, records)
        .iter()
        .map(|r| r.sample_count)
        .collect();
    let gating = detect_sentinel_gating_candidates(creature, records)
        .iter()
        .map(|c| c.sample_count)
        .collect();
    (ranges, gating)
}

fn accepted(samples: usize) -> (Vec<usize>, Vec<usize>) {
    (vec![samples], vec![samples])
}

fn rejected() -> (Vec<usize>, Vec<usize>) {
    (Vec::new(), Vec::new())
}

#[test]
#[serial]
fn recorded_inputs_yield_a_candidate_from_each_detector() {
    let creature = creature(&["output-0"]);
    let dir = tempfile::tempdir().expect("temp dir");
    let training_data = (0..SAMPLES)
        .map(|obs| TrainingRecord {
            input: vec![activation(obs)],
            output: vec![0.0],
            neuron_data: Some(vec![NeuronData {
                neuron_uuid: "output-0".to_string(),
                activation: 0.0,
                value: Some(0.0),
                errors: vec![steady_at_sentinel(obs)],
            }]),
        })
        .collect();
    record_discovery_data(&RecordDiscoveryInput {
        creature: creature.clone(),
        training_data,
        temp_dir: dir.path().to_string_lossy().to_string(),
        binary_file_path: None,
        record_indices: None,
        timeout_seconds: None,
        task_descriptor: None,
    })
    .expect("record");

    let path = dir.path().join("discovery_data.parquet");
    let cache = RecordCache::new_adaptive(path.to_str().expect("utf-8 path")).expect("cache");
    let records = cache.load_records_for_neuron_types(&creature, &["input", "output"]);

    let (_, inputs) = records
        .iter()
        .find(|(uuid, _)| uuid == "input-0")
        .expect("input-0 recorded");
    assert!(inputs.iter().all(|r| r.errors.is_empty()));

    let ranges = detect_observation_ranges(&creature, &records);
    assert_eq!(ranges.len(), 1);
    assert_eq!(ranges[0].neuron_uuid, "input-0");
    assert_eq!(ranges[0].sentinel_values, [-1.0]);

    let gating = detect_sentinel_gating_candidates(&creature, &records);
    assert_eq!(gating.len(), 1);
    assert_eq!(gating[0].neuron_uuid, "input-0");
    assert!((gating[0].sentinel_value + 1.0).abs() < f32::EPSILON);
}

#[test]
fn rejects_a_cluster_where_the_output_error_varies_more() {
    let records = [
        input(),
        out("o", 0..SAMPLES, |obs| vec![steady_elsewhere(obs)]),
    ];
    assert_eq!(detect(&creature(&["o"]), &records), rejected());
}

#[test]
fn a_two_valued_input_has_no_sentinel() {
    let on_off = input_from(|obs| if obs < 32 { 0.0 } else { 2.0 });
    let output = out("output-0", 0..SAMPLES, |obs| vec![steady_at_sentinel(obs)]);
    assert_eq!(
        detect(&creature(&["output-0"]), &[on_off, output]),
        rejected()
    );
}

#[test]
fn matches_observations_on_obs_index_not_position() {
    let records = [
        input(),
        out("o", (0..SAMPLES).rev(), |obs| vec![steady_at_sentinel(obs)]),
    ];
    assert_eq!(detect(&creature(&["o"]), &records), accepted(64));
}

#[test]
fn leaves_out_samples_with_no_output_error() {
    let creature = creature(&["o"]);
    let over = |observations: std::ops::Range<u32>| {
        let records = [
            input(),
            out("o", observations, |obs| vec![steady_at_sentinel(obs)]),
        ];
        detect(&creature, &records)
    };
    assert_eq!(over(0..48), accepted(48));
    assert_eq!(over(23..42), rejected());
    assert_eq!(over(23..43), accepted(20));
}

#[test]
fn opposite_output_errors_do_not_cancel() {
    let records = [
        input(),
        out("a", 0..SAMPLES, |obs| vec![steady_at_sentinel(obs)]),
        out("b", 0..SAMPLES, |obs| vec![-steady_at_sentinel(obs)]),
    ];
    assert_eq!(detect(&creature(&["a", "b"]), &records), accepted(64));
}

#[test]
fn every_output_counts() {
    let records = [
        input(),
        out("a", 0..SAMPLES, |obs| vec![steady_at_sentinel(obs)]),
        out("b", 0..SAMPLES, |obs| vec![10.0 * steady_elsewhere(obs)]),
    ];
    assert_eq!(detect(&creature(&["a", "b"]), &records), rejected());
}

#[test]
fn an_output_with_no_errors_is_ignored_and_a_partial_one_limits_the_samples() {
    let creature = creature(&["a", "b"]);
    let full = || out("a", 0..SAMPLES, |obs| vec![steady_at_sentinel(obs)]);

    let silent = [input(), out("b", 0..SAMPLES, |_| Vec::new()), full()];
    assert_eq!(detect(&creature, &silent), accepted(64));

    let partial = [
        input(),
        full(),
        out("b", 0..48, |obs| vec![steady_at_sentinel(obs)]),
    ];
    assert_eq!(detect(&creature, &partial), accepted(48));
}

#[test]
fn no_output_errors_means_no_candidate() {
    let records = [input(), out("o", 0..SAMPLES, |_| Vec::new())];
    assert_eq!(detect(&creature(&["o"]), &records), rejected());
}

#[test]
fn the_gate_is_off_at_the_sentinel_and_on_across_the_useful_range() {
    let below = |obs: u32| activation(obs);
    let above = |obs: u32| {
        if obs < 32 {
            1.0
        } else {
            (obs - 32) as f32 / 64.0
        }
    };
    assert_gate(-1.0, below);
    assert_gate(1.0, above);
}

fn assert_gate(sentinel: f32, f: impl Fn(u32) -> f32 + Copy) {
    let creature = creature(&["o"]);
    let records = [
        input_from(f),
        out("o", 0..SAMPLES, |obs| vec![steady_at_sentinel(obs)]),
    ];
    let candidates = detect_sentinel_gating_candidates(&creature, &records);
    assert_eq!(candidates.len(), 1);
    assert!((candidates[0].sentinel_value - sentinel).abs() < f32::EPSILON);

    let coordinated = sentinel_gating_to_coordinated_candidates(&candidates, &creature);
    assert_eq!(coordinated.len(), 1);
    let ops = &coordinated[0].operations;
    let bias = ops
        .iter()
        .find_map(|op| match op {
            CoordinatedStructuralOpJson::AddNeuron { squash, bias, .. } => {
                assert_eq!(squash, "STEP");
                Some(*bias)
            }
            _ => None,
        })
        .expect("gate neuron");
    let weight = ops
        .iter()
        .find_map(|op| match op {
            CoordinatedStructuralOpJson::AddSynapse {
                from_neuron_uuid,
                weight,
                ..
            } if from_neuron_uuid == "input-0" => Some(*weight),
            _ => None,
        })
        .expect("input to gate synapse");

    for obs in 0..SAMPLES {
        assert_eq!(
            weight * f(obs) + bias > 0.0,
            obs >= 32,
            "sentinel {sentinel}, obs {obs}"
        );
    }
}
