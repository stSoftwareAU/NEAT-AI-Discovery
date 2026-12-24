//! Issue #2635: detectors that work on input neurons must find them on a production
//! creature, which gives only an `input` count and lists no input neurons.
//!
//! Every fixture lists no input neurons and loads its records through `RecordCache`
//! the way the module dispatch does.

#![allow(clippy::cast_precision_loss)] // Sample numbers are small.

mod common;

use std::collections::HashMap;
use std::sync::Arc;

use common::{hidden, neuron, output, synapse};
use neat_ai_discovery::analysis::cache::RecordCache;
use neat_ai_discovery::analysis::detection::helpers::MAX_NEW_NEURON_INPUTS;
use neat_ai_discovery::analysis::detection::{
    bounded_range, correlated_error, hard_sample_cluster, input_sensitivity, observation_range,
    sentinel_gating, topology_diversification,
};
use neat_ai_discovery::analysis::recommendation::{batch_successful, fan_in, multi_hop};
use neat_ai_discovery::types::{DiscoverRecord, SharedRecords};
use neat_ai_discovery::{
    CoordinatedStructuralCandidateJson, CoordinatedStructuralOpJson, CreatureJson, NeuronJson,
    SynapseJson,
};

const SAMPLES: u32 = 64;

/// Two uncorrelated ±1 patterns.
fn x0(obs: u32) -> f32 {
    if obs.is_multiple_of(2) { 1.0 } else { -1.0 }
}
fn x1(obs: u32) -> f32 {
    if (obs / 2).is_multiple_of(2) {
        1.0
    } else {
        -1.0
    }
}

fn creature(input: usize, neurons: Vec<NeuronJson>, synapses: Vec<SynapseJson>) -> CreatureJson {
    let output = neurons.iter().filter(|n| n.neuron_type == "output").count();
    CreatureJson {
        neurons,
        synapses,
        input,
        output,
    }
}

/// Records of one neuron, with `f` giving each sample's activation and errors.
fn series(uuid: &str, f: impl Fn(u32) -> (f32, Vec<f32>)) -> Vec<DiscoverRecord> {
    (0..SAMPLES)
        .map(|obs| {
            let (activation, errors) = f(obs);
            DiscoverRecord::new(obs, uuid.to_string(), Some(activation), activation, errors)
        })
        .collect()
}

/// An input as the recorder writes it: activations, no errors.
fn input(index: usize, f: impl Fn(u32) -> f32) -> Vec<DiscoverRecord> {
    series(&format!("input-{index}"), |obs| (f(obs), Vec::new()))
}

fn cache(recorded: Vec<Vec<DiscoverRecord>>) -> RecordCache {
    let by_uuid: HashMap<String, Vec<DiscoverRecord>> = recorded
        .into_iter()
        .map(|records| (records[0].neuron_uuid.clone(), records))
        .collect();
    RecordCache::with_loader(
        "test.parquet",
        Arc::new(move |_: &str, uuid: &str| Ok(by_uuid.get(uuid).cloned().unwrap_or_default())),
    )
}

fn uuids(records: &[(String, SharedRecords)]) -> Vec<&str> {
    records.iter().map(|(uuid, _)| uuid.as_str()).collect()
}

fn added_sources(candidates: &[CoordinatedStructuralCandidateJson]) -> Vec<&str> {
    candidates
        .iter()
        .flat_map(|c| &c.operations)
        .filter_map(|op| match op {
            CoordinatedStructuralOpJson::AddSynapse {
                from_neuron_uuid, ..
            } if from_neuron_uuid.starts_with("input-") => Some(from_neuron_uuid.as_str()),
            _ => None,
        })
        .collect()
}

/// One output whose error is a mix of two unconnected inputs.
fn two_input_error() -> (CreatureJson, RecordCache) {
    let creature = creature(2, vec![output("o", "IDENTITY")], vec![]);
    let cache = cache(vec![
        input(0, x0),
        input(1, x1),
        series("o", |obs| (0.0, vec![0.5 * x0(obs) + 0.4 * x1(obs)])),
    ]);
    (creature, cache)
}

/// Two outputs sharing one error, driven by every one of `width` inputs.
fn shared_error(width: usize, scale: f32) -> (CreatureJson, RecordCache) {
    let creature = creature(
        width,
        vec![output("o1", "IDENTITY"), output("o2", "IDENTITY")],
        vec![],
    );
    let hard = |obs: u32| if obs.is_multiple_of(8) { 1.0 } else { 0.1 };
    let mut recorded: Vec<_> = (0..width)
        .map(|i| input(i, move |obs| scale * hard(obs)))
        .collect();
    recorded.push(series("o1", |obs| (0.0, vec![hard(obs)])));
    recorded.push(series("o2", |obs| (0.0, vec![0.9 * hard(obs)])));
    (creature, cache(recorded))
}

/// Half the samples at the sentinel with steady errors, the rest well clear of it.
///
/// The detectors under test compare the error spread of the two halves, which the
/// output carries.
fn sentinel_input() -> (CreatureJson, RecordCache) {
    let creature = creature(
        1,
        vec![output("o", "IDENTITY")],
        vec![synapse("input-0", "o", 1.0)],
    );
    let cache = cache(vec![
        input(0, |obs| {
            if obs.is_multiple_of(2) {
                -1.0
            } else {
                0.5 + 0.5 * ((obs % 16) as f32 / 16.0)
            }
        }),
        series("o", |obs| {
            let error = if obs.is_multiple_of(2) {
                0.1
            } else {
                (obs % 16) as f32 / 16.0
            };
            (0.0, vec![error])
        }),
    ]);
    (creature, cache)
}

#[test]
fn input_uuids_lists_each_input_once() {
    let creature = creature(
        3,
        vec![
            neuron("input-1", "input", "IDENTITY"),
            neuron("named", "input", "IDENTITY"),
            output("o", "IDENTITY"),
        ],
        vec![],
    );
    assert_eq!(creature.unlisted_input_uuids(), ["input-0", "input-2"]);
    assert_eq!(
        creature.input_uuids(),
        ["input-0", "input-2", "input-1", "named"]
    );
}

#[test]
fn record_cache_loads_unlisted_inputs_only_where_inputs_are_wanted() {
    // `input-2` is declared but was never recorded, so it has nothing to load.
    let (mut creature, cache) = two_input_error();
    creature.input = 3;
    assert_eq!(
        uuids(&cache.load_records_for_all_neurons(&creature)),
        ["input-0", "input-1", "o"]
    );
    assert_eq!(
        uuids(&cache.load_records_for_neuron_types(&creature, &["output", "input"])),
        ["input-0", "input-1", "o"]
    );
    assert_eq!(
        uuids(&cache.load_records_for_neuron_types(&creature, &["output"])),
        ["o"]
    );
}

#[test]
fn fan_in_pairs_unlisted_inputs() {
    let (creature, cache) = two_input_error();
    let records = cache.load_records_for_all_neurons(&creature);
    let found = fan_in::detect_fan_in_candidates(&creature, &records, &None);
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].input_uuids, ["input-0", "input-1"]);
    assert_eq!(found[0].target_uuid, "o");
}

#[test]
fn multi_hop_uses_unlisted_inputs_as_sources() {
    let (creature, cache) = two_input_error();
    let records = cache.load_records_for_all_neurons(&creature);
    let found = multi_hop::detect_multi_hop_candidates(&creature, &records, &None);
    let paths: Vec<_> = found.iter().map(|c| c.path.clone()).collect();
    assert_eq!(paths, [["input-0", "o"], ["input-1", "o"]]);
}

#[test]
fn batch_successful_scores_unlisted_inputs() {
    let (creature, cache) = two_input_error();
    let records = cache.load_records_for_all_neurons(&creature);
    let found = batch_successful::detect_individually_successful(&creature, &records);
    let sources: Vec<_> = found.iter().map(|c| c.source_uuid.as_str()).collect();
    assert_eq!(sources, ["input-0", "input-1"]);
}

#[test]
fn correlated_error_finds_and_caps_predictive_unlisted_inputs() {
    let (creature, cache) = shared_error(MAX_NEW_NEURON_INPUTS + 5, 1.0);
    let records = cache.load_records_for_neuron_types(&creature, &["output", "input"]);
    let groups = correlated_error::detect_correlated_error_patterns(&creature, &records);
    assert_eq!(groups.len(), 1);
    assert_eq!(
        groups[0].predictive_input_uuids,
        creature.input_uuids()[..MAX_NEW_NEURON_INPUTS]
    );
}

#[test]
fn correlated_error_falls_back_to_the_first_unlisted_input() {
    let (creature, cache) = shared_error(2, 0.0);
    let records = cache.load_records_for_neuron_types(&creature, &["output", "input"]);
    let groups = correlated_error::detect_correlated_error_patterns(&creature, &records);
    let candidates =
        correlated_error::correlated_errors_to_coordinated_candidates(&groups, &creature);
    assert_eq!(added_sources(&candidates), ["input-0"]);
}

#[test]
fn hard_sample_cluster_finds_and_caps_dominant_unlisted_inputs() {
    let (creature, cache) = shared_error(MAX_NEW_NEURON_INPUTS + 5, 1.0);
    let records = cache.load_records_for_all_neurons(&creature);
    let clusters = hard_sample_cluster::detect_hard_sample_clusters(
        &creature,
        &records,
        &hard_sample_cluster::HardSampleClusterConfig::default(),
    );
    assert_eq!(clusters.len(), 1);
    assert_eq!(
        clusters[0].dominant_input_uuids,
        creature.input_uuids()[..MAX_NEW_NEURON_INPUTS]
    );
}

#[test]
fn hard_sample_cluster_falls_back_to_the_first_unlisted_input() {
    let (creature, cache) = shared_error(2, 0.0);
    let records = cache.load_records_for_all_neurons(&creature);
    let clusters = hard_sample_cluster::detect_hard_sample_clusters(
        &creature,
        &records,
        &hard_sample_cluster::HardSampleClusterConfig::default(),
    );
    let candidates =
        hard_sample_cluster::hard_sample_clusters_to_coordinated_candidates(&clusters, &creature);
    assert_eq!(added_sources(&candidates), ["input-0"]);
}

#[test]
fn input_sensitivity_flags_a_dominant_unlisted_input() {
    let creature = creature(
        1,
        vec![output("o", "IDENTITY")],
        vec![synapse("input-0", "o", 4.0)],
    );
    let cache = cache(vec![
        input(0, x0),
        series("o", |obs| (0.0, vec![0.5 * x0(obs)])),
    ]);
    let records = cache.load_records_for_neuron_types(&creature, &["input", "output"]);
    let found = input_sensitivity::detect_dominant_inputs(
        &creature,
        &records,
        &input_sensitivity::InputSensitivityConfig::default(),
    );
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].input_neuron_uuid, "input-0");
}

#[test]
fn input_sensitivity_flags_a_threshold_effect_from_an_unlisted_input() {
    let creature = creature(
        1,
        vec![hidden("h", "TANH"), output("o", "IDENTITY")],
        vec![synapse("input-0", "h", 20.0), synapse("h", "o", 1.0)],
    );
    let ramp = |obs: u32| obs as f32 / SAMPLES as f32 - 0.5;
    let hidden_records = (0..SAMPLES)
        .map(|obs| {
            let value = ramp(obs);
            DiscoverRecord::new(obs, "h".to_string(), Some(value), value.tanh(), vec![])
        })
        .collect();
    let cache = cache(vec![
        input(0, ramp),
        hidden_records,
        series("o", |_| (0.0, vec![0.1])),
    ]);
    let records = cache.load_records_for_all_neurons(&creature);
    let found = input_sensitivity::detect_threshold_effects(
        &creature,
        &records,
        &input_sensitivity::InputSensitivityConfig::default(),
    );
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].input_neuron_uuid, "input-0");
}

#[test]
fn sentinel_gating_examines_unlisted_inputs() {
    let (creature, cache) = sentinel_input();
    let records = cache.load_records_for_neuron_types(&creature, &["input", "output"]);
    let found = sentinel_gating::detect_sentinel_gating_candidates(&creature, &records);
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].neuron_uuid, "input-0");
}

#[test]
fn observation_range_examines_unlisted_inputs() {
    let (creature, cache) = sentinel_input();
    let records = cache.load_records_for_neuron_types(&creature, &["input", "output"]);
    let found = observation_range::detect_observation_ranges(&creature, &records);
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].neuron_uuid, "input-0");
}

#[test]
fn bounded_range_examines_unlisted_inputs() {
    let (creature, cache) = sentinel_input();
    let records = cache.load_records_for_neuron_types(&creature, &["input", "hidden"]);
    let found = bounded_range::detect_bounded_range_neurons(&creature, &records);
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].neuron_uuid, "input-0");
}

#[test]
fn topology_diversification_sees_paths_from_unlisted_inputs() {
    // `direct` hangs straight off the input; `deep` already has a hidden neuron between.
    let creature = creature(
        2,
        vec![
            hidden("h", "TANH"),
            output("direct", "IDENTITY"),
            output("deep", "IDENTITY"),
        ],
        vec![
            synapse("input-0", "direct", 1.0),
            synapse("input-1", "h", 1.0),
            synapse("input-1", "deep", 1.0),
            synapse("h", "deep", 1.0),
        ],
    );
    let cache = cache(vec![
        input(0, x0),
        input(1, x1),
        series("h", |_| (0.0, vec![0.1])),
        series("direct", |_| (0.0, vec![0.5])),
        series("deep", |_| (0.0, vec![0.5])),
    ]);
    let records = cache.load_records_for_all_neurons(&creature);
    let found =
        topology_diversification::detect_topology_diversification_candidates(&creature, &records);
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].output_neuron_uuid, "direct");
    assert_eq!(found[0].source_input_uuid, "input-0");
}
