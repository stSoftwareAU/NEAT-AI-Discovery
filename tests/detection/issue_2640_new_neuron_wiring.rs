//! Issue #2640: converters that add a hidden neuron wire it in (exact operations),
//! and the bounded range detector ignores a source with no useful spread.

#![allow(clippy::cast_precision_loss)] // Small index values in synthetic fixtures

use neat_ai_discovery::analysis::detection::bimodal_neuron::{
    BimodalNeuronCandidate, bimodal_neurons_to_coordinated_candidates,
};
use neat_ai_discovery::analysis::detection::bounded_range::{
    BoundedRangeCandidate, bounded_range_to_coordinated_candidates, detect_bounded_range_neurons,
};
use neat_ai_discovery::analysis::detection::input_sensitivity::{
    ThresholdEffectCandidate, threshold_effects_to_coordinated_candidates,
};
use neat_ai_discovery::analysis::detection::sentinel_gating::{
    SentinelGatingCandidate, sentinel_gating_to_coordinated_candidates,
};
use neat_ai_discovery::types::DiscoverRecord;
use neat_ai_discovery::{
    CoordinatedStructuralCandidateJson, CoordinatedStructuralOpJson, CreatureJson, NeuronJson,
    SynapseJson,
};
use serde_json::{Value, json};

fn hidden(uuid: &str) -> NeuronJson {
    NeuronJson {
        uuid: uuid.to_string(),
        neuron_type: "hidden".to_string(),
        squash: "TANH".to_string(),
        bias: 0.0,
    }
}

fn output(uuid: &str) -> NeuronJson {
    NeuronJson {
        uuid: uuid.to_string(),
        neuron_type: "output".to_string(),
        squash: "IDENTITY".to_string(),
        bias: 0.0,
    }
}

fn syn(from: &str, to: &str, weight: f32) -> SynapseJson {
    SynapseJson {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: None,
    }
}

/// Forward-only creature; `input` inputs are unlisted (`input-0`, `input-1`, ...).
fn build_creature(
    neurons: Vec<NeuronJson>,
    synapses: Vec<SynapseJson>,
    input: usize,
) -> CreatureJson {
    let outputs = neurons.iter().filter(|n| n.neuron_type == "output").count();
    CreatureJson {
        neurons,
        synapses,
        input,
        output: outputs,
    }
}

fn ops(candidate: &CoordinatedStructuralCandidateJson) -> Value {
    serde_json::to_value(&candidate.operations).expect("operations serialise")
}

/// The operations from index `from` onwards, as a JSON array.
fn ops_from(candidate: &CoordinatedStructuralCandidateJson, from: usize) -> Value {
    Value::Array(ops(candidate).as_array().expect("operations are an array")[from..].to_vec())
}

fn gate_hint(candidate: &CoordinatedStructuralCandidateJson) -> Option<&str> {
    match &candidate.operations[0] {
        CoordinatedStructuralOpJson::AddNeuron {
            insert_before_neuron_uuid,
            ..
        } => insert_before_neuron_uuid.as_deref(),
        other => panic!("first op must add the neuron, got {other:?}"),
    }
}

/// The gate's bias (op 0) and the input -> gate weight (op 1) of a bounded range candidate.
fn gate_weight_and_bias(candidate: &CoordinatedStructuralCandidateJson) -> (f32, f32) {
    let bias = match &candidate.operations[0] {
        CoordinatedStructuralOpJson::AddNeuron { bias, .. } => *bias,
        other => panic!("first op must add the gate, got {other:?}"),
    };
    let weight = match &candidate.operations[1] {
        CoordinatedStructuralOpJson::AddSynapse { weight, .. } => *weight,
        other => panic!("second op must feed the gate, got {other:?}"),
    };
    (weight, bias)
}

fn relu(x: f32) -> f32 {
    x.max(0.0)
}

fn bounded(boundary_value: f32, useful_min: f32, useful_max: f32) -> BoundedRangeCandidate {
    BoundedRangeCandidate {
        neuron_uuid: "input-0".to_string(),
        boundary_value,
        boundary_fraction: 0.4,
        useful_range_min: useful_min,
        useful_range_max: useful_max,
        sample_count: 100,
        detection_confidence: 0.85,
        estimated_improvement: 0.01,
    }
}

/// `input-0` feeds `out-0` (listed first) and `h1` (listed after `h1` in `neurons`).
fn bounded_creature() -> CreatureJson {
    build_creature(
        vec![hidden("h1"), output("out-0")],
        vec![syn("input-0", "out-0", -0.25), syn("input-0", "h1", 0.5)],
        1,
    )
}

#[test]
fn bounded_range_gate_is_placed_before_hidden_target_and_wired_to_each_target() {
    let out =
        bounded_range_to_coordinated_candidates(&[bounded(-1.0, 0.0, 0.5)], &bounded_creature());
    assert_eq!(out.len(), 1);
    assert_eq!(
        ops(&out[0]),
        json!([
            {
                "type": "addNeuron",
                "neuronUuid": "gate-bounded-input-0",
                "neuronType": "hidden",
                "squash": "RELU",
                "bias": -0.25,
                "insertBeforeNeuronUuid": "h1"
            },
            {"type": "addSynapse", "fromNeuronUuid": "input-0", "toNeuronUuid": "gate-bounded-input-0", "weight": 1.0},
            {"type": "addSynapse", "fromNeuronUuid": "gate-bounded-input-0", "toNeuronUuid": "out-0", "weight": -0.25},
            {"type": "addSynapse", "fromNeuronUuid": "gate-bounded-input-0", "toNeuronUuid": "h1", "weight": 0.5}
        ])
    );
}

#[test]
fn bounded_range_sentinel_above_range_reads_the_source_inverted() {
    // Sentinel +1 above the useful range [0, 0.5]: centre 0.25, so the gate reads -input.
    let out =
        bounded_range_to_coordinated_candidates(&[bounded(1.0, 0.0, 0.5)], &bounded_creature());
    assert_eq!(out.len(), 1);
    let (w_in, bias) = gate_weight_and_bias(&out[0]);
    assert_eq!(w_in, -1.0, "gate must read the source inverted");
    assert_eq!(
        relu(1.0 * w_in + bias),
        0.0,
        "sentinel must be gated to zero"
    );
    assert!(
        relu(0.0 * w_in + bias) > 0.0,
        "a useful value must pass the gate"
    );
    // Outgoing weights are inverted too, so each target sees the source's original sign.
    assert_eq!(
        ops_from(&out[0], 2),
        json!([
            {"type": "addSynapse", "fromNeuronUuid": "gate-bounded-input-0", "toNeuronUuid": "out-0", "weight": 0.25},
            {"type": "addSynapse", "fromNeuronUuid": "gate-bounded-input-0", "toNeuronUuid": "h1", "weight": -0.5}
        ])
    );
}

#[test]
fn bounded_range_sentinel_below_range_reads_the_source_directly() {
    // Sentinel -1 below the useful range [0.5, 1.0]: centre 0.75, so the gate reads +input.
    let out =
        bounded_range_to_coordinated_candidates(&[bounded(-1.0, 0.5, 1.0)], &bounded_creature());
    assert_eq!(out.len(), 1);
    let (w_in, bias) = gate_weight_and_bias(&out[0]);
    assert_eq!(w_in, 1.0, "gate must read the source directly");
    assert_eq!(relu(-w_in + bias), 0.0, "sentinel must be gated to zero");
    assert!(
        relu(1.0 * w_in + bias) > 0.0,
        "the top useful value must pass the gate"
    );
}

#[test]
fn bounded_range_source_feeding_nothing_yields_no_candidate() {
    let bare = build_creature(vec![hidden("h1"), output("out-0")], vec![], 1);
    assert!(
        bounded_range_to_coordinated_candidates(&[bounded(-1.0, 0.0, 0.5)], &bare).is_empty(),
        "a source with no downstream synapse must not get a gate"
    );

    let connected = build_creature(
        vec![hidden("h1"), output("out-0")],
        vec![syn("input-0", "h1", 0.5)],
        1,
    );
    assert_eq!(
        bounded_range_to_coordinated_candidates(&[bounded(-1.0, 0.0, 0.5)], &connected).len(),
        1,
        "control: the same source with one downstream synapse gets a gate"
    );
}

fn observed(value: impl Fn(u32) -> f32) -> Vec<(String, Vec<DiscoverRecord>)> {
    let records = (0..40_u32)
        .map(|i| DiscoverRecord::new(i, "input-0".to_string(), None, value(i), vec![0.1]))
        .collect();
    vec![("input-0".to_string(), records)]
}

#[test]
fn bounded_range_detector_ignores_a_two_valued_source() {
    let net = build_creature(vec![hidden("h1")], vec![syn("input-0", "h1", 0.5)], 1);

    // Alternating 0 and 2: the useful range is the single value 2.
    let two_valued = observed(|i| if i % 2 == 0 { 0.0 } else { 2.0 });
    assert!(
        detect_bounded_range_neurons(&net, &two_valued).is_empty(),
        "a single repeated useful value must not be detected"
    );

    // Same sentinel, but the useful values spread over 1.5..2.0.
    let spread = observed(|i| {
        if i % 2 == 0 {
            0.0
        } else {
            1.5 + 0.5 * ((i / 2) % 11) as f32 / 10.0
        }
    });
    let found = detect_bounded_range_neurons(&net, &spread);
    assert_eq!(found.len(), 1, "a spread useful range must be detected");
    assert_eq!(found[0].neuron_uuid, "input-0");
}

#[test]
fn sentinel_gate_feeding_a_hidden_neuron_is_inserted_before_it() {
    let net = build_creature(
        vec![hidden("h1"), output("out-0")],
        vec![syn("input-0", "out-0", -0.25), syn("input-0", "h1", 0.5)],
        1,
    );
    let candidate = SentinelGatingCandidate {
        neuron_uuid: "input-0".to_string(),
        sentinel_value: -1.0,
        sentinel_fraction: 0.4,
        useful_range_min: 0.0,
        useful_range_max: 0.5,
        sample_count: 100,
        estimated_improvement: 0.01,
    };
    let out = sentinel_gating_to_coordinated_candidates(&[candidate], &net);
    assert_eq!(out.len(), 1);
    assert_eq!(gate_hint(&out[0]), Some("h1"));
    assert_eq!(
        ops_from(&out[0], 2),
        json!([
            {"type": "addSynapse", "fromNeuronUuid": "gate-sentinel-input-0", "toNeuronUuid": "out-0", "weight": -0.25},
            {"type": "addSynapse", "fromNeuronUuid": "gate-sentinel-input-0", "toNeuronUuid": "h1", "weight": 0.5}
        ])
    );
}

fn threshold() -> ThresholdEffectCandidate {
    ThresholdEffectCandidate {
        input_neuron_uuid: "input-0".to_string(),
        intermediate_neuron_uuid: Some("steep".to_string()),
        target_neuron_uuid: "out-0".to_string(),
        gradient_magnitude: 20.0,
        threshold_proximity: 0.9,
        recommended_action: "addNeuron".to_string(),
        sample_count: 50,
        estimated_improvement: 0.1,
    }
}

#[test]
fn threshold_effect_dampening_neuron_sits_in_series_before_the_steep_neuron() {
    let net = build_creature(
        vec![hidden("steep"), output("out-0")],
        vec![syn("input-0", "steep", 0.5), syn("steep", "out-0", 1.0)],
        1,
    );
    let out = threshold_effects_to_coordinated_candidates(&[threshold()], &net);
    assert_eq!(out.len(), 1);
    assert_eq!(
        ops(&out[0]),
        json!([
            {
                "type": "addNeuron",
                "neuronUuid": "dampening-input-0-out-0",
                "neuronType": "hidden",
                "squash": "IDENTITY",
                "bias": 0.0,
                "insertBeforeNeuronUuid": "steep"
            },
            {"type": "addSynapse", "fromNeuronUuid": "input-0", "toNeuronUuid": "dampening-input-0-out-0", "weight": 0.5},
            {"type": "addSynapse", "fromNeuronUuid": "dampening-input-0-out-0", "toNeuronUuid": "steep", "weight": 0.3f32},
            {"type": "removeSynapse", "fromNeuronUuid": "input-0", "toNeuronUuid": "steep"}
        ])
    );

    // Control: without an input -> steep synapse there is nothing to put in series.
    let no_input_synapse = build_creature(
        vec![hidden("steep"), output("out-0")],
        vec![syn("steep", "out-0", 1.0)],
        1,
    );
    assert!(
        threshold_effects_to_coordinated_candidates(&[threshold()], &no_input_synapse).is_empty(),
        "no input -> steep synapse must yield no candidate"
    );
}

fn bimodal() -> BimodalNeuronCandidate {
    BimodalNeuronCandidate {
        neuron_uuid: "h1".to_string(),
        current_squash: "TANH".to_string(),
        current_bias: 0.0,
        bimodality_score: 6.0,
        lower_mode_mean: -1.5,
        upper_mode_mean: 1.5,
        lower_mode_count: 50,
        upper_mode_count: 50,
        sample_count: 100,
        estimated_improvement: 0.05,
    }
}

fn bimodal_inputs() -> Vec<SynapseJson> {
    vec![syn("input-0", "h1", 0.5), syn("input-1", "h1", -0.25)]
}

fn bimodal_outputs() -> Vec<SynapseJson> {
    vec![syn("h1", "out-0", 1.0), syn("h1", "out-1", -0.5)]
}

fn bimodal_neurons() -> Vec<NeuronJson> {
    vec![hidden("h1"), output("out-0"), output("out-1")]
}

#[test]
fn bimodal_split_reads_the_original_inputs_and_feeds_its_targets_at_half_weight() {
    let mut synapses = bimodal_inputs();
    synapses.extend(bimodal_outputs());
    let net = build_creature(bimodal_neurons(), synapses, 2);
    let out = bimodal_neurons_to_coordinated_candidates(&[bimodal()], &net);
    assert_eq!(out.len(), 1);
    assert_eq!(
        ops(&out[0]),
        json!([
            {
                "type": "addNeuron",
                "neuronUuid": "h1-split-lower",
                "neuronType": "hidden",
                "squash": "TANH",
                "bias": -1.5,
                "insertBeforeNeuronUuid": "h1"
            },
            {"type": "addSynapse", "fromNeuronUuid": "input-0", "toNeuronUuid": "h1-split-lower", "weight": 0.5},
            {"type": "addSynapse", "fromNeuronUuid": "input-1", "toNeuronUuid": "h1-split-lower", "weight": -0.25},
            {"type": "addSynapse", "fromNeuronUuid": "h1-split-lower", "toNeuronUuid": "out-0", "weight": 0.5},
            {"type": "addSynapse", "fromNeuronUuid": "h1-split-lower", "toNeuronUuid": "out-1", "weight": -0.25}
        ])
    );
}

#[test]
fn bimodal_split_needs_both_an_incoming_and_an_outgoing_synapse() {
    let no_incoming = build_creature(bimodal_neurons(), bimodal_outputs(), 2);
    assert!(
        bimodal_neurons_to_coordinated_candidates(&[bimodal()], &no_incoming).is_empty(),
        "no incoming synapse must yield no candidate"
    );

    let no_outgoing = build_creature(bimodal_neurons(), bimodal_inputs(), 2);
    assert!(
        bimodal_neurons_to_coordinated_candidates(&[bimodal()], &no_outgoing).is_empty(),
        "no outgoing synapse must yield no candidate"
    );

    let mut both = bimodal_inputs();
    both.extend(bimodal_outputs());
    let control = build_creature(bimodal_neurons(), both, 2);
    assert_eq!(
        bimodal_neurons_to_coordinated_candidates(&[bimodal()], &control).len(),
        1,
        "control: with both sides the split is proposed"
    );
}

#[test]
fn bimodal_split_keeps_only_the_fifteen_strongest_inputs() {
    let mut synapses: Vec<SynapseJson> = (0..20_u32)
        .map(|i| syn(&format!("input-{i}"), "h1", 0.1 * (i as f32 + 1.0)))
        .collect();
    synapses.extend(bimodal_outputs());
    let net = build_creature(
        vec![hidden("h1"), output("out-0"), output("out-1")],
        synapses,
        20,
    );

    let out = bimodal_neurons_to_coordinated_candidates(&[bimodal()], &net);
    assert_eq!(out.len(), 1);
    let mut sources: Vec<String> = out[0]
        .operations
        .iter()
        .filter_map(|op| match op {
            CoordinatedStructuralOpJson::AddSynapse {
                from_neuron_uuid,
                to_neuron_uuid,
                ..
            } if to_neuron_uuid == "h1-split-lower" => Some(from_neuron_uuid.clone()),
            _ => None,
        })
        .collect();
    sources.sort();
    let mut expected: Vec<String> = (5..20).map(|i| format!("input-{i}")).collect();
    expected.sort();
    assert_eq!(sources.len(), 15);
    assert_eq!(
        sources, expected,
        "the 15 strongest by |weight| are input-5..input-19"
    );
}
