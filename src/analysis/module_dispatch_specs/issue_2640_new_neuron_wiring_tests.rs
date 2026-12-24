//! Issue #2640 — no candidate returned by a detector adds a hidden neuron without at
//! least one synapse in and one out, once a forward-only creature has applied it.

#![allow(clippy::cast_precision_loss)] // Small index values in synthetic fixtures

use std::collections::HashSet;
use std::sync::Arc;

use super::*;
use crate::analysis::detection::bimodal_neuron::{
    BimodalNeuronCandidate, bimodal_neurons_to_coordinated_candidates,
};
use crate::analysis::detection::bottleneck::{
    BottleneckNeuronCandidate, bottleneck_neurons_to_coordinated_candidates,
};
use crate::analysis::detection::bounded_range::{
    BoundedRangeCandidate, bounded_range_to_coordinated_candidates,
};
use crate::analysis::detection::correlated_error::{
    CorrelatedErrorGroup, correlated_errors_to_coordinated_candidates,
};
use crate::analysis::detection::fanin_polarity_conflict::{
    FaninPolarityConflictCandidate, fanin_polarity_conflicts_to_coordinated_candidates,
};
use crate::analysis::detection::hard_sample_cluster::{
    HardSampleCluster, hard_sample_clusters_to_coordinated_candidates,
};
use crate::analysis::detection::input_sensitivity::{
    ThresholdEffectCandidate, threshold_effects_to_coordinated_candidates,
};
use crate::analysis::detection::monotonicity::{
    MonotonicityCandidate, non_monotonic_neurons_to_coordinated_candidates,
};
use crate::analysis::detection::output_conflict::{
    OutputConflictNeuron, output_conflicts_to_coordinated_candidates,
};
use crate::analysis::detection::sentinel_gating::{
    SentinelGatingCandidate, sentinel_gating_to_coordinated_candidates,
};
use crate::analysis::detection::topology_cache::CreatureTopologyCache;
use crate::analysis::detection::topology_diversification::{
    TopologyDiversificationCandidate, topology_diversification_to_coordinated_candidates,
};
use crate::analysis::experiments::evidence_fusion::EvidenceFusionRun;
use crate::analysis::recommendation::fan_in::{FanInCandidate, fan_in_to_coordinated_candidates};
use crate::analysis::recommendation::multi_hop::{
    MultiHopCandidate, multi_hop_to_coordinated_candidates,
};
use crate::types::DiscoverRecord;
use crate::{
    CoordinatedStructuralCandidateJson, CoordinatedStructuralOpJson, CreatureJson, NeuronJson,
    SynapseJson,
};

fn neuron(uuid: &str, neuron_type: &str) -> NeuronJson {
    NeuronJson {
        uuid: uuid.to_string(),
        neuron_type: neuron_type.to_string(),
        squash: "TANH".to_string(),
        bias: 0.0,
    }
}

fn synapse(from: &str, to: &str, weight: f32) -> SynapseJson {
    SynapseJson {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: None,
    }
}

fn candidate(operations: Vec<CoordinatedStructuralOpJson>) -> CoordinatedStructuralCandidateJson {
    CoordinatedStructuralCandidateJson {
        remove_neuron_compensation: None,
        constant_neuron_bias_fold: None,
        operations,
        expected_creature_score_gain: 0.0,
        comment: None,
    }
}

/// Applies `candidate` to `creature` as the NEAT-AI controller does (forward-only) and
/// returns the uuid of every `AddNeuron` whose neuron has no accepted synapse in or out.
///
/// Evaluation order is the inputs (listed or not) first, then the non-input neurons in
/// list order. A hint naming an unknown neuron refuses the neuron; no hint places it
/// before the first output. A synapse is accepted only when both ends exist and `from`
/// is strictly earlier than `to`.
fn unconnected_new_neurons(
    creature: &CreatureJson,
    candidate: &CoordinatedStructuralCandidateJson,
) -> Vec<String> {
    let mut order: Vec<String> = creature.input_uuids();
    order.extend(
        creature
            .neurons
            .iter()
            .filter(|n| n.neuron_type != "input")
            .map(|n| n.uuid.clone()),
    );
    let is_output = |uuid: &str| {
        creature
            .neurons
            .iter()
            .any(|n| n.uuid == uuid && n.neuron_type == "output")
    };
    let mut synapses: Vec<(String, String)> = creature
        .synapses
        .iter()
        .map(|s| (s.from_uuid.clone(), s.to_uuid.clone()))
        .collect();
    let mut added: Vec<String> = Vec::new();
    let mut refused: HashSet<String> = HashSet::new();

    for op in &candidate.operations {
        match op {
            CoordinatedStructuralOpJson::AddNeuron {
                neuron_uuid,
                insert_before_neuron_uuid,
                ..
            } => {
                added.push(neuron_uuid.clone());
                let position = if order.contains(neuron_uuid) {
                    None
                } else {
                    match insert_before_neuron_uuid {
                        Some(hint) => order.iter().position(|u| u == hint),
                        None => order
                            .iter()
                            .position(|u| is_output(u.as_str()))
                            .or(Some(order.len())),
                    }
                };
                match position {
                    Some(p) => order.insert(p, neuron_uuid.clone()),
                    None => {
                        refused.insert(neuron_uuid.clone());
                    }
                }
            }
            CoordinatedStructuralOpJson::AddSynapse {
                from_neuron_uuid,
                to_neuron_uuid,
                ..
            } => {
                let position = |uuid: &str| order.iter().position(|u| u == uuid);
                if let (Some(from), Some(to)) =
                    (position(from_neuron_uuid), position(to_neuron_uuid))
                    && from < to
                {
                    synapses.push((from_neuron_uuid.clone(), to_neuron_uuid.clone()));
                }
            }
            CoordinatedStructuralOpJson::RemoveSynapse {
                from_neuron_uuid,
                to_neuron_uuid,
            } => {
                synapses.retain(|(f, t)| !(f == from_neuron_uuid && t == to_neuron_uuid));
            }
            _ => {}
        }
    }

    added
        .into_iter()
        .filter(|uuid| {
            refused.contains(uuid)
                || !synapses.iter().any(|(_, to)| to == uuid)
                || !synapses.iter().any(|(from, _)| from == uuid)
        })
        .collect()
}

fn adds_neuron(candidate: &CoordinatedStructuralCandidateJson) -> bool {
    candidate
        .operations
        .iter()
        .any(|op| matches!(op, CoordinatedStructuralOpJson::AddNeuron { .. }))
}

#[test]
fn unconnected_new_neurons_flags_only_neurons_missing_a_synapse_in_or_out() {
    let creature = CreatureJson {
        neurons: vec![neuron("h1", "hidden"), neuron("out-0", "output")],
        synapses: vec![synapse("input-0", "h1", 0.5), synapse("h1", "out-0", 1.0)],
        input: 1,
        output: 1,
    };
    let add = |uuid: &str, hint: Option<&str>| CoordinatedStructuralOpJson::AddNeuron {
        neuron_uuid: uuid.to_string(),
        neuron_type: "hidden".to_string(),
        squash: "TANH".to_string(),
        bias: 0.0,
        insert_before_neuron_uuid: hint.map(str::to_string),
    };
    let link = |from: &str, to: &str| CoordinatedStructuralOpJson::AddSynapse {
        from_neuron_uuid: from.to_string(),
        to_neuron_uuid: to.to_string(),
        weight: 0.5,
    };

    // Disconnected: no synapse in or out.
    assert_eq!(
        unconnected_new_neurons(&creature, &candidate(vec![add("n1", Some("h1"))])),
        vec!["n1".to_string()]
    );
    // Only an input synapse.
    assert_eq!(
        unconnected_new_neurons(
            &creature,
            &candidate(vec![add("n1", Some("h1")), link("input-0", "n1")])
        ),
        vec!["n1".to_string()]
    );
    // No placement hint: n2 lands after h1, so n2 -> h1 is a back-connection and is refused.
    assert_eq!(
        unconnected_new_neurons(
            &creature,
            &candidate(vec![
                add("n2", None),
                link("input-0", "n2"),
                link("n2", "h1")
            ])
        ),
        vec!["n2".to_string()]
    );
    // Properly wired: hinted before h1, in from the input, out to h1.
    assert!(
        unconnected_new_neurons(
            &creature,
            &candidate(vec![
                add("n3", Some("h1")),
                link("input-0", "n3"),
                link("n3", "h1")
            ])
        )
        .is_empty()
    );
}

/// Forward-only creature with unlisted inputs (`input: 2`, none in `neurons`), a hidden
/// chain `h1 -> h2 -> out-0`, and two outputs. `input-0` feeds `h1` and `out-0`, so the
/// placement of any gate on it matters.
fn table_creature() -> CreatureJson {
    CreatureJson {
        neurons: vec![
            neuron("h1", "hidden"),
            neuron("h2", "hidden"),
            neuron("out-0", "output"),
            neuron("out-1", "output"),
        ],
        synapses: vec![
            synapse("input-0", "h1", 0.5),
            synapse("input-0", "out-0", -0.25),
            synapse("input-1", "h2", -0.25),
            synapse("input-1", "out-1", 0.5),
            synapse("h1", "h2", 0.75),
            synapse("h2", "out-0", 1.5),
        ],
        input: 2,
        output: 2,
    }
}

fn bimodal_candidate() -> BimodalNeuronCandidate {
    BimodalNeuronCandidate {
        neuron_uuid: "h2".to_string(),
        current_squash: "TANH".to_string(),
        current_bias: 0.0,
        bimodality_score: 6.0,
        lower_mode_mean: -1.0,
        upper_mode_mean: 1.0,
        lower_mode_count: 50,
        upper_mode_count: 50,
        sample_count: 100,
        estimated_improvement: 0.05,
    }
}

fn bottleneck_candidate() -> BottleneckNeuronCandidate {
    BottleneckNeuronCandidate {
        neuron_uuid: "h2".to_string(),
        fan_in: 2,
        fan_out: 1,
        error_contribution_ratio: 0.6,
        bottleneck_score: 4.0,
        estimated_improvement: 0.05,
        recommended_actions: vec!["addParallelNeuron".to_string()],
        upstream_uuids: vec!["h1".to_string()],
        downstream_uuids: vec!["out-0".to_string()],
    }
}

fn bounded_candidate() -> BoundedRangeCandidate {
    BoundedRangeCandidate {
        neuron_uuid: "input-0".to_string(),
        boundary_value: -1.0,
        boundary_fraction: 0.4,
        useful_range_min: 0.1,
        useful_range_max: 0.8,
        sample_count: 100,
        detection_confidence: 0.85,
        estimated_improvement: 0.01,
    }
}

fn correlated_group() -> CorrelatedErrorGroup {
    CorrelatedErrorGroup {
        output_neuron_uuids: vec!["out-0".to_string(), "out-1".to_string()],
        mean_correlation: 1.0,
        shared_error_sample_count: 10,
        total_sample_count: 10,
        predictive_input_uuids: vec!["input-0".to_string(), "input-1".to_string()],
        estimated_improvement: 0.1,
    }
}

fn fanin_candidate() -> FaninPolarityConflictCandidate {
    FaninPolarityConflictCandidate {
        neuron_uuid: "h2".to_string(),
        positive_weight_sum: 0.75,
        negative_weight_sum: 0.25,
        positive_count: 1,
        negative_count: 1,
        conflict_score: 1.0,
        sample_count: 100,
        estimated_improvement: 0.1,
    }
}

fn hard_cluster() -> HardSampleCluster {
    HardSampleCluster {
        hard_obs_indices: vec![1, 2, 3, 4, 5],
        mean_error: 0.8,
        easy_mean_error: 0.1,
        hard_to_easy_ratio: 8.0,
        dominant_input_uuids: vec!["input-0".to_string()],
        output_neuron_count: 2,
        estimated_improvement: 0.05,
    }
}

fn threshold_candidate() -> ThresholdEffectCandidate {
    ThresholdEffectCandidate {
        input_neuron_uuid: "input-0".to_string(),
        intermediate_neuron_uuid: Some("h1".to_string()),
        target_neuron_uuid: "out-0".to_string(),
        gradient_magnitude: 20.0,
        threshold_proximity: 0.9,
        recommended_action: "addNeuron".to_string(),
        sample_count: 50,
        estimated_improvement: 0.1,
    }
}

fn monotonicity_candidate() -> MonotonicityCandidate {
    MonotonicityCandidate {
        neuron_uuid: "h2".to_string(),
        monotonicity_score: 0.0,
        sample_count: 100,
        estimated_improvement: 0.1,
    }
}

/// `h2` harms `out-1`, which has no direct synapse from `h2`.
fn output_conflict() -> OutputConflictNeuron {
    OutputConflictNeuron {
        neuron_uuid: "h2".to_string(),
        squash: "TANH".to_string(),
        bias: 0.0,
        per_output_mean_error: vec![-0.3, 0.5],
        conflict_severity: 0.15,
        sample_count: 50,
        estimated_improvement: 0.05,
    }
}

fn sentinel_candidate() -> SentinelGatingCandidate {
    SentinelGatingCandidate {
        neuron_uuid: "input-0".to_string(),
        sentinel_value: -1.0,
        sentinel_fraction: 0.4,
        useful_range_min: 0.2,
        useful_range_max: 1.0,
        sample_count: 100,
        estimated_improvement: 0.1,
    }
}

fn topology_candidate() -> TopologyDiversificationCandidate {
    TopologyDiversificationCandidate {
        output_neuron_uuid: "out-1".to_string(),
        source_input_uuid: "input-1".to_string(),
        max_hidden_depth: 1,
        direct_path_count: 1,
        mean_output_error: 0.5,
        estimated_improvement: 0.1,
    }
}

fn multi_hop_candidate() -> MultiHopCandidate {
    MultiHopCandidate {
        path: vec![
            "input-0".to_string(),
            "h1".to_string(),
            "h2".to_string(),
            "out-0".to_string(),
        ],
        estimated_improvement: 0.1,
        correlation_strength: 0.8,
    }
}

fn fan_in_candidate() -> FanInCandidate {
    FanInCandidate {
        input_uuids: vec!["input-0".to_string(), "input-1".to_string()],
        target_uuid: "h2".to_string(),
        input_weights: vec![0.5, -0.25],
        output_weight: 0.8,
        activation: "TANH".to_string(),
        estimated_improvement: 0.1,
        mean_input_error_correlation: 0.8,
        input_mutual_correlation: 0.1,
        sample_count: 100,
        reason: "issue-2640".to_string(),
    }
}

/// One row per converter that can add a neuron, each fed a hand-built detection.
fn converter_rows(
    creature: &CreatureJson,
) -> Vec<(&'static str, Vec<CoordinatedStructuralCandidateJson>)> {
    vec![
        (
            "bimodal",
            bimodal_neurons_to_coordinated_candidates(&[bimodal_candidate()], creature),
        ),
        (
            "bottleneck addParallelNeuron",
            bottleneck_neurons_to_coordinated_candidates(&[bottleneck_candidate()], creature, None),
        ),
        (
            "bounded range",
            bounded_range_to_coordinated_candidates(&[bounded_candidate()], creature),
        ),
        (
            "correlated error",
            correlated_errors_to_coordinated_candidates(&[correlated_group()], creature),
        ),
        (
            "fan-in polarity conflict",
            fanin_polarity_conflicts_to_coordinated_candidates(&[fanin_candidate()], creature),
        ),
        (
            "hard sample cluster",
            hard_sample_clusters_to_coordinated_candidates(&[hard_cluster()], creature),
        ),
        (
            "threshold effect addNeuron",
            threshold_effects_to_coordinated_candidates(&[threshold_candidate()], creature),
        ),
        (
            "monotonicity",
            non_monotonic_neurons_to_coordinated_candidates(&[monotonicity_candidate()], creature),
        ),
        (
            "output conflict",
            output_conflicts_to_coordinated_candidates(&[output_conflict()], creature, &None),
        ),
        (
            "sentinel gating",
            sentinel_gating_to_coordinated_candidates(&[sentinel_candidate()], creature),
        ),
        (
            "topology diversification",
            topology_diversification_to_coordinated_candidates(&[topology_candidate()], creature),
        ),
        (
            "recommendation::multi_hop",
            multi_hop_to_coordinated_candidates(&[multi_hop_candidate()], creature),
        ),
        (
            "recommendation::fan_in",
            fan_in_to_coordinated_candidates(&[fan_in_candidate()], creature),
        ),
    ]
}

#[test]
fn every_converter_that_adds_a_neuron_connects_it() {
    let creature = table_creature();
    let mut failures: Vec<String> = Vec::new();
    for (name, candidates) in converter_rows(&creature) {
        if !candidates.iter().any(adds_neuron) {
            failures.push(format!(
                "{name}: converter returned no candidate that adds a neuron (positive control)"
            ));
        }
        for c in &candidates {
            let unconnected = unconnected_new_neurons(&creature, c);
            if !unconnected.is_empty() {
                failures.push(format!(
                    "{name}: AddNeuron left without a synapse in or out: {unconnected:?}"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// One-hidden-neuron fixture with a steep TANH hidden neuron fed by an unlisted input.
fn dispatch_creature() -> CreatureJson {
    CreatureJson {
        neurons: vec![neuron("steep", "hidden"), neuron("out", "output")],
        synapses: vec![
            synapse("input-0", "steep", 20.0),
            synapse("steep", "out", 1.0),
        ],
        input: 1,
        output: 1,
    }
}

/// `input-0` is -1 on half the samples and spread over 0.2..0.8 on the rest. `steep`
/// clusters tightly round -1 and +1 with a small distinct spread; activation is tanh.
fn dispatch_records(uuid: &str) -> Vec<DiscoverRecord> {
    (0..60_u32)
        .map(|i| {
            let error = 0.2 + 0.01 * (i % 3) as f32;
            match uuid {
                "input-0" => {
                    let activation = if i % 2 == 0 {
                        -1.0
                    } else {
                        0.2 + 0.6 * ((i / 2) % 7) as f32 / 6.0
                    };
                    DiscoverRecord::new(i, uuid.to_string(), None, activation, vec![error])
                }
                "steep" => {
                    let value = if i % 2 == 0 {
                        -1.0 - 0.001 * i as f32
                    } else {
                        1.0 + 0.001 * i as f32
                    };
                    DiscoverRecord::new(i, uuid.to_string(), Some(value), value.tanh(), vec![error])
                }
                _ => DiscoverRecord::new(
                    i,
                    uuid.to_string(),
                    None,
                    0.01 * i as f32 - 0.3,
                    vec![error],
                ),
            }
        })
        .collect()
}

#[test]
fn no_dispatched_detector_adds_an_unconnected_neuron() {
    let creature = Arc::new(dispatch_creature());
    let hidden = Arc::new(vec![("steep".to_string(), "TANH".to_string(), 0.0)]);
    let cache = Arc::new(cache::RecordCache::with_loader(
        "issue-2640.parquet",
        Arc::new(|_file: &str, uuid: &str| Ok(dispatch_records(uuid))),
    ));
    let topo = Arc::new(CreatureTopologyCache::new(&creature));

    let specs = build_discovery_module_specs(
        &creature,
        &hidden,
        &cache,
        &topo,
        CostFunctionHint::Unknown,
        TaskDescriptor::neutral(),
        None,
        &Arc::new(EvidenceFusionRun::control()),
    );

    let mut proposed_new_neuron: HashSet<String> = HashSet::new();
    let mut failures: Vec<String> = Vec::new();
    for spec in specs {
        let name = spec.module_name.clone();
        let Some(result) = (spec.detect_fn)() else {
            continue;
        };
        for c in &result.candidates {
            let unconnected = unconnected_new_neurons(&creature, c);
            if !unconnected.is_empty() {
                failures.push(format!(
                    "{name}: AddNeuron left without a synapse in or out: {unconnected:?}"
                ));
            }
            if adds_neuron(c) {
                proposed_new_neuron.insert(name.clone());
            }
        }
    }

    for module in [
        "bounded range detection",
        "threshold effect detection",
        "bimodal neuron detection",
    ] {
        if !proposed_new_neuron.contains(module) {
            failures.push(format!(
                "{module} did not propose a new neuron (fixture must make it fire)"
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
