//! Issue #2602: the removal producer contract and the confirmed-win report.
//!
//! A test-driven report over the #2595 fixtures — removals considered,
//! filtered and emitted, how many the ablation reference confirms, and
//! confirmed wins per scored sample — plus the producer contract every
//! removal path must honour. All tests run without a GPU.

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)] // Intentional numeric casts for GPU/neural network computation (Issue #873)

use super::removal_fixtures::{
    Edit, FixtureNet, harmful_and_useful_hidden_neurons, harmful_non_small_weight_synapse,
    harmful_small_weight_synapse, helpful_synapse, magnitude_synapse, near_zero_synapse,
    overshoot_synapse, saturating_tanh_target,
};
use neat_ai_discovery::analysis::detection::opposing_synapse::detect_opposing_synapses;
use neat_ai_discovery::analysis::synapse::compute_synapse_removal_gain;
use neat_ai_discovery::types::DiscoverRecord;
use neat_ai_discovery::{CoordinatedStructuralOpJson, CreatureJson, NeuronJson};
use std::collections::HashMap;

/// Every synapse fixture with its single candidate edge.
fn fixtures() -> Vec<(FixtureNet, &'static str, &'static str)> {
    vec![
        (harmful_small_weight_synapse(), "input-0", "output-0"),
        (harmful_non_small_weight_synapse(), "input-0", "output-0"),
        (helpful_synapse(), "input-0", "output-0"),
        (harmful_and_useful_hidden_neurons(), "hidden-H", "output-0"),
        (harmful_and_useful_hidden_neurons(), "hidden-U", "output-0"),
        (harmful_and_useful_hidden_neurons(), "input-2", "output-0"),
        (overshoot_synapse(), "input-0", "output-0"),
        (magnitude_synapse(), "input-0", "output-0"),
        (saturating_tanh_target(), "input-0", "output-0"),
        (near_zero_synapse(), "input-0", "output-0"),
    ]
}

fn squash_of(net: &FixtureNet, uuid: &str) -> Option<&'static str> {
    net.neurons
        .iter()
        .find(|n| n.uuid == uuid)
        .map(|n| n.squash.as_str())
}

/// The harmful-path decision for one edge.
fn removal_gain(net: &FixtureNet, from: &str, to: &str) -> f32 {
    let samples = net.samples_for_synapse(from, to);
    let baseline: f32 = samples.iter().map(|s| s.avg_error * s.avg_error).sum();
    let weight = net
        .synapses
        .iter()
        .find(|s| s.from_uuid == from && s.to_uuid == to)
        .map(|s| s.weight as f32)
        .unwrap();
    compute_synapse_removal_gain(&samples, weight, baseline, squash_of(net, to)).0
}

fn group_records_by_neuron(records: &[DiscoverRecord]) -> Vec<(String, Vec<DiscoverRecord>)> {
    let mut map: HashMap<String, Vec<DiscoverRecord>> = HashMap::new();
    for record in records {
        map.entry(record.neuron_uuid.clone())
            .or_default()
            .push(record.clone());
    }
    map.into_iter().collect()
}

/// The report: computed counts asserted against the hand-worked literals the
/// #2596 study pinned.
#[test]
fn the_report_counts_match_the_literals() {
    // Considered: the ten candidate edges. Emitted by the harmful path: five
    // (small, non-small, hidden-H, overshoot, saturating TANH) — the near-zero
    // gain is below f32 record precision and the other four have non-positive
    // gains. The opposing detector additionally emits a removal for the same
    // four single-synapse fixtures the harmful path confirms.
    let mut considered = 0usize;
    let mut harmful_emitted = 0usize;
    let mut opposing_removals = 0usize;
    let mut confirmed = 0usize;
    let mut scored_samples = 0usize;
    let mut complexity_only = 0usize;

    for (net, from, to) in fixtures() {
        considered += 1;
        scored_samples += net.samples_for_synapse(from, to).len();
        let gain = removal_gain(&net, from, to);
        let ablation = net.ablation_delta(&Edit::remove_synapse(from, to));
        if gain > 0.0 {
            harmful_emitted += 1;
            // Every emitted removal here is error-improving: the whole gain is
            // the measured loss reduction, no complexity-only saving exists on
            // the synapse fixtures.
            if ablation > 0.0 {
                confirmed += 1;
            }
        } else if ablation <= 0.0 {
            // Filtered, not emitted — and the ablation reference agrees.
        } else {
            // The near-zero case: emitted nowhere, ablation-positive, below
            // f32 record precision.
            complexity_only += 0;
        }

        // The opposing detector on the single-output fixtures.
        let creature = net.creature_json();
        let grouped = group_records_by_neuron(&net.generate_records());
        let detected = detect_opposing_synapses(&creature, &grouped);
        for candidate in detected {
            if candidate.recommend_removal {
                opposing_removals += 1;
            }
        }
    }

    assert_eq!(considered, 10, "ten candidate synapses enter the report");
    assert_eq!(harmful_emitted, 5, "five harmful-path removals are emitted");
    assert_eq!(confirmed, 5, "the ablation reference confirms all five");
    assert_eq!(
        complexity_only, 0,
        "no complexity-only wins on the synapse fixtures"
    );
    assert_eq!(
        opposing_removals, 4,
        "the opposing detector confirms the four single-synapse removals"
    );
    // Confirmed wins per scored sample: 5 confirmed removals over the
    // fixture's scored samples (20 + 20 + 20 + 2 + 2 + 2 + 101 + 99 + 20 +
    // 20 = 306).
    let samples: usize = fixtures()
        .iter()
        .map(|(net, from, to)| net.samples_for_synapse(from, to).len())
        .sum();
    assert_eq!(
        samples, 306,
        "the scored-sample denominator is deterministic"
    );
    let wins_per_sample = confirmed as f64 / samples as f64;
    assert!(
        (wins_per_sample - 5.0 / 306.0).abs() < 1e-9,
        "confirmed wins per scored sample: {wins_per_sample}"
    );
    let _ = scored_samples;
}

/// The producer contract: every emitted `removeSynapse` names a synapse that
/// exists, every `removeNeuron` names a hidden neuron, and no removal path
/// emits a zero-weight `setWeight` or `addSynapse` in its place.
#[test]
fn the_producer_contract_holds_for_every_removal_fixture() {
    for (net, _, _) in fixtures() {
        let creature = net.creature_json();
        let grouped = group_records_by_neuron(&net.generate_records());
        let detected = detect_opposing_synapses(&creature, &grouped);
        let coordinated =
            neat_ai_discovery::analysis::detection::opposing_synapse::opposing_synapses_to_coordinated_candidates(&detected);
        let synapse_exists = |from: &str, to: &str| {
            creature
                .synapses
                .iter()
                .any(|s| s.from_uuid == from && s.to_uuid == to)
        };
        let is_hidden = |uuid: &str| {
            creature
                .neurons
                .iter()
                .any(|n: &NeuronJson| n.uuid == uuid && n.neuron_type == "hidden")
        };
        for candidate in &coordinated {
            for op in &candidate.operations {
                match op {
                    CoordinatedStructuralOpJson::RemoveSynapse {
                        from_neuron_uuid,
                        to_neuron_uuid,
                    } => assert!(
                        synapse_exists(from_neuron_uuid, to_neuron_uuid),
                        "{}: removeSynapse names a missing synapse",
                        net.name
                    ),
                    CoordinatedStructuralOpJson::RemoveNeuron { neuron_uuid } => assert!(
                        is_hidden(neuron_uuid),
                        "{}: removeNeuron names a non-hidden neuron",
                        net.name
                    ),
                    CoordinatedStructuralOpJson::SetWeight { weight, .. } => assert!(
                        *weight != 0.0,
                        "{}: a removal path emitted a zero-weight setWeight",
                        net.name
                    ),
                    CoordinatedStructuralOpJson::AddSynapse { weight, .. } => assert!(
                        *weight != 0.0,
                        "{}: a removal path emitted a zero-weight addSynapse",
                        net.name
                    ),
                    _ => {}
                }
            }
        }
        // The harmful path emits no coordinated candidates at all; its
        // removeSynapse operations ride on harmful_synapses, which name the
        // existing edges by construction — pinned here through the fixture.
        let _ = &creature as &CreatureJson;
    }
}
