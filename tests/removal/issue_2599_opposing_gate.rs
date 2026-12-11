//! Issue #2599: opposing-synapse removal and flip recommendations are gated
//! on the shared loss-aware scorer — the same owner the harmful path uses
//! (#2597), with no second formula. All tests run without a GPU.

use super::removal_fixtures::{
    Edit, harmful_and_useful_hidden_neurons, harmful_non_small_weight_synapse,
    harmful_small_weight_synapse, helpful_synapse, magnitude_synapse, near_zero_synapse,
    overshoot_synapse, saturating_tanh_target,
};
use neat_ai_discovery::analysis::detection::opposing_synapse::{
    detect_opposing_synapses, opposing_synapses_to_coordinated_candidates,
};
use neat_ai_discovery::types::DiscoverRecord;
use neat_ai_discovery::{CoordinatedStructuralOpJson, CreatureJson, NeuronJson, SynapseJson};
use std::collections::HashMap;

fn group_records_by_neuron(records: &[DiscoverRecord]) -> Vec<(String, Vec<DiscoverRecord>)> {
    let mut map: HashMap<String, Vec<DiscoverRecord>> = HashMap::new();
    for record in records {
        map.entry(record.neuron_uuid.clone())
            .or_default()
            .push(record.clone());
    }
    map.into_iter().collect()
}

/// On every #2595 synapse fixture, a candidate is emitted only where the
/// ablation reference shows that exact edit lowers loss, and the
/// recommendation is whichever of removal or flip the ablation ranks higher.
#[test]
fn fixture_candidates_match_ablation_rankings() {
    // (fixture, expected candidate count, expected recommendation)
    let cases = vec![
        (helpful_synapse(), 0, None),
        (harmful_small_weight_synapse(), 1, Some(true)),
        (harmful_non_small_weight_synapse(), 1, Some(true)),
        // The hidden-neuron fixture has only 2 obs: below the minimum-sample
        // screen, so nothing is analysed.
        (harmful_and_useful_hidden_neurons(), 0, None),
        // Overshoot: removal is ablation-positive, flip is ablation-negative.
        (overshoot_synapse(), 1, Some(true)),
        // Magnitude: neither edit lowers loss.
        (magnitude_synapse(), 0, None),
        (saturating_tanh_target(), 1, Some(true)),
        // Near-zero: below the dormancy contribution screen.
        (near_zero_synapse(), 0, None),
    ];

    for (net, expected_count, expected_removal) in cases {
        let creature = net.creature_json();
        let records = net.generate_records();
        let grouped = group_records_by_neuron(&records);
        let detected = detect_opposing_synapses(&creature, &grouped);
        assert_eq!(
            detected.len(),
            expected_count,
            "{}: expected {expected_count} candidates, got {:?}",
            net.name,
            detected
                .iter()
                .map(|c| (c.from_neuron_uuid.as_str(), c.to_neuron_uuid.as_str()))
                .collect::<Vec<_>>()
        );

        for candidate in &detected {
            // The recommended edit's ablation delta must be positive and at
            // least the ablation delta of the other edit — using the
            // ablation-ranking helper from the fixture module.
            let ranked = net.ordered_edits(&[
                Edit::remove_synapse(&candidate.from_neuron_uuid, &candidate.to_neuron_uuid),
                Edit::flip_synapse(&candidate.from_neuron_uuid, &candidate.to_neuron_uuid),
            ]);
            let (removal_delta, flip_delta) = (
                ranked
                    .iter()
                    .find(|(edit, _)| matches!(edit, Edit::RemoveSynapse { .. }))
                    .map(|(_, delta)| *delta)
                    .unwrap(),
                ranked
                    .iter()
                    .find(|(edit, _)| matches!(edit, Edit::FlipSynapse { .. }))
                    .map(|(_, delta)| *delta)
                    .unwrap(),
            );
            if candidate.recommend_removal {
                assert!(
                    removal_delta > 0.0 && removal_delta >= flip_delta,
                    "{}: removal recommended but ablation ranks flip higher \
                     (remove {removal_delta}, flip {flip_delta})",
                    net.name
                );
            } else {
                assert!(
                    flip_delta > 0.0 && flip_delta > removal_delta,
                    "{}: flip recommended but ablation ranks removal higher \
                     (remove {removal_delta}, flip {flip_delta})",
                    net.name
                );
            }
        }

        if let Some(expected_removal) = expected_removal {
            assert_eq!(
                detected[0].recommend_removal, expected_removal,
                "{}",
                net.name
            );
        }
    }
}

/// The helpful-synapse fixture yields no opposing-synapse candidate.
#[test]
fn helpful_fixture_yields_no_candidate() {
    let net = helpful_synapse();
    let creature = net.creature_json();
    let records = net.generate_records();
    let grouped = group_records_by_neuron(&records);
    let detected = detect_opposing_synapses(&creature, &grouped);
    assert!(
        detected.is_empty(),
        "the helpful synapse must not be flagged as opposing"
    );
}

/// On the overshoot fixture the detector recommends whichever of removal or
/// flip the ablation reference ranks higher — removal here — and the
/// candidate's estimated improvement is asserted against a hand-worked
/// literal: baseline 101, post-removal 16 → gain 85/101.
#[test]
fn overshoot_recommends_removal_with_hand_worked_gain() {
    let net = overshoot_synapse();
    let creature = net.creature_json();
    let records = net.generate_records();
    let grouped = group_records_by_neuron(&records);
    let detected = detect_opposing_synapses(&creature, &grouped);
    assert_eq!(detected.len(), 1);
    let candidate = &detected[0];
    assert!(candidate.recommend_removal);
    assert!(
        (candidate.estimated_improvement - 85.0 / 101.0).abs() < 1e-6,
        "expected estimated improvement 85/101, got {}",
        candidate.estimated_improvement
    );

    let coordinated = opposing_synapses_to_coordinated_candidates(&detected);
    assert_eq!(coordinated.len(), 1);
    assert_eq!(coordinated[0].expected_creature_score_gain, 85.0 / 101.0);
    assert!(matches!(
        &coordinated[0].operations[0],
        CoordinatedStructuralOpJson::RemoveSynapse { .. }
    ));
}

/// When the owner predicts a larger positive gain for the flip, a flip is
/// recommended with the owner's gain as the candidate's gain (no separate
/// discount). Mild harmful samples (|c| = 0.5 < |e| = 1.0): removal gain
/// 0.75, flip gain 1.0.
#[test]
fn flip_recommended_when_it_predicts_more_gain() {
    let creature = CreatureJson {
        input: 1,
        output: 1,
        neurons: vec![NeuronJson {
            uuid: "output-0".to_string(),
            neuron_type: "output".to_string(),
            squash: "IDENTITY".to_string(),
            bias: 0.0,
        }],
        synapses: vec![SynapseJson {
            from_uuid: "input-0".to_string(),
            to_uuid: "output-0".to_string(),
            weight: -0.5,
            synapse_type: None,
        }],
    };
    let mut input_records = Vec::new();
    let mut output_records = Vec::new();
    for obs in 0..20 {
        // Activation 1.0, target residual +1.0: contribution −0.5 opposes
        // the residual, and |c| < |e| so flipping beats removing.
        input_records.push(DiscoverRecord::new(
            obs,
            "input-0".to_string(),
            Some(1.0),
            1.0,
            vec![0.0],
        ));
        output_records.push(DiscoverRecord::new(
            obs,
            "output-0".to_string(),
            Some(-0.5),
            -0.5,
            vec![1.0],
        ));
    }

    let detected = detect_opposing_synapses(
        &creature,
        &[
            ("input-0".to_string(), input_records),
            ("output-0".to_string(), output_records),
        ],
    );
    assert_eq!(detected.len(), 1, "should detect one opposing synapse");
    let candidate = &detected[0];
    assert!(
        !candidate.recommend_removal,
        "flipping must be recommended when it predicts more gain"
    );
    assert!(
        (candidate.estimated_improvement - 1.0).abs() < 1e-6,
        "the flip gain must be the owner's prediction (1.0), got {}",
        candidate.estimated_improvement
    );

    let coordinated = opposing_synapses_to_coordinated_candidates(&detected);
    assert_eq!(coordinated.len(), 1);
    assert_eq!(coordinated[0].expected_creature_score_gain, 1.0);
    assert!(matches!(
        &coordinated[0].operations[0],
        CoordinatedStructuralOpJson::SetWeight { weight, .. } if *weight == 0.5
    ));
}

/// Neither edit positive → nothing emitted (the policy's `continue` arm).
#[test]
fn no_candidate_when_neither_edit_lowers_loss() {
    let net = magnitude_synapse();
    let creature = net.creature_json();
    let records = net.generate_records();
    let grouped = group_records_by_neuron(&records);
    let detected = detect_opposing_synapses(&creature, &grouped);
    assert!(
        detected.is_empty(),
        "neither removal nor flip lowers loss on the magnitude fixture"
    );
}
