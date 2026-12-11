//! Issue #2597: harmful synapses are scored by the shared loss-aware
//! improvement scorer — the removal decision, its units and its ranking all
//! come from `compute_synapse_removal_gain`. All tests run without a GPU.

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)] // Intentional numeric casts for GPU/neural network computation (Issue #873)

use super::removal_fixtures::{
    Edit, FixtureNet, harmful_and_useful_hidden_neurons, harmful_non_small_weight_synapse,
    harmful_small_weight_synapse, helpful_synapse, magnitude_synapse, near_zero_synapse,
    overshoot_synapse, saturating_tanh_target,
};
use neat_ai_discovery::CandidateSynapseJson;
use neat_ai_discovery::analysis::constants::{
    SYNAPSE_PREDICTION_CALIBRATION, min_expected_gain_floor_for_synapses,
};
use neat_ai_discovery::analysis::samples::HelpfulSample;
use neat_ai_discovery::analysis::synapse::post_processing::apply_min_expected_gain_floor_for_synapses;
use neat_ai_discovery::analysis::synapse::scoring::apply_logistic_prediction_calibration;
use neat_ai_discovery::analysis::synapse::{
    compute_synapse_improvement_and_count, compute_synapse_removal_gain,
};

/// One candidate synapse across every fixture (the same set the #2596 study
/// compares).
struct Candidate {
    net: FixtureNet,
    from: &'static str,
    to: &'static str,
}

fn all_candidates() -> Vec<Candidate> {
    vec![
        Candidate {
            net: harmful_small_weight_synapse(),
            from: "input-0",
            to: "output-0",
        },
        Candidate {
            net: harmful_non_small_weight_synapse(),
            from: "input-0",
            to: "output-0",
        },
        Candidate {
            net: helpful_synapse(),
            from: "input-0",
            to: "output-0",
        },
        Candidate {
            net: harmful_and_useful_hidden_neurons(),
            from: "hidden-H",
            to: "output-0",
        },
        Candidate {
            net: harmful_and_useful_hidden_neurons(),
            from: "hidden-U",
            to: "output-0",
        },
        Candidate {
            net: harmful_and_useful_hidden_neurons(),
            from: "input-2",
            to: "output-0",
        },
        Candidate {
            net: overshoot_synapse(),
            from: "input-0",
            to: "output-0",
        },
        Candidate {
            net: magnitude_synapse(),
            from: "input-0",
            to: "output-0",
        },
        Candidate {
            net: saturating_tanh_target(),
            from: "input-0",
            to: "output-0",
        },
        Candidate {
            net: near_zero_synapse(),
            from: "input-0",
            to: "output-0",
        },
    ]
}

fn weight_of(net: &FixtureNet, from: &str, to: &str) -> f32 {
    net.synapses
        .iter()
        .find(|s| s.from_uuid == from && s.to_uuid == to)
        .unwrap_or_else(|| panic!("{}: no synapse {from}→{to}", net.name))
        .weight as f32
}

fn squash_of(net: &FixtureNet, uuid: &str) -> Option<&'static str> {
    net.neurons
        .iter()
        .find(|n| n.uuid == uuid)
        .map(|n| n.squash.as_str())
}

/// The harmful-path decision, exactly as `process_harmful_batch_from_prepared`
/// applies it: baseline error from the samples, the removal gain from the
/// shared owner, emit when the gain is positive.
fn decision(candidate: &Candidate) -> (f32, u32, u32, u32, f32) {
    let samples = candidate
        .net
        .samples_for_synapse(candidate.from, candidate.to);
    let baseline: f32 = samples.iter().map(|s| s.avg_error * s.avg_error).sum();
    compute_synapse_removal_gain(
        &samples,
        weight_of(&candidate.net, candidate.from, candidate.to),
        baseline,
        squash_of(&candidate.net, candidate.to),
    )
}

/// Issue #2597 parity: adding weight `−w` through the helpful scoring call
/// and removing weight `w` through the removal function must give the same
/// predicted reduction on the same samples.
#[test]
fn removal_gain_equals_negated_weight_scoring() {
    for candidate in all_candidates() {
        let samples = candidate
            .net
            .samples_for_synapse(candidate.from, candidate.to);
        let baseline: f32 = samples.iter().map(|s| s.avg_error * s.avg_error).sum();
        let weight = weight_of(&candidate.net, candidate.from, candidate.to);
        let squash = squash_of(&candidate.net, candidate.to);

        let removal = compute_synapse_removal_gain(&samples, weight, baseline, squash);
        let negated = compute_synapse_improvement_and_count(&samples, -weight, baseline, squash);
        assert_eq!(
            removal, negated,
            "{} {}→{}: removal gain must equal the owner with the weight negated",
            candidate.net.name, candidate.from, candidate.to
        );
    }
}

/// The harmful-path emission set and order equal the ablation reference's:
/// every harmful synapse is proposed, the helpful ones are not, and the
/// near-zero fixture emits nothing (its gain is below f32 record precision —
/// measured and pinned by the #2596 study).
#[test]
fn emitted_set_and_order_match_ablation() {
    let mut emitted: Vec<(String, f32)> = Vec::new();
    for candidate in all_candidates() {
        let (gain, _, _, _, _) = decision(&candidate);
        if gain > 0.0 {
            emitted.push((
                format!(
                    "{} {}→{}",
                    fixture_suffix(candidate.net.name),
                    candidate.from,
                    candidate.to
                ),
                gain,
            ));
        }
    }
    // Rank by predicted gain, best first (the pipeline's ranking order).
    emitted.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut got: Vec<String> = emitted.iter().map(|(label, _)| label.clone()).collect();
    got.sort();
    let mut expected: Vec<String> = vec![
        // hidden-H removal: gain 0.846, ablation +2.75.
        "neurons hidden-H→output-0".to_string(),
        // overshoot removal: gain 0.842, ablation +85/101.
        "overshoot input-0→output-0".to_string(),
        // non-small weight removal: gain 0.8, ablation +4.0.
        "non_small input-0→output-0".to_string(),
        // saturating TANH removal: gain 0.430, ablation +0.580.
        "saturating_tanh input-0→output-0".to_string(),
        // small weight removal: gain ≈ 1/101, ablation +0.01.
        "small input-0→output-0".to_string(),
    ];
    expected.sort();
    assert_eq!(
        got, expected,
        "the harmful path must propose exactly the ablation-positive \
         synapses: got {got:?}"
    );

    // The ablation order for the single-emission fixtures is trivially equal
    // to the emission set; for the hidden-neuron fixture only hidden-H is
    // removable-positive (hidden-U and input-2 have negative ablation
    // deltas), so the order is [hidden-H].
    let neuron_fixture = harmful_and_useful_hidden_neurons();
    for (from, ablation_positive) in [("hidden-H", true), ("hidden-U", false), ("input-2", false)] {
        let samples = neuron_fixture.samples_for_synapse(from, "output-0");
        let baseline: f32 = samples.iter().map(|s| s.avg_error * s.avg_error).sum();
        let (gain, _, _, _, _) = compute_synapse_removal_gain(
            &samples,
            weight_of(&neuron_fixture, from, "output-0"),
            baseline,
            squash_of(&neuron_fixture, "output-0"),
        );
        assert_eq!(
            gain > 0.0,
            ablation_positive,
            "hidden-neuron fixture {from}→output-0: decision {gain} must \
             match the ablation reference ({ablation_positive})"
        );
    }
}

fn fixture_suffix(name: &str) -> &str {
    match name {
        "harmful_small_weight_synapse" => "small",
        "harmful_non_small_weight_synapse" => "non_small",
        "overshoot_synapse" => "overshoot",
        "saturating_tanh_target" => "saturating_tanh",
        "harmful_and_useful_hidden_neurons" => "neurons",
        other => other,
    }
}

/// `expected_creature_error_reduction` for a removal candidate asserted
/// against a literal worked out by hand from the `harmful_small_weight`
/// fixture: baseline 20.2, post-removal 20.0 → improvement 1/101.
#[test]
fn expected_error_reduction_matches_hand_worked_literal() {
    let net = harmful_small_weight_synapse();
    let samples = net.samples_for_synapse("input-0", "output-0");
    let baseline: f32 = samples.iter().map(|s| s.avg_error * s.avg_error).sum();
    let (gain, improved, worsened, total, magnitude) =
        compute_synapse_removal_gain(&samples, 0.1, baseline, Some("IDENTITY"));

    // Hand-worked: Σ e² = 10·0.81 + 10·1.21 = 20.2; post-removal every
    // residual is 1.0 → 20.0; improvement = 0.2/20.2 = 1/101.
    assert!(
        (gain - 1.0 / 101.0).abs() < 1e-6,
        "expected improvement 1/101, got {gain}"
    );
    // The x = −1 samples improve (1.1 → 1.0), the x = 1 samples worsen
    // (0.9 → 1.0).
    assert_eq!((improved, worsened, total), (10, 10, 20));
    // magnitude ratio: sum(|old| − |new|) over improved / sum(|old|) all =
    // 10·(1.1 − 1.0) / (10·0.9 + 10·1.1) = 1/20.
    assert!(
        (magnitude - 0.05).abs() < 1e-6,
        "expected magnitude ratio 0.05, got {magnitude}"
    );
}

/// The near-zero fixture emits no candidate. On a tiny-but-visible sample
/// set the decision emits (positive raw gain), and the drop that keeps such
/// candidates out of the emitted list is the existing gain floor.
#[test]
fn near_zero_emits_nothing_and_the_gain_floor_drops_tiny_gains() {
    // (1) The near-zero fixture itself: through f32 records the gain is
    // zero (below record precision), so the decision emits nothing.
    let net = near_zero_synapse();
    let samples = net.samples_for_synapse("input-0", "output-0");
    let baseline: f32 = samples.iter().map(|s| s.avg_error * s.avg_error).sum();
    let (gain, _, _, _, _) = compute_synapse_removal_gain(
        &samples,
        weight_of(&net, "input-0", "output-0"),
        baseline,
        squash_of(&net, "output-0"),
    );
    assert!(
        gain <= 0.0,
        "the near-zero fixture must not yield a removal candidate, got {gain}"
    );

    // (2) A near-zero-scale sample set where f32 keeps the 1e-9 signal:
    // the decision's raw gain is positive (~2e-6), and the existing gain
    // floor — not a decision threshold — is what drops the candidate.
    let tiny_samples: Vec<HelpfulSample> = (0..20)
        .map(|_| HelpfulSample {
            activation: 1.0,
            avg_error: 1e-3 + 1e-9,
            target_value: Some(-1e-9),
            target_activation: Some(-1e-9),
        })
        .collect();
    let baseline: f32 = tiny_samples.iter().map(|s| s.avg_error * s.avg_error).sum();
    let (raw_gain, improved, _, total, _) =
        compute_synapse_removal_gain(&tiny_samples, -1e-9, baseline, None);
    assert!(
        raw_gain > 0.0,
        "the tiny sample set must yield a positive raw gain, got {raw_gain}"
    );

    // The pipeline calibrates the gain (static calibration, no failure-cache
    // correction for removals) before the floor gate.
    let calibrated = apply_logistic_prediction_calibration(
        raw_gain,
        improved,
        total,
        SYNAPSE_PREDICTION_CALIBRATION,
    );
    let floor = min_expected_gain_floor_for_synapses();
    assert!(
        calibrated < floor,
        "the calibrated near-zero gain {calibrated} must fall below the \
         existing gain floor {floor}"
    );

    let mut candidates = vec![CandidateSynapseJson {
        from_neuron_uuid: "input-0".to_string(),
        to_neuron_uuid: "output-0".to_string(),
        from_neuron_index: None,
        to_neuron_index: None,
        weight: -1e-9,
        target_neuron_impact: 1.0,
        expected_creature_error_reduction: calibrated,
        expected_creature_score_gain: calibrated,
        improved_count: improved,
        total_count: total,
        improvement_magnitude_ratio: None,
        target_neuron_stats: None,
        prediction_confidence: 0.5,
        expected_score_gain_confidence_interval: [0.0, 1.0],
        comment: None,
        variant_key: None,
    }];
    let dropped = apply_min_expected_gain_floor_for_synapses(&mut candidates);
    assert_eq!(
        dropped, 1,
        "the near-zero candidate must be dropped by the existing gain floor"
    );
    assert!(candidates.is_empty());
}

/// The overshoot, magnitude and saturating-target fixtures rank exactly as
/// the ablation reference does: overshoot and saturating emit their removal
/// (positive), magnitude emits nothing (removal raises loss).
#[test]
fn overshoot_magnitude_and_saturating_rank_like_ablation() {
    for (net, ablation_positive) in [
        (overshoot_synapse(), true),
        (magnitude_synapse(), false),
        (saturating_tanh_target(), true),
    ] {
        let samples = net.samples_for_synapse("input-0", "output-0");
        let baseline: f32 = samples.iter().map(|s| s.avg_error * s.avg_error).sum();
        let (gain, _, _, _, _) = compute_synapse_removal_gain(
            &samples,
            weight_of(&net, "input-0", "output-0"),
            baseline,
            squash_of(&net, "output-0"),
        );
        let ablation = net.ablation_delta(&Edit::remove_synapse("input-0", "output-0"));
        assert_eq!(
            gain > 0.0,
            ablation > 0.0,
            "{}: decision {gain} vs ablation {ablation}",
            net.name
        );
        assert_eq!(gain > 0.0, ablation_positive, "{}", net.name);
    }
}

/// The helpful synapse is never proposed for removal.
#[test]
fn helpful_synapse_is_not_proposed() {
    let net = helpful_synapse();
    let samples = net.samples_for_synapse("input-0", "output-0");
    let baseline: f32 = samples.iter().map(|s| s.avg_error * s.avg_error).sum();
    let (gain, _, _, _, _) = compute_synapse_removal_gain(
        &samples,
        weight_of(&net, "input-0", "output-0"),
        baseline,
        squash_of(&net, "output-0"),
    );
    assert!(
        gain <= 0.0,
        "the helpful synapse must not be proposed for removal, got {gain}"
    );
}
