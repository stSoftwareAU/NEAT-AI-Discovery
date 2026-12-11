//! Issue #416: Harmful synapse candidates must have positive expected score gain
//!
//! Previously `harmful_synapses` included ALL existing synapses, including
//! helpful ones with negative expected gain, which NEAT-AI filtered out on
//! its side.
//!
//! Issue #2597 moved the removal decision to the shared loss-aware scorer:
//! a synapse is proposed for removal only when
//! `compute_synapse_removal_gain` predicts a positive loss reduction, under
//! the `target − output` residual contract (a synapse is harmful when its
//! contribution has the opposite sign from the target's error). The decision
//! tests below call the pure function and run without a GPU.

#![allow(clippy::cast_precision_loss)] // Intentional numeric casts for neural network computation (Issue #873)
use neat_ai_discovery::analysis::samples::HelpfulSample;
use neat_ai_discovery::analysis::synapse::compute_synapse_removal_gain;

/// Build scorer samples for a single synapse into an IDENTITY target with
/// value/activation 0.0 (so `target_value`/`target_activation` are a
/// consistent neuron pair and the activation-domain baseline equals the
/// recorded residual).
fn samples(activation_and_error: &[(f32, f32)]) -> Vec<HelpfulSample> {
    activation_and_error
        .iter()
        .map(|&(activation, error)| HelpfulSample {
            activation,
            avg_error: error,
            target_value: Some(0.0),
            target_activation: Some(0.0),
        })
        .collect()
}

fn removal_gain(samples: &[HelpfulSample], weight: f32) -> f32 {
    let baseline: f32 = samples.iter().map(|s| s.avg_error * s.avg_error).sum();
    compute_synapse_removal_gain(samples, weight, baseline, Some("IDENTITY")).0
}

/// Issue #416 / #2597: every proposed removal must have a positive predicted
/// gain. A harmful synapse under `target − output`: the contribution sign is
/// opposite to the error sign (the synapse pushes the output away from the
/// target).
#[test]
fn test_harmful_synapse_candidates_have_positive_expected_gain() {
    // Error positive (output too low) while the contribution (weight −1.0 ×
    // positive activation) is negative — pushing output further down.
    let mut data = Vec::new();
    for i in 0..50 {
        let activation = 0.5 + (i as f32 * 0.01);
        let error = 0.3 + (i as f32 * 0.005);
        data.push((activation, error));
    }
    let gain = removal_gain(&samples(&data), -1.0);
    assert!(
        gain > 0.0,
        "removing a harmful synapse must predict a positive gain, got {gain}"
    );
}

/// Issue #416 / #2597: a helpful synapse must NOT be proposed — its removal
/// gain is non-positive. Helpful under `target − output`: the contribution
/// sign is opposite to the error sign's negation (it pushes the output
/// toward the target).
#[test]
fn test_helpful_synapse_is_not_marked_as_harmful() {
    // Error positive (output too low) while the contribution (weight +1.0 ×
    // positive activation) is positive — pushing output up toward target.
    let mut data = Vec::new();
    for i in 0..50 {
        let activation = 0.5 + (i as f32 * 0.01);
        let error = 0.3 + (i as f32 * 0.005);
        data.push((activation, error));
    }
    let gain = removal_gain(&samples(&data), 1.0);
    assert!(
        gain <= 0.0,
        "removing a helpful synapse must not predict a positive gain, got {gain}"
    );
}

/// Issue #416 / #2597: mixed scenario — only the truly harmful synapse has a
/// positive predicted removal gain.
#[test]
fn test_mixed_helpful_and_harmful_synapses() {
    let mut data = Vec::new();
    for i in 0..50 {
        // Error positive: output too low.
        let error = 0.3 + (i as f32 * 0.005);
        let activation = 0.5 + (i as f32 * 0.01);
        data.push((activation, error));
    }

    // Weight −1.0: contribution negative, opposite the positive errors.
    let harmful_gain = removal_gain(&samples(&data), -1.0);
    // Weight +1.0: contribution positive, same sign as the errors.
    let helpful_gain = removal_gain(&samples(&data), 1.0);

    assert!(
        harmful_gain > 0.0,
        "the harmful synapse must have a positive removal gain, got {harmful_gain}"
    );
    assert!(
        helpful_gain <= 0.0,
        "the helpful synapse must not have a positive removal gain, got {helpful_gain}"
    );
}
