//! Tests for Issue #356: Detect opposing synapses for removal or weight flip candidates.
//!
//! Issue #2599 moved the detection decision to the shared loss-aware scorer:
//! under the recorded `target − output` residual, an opposing synapse's
//! contribution has the opposite sign from the target's error, and the
//! recommended edit is whichever of removal or flip the scorer predicts
//! lowers loss more.
//!
//! ## TDD Plan
//! 1. Create a test network with an intentionally opposing synapse
//! 2. Verify detection identifies it with correct statistics
//! 3. Verify helpful synapses are not flagged
//! 4. Test coordinated structural candidate conversion (removal vs weight flip)

#![allow(clippy::cast_precision_loss)] // Intentional numeric casts for GPU/neural network computation (Issue #873)
use neat_ai_discovery::analysis::detection::opposing_synapse::{
    detect_opposing_synapses, opposing_synapses_to_coordinated_candidates,
};
use neat_ai_discovery::types::DiscoverRecord;
use neat_ai_discovery::{CoordinatedStructuralOpJson, CreatureJson, NeuronJson, SynapseJson};

/// Helper: create a `DiscoverRecord` for an IDENTITY neuron (value ==
/// activation, so the activation-domain baseline equals the residual).
fn record(neuron_uuid: &str, obs_index: u32, activation: f32, errors: Vec<f32>) -> DiscoverRecord {
    DiscoverRecord {
        obs_index,
        neuron_uuid: neuron_uuid.to_string(),
        value: Some(activation),
        activation,
        errors,
    }
}

/// Helper: build a minimal creature.
fn make_creature(neurons: Vec<NeuronJson>, synapses: Vec<SynapseJson>) -> CreatureJson {
    CreatureJson {
        neurons,
        synapses,
        input: 2,
        output: 1,
    }
}

fn neuron(uuid: &str, neuron_type: &str) -> NeuronJson {
    NeuronJson {
        uuid: uuid.to_string(),
        neuron_type: neuron_type.to_string(),
        squash: "IDENTITY".to_string(),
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

// ---------------------------------------------------------------------------
// Test 1: An opposing synapse is detected with the correct statistics.
// ---------------------------------------------------------------------------
#[test]
fn test_opposing_synapse_356_detects_opposing_synapse() {
    let creature = make_creature(
        vec![neuron("input-1", "input"), neuron("output-1", "output")],
        vec![synapse("input-1", "output-1", 0.5)],
    );

    // Contribution +0.5 opposes the residual −1.0 (output too high, the
    // synapse pushes it higher): harmful under `target − output`.
    let input_records: Vec<DiscoverRecord> = (0..100)
        .map(|i| record("input-1", i, 1.0, vec![]))
        .collect();
    let output_records: Vec<DiscoverRecord> = (0..100)
        .map(|i| record("output-1", i, 0.5, vec![-1.0]))
        .collect();

    let candidates = detect_opposing_synapses(
        &creature,
        &[
            ("input-1".to_string(), input_records),
            ("output-1".to_string(), output_records),
        ],
    );

    assert_eq!(candidates.len(), 1, "Should detect one opposing synapse");
    let c = &candidates[0];
    assert_eq!(c.from_neuron_uuid, "input-1");
    assert_eq!(c.to_neuron_uuid, "output-1");
    assert_eq!(c.weight, 0.5);
    assert_eq!(c.sample_count, 100);
    assert!(
        c.mean_abs_contribution >= 0.01,
        "Contribution is non-dormant"
    );
    assert!(c.estimated_improvement > 0.0);
}

// ---------------------------------------------------------------------------
// Test 2: A helpful synapse is not flagged.
// ---------------------------------------------------------------------------
#[test]
fn test_opposing_synapse_356_helpful_synapse_not_flagged() {
    let creature = make_creature(
        vec![neuron("input-1", "input"), neuron("output-1", "output")],
        vec![synapse("input-1", "output-1", 0.5)],
    );

    // Contribution +0.5 reduces the residual −1.0 (pushes output back down
    // toward target): helpful.
    let input_records: Vec<DiscoverRecord> = (0..100)
        .map(|i| record("input-1", i, -1.0, vec![]))
        .collect();
    let output_records: Vec<DiscoverRecord> = (0..100)
        .map(|i| record("output-1", i, -0.5, vec![-1.0]))
        .collect();

    let candidates = detect_opposing_synapses(
        &creature,
        &[
            ("input-1".to_string(), input_records),
            ("output-1".to_string(), output_records),
        ],
    );

    assert!(
        candidates.is_empty(),
        "A helpful synapse must not be flagged as opposing"
    );
}

// ---------------------------------------------------------------------------
// Test 3: Hidden-target synapses are not analysed.
// ---------------------------------------------------------------------------
#[test]
fn test_opposing_synapse_356_hidden_target_synapses_not_analysed() {
    let creature = make_creature(
        vec![
            neuron("input-1", "input"),
            neuron("hidden-1", "hidden"),
            neuron("output-1", "output"),
        ],
        vec![
            synapse("input-1", "hidden-1", 0.5), // Hidden target — skipped
            synapse("hidden-1", "output-1", 0.3),
        ],
    );

    let input_records: Vec<DiscoverRecord> = (0..100)
        .map(|i| record("input-1", i, 1.0, vec![]))
        .collect();
    let hidden_records: Vec<DiscoverRecord> = (0..100)
        .map(|i| record("hidden-1", i, 0.5, vec![-1.0]))
        .collect();
    let output_records: Vec<DiscoverRecord> = (0..100)
        .map(|i| record("output-1", i, 0.0, vec![0.01]))
        .collect();

    let candidates = detect_opposing_synapses(
        &creature,
        &[
            ("input-1".to_string(), input_records),
            ("hidden-1".to_string(), hidden_records),
            ("output-1".to_string(), output_records),
        ],
    );

    assert!(
        candidates.iter().all(|c| c.to_neuron_uuid != "hidden-1"),
        "Synapses targeting hidden neurons must not be analysed"
    );
}

// ---------------------------------------------------------------------------
// Test 4: Insufficient samples are not flagged.
// ---------------------------------------------------------------------------
#[test]
fn test_opposing_synapse_356_insufficient_samples_not_flagged() {
    let creature = make_creature(
        vec![neuron("input-1", "input"), neuron("output-1", "output")],
        vec![synapse("input-1", "output-1", 0.5)],
    );

    let input_records: Vec<DiscoverRecord> =
        (0..10).map(|i| record("input-1", i, 1.0, vec![])).collect();
    let output_records: Vec<DiscoverRecord> = (0..10)
        .map(|i| record("output-1", i, 0.5, vec![-1.0]))
        .collect();

    let candidates = detect_opposing_synapses(
        &creature,
        &[
            ("input-1".to_string(), input_records),
            ("output-1".to_string(), output_records),
        ],
    );

    assert!(
        candidates.is_empty(),
        "10 samples must not trigger detection"
    );
}

// ---------------------------------------------------------------------------
// Test 5: Coordinated conversion — removal vs weight flip.
// ---------------------------------------------------------------------------
#[test]
fn test_opposing_synapse_356_conversion_removal_and_flip() {
    // Removal case: |c| = 1.0 vs |e| = 1.0 — removal cancels the residual,
    // flip overshoots.
    let removal_creature = make_creature(
        vec![neuron("input-1", "input"), neuron("output-1", "output")],
        vec![synapse("input-1", "output-1", -1.0)],
    );
    let removal_input: Vec<DiscoverRecord> = (0..100)
        .map(|i| record("input-1", i, 1.0, vec![]))
        .collect();
    let removal_output: Vec<DiscoverRecord> = (0..100)
        .map(|i| record("output-1", i, -1.0, vec![1.0]))
        .collect();
    let candidates = detect_opposing_synapses(
        &removal_creature,
        &[
            ("input-1".to_string(), removal_input),
            ("output-1".to_string(), removal_output),
        ],
    );
    assert_eq!(candidates.len(), 1);
    assert!(
        candidates[0].recommend_removal,
        "Removal should be recommended"
    );
    let coordinated = opposing_synapses_to_coordinated_candidates(&candidates);
    assert!(matches!(
        &coordinated[0].operations[0],
        CoordinatedStructuralOpJson::RemoveSynapse { .. }
    ));

    // Flip case: |c| = 0.5 vs |e| = 1.0 — flipping cancels the residual.
    let flip_creature = make_creature(
        vec![neuron("input-1", "input"), neuron("output-1", "output")],
        vec![synapse("input-1", "output-1", -0.5)],
    );
    let flip_input: Vec<DiscoverRecord> = (0..100)
        .map(|i| record("input-1", i, 1.0, vec![]))
        .collect();
    let flip_output: Vec<DiscoverRecord> = (0..100)
        .map(|i| record("output-1", i, -0.5, vec![1.0]))
        .collect();
    let candidates = detect_opposing_synapses(
        &flip_creature,
        &[
            ("input-1".to_string(), flip_input),
            ("output-1".to_string(), flip_output),
        ],
    );
    assert_eq!(candidates.len(), 1);
    assert!(
        !candidates[0].recommend_removal,
        "Flip should be recommended"
    );
    let coordinated = opposing_synapses_to_coordinated_candidates(&candidates);
    match &coordinated[0].operations[0] {
        CoordinatedStructuralOpJson::SetWeight { weight, .. } => assert_eq!(*weight, 0.5),
        other => panic!("Expected setWeight, got {other:?}"),
    }
}
