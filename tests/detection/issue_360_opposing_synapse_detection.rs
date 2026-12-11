//! Tests for Issue #360: Opposing Synapse Detection.
//!
//! Opposing synapses are synapses whose contribution pushes the output away
//! from the target. Issue #2599 moved the decision from the Pearson
//! correlation rule to the shared loss-aware scorer
//! (`compute_synapse_removal_gain`): under the recorded `target − output`
//! residual, a synapse is opposing when its contribution has the opposite
//! sign from the target's error, and the recommended edit (remove or flip)
//! is whichever the scorer predicts lowers loss more.
//!
//! ## TDD Plan
//! 1. Verify detection of a synapse whose contribution opposes the error
//! 2. Verify a helpful synapse (contribution reduces the error) is not flagged
//! 3. Verify hidden-target synapses are not analysed (only output targets)
//! 4. Verify insufficient samples are excluded
//! 5. Verify removal is recommended when it predicts at least the flip's gain
//! 6. Verify a flip is recommended when it predicts more gain than removal
//! 7. Verify coordinated candidate conversion produces the correct operation
//! 8. Verify an empty synapse list produces no candidates
//! 9. Verify missing source neuron records are handled
//! 10. Verify missing target neuron records are handled
//! 11. Verify dormant synapses (low mean contribution) are excluded
//! 12. Verify multiple opposing synapses are all detected, best gain first
//! 13. Verify estimated improvement is always positive
//! 14. Verify coordinated candidates are sorted by gain with one operation each
//! 15. Verify exactly the minimum sample count (20) is accepted, 19 rejected
//! 16. Verify empty records produce no candidates
//! 17. Verify a negative-weight opposing synapse is detected
//! 18. Verify conversion of an empty candidate list is empty
//! 19. Verify the correlation is diagnostic only — zero correlation does not gate

#![allow(clippy::cast_precision_loss)] // Intentional numeric casts for GPU/neural network computation (Issue #873)
use neat_ai_discovery::analysis::detection::opposing_synapse::{
    detect_opposing_synapses, opposing_synapses_to_coordinated_candidates,
};
use neat_ai_discovery::types::DiscoverRecord;
use neat_ai_discovery::{CoordinatedStructuralOpJson, CreatureJson, NeuronJson, SynapseJson};

/// Helper: create a `DiscoverRecord` for an IDENTITY neuron (value ==
/// activation, so the activation-domain baseline equals the recorded
/// residual).
fn make_record(
    neuron_uuid: &str,
    obs_index: u32,
    activation: f32,
    errors: Vec<f32>,
) -> DiscoverRecord {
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

/// Helper: build a `NeuronJson`.
fn neuron(uuid: &str, neuron_type: &str) -> NeuronJson {
    NeuronJson {
        uuid: uuid.to_string(),
        neuron_type: neuron_type.to_string(),
        squash: "IDENTITY".to_string(),
        bias: 0.0,
    }
}

/// Helper: build a `SynapseJson`.
fn synapse(from: &str, to: &str, weight: f32) -> SynapseJson {
    SynapseJson {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        synapse_type: None,
    }
}

/// Helper: generate source + target records whose recorded residual is
/// `factor × (weight × activation) + offset`. A **negative** factor makes
/// the contribution oppose the residual (harmful under `target − output`);
/// a positive factor makes it helpful.
fn make_opposing_records(
    source_uuid: &str,
    target_uuid: &str,
    weight: f32,
    count: u32,
    factor: f32,
    offset: f32,
) -> (Vec<DiscoverRecord>, Vec<DiscoverRecord>) {
    let source_records: Vec<DiscoverRecord> = (0..count)
        .map(|i| {
            let activation = (i as f32 - count as f32 / 2.0) / (count as f32 / 2.0);
            make_record(source_uuid, i, activation, vec![])
        })
        .collect();

    let target_records: Vec<DiscoverRecord> = (0..count)
        .map(|i| {
            let activation = (i as f32 - count as f32 / 2.0) / (count as f32 / 2.0);
            let contribution = weight * activation;
            let error = factor * contribution + offset;
            make_record(target_uuid, i, activation, vec![error])
        })
        .collect();

    (source_records, target_records)
}

// ---------------------------------------------------------------------------
// Test 1: A synapse whose contribution opposes the residual is detected.
// ---------------------------------------------------------------------------
#[test]
fn test_opposing_synapse_detects_opposing_synapse() {
    let creature = make_creature(
        vec![neuron("input-1", "input"), neuron("output-1", "output")],
        vec![synapse("input-1", "output-1", 0.5)],
    );

    // Negative factor: contribution sign opposes the residual sign.
    let (input_records, output_records) =
        make_opposing_records("input-1", "output-1", 0.5, 100, -0.8, 0.1);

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
    assert!(
        c.estimated_improvement > 0.0,
        "Estimated improvement should be positive: got {}",
        c.estimated_improvement
    );
}

// ---------------------------------------------------------------------------
// Test 2: A helpful synapse (contribution reduces the residual) is NOT flagged.
// ---------------------------------------------------------------------------
#[test]
fn test_opposing_synapse_helpful_synapse_not_flagged() {
    let creature = make_creature(
        vec![neuron("input-1", "input"), neuron("output-1", "output")],
        vec![synapse("input-1", "output-1", 0.5)],
    );

    // Positive factor → contribution and residual share a sign → helpful.
    let (input_records, output_records) =
        make_opposing_records("input-1", "output-1", 0.5, 100, 0.8, 0.1);

    let candidates = detect_opposing_synapses(
        &creature,
        &[
            ("input-1".to_string(), input_records),
            ("output-1".to_string(), output_records),
        ],
    );

    assert!(
        candidates.is_empty(),
        "Helpful synapse should not be flagged as opposing"
    );
}

// ---------------------------------------------------------------------------
// Test 3: Hidden-to-hidden synapses are not analysed (only output targets).
// ---------------------------------------------------------------------------
#[test]
fn test_opposing_synapse_hidden_target_synapses_not_analysed() {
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
        .map(|i| {
            let activation = (i as f32 - 50.0) / 50.0;
            make_record("input-1", i, activation, vec![])
        })
        .collect();

    let hidden_records: Vec<DiscoverRecord> = (0..100)
        .map(|i| {
            let activation = (i as f32 - 50.0) / 50.0;
            let error = -activation * 0.5; // Would be opposing if analysed
            make_record("hidden-1", i, activation, vec![error])
        })
        .collect();

    let output_records: Vec<DiscoverRecord> = (0..100)
        .map(|i| make_record("output-1", i, 0.0, vec![0.01]))
        .collect();

    let candidates = detect_opposing_synapses(
        &creature,
        &[
            ("input-1".to_string(), input_records),
            ("hidden-1".to_string(), hidden_records),
            ("output-1".to_string(), output_records),
        ],
    );

    let non_output_targets: Vec<_> = candidates
        .iter()
        .filter(|c| c.to_neuron_uuid == "hidden-1")
        .collect();
    assert!(
        non_output_targets.is_empty(),
        "Should not analyse synapses targeting hidden neurons"
    );
}

// ---------------------------------------------------------------------------
// Test 4: Insufficient samples should not trigger detection.
// ---------------------------------------------------------------------------
#[test]
fn test_opposing_synapse_insufficient_samples_not_flagged() {
    let creature = make_creature(
        vec![neuron("input-1", "input"), neuron("output-1", "output")],
        vec![synapse("input-1", "output-1", 0.5)],
    );

    let input_records: Vec<DiscoverRecord> = (0..5)
        .map(|i| make_record("input-1", i, 0.5, vec![]))
        .collect();

    let output_records: Vec<DiscoverRecord> = (0..5)
        .map(|i| make_record("output-1", i, 0.0, vec![0.5]))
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
        "Too few samples should not trigger detection"
    );
}

// ---------------------------------------------------------------------------
// Test 5: Removal is recommended when its predicted gain is at least the
// flip's.
// ---------------------------------------------------------------------------
#[test]
fn test_opposing_synapse_strongly_opposing_recommends_removal() {
    let creature = make_creature(
        vec![neuron("input-1", "input"), neuron("output-1", "output")],
        vec![synapse("input-1", "output-1", 0.5)],
    );

    // Strong opposition with a small offset: removal restores e ≈ 0.1 while
    // a flip overshoots to e ≈ 0.1 + 0.6·act.
    let (input_records, output_records) =
        make_opposing_records("input-1", "output-1", 0.5, 100, -1.0, 0.05);

    let candidates = detect_opposing_synapses(
        &creature,
        &[
            ("input-1".to_string(), input_records),
            ("output-1".to_string(), output_records),
        ],
    );

    assert!(!candidates.is_empty(), "Should detect opposing synapse");
    assert!(
        candidates[0].recommend_removal,
        "Removal should be recommended when its gain is at least the flip's"
    );

    let coordinated = opposing_synapses_to_coordinated_candidates(&candidates);
    assert!(!coordinated.is_empty());
    let ops_json = serde_json::to_string(&coordinated[0].operations).unwrap();
    assert!(
        ops_json.contains("removeSynapse"),
        "Should include removeSynapse operation, got: {ops_json}"
    );
}

// ---------------------------------------------------------------------------
// Test 6: A flip is recommended when it predicts more gain than removal.
// ---------------------------------------------------------------------------
#[test]
fn test_moderately_opposing_recommends_weight_flip() {
    let creature = make_creature(
        vec![neuron("input-1", "input"), neuron("output-1", "output")],
        vec![synapse("input-1", "output-1", -0.5)],
    );

    // Mild opposition: contribution −0.5 opposes the residual +1.0, and
    // |c| = 0.5 < |e| = 1.0, so flipping cancels the residual exactly (gain
    // 1.0) while removal only halves it (gain 0.75).
    let input_records: Vec<DiscoverRecord> = (0..100)
        .map(|i| make_record("input-1", i, 1.0, vec![]))
        .collect();
    let output_records: Vec<DiscoverRecord> = (0..100)
        .map(|i| make_record("output-1", i, -0.5, vec![1.0]))
        .collect();

    let candidates = detect_opposing_synapses(
        &creature,
        &[
            ("input-1".to_string(), input_records),
            ("output-1".to_string(), output_records),
        ],
    );

    assert_eq!(candidates.len(), 1, "Should detect one opposing synapse");
    assert!(
        !candidates[0].recommend_removal,
        "The flip must be recommended when it predicts more gain"
    );

    let coordinated = opposing_synapses_to_coordinated_candidates(&candidates);
    assert_eq!(coordinated.len(), 1);
    let ops_json = serde_json::to_string(&coordinated[0].operations).unwrap();
    assert!(
        ops_json.contains("setWeight"),
        "Should include setWeight operation, got: {ops_json}"
    );
    match &coordinated[0].operations[0] {
        CoordinatedStructuralOpJson::SetWeight { weight, .. } => {
            assert_eq!(*weight, 0.5, "The flip must negate the weight");
        }
        other => panic!("Expected setWeight, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Test 7: Coordinated candidate conversion produces correct operations.
// ---------------------------------------------------------------------------
#[test]
fn test_opposing_synapse_coordinated_candidate_conversion() {
    let creature = make_creature(
        vec![neuron("input-1", "input"), neuron("output-1", "output")],
        vec![synapse("input-1", "output-1", 0.5)],
    );

    let (input_records, output_records) =
        make_opposing_records("input-1", "output-1", 0.5, 100, -0.8, 0.1);

    let candidates = detect_opposing_synapses(
        &creature,
        &[
            ("input-1".to_string(), input_records),
            ("output-1".to_string(), output_records),
        ],
    );
    assert!(!candidates.is_empty(), "Should detect opposing synapse");

    let coordinated = opposing_synapses_to_coordinated_candidates(&candidates);
    assert!(
        !coordinated.is_empty(),
        "Should produce coordinated candidates"
    );

    let c = &coordinated[0];
    assert!(c.expected_creature_score_gain > 0.0);
    assert!(
        (c.expected_creature_score_gain - candidates[0].estimated_improvement).abs() < 1e-6,
        "The candidate gain must be the owner's prediction, no extra discount"
    );
    assert!(c.comment.is_some(), "Should have a comment");

    let ops_json = serde_json::to_string(&c.operations).unwrap();
    assert!(
        ops_json.contains("removeSynapse") || ops_json.contains("setWeight"),
        "Should include removeSynapse or setWeight operation, got: {ops_json}"
    );
}

// ---------------------------------------------------------------------------
// Test 8: Empty synapse list produces no candidates.
// ---------------------------------------------------------------------------
#[test]
fn test_opposing_synapse_empty_synapses_no_candidates() {
    let creature = make_creature(
        vec![neuron("input-1", "input"), neuron("output-1", "output")],
        vec![], // No synapses
    );

    let records: Vec<DiscoverRecord> = (0..100)
        .map(|i| make_record("input-1", i, 0.5, vec![]))
        .collect();

    let candidates = detect_opposing_synapses(&creature, &[("input-1".to_string(), records)]);

    assert!(
        candidates.is_empty(),
        "No synapses should produce no candidates"
    );
}

// ---------------------------------------------------------------------------
// Test 9: Missing source neuron records are handled gracefully.
// ---------------------------------------------------------------------------
#[test]
fn test_opposing_synapse_missing_source_records_handled() {
    let creature = make_creature(
        vec![neuron("input-1", "input"), neuron("output-1", "output")],
        vec![synapse("input-1", "output-1", 0.5)],
    );

    // Only provide records for the output neuron, not the source
    let output_records: Vec<DiscoverRecord> = (0..100)
        .map(|i| make_record("output-1", i, 0.0, vec![0.5]))
        .collect();

    let candidates =
        detect_opposing_synapses(&creature, &[("output-1".to_string(), output_records)]);

    assert!(
        candidates.is_empty(),
        "Missing source records should not produce candidates"
    );
}

// ---------------------------------------------------------------------------
// Test 10: Missing target neuron records are handled gracefully.
// ---------------------------------------------------------------------------
#[test]
fn test_missing_target_records_handled() {
    let creature = make_creature(
        vec![neuron("input-1", "input"), neuron("output-1", "output")],
        vec![synapse("input-1", "output-1", 0.5)],
    );

    // Only provide records for the source neuron, not the target
    let input_records: Vec<DiscoverRecord> = (0..100)
        .map(|i| make_record("input-1", i, 0.5, vec![]))
        .collect();

    let candidates = detect_opposing_synapses(&creature, &[("input-1".to_string(), input_records)]);

    assert!(
        candidates.is_empty(),
        "Missing target records should not produce candidates"
    );
}

// ---------------------------------------------------------------------------
// Test 11: Dormant synapse (low contribution) is excluded from opposing
// detection — the eligibility screen is unchanged (Issue #2599).
// ---------------------------------------------------------------------------
#[test]
fn test_dormant_synapse_excluded() {
    let creature = make_creature(
        vec![neuron("input-1", "input"), neuron("output-1", "output")],
        vec![synapse("input-1", "output-1", 0.0001)],
    );

    let input_records: Vec<DiscoverRecord> = (0..100)
        .map(|i| make_record("input-1", i, 0.5, vec![]))
        .collect();
    let output_records: Vec<DiscoverRecord> = (0..100)
        .map(|i| make_record("output-1", i, 0.0, vec![-0.5]))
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
        "A dormant synapse must be excluded by the contribution screen"
    );
}

// ---------------------------------------------------------------------------
// Test 12: Multiple opposing synapses are all detected, best gain first.
// ---------------------------------------------------------------------------
#[test]
fn test_multiple_opposing_synapses_detected_and_sorted() {
    let creature = make_creature(
        vec![
            neuron("input-1", "input"),
            neuron("input-2", "input"),
            neuron("output-1", "output"),
        ],
        vec![
            synapse("input-1", "output-1", -0.5), // Strong harm
            synapse("input-2", "output-1", -0.5), // Milder harm
        ],
    );

    // input-1: |c| = 0.5, residual +1.0 (mild: flip wins, gain 1.0).
    // input-2: |c| = 0.75, residual +1.0 (removal wins, gain 0.9375).
    let input1_records: Vec<DiscoverRecord> = (0..100)
        .map(|i| make_record("input-1", i, 1.0, vec![]))
        .collect();
    let input2_records: Vec<DiscoverRecord> = (0..100)
        .map(|i| make_record("input-2", i, 1.5, vec![]))
        .collect();
    let output_records: Vec<DiscoverRecord> = (0..100)
        .map(|i| make_record("output-1", i, 0.0, vec![1.0]))
        .collect();

    let candidates = detect_opposing_synapses(
        &creature,
        &[
            ("input-1".to_string(), input1_records),
            ("input-2".to_string(), input2_records),
            ("output-1".to_string(), output_records),
        ],
    );

    assert_eq!(candidates.len(), 2, "Both opposing synapses detected");
    assert!(
        candidates[0].estimated_improvement >= candidates[1].estimated_improvement,
        "Candidates must be sorted by estimated improvement (best first)"
    );
    assert!(
        candidates[0].from_neuron_uuid == "input-1",
        "The flip (input-1, gain 1.0) must rank above removal (input-2, gain 0.9375)"
    );
}

// ---------------------------------------------------------------------------
// Test 13: Estimated improvement is always positive.
// ---------------------------------------------------------------------------
#[test]
fn test_estimated_improvement_always_positive() {
    let creature = make_creature(
        vec![neuron("input-1", "input"), neuron("output-1", "output")],
        vec![synapse("input-1", "output-1", 0.5)],
    );

    let (input_records, output_records) =
        make_opposing_records("input-1", "output-1", 0.5, 100, -0.8, 0.1);

    let candidates = detect_opposing_synapses(
        &creature,
        &[
            ("input-1".to_string(), input_records),
            ("output-1".to_string(), output_records),
        ],
    );

    for c in &candidates {
        assert!(
            c.estimated_improvement > 0.0,
            "Estimated improvement must be positive: got {}",
            c.estimated_improvement
        );
    }
}

// ---------------------------------------------------------------------------
// Test 14: Coordinated candidates are sorted by gain with one operation each.
// ---------------------------------------------------------------------------
#[test]
fn test_coordinated_candidates_sorted_with_single_operation() {
    let creature = make_creature(
        vec![
            neuron("input-1", "input"),
            neuron("input-2", "input"),
            neuron("output-1", "output"),
        ],
        vec![
            synapse("input-1", "output-1", -0.5),
            synapse("input-2", "output-1", -0.5),
        ],
    );

    let input1_records: Vec<DiscoverRecord> = (0..100)
        .map(|i| make_record("input-1", i, 1.0, vec![]))
        .collect();
    let input2_records: Vec<DiscoverRecord> = (0..100)
        .map(|i| make_record("input-2", i, 1.5, vec![]))
        .collect();
    let output_records: Vec<DiscoverRecord> = (0..100)
        .map(|i| make_record("output-1", i, 0.0, vec![1.0]))
        .collect();

    let candidates = detect_opposing_synapses(
        &creature,
        &[
            ("input-1".to_string(), input1_records),
            ("input-2".to_string(), input2_records),
            ("output-1".to_string(), output_records),
        ],
    );

    let coordinated = opposing_synapses_to_coordinated_candidates(&candidates);
    assert_eq!(coordinated.len(), 2);
    for pair in coordinated.windows(2) {
        assert!(
            pair[0].expected_creature_score_gain >= pair[1].expected_creature_score_gain,
            "Coordinated candidates must be sorted by expected score gain"
        );
    }
    for c in &coordinated {
        assert_eq!(
            c.operations.len(),
            1,
            "Each coordinated candidate must have exactly one operation"
        );
    }
}

// ---------------------------------------------------------------------------
// Test 15: Exactly the minimum sample count (20) is accepted; 19 rejected.
// ---------------------------------------------------------------------------
#[test]
fn test_minimum_sample_count_boundary() {
    let creature = make_creature(
        vec![neuron("input-1", "input"), neuron("output-1", "output")],
        vec![synapse("input-1", "output-1", -0.5)],
    );

    let build = |count: u32| -> Vec<_> {
        let input_records: Vec<DiscoverRecord> = (0..count)
            .map(|i| make_record("input-1", i, 1.0, vec![]))
            .collect();
        let output_records: Vec<DiscoverRecord> = (0..count)
            .map(|i| make_record("output-1", i, -0.5, vec![1.0]))
            .collect();
        detect_opposing_synapses(
            &creature,
            &[
                ("input-1".to_string(), input_records),
                ("output-1".to_string(), output_records),
            ],
        )
    };

    // c = −0.5, e = 1.0: mild harm → flip gain 1.0 → detected at 20 samples.
    let at_min = build(20);
    assert!(!at_min.is_empty(), "Exactly 20 samples should be accepted");
    // Below the minimum, the eligibility screen excludes the synapse even
    // though the same data is harmful.
    let below_min = build(19);
    assert!(below_min.is_empty(), "19 samples should be rejected");
}

// ---------------------------------------------------------------------------
// Test 16: Empty records list produces no candidates.
// ---------------------------------------------------------------------------
#[test]
fn test_empty_records_no_candidates() {
    let creature = make_creature(
        vec![neuron("input-1", "input"), neuron("output-1", "output")],
        vec![synapse("input-1", "output-1", 0.5)],
    );

    let empty: Vec<(String, Vec<DiscoverRecord>)> = Vec::new();
    let candidates = detect_opposing_synapses(&creature, &empty);
    assert!(
        candidates.is_empty(),
        "Empty records should produce no candidates"
    );
}

// ---------------------------------------------------------------------------
// Test 17: A negative-weight opposing synapse is detected.
// ---------------------------------------------------------------------------
#[test]
fn test_negative_weight_opposing_synapse_detected() {
    let creature = make_creature(
        vec![neuron("input-1", "input"), neuron("output-1", "output")],
        vec![synapse("input-1", "output-1", -0.5)],
    );

    // Negative weight, positive activation: contribution −0.5 opposes the
    // residual +1.0.
    let input_records: Vec<DiscoverRecord> = (0..100)
        .map(|i| make_record("input-1", i, 1.0, vec![]))
        .collect();
    let output_records: Vec<DiscoverRecord> = (0..100)
        .map(|i| make_record("output-1", i, 0.0, vec![1.0]))
        .collect();

    let candidates = detect_opposing_synapses(
        &creature,
        &[
            ("input-1".to_string(), input_records),
            ("output-1".to_string(), output_records),
        ],
    );

    assert_eq!(
        candidates.len(),
        1,
        "A negative-weight opposing synapse should be detected"
    );
    assert_eq!(candidates[0].weight, -0.5);
}

// ---------------------------------------------------------------------------
// Test 18: Conversion of an empty candidate list is empty.
// ---------------------------------------------------------------------------
#[test]
fn test_empty_candidates_conversion_is_empty() {
    let coordinated = opposing_synapses_to_coordinated_candidates(&[]);
    assert!(coordinated.is_empty(), "Empty conversion should be empty");
}

// ---------------------------------------------------------------------------
// Test 19: The correlation is diagnostic only — a harmful synapse with zero
// correlation is still detected (Issue #2599).
// ---------------------------------------------------------------------------
#[test]
fn test_zero_correlation_does_not_gate() {
    let creature = make_creature(
        vec![neuron("input-1", "input"), neuron("output-1", "output")],
        vec![synapse("input-1", "output-1", -0.5)],
    );

    // Constant contribution → Pearson correlation is exactly 0 (zero
    // variance), yet the scorer still predicts a positive flip gain.
    let input_records: Vec<DiscoverRecord> = (0..100)
        .map(|i| make_record("input-1", i, 1.0, vec![]))
        .collect();
    let output_records: Vec<DiscoverRecord> = (0..100)
        .map(|i| make_record("output-1", i, 0.0, vec![1.0]))
        .collect();

    let candidates = detect_opposing_synapses(
        &creature,
        &[
            ("input-1".to_string(), input_records),
            ("output-1".to_string(), output_records),
        ],
    );

    assert_eq!(
        candidates.len(),
        1,
        "Detection must not require correlation"
    );
    assert_eq!(
        candidates[0].contribution_error_correlation, 0.0,
        "Zero-variance contributions must report a zero correlation"
    );
}
