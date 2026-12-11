//! Issue #927: Verify remove-synapse discovery for harmful connections.
//!
//! Scenario (inverse of add-synapse — the cripple adds a harmful synapse):
//! ```text
//! Whole creature (no harmful synapse):
//!   input-0 --(1.0)--> hidden-A (RELU) --(1.0)--> output-0
//!   input-1 --(1.0)--> hidden-B (TANH) --(1.0)--> output-0
//!
//! Crippled creature (harmful cross-connection added):
//!   input-0 --(1.0)--> hidden-A (RELU) --(1.0)--> output-0
//!   input-1 --(1.0)--> hidden-B (TANH) --(1.0)--> output-0
//!                       hidden-A --(-2.0)--> hidden-B   <-- harmful synapse
//! ```
//!
//! Issue #2597: the removal decision now comes from the shared loss-aware
//! scorer (`compute_synapse_removal_gain`), and the records carry the
//! value-domain residual `target − output` (the contract in
//! `docs/COST_FUNCTION_NOTES.md` that the #2596 study confirmed). The
//! decision tests below call the pure function and run without a GPU; one
//! end-to-end test through `analyze_synapses` remains for GPU hosts.

#![allow(clippy::cast_precision_loss)] // Intentional numeric casts for neural network computation (Issue #873)

use neat_ai_discovery::analysis::synapse::compute_synapse_removal_gain;
use neat_ai_discovery::analysis::{GpuAnalyzer, analyze_synapses};
use neat_ai_discovery::parquet_format::write_records_to_parquet;
use neat_ai_discovery::types::DiscoverRecord;
use neat_ai_discovery::{AnalyzeSynapsesInput, CreatureJson, NeuronJson, SynapseJson};
use tempfile::NamedTempFile;

/// Build the "crippled" creature with the harmful cross-connection.
///
/// Note: hidden-A must appear before hidden-B in the neuron list because
/// there is a synapse from hidden-A to hidden-B (forward-only ordering).
fn create_crippled_creature() -> CreatureJson {
    CreatureJson {
        input: 2,
        output: 1,
        neurons: vec![
            NeuronJson {
                uuid: "hidden-A".to_string(),
                neuron_type: "hidden".to_string(),
                squash: "RELU".to_string(),
                bias: 0.0,
            },
            NeuronJson {
                uuid: "hidden-B".to_string(),
                neuron_type: "hidden".to_string(),
                squash: "TANH".to_string(),
                bias: 0.0,
            },
            NeuronJson {
                uuid: "output-0".to_string(),
                neuron_type: "output".to_string(),
                squash: "IDENTITY".to_string(),
                bias: 0.0,
            },
        ],
        synapses: vec![
            SynapseJson {
                from_uuid: "input-0".to_string(),
                to_uuid: "hidden-A".to_string(),
                weight: 1.0,
                synapse_type: None,
            },
            SynapseJson {
                from_uuid: "input-1".to_string(),
                to_uuid: "hidden-B".to_string(),
                weight: 1.0,
                synapse_type: None,
            },
            SynapseJson {
                from_uuid: "hidden-A".to_string(),
                to_uuid: "output-0".to_string(),
                weight: 1.0,
                synapse_type: None,
            },
            SynapseJson {
                from_uuid: "hidden-B".to_string(),
                to_uuid: "output-0".to_string(),
                weight: 1.0,
                synapse_type: None,
            },
            // The harmful cross-connection
            SynapseJson {
                from_uuid: "hidden-A".to_string(),
                to_uuid: "hidden-B".to_string(),
                weight: -2.0,
                synapse_type: None,
            },
        ],
    }
}

/// Simulate the crippled creature's forward pass and generate records under
/// the residual contract `target − output`: the whole creature is the target
/// basis, so each crippled neuron's error is `whole_activation −
/// crippled_activation`, backpropagated linearly (the fixture rule of
/// `tests/removal_fixtures`). Removing the harmful synapse restores the whole
/// creature, so every hidden-B error goes to zero and the removal gain is
/// positive.
fn generate_harmful_synapse_records() -> Vec<DiscoverRecord> {
    let mut records = Vec::new();

    for obs in 0..200u32 {
        // Vary inputs to create diverse activation patterns
        let phase = obs as f32 / 200.0 * std::f32::consts::PI * 4.0;
        let input_0_val = (0.5 + 0.4 * phase.sin()).max(0.0); // Keep positive for RELU clarity
        let input_1_val = 0.4 + 0.3 * (phase * 1.3).cos();

        // --- hidden-A: RELU(input-0 * 1.0) --- same in both creatures
        let hidden_a_value = input_0_val * 1.0;
        let hidden_a_activation = hidden_a_value.max(0.0); // RELU

        // --- Whole creature (target basis, no harmful synapse) ---
        let hidden_b_whole_value = input_1_val * 1.0;
        let hidden_b_whole_activation = hidden_b_whole_value.tanh();

        // --- Crippled creature (with harmful synapse hidden-A → hidden-B, weight -2.0) ---
        let hidden_b_crippled_value = input_1_val * 1.0 + hidden_a_activation * (-2.0);
        let hidden_b_crippled_activation = hidden_b_crippled_value.tanh();

        let output_whole = hidden_a_activation + hidden_b_whole_activation;
        let output_crippled = hidden_a_activation + hidden_b_crippled_activation;

        // Error = target − output (Issue #2597 residual contract).
        let output_error = output_whole - output_crippled;

        // Linearised backprop through weight 1.0.
        let hidden_b_error = output_error * 1.0;
        // hidden-A error: backprop through both output (weight 1.0) and
        // hidden-B (weight -2.0).
        let hidden_a_error = output_error * 1.0 + hidden_b_error * (-2.0);

        // --- Create records for the crippled creature ---
        records.push(DiscoverRecord::new(
            obs,
            "input-0".to_string(),
            Some(input_0_val),
            input_0_val,
            vec![0.0],
        ));
        records.push(DiscoverRecord::new(
            obs,
            "input-1".to_string(),
            Some(input_1_val),
            input_1_val,
            vec![0.0],
        ));

        records.push(DiscoverRecord::new(
            obs,
            "hidden-A".to_string(),
            Some(hidden_a_value),
            hidden_a_activation,
            vec![hidden_a_error],
        ));

        records.push(DiscoverRecord::new(
            obs,
            "hidden-B".to_string(),
            Some(hidden_b_crippled_value),
            hidden_b_crippled_activation,
            vec![hidden_b_error],
        ));

        records.push(DiscoverRecord::new(
            obs,
            "output-0".to_string(),
            Some(output_crippled),
            output_crippled,
            vec![output_error],
        ));
    }

    records
}

/// Build the scorer's samples for the harmful hidden-A → hidden-B synapse
/// the same way the pipeline does: match source records against the target's
/// records by `obs_index`, with the target's error per obs as `avg_error`.
fn samples_for_cross_connection(
    records: &[DiscoverRecord],
) -> Vec<neat_ai_discovery::analysis::samples::HelpfulSample> {
    use neat_ai_discovery::analysis::samples::HelpfulSample;

    let target: std::collections::HashMap<u32, &DiscoverRecord> = records
        .iter()
        .filter(|r| r.neuron_uuid == "hidden-B")
        .map(|r| (r.obs_index, r))
        .collect();

    records
        .iter()
        .filter(|r| r.neuron_uuid == "hidden-A")
        .filter_map(|source| {
            let target = target.get(&source.obs_index)?;
            Some(HelpfulSample {
                activation: source.activation,
                avg_error: target.errors.first().copied().unwrap_or(0.0),
                target_value: target.value,
                target_activation: Some(target.activation),
            })
        })
        .collect()
}

/// Issue #927 / #2597: the removal decision for the harmful cross-connection
/// is positive under the `target − output` residual contract. Pure function,
/// no GPU.
#[test]
fn test_remove_harmful_synapse_decision_is_positive() {
    let records = generate_harmful_synapse_records();
    let samples = samples_for_cross_connection(&records);
    let baseline: f32 = samples.iter().map(|s| s.avg_error * s.avg_error).sum();

    let (gain, improved, worsened, total, _) =
        compute_synapse_removal_gain(&samples, -2.0, baseline, Some("TANH"));

    assert!(
        gain > 0.0,
        "removing the harmful hidden-A -> hidden-B synapse must predict a \
         positive loss reduction, got {gain}"
    );
    // Removal restores the whole creature, so the majority of samples improve.
    assert!(
        improved > worsened,
        "removal should improve more samples than it worsens: {improved} vs {worsened}"
    );
    assert_eq!(total, 200);
}

/// Issue #927 / #2597: the harmful cross-connection must be emitted with a
/// positive predicted gain while a *helpful* candidate (the same samples
/// with the weight sign flipped, i.e. the synapse pushing the right way) is
/// not proposed. Pure function, no GPU.
#[test]
fn test_helpful_direction_is_not_proposed() {
    let records = generate_harmful_synapse_records();
    let samples = samples_for_cross_connection(&records);
    let baseline: f32 = samples.iter().map(|s| s.avg_error * s.avg_error).sum();

    let (harmful_gain, _, _, _, _) =
        compute_synapse_removal_gain(&samples, -2.0, baseline, Some("TANH"));
    let (helpful_gain, _, _, _, _) =
        compute_synapse_removal_gain(&samples, 2.0, baseline, Some("TANH"));

    assert!(
        harmful_gain > 0.0,
        "the harmful weight must yield a positive removal gain, got {harmful_gain}"
    );
    assert!(
        helpful_gain <= harmful_gain,
        "the helpful-direction weight must not rank above the harmful one: \
         {helpful_gain} vs {harmful_gain}"
    );
}

/// Issue #927: end-to-end through `analyze_synapses` on GPU hosts — the
/// harmful cross-connection appears as a removal candidate with positive
/// gain.
#[test]
fn test_remove_harmful_synapse_end_to_end() {
    if !GpuAnalyzer::gpu_is_available() {
        eprintln!("Skipping test: no GPU available");
        return;
    }

    let creature = create_crippled_creature();
    let records = generate_harmful_synapse_records();

    let temp_file = NamedTempFile::new().unwrap();
    let parquet_path = temp_file.path().to_str().unwrap();
    write_records_to_parquet(parquet_path, &records).unwrap();

    let input = AnalyzeSynapsesInput {
        parquet_file: parquet_path.to_string(),
        creature,
        focus_neurons: vec!["output-0".to_string(), "hidden-B".to_string()],
        max_candidates: Some(100),
        analysis_deadline_ms: Some(30000),
        random_seed: None,
        temperature: 1.0,
        failure_cache: None,
        discovery_outcome_log: None,
    };

    let result = analyze_synapses(&input).expect("Analysis should succeed");

    let found_in_harmful = result.harmful_synapses.iter().any(|c| {
        c.from_neuron_uuid == "hidden-A"
            && c.to_neuron_uuid == "hidden-B"
            && c.expected_creature_score_gain > 0.0
    });

    let found_in_coordinated = result.coordinated_structural_candidates.iter().any(|c| {
        c.operations.iter().any(|op| {
            matches!(op,
                neat_ai_discovery::CoordinatedStructuralOpJson::RemoveSynapse {
                    from_neuron_uuid, to_neuron_uuid
                } if from_neuron_uuid == "hidden-A" && to_neuron_uuid == "hidden-B"
            )
        }) && c.expected_creature_score_gain > 0.0
    });

    assert!(
        found_in_harmful || found_in_coordinated,
        "Discovery should identify the harmful hidden-A -> hidden-B synapse \
         (weight -2.0) for removal. Found neither in harmful_synapses nor in \
         coordinated_structural_candidates."
    );

    if let Some(candidate) = result
        .harmful_synapses
        .iter()
        .find(|c| c.from_neuron_uuid == "hidden-A" && c.to_neuron_uuid == "hidden-B")
    {
        assert!(
            candidate.expected_creature_score_gain > 0.0,
            "Removing the harmful synapse should improve the creature's score, got {:.6}",
            candidate.expected_creature_score_gain
        );
        assert!(
            candidate.expected_creature_error_reduction > 0.0,
            "Removing the harmful synapse should reduce error, got {:.6}",
            candidate.expected_creature_error_reduction
        );
    }
}
