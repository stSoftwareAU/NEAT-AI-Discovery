//! Opposing synapse detection module (Issue #360).
//!
//! Identifies synapses whose contribution consistently works against error
//! reduction: under the recorded `target − output` residual, a synapse is
//! harmful when its contribution (`weight × source_activation`) has the
//! opposite sign from the target's error.
//!
//! Issue #2599: the detection decision comes from the shared loss-aware
//! scorer ([`compute_synapse_removal_gain`], the single owner added in
//! #2597) — the same units and sign as the harmful-synapse path. The old
//! positive contribution–error correlation rule and the `harm_score × 0.05`
//! estimate are gone. The minimum-sample and minimum-contribution screens
//! remain as *eligibility* gates (they decide whether a synapse is analysed,
//! not which direction is recommended); the Pearson correlation is kept only
//! as a reported diagnostic field.
//!
//! ## Recommended Actions
//!
//! 1. **Remove the synapse**: when the owner predicts a positive gain for
//!    removing it that is at least the predicted gain of flipping it.
//! 2. **Flip the weight sign**: when the owner predicts a larger positive
//!    gain for the flip. Flipping `w → −w` changes the target's input by
//!    `−2·w·act` relative to today (remove `+w·act`, add `−w·act`), which
//!    the owner models as removing a synapse of weight `2w`.
//!
//! Emitted as `CoordinatedStructuralCandidateJson` with `RemoveSynapse` or
//! `SetWeight` operations. See `docs/DISCOVERY_TYPES.md` § "Opposing Synapse
//! Detection" for full documentation.

#![allow(clippy::cast_precision_loss)] // Intentional numeric casts for GPU/neural network computation (Issue #873)
use std::collections::HashMap;

use super::helpers::build_record_map;
use crate::analysis::samples::HelpfulSample;
use crate::analysis::synapse::scoring::compute_synapse_removal_gain;
use crate::types::DiscoverRecord;
use crate::{CoordinatedStructuralCandidateJson, CoordinatedStructuralOpJson, CreatureJson};

// MIN_SAMPLES_FOR_OPPOSING moved to constants.rs (Issue #424)
use crate::analysis::constants::MIN_DISCOVERY_SAMPLE_COUNT as MIN_SAMPLES_FOR_OPPOSING;

/// Minimum mean absolute contribution for the synapse to be considered
/// non-dormant (dormant synapses are handled separately).
const MIN_CONTRIBUTION_FOR_OPPOSING: f32 = 0.01;

/// Result of detecting an opposing synapse.
#[derive(Debug, Clone)]
pub struct OpposingSynapseCandidate {
    /// UUID of the source neuron.
    pub from_neuron_uuid: String,
    /// UUID of the target neuron.
    pub to_neuron_uuid: String,
    /// Current weight of the synapse.
    pub weight: f32,
    /// Pearson correlation between synapse contribution and target error.
    /// Diagnostic only (Issue #2599) — it no longer gates detection.
    pub contribution_error_correlation: f32,
    /// Mean absolute contribution of the synapse.
    pub mean_abs_contribution: f32,
    /// Number of samples analysed.
    pub sample_count: usize,
    /// Whether removing the synapse is recommended (vs. flipping weight).
    pub recommend_removal: bool,
    /// Estimated creature score improvement from fixing this synapse —
    /// the shared scorer's predicted gain of the recommended edit.
    pub estimated_improvement: f32,
}

/// Detect opposing synapses from the creature topology and recorded activations.
///
/// # Arguments
/// * `creature` - The creature's network topology (neurons and synapses).
/// * `neuron_records` - List of `(neuron_uuid, records)` tuples with recorded activations.
///
/// # Returns
/// A list of `OpposingSynapseCandidate` for synapses that oppose error reduction,
/// sorted by estimated improvement (best first).
pub fn detect_opposing_synapses(
    creature: &CreatureJson,
    neuron_records: &[(String, impl AsRef<[DiscoverRecord]>)],
) -> Vec<OpposingSynapseCandidate> {
    // Build records lookup
    let records_map = build_record_map(neuron_records);

    // Build a mapping from obs_index to records for target neurons
    let mut target_error_map: HashMap<&str, HashMap<u32, &DiscoverRecord>> = HashMap::new();
    for (uuid, records) in neuron_records {
        let records = records.as_ref();
        let obs_map: HashMap<u32, &DiscoverRecord> =
            records.iter().map(|r| (r.obs_index, r)).collect();
        target_error_map.insert(uuid.as_str(), obs_map);
    }

    // Identify output neuron UUIDs (primary targets for opposing detection)
    let output_uuids: std::collections::HashSet<&str> = creature
        .neurons
        .iter()
        .filter(|n| n.neuron_type == "output")
        .map(|n| n.uuid.as_str())
        .collect();

    let mut candidates = Vec::with_capacity(creature.synapses.len());

    for synapse in &creature.synapses {
        // Only analyse synapses targeting output neurons (where error is directly measured)
        if !output_uuids.contains(synapse.to_uuid.as_str()) {
            continue;
        }

        // Get source neuron activation records
        let Some(source_records) = records_map.get(synapse.from_uuid.as_str()) else {
            continue;
        };

        if source_records.len() < MIN_SAMPLES_FOR_OPPOSING {
            continue;
        }

        // Get target error records
        let Some(target_obs_map) = target_error_map.get(synapse.to_uuid.as_str()) else {
            continue;
        };

        // Build the scorer's samples exactly like the harmful path
        // (`TargetMap::from_records` semantics: the mean of the target's
        // finite errors per obs), plus the contribution/error series for the
        // diagnostic correlation and the contribution screen.
        let mut samples: Vec<HelpfulSample> = Vec::new();
        let mut contributions: Vec<f32> = Vec::new();
        let mut errors: Vec<f32> = Vec::new();

        for source_record in *source_records {
            if !source_record.activation.is_finite() {
                continue;
            }
            let Some(target_record) = target_obs_map.get(&source_record.obs_index) else {
                continue;
            };
            if target_record.errors.is_empty() || !target_record.activation.is_finite() {
                continue;
            }
            let mut sum = 0.0f32;
            let mut count = 0;
            for error in &target_record.errors {
                if error.is_finite() {
                    sum += *error;
                    count += 1;
                }
            }
            if count == 0 {
                continue;
            }
            let avg_error = sum / count as f32;
            if !avg_error.is_finite() {
                continue;
            }
            let contribution = synapse.weight * source_record.activation;
            samples.push(HelpfulSample {
                activation: source_record.activation,
                avg_error,
                target_value: target_record.value,
                target_activation: Some(target_record.activation),
            });
            contributions.push(contribution);
            errors.push(avg_error);
        }

        if samples.len() < MIN_SAMPLES_FOR_OPPOSING {
            continue;
        }

        // Mean absolute contribution screen (dormant synapses are handled
        // elsewhere). Eligibility only — it does not pick a direction.
        let n = samples.len() as f32;
        let mean_abs_contribution: f32 = contributions.iter().map(|c| c.abs()).sum::<f32>() / n;

        if mean_abs_contribution < MIN_CONTRIBUTION_FOR_OPPOSING {
            continue;
        }

        // Diagnostic only (Issue #2599): kept for reporting, not gating.
        let correlation = pearson_correlation(&contributions, &errors);

        // Issue #2599: the shared loss-aware owner decides. Flipping
        // `w → −w` changes the target input by `−2·w·act`, so the flip gain
        // is the owner's removal prediction for a synapse of weight `2w`.
        let baseline_error_sq: f32 = samples.iter().map(|s| s.avg_error * s.avg_error).sum();
        let target_squash = creature
            .neurons
            .iter()
            .find(|n| n.uuid == synapse.to_uuid)
            .map(|n| n.squash.as_str());

        let (removal_gain, _, _, _, _) = compute_synapse_removal_gain(
            &samples,
            synapse.weight,
            baseline_error_sq,
            target_squash,
        );
        let (flip_gain, _, _, _, _) = compute_synapse_removal_gain(
            &samples,
            2.0 * synapse.weight,
            baseline_error_sq,
            target_squash,
        );

        let (recommend_removal, estimated_improvement) =
            if removal_gain > 0.0 && removal_gain >= flip_gain {
                (true, removal_gain)
            } else if flip_gain > 0.0 && flip_gain > removal_gain {
                (false, flip_gain)
            } else {
                continue;
            };

        candidates.push(OpposingSynapseCandidate {
            from_neuron_uuid: synapse.from_uuid.clone(),
            to_neuron_uuid: synapse.to_uuid.clone(),
            weight: synapse.weight,
            contribution_error_correlation: correlation,
            mean_abs_contribution,
            sample_count: samples.len(),
            recommend_removal,
            estimated_improvement,
        });
    }

    // Sort by estimated improvement (best first)
    candidates.sort_by(|a, b| b.estimated_improvement.total_cmp(&a.estimated_improvement));

    candidates
}

use super::stats::pearson_correlation;

/// Convert opposing synapse candidates into coordinated structural candidates.
///
/// Each opposing synapse produces either:
/// - A `RemoveSynapse` operation (when removal is recommended), or
/// - A `SetWeight` operation with negated weight (when flipping is recommended).
///
/// Issue #2599: the candidate's gain is the owner's predicted gain of the
/// recommended edit, converted exactly like the harmful-synapse path (no
/// separate flip discount).
pub fn opposing_synapses_to_coordinated_candidates(
    candidates: &[OpposingSynapseCandidate],
) -> Vec<CoordinatedStructuralCandidateJson> {
    let mut results = Vec::with_capacity(candidates.len());

    for c in candidates {
        if c.recommend_removal {
            results.push(CoordinatedStructuralCandidateJson {
                remove_neuron_compensation: None,
        constant_neuron_bias_fold: None,
                operations: vec![CoordinatedStructuralOpJson::RemoveSynapse {
                    from_neuron_uuid: c.from_neuron_uuid.clone(),
                    to_neuron_uuid: c.to_neuron_uuid.clone(),
                }],
                expected_creature_score_gain: c.estimated_improvement,
                comment: Some(format!(
                    "Opposing synapse {} → {}: contribution–error correlation {:.3}, weight {:.4} → remove harmful connection",
                    c.from_neuron_uuid, c.to_neuron_uuid, c.contribution_error_correlation, c.weight
                )),
            });
        } else {
            results.push(CoordinatedStructuralCandidateJson {
                remove_neuron_compensation: None,
        constant_neuron_bias_fold: None,
                operations: vec![CoordinatedStructuralOpJson::SetWeight {
                    from_neuron_uuid: c.from_neuron_uuid.clone(),
                    to_neuron_uuid: c.to_neuron_uuid.clone(),
                    weight: -c.weight,
                }],
                expected_creature_score_gain: c.estimated_improvement,
                comment: Some(format!(
                    "Opposing synapse {} → {}: contribution–error correlation {:.3}, weight {:.4} → flip weight sign to reverse harmful direction",
                    c.from_neuron_uuid, c.to_neuron_uuid, c.contribution_error_correlation, c.weight
                )),
            });
        }
    }

    // Sort by expected improvement (best first)
    results.sort_by(|a, b| {
        b.expected_creature_score_gain
            .total_cmp(&a.expected_creature_score_gain)
    });

    results
}
