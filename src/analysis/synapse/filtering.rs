//! Candidate filtering, deduplication, and truncation
//!
//! This module contains functions for truncating combined candidate sets,
//! generating deterministic UUIDs for coordinated candidates, and computing
//! expected gains for replace-synapse-with-neuron operations.

use crate::CandidateSynapseJson;
use crate::analysis::activation::{
    absolute_activation, arctan_activation, bent_identity_activation, bipolar_activation,
    clipped_activation, elu_activation, gelu_activation, hard_tanh_activation, identity_activation,
    logistic_activation, mish_activation, relu6_activation, softplus_activation,
    softsign_activation, tanh_activation,
};
use crate::analysis::cache::RecordCache;
use crate::analysis::diagnostics::TargetMap;
use crate::analysis::samples::EPSILON;
use crate::analysis::utils::top_k::retain_top_by_desc_key;

use super::scoring::{
    compute_activation_improvement_and_count, compute_relu_improvement_and_count,
};

// =============================================================================
// Coordinated Structural Helpers
// =============================================================================

/// Deterministic UUID generator for coordinated structural `addNeuron` operations.
///
/// Hashes component bytes directly using FNV-1a without building an intermediate
/// `String`, eliminating one allocation per candidate (Issue #743).
pub fn deterministic_coordinated_neuron_uuid(
    source_uuid: &str,
    target_uuid: &str,
    squash: &str,
    incoming_weight: f32,
    outgoing_weight: f32,
    bias: f32,
) -> String {
    // FNV-1a 64-bit — hash each component directly with separator bytes
    let mut hash: u64 = 0xcbf29ce484222325;
    for part in &[
        b"replace-synapse-with-neuron" as &[u8],
        source_uuid.as_bytes(),
        target_uuid.as_bytes(),
        squash.as_bytes(),
    ] {
        hash ^= b'|' as u64;
        hash = hash.wrapping_mul(0x100000001b3);
        for &b in *part {
            hash ^= b as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    // Hash floats as their bit representation to avoid formatting entirely
    for val in [incoming_weight, outgoing_weight, bias] {
        hash ^= b'|' as u64;
        hash = hash.wrapping_mul(0x100000001b3);
        for b in val.to_bits().to_le_bytes() {
            hash ^= b as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    format!("coordinated-hidden-{hash:016x}")
}

/// Parameters for computing expected gain when replacing a synapse with a
/// hidden neuron.
pub(crate) struct ReplaceSynapseParams<'a> {
    pub cache: &'a RecordCache,
    pub source_uuid: &'a str,
    pub target_uuid: &'a str,
    pub old_weight: f32,
    pub incoming_weight: f32,
    pub outgoing_weight: f32,
    pub bias: f32,
    pub squash: &'a str,
}

/// Compute expected gain for a coordinated "replace synapse with neuron" group.
///
/// This models the coordinated operation sequence:
/// 1) remove direct synapse (source -> target)
/// 2) add hidden neuron with (source -> newNeuron) and (newNeuron -> target)
pub(crate) fn expected_gain_replace_synapse_with_hidden_neuron(
    params: &ReplaceSynapseParams<'_>,
) -> Option<f32> {
    let from_records_arc = params.cache.get(params.source_uuid).ok()?;
    let target_records_arc = params.cache.get(params.target_uuid).ok()?;
    if from_records_arc.is_empty() || target_records_arc.is_empty() {
        return None;
    }

    let target_map = TargetMap::from_records(target_records_arc.as_ref());
    if target_map.map.is_empty() {
        return None;
    }

    let mut samples = target_map.build_samples_from(from_records_arc.as_ref());
    if samples.is_empty() {
        return None;
    }

    // Adjust baseline errors for the removal of the existing direct synapse.
    for s in &mut samples {
        s.avg_error += params.old_weight * s.activation;
    }

    let total_baseline_error_sq: f32 = samples.iter().map(|s| s.avg_error * s.avg_error).sum();
    if total_baseline_error_sq <= EPSILON {
        return None;
    }

    if params.squash.eq_ignore_ascii_case("ReLU") {
        let (improvement, _improved, _total, _magnitude) = compute_relu_improvement_and_count(
            samples.as_slice(),
            params.incoming_weight,
            params.outgoing_weight,
            params.bias,
            total_baseline_error_sq,
            None, // linear domain
        );
        return Some(improvement);
    }

    // Map squash names to activation functions
    let activation_fn: fn(f32) -> f32 = match params.squash {
        "GELU" => gelu_activation,
        "ELU" => elu_activation,
        "Softplus" => softplus_activation,
        "LOGISTIC" => logistic_activation,
        "TANH" => tanh_activation,
        "IDENTITY" => identity_activation,
        "BIPOLAR" => bipolar_activation,
        "CLIPPED" => clipped_activation,
        "ABSOLUTE" => absolute_activation,
        "Mish" => mish_activation,
        "HARD_TANH" => hard_tanh_activation,
        "Softsign" => softsign_activation,
        "BentIdentity" => bent_identity_activation,
        "Arctan" => arctan_activation,
        "ReLU6" => relu6_activation,
        _ => return None,
    };

    let (improvement, _improved, _total, _magnitude) = compute_activation_improvement_and_count(
        samples.as_slice(),
        params.incoming_weight,
        params.outgoing_weight,
        params.bias,
        activation_fn,
        total_baseline_error_sq,
        None, // linear domain
    );
    Some(improvement)
}

// =============================================================================
// Truncate Combined Synapse Candidate Sets
// =============================================================================

/// Truncate synapse candidate buckets to a global cap, preserving ordering semantics.
///
/// Under the cap the caller's ordering is returned untouched. Over it, `diversify`
/// interleaves the buckets (helpful, harmful, coordinated) so each keeps its own
/// order, while the gain-ranked mode keeps the `limit` highest
/// `expected_creature_score_gain` values across all three buckets, best first.
pub(crate) fn truncate_combined_synapse_candidate_sets(
    helpful: Vec<CandidateSynapseJson>,
    harmful: Vec<CandidateSynapseJson>,
    coordinated: Vec<crate::CoordinatedStructuralCandidateJson>,
    limit: usize,
    diversify: bool,
) -> (
    Vec<CandidateSynapseJson>,
    Vec<CandidateSynapseJson>,
    Vec<crate::CoordinatedStructuralCandidateJson>,
) {
    if limit == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }

    // If we're already under the global cap, keep the caller's ordering exactly.
    let total = helpful.len() + harmful.len() + coordinated.len();
    if total <= limit {
        return (helpful, harmful, coordinated);
    }

    // In diversified mode we intentionally preserve the per-bucket ordering
    if diversify {
        use std::collections::VecDeque;

        let mut helpful_q: VecDeque<CandidateSynapseJson> = VecDeque::from(helpful);
        let mut harmful_q: VecDeque<CandidateSynapseJson> = VecDeque::from(harmful);
        let mut coordinated_q: VecDeque<crate::CoordinatedStructuralCandidateJson> =
            VecDeque::from(coordinated);

        let mut helpful_out = Vec::new();
        let mut harmful_out = Vec::new();
        let mut coordinated_out = Vec::new();

        let mut returned = 0usize;
        while returned < limit {
            let mut progressed = false;

            if let Some(c) = helpful_q.pop_front() {
                helpful_out.push(c);
                returned += 1;
                progressed = true;
                if returned >= limit {
                    break;
                }
            }
            if let Some(c) = harmful_q.pop_front() {
                harmful_out.push(c);
                returned += 1;
                progressed = true;
                if returned >= limit {
                    break;
                }
            }
            if let Some(c) = coordinated_q.pop_front() {
                coordinated_out.push(c);
                returned += 1;
                progressed = true;
                if returned >= limit {
                    break;
                }
            }

            if !progressed {
                break;
            }
        }

        return (helpful_out, harmful_out, coordinated_out);
    }

    enum Any {
        Helpful(CandidateSynapseJson),
        Harmful(CandidateSynapseJson),
        Coordinated(crate::CoordinatedStructuralCandidateJson),
    }

    fn score(item: &Any) -> f32 {
        match item {
            Any::Helpful(c) => c.expected_creature_score_gain,
            Any::Harmful(c) => c.expected_creature_score_gain,
            Any::Coordinated(c) => c.expected_creature_score_gain,
        }
    }

    let mut combined: Vec<Any> = Vec::with_capacity(total);
    combined.extend(helpful.into_iter().map(Any::Helpful));
    combined.extend(harmful.into_iter().map(Any::Harmful));
    combined.extend(coordinated.into_iter().map(Any::Coordinated));

    // The input ordinal (helpful, then harmful, then coordinated) breaks ties exactly as
    // the former stable sort did, including ties between categories (Issue #2615).
    retain_top_by_desc_key(&mut combined, limit, score);

    let mut helpful_out = Vec::new();
    let mut harmful_out = Vec::new();
    let mut coordinated_out = Vec::new();
    for item in combined {
        match item {
            Any::Helpful(c) => helpful_out.push(c),
            Any::Harmful(c) => harmful_out.push(c),
            Any::Coordinated(c) => coordinated_out.push(c),
        }
    }

    (helpful_out, harmful_out, coordinated_out)
}

#[cfg(test)]
mod removal_cap_tests {
    //! Issue #2600: removal candidates are not starved behind additions under
    //! the candidate cap, in both truncation branches.

    use super::truncate_combined_synapse_candidate_sets;
    use crate::CandidateSynapseJson;

    fn harmful(gain: f32) -> CandidateSynapseJson {
        CandidateSynapseJson {
            from_neuron_uuid: "h".to_string(),
            to_neuron_uuid: "output-0".to_string(),
            from_neuron_index: None,
            to_neuron_index: None,
            weight: 1.0,
            target_neuron_impact: 1.0,
            expected_creature_error_reduction: gain,
            expected_creature_score_gain: gain,
            improved_count: 10,
            total_count: 20,
            improvement_magnitude_ratio: Some(0.5),
            target_neuron_stats: None,
            prediction_confidence: 0.5,
            expected_score_gain_confidence_interval: [0.0, 1.0],
            comment: None,
            variant_key: None,
        }
    }

    fn helpful(gain: f32) -> CandidateSynapseJson {
        let mut candidate = harmful(gain);
        candidate.from_neuron_uuid = "a".to_string();
        candidate
    }

    /// Deadline mode: the interleaved queue must keep returning removals with
    /// competitive gains even when additions alone exceed the cap.
    #[test]
    fn deadline_mode_interleaves_removals_past_a_cap_of_additions() {
        // Three additions at 0.9 + two removals at 0.8, cap 3.
        let (h, ha, c) = truncate_combined_synapse_candidate_sets(
            vec![helpful(0.9), helpful(0.9), helpful(0.9)],
            vec![harmful(0.8), harmful(0.8)],
            vec![],
            3,
            true,
        );
        assert_eq!(h.len() + ha.len() + c.len(), 3);
        // The interleave is helpful, harmful, helpful, harmful, helpful —
        // the cap keeps the first three: two helpful, one harmful.
        assert_eq!(h.len(), 2, "two additions survive the cap");
        assert_eq!(ha.len(), 1, "one removal survives the cap");
        assert!(ha[0].expected_creature_score_gain >= 0.8);
    }

    /// Non-deadline mode: the gain sort must keep the removal — its gain is
    /// competitive with the additions' — and the literal survivor count holds.
    #[test]
    fn gain_sort_keeps_a_competitive_removal() {
        let (h, ha, c) = truncate_combined_synapse_candidate_sets(
            vec![helpful(1.0), helpful(0.9), helpful(0.7)],
            vec![harmful(0.95), harmful(0.5)],
            vec![],
            3,
            false,
        );
        assert_eq!(h.len() + ha.len() + c.len(), 3);
        // Sorted: helpful 1.0, harmful 0.95, helpful 0.9 — the removal at
        // 0.95 beats the third addition.
        assert_eq!(h.len(), 2);
        assert_eq!(ha.len(), 1);
        assert_eq!(ha[0].expected_creature_score_gain, 0.95);
    }

    /// The deadline-mode count is deterministic: one removal survives, and
    /// the drop is a cap truncation, not a starvation.
    #[test]
    fn deadline_mode_returns_literal_counts() {
        let (h, ha, _) = truncate_combined_synapse_candidate_sets(
            vec![helpful(0.9), helpful(0.9)],
            vec![harmful(0.8)],
            vec![],
            2,
            true,
        );
        assert_eq!(h.len(), 1, "helpful, harmful interleave under cap 2");
        assert_eq!(ha.len(), 1, "the removal is returned");
    }
}

#[cfg(test)]
#[path = "filtering_differential_tests.rs"]
mod differential_tests;
