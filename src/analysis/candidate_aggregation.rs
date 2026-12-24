//! Candidate aggregation and post-processing (Issue #562).
//!
//! This module handles the post-processing steps after synapse and neuron analysis:
//! - Converting add-neuron candidates to coordinated structural replacements
//!   when a direct synapse already exists (Issue #173)
//! - Merging coordinated structural replacements into synapse results
//! - Truncating candidate sets to respect `max_synapse_candidates`

#![allow(clippy::cast_precision_loss)] // Intentional numeric casts for GPU/neural network computation (Issue #873)
use std::collections::HashMap;
use std::mem;
use std::sync::Arc;

use crate::{
    AnalyzeAllInput, CandidateNeuronJson, CoordinatedStructuralCandidateJson,
    CoordinatedStructuralOpJson,
};

use super::constants::{
    MIN_COORDINATED_MULTI_OP_GAIN, coordinated_empirical_discount,
    coordinated_post_discount_noise_floor,
};
use super::experiments::module_ranking::ModuleRankingRun;
use super::{cache, shared, synapse};

/// Filter coordinated-structural candidates below the post-discount noise
/// floor (Issue #1110, #1128, #1272).
///
/// Intended as the **final** filter in the pipeline — applied after all
/// pessimism, calibration, module-boost, and ensemble discounts so that gains
/// discounted into the documented noise range (1e-7 to 1e-8 per Issue #1127
/// failure evidence) cannot reach the FFI response.
///
/// The floor is applied **per operation count** via
/// [`coordinated_post_discount_noise_floor`] — 5e-7 for 1-op, 1e-6 for 2-op,
/// 2e-6 for 3-op, and 5e-6 for 4+-op (Issue #1272). Higher-op candidates
/// carry materially higher implementation risk (production discovery-cache 4-op
/// failures for creature `bcbca347` just cleared the legacy single 5e-7 floor yet harmed
/// the network by 1000–6000× the predicted magnitude), so a per-tier floor
/// is enforced in step with the empirical-discount tiers from #1058.
///
/// Issue #1129: Returns the number of candidates removed so callers can
/// record the drop in the structured rejection breakdown.
pub fn apply_coordinated_gain_floor(
    candidates: &mut Vec<CoordinatedStructuralCandidateJson>,
) -> u32 {
    apply_coordinated_gain_floor_with_multiplier(candidates, 1.0).total()
}

/// The per-reason drop counts from one gain-floor pass (Issue #1812).
///
/// The pass screens two populations against two different floors, so it must
/// report two counts: collapsing them would file every sole-op removal under a
/// reason that no longer describes why it was dropped.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct GainFloorDrops {
    /// Candidates dropped by [`coordinated_post_discount_noise_floor`] — every
    /// candidate type except a sole-op `RemoveNeuron`, plus every multi-op
    /// group. Counted under `REJECTION_BELOW_EXPECTED_GAIN_FLOOR`.
    pub below_expected_gain_floor: u32,
    /// Sole-op `RemoveNeuron` candidates dropped by `removal_net_gain_floor`
    /// because the calibrated influence loss outweighed the complexity saving.
    /// Counted under `REJECTION_REMOVAL_LOSS_EXCEEDS_SAVING`.
    pub removal_loss_exceeds_saving: u32,
}

impl GainFloorDrops {
    /// Total candidates dropped by the pass, across both floors.
    #[must_use]
    pub fn total(self) -> u32 {
        self.below_expected_gain_floor
            .saturating_add(self.removal_loss_exceeds_saving)
    }
}

/// Whether a candidate's sole operation is a `RemoveNeuron` — the bare neuron
/// removal that carries a net-benefit gain rather than a prediction-scale one
/// (Issue #1812).
fn is_sole_op_remove_neuron(candidate: &CoordinatedStructuralCandidateJson) -> bool {
    matches!(
        candidate.operations.as_slice(),
        [CoordinatedStructuralOpJson::RemoveNeuron { .. }]
    )
}

/// Variant of [`apply_coordinated_gain_floor`] that multiplies each
/// candidate's floor by a caller-supplied factor before filtering
/// (Issue #1132, #1272), reporting the drops per reason (Issue #1812).
///
/// The `multiplier` must be `>= 1.0`; values below 1.0 are clamped to 1.0 so
/// the floor can never become looser than the default. Conservative discovery
/// mode passes a multiplier above 1.0 to bias away from borderline structural
/// candidates when the creature has a low recent success rate.
///
/// ## Which floor a candidate is screened against (Issue #1812)
///
/// Two populations, two denominations — the multiplier applies to both:
///
/// - **Sole-op `RemoveNeuron`** → `removal_net_gain_floor(costOfGrowth)`. Its
///   `expected_creature_score_gain` is a *net benefit in units of
///   `costOfGrowth`* — the exact complexity saving minus the calibrated
///   influence loss (see
///   [`remove_neuron_net_gain`](super::remove_neuron_net_gain)). Screening it
///   against the add-path floor compared two different quantities and dropped
///   every removal by construction (Issue #1785 / #1810).
/// - **Everything else, including every multi-op group** →
///   [`coordinated_post_discount_noise_floor`] per operation count, unchanged in
///   value and scope. A multi-op candidate's gain reflects the whole atomic
///   group, not a bare neuron removal, so it is deliberately not rescoped.
///
/// The floor is replaced for one candidate type, not dropped: a removal that
/// genuinely loses accuracy still yields a negative net gain and is still
/// rejected here.
pub fn apply_coordinated_gain_floor_with_multiplier(
    candidates: &mut Vec<CoordinatedStructuralCandidateJson>,
    multiplier: f32,
) -> GainFloorDrops {
    let factor = multiplier.max(1.0);
    let cost_of_growth = super::remove_neuron_net_gain::analysis_cost_of_growth();
    let mut drops = GainFloorDrops::default();
    candidates.retain(|c| {
        if is_sole_op_remove_neuron(c) {
            let accepted = super::remove_neuron_net_gain::removal_net_gain_accepted(
                c.expected_creature_score_gain,
                cost_of_growth,
                factor,
            );
            if !accepted {
                drops.removal_loss_exceeds_saving =
                    drops.removal_loss_exceeds_saving.saturating_add(1);
            }
            return accepted;
        }
        let floor = coordinated_post_discount_noise_floor(c.operations.len()) * factor;
        let accepted = c.expected_creature_score_gain >= floor;
        if !accepted {
            drops.below_expected_gain_floor = drops.below_expected_gain_floor.saturating_add(1);
        }
        accepted
    });
    drops
}

/// Remove coordinated-structural candidates whose `expected_creature_score_gain`
/// is not finite (`NaN` or `±∞`) (Issue #1367).
///
/// Ranking sorts by `expected_creature_score_gain` via `total_cmp`, which
/// orders a positive `NaN` **above** `+∞` — so a non-finite gain would sort to
/// the top and be returned as the *best* candidate, wasting the controller's
/// ablation-test budget on a meaningless candidate. A non-finite gain is not a
/// valid positive improvement, so it is dropped here before any reranking or
/// final selection. The relative order of the finite survivors is preserved.
///
/// Returns the number of candidates removed so callers can record the drop in
/// the structured rejection breakdown.
pub fn reject_non_finite_gains(candidates: &mut Vec<CoordinatedStructuralCandidateJson>) -> u32 {
    let before = candidates.len();
    candidates.retain(|c| c.expected_creature_score_gain.is_finite());
    u32::try_from(before.saturating_sub(candidates.len())).unwrap_or(u32::MAX)
}

/// Drop entire coordinated candidates containing a non-finite operation parameter.
/// An operation group is atomic, so retaining only its finite operations would
/// change the proposed mutation (Issue #2375).
pub fn reject_non_finite_operations(
    candidates: &mut Vec<CoordinatedStructuralCandidateJson>,
) -> u32 {
    let before = candidates.len();
    candidates.retain(|candidate| {
        candidate.operations.iter().all(|op| match op {
            CoordinatedStructuralOpJson::AddSynapse { weight, .. }
            | CoordinatedStructuralOpJson::SetWeight { weight, .. } => weight.is_finite(),
            CoordinatedStructuralOpJson::AddNeuron { bias, .. }
            | CoordinatedStructuralOpJson::SetBias { bias, .. } => bias.is_finite(),
            CoordinatedStructuralOpJson::RemoveSynapse { .. }
            | CoordinatedStructuralOpJson::RemoveNeuron { .. }
            | CoordinatedStructuralOpJson::ChangeSquash { .. } => true,
        })
    });
    u32::try_from(before.saturating_sub(candidates.len())).unwrap_or(u32::MAX)
}

/// Reject redundant exact-zero weight proposals from a completed structural
/// edit batch (Issue #2590).
///
/// A zero delta to a live weight is not an added edge: an `AddSynapse` at
/// exactly `±0.0` adds nothing to any sum the forward pass takes, and a
/// `SetWeight` to exactly `0.0` manufactures the redundant zero edge the core
/// producer contract (NEAT-AI-core#908) forbids — a removal is the honest
/// spelling. Multi-operation groups are kept atomic but the redundant zero
/// edge is stripped from them; a group left with no operations goes too.
///
/// This is the batch finalisation gate: it runs **once per completed
/// structural edit batch**, at the aggregation point in
/// [`crate::analysis::discovery_dispatch`], before UUID/cache/score/promotion
/// — never per edge and never as a full corpus scan. The gate only removes
/// exact zeros: meaningful small nonzero weights pass untouched, and the
/// canonical compaction of the resulting structure stays with the core
/// contract on the consumer side.
///
/// Returns the number of candidates dropped or stripped.
pub fn reject_zero_weight_proposals(
    candidates: &mut Vec<CoordinatedStructuralCandidateJson>,
) -> u32 {
    let before = candidates.len();
    let mut dropped = 0u32;
    let mut stripped = 0u32;
    candidates.retain_mut(|candidate| {
        let original_len = candidate.operations.len();
        candidate.operations.retain(|op| match op {
            CoordinatedStructuralOpJson::AddSynapse { weight, .. }
            | CoordinatedStructuralOpJson::SetWeight { weight, .. } => *weight != 0.0,
            CoordinatedStructuralOpJson::AddNeuron { .. }
            | CoordinatedStructuralOpJson::SetBias { .. }
            | CoordinatedStructuralOpJson::RemoveSynapse { .. }
            | CoordinatedStructuralOpJson::RemoveNeuron { .. }
            | CoordinatedStructuralOpJson::ChangeSquash { .. } => true,
        });
        if candidate.operations.is_empty() {
            dropped += 1;
            return false;
        }
        if candidate.operations.len() != original_len {
            stripped += 1;
        }
        true
    });
    let removed = u32::try_from(before.saturating_sub(candidates.len())).unwrap_or(u32::MAX);
    removed + stripped
}

/// Apply the final coordinated-structural gain floor to a synapse result and
/// refresh dependent metadata (Issue #1139).
///
/// This is the FFI-facing safety net: it must always run after variant
/// generation (`pair_coordinated_structural_with_weight_variants`) because the
/// `0.75×`/`0.5×`/`0.25×`/`0.1×` expected-gain multipliers can pull a variant
/// below its per-op-count noise floor (see
/// `coordinated_post_discount_noise_floor`, Issue #1272) even when its base
/// candidate is above the floor. Production discovery-cache evidence (discoveryVersion
/// 0.74.16) captured `Gentle Nudge` variants with gains of ~1.3e-7 damaging
/// creatures when tested.
///
/// The floor was previously applied only inside the
/// `!memory_budget_exceeded && !post_processing_deadline_passed` fast-path
/// guard in `analyze_all`, so sub-floor variants leaked whenever the memory
/// budget or deadline was exceeded. Moving the call out of that guard means:
///
/// - `expected_creature_score_gain` is screened in both the fast-path and the
///   skipped-post-processing fallback.
/// - `metadata.rejection_breakdown[REJECTION_BELOW_EXPECTED_GAIN_FLOOR]` is
///   updated with the drop count — and, for sole-op `RemoveNeuron` candidates
///   screened against `removal_net_gain_floor` instead,
///   `metadata.rejection_breakdown[REJECTION_REMOVAL_LOSS_EXCEEDS_SAVING]`
///   (Issue #1812). Every drop is counted under the reason that describes the
///   comparison that made it.
/// - `metadata.candidates_returned` is refreshed so the FFI caller sees an
///   accurate total after filtering.
///
/// Returns the number of coordinated-structural candidates removed.
pub fn apply_final_coordinated_gain_floor(
    synapse: &mut shared::AnalyzeSynapsesResult,
    discovery_mode: super::discovery_mode::DiscoveryMode,
    conservative_multiplier: f32,
) -> u32 {
    use super::diagnostics::rejection_reasons::{
        REJECTION_BELOW_EXPECTED_GAIN_FLOOR, REJECTION_NON_FINITE_GAIN,
        REJECTION_NON_FINITE_OPERATION, REJECTION_REMOVAL_LOSS_EXCEEDS_SAVING,
    };

    let invalid_operations =
        reject_non_finite_operations(&mut synapse.coordinated_structural_candidates);
    synapse
        .metadata
        .rejection_breakdown
        .record_many_u32(REJECTION_NON_FINITE_OPERATION, invalid_operations);

    // Issue #1367: Drop non-finite gains (NaN / ±∞) before the floor comparison.
    // `total_cmp`-based ranking would otherwise sort a positive NaN above +∞ and
    // return it as the best candidate, and `+∞ >= floor` would survive the floor.
    let non_finite = reject_non_finite_gains(&mut synapse.coordinated_structural_candidates);
    synapse
        .metadata
        .rejection_breakdown
        .record_many_u32(REJECTION_NON_FINITE_GAIN, non_finite);

    let gain_multiplier = super::discovery_mode::coordinated_gain_multiplier_for_mode(
        discovery_mode,
        conservative_multiplier,
    );
    let drops = apply_coordinated_gain_floor_with_multiplier(
        &mut synapse.coordinated_structural_candidates,
        gain_multiplier,
    );
    synapse.metadata.rejection_breakdown.record_many_u32(
        REJECTION_BELOW_EXPECTED_GAIN_FLOOR,
        drops.below_expected_gain_floor,
    );
    // Issue #1812: sole-op removals are screened against a different floor, so
    // they are counted under their own reason — never silently, and never under
    // a reason that no longer describes the comparison that dropped them.
    synapse.metadata.rejection_breakdown.record_many_u32(
        REJECTION_REMOVAL_LOSS_EXCEEDS_SAVING,
        drops.removal_loss_exceeds_saving,
    );
    synapse.metadata.candidates_returned = synapse.helpful_synapses.len()
        + synapse.harmful_synapses.len()
        + synapse.coordinated_structural_candidates.len();
    drops.total()
}

/// Compute the operation-count discount for a coordinated candidate (Issue #732, #1058).
///
/// Issue #1058: Replaced the three-layer compound discount (per-op exponential ×
/// flat pessimism) with a single empirical lookup per operation count, derived
/// from production discovery-cache success rates.
///
/// Single-operation candidates receive no discount (returns original gain).
pub fn apply_operation_count_discount(candidate: &CoordinatedStructuralCandidateJson) -> f32 {
    let op_count = candidate.operations.len();
    candidate.expected_creature_score_gain * coordinated_empirical_discount(op_count)
}

/// Validate whether a coordinated candidate's gain exceeds the minimum threshold (Issue #732).
///
/// Single-operation candidates only require positive gain — the pipeline's
/// final post-discount noise sweep (`apply_coordinated_gain_floor`, Issue #1128)
/// catches sub-noise gains after all downstream pessimism/calibration stages.
/// Multi-operation candidates (>= 2 operations) must exceed
/// `MIN_COORDINATED_MULTI_OP_GAIN` after per-op discounting to filter out
/// near-zero predictions that almost never succeed in practice.
pub fn validate_coordinated_candidate_gain(candidate: &CoordinatedStructuralCandidateJson) -> bool {
    if candidate.operations.len() <= 1 {
        return candidate.expected_creature_score_gain > 0.0;
    }
    let discounted = apply_operation_count_discount(candidate);
    discounted > MIN_COORDINATED_MULTI_OP_GAIN
}

/// Merge coordinated structural replacement candidates into the synapse result.
///
/// Filters out candidates with non-positive expected gain (Issue #557),
/// applies operation-count discount for multi-operation candidates (Issue #732),
/// filters multi-op candidates below `MIN_COORDINATED_MULTI_OP_GAIN` **after**
/// discounting (Issue #732, #1110), sorts by expected gain (unless
/// diversified), and truncates to the combined synapse candidate limit. The
/// final post-discount noise sweep happens in `analyze_all` via
/// `apply_coordinated_gain_floor` (Issue #1128).
///
/// Issue #1129: Records a structured breakdown of removed candidates in
/// `synapse.metadata.rejection_breakdown` so the FFI caller can root-cause
/// "no candidates found" failures without re-running analysis.
pub(crate) fn merge_coordinated_structural_replacements(
    synapse: &mut shared::AnalyzeSynapsesResult,
    replacements: Vec<CoordinatedStructuralCandidateJson>,
    max_synapse_candidates: Option<usize>,
    diversify: bool,
) {
    merge_coordinated_replacements_ranked(
        synapse,
        replacements,
        max_synapse_candidates,
        diversify,
        None,
    );
}

/// [`merge_coordinated_structural_replacements`] with the module-ranking
/// experiment choosing which coordinated candidates the limit keeps (Issue #2630).
///
/// `ranking` names the merge (a module, or `compression`) and carries the run's
/// settings. `None` and a control run both keep exactly what the plain merge
/// keeps. The number of coordinated candidates kept is the same either way.
pub(crate) fn merge_coordinated_replacements_ranked(
    synapse: &mut shared::AnalyzeSynapsesResult,
    mut replacements: Vec<CoordinatedStructuralCandidateJson>,
    max_synapse_candidates: Option<usize>,
    diversify: bool,
    ranking: Option<(&str, &mut ModuleRankingRun)>,
) {
    use crate::analysis::diagnostics::rejection_reasons::{
        REJECTION_BELOW_MULTI_OP_FLOOR, REJECTION_NON_FINITE_GAIN, REJECTION_NON_FINITE_OPERATION,
        REJECTION_NON_POSITIVE_GAIN,
    };

    if replacements.is_empty() {
        return;
    }

    let invalid_operations = reject_non_finite_operations(&mut replacements);
    synapse
        .metadata
        .rejection_breakdown
        .record_many_u32(REJECTION_NON_FINITE_OPERATION, invalid_operations);

    // Issue #1367: Drop non-finite gains (NaN / ±∞) before any sort or rerank.
    // `total_cmp` orders a positive NaN above +∞, so a non-finite candidate
    // would otherwise sort to the top and be returned as the best candidate.
    let dropped_non_finite = reject_non_finite_gains(&mut replacements);
    synapse
        .metadata
        .rejection_breakdown
        .record_many_u32(REJECTION_NON_FINITE_GAIN, dropped_non_finite);
    if replacements.is_empty() {
        return;
    }

    // Issue #557: Filter out candidates with non-positive expected_creature_score_gain.
    // Only candidates predicted to improve the creature's score should be returned.
    let before_positive = replacements.len();
    replacements.retain(|c| c.expected_creature_score_gain > 0.0);
    let dropped_non_positive =
        u32::try_from(before_positive.saturating_sub(replacements.len())).unwrap_or(u32::MAX);
    synapse
        .metadata
        .rejection_breakdown
        .record_many_u32(REJECTION_NON_POSITIVE_GAIN, dropped_non_positive);
    if replacements.is_empty() {
        return;
    }

    // Issue #732: Apply operation-count discount and minimum gain validation.
    // Multi-operation candidates have compounding prediction uncertainty.
    for c in &mut replacements {
        if c.operations.len() > 1 {
            c.expected_creature_score_gain = apply_operation_count_discount(c);
        }
    }
    // Issue #732, #1110: After discounting, filter multi-op candidates below
    // the multi-op minimum gain threshold. Single-op candidates are kept on
    // `> 0.0` (filtered above) — the final post-discount noise sweep in
    // `analyze_all` (Issue #1128) catches sub-noise gains that survived
    // downstream pessimism/calibration stages.
    let before_multi = replacements.len();
    replacements.retain(|c| {
        if c.operations.len() <= 1 {
            c.expected_creature_score_gain > 0.0
        } else {
            c.expected_creature_score_gain > MIN_COORDINATED_MULTI_OP_GAIN
        }
    });
    let dropped_multi =
        u32::try_from(before_multi.saturating_sub(replacements.len())).unwrap_or(u32::MAX);
    synapse
        .metadata
        .rejection_breakdown
        .record_many_u32(REJECTION_BELOW_MULTI_OP_FLOOR, dropped_multi);
    if replacements.is_empty() {
        return;
    }

    synapse
        .coordinated_structural_candidates
        .append(&mut replacements);

    // Keep deterministic ordering for non-deadline runs.
    //
    // Deadline-diversified runs rely on upstream per-bucket ordering and round-robin selection,
    // so we avoid resorting here when `diversify` is enabled.
    if !diversify {
        synapse.coordinated_structural_candidates.sort_by(|a, b| {
            b.expected_creature_score_gain
                .total_cmp(&a.expected_creature_score_gain)
        });
    }

    if let Some(limit) = max_synapse_candidates {
        let pool_size = synapse.coordinated_structural_candidates.len();
        let pool = ranking
            .as_ref()
            .filter(|(_, run)| run.enabled())
            .map(|_| synapse.coordinated_structural_candidates.clone());
        let (helpful, harmful, coordinated) = synapse::truncate_combined_synapse_candidate_sets(
            mem::take(&mut synapse.helpful_synapses),
            mem::take(&mut synapse.harmful_synapses),
            mem::take(&mut synapse.coordinated_structural_candidates),
            limit,
            diversify,
        );
        synapse.helpful_synapses = helpful;
        synapse.harmful_synapses = harmful;
        synapse.coordinated_structural_candidates = coordinated;

        let kept = synapse.coordinated_structural_candidates.len();
        if kept < pool_size
            && let Some((stage, run)) = ranking
        {
            match pool {
                Some(pool) => {
                    synapse.coordinated_structural_candidates =
                        run.cut(stage, pool, kept, !diversify);
                }
                None => run.note_control_cut(stage, pool_size, kept),
            }
        }
    }

    // Ensure metadata reflects what we actually return to callers.
    synapse.metadata.candidates_returned = synapse.helpful_synapses.len()
        + synapse.harmful_synapses.len()
        + synapse.coordinated_structural_candidates.len();
}

/// Update neuron result after filtering out candidates converted to coordinated replacements.
pub(crate) fn apply_kept_neuron_candidates(
    neuron: &mut shared::AnalyzeNeuronsResult,
    kept_neurons: Vec<CandidateNeuronJson>,
) {
    // Regression fix (7-Jan-2026):
    // Post-processing may convert some add-neuron candidates into coordinated structural
    // replacements. When we filter those out of `helpful_neurons`, we must also update the
    // metadata so JSON output remains consistent with the returned arrays.
    neuron.helpful_neurons = kept_neurons;
    neuron.metadata.candidates_returned = neuron.helpful_neurons.len();
}

/// Convert eligible add-neuron candidates into coordinated structural replacements.
///
/// Issue #173 (7-Jan-2026): When a direct synapse already exists between (source -> target),
/// applying an add-neuron candidate without removing the synapse is often not the intended edit.
/// We instead emit a coordinated group that removes the synapse and inserts the hidden neuron
/// path atomically.
///
/// Normal add-neurons discovery works as-is for cases where no direct synapse exists.
pub(crate) fn convert_neurons_to_coordinated_replacements(
    input: &AnalyzeAllInput,
    syn: &mut shared::AnalyzeSynapsesResult,
    neuron: &mut shared::AnalyzeNeuronsResult,
    shared_cache: &Arc<cache::RecordCache>,
) {
    // Issue #943: Borrow UUID strings from input instead of cloning.
    let mut direct_synapse_weight: HashMap<(&str, &str), f32> = HashMap::new();
    for s in &input.creature.synapses {
        direct_synapse_weight.insert((s.from_uuid.as_str(), s.to_uuid.as_str()), s.weight);
    }

    let mut kept_neurons: Vec<CandidateNeuronJson> =
        Vec::with_capacity(neuron.helpful_neurons.len());
    let mut replacements: Vec<CoordinatedStructuralCandidateJson> = Vec::new();

    for candidate in &neuron.helpful_neurons {
        let key = (
            candidate.source_neuron_uuid.as_str(),
            candidate.target_neuron_uuid.as_str(),
        );
        let Some(&old_weight) = direct_synapse_weight.get(&key) else {
            kept_neurons.push(candidate.clone());
            continue;
        };

        let new_neuron_uuid = synapse::deterministic_coordinated_neuron_uuid(
            &candidate.source_neuron_uuid,
            &candidate.target_neuron_uuid,
            &candidate.squash,
            candidate.incoming_weight,
            candidate.outgoing_weight,
            candidate.bias,
        );

        let replace_params = synapse::ReplaceSynapseParams {
            cache: shared_cache.as_ref(),
            source_uuid: &candidate.source_neuron_uuid,
            target_uuid: &candidate.target_neuron_uuid,
            old_weight,
            incoming_weight: candidate.incoming_weight,
            outgoing_weight: candidate.outgoing_weight,
            bias: candidate.bias,
            squash: &candidate.squash,
        };
        let mut expected_gain =
            synapse::expected_gain_replace_synapse_with_hidden_neuron(&replace_params)
                .unwrap_or(candidate.expected_creature_score_gain);

        // Apply a conservative impact discount when the target is hidden.
        // This mirrors the synapse/neurons discounting semantics without requiring deep graph analysis.
        let is_target_output = input
            .creature
            .neurons
            .iter()
            .find(|n| n.uuid == candidate.target_neuron_uuid)
            .is_some_and(|n| n.neuron_type == "output");
        if !is_target_output {
            expected_gain *= 0.1;
        }

        replacements.push(CoordinatedStructuralCandidateJson {
            remove_neuron_compensation: None,
            constant_neuron_bias_fold: None,
            operations: vec![
                CoordinatedStructuralOpJson::RemoveSynapse {
                    from_neuron_uuid: candidate.source_neuron_uuid.clone(),
                    to_neuron_uuid: candidate.target_neuron_uuid.clone(),
                },
                CoordinatedStructuralOpJson::AddNeuron {
                    neuron_uuid: new_neuron_uuid.clone(),
                    neuron_type: "hidden".to_string(),
                    squash: candidate.squash.clone(),
                    bias: candidate.bias,
                    insert_before_neuron_uuid: Some(candidate.target_neuron_uuid.clone()),
                },
                CoordinatedStructuralOpJson::AddSynapse {
                    from_neuron_uuid: candidate.source_neuron_uuid.clone(),
                    to_neuron_uuid: new_neuron_uuid.clone(),
                    weight: candidate.incoming_weight,
                },
                CoordinatedStructuralOpJson::AddSynapse {
                    from_neuron_uuid: new_neuron_uuid,
                    to_neuron_uuid: candidate.target_neuron_uuid.clone(),
                    weight: candidate.outgoing_weight,
                },
            ],
            expected_creature_score_gain: expected_gain,
            comment: Some(format!(
                "Coordinated replacement: remove synapse and insert {} hidden neuron",
                candidate.squash
            )),
        });
    }

    // Keep non-replacement add-neurons unchanged.
    apply_kept_neuron_candidates(neuron, kept_neurons);

    merge_coordinated_structural_replacements(
        syn,
        replacements,
        input.max_synapse_candidates,
        input.analysis_deadline_ms.is_some(),
    );
}

#[cfg(test)]
mod zero_weight_gate_tests {
    //! Issue #2590: the batch finalisation gate removes redundant exact-zero
    //! weight proposals, keeps meaningful small nonzero weights, and is
    //! idempotent.

    use super::reject_zero_weight_proposals;
    use crate::CoordinatedStructuralCandidateJson;
    use crate::CoordinatedStructuralOpJson;

    fn add(from: &str, to: &str, weight: f32) -> CoordinatedStructuralOpJson {
        CoordinatedStructuralOpJson::AddSynapse {
            from_neuron_uuid: from.to_string(),
            to_neuron_uuid: to.to_string(),
            weight,
        }
    }

    fn set(from: &str, to: &str, weight: f32) -> CoordinatedStructuralOpJson {
        CoordinatedStructuralOpJson::SetWeight {
            from_neuron_uuid: from.to_string(),
            to_neuron_uuid: to.to_string(),
            weight,
        }
    }

    fn candidate(
        operations: Vec<CoordinatedStructuralOpJson>,
    ) -> CoordinatedStructuralCandidateJson {
        CoordinatedStructuralCandidateJson {
            remove_neuron_compensation: None,
            constant_neuron_bias_fold: None,
            operations,
            expected_creature_score_gain: 0.01,
            comment: None,
        }
    }

    #[test]
    fn exact_zero_add_synapse_proposals_are_rejected() {
        let mut candidates = vec![
            candidate(vec![add("a", "b", 0.0)]),
            candidate(vec![add("a", "b", -0.0)]),
            candidate(vec![add("a", "b", 0.0001)]),
        ];
        let removed = reject_zero_weight_proposals(&mut candidates);
        assert_eq!(removed, 2);
        assert_eq!(candidates.len(), 1);
        assert!(
            matches!(
                &candidates[0].operations[0],
                CoordinatedStructuralOpJson::AddSynapse { weight, .. } if *weight == 0.0001
            ),
            "a meaningful small nonzero weight passes untouched"
        );
    }

    #[test]
    fn a_set_weight_to_exact_zero_is_rejected() {
        let mut candidates = vec![
            candidate(vec![set("a", "b", 0.0)]),
            candidate(vec![set("a", "b", 0.5)]),
        ];
        let removed = reject_zero_weight_proposals(&mut candidates);
        assert_eq!(removed, 1);
        assert_eq!(candidates.len(), 1);
    }

    #[test]
    fn a_zero_edge_is_stripped_from_a_multi_op_group_and_an_emptied_group_goes() {
        let mut candidates = vec![
            // The redundant zero edge is stripped; the bias edit survives.
            candidate(vec![
                add("a", "b", 0.0),
                CoordinatedStructuralOpJson::SetBias {
                    neuron_uuid: "b".to_string(),
                    bias: 0.25,
                },
            ]),
            // A group whose only operation was the zero edge disappears.
            candidate(vec![add("a", "b", -0.0)]),
        ];
        let removed = reject_zero_weight_proposals(&mut candidates);
        assert_eq!(removed, 2);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].operations.len(), 1);
        assert!(matches!(
            candidates[0].operations[0],
            CoordinatedStructuralOpJson::SetBias { .. }
        ));
    }

    #[test]
    fn the_gate_is_idempotent_and_touches_nothing_else() {
        let mut candidates = vec![
            candidate(vec![add("a", "b", 0.0)]),
            candidate(vec![add("c", "d", 1e-9)]),
            candidate(vec![CoordinatedStructuralOpJson::RemoveSynapse {
                from_neuron_uuid: "a".to_string(),
                to_neuron_uuid: "b".to_string(),
            }]),
        ];
        let first = reject_zero_weight_proposals(&mut candidates);
        assert_eq!(first, 1);
        let snapshot: Vec<String> = candidates
            .iter()
            .map(|c| format!("{:?}", c.operations))
            .collect();
        let second = reject_zero_weight_proposals(&mut candidates);
        assert_eq!(second, 0, "a second pass changes nothing");
        let again: Vec<String> = candidates
            .iter()
            .map(|c| format!("{:?}", c.operations))
            .collect();
        assert_eq!(again, snapshot);
        assert_eq!(candidates.len(), 2);
        // The sub-epsilon weight is a meaningful nonzero weight: kept.
        assert!(candidates.iter().any(|c| matches!(
            &c.operations[0],
            CoordinatedStructuralOpJson::AddSynapse { weight, .. } if *weight == 1e-9
        )));
    }
}
