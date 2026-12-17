//! The sole-op `RemoveNeuron` net-gain rule (Issue #1812, decided by #1811).
//!
//! [`estimate_remove_neuron_gain`] emits `−influence`: a **unitless** fraction
//! of the output's sensitivity, negated. It is a cost term with no units, and
//! until this module existed it was written straight into
//! `expectedCreatureScoreGain` — a field the shared coordinated floor screens as
//! a strictly-positive **creature-score benefit**. No non-positive value clears a
//! positive floor, so every sole-op removal was dropped by construction.
//!
//! The fix is neither to flip the estimator's sign nor to drop the floor. It is
//! to give the gain its missing benefit term and its missing unit conversion:
//!
//! ```text
//! saving(u) = calculate_removal_savings(incoming, outgoing, cost_of_growth)
//!           = cost_of_growth × (1 + degree(u) / 10)
//! loss(u)   = |estimate_remove_neuron_gain(u)| × REMOVE_INFLUENCE_CALIBRATION
//!
//! expected_creature_score_gain(u) = saving(u) − loss(u)
//! accept(u) ⟺ gain(u) ≥ removal_net_gain_floor(cost_of_growth)
//! ```
//!
//! `saving(u)` needs no calibration: `costOfGrowth` **is** NEAT-AI's own
//! `Score.ts` complexity penalty per hidden neuron, so the saving is already
//! exact and already in creature-score units. Only the influence term is
//! estimated, so only it is converted.
//!
//! Substituted, the rule is a sentence rather than a threshold: **a removal must
//! pay for its influence loss out of the synapses it takes with it.** A neuron
//! carrying real downstream influence is rejected outright — `loss` grows
//! linearly with influence while `saving` is bounded by degree times a `1e-7`
//! constant, so on the #1810 fixture the two are three to four orders apart for
//! every connected neuron. Only a neuron attenuated to near-nothing is prunable,
//! which is exactly the population the pruning path exists for.
//!
//! Scope: **sole-op `RemoveNeuron` only**, matching how
//! [`apply_honest_remove_neuron_gain`](super::discovery_dispatch::apply_honest_remove_neuron_gain)
//! already scopes itself. A multi-op coordinated candidate's gain reflects the
//! whole atomic group, so it keeps
//! [`coordinated_post_discount_noise_floor`](super::constants::coordinated_post_discount_noise_floor)
//! unchanged.
//!
//! The full derivation, the tolerance bracket and the worked fixture example are
//! in `docs/analysis/remove-neuron-gain-scale-1785.md`.

use crate::CreatureJson;
use crate::focus::{DEFAULT_COST_OF_GROWTH, SynapseCounts, calculate_removal_savings};

use super::constants::{REMOVE_INFLUENCE_CALIBRATION, removal_net_gain_floor};
use super::remove_neuron_gain::estimate_remove_neuron_gain;

/// The `cost_of_growth` the analysis path screens sole-op removals against
/// (Issue #1812).
///
/// The host's `costOfGrowth` reaches the focus path on `RankFocusNeuronsInput`
/// but **not** `AnalyzeParallelInput`, so the analysis path has no host value to
/// use. Rather than restate a literal, this resolves through the same
/// [`DEFAULT_COST_OF_GROWTH`] definition the focus triage falls back to, so the
/// two gates cannot drift apart (the Issue #1807 single-definition rule).
/// Threading the host value onto `AnalyzeParallelInput` is follow-on plumbing:
/// at the default the rule is already reachable.
#[must_use]
pub fn analysis_cost_of_growth() -> f32 {
    DEFAULT_COST_OF_GROWTH
}

/// The creature-score cost of losing a neuron's downstream influence
/// (Issue #1812).
///
/// `influence` is the unitless propagation-aware fraction from
/// [`estimate_remove_neuron_gain`]; its sign is irrelevant here (the estimator
/// emits it negated), so the magnitude is taken and converted by
/// [`REMOVE_INFLUENCE_CALIBRATION`]. A non-finite influence cannot be converted
/// into a meaningful cost, so it yields an infinite loss — the removal is
/// rejected rather than silently treated as free.
#[must_use]
// The conversion is done in f64 and narrowed once at the end; the result is a
// small value well within f32 range (Issue #873).
#[allow(clippy::cast_possible_truncation)]
pub fn removal_influence_loss(influence: f64) -> f32 {
    if !influence.is_finite() {
        return f32::INFINITY;
    }
    (influence.abs() * f64::from(REMOVE_INFLUENCE_CALIBRATION)) as f32
}

/// The net creature-score benefit of removing a neuron: its exact complexity
/// saving minus its calibrated influence loss (Issue #1812).
///
/// Both terms are on the realised creature-score-delta scale, so the difference
/// is the value `expectedCreatureScoreGain` is documented to carry and the
/// shared gain-descending ranking sort is documented to consume.
#[must_use]
pub fn removal_net_gain(saving: f32, influence: f64) -> f32 {
    saving - removal_influence_loss(influence)
}

/// The net gain of removing `neuron_uuid` from `creature`, or `None` when the
/// neuron is absent or is an output (Issue #1812).
///
/// `counts` is the caller's pre-built [`SynapseCounts`] so a whole candidate set
/// can be scored without rebuilding the degree index per neuron.
#[must_use]
pub fn estimate_remove_neuron_net_gain(
    creature: &CreatureJson,
    counts: &SynapseCounts<'_>,
    neuron_uuid: &str,
    cost_of_growth: f32,
) -> Option<f32> {
    estimate_remove_neuron_net_gain_with_measured(
        creature,
        counts,
        neuron_uuid,
        cost_of_growth,
        None,
    )
}

/// The net-gain rule with a measured error term (Issue #2601).
///
/// When the synapse pass measured the predicted loss reduction of removing
/// every one of the neuron's outgoing synapses (`measured = Some(sum of the
/// #2597 per-synapse removal gains, positive or not)`), the net gain is
/// `saving + measured`: the measured term replaces the influence-loss
/// estimate, because it already prices the neuron's actual downstream
/// contribution on the same scale as the saving (both are creature-score
/// units — see `docs/analysis/remove-neuron-gain-scale-1785.md`). Without a
/// measured term the influence estimate is used, exactly as before.
pub fn estimate_remove_neuron_net_gain_with_measured(
    creature: &CreatureJson,
    counts: &SynapseCounts<'_>,
    neuron_uuid: &str,
    cost_of_growth: f32,
    measured: Option<f32>,
) -> Option<f32> {
    let (incoming, outgoing) = counts.get(neuron_uuid);
    let saving = calculate_removal_savings(incoming, outgoing, cost_of_growth);
    match measured {
        Some(measured) if measured.is_finite() => Some(saving + measured),
        Some(_) => None,
        None => {
            let influence = estimate_remove_neuron_gain(creature, neuron_uuid)?;
            Some(removal_net_gain(saving, influence))
        }
    }
}

/// Whether a sole-op `RemoveNeuron` candidate's net gain clears the removal
/// acceptance floor (Issue #1812).
///
/// `floor_multiplier` is the conservative-discovery tightening factor the shared
/// coordinated floor already applies; values below `1.0` are clamped to `1.0` so
/// the screen can never become looser than the shipped default.
#[must_use]
pub fn removal_net_gain_accepted(
    net_gain: f32,
    cost_of_growth: f32,
    floor_multiplier: f32,
) -> bool {
    let multiplier = if floor_multiplier.is_finite() {
        floor_multiplier.max(1.0)
    } else {
        1.0
    };
    net_gain >= removal_net_gain_floor(cost_of_growth) * multiplier
}

/// The measured-removal proposal (Issue #2601).
///
/// Pure decision over the per-source sums the synapse pass already computed:
/// a hidden neuron whose every outgoing synapse was scored in this pass and
/// whose summed #2597 removal gains are positive gets one sole-op
/// `RemoveNeuron` candidate at the owner's `saving + measured` gain. A neuron
/// with an unscored outgoing synapse yields no candidate and is counted under
/// [`REMOVAL_UNSCORED_OUTGOING`](crate::analysis::diagnostics::rejection_reasons::REMOVAL_UNSCORED_OUTGOING);
/// a neuron whose measured term is non-positive
/// yields no candidate (its removal does not lower loss).
///
/// Returns the candidates, the measured terms for the honest-gain applier,
/// and the unscored-skip count. No extra pass over samples: the sums ride on
/// the per-synapse scores the harmful path already computed.
pub fn propose_measured_neuron_removals(
    creature: &CreatureJson,
    removal_gain_by_source: &std::collections::HashMap<String, (f32, usize)>,
) -> (
    Vec<crate::CoordinatedStructuralCandidateJson>,
    std::collections::HashMap<String, f32>,
    usize,
) {
    let outgoing_by_source: std::collections::HashMap<&str, usize> =
        creature
            .synapses
            .iter()
            .fold(std::collections::HashMap::new(), |mut map, synapse| {
                *map.entry(synapse.from_uuid.as_str()).or_insert(0) += 1;
                map
            });
    let counts = crate::focus::SynapseCounts::new(creature);
    let cost_of_growth = analysis_cost_of_growth();

    let mut candidates = Vec::new();
    let mut measured_terms = std::collections::HashMap::new();
    let mut unscored = 0usize;
    for (source, (sum, scored)) in removal_gain_by_source {
        let is_hidden = creature
            .neurons
            .iter()
            .any(|n| n.uuid == *source && n.neuron_type == "hidden");
        if !is_hidden {
            continue;
        }
        let outgoing = outgoing_by_source
            .get(source.as_str())
            .copied()
            .unwrap_or(0);
        if *scored < outgoing {
            if *sum > 0.0 {
                unscored += 1;
            }
            continue;
        }
        if *sum <= 0.0 {
            continue;
        }
        let Some(net_gain) = estimate_remove_neuron_net_gain_with_measured(
            creature,
            &counts,
            source,
            cost_of_growth,
            Some(*sum),
        ) else {
            continue;
        };
        let saving = net_gain - sum;
        measured_terms.insert(source.clone(), *sum);
        candidates.push(crate::CoordinatedStructuralCandidateJson {
            remove_neuron_compensation: None,
            constant_neuron_bias_fold: None,
            operations: vec![crate::CoordinatedStructuralOpJson::RemoveNeuron {
                neuron_uuid: source.clone(),
            }],
            expected_creature_score_gain: net_gain,
            comment: Some(format!(
                "Remove hidden neuron {source}: measured error term {sum:.6} + complexity saving {saving:.6} = {net_gain:.6}"
            )),
        });
    }
    (candidates, measured_terms, unscored)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::constants::GAIN_FLOOR_NOISE_BACKSTOP;
    use crate::analysis::remove_neuron_constant_promotion::CONSTANT_NEURON_PRIORITY_GAIN;

    const COST_OF_GROWTH: f32 = 1e-7;

    /// A zero-influence orphan nets exactly one neuron's complexity cost times
    /// its degree factor, and clears the floor by the documented 2.4×.
    #[test]
    fn zero_influence_orphan_clears_the_floor() {
        // degree 2 → saving = 1e-7 × 1.2.
        let net = removal_net_gain(calculate_removal_savings(2, 0, COST_OF_GROWTH), 0.0);
        assert!(
            (net - 1.2e-7).abs() < 1e-12,
            "a zero-influence degree-2 orphan nets 1.2e-7, got {net:e}"
        );
        assert!(removal_net_gain_accepted(net, COST_OF_GROWTH, 1.0));
    }

    /// The fixture's least-influential *connected* neuron (`h-b-08`, degree 5,
    /// influence 9.72e-2) is still rejected — by ~3.5 orders of magnitude.
    #[test]
    fn least_influential_connected_neuron_is_rejected() {
        let net = removal_net_gain(
            calculate_removal_savings(5, 0, COST_OF_GROWTH),
            -9.722_222e-2,
        );
        assert!(net < 0.0, "the influence loss must dominate, got {net:e}");
        assert!(!removal_net_gain_accepted(net, COST_OF_GROWTH, 1.0));
    }

    /// The worst case (influence 1.0) is rejected by four orders of magnitude,
    /// no matter how many synapses it takes with it.
    #[test]
    fn maximum_influence_neuron_is_rejected_at_any_degree() {
        for degree in [0_usize, 4, 12, 600] {
            let net = removal_net_gain(calculate_removal_savings(degree, 0, COST_OF_GROWTH), -1.0);
            assert!(
                !removal_net_gain_accepted(net, COST_OF_GROWTH, 1.0),
                "a full-influence neuron of degree {degree} must be rejected, net {net:e}"
            );
        }
    }

    /// The promotion marker clears the floor unchanged — #1622's escape hatch
    /// keeps working under the new screen.
    #[test]
    fn promotion_priority_gain_clears_the_floor() {
        assert!(removal_net_gain_accepted(
            CONSTANT_NEURON_PRIORITY_GAIN,
            COST_OF_GROWTH,
            1.0
        ));
    }

    /// The floor tracks `cost_of_growth`, clamped from below by the shared
    /// noise backstop.
    #[test]
    fn floor_tracks_cost_of_growth_and_clamps_at_the_backstop() {
        assert!((removal_net_gain_floor(1e-7) - 5e-8).abs() < 1e-14);
        assert!((removal_net_gain_floor(1e-12) - GAIN_FLOOR_NOISE_BACKSTOP).abs() < 1e-14);
        assert!((removal_net_gain_floor(f32::NAN) - GAIN_FLOOR_NOISE_BACKSTOP).abs() < 1e-14);
        assert!((removal_net_gain_floor(-1.0) - GAIN_FLOOR_NOISE_BACKSTOP).abs() < 1e-14);
    }

    /// A conservative multiplier tightens the screen; a nonsense multiplier
    /// never loosens it.
    #[test]
    fn floor_multiplier_only_ever_tightens() {
        let net = 6e-8_f32; // clears 5e-8, but not 5e-8 × 2.
        assert!(removal_net_gain_accepted(net, COST_OF_GROWTH, 1.0));
        assert!(!removal_net_gain_accepted(net, COST_OF_GROWTH, 2.0));
        assert!(removal_net_gain_accepted(net, COST_OF_GROWTH, 0.1));
        assert!(removal_net_gain_accepted(net, COST_OF_GROWTH, f32::NAN));
    }

    /// A non-finite influence is a fault, not a free removal.
    #[test]
    fn non_finite_influence_is_rejected() {
        let net = removal_net_gain(calculate_removal_savings(600, 0, COST_OF_GROWTH), f64::NAN);
        assert!(!removal_net_gain_accepted(net, COST_OF_GROWTH, 1.0));
    }

    /// The estimator seam: an output neuron yields no net gain at all.
    #[test]
    fn output_neuron_yields_no_net_gain() {
        let creature: CreatureJson = serde_json::from_str(
            r#"{
                "input": 1, "output": 1,
                "neurons": [
                    {"uuid": "input-0", "type": "input"},
                    {"uuid": "hidden-0", "type": "hidden", "squash": "IDENTITY"},
                    {"uuid": "out-0", "type": "output", "squash": "IDENTITY"}
                ],
                "synapses": [
                    {"fromUUID": "input-0", "toUUID": "hidden-0", "weight": 1.0},
                    {"fromUUID": "hidden-0", "toUUID": "out-0", "weight": 1.0}
                ]
            }"#,
        )
        .expect("valid creature JSON");
        let counts = SynapseCounts::new(&creature);
        assert!(
            estimate_remove_neuron_net_gain(&creature, &counts, "out-0", COST_OF_GROWTH).is_none()
        );
        assert!(
            estimate_remove_neuron_net_gain(&creature, &counts, "absent", COST_OF_GROWTH).is_none()
        );
        assert!(
            estimate_remove_neuron_net_gain(&creature, &counts, "hidden-0", COST_OF_GROWTH)
                .is_some()
        );
    }
}

#[cfg(test)]
mod measured_proposal_tests {
    //! Issue #2601: the pure measured-removal decision.

    use super::{
        estimate_remove_neuron_net_gain, estimate_remove_neuron_net_gain_with_measured,
        propose_measured_neuron_removals,
    };
    use crate::analysis::constants::GAIN_FLOOR_NOISE_BACKSTOP;
    use crate::{CoordinatedStructuralOpJson, CreatureJson, NeuronJson, SynapseJson};
    use std::collections::HashMap;

    fn neuron(uuid: &str, neuron_type: &str) -> NeuronJson {
        NeuronJson {
            uuid: uuid.to_string(),
            neuron_type: neuron_type.to_string(),
            squash: "IDENTITY".to_string(),
            bias: 0.0,
        }
    }

    fn edge(from: &str, to: &str, weight: f32) -> SynapseJson {
        SynapseJson {
            from_uuid: from.to_string(),
            to_uuid: to.to_string(),
            weight,
            synapse_type: None,
        }
    }

    /// The harmful-vs-useful pair from the #2595 fixture: hidden-H worsens
    /// loss (removal lowers it), hidden-U is useful despite the larger
    /// recorded error (removal raises it).
    fn harmful_and_useful_creature() -> CreatureJson {
        CreatureJson {
            input: 3,
            output: 1,
            neurons: vec![
                neuron("hidden-H", "hidden"),
                neuron("hidden-U", "hidden"),
                neuron("output-0", "output"),
            ],
            synapses: vec![
                edge("input-0", "hidden-H", 1.0),
                edge("hidden-H", "output-0", -0.5),
                edge("input-1", "hidden-U", 1.0),
                edge("hidden-U", "output-0", 2.0),
                edge("input-2", "output-0", 1.0),
            ],
        }
    }

    /// The #2595 fixture's per-synapse sums, as the synapse pass would have
    /// computed them with the #2597 scorer: hidden-H +0.846 (removal lowers
    /// loss), hidden-U −0.923 (removal raises loss).
    fn fixture_sums() -> HashMap<String, (f32, usize)> {
        HashMap::from([
            ("hidden-H".to_string(), (0.846_153_86, 1)),
            ("hidden-U".to_string(), (-0.923_076_9, 1)),
        ])
    }

    #[test]
    fn the_harmful_neuron_is_proposed_and_the_useful_one_is_not() {
        let creature = harmful_and_useful_creature();
        let (candidates, measured, unscored) =
            propose_measured_neuron_removals(&creature, &fixture_sums());
        assert_eq!(unscored, 0);
        assert_eq!(candidates.len(), 1, "only the harmful neuron is proposed");
        assert_eq!(measured.len(), 1);
        assert!(matches!(
            &candidates[0].operations[0],
            CoordinatedStructuralOpJson::RemoveNeuron { neuron_uuid } if neuron_uuid == "hidden-H"
        ));
        assert!(
            candidates[0].expected_creature_score_gain > 0.0,
            "the proposal must carry a positive gain"
        );
    }

    #[test]
    fn the_error_term_and_the_saving_are_reported_separately_and_sum_to_the_gain() {
        let creature = harmful_and_useful_creature();
        let (candidates, measured, _) =
            propose_measured_neuron_removals(&creature, &fixture_sums());
        let candidate = &candidates[0];
        let comment = candidate.comment.as_deref().unwrap_or_default();
        // The comment names the measured term and the saving as separate
        // values whose sum is the emitted gain.
        let term = measured["hidden-H"];
        let saving = candidate.expected_creature_score_gain - term;
        assert!(
            comment.contains(&format!("measured error term {term:.6}")),
            "{comment}"
        );
        assert!(
            comment.contains(&format!("complexity saving {saving:.6}")),
            "{comment}"
        );
        assert!(
            (term + saving - candidate.expected_creature_score_gain).abs() < 1e-6,
            "the term and the saving must sum to the emitted gain"
        );
    }

    #[test]
    fn a_neuron_with_an_unscored_outgoing_synapse_is_skipped_and_counted() {
        let creature = harmful_and_useful_creature();
        let mut sums = fixture_sums();
        // hidden-H's one outgoing synapse was not scored (count 0).
        sums.insert("hidden-H".to_string(), (0.846_153_86, 0));
        let (candidates, measured, unscored) = propose_measured_neuron_removals(&creature, &sums);
        assert!(
            candidates.is_empty(),
            "no proposal with an unscored outgoing"
        );
        assert!(measured.is_empty());
        assert_eq!(unscored, 1, "the skip is counted under its reason");
    }

    #[test]
    fn a_non_positive_sum_yields_no_candidate() {
        let creature = harmful_and_useful_creature();
        let mut sums = fixture_sums();
        sums.insert("hidden-H".to_string(), (-0.01, 1));
        let (candidates, _, unscored) = propose_measured_neuron_removals(&creature, &sums);
        assert!(candidates.is_empty());
        assert_eq!(unscored, 0);
    }

    #[test]
    fn without_a_measured_term_the_estimate_is_unchanged() {
        let creature = harmful_and_useful_creature();
        let counts = crate::focus::SynapseCounts::new(&creature);
        let cost = 1e-7;
        let plain = estimate_remove_neuron_net_gain(&creature, &counts, "hidden-U", cost);
        let measured_none = estimate_remove_neuron_net_gain_with_measured(
            &creature, &counts, "hidden-U", cost, None,
        );
        assert_eq!(plain, measured_none, "None falls through to the estimate");
        let _ = GAIN_FLOOR_NOISE_BACKSTOP;
    }
}
