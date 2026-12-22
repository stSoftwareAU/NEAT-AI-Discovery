//! Differential tests for `truncate_combined_synapse_candidate_sets` (Issue #2615).
//!
//! `legacy_truncate_combined_synapse_candidate_sets` is a verbatim copy of the
//! pre-change function. The gain-ranked branch now uses partial selection, so both
//! branches must match the legacy output exactly, including tie order.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)] // Test-only PRNG and fixture casts, bounded by construction (Issue #2615)

use super::truncate_combined_synapse_candidate_sets;
use crate::CandidateSynapseJson;
use crate::CoordinatedStructuralCandidateJson;

/// Truncate synapse candidate buckets to a global cap, preserving ordering semantics.
pub(crate) fn legacy_truncate_combined_synapse_candidate_sets(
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

    combined.sort_by(|a, b| score(b).total_cmp(&score(a)));
    combined.truncate(limit);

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

/// Tiny xorshift64 PRNG with fixed seeds, so no dependency is needed.
struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next_u64() % bound as u64) as usize
    }
}

const NAN_A: f32 = f32::from_bits(0x7fc0_0001);
const NAN_B: f32 = f32::from_bits(0xffc0_0000);

fn synapse(prefix: &str, index: usize, gain: f32) -> CandidateSynapseJson {
    CandidateSynapseJson {
        from_neuron_uuid: format!("{prefix}-{index}"),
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

fn coordinated(index: usize, gain: f32) -> CoordinatedStructuralCandidateJson {
    CoordinatedStructuralCandidateJson {
        remove_neuron_compensation: None,
        constant_neuron_bias_fold: None,
        operations: Vec::new(),
        expected_creature_score_gain: gain,
        comment: Some(format!("c-{index}")),
    }
}

struct Buckets {
    helpful: Vec<CandidateSynapseJson>,
    harmful: Vec<CandidateSynapseJson>,
    coordinated: Vec<CoordinatedStructuralCandidateJson>,
}

/// Builds fresh buckets from gain slices. Helpful ids are `h-<i>`, harmful `x-<i>`,
/// and coordinated comments `c-<i>`, so every item is distinguishable.
fn buckets(helpful: &[f32], harmful: &[f32], coordinated_gains: &[f32]) -> Buckets {
    Buckets {
        helpful: helpful
            .iter()
            .enumerate()
            .map(|(i, &g)| synapse("h", i, g))
            .collect(),
        harmful: harmful
            .iter()
            .enumerate()
            .map(|(i, &g)| synapse("x", i, g))
            .collect(),
        coordinated: coordinated_gains
            .iter()
            .enumerate()
            .map(|(i, &g)| coordinated(i, g))
            .collect(),
    }
}

type Viewed = (
    Vec<(String, u32)>,
    Vec<(String, u32)>,
    Vec<(Option<String>, u32)>,
);

fn view(
    (helpful, harmful, coordinated): &(
        Vec<CandidateSynapseJson>,
        Vec<CandidateSynapseJson>,
        Vec<CoordinatedStructuralCandidateJson>,
    ),
) -> Viewed {
    (
        helpful
            .iter()
            .map(|c| {
                (
                    c.from_neuron_uuid.clone(),
                    c.expected_creature_score_gain.to_bits(),
                )
            })
            .collect(),
        harmful
            .iter()
            .map(|c| {
                (
                    c.from_neuron_uuid.clone(),
                    c.expected_creature_score_gain.to_bits(),
                )
            })
            .collect(),
        coordinated
            .iter()
            .map(|c| (c.comment.clone(), c.expected_creature_score_gain.to_bits()))
            .collect(),
    )
}

/// Runs both `diversify` modes through the legacy and new functions and asserts the
/// ordered outputs are identical.
fn assert_matches_legacy(helpful: &[f32], harmful: &[f32], coordinated: &[f32], limit: usize) {
    for diversify in [false, true] {
        let b = buckets(helpful, harmful, coordinated);
        let expected = legacy_truncate_combined_synapse_candidate_sets(
            b.helpful,
            b.harmful,
            b.coordinated,
            limit,
            diversify,
        );
        let b = buckets(helpful, harmful, coordinated);
        let actual = truncate_combined_synapse_candidate_sets(
            b.helpful,
            b.harmful,
            b.coordinated,
            limit,
            diversify,
        );
        assert_eq!(
            view(&actual),
            view(&expected),
            "limit {limit}, diversify {diversify}, gains {helpful:?} {harmful:?} {coordinated:?}"
        );
    }
}

fn assert_all_limits(helpful: &[f32], harmful: &[f32], coordinated: &[f32]) {
    let total = helpful.len() + harmful.len() + coordinated.len();
    for limit in [0, 1, total.saturating_sub(1), total, total + 1, usize::MAX] {
        assert_matches_legacy(helpful, harmful, coordinated, limit);
    }
}

#[test]
fn all_buckets_empty_matches_legacy() {
    assert_all_limits(&[], &[], &[]);
}

#[test]
fn one_or_two_buckets_empty_match_legacy() {
    let gains = [0.9, 0.4, 0.4, 0.1];
    assert_all_limits(&gains, &[], &[]);
    assert_all_limits(&[], &gains, &[]);
    assert_all_limits(&[], &[], &gains);
    assert_all_limits(&gains, &gains, &[]);
    assert_all_limits(&[], &gains, &gains);
    assert_all_limits(&gains, &[], &gains);
}

#[test]
fn distinct_gains_match_legacy_at_every_limit() {
    let helpful = [0.9, 0.3, 0.6];
    let harmful = [0.8, 0.1, 0.5];
    let coordinated = [0.7, 0.2, 0.4];
    for limit in 0..=10 {
        assert_matches_legacy(&helpful, &harmful, &coordinated, limit);
    }
    assert_matches_legacy(&helpful, &harmful, &coordinated, usize::MAX);
}

#[test]
fn ties_at_the_cutoff_span_all_three_categories() {
    let helpful = [0.5, 0.5, 0.9];
    let harmful = [0.5, 0.2];
    let coordinated = [0.5, 0.5, 0.1];
    for limit in 0..=9 {
        assert_matches_legacy(&helpful, &harmful, &coordinated, limit);
    }
}

#[test]
fn signed_zeros_match_legacy() {
    assert_all_limits(&[0.0, -0.0], &[-0.0, 0.0], &[0.0, -0.0, 1.0]);
}

#[test]
fn nan_payloads_and_infinities_match_legacy() {
    assert_all_limits(
        &[NAN_A, f32::INFINITY],
        &[NAN_B, f32::NEG_INFINITY],
        &[f32::INFINITY, NAN_A, 0.5],
    );
}

#[test]
fn already_descending_inputs_match_legacy() {
    assert_all_limits(&[3.0, 2.0, 1.0], &[2.5, 0.5], &[1.5, 1.0]);
}

/// Seeded gain generator: random bit patterns, a special-value pool, or heavy
/// repeats that tie across all three categories.
fn gen_gains(rng: &mut XorShift64, n: usize) -> Vec<f32> {
    let mode = rng.below(3);
    let specials = [
        0.0,
        -0.0,
        0.5,
        -0.5,
        NAN_A,
        NAN_B,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    (0..n)
        .map(|_| match mode {
            0 => f32::from_bits(rng.next_u64() as u32),
            1 => specials[rng.below(specials.len())],
            _ => [0.25, 0.5, 0.75][rng.below(3)],
        })
        .collect()
}

#[test]
fn seeded_random_cases_match_legacy() {
    for seed in 1..=300u64 {
        let mut rng = XorShift64::new(seed);
        let helpful_n = rng.below(13);
        let harmful_n = rng.below(13);
        let coordinated_n = rng.below(13);
        let helpful = gen_gains(&mut rng, helpful_n);
        let harmful = gen_gains(&mut rng, harmful_n);
        let coordinated_gains = gen_gains(&mut rng, coordinated_n);
        let total = helpful_n + harmful_n + coordinated_n;
        let limit = match rng.below(7) {
            0 => 0,
            1 => 1,
            2 => total.saturating_sub(1),
            3 => total,
            4 => total + 1,
            5 => usize::MAX,
            _ => rng.below(total + 2),
        };
        assert_matches_legacy(&helpful, &harmful, &coordinated_gains, limit);
    }
}

#[test]
fn large_tied_pool_takes_partial_path_and_matches_legacy() {
    // 120 items with a limit of 10 is far above twice the limit, so the gain-ranked
    // branch runs partial selection. Gains tie in every bucket and across buckets.
    let gains: Vec<f32> = (0..40).map(|i| [0.25, 0.5, 0.75, 0.5][i % 4]).collect();
    for limit in [1, 9, 10, 11, 59, 60, 61] {
        assert_matches_legacy(&gains, &gains, &gains, limit);
    }
}
