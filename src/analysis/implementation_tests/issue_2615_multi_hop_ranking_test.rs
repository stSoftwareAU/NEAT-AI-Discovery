//! Differential tests for the multi-hop ranking stages (Issue #2615).
//!
//! The legacy stages below are verbatim copies of the pre-change `sort_by` plus
//! `truncate` code. The new stages must reproduce them exactly, including tie order.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)] // Test-only PRNG and fixture casts, bounded by construction (Issue #2615)

use super::{
    MAX_INTERMEDIATES_PER_TARGET, MAX_TOTAL_CANDIDATES, MultiHopCandidate,
    detect_multi_hop_candidates, rank_final_candidates, rank_intermediates,
};
use crate::types::DiscoverRecord;
use crate::{CreatureJson, NeuronJson, SynapseJson};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Verbatim pre-change intermediate stage.
fn legacy_rank_intermediates(intermediates: &mut Vec<(&str, f32)>) {
    intermediates.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
    intermediates.truncate(MAX_INTERMEDIATES_PER_TARGET);
}

/// Verbatim pre-change final stage (the retain before it stays in the detector).
fn legacy_rank_final_candidates(candidates: &mut Vec<MultiHopCandidate>) {
    candidates.sort_by(|a, b| b.estimated_improvement.total_cmp(&a.estimated_improvement));
    candidates.truncate(MAX_TOTAL_CANDIDATES);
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

/// Seeded value generator: random bit patterns, a special-value pool, heavy
/// repeats (ties at any cutoff), a descending-by-magnitude run, or an ascending run.
fn gen_values(rng: &mut XorShift64, n: usize) -> Vec<f32> {
    let mode = rng.below(5);
    let specials = [
        0.0,
        -0.0,
        NAN_A,
        NAN_B,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.5,
        -0.5,
    ];
    (0..n)
        .map(|i| match mode {
            0 => f32::from_bits(rng.next_u64() as u32),
            1 => specials[rng.below(specials.len())],
            2 => [1.0, -1.0, 0.5][rng.below(3)],
            3 => {
                let magnitude = (n - i) as f32;
                if i % 2 == 0 { magnitude } else { -magnitude }
            }
            _ => i as f32 - n as f32 / 2.0,
        })
        .collect()
}

fn intermediates_from_corrs<'a>(names: &'a [String], corrs: &[f32]) -> Vec<(&'a str, f32)> {
    names
        .iter()
        .map(String::as_str)
        .zip(corrs.iter().copied())
        .collect()
}

fn check_intermediates(corrs: &[f32]) {
    let names: Vec<String> = (0..corrs.len()).map(|i| format!("n-{i}")).collect();
    let mut expected = intermediates_from_corrs(&names, corrs);
    legacy_rank_intermediates(&mut expected);
    let actual = rank_intermediates(intermediates_from_corrs(&names, corrs));
    let view = |v: &[(&str, f32)]| {
        v.iter()
            .map(|&(name, corr)| (name.to_string(), corr.to_bits()))
            .collect::<Vec<_>>()
    };
    assert_eq!(view(&actual), view(&expected), "pool of {}", corrs.len());
}

fn candidate(i: usize, gain: f32) -> MultiHopCandidate {
    MultiHopCandidate {
        path: vec![format!("p-{i}"), "target".to_string()],
        estimated_improvement: gain,
        correlation_strength: -(i as f32),
    }
}

fn check_final(gains: &[f32]) {
    let build = || {
        gains
            .iter()
            .enumerate()
            .map(|(i, &gain)| candidate(i, gain))
            .collect::<Vec<_>>()
    };
    let mut expected = build();
    legacy_rank_final_candidates(&mut expected);
    let actual = rank_final_candidates(build());
    let view = |v: &[MultiHopCandidate]| {
        v.iter()
            .map(|c| {
                (
                    c.path.clone(),
                    c.estimated_improvement.to_bits(),
                    c.correlation_strength.to_bits(),
                )
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(view(&actual), view(&expected), "pool of {}", gains.len());
}

#[test]
fn intermediates_fixed_sizes_match_legacy() {
    let mut rng = XorShift64::new(7);
    // 21 and above take the partial-selection path (more than twice the cap of 10).
    for n in [0, 1, 9, 10, 11, 20, 21, 40, 200] {
        for _ in 0..20 {
            let corrs = gen_values(&mut rng, n);
            check_intermediates(&corrs);
        }
    }
}

#[test]
fn intermediates_with_ties_straddling_the_cutoff_match_legacy() {
    // Magnitudes tie across signs (-0.5 and 0.5) and cross the cap of 10.
    let corrs = [
        0.5,
        -0.5,
        0.5,
        -0.9,
        0.9,
        0.3,
        -0.3,
        0.0,
        -0.0,
        0.5,
        -0.5,
        0.9,
        NAN_A,
        NAN_B,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    for end in 0..=corrs.len() {
        check_intermediates(&corrs[..end]);
    }
}

#[test]
fn final_fixed_sizes_match_legacy() {
    let mut rng = XorShift64::new(13);
    // 101 and above take the partial-selection path (more than twice the cap of 50).
    for n in [0, 49, 50, 51, 100, 101, 500] {
        for _ in 0..20 {
            let gains = gen_values(&mut rng, n);
            check_final(&gains);
        }
    }
}

#[test]
fn final_ties_straddling_the_cutoff_match_legacy() {
    let gains: Vec<f32> = (0..120)
        .map(|i| match i % 4 {
            0 => 0.25,
            1 => 0.5,
            2 => 0.0,
            _ => -0.0,
        })
        .collect();
    check_final(&gains);
}

#[test]
fn final_already_ordered_inputs_match_legacy() {
    let desc: Vec<f32> = (0..80).rev().map(|i| i as f32).collect();
    let asc: Vec<f32> = (0..80).map(|i| i as f32).collect();
    check_final(&desc);
    check_final(&asc);
}

#[test]
fn seeded_random_sizes_match_legacy() {
    for seed in 1..=60u64 {
        let mut rng = XorShift64::new(seed);
        let corr_n = rng.below(40);
        let corrs = gen_values(&mut rng, corr_n);
        check_intermediates(&corrs);

        let gain_n = rng.below(2001);
        let gains = gen_values(&mut rng, gain_n);
        check_final(&gains);
    }
}

// ---------------------------------------------------------------------------
// Detector-level deadline and ordering tests
// ---------------------------------------------------------------------------

fn record(neuron_uuid: &str, obs_index: u32, activation: f32, errors: Vec<f32>) -> DiscoverRecord {
    DiscoverRecord {
        obs_index,
        neuron_uuid: neuron_uuid.to_string(),
        value: Some(activation),
        activation,
        errors,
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

const OBS_COUNT: u32 = 30;

/// One output target with a linear error ramp, and four inputs whose activations
/// are that ramp plus a different periodic perturbation each. The perturbations give
/// the inputs distinct correlation strengths with the error, so the detector's output
/// order is fully determined. Tie order in the detector's pool depends on `HashSet`
/// iteration, so exact ties would make the output non-deterministic across calls.
fn fixture() -> (CreatureJson, Vec<(String, Vec<DiscoverRecord>)>) {
    let creature = CreatureJson {
        neurons: vec![
            neuron("in-a", "input"),
            neuron("in-b", "input"),
            neuron("in-c", "input"),
            neuron("in-d", "input"),
            neuron("out", "output"),
        ],
        synapses: vec![SynapseJson {
            from_uuid: "in-d".to_string(),
            to_uuid: "out".to_string(),
            weight: 0.4,
            synapse_type: None,
        }],
        input: 4,
        output: 1,
    };

    let mut records: Vec<(String, Vec<DiscoverRecord>)> = Vec::new();
    records.push((
        "out".to_string(),
        (0..OBS_COUNT)
            .map(|i| record("out", i, 0.0, vec![i as f32 / OBS_COUNT as f32]))
            .collect(),
    ));
    let amplitudes = [1.0_f32, 2.0, 3.0, 4.0];
    let multipliers = [3_usize, 4, 5, 6];
    for (k, name) in ["in-a", "in-b", "in-c", "in-d"].into_iter().enumerate() {
        let activations: Vec<DiscoverRecord> = (0..OBS_COUNT)
            .map(|i| {
                let wobble = ((i as usize * multipliers[k]) % 7) as f32;
                record(name, i, i as f32 + amplitudes[k] * wobble, vec![])
            })
            .collect();
        records.push((name.to_string(), activations));
    }
    (creature, records)
}

#[test]
fn elapsed_deadline_returns_no_candidates() {
    let (creature, records) = fixture();
    let elapsed = Some(UNIX_EPOCH);
    assert!(detect_multi_hop_candidates(&creature, &records, &elapsed).is_empty());
}

#[test]
fn unbounded_and_far_future_deadlines_match() {
    let (creature, records) = fixture();
    let far = Some(SystemTime::now() + Duration::from_secs(86_400));
    let unbounded = detect_multi_hop_candidates(&creature, &records, &None);
    let bounded = detect_multi_hop_candidates(&creature, &records, &far);
    // Detector-internal f32 summation order follows HashMap iteration, so estimated_improvement is not bit-identical across calls even with no deadline; the bit-exact comparison lives in the stage-level differential tests in this file.
    let paths = |v: &[MultiHopCandidate]| {
        v.iter()
            .map(|c| c.path.clone())
            .collect::<Vec<Vec<String>>>()
    };
    assert_eq!(paths(&bounded), paths(&unbounded));
    assert_eq!(bounded.len(), unbounded.len());
    for (b, u) in bounded.iter().zip(unbounded.iter()) {
        let (a, c) = (b.estimated_improvement, u.estimated_improvement);
        assert!(
            (a - c).abs() <= 1e-5 * a.abs().max(c.abs()),
            "estimated_improvement differs beyond tolerance: {a:?} vs {c:?}"
        );
    }
}

#[test]
fn detector_output_is_non_increasing_capped_and_non_empty() {
    let (creature, records) = fixture();
    let candidates = detect_multi_hop_candidates(&creature, &records, &None);
    assert!(
        !candidates.is_empty(),
        "positive control: the fixture must yield candidates"
    );
    assert!(candidates.len() <= MAX_TOTAL_CANDIDATES);
    for pair in candidates.windows(2) {
        assert!(
            pair[0]
                .estimated_improvement
                .total_cmp(&pair[1].estimated_improvement)
                .is_ge(),
            "candidates must be ordered best first: {:?} then {:?}",
            pair[0].estimated_improvement,
            pair[1].estimated_improvement
        );
    }
}
