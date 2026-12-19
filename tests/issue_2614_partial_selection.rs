//! Issue #2614: differential tests for the partial-selection change.
//!
//! Each production function is compared, in full and bit for bit, with the
//! pre-change full-sort implementation held in `issue_2614_support`.

#![allow(clippy::cast_precision_loss)]
#![allow(clippy::cast_possible_truncation)]

mod issue_2614_support;

use issue_2614_support::{
    REFERENCE_THRESHOLD, SplitMix64, fan_in_candidates, focus_layers,
    reference_cap_fan_in_candidates, reference_hierarchical_focus_selection,
    reference_rank_input_scores, scored_inputs,
};
use neat_ai_discovery::analysis::detection::stats::pearson_correlation;
use neat_ai_discovery::analysis::recommendation::fan_in::{
    FanInCandidate, MAX_FAN_IN_CANDIDATES, MAX_INPUTS_PER_TARGET, cap_fan_in_candidates,
    detect_fan_in_candidates, rank_input_scores,
};
use neat_ai_discovery::focus::{
    AllocationStrategy, NeuronInfo, NeuronLayer, hierarchical_focus_selection,
};
use neat_ai_discovery::types::DiscoverRecord;
use neat_ai_discovery::{CreatureJson, NeuronJson};
use std::collections::HashMap;

// ===========================================================================
// rank_input_scores
// ===========================================================================

/// Owned form of a rank result: (uuid, corr bits, payload).
type Ranked = Vec<(String, u32, u32)>;

/// Run both implementations on `(uuid, corr)` pairs, payload = input position.
fn both_rank(scores: &[(String, f32)]) -> (Ranked, Ranked) {
    let build = || -> Vec<(&str, f32, u32)> {
        scores
            .iter()
            .enumerate()
            .map(|(i, (u, c))| (u.as_str(), *c, u32::try_from(i).unwrap()))
            .collect()
    };
    let own = |v: Vec<(&str, f32, u32)>| -> Ranked {
        v.into_iter()
            .map(|(u, c, p)| (u.to_string(), c.to_bits(), p))
            .collect()
    };
    (
        own(reference_rank_input_scores(build())),
        own(rank_input_scores(build())),
    )
}

fn assert_rank_agrees(scores: &[(String, f32)], what: &str) -> Ranked {
    let (reference, production) = both_rank(scores);
    assert_eq!(reference, production, "rank_input_scores differs: {what}");
    production
}

fn named(pairs: &[(&str, f32)]) -> Vec<(String, f32)> {
    pairs.iter().map(|(u, c)| ((*u).to_string(), *c)).collect()
}

#[test]
fn rank_literal_expected_order() {
    let scores = named(&[
        ("nan", f32::NAN),
        ("c", 0.4),
        ("inf", f32::INFINITY),
        ("a", -0.9),
        ("weak", 0.1),
        ("nneg", -f32::NAN),
        ("b", 0.6),
        ("ninf", f32::NEG_INFINITY),
        ("d", 0.3),
        ("e", -0.3),
        ("just-under", 0.299_999_98),
        ("tie-z", 0.5),
        ("tie-y", -0.5),
    ]);
    let got = assert_rank_agrees(&scores, "literal");
    let uuids: Vec<&str> = got.iter().map(|(u, _, _)| u.as_str()).collect();
    assert_eq!(
        uuids,
        ["a", "b", "tie-y", "tie-z", "c", "d", "e"],
        "strongest first, ties on UUID, threshold values kept, 0.29999998 dropped"
    );
}

#[test]
fn rank_non_finite_and_threshold_edges() {
    const { assert!(0.299_999_98_f32 < REFERENCE_THRESHOLD) };
    let scores = named(&[
        ("nan", f32::NAN),
        ("neg-nan", -f32::NAN),
        ("pinf", f32::INFINITY),
        ("ninf", f32::NEG_INFINITY),
        ("pos-eq", 0.3),
        ("neg-eq", -0.3),
        ("under", 0.299_999_98),
        ("neg-under", -0.299_999_98),
        ("pzero", 0.0),
        ("nzero", -0.0),
        ("one", 1.0),
        ("neg-one", -1.0),
    ]);
    let got = assert_rank_agrees(&scores, "non-finite and threshold edges");
    let uuids: Vec<&str> = got.iter().map(|(u, _, _)| u.as_str()).collect();
    assert_eq!(uuids, ["neg-one", "one", "neg-eq", "pos-eq"]);
}

#[test]
fn rank_zero_signs_only_in_filtered_region() {
    let scores = named(&[("z1", 0.0), ("z2", -0.0), ("z3", 0.0), ("z4", -0.0)]);
    let got = assert_rank_agrees(&scores, "zeros only");
    assert!(got.is_empty());
}

#[test]
fn rank_positive_and_negative_ties_break_on_uuid() {
    let scores = named(&[("b", 0.5), ("a", -0.5), ("d", -0.5), ("c", 0.5)]);
    let got = assert_rank_agrees(&scores, "sign ties");
    let uuids: Vec<&str> = got.iter().map(|(u, _, _)| u.as_str()).collect();
    assert_eq!(uuids, ["a", "b", "c", "d"]);
}

#[test]
fn rank_duplicate_keys_keep_input_order() {
    // 40 identical keys — beyond 2 × the window, so partial selection runs: the first 15 by position win.
    let scores: Vec<(String, f32)> = (0..40).map(|_| ("dup".to_string(), 0.7)).collect();
    let got = assert_rank_agrees(&scores, "duplicate keys");
    let payloads: Vec<u32> = got.iter().map(|(_, _, p)| *p).collect();
    assert_eq!(payloads, (0..15).collect::<Vec<u32>>());

    // Duplicates with -0.7 / 0.7 (same |corr|, same uuid): position order, bits kept.
    let mixed: Vec<(String, f32)> = (0..40)
        .map(|i| ("dup".to_string(), if i % 2 == 0 { 0.7 } else { -0.7 }))
        .collect();
    let got = assert_rank_agrees(&mixed, "duplicate keys, mixed sign");
    let payloads: Vec<u32> = got.iter().map(|(_, _, p)| *p).collect();
    assert_eq!(payloads, (0..15).collect::<Vec<u32>>());
}

#[test]
fn rank_window_boundary_counts() {
    for n in [0, 1, 14, 15, 16, 17, 30] {
        let scores = scored_inputs(7, n, 4);
        let got = assert_rank_agrees(&scores, &format!("{n} qualifying"));
        assert_eq!(got.len(), n.min(MAX_INPUTS_PER_TARGET));
    }
}

/// Adversarial list: duplicates, NaN/inf, threshold edges, zeros, qualifying.
fn mixed_scores(seed: u64, n: usize) -> Vec<(String, f32)> {
    let mut rng = SplitMix64::new(seed);
    let pool = n / 2 + 1;
    (0..n)
        .map(|_| {
            let uuid = format!("u-{:04}", rng.below(pool));
            let corr = match rng.below(14) {
                0 => f32::NAN,
                1 => -f32::NAN,
                2 => f32::INFINITY,
                3 => f32::NEG_INFINITY,
                4 => 0.3,
                5 => -0.3,
                6 => 0.299_999_98,
                7 => 0.0,
                8 => -0.0,
                9..=11 => {
                    let k = rng.below(4);
                    let sign = if rng.below(2) == 0 { 1.0 } else { -1.0 };
                    sign * (0.4 + k as f32 * 0.1)
                }
                _ => rng.unit_f32() * 2.0 - 1.0,
            };
            (uuid, corr)
        })
        .collect()
}

#[test]
fn rank_seeded_sweeps() {
    for seed in 0..50u64 {
        for n in [0usize, 1, 14, 15, 16, 17, 64, 500] {
            let qualifying = scored_inputs(seed, n, 1 + (seed as usize % 7));
            assert_rank_agrees(&qualifying, &format!("qualifying seed={seed} n={n}"));
            let mixed = mixed_scores(seed, n);
            assert_rank_agrees(&mixed, &format!("mixed seed={seed} n={n}"));
        }
    }
}

// ===========================================================================
// cap_fan_in_candidates
// ===========================================================================

/// Every field of a candidate, floats as bit patterns.
fn project(c: &FanInCandidate) -> String {
    let weights: Vec<u32> = c.input_weights.iter().map(|w| w.to_bits()).collect();
    format!(
        "{:?}|{}|{:?}|{}|{}|{}|{}|{}|{}|{}",
        c.input_uuids,
        c.target_uuid,
        weights,
        c.output_weight.to_bits(),
        c.activation,
        c.estimated_improvement.to_bits(),
        c.mean_input_error_correlation.to_bits(),
        c.input_mutual_correlation.to_bits(),
        c.sample_count,
        c.reason,
    )
}

fn project_all(v: &[FanInCandidate]) -> Vec<String> {
    v.iter().map(project).collect()
}

fn assert_cap_agrees(candidates: &[FanInCandidate], what: &str) -> Vec<FanInCandidate> {
    let reference = reference_cap_fan_in_candidates(candidates.to_vec());
    let production = cap_fan_in_candidates(candidates.to_vec());
    assert_eq!(
        project_all(&reference),
        project_all(&production),
        "cap_fan_in_candidates differs: {what}"
    );
    production
}

#[test]
fn cap_boundary_counts() {
    for n in [0usize, 1, 29, 30, 31, 500] {
        let got = assert_cap_agrees(&fan_in_candidates(11, n), &format!("n={n}"));
        assert_eq!(got.len(), n.min(MAX_FAN_IN_CANDIDATES));
    }
}

#[test]
fn cap_seeded_sweeps() {
    for seed in 0..50u64 {
        for n in [0usize, 29, 30, 31, 64, 500] {
            assert_cap_agrees(&fan_in_candidates(seed, n), &format!("seed={seed} n={n}"));
        }
    }
}

fn candidate(improvement: f32, target: &str, inputs: [&str; 2], tag: usize) -> FanInCandidate {
    FanInCandidate {
        input_uuids: inputs.iter().map(ToString::to_string).collect(),
        target_uuid: target.to_string(),
        input_weights: vec![tag as f32, -(tag as f32)],
        output_weight: 0.1,
        activation: "TANH".to_string(),
        estimated_improvement: improvement,
        mean_input_error_correlation: 0.5,
        input_mutual_correlation: 0.2,
        sample_count: tag,
        reason: format!("tag-{tag}"),
    }
}

#[test]
fn cap_non_finite_improvements() {
    let specials = [
        f32::NAN,
        -f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        1.0,
    ];
    let mut rng = SplitMix64::new(99);
    let candidates: Vec<FanInCandidate> = (0..80)
        .map(|i| {
            let imp = specials[rng.below(specials.len())];
            candidate(imp, "t", ["a", if i % 2 == 0 { "b" } else { "c" }], i)
        })
        .collect();
    assert_cap_agrees(&candidates, "NaN / inf / signed zero improvements");
}

#[test]
fn cap_exact_ties_and_duplicate_keys_keep_input_order() {
    // 70 candidates (beyond 2 × the cap) with an identical key but distinct payloads.
    let candidates: Vec<FanInCandidate> = (0..70)
        .map(|i| candidate(2.0, "t", ["a", "b"], i))
        .collect();
    let got = assert_cap_agrees(&candidates, "all keys equal");
    let tags: Vec<usize> = got.iter().map(|c| c.sample_count).collect();
    assert_eq!(tags, (0..MAX_FAN_IN_CANDIDATES).collect::<Vec<_>>());
}

#[test]
fn cap_literal_expected_order() {
    let candidates = vec![
        candidate(1.0, "t2", ["a", "b"], 0),
        candidate(3.0, "t1", ["a", "c"], 1),
        candidate(3.0, "t1", ["a", "b"], 2),
        candidate(2.0, "t1", ["a", "b"], 3),
    ];
    let got = assert_cap_agrees(&candidates, "literal");
    let tags: Vec<usize> = got.iter().map(|c| c.sample_count).collect();
    assert_eq!(tags, [2, 1, 3, 0]);
}

// ===========================================================================
// detect_fan_in_candidates, end to end
// ===========================================================================

// 64 samples of small integers with an integer mean (see `zero_mod_64`) keep
// every f32 sum exact, so correlations do not depend on `HashMap` iteration
// order and the comparison can be bit for bit.
const SAMPLES: u32 = 64;
const QUALIFYING_INPUTS: usize = 40;
const NOISE_INPUTS: usize = 3;

fn rec(uuid: &str, obs_index: u32, activation: f32, error: f32) -> DiscoverRecord {
    DiscoverRecord {
        obs_index,
        neuron_uuid: uuid.to_string(),
        value: Some(activation),
        activation,
        errors: vec![error],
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

type Records = Vec<(String, Vec<DiscoverRecord>)>;

/// Nudge elements by one so the sum is a multiple of `SAMPLES` (integer mean).
fn zero_mod_64(series: &mut [f32]) {
    let sum = series.iter().sum::<f32>() as i64;
    let rem = sum.rem_euclid(i64::from(SAMPLES));
    let (step, count) = if rem <= i64::from(SAMPLES) / 2 {
        (-1.0, rem)
    } else {
        (1.0, i64::from(SAMPLES) - rem)
    };
    for v in series.iter_mut().take(usize::try_from(count).unwrap()) {
        *v += step;
    }
}

/// One target error series plus per-input activation series.
fn fan_in_fixture() -> (Vec<String>, Vec<Vec<f32>>, Vec<f32>) {
    let mut rng = SplitMix64::new(2614);
    let mut errors: Vec<f32> = (0..SAMPLES).map(|_| (rng.below(17) as f32) - 8.0).collect();
    zero_mod_64(&mut errors);
    let mut uuids = Vec::new();
    let mut acts = Vec::new();
    for i in 0..QUALIFYING_INPUTS + NOISE_INPUTS {
        uuids.push(format!("input-{i:02}"));
        // Slower growth keeps most of the 40 correlated inputs above the 0.3 threshold (34 qualify, noise amplitude <= 23 against errors in -8..=8).
        let amplitude = 4 + i / 2;
        let mut series: Vec<f32> = errors
            .iter()
            .map(|&e| {
                let noise = (rng.below(2 * amplitude + 1) as f32) - amplitude as f32;
                if i < QUALIFYING_INPUTS {
                    e + noise
                } else {
                    noise
                }
            })
            .collect();
        zero_mod_64(&mut series);
        acts.push(series);
    }
    (uuids, acts, errors)
}

fn build_creature(
    keep: &[usize],
    uuids: &[String],
    acts: &[Vec<f32>],
    errors: &[f32],
) -> (CreatureJson, Records) {
    let mut neurons: Vec<NeuronJson> = keep.iter().map(|&i| neuron(&uuids[i], "input")).collect();
    let input = neurons.len();
    neurons.push(neuron("output-1", "output"));

    let mut records: Records = vec![(
        "output-1".to_string(),
        (0..SAMPLES)
            .zip(errors)
            .map(|(j, &e)| rec("output-1", j, 0.5, e))
            .collect(),
    )];
    for &i in keep {
        records.push((
            uuids[i].clone(),
            (0..SAMPLES)
                .zip(&acts[i])
                .map(|(j, &a)| rec(&uuids[i], j, a, 0.0))
                .collect(),
        ));
    }
    (
        CreatureJson {
            neurons,
            synapses: Vec::new(),
            input,
            output: 1,
        },
        records,
    )
}

#[test]
fn detect_full_equals_detect_on_reference_top_inputs() {
    let (uuids, acts, errors) = fan_in_fixture();

    // Correlations exactly as `detect_fan_in_candidates` computes them.
    let scores: Vec<(String, f32)> = uuids
        .iter()
        .zip(&acts)
        .map(|(u, a)| (u.clone(), pearson_correlation(a, &errors)))
        .collect();
    let qualifying = scores
        .iter()
        .filter(|(_, c)| c.is_finite() && c.abs() >= REFERENCE_THRESHOLD)
        .count();
    assert!(
        qualifying > 2 * MAX_INPUTS_PER_TARGET,
        "positive control: need more than {} qualifying inputs to reach the partial path, got {qualifying}",
        2 * MAX_INPUTS_PER_TARGET
    );

    let kept: Vec<String> = reference_rank_input_scores(
        scores
            .iter()
            .map(|(u, c)| (u.as_str(), *c, ()))
            .collect::<Vec<_>>(),
    )
    .into_iter()
    .map(|(u, _, ())| u.to_string())
    .collect();
    assert_eq!(kept.len(), MAX_INPUTS_PER_TARGET);

    let all: Vec<usize> = (0..uuids.len()).collect();
    let restricted: Vec<usize> = all
        .iter()
        .copied()
        .filter(|&i| kept.contains(&uuids[i]))
        .collect();
    assert_eq!(restricted.len(), MAX_INPUTS_PER_TARGET);

    let (full_creature, full_records) = build_creature(&all, &uuids, &acts, &errors);
    let (small_creature, small_records) = build_creature(&restricted, &uuids, &acts, &errors);

    let full = detect_fan_in_candidates(&full_creature, &full_records, &None);
    let small = detect_fan_in_candidates(&small_creature, &small_records, &None);

    assert!(
        full.len() >= 5,
        "positive control: expected several candidates, got {}",
        full.len()
    );
    assert_eq!(
        project_all(&full),
        project_all(&small),
        "the 15-input restriction must give the identical candidate list"
    );
}

// ===========================================================================
// hierarchical_focus_selection
// ===========================================================================

const STRATEGIES: [AllocationStrategy; 3] = [
    AllocationStrategy::Equal,
    AllocationStrategy::Proportional,
    AllocationStrategy::OutputFirst,
];

fn empty_creature() -> CreatureJson {
    CreatureJson {
        neurons: Vec::new(),
        synapses: Vec::new(),
        input: 0,
        output: 0,
    }
}

fn layer(depth: usize, uuids: &[String]) -> NeuronLayer {
    NeuronLayer {
        depth,
        neurons: uuids
            .iter()
            .map(|u| NeuronInfo {
                uuid: u.clone(),
                neuron_type: "hidden".to_string(),
            })
            .collect(),
    }
}

fn ids(prefix: &str, range: std::ops::Range<usize>) -> Vec<String> {
    range.map(|i| format!("{prefix}{i:03}")).collect()
}

/// Compare every strategy; returns the production result per strategy.
fn assert_focus_agrees(
    layers: &[NeuronLayer],
    max_focus: usize,
    scores: &HashMap<String, f32>,
    what: &str,
) -> Vec<Vec<String>> {
    let creature = empty_creature();
    STRATEGIES
        .iter()
        .map(|&strategy| {
            let reference = reference_hierarchical_focus_selection(
                &creature, layers, max_focus, strategy, scores,
            );
            let production =
                hierarchical_focus_selection(&creature, layers, max_focus, strategy, scores);
            assert_eq!(
                reference, production,
                "hierarchical_focus_selection differs: {what} max_focus={max_focus} {strategy:?}"
            );
            production
        })
        .collect()
}

#[test]
fn focus_empty_inputs() {
    let scores = HashMap::new();
    for max_focus in [0, 3] {
        for out in assert_focus_agrees(&[], max_focus, &scores, "no layers") {
            assert!(out.is_empty());
        }
    }
    let empty_layers = vec![layer(1, &[]), layer(2, &[])];
    for out in assert_focus_agrees(&empty_layers, 5, &scores, "empty neuron vecs") {
        assert!(out.is_empty());
    }
}

#[test]
fn focus_literal_expected_selection() {
    let a = ids("a", 0..4);
    let b = ids("b", 0..4);
    let layers = vec![layer(1, &a), layer(2, &b)];
    let mut scores = HashMap::new();
    for (u, s) in [("a000", 1.0), ("a001", 5.0), ("a002", 5.0), ("a003", 0.5)] {
        scores.insert(u.to_string(), s);
    }
    for (u, s) in [("b000", 2.0), ("b001", 9.0), ("b002", 1.0)] {
        scores.insert(u.to_string(), s);
    }
    // b003 is unscored: treated as 0.0.
    let out = assert_focus_agrees(&layers, 4, &scores, "literal");
    // Equal / Proportional: 2 per layer; Layer 1 keeps a001, a002 (tie on
    // score, then UUID); layer 2 keeps b001, b000.
    let expected: Vec<String> = ["a001", "a002", "b001", "b000"]
        .iter()
        .map(ToString::to_string)
        .collect();
    assert_eq!(out[0], expected);
    assert_eq!(out[1], expected);
}

#[test]
fn focus_uneven_layers_and_redistribution() {
    let layers = vec![
        layer(1, &ids("a", 0..1)),
        layer(2, &ids("b", 0..7)),
        layer(3, &[]),
        layer(4, &ids("d", 0..30)),
    ];
    let mut scores = HashMap::new();
    for (k, u) in layers
        .iter()
        .flat_map(|l| l.neurons.iter().map(|n| n.uuid.clone()))
        .enumerate()
    {
        scores.insert(u, (k % 5) as f32);
    }
    for max_focus in [1, 2, 3, 8, 12, 20, 38, 39, 100] {
        assert_focus_agrees(&layers, max_focus, &scores, "uneven");
    }

    // Allocation larger than the layer: layer 1 has 2 neurons but is offered
    // many slots under Equal; the leftover moves on.
    let small_then_big = vec![layer(1, &ids("s", 0..2)), layer(2, &ids("l", 0..20))];
    let out = assert_focus_agrees(&small_then_big, 12, &HashMap::new(), "redistribution");
    assert_eq!(out[0].len(), 12);
}

#[test]
fn focus_redistribution_second_pass() {
    // The final layer is short, so slots are left over after the first pass
    // and must be refilled from earlier layers (output layers first).
    let layers = vec![
        layer(1, &ids("a", 0..10)),
        layer(2, &ids("b", 0..10)),
        layer(3, &ids("c", 0..1)),
    ];
    let mut scores = HashMap::new();
    for (k, u) in ids("a", 0..10)
        .into_iter()
        .chain(ids("b", 0..10))
        .enumerate()
    {
        scores.insert(u, k as f32 % 4.0);
    }
    for max_focus in [3, 6, 9, 15, 21] {
        assert_focus_agrees(&layers, max_focus, &scores, "second pass");
    }
}

#[test]
fn focus_non_finite_and_missing_scores() {
    let layers = vec![layer(1, &ids("a", 0..12)), layer(2, &ids("b", 0..12))];
    let specials = [
        f32::NAN,
        -f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        1.0,
    ];
    let mut rng = SplitMix64::new(5);
    let mut scores = HashMap::new();
    for u in ids("a", 0..12).into_iter().chain(ids("b", 0..12)) {
        if rng.below(4) != 0 {
            scores.insert(u, specials[rng.below(specials.len())]);
        }
    }
    for max_focus in [0, 1, 4, 11, 12, 24, 31] {
        assert_focus_agrees(&layers, max_focus, &scores, "non-finite scores");
    }
}

#[test]
fn focus_duplicate_uuids_within_and_across_layers() {
    let layers = vec![
        layer(
            1,
            &["x".into(), "x".into(), "y".into(), "x".into(), "z".into()],
        ),
        layer(2, &["y".into(), "x".into(), "w".into(), "w".into()]),
    ];
    let mut scores = HashMap::new();
    scores.insert("x".to_string(), 1.0);
    scores.insert("y".to_string(), 1.0);
    scores.insert("w".to_string(), 2.0);
    for max_focus in 0..=12 {
        assert_focus_agrees(&layers, max_focus, &scores, "duplicate uuids");
    }
}

#[test]
fn focus_oversized_and_zero_quota() {
    let (layers, scores) = focus_layers(3, 40, 4);
    for out in assert_focus_agrees(&layers, 0, &scores, "no quota") {
        assert!(out.is_empty());
    }
    for out in assert_focus_agrees(&layers, 47, &scores, "oversized quota") {
        assert_eq!(out.len(), 40, "every neuron selected exactly once");
    }
}

#[test]
fn focus_seeded_sweeps() {
    for seed in 0..50u64 {
        for n in [0usize, 1, 8, 15, 16, 100, 1000] {
            let layer_count = 1 + (seed as usize % 6);
            let (layers, mut scores) = focus_layers(seed, n, layer_count);
            // Sprinkle in non-finite scores on some seeds.
            if seed % 3 == 0 {
                let mut rng = SplitMix64::new(seed + 1000);
                for l in &layers {
                    for neuron in &l.neurons {
                        match rng.below(20) {
                            0 => {
                                scores.insert(neuron.uuid.clone(), f32::NAN);
                            }
                            1 => {
                                scores.insert(neuron.uuid.clone(), f32::INFINITY);
                            }
                            2 => {
                                scores.insert(neuron.uuid.clone(), f32::NEG_INFINITY);
                            }
                            _ => {}
                        }
                    }
                }
            }
            for max_focus in [0, 1, 5, n / 2, n, n + 7] {
                assert_focus_agrees(
                    &layers,
                    max_focus,
                    &scores,
                    &format!("seed={seed} n={n} layers={layer_count}"),
                );
            }
        }
    }
}
