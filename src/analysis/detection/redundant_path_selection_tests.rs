//! Issue #2616: differential tests for the redundant-path fan-in selection.
//!
//! The head code ([`select_redundant_path_fan_in`] and the scan built on it) is
//! compared against the pre-change implementation, kept verbatim in this file.
//! The pre-change selection (a full stable sort on `|existing_weight|`, then
//! truncate, then a sort back to original index order) and the pre-change pair
//! scan are copied from base commit `4ed4e1e`
//! (`git show 4ed4e1e:src/analysis/detection/redundant_path.rs`, function
//! `detect_redundant_paths_observed`). The only changes are that the reference
//! scan reports which pair it visited (`on_pair(i, j)` carries the two original
//! indices) and calls [`reference_select`] for selection.
//!
//! This is single-threaded CPU code, so there is no worker count or backend to
//! vary. Fixtures come from a fixed-seed `SplitMix64` generator, so every run is
//! deterministic.
//!
//! Production's exact pair visitation order is recovered by
//! `production_pair_visitation_order_matches_reference`, which steps a simulated
//! deadline cutoff one pair at a time and diffs the emitted candidate sets. Its
//! fixtures are random, tied, repeated (0.5) and opposite-sign weights above the
//! cap, plus an at-cap fixture with interleaved invalid paths.
//!
//! `production_full_pair_visitation_order_matches_reference` verifies all 2,016
//! visit positions through 15 cover fixtures (identical samples on a cluster of
//! two of six retained-position groups, noise elsewhere, so only cluster pairs
//! emit), stepping cutoffs at each emitting pair's reference position, for
//! random and tied weights. The family shares weights and validity, so the
//! retained set is identical across it, while samples differ per fixture.
//!
//! `simulated_deadline_cutoffs_match_reference` runs the original random n=90
//! fixture (literal expectations) plus tied, opposite-sign, repeated, heavy
//! invalidity, exactly-at-cap and just-below-cap fixtures.
//!
//! `#[serial]` keeps the simulated-cutoff tests from interleaving with any other
//! test that installs a deadline override or flips the global cancellation flag.

#![allow(clippy::cast_precision_loss)] // Intentional numeric casts for GPU/neural network computation (Issue #873)

use super::*;
use crate::analysis::utils::deadline_override::DeadlineOverrideGuard;
use serial_test::serial;
use std::time::{Duration, SystemTime};

// ---------------------------------------------------------------------------
// Reference implementation (pre-change, base commit 4ed4e1e)
// ---------------------------------------------------------------------------

/// Pre-change selection: filter, full stable sort by descending `|weight|`,
/// truncate, then restore original index order.
fn reference_select(
    paths: &[ExistingPathContribution],
) -> (Vec<(usize, &ExistingPathContribution)>, usize) {
    let mut valid_paths: Vec<(usize, &ExistingPathContribution)> = paths
        .iter()
        .enumerate()
        .filter(|(_, p)| p.samples.len() >= MIN_SAMPLES_FOR_REDUNDANT_PATH)
        .collect();

    let paths_skipped = valid_paths.len().saturating_sub(MAX_REDUNDANT_PATH_FAN_IN);
    if paths_skipped > 0 {
        valid_paths
            .sort_by(|(_, a), (_, b)| b.existing_weight.abs().total_cmp(&a.existing_weight.abs()));
        valid_paths.truncate(MAX_REDUNDANT_PATH_FAN_IN);
        valid_paths.sort_by_key(|(original_index, _)| *original_index);
    }

    (valid_paths, paths_skipped)
}

/// Pre-change `detect_redundant_paths_observed`, with `on_pair` reporting the
/// original indices of the pair.
fn reference_detect_observed(
    target_uuid: &str,
    paths: &[ExistingPathContribution],
    target_impact: f32,
    deadline: &Option<std::time::SystemTime>,
    mut on_pair: impl FnMut(usize, usize),
) -> RedundantPathScan {
    if paths.len() < 2 {
        return RedundantPathScan {
            candidates: Vec::new(),
            truncation: None,
            paths_skipped: 0,
        };
    }

    let (valid_paths, paths_skipped) = reference_select(paths);

    if valid_paths.len() < 2 {
        return RedundantPathScan {
            candidates: Vec::new(),
            truncation: None,
            paths_skipped: 0,
        };
    }

    let mut candidates = Vec::with_capacity(valid_paths.len().min(MAX_REDUNDANT_PATH_CANDIDATES));
    let mut truncation: Option<ScanTruncation> = None;

    'outer: for i in 0..valid_paths.len() {
        for j in (i + 1)..valid_paths.len() {
            if deadline_passed(deadline) {
                truncation = Some(ScanTruncation::DeadlinePassed);
                break 'outer;
            }

            if candidates.len() >= MAX_REDUNDANT_PATH_CANDIDATES {
                truncation = Some(ScanTruncation::CandidateCeiling);
                break 'outer;
            }

            on_pair(valid_paths[i].0, valid_paths[j].0);

            let path_a = valid_paths[i].1;
            let path_b = valid_paths[j].1;

            if let Some(candidate) =
                evaluate_pair_for_redundancy(target_uuid, path_a, path_b, target_impact)
            {
                candidates.push(candidate);
            }
        }
    }

    candidates.sort_by(|a, b| b.estimated_improvement.total_cmp(&a.estimated_improvement));

    RedundantPathScan {
        candidates,
        truncation,
        paths_skipped,
    }
}

// ---------------------------------------------------------------------------
// Deterministic fixtures
// ---------------------------------------------------------------------------

/// `SplitMix64`: tiny, fixed-seed, dependency-free.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    fn next_unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

#[derive(Clone, Copy)]
enum WeightMode {
    /// Uniform in `[-1, 1)`.
    Random,
    /// Magnitude from `{0.25, 0.5}` with a random sign, so many ties.
    Tied,
    /// Alternating `+0.5` / `-0.5`, with every 9th path `0.75`.
    OppositeSigns,
    /// Every path has this weight.
    Repeated(f32),
}

fn build_paths(
    n: usize,
    seed: u64,
    weights: WeightMode,
    invalid_every: Option<usize>,
    fixed_pattern: Option<usize>,
) -> Vec<ExistingPathContribution> {
    let mut rng = SplitMix64(seed);
    (0..n)
        .map(|i| {
            let drawn_pattern = (rng.next_u64() % 3) as usize;
            let pattern = fixed_pattern.unwrap_or(drawn_pattern);
            let existing_weight = match weights {
                WeightMode::Random => rng.next_unit() * 2.0 - 1.0,
                WeightMode::Tied => {
                    let magnitude = if rng.next_u64().is_multiple_of(2) {
                        0.25
                    } else {
                        0.5
                    };
                    if rng.next_u64().is_multiple_of(2) {
                        magnitude
                    } else {
                        -magnitude
                    }
                }
                WeightMode::OppositeSigns => {
                    if i % 9 == 8 {
                        0.75
                    } else if i % 2 == 0 {
                        0.5
                    } else {
                        -0.5
                    }
                }
                WeightMode::Repeated(w) => w,
            };
            let invalid = invalid_every.is_some_and(|m| i % m == 3);
            let sample_count = if invalid { 10 } else { 40 };
            let samples = (0..sample_count)
                .map(|k| HelpfulSample {
                    activation: ((k * (pattern + 1)) % 17) as f32 / 16.0,
                    avg_error: ((k % 5) as f32 - 2.0) * 0.05,
                    target_value: None,
                    target_activation: None,
                })
                .collect();
            ExistingPathContribution {
                source_uuid: format!("source-{i}"),
                existing_weight,
                samples,
            }
        })
        .collect()
}

fn paths(
    n: usize,
    seed: u64,
    weights: WeightMode,
    invalid_every: Option<usize>,
) -> Vec<ExistingPathContribution> {
    build_paths(n, seed, weights, invalid_every, None)
}

/// Overwrite the weights at the given indices (used for NaN / infinities).
fn with_weights(
    mut fixture: Vec<ExistingPathContribution>,
    injected: &[(usize, f32)],
) -> Vec<ExistingPathContribution> {
    for &(index, weight) in injected {
        fixture[index].existing_weight = weight;
    }
    fixture
}

// ---------------------------------------------------------------------------
// Comparison helpers
// ---------------------------------------------------------------------------

type CandidateKey = (String, String, String, u32, u32, u32, u64, u32, String);

fn key(c: &RedundantPathCandidate) -> CandidateKey {
    (
        c.keep_source_uuid.clone(),
        c.prune_source_uuid.clone(),
        c.target_uuid.clone(),
        c.keep_weight.to_bits(),
        c.prune_weight.to_bits(),
        c.renormalised_weight.to_bits(),
        c.activation_correlation.to_bits(),
        c.estimated_improvement.to_bits(),
        c.reason.clone(),
    )
}

fn keys(scan: &RedundantPathScan) -> Vec<CandidateKey> {
    scan.candidates.iter().map(key).collect()
}

fn indices(selected: &[(usize, &ExistingPathContribution)]) -> Vec<usize> {
    selected.iter().map(|(i, _)| *i).collect()
}

/// The pair sequence the scan visits over the retained indices.
fn nested_pairs(retained: &[usize]) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    for a in 0..retained.len() {
        for b in (a + 1)..retained.len() {
            pairs.push((retained[a], retained[b]));
        }
    }
    pairs
}

/// Compare a reference scan and a production scan (and their pair traces).
fn compare_scans(
    label: &str,
    paths: &[ExistingPathContribution],
    reference: &RedundantPathScan,
    reference_pairs: &[(usize, usize)],
    production: &RedundantPathScan,
    production_pair_count: usize,
) {
    assert_eq!(
        reference_pairs.len(),
        production_pair_count,
        "{label}: pair counts differ"
    );

    let (retained, _) = select_redundant_path_fan_in(paths);
    let mut expected_pairs = if retained.len() < 2 {
        Vec::new()
    } else {
        nested_pairs(&indices(&retained))
    };
    expected_pairs.truncate(production_pair_count);
    assert_eq!(
        reference_pairs,
        expected_pairs.as_slice(),
        "{label}: reference pair sequence differs from nested i<j over retained indices"
    );

    assert_eq!(
        keys(reference),
        keys(production),
        "{label}: candidates differ"
    );
    assert_eq!(
        reference.truncation, production.truncation,
        "{label}: truncation differs"
    );
    assert_eq!(
        reference.paths_skipped, production.paths_skipped,
        "{label}: paths_skipped differs"
    );
}

/// Run both implementations with no deadline and compare everything.
fn assert_same(paths: &[ExistingPathContribution], label: &str) {
    let (head_selected, head_skipped) = select_redundant_path_fan_in(paths);
    let (ref_selected, ref_skipped) = reference_select(paths);
    assert_eq!(
        indices(&head_selected),
        indices(&ref_selected),
        "{label}: retained indices differ"
    );
    assert_eq!(
        head_skipped, ref_skipped,
        "{label}: selection skipped differs"
    );

    let mut reference_pairs = Vec::new();
    let reference = reference_detect_observed("target-0", paths, 1.0, &None, |a, b| {
        reference_pairs.push((a, b));
    });
    let mut production_pair_count = 0;
    let production = detect_redundant_paths_observed("target-0", paths, 1.0, &None, || {
        production_pair_count += 1;
    });

    compare_scans(
        label,
        paths,
        &reference,
        &reference_pairs,
        &production,
        production_pair_count,
    );
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn fan_in_below_at_and_above_the_cap_matches_reference() {
    for (n, seed) in [(63usize, 11u64), (64, 12), (65, 13)] {
        assert_same(
            &paths(n, seed, WeightMode::Random, None),
            &format!("random n={n}"),
        );
        assert_same(
            &paths(n, seed + 100, WeightMode::Tied, None),
            &format!("tied n={n}"),
        );
    }
}

#[test]
fn fan_in_well_above_the_cap_matches_reference() {
    for (n, seed) in [(200usize, 21u64), (1000, 22)] {
        assert_same(
            &paths(n, seed, WeightMode::Random, Some(7)),
            &format!("random n={n}"),
        );
        assert_same(
            &paths(n, seed + 100, WeightMode::Tied, Some(5)),
            &format!("tied n={n}"),
        );
    }
}

#[test]
fn equal_magnitudes_of_opposite_signs_match_reference() {
    assert_same(
        &paths(130, 31, WeightMode::OppositeSigns, None),
        "opposite signs n=130",
    );
}

#[test]
fn opposite_sign_tie_at_the_top_keeps_both_and_the_earliest_of_the_rest() {
    // Independent literal expectation, not derived from the reference.
    let mut fixture = paths(66, 41, WeightMode::Repeated(0.1), None);
    fixture[0].existing_weight = 0.9;
    fixture[1].existing_weight = -0.9;

    let (selected, skipped) = select_redundant_path_fan_in(&fixture);
    assert_eq!(indices(&selected), (0..64).collect::<Vec<_>>());
    assert_eq!(skipped, 2);

    assert_same(&fixture, "hand-built opposite-sign tie");
}

#[test]
fn repeated_weights_keep_the_earliest_indices() {
    let fixture = paths(130, 51, WeightMode::Repeated(0.3), None);

    let (selected, skipped) = select_redundant_path_fan_in(&fixture);
    assert_eq!(indices(&selected), (0..64).collect::<Vec<_>>());
    assert_eq!(skipped, 130 - MAX_REDUNDANT_PATH_FAN_IN);

    assert_same(&fixture, "repeated 0.3 n=130");
}

#[test]
fn heavy_invalidity_above_the_cap_matches_reference() {
    let fixture = heavy_invalidity_fixture(61);
    assert_same(&fixture, "heavy invalidity");
    assert_same(
        &paths(150, 62, WeightMode::Random, Some(4)),
        "invalid_every=4",
    );
}

#[test]
fn all_invalid_and_single_valid_produce_no_candidates() {
    let mut all_invalid = paths(20, 71, WeightMode::Random, None);
    for p in &mut all_invalid {
        p.samples.truncate(10);
    }
    let mut one_valid = all_invalid.clone();
    one_valid[5] = paths(20, 71, WeightMode::Random, None).remove(5);

    for (label, fixture, valid_count) in [
        ("all invalid", &all_invalid, 0usize),
        ("one valid", &one_valid, 1usize),
    ] {
        assert_same(fixture, label);

        let (selected, skipped) = select_redundant_path_fan_in(fixture);
        assert_eq!(selected.len(), valid_count, "{label}: selection size");
        assert_eq!(skipped, 0, "{label}: selection skipped");

        let reference = reference_detect_observed("target-0", fixture, 1.0, &None, |_, _| {});
        let production = detect_redundant_paths_observed("target-0", fixture, 1.0, &None, || {});
        for (name, scan) in [("reference", &reference), ("production", &production)] {
            assert!(scan.candidates.is_empty(), "{label} {name}: candidates");
            assert_eq!(scan.truncation, None, "{label} {name}: truncation");
            assert_eq!(scan.paths_skipped, 0, "{label} {name}: skipped");
        }
    }
}

#[test]
fn empty_and_single_path_inputs_match_reference() {
    let empty: Vec<ExistingPathContribution> = Vec::new();
    let single = paths(1, 81, WeightMode::Random, None);

    let (selected, skipped) = select_redundant_path_fan_in(&empty);
    assert!(selected.is_empty());
    assert_eq!(skipped, 0);

    let (selected, skipped) = select_redundant_path_fan_in(&single);
    assert_eq!(indices(&selected), vec![0]);
    assert_eq!(skipped, 0);

    for (label, fixture) in [("empty", &empty), ("single", &single)] {
        assert_same(fixture, label);

        let reference = reference_detect_observed("target-0", fixture, 1.0, &None, |_, _| {});
        let production = detect_redundant_paths_observed("target-0", fixture, 1.0, &None, || {});
        for (name, scan) in [("reference", &reference), ("production", &production)] {
            assert!(scan.candidates.is_empty(), "{label} {name}: candidates");
            assert_eq!(scan.truncation, None, "{label} {name}: truncation");
            assert_eq!(scan.paths_skipped, 0, "{label} {name}: skipped");
        }
    }
}

#[test]
fn nan_and_infinite_weights_match_reference() {
    let fixture = with_weights(
        paths(100, 91, WeightMode::Random, None),
        &[
            (3, f32::NAN),
            (17, f32::INFINITY),
            (42, f32::NEG_INFINITY),
            (77, -f32::NAN),
        ],
    );
    assert_same(&fixture, "nan and infinities");
}

#[test]
fn candidate_ceiling_matches_reference() {
    // Identical activation samples in every path, so many pairs are candidates.
    let fixture = build_paths(100, 101, WeightMode::Random, None, Some(0));

    let reference = reference_detect_observed("target-0", &fixture, 1.0, &None, |_, _| {});
    let production = detect_redundant_paths_observed("target-0", &fixture, 1.0, &None, || {});
    assert_eq!(
        reference.truncation,
        Some(ScanTruncation::CandidateCeiling),
        "reference must hit the candidate ceiling"
    );
    assert_eq!(
        production.truncation,
        Some(ScanTruncation::CandidateCeiling),
        "production must hit the candidate ceiling"
    );
    assert_eq!(
        production.candidates.len(),
        MAX_REDUNDANT_PATH_CANDIDATES,
        "production must emit exactly the ceiling"
    );

    assert_same(&fixture, "candidate ceiling");
}

/// Run reference and production under the same simulated-deadline sequence
/// (`cutoff` live checks, then a passed one) and compare them.
fn run_cutoff_pair(
    label: &str,
    fixture: &[ExistingPathContribution],
    cutoff: usize,
    live_deadline: &Option<SystemTime>,
) -> (RedundantPathScan, RedundantPathScan, usize) {
    let mut sequence = vec![false; cutoff];
    sequence.push(true);

    let guard = DeadlineOverrideGuard::with_sequence(sequence.clone());
    let mut reference_pairs = Vec::new();
    let reference = reference_detect_observed("target-0", fixture, 1.0, live_deadline, |a, b| {
        reference_pairs.push((a, b));
    });
    drop(guard);

    let guard = DeadlineOverrideGuard::with_sequence(sequence);
    let mut production_pair_count = 0;
    let production =
        detect_redundant_paths_observed("target-0", fixture, 1.0, live_deadline, || {
            production_pair_count += 1;
        });
    drop(guard);

    compare_scans(
        label,
        fixture,
        &reference,
        &reference_pairs,
        &production,
        production_pair_count,
    );
    (reference, production, production_pair_count)
}

/// Heavy invalidity above the cap: 150 paths with most odd-indexed ones
/// invalidated (every odd index except every 6th+1), so roughly a third are
/// invalid. Asserts the valid count stays above the fan-in cap.
fn heavy_invalidity_fixture(seed: u64) -> Vec<ExistingPathContribution> {
    let mut fixture = paths(150, seed, WeightMode::Random, None);
    for (i, p) in fixture.iter_mut().enumerate() {
        if i % 2 == 1 && i % 6 != 1 {
            p.samples.truncate(10);
        }
    }
    let valid = fixture.iter().filter(|p| p.samples.len() >= 30).count();
    assert!(
        valid > MAX_REDUNDANT_PATH_FAN_IN,
        "fixture must stay above the cap, got {valid} valid"
    );
    fixture
}

#[test]
#[serial]
fn simulated_deadline_cutoffs_match_reference() {
    let live_deadline = Some(SystemTime::now() + Duration::from_secs(86_400));

    // The original random n=90 fixture keeps its literal expectations. The
    // ceiling is checked after the deadline within each pair, so a cutoff that
    // falls before the ceiling is reached reports DeadlinePassed with exactly
    // `cutoff` pairs evaluated.
    let fixture = paths(90, 111, WeightMode::Random, None);
    for (cutoff, expected_truncation) in EXPECTED_CUTOFFS {
        let label = format!("cutoff {cutoff}");
        let (_, production, production_pair_count) =
            run_cutoff_pair(&label, &fixture, cutoff, &live_deadline);
        assert_eq!(
            production.truncation,
            Some(expected_truncation),
            "{label}: truncation"
        );
        if expected_truncation == ScanTruncation::DeadlinePassed {
            assert_eq!(production_pair_count, cutoff, "{label}: pair count");
        }
    }

    // Extra fixtures: tied weights, opposite signs, repeated weights, heavy
    // invalidity, and exactly at / just below the fan-in cap.
    let extra: [(&str, Vec<ExistingPathContribution>); 6] = [
        ("tied n=130", paths(130, 112, WeightMode::Tied, None)),
        (
            "opposite signs n=130",
            paths(130, 113, WeightMode::OppositeSigns, None),
        ),
        (
            "repeated 0.5 n=100",
            paths(100, 114, WeightMode::Repeated(0.5), None),
        ),
        ("heavy invalidity", heavy_invalidity_fixture(115)),
        (
            "at cap (64 valid)",
            paths(MAX_REDUNDANT_PATH_FAN_IN, 116, WeightMode::Random, None),
        ),
        (
            "below cap (63 valid)",
            paths(MAX_REDUNDANT_PATH_FAN_IN - 1, 117, WeightMode::Random, None),
        ),
    ];
    for (name, fixture) in &extra {
        for cutoff in [0usize, 1, 7, 100, 2015] {
            let label = format!("{name} cutoff {cutoff}");
            let (reference, production, production_pair_count) =
                run_cutoff_pair(&label, fixture, cutoff, &live_deadline);
            assert_eq!(
                production.truncation, reference.truncation,
                "{label}: truncation"
            );
            if reference.truncation == Some(ScanTruncation::DeadlinePassed) {
                assert_eq!(production_pair_count, cutoff, "{label}: pair count");
            }
            // Positive control: a tiny cutoff must actually bite.
            if cutoff <= 1 {
                assert_eq!(
                    production.truncation,
                    Some(ScanTruncation::DeadlinePassed),
                    "{label}: cutoff must bite"
                );
            }
        }
    }
}

#[test]
#[serial]
fn production_pair_visitation_order_matches_reference() {
    use std::collections::BTreeSet;

    let live_deadline = Some(SystemTime::now() + Duration::from_secs(86_400));
    let ceiling_free = MAX_REDUNDANT_PATH_CANDIDATES - 1;

    // (label, n, seed, weights, selection must skip paths). With
    // `invalid_every = Some(7)`, n=75 has exactly 64 valid paths (11 invalid).
    for (label, n, seed, mode, expect_skipped) in [
        ("random", 100usize, 201u64, WeightMode::Random, true),
        ("tied", 100, 202, WeightMode::Tied, true),
        ("repeated 0.5", 100, 203, WeightMode::Repeated(0.5), true),
        ("opposite signs", 100, 204, WeightMode::OppositeSigns, true),
        ("at cap", 75, 205, WeightMode::Random, false),
    ] {
        let fixture = build_paths(n, seed, mode, Some(7), Some(0));

        // Positive control: survivors must be scattered, not simply `0..64`.
        let (reference_selected, reference_skipped) = reference_select(&fixture);
        let retained = indices(&reference_selected);
        if expect_skipped {
            assert!(reference_skipped > 0, "{label}: selection must skip paths");
        } else {
            assert_eq!(reference_skipped, 0, "{label}: selection must not skip");
            assert_eq!(
                retained.len(),
                MAX_REDUNDANT_PATH_FAN_IN,
                "{label}: exactly 64 valid paths expected"
            );
        }
        assert_ne!(
            retained,
            (0..MAX_REDUNDANT_PATH_FAN_IN).collect::<Vec<_>>(),
            "{label}: retained indices must not be the first 64"
        );

        let index_of = |uuid: &str| -> usize {
            uuid.strip_prefix("source-")
                .and_then(|n| n.parse().ok())
                .unwrap_or_else(|| panic!("{label}: unexpected uuid {uuid}"))
        };

        // Recover production's k-th visited pair from the set difference between
        // cutoff k and cutoff k - 1 (candidates are sorted, so order is lost).
        let mut production_sequence: Vec<(usize, usize)> = Vec::new();
        let mut previous: BTreeSet<(usize, usize)> = BTreeSet::new();
        for k in 0..=ceiling_free {
            let sequence: Vec<bool> = (0..=k).map(|i| i == k).collect();
            let guard = DeadlineOverrideGuard::with_sequence(sequence);
            let mut count = 0usize;
            let scan =
                detect_redundant_paths_observed("target-0", &fixture, 1.0, &live_deadline, || {
                    count += 1;
                });
            drop(guard);

            assert_eq!(
                scan.truncation,
                Some(ScanTruncation::DeadlinePassed),
                "{label} k={k}: truncation"
            );
            assert_eq!(count, k, "{label} k={k}: pair count");
            assert_eq!(
                scan.candidates.len(),
                k,
                "{label} k={k}: every visited pair must emit a candidate"
            );

            let current: BTreeSet<(usize, usize)> = scan
                .candidates
                .iter()
                .map(|c| {
                    let a = index_of(&c.keep_source_uuid);
                    let b = index_of(&c.prune_source_uuid);
                    (a.min(b), a.max(b))
                })
                .collect();
            assert_eq!(current.len(), k, "{label} k={k}: duplicate pairs");
            if k > 0 {
                let added: Vec<_> = current.difference(&previous).copied().collect();
                assert_eq!(
                    added.len(),
                    1,
                    "{label} k={k}: exactly one new pair expected"
                );
                assert!(
                    previous.is_subset(&current),
                    "{label} k={k}: earlier pairs must persist"
                );
                production_sequence.push(added[0]);
            }
            previous = current;
        }
        assert_eq!(production_sequence.len(), ceiling_free);

        let mut reference_pairs = Vec::new();
        reference_detect_observed("target-0", &fixture, 1.0, &None, |a, b| {
            reference_pairs.push((a, b));
        });
        reference_pairs.truncate(ceiling_free);
        assert_eq!(
            production_sequence, reference_pairs,
            "{label}: production order differs from the reference scan trace"
        );

        let mut expected = nested_pairs(&retained);
        expected.truncate(ceiling_free);
        assert_eq!(
            production_sequence, expected,
            "{label}: production order differs from nested i<j over retained indices"
        );
    }
}

/// Clone `base`, replacing the activations of every valid path outside the
/// retained `cluster_positions` with seeded noise.
fn cover_fixture(
    base: &[ExistingPathContribution],
    retained: &[usize],
    cluster_positions: &[usize],
    seed: u64,
) -> Vec<ExistingPathContribution> {
    let cluster: Vec<usize> = cluster_positions.iter().map(|&p| retained[p]).collect();
    let mut rng = SplitMix64(seed);
    let mut fixture = base.to_vec();
    for (i, path) in fixture.iter_mut().enumerate() {
        if path.samples.len() >= MIN_SAMPLES_FOR_REDUNDANT_PATH && !cluster.contains(&i) {
            for sample in &mut path.samples {
                sample.activation = rng.next_unit();
            }
        }
    }
    fixture
}

#[test]
#[serial]
fn production_full_pair_visitation_order_matches_reference() {
    use std::collections::BTreeSet;

    let live_deadline = Some(SystemTime::now() + Duration::from_secs(86_400));

    for (mode_label, mode, seed) in [
        ("random", WeightMode::Random, 301u64),
        ("tied", WeightMode::Tied, 302u64),
    ] {
        let base = build_paths(100, seed, mode, Some(7), Some(0));
        let (reference_selected, reference_skipped) = reference_select(&base);
        let retained = indices(&reference_selected);
        assert!(reference_skipped > 0, "{mode_label}: selection must skip");
        assert_eq!(retained.len(), MAX_REDUNDANT_PATH_FAN_IN);
        let all_pairs = nested_pairs(&retained);
        assert_eq!(all_pairs.len(), 2016);

        let index_of = |uuid: &str| -> usize {
            uuid.strip_prefix("source-")
                .and_then(|n| n.parse().ok())
                .unwrap_or_else(|| panic!("{mode_label}: unexpected uuid {uuid}"))
        };

        let mut verified: BTreeSet<(usize, usize)> = BTreeSet::new();
        for a in 0..6usize {
            for b in (a + 1)..6usize {
                let label = format!("{mode_label} groups ({a},{b})");
                let cluster_positions: Vec<usize> = (0..retained.len())
                    .filter(|pos| {
                        let group = pos * 6 / MAX_REDUNDANT_PATH_FAN_IN;
                        group == a || group == b
                    })
                    .collect();
                let fixture = cover_fixture(
                    &base,
                    &retained,
                    &cluster_positions,
                    seed.wrapping_mul(1000) + (a * 6 + b) as u64,
                );

                // 1. Same retained set across the family.
                let (selected, skipped) = select_redundant_path_fan_in(&fixture);
                assert_eq!(indices(&selected), retained, "{label}: retained differ");
                assert!(skipped > 0, "{label}: selection must skip");
                let (_, ref_skipped) = reference_select(&fixture);
                assert!(ref_skipped > 0, "{label}: reference must skip");

                // 2. Reference trace is the nested i<j order over retained.
                let mut trace: Vec<(usize, usize)> = Vec::new();
                let reference =
                    reference_detect_observed("target-0", &fixture, 1.0, &None, |x, y| {
                        trace.push((x, y));
                    });
                assert_eq!(trace, all_pairs, "{label}: reference trace");
                assert_eq!(reference.truncation, None, "{label}: truncation");

                // 3. Emitting set is exactly the cluster pairs.
                let emitting: BTreeSet<(usize, usize)> = reference
                    .candidates
                    .iter()
                    .map(|c| {
                        let x = index_of(&c.keep_source_uuid);
                        let y = index_of(&c.prune_source_uuid);
                        (x.min(y), x.max(y))
                    })
                    .collect();
                let mut expected_emitting = BTreeSet::new();
                for (pi, &p) in cluster_positions.iter().enumerate() {
                    for &q in &cluster_positions[(pi + 1)..] {
                        expected_emitting.insert((retained[p], retained[q]));
                    }
                }
                assert_eq!(emitting, expected_emitting, "{label}: emitting set");
                assert_eq!(
                    reference.candidates.len(),
                    emitting.len(),
                    "{label}: duplicate candidates"
                );
                assert!(
                    emitting.len() < MAX_REDUNDANT_PATH_CANDIDATES,
                    "{label}: must stay below the candidate ceiling"
                );

                // 4. Full no-deadline differential.
                assert_same(&fixture, &label);

                // 5. Cutoffs at each unverified emitting pair's position.
                let mut cutoffs: BTreeSet<usize> = BTreeSet::new();
                for (p, pair) in trace.iter().enumerate() {
                    if emitting.contains(pair) && !verified.contains(pair) {
                        cutoffs.insert(p);
                        cutoffs.insert(p + 1);
                    }
                }
                for &k in &cutoffs {
                    let mut sequence = vec![false; k];
                    sequence.push(true);
                    let guard = DeadlineOverrideGuard::with_sequence(sequence);
                    let mut count = 0usize;
                    let scan = detect_redundant_paths_observed(
                        "target-0",
                        &fixture,
                        1.0,
                        &live_deadline,
                        || {
                            count += 1;
                        },
                    );
                    drop(guard);

                    assert_eq!(count, k, "{label} k={k}: pair count");
                    let expected_truncation = if k < all_pairs.len() {
                        Some(ScanTruncation::DeadlinePassed)
                    } else {
                        None
                    };
                    assert_eq!(
                        scan.truncation, expected_truncation,
                        "{label} k={k}: truncation"
                    );

                    let production_set: BTreeSet<(usize, usize)> = scan
                        .candidates
                        .iter()
                        .map(|c| {
                            let x = index_of(&c.keep_source_uuid);
                            let y = index_of(&c.prune_source_uuid);
                            (x.min(y), x.max(y))
                        })
                        .collect();
                    let expected_set: BTreeSet<(usize, usize)> = trace[..k]
                        .iter()
                        .filter(|pair| emitting.contains(pair))
                        .copied()
                        .collect();
                    assert_eq!(
                        production_set, expected_set,
                        "{label} k={k}: production visited pairs differ from the reference trace"
                    );
                }
                for pair in &trace {
                    if emitting.contains(pair) {
                        verified.insert(*pair);
                    }
                }
            }
        }

        let all_set: BTreeSet<(usize, usize)> = all_pairs.iter().copied().collect();
        assert_eq!(verified, all_set, "{mode_label}: every position verified");
    }
}

const EXPECTED_CUTOFFS: [(usize, ScanTruncation); 5] = [
    (0, ScanTruncation::DeadlinePassed),
    (1, ScanTruncation::DeadlinePassed),
    (7, ScanTruncation::DeadlinePassed),
    (100, ScanTruncation::DeadlinePassed),
    (2015, ScanTruncation::CandidateCeiling),
];
