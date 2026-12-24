use super::*;
use crate::analysis::module_weights::apply_module_boost_to_candidates;
use crate::ffi_types::CoordinatedStructuralOpJson;
use serde_json::json;

const SEED: u64 = 42;

/// `(module, attempts, successes)`.
type History<'a> = &'a [(&'a str, u32, u32)];

fn tracker(history: History) -> ModuleOutcomeTracker {
    let mut tracker = ModuleOutcomeTracker::new();
    for (module, attempts, successes) in history {
        for attempt in 0..*attempts {
            tracker.record(module, attempt < *successes);
        }
    }
    tracker
}

fn input(seed: Option<u64>, history: Option<ModuleOutcomeTracker>) -> AnalyzeAllInput {
    serde_json::from_value(json!({
        "parquetFile": "/nonexistent/issue-2630.parquet",
        "creature": { "input": 1, "output": 1, "neurons": [], "synapses": [] },
        "focusNeurons": [],
        "maxSynapseCandidates": 4,
        "randomSeed": seed,
        "moduleOutcomeTracker": history,
    }))
    .expect("a valid input")
}

fn resolve(input: &AnalyzeAllInput, overrides: ModuleRankingOverrides) -> ModuleRankingRun {
    ModuleRankingRun::resolve(&RunContext::new(input), input, overrides)
}

fn overrides(mode: Option<ModuleRankingMode>, mixing: Option<f64>) -> ModuleRankingOverrides {
    ModuleRankingOverrides { mode, mixing }
}

fn thompson(mixing: f64) -> ModuleRankingOverrides {
    overrides(Some(ModuleRankingMode::Thompson), Some(mixing))
}

/// A run that has taken its draws from `history`.
fn started(seed: u64, history: History, settings: ModuleRankingOverrides) -> ModuleRankingRun {
    let tracker = tracker(history);
    let mut run = resolve(&input(Some(seed), Some(tracker.clone())), settings);
    run.begin_ranking(&tracker);
    run
}

fn candidate(module: &str, target: usize, gain: f32) -> CoordinatedStructuralCandidateJson {
    CoordinatedStructuralCandidateJson {
        operations: vec![CoordinatedStructuralOpJson::RemoveSynapse {
            from_neuron_uuid: format!("{module}-{target}"),
            to_neuron_uuid: "out".to_string(),
        }],
        expected_creature_score_gain: gain,
        comment: Some(format!("{module}: test")),
        remove_neuron_compensation: None,
        constant_neuron_bias_fold: None,
    }
}

/// Ten candidates in gain order, taking turns between a proven module and one
/// with no history.
fn pool() -> Vec<CoordinatedStructuralCandidateJson> {
    (0..10_u8)
        .map(|i| {
            let module = if i % 2 == 0 { "proven" } else { "fresh" };
            candidate(module, usize::from(i), 1.0 - 0.02 * f32::from(i))
        })
        .collect()
}

/// Register each candidate under its module, as the merges do.
fn note_ranked(run: &mut ModuleRankingRun, candidates: &[CoordinatedStructuralCandidateJson]) {
    for candidate in candidates {
        run.note_ranked(
            comment_module_name(candidate),
            std::slice::from_ref(candidate),
        );
    }
}

const HISTORY: History = &[("proven", 40, 4)];

fn sample(run: &ModuleRankingRun, module: &str) -> f64 {
    run.record().modules[module]
        .sample
        .expect("a sampling run draws for every module")
}

#[test]
fn unset_settings_are_drawn_from_the_documented_options() {
    let mut modes = HashMap::new();
    let mut mixings = HashSet::new();
    for seed in 0..400 {
        let run = started(seed, HISTORY, overrides(None, None));
        let record = run.record();
        assert_eq!(record.mode.source, SettingSource::Drawn);
        *modes.entry(record.mode.effective.clone()).or_insert(0) += 1;
        assert!(MIXING_OPTIONS.contains(&record.mixing.requested));
        if record.enabled {
            assert_eq!(record.mixing.source, SettingSource::Drawn);
            assert_eq!(record.mixing.effective, record.mixing.requested);
            mixings.insert(record.mixing.effective.to_bits());
        } else {
            assert_eq!(record.mixing.source, SettingSource::Inapplicable);
            assert_eq!(record.mixing.effective, 0.0);
        }
    }
    assert_eq!(mixings.len(), MIXING_OPTIONS.len());
    assert!((150..=250).contains(&modes["mean"]), "{modes:?}");
}

#[test]
fn setting_one_option_leaves_the_other_draw_alone() {
    for seed in 0..50 {
        let drawn = started(seed, HISTORY, overrides(None, None));
        let mode_set = started(
            seed,
            HISTORY,
            overrides(Some(ModuleRankingMode::Thompson), None),
        );
        let mixing_set = started(seed, HISTORY, overrides(None, Some(0.75)));
        assert_eq!(mode_set.record().mode.source, SettingSource::Explicit);
        assert_eq!(mode_set.record().mixing.source, SettingSource::Drawn);
        assert_eq!(
            mode_set.record().mixing.requested,
            drawn.record().mixing.requested
        );
        assert_eq!(mixing_set.record().mode, drawn.record().mode);
        assert_eq!(mixing_set.record().mixing.requested, 0.75);
    }
}

#[test]
fn the_same_seed_replays_and_a_missing_seed_is_recorded() {
    let first = started(SEED, HISTORY, thompson(1.0));
    let second = started(SEED, HISTORY, thompson(1.0));
    assert_eq!(first.record(), second.record());

    let unseeded = resolve(&input(None, Some(tracker(HISTORY))), overrides(None, None));
    let seed = &unseeded.record().seed;
    assert_eq!(seed.source, SettingSource::Drawn);
    let replay = resolve(
        &input(seed.value.parse().ok(), Some(tracker(HISTORY))),
        overrides(None, None),
    );
    assert_eq!(replay.record().run_id, unseeded.record().run_id);
    assert_eq!(replay.record().mode, unseeded.record().mode);
}

#[test]
fn a_draw_does_not_depend_on_the_other_modules() {
    let alone = started(SEED, &[("proven", 40, 4)], thompson(1.0));
    let mut crowded = started(
        SEED,
        &[("a", 3, 1), ("proven", 40, 4), ("z", 9, 9)],
        thompson(1.0),
    );
    assert_eq!(sample(&alone, "proven"), sample(&crowded, "proven"));

    // The same holds for modules first seen at a merge, in either order.
    crowded.note_ranked("late-1", &[]);
    crowded.note_ranked("late-2", &[]);
    let mut reversed = started(SEED, &[("proven", 40, 4)], thompson(1.0));
    reversed.note_ranked("late-2", &[]);
    reversed.note_ranked("late-1", &[]);
    for module in ["late-1", "late-2"] {
        assert_eq!(sample(&crowded, module), sample(&reversed, module));
    }
}

#[test]
fn equal_means_with_unequal_evidence_spread_differently() {
    let spread = |attempts, successes| {
        let samples: Vec<f64> = (0..300)
            .map(|seed| {
                let run = started(seed, &[("m", attempts, successes)], thompson(1.0));
                assert_eq!(run.record().modules["m"].posterior_mean, 0.5);
                sample(&run, "m")
            })
            .collect();
        let mean = samples.iter().sum::<f64>() / 300.0;
        (samples.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / 300.0).sqrt()
    };
    // Beta(2, 2) has a standard deviation of 0.224, Beta(101, 101) of 0.035.
    let (sparse, dense) = (spread(2, 1), spread(200, 100));
    assert!((0.19..0.26).contains(&sparse), "{sparse}");
    assert!((0.028..0.043).contains(&dense), "{dense}");
}

#[test]
fn corrupt_counters_still_give_a_usable_sample() {
    let mut corrupt = ModuleOutcomeTracker::new();
    corrupt.record("overcounted", true);
    let mut value = serde_json::to_value(&corrupt).expect("serialises");
    value["modules"]["overcounted"]["successes"] = json!(u32::MAX);
    value["modules"]["negative"] =
        json!({"attempts": 4, "successes": 2, "candidatesProduced": 0, "softFailures": -9.0});
    value["modules"]["huge"] =
        json!({"attempts": 1, "successes": 0, "candidatesProduced": 0, "softFailures": 1e300});
    let corrupt: ModuleOutcomeTracker = serde_json::from_value(value).expect("deserialises");

    let mut run = resolve(&input(Some(SEED), Some(corrupt.clone())), thompson(1.0));
    run.begin_ranking(&corrupt);
    assert_eq!(run.record().modules["negative"].beta, 3.0);
    for module in ["overcounted", "negative", "huge"] {
        let sample = sample(&run, module);
        assert!((0.0..=1.0).contains(&sample), "{module}: {sample}");
        let weight = run.weight(Some(module), 1.0);
        assert!((0.5..=2.0).contains(&weight), "{module}: {weight}");
    }
}

#[test]
fn without_history_the_run_is_a_recorded_control() {
    for history in [None, Some(ModuleOutcomeTracker::new())] {
        let run = resolve(&input(Some(SEED), history), thompson(1.0));
        let record = run.record();
        assert!(!record.enabled);
        assert_eq!(record.mode.requested, "thompson");
        assert_eq!(record.mode.effective, "mean");
        assert_eq!(record.mode.source, SettingSource::Constrained);
        assert_eq!(record.constraint.as_deref(), Some("noUsableHistory"));
        assert!(!run.annotates);
    }

    // Candidates that were only ever filtered out are not verified evidence.
    let mut filtered_only = ModuleOutcomeTracker::new();
    filtered_only.record_soft_failures("m", 30, 0.5);
    let run = resolve(&input(Some(SEED), Some(filtered_only)), thompson(1.0));
    assert!(!run.enabled());
}

#[test]
fn control_and_zero_mixing_change_nothing() {
    let settings = [
        overrides(Some(ModuleRankingMode::Mean), None),
        thompson(0.0),
    ];
    for settings in settings {
        let run = started(SEED, HISTORY, settings);
        assert!(!run.enabled());
        assert!(!run.annotates);
        assert!(run.record().modules["proven"].sample.is_none());
        assert_eq!(run.weight(Some("proven"), 1.3), 1.3);
    }
}

#[test]
fn a_cut_keeps_the_same_number_and_can_change_which() {
    let gains = |pool: &[CoordinatedStructuralCandidateJson]| -> Vec<u32> {
        pool.iter()
            .map(|c| c.expected_creature_score_gain.to_bits())
            .collect()
    };
    for in_gain_order in [true, false] {
        let mut changed = 0;
        for seed in 0..20 {
            let mut run = started(seed, HISTORY, thompson(1.0));
            note_ranked(&mut run, &pool());
            let kept = run.cut("fresh", pool(), 4, in_gain_order);
            assert_eq!(kept.len(), 4);

            let order = gains(&pool());
            let positions: Vec<usize> = gains(&kept)
                .iter()
                .map(|gain| order.iter().position(|g| g == gain).expect("from the pool"))
                .collect();
            assert!(positions.is_sorted(), "{positions:?}");
            // In arrival order the measure falls as 1 / position, which a weight
            // within [0.5, 2] cannot outrun from outside the first quarter.
            assert!(in_gain_order || positions[0] == 0, "{positions:?}");

            let cut = &run.record().cuts[0];
            assert_eq!((cut.pool, cut.kept), (10, 4));
            assert_eq!(cut.entered.len(), cut.displaced.len());
            let entered = positions.iter().filter(|p| **p >= 4).count();
            assert_eq!(cut.entered.len(), entered);
            changed += usize::from(entered > 0);
        }
        assert!(
            changed >= 5,
            "only {changed} of 20 seeds changed the cut, gain order {in_gain_order}"
        );
    }
}

#[test]
fn a_sampled_weight_moves_a_cut_by_no_more_than_its_range() {
    // Weights lie in [0.5, 2], so nothing below a quarter of a gain passes it.
    let pool = vec![candidate("proven", 0, 1.0), candidate("fresh", 1, 0.24)];
    for seed in 0..200 {
        let mut run = started(seed, HISTORY, thompson(1.0));
        note_ranked(&mut run, &pool);
        let kept = run.cut("fresh", pool.clone(), 1, true);
        assert_eq!(kept[0].expected_creature_score_gain, 1.0);
    }
}

#[test]
fn the_rerank_swaps_the_boost_for_the_sample_instead_of_adding_to_it() {
    let history = tracker(HISTORY);
    let boost = history.module_boost("proven");
    assert!(boost < 1.0);

    let raw = candidate("proven", 0, 0.8);
    let mut boosted = vec![raw.clone()];
    apply_module_boost_to_candidates(&mut boosted, &history);

    for mixing in [0.25, 0.5, 1.0] {
        let run = started(SEED, HISTORY, thompson(mixing));
        let sampled = (2.0 * sample(&run, "proven")).clamp(0.5, 2.0);
        let expected = f64::from(raw.expected_creature_score_gain)
            * ((1.0 - mixing) * boost + mixing * sampled);
        let priority = f64::from(boosted[0].expected_creature_score_gain)
            * run.rerank_factor(&boosted[0], &history);
        assert!((priority - expected).abs() < 1e-6, "{priority} {expected}");
    }
}

#[test]
fn a_comment_that_names_no_module_uses_the_module_that_proposed_it() {
    let mut run = started(SEED, HISTORY, thompson(1.0));
    let mut anonymous = candidate("proven", 0, 0.5);
    anonymous.comment = Some("remove a -> out: test".to_string());
    assert_eq!(run.module_of(&anonymous), None);
    assert_eq!(run.rerank_factor(&anonymous, &tracker(HISTORY)), 1.0);

    run.note_ranked("proven", std::slice::from_ref(&anonymous));
    assert_eq!(run.module_of(&anonymous).as_deref(), Some("proven"));
}

#[test]
fn provenance_round_trips_and_keeps_the_module_name_first() {
    let run = started(SEED, HISTORY, thompson(0.5));
    let mut returned = candidate("proven", 0, 0.5);
    let id = candidate_id(&returned);
    let note = run.provenance(&returned);
    append_provenance(&mut returned, &note);

    let comment = returned.comment.as_deref().expect("annotated");
    assert_eq!(
        parse_provenance(comment),
        Some((run.record().run_id.as_str(), id.as_str()))
    );
    assert_eq!(comment_module_name(&returned), "proven");
    assert_eq!(
        candidate_id(&returned),
        id,
        "the note is not part of the ID"
    );
    // NEAT-AI sorts candidates by these two words in the comment.
    assert!(!comment.contains("fallback") && !comment.contains("split-error"));
    assert_eq!(parse_provenance("proven: test"), None);
}

#[test]
fn outcomes_join_by_id_and_missing_ones_stay_unknown() {
    let mut run = started(SEED, HISTORY, thompson(1.0));
    let returned: Vec<_> = pool().into_iter().take(4).collect();
    note_ranked(&mut run, &returned);
    run.record_shortlist(&returned);
    let record = run.record().clone();
    assert_eq!(record.stages.evaluated, None);

    let verdict = |run_id: &str, index: usize, improved| VerifiedOutcome {
        run_id: run_id.to_string(),
        candidate_id: candidate_id(&returned[index]),
        improved,
        gain: 0.5,
    };
    let summary = record.join_outcomes(&[
        verdict(&record.run_id, 0, false),
        verdict(&record.run_id, 1, true),
        verdict(&record.run_id, 1, true),
        verdict("another-run", 2, true),
    ]);
    assert_eq!(summary.stages.evaluated, Some(2));
    assert_eq!(summary.stages.verified_wins, Some(1));
    assert_eq!(summary.unknown, 2);
    assert_eq!(summary.verified_gain, 0.5);
    assert_eq!(summary.underexplored_gain, 0.5, "fresh has no history");
    assert_eq!(summary.modules["fresh"], (1, 0.5));
    assert!(!summary.modules.contains_key("proven"));
}
