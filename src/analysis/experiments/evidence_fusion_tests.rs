use super::*;
use crate::analysis::recommendation::fan_in::detect_fan_in_candidates;
use serde_json::json;

const SEED: u64 = 7;
const ROWS: u32 = 400;

/// A deterministic stream of values in `[-1, 1)`.
struct Noise(StdRng);

impl Noise {
    fn new(seed: u64) -> Self {
        Self(StdRng::seed_from_u64(seed))
    }

    fn next(&mut self) -> f64 {
        self.0.random_range(-1.0..1.0)
    }
}

fn creature(existing: &[&str]) -> CreatureJson {
    let mut neurons = vec![
        json!({"uuid": "a", "type": "input", "squash": "IDENTITY", "bias": 0.0}),
        json!({"uuid": "b", "type": "input", "squash": "IDENTITY", "bias": 0.0}),
    ];
    for uuid in existing {
        neurons.push(json!({"uuid": uuid, "type": "hidden", "squash": "TANH", "bias": 0.0}));
    }
    neurons.push(json!({"uuid": "out", "type": "output", "squash": "IDENTITY", "bias": 0.0}));
    serde_json::from_value(json!({
        "input": 2, "output": 1, "neurons": neurons, "synapses": []
    }))
    .expect("a valid creature")
}

fn input(seed: Option<u64>, creature: &CreatureJson) -> AnalyzeAllInput {
    serde_json::from_value(json!({
        "parquetFile": "/nonexistent/issue-2631.parquet",
        "creature": creature,
        "focusNeurons": [],
        "randomSeed": seed,
    }))
    .expect("a valid input")
}

fn resolve(seed: Option<u64>, overrides: EvidenceFusionOverrides) -> EvidenceFusionRun {
    let input = input(seed, &creature(&[]));
    EvidenceFusionRun::resolve(&RunContext::new(&input), &input, overrides)
}

fn fusion(scale: f64, redundancy: f64) -> EvidenceFusionOverrides {
    EvidenceFusionOverrides {
        mode: Some(FanInMode::EvidenceFusion),
        scale: Some(scale),
        redundancy: Some(redundancy),
    }
}

fn fan_in_only() -> EvidenceFusionOverrides {
    EvidenceFusionOverrides {
        mode: Some(FanInMode::FanIn),
        ..EvidenceFusionOverrides::default()
    }
}

type Records = Vec<(String, Vec<DiscoverRecord>)>;

/// Records for `rows` observations of `(a, b, target error)`.
fn records(rows: u32, mut row: impl FnMut(u32) -> [f64; 3]) -> Records {
    let mut records: Records = ["a", "b", "out"]
        .map(|uuid| (uuid.to_string(), Vec::new()))
        .into();
    for index in 0..rows {
        let [a, b, error] = row(index);
        for (position, (activation, errors)) in
            [(a, vec![]), (b, vec![]), (0.0, vec![narrow(error)])]
                .into_iter()
                .enumerate()
        {
            let (uuid, list) = &mut records[position];
            list.push(DiscoverRecord::new(
                index,
                uuid.clone(),
                None,
                narrow(activation),
                errors,
            ));
        }
    }
    records
}

#[allow(clippy::cast_possible_truncation)] // Synthetic values near 1.
fn narrow(value: f64) -> f32 {
    value as f32
}

/// Two independent sources that are mostly unsure and now and then nearly
/// certain. Their log-odds add up to the error, which a TANH of a weighted sum
/// cannot follow at both ends.
fn evidence_world(rows: u32) -> Records {
    scaled_evidence_world(rows, 1.0)
}

fn scaled_evidence_world(rows: u32, size: f64) -> Records {
    let mut noise = Noise::new(11);
    records(rows, |_| {
        let mut log_odds = || {
            let (certain, value) = (noise.next() > 0.8, noise.next());
            if certain {
                3.0 * value.signum()
            } else {
                0.4 * value
            }
        };
        let (u, v) = (log_odds(), log_odds());
        [
            size * u.tanh(),
            size * v.tanh(),
            0.6 * (0.3 * (u + v)).tanh(),
        ]
    })
}

/// Two independent inputs whose plain weighted sum drives the error.
fn linear_world(rows: u32) -> Records {
    let mut noise = Noise::new(12);
    records(rows, |_| {
        let (a, b) = (noise.next(), noise.next());
        [a, b, 0.1 * (0.5 * a + 0.5 * b).tanh()]
    })
}

fn detect(records: &Records) -> Vec<FanInCandidate> {
    let detected = detect_fan_in_candidates(&creature(&[]), records, &None);
    assert_eq!(detected.len(), 1, "one pair of inputs, one target");
    detected
}

/// Detect the pair and convert it under `overrides`.
fn convert(
    records: &Records,
    overrides: EvidenceFusionOverrides,
) -> (
    Vec<CoordinatedStructuralCandidateJson>,
    EvidenceFusionRecordJson,
) {
    let run = resolve(Some(SEED), overrides);
    let candidates = run.convert(&detect(records), &creature(&[]), records, &None);
    (candidates, run.record())
}

fn only_pair(record: &EvidenceFusionRecordJson) -> &FusionPairJson {
    assert_eq!(record.pairs.len(), 1);
    &record.pairs[0]
}

fn close(actual: f64, expected: f64) -> bool {
    (actual - expected).abs() < 1e-9
}

// ── The formula ────────────────────────────────────────────────────────

#[test]
fn neutral_input_adds_no_evidence() {
    for x in [-0.7, 0.0, 0.4] {
        let alone = fuse_evidence(0.0, &[(1.0, x)]).expect("finite");
        assert!(close(alone, x));
        let with_neutral = fuse_evidence(0.0, &[(1.0, x), (1.0, 0.0)]).expect("finite");
        assert!(close(with_neutral, x));
    }
}

#[test]
fn agreeing_sources_reinforce_and_opposed_ones_cancel() {
    let agree = fuse_evidence(0.0, &[(1.0, 0.6), (1.0, 0.6)]).expect("finite");
    // Two sources at 4:1 make 16:1.
    assert!(close(agree, 2.0 * (16.0 / 17.0) - 1.0));
    assert!(close(
        fuse_evidence(0.0, &[(1.0, 0.6), (1.0, -0.6)]).expect("finite"),
        0.0
    ));
}

/// With calibrated, independent sources, unit weights and the prior in the bias,
/// the formula is Bayes' rule.
#[test]
fn known_likelihood_ratios_give_the_bayesian_posterior() {
    let signed = |probability: f64| 2.0 * probability - 1.0;
    let odds_of = |probability: f64| probability / (1.0 - probability);
    let prior = 0.2;
    // Each source reports its own posterior from the same prior.
    for ratios in [[3.0, 5.0], [0.5, 8.0], [0.1, 0.4]] {
        let sources = ratios.map(|ratio| {
            let odds = odds_of(prior) * ratio;
            signed(odds / (1.0 + odds))
        });
        let bias = (1.0 - 2.0) * signed(prior).atanh();
        let fused = fuse_evidence(bias, &sources.map(|x| (1.0, x))).expect("finite");
        let odds = odds_of(prior) * ratios[0] * ratios[1];
        assert!(close(fused, signed(odds / (1.0 + odds))));
    }
}

/// Repeating a source is not new evidence, but the formula cannot know that.
#[test]
fn a_repeated_source_makes_naive_fusion_overconfident() {
    let source = 0.6; // The truth is 80% whichever copy is read.
    let fused = fuse_evidence(0.0, &[(1.0, source), (1.0, source)]).expect("finite");
    assert!(f64::midpoint(fused, 1.0) > 0.94);
}

#[test]
fn saturated_inputs_stay_finite_and_bounded() {
    let limit = (1.0 - EVIDENCE_EPSILON).atanh();
    for x in [1.0, 2.0, f64::MAX] {
        assert!(close(evidence(x), limit));
        assert!(close(evidence(-x), -limit));
    }
    let opposed = fuse_evidence(0.0, &[(1.0, 1.0), (1.0, -1.0)]).expect("finite");
    assert!(close(opposed, 0.0));
}

#[test]
fn invalid_values_give_no_result() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(fuse_evidence(0.0, &[(1.0, bad)]), None);
        assert_eq!(fuse_evidence(0.0, &[(bad, 0.5)]), None);
        assert_eq!(fuse_evidence(bad, &[(1.0, 0.5)]), None);
    }
}

/// `atanh` only undoes a TANH, so fusing TANH outputs is a plain TANH fan-in.
#[test]
fn fusing_tanh_outputs_is_a_tanh_fan_in_on_their_inputs() {
    let mut noise = Noise::new(3);
    for _ in 0..50 {
        let (u, v) = (2.0 * noise.next(), 2.0 * noise.next());
        let fused = fuse_evidence(0.3, &[(0.7, u.tanh()), (-0.4, v.tanh())]).expect("finite");
        assert!((fused - (0.3 + 0.7 * u - 0.4 * v).tanh()).abs() < 1e-9);
    }
}

#[test]
fn the_cubic_follows_atanh_over_its_range() {
    // The error grows with the scale, which is why the scale is limited.
    for (scale, limit) in [(0.5, 0.002), (0.75, 0.02), (0.9, 0.13)] {
        let (linear, cubic) = atanh_cubic(scale);
        for step in 0..=100 {
            let x = scale * f64::from(step) / 100.0;
            let error = (linear * x + cubic * x.powi(3) - x.atanh()).abs();
            assert!(error < limit, "scale {scale}, x {x}: {error}");
        }
    }
}

// ── Settings ───────────────────────────────────────────────────────────

#[test]
fn every_setting_replays_from_the_seed_and_covers_its_options() {
    let mut modes = HashSet::new();
    let mut scales = HashSet::new();
    let mut thresholds = HashSet::new();
    for seed in 0..60 {
        let run = resolve(Some(seed), EvidenceFusionOverrides::default());
        let record = run.record();
        let replay = resolve(Some(seed), EvidenceFusionOverrides::default()).record();
        assert_eq!(record.run_id, replay.run_id);
        assert_eq!(
            (&record.mode, &record.scale, &record.redundancy),
            (&replay.mode, &replay.scale, &replay.redundancy)
        );
        assert_eq!(record.mode.source, SettingSource::Drawn);
        modes.insert(record.mode.effective);
        scales.insert(record.scale.requested.map(f64::to_bits));
        thresholds.insert(record.redundancy.requested.map(f64::to_bits));
    }
    assert_eq!((modes.len(), scales.len(), thresholds.len()), (2, 3, 3));
}

#[test]
fn a_partial_override_leaves_the_other_draws_alone() {
    for seed in 0..20 {
        let drawn = resolve(Some(seed), EvidenceFusionOverrides::default()).record();
        let partial = resolve(
            Some(seed),
            EvidenceFusionOverrides {
                scale: Some(0.6),
                ..EvidenceFusionOverrides::default()
            },
        )
        .record();
        assert_eq!(partial.mode, drawn.mode);
        assert_eq!(partial.redundancy, drawn.redundancy);
        assert_eq!(partial.scale.requested, Some(0.6));
    }
}

#[test]
fn a_zero_threshold_is_used_and_control_settings_do_not_apply() {
    let zero = resolve(Some(SEED), fusion(0.5, 0.0)).record();
    assert_eq!(zero.redundancy.effective, Some(0.0));
    assert_eq!(zero.redundancy.source, SettingSource::Explicit);

    let control = resolve(Some(SEED), fan_in_only()).record();
    assert!(!control.enabled);
    assert_eq!(control.scale.effective, None);
    assert_eq!(control.scale.source, SettingSource::Inapplicable);
    assert_eq!(control.status, FusionStatus::DetectorNotReached);
}

#[test]
fn a_missing_seed_is_drawn_and_recorded() {
    let drawn = resolve(None, EvidenceFusionOverrides::default()).record();
    assert_eq!(drawn.seed.source, SettingSource::Drawn);
    let seed = drawn.seed.value.parse().expect("a u64 seed");
    let replay = resolve(Some(seed), EvidenceFusionOverrides::default()).record();
    assert_eq!(replay.run_id, drawn.run_id);
}

/// A fan-in joins two inputs, so one is not enough to fuse.
#[test]
fn a_creature_with_one_input_is_reported_and_runs_the_control() {
    let mut creature = creature(&[]);
    creature.neurons.retain(|n| n.neuron_type != "input");
    creature.input = 1;
    let input = input(Some(SEED), &creature);
    let run = EvidenceFusionRun::resolve(&RunContext::new(&input), &input, fusion(0.5, 0.8));
    let record = run.record();
    assert_eq!(record.constraint.as_deref(), Some("tooFewInputs"));
    assert_eq!(record.mode.requested, "evidence-fusion");
    assert_eq!(record.mode.effective, "fan-in");
    assert_eq!(record.mode.source, SettingSource::Constrained);
    assert_eq!(record.eligible_inputs, 1);
}

// ── Conversion ─────────────────────────────────────────────────────────

#[test]
fn the_control_returns_exactly_the_current_candidates() {
    let records = evidence_world(ROWS);
    let detected = detect(&records);
    let run = resolve(Some(SEED), fan_in_only());
    let mut candidates = run.convert(&detected, &creature(&[]), &records, &None);
    let current = fan_in_to_coordinated_candidates(&detected, &creature(&[]));
    assert_eq!(json!(candidates), json!(current));

    let record = run.attribute(&mut candidates, false);
    assert_eq!(record.status, FusionStatus::Completed);
    assert_eq!((record.attempts, record.evaluations), (1, 0));
    assert_eq!(only_pair(&record).outcome, PairOutcome::Control);
    assert_eq!(record.returned.len(), 1);
    assert_eq!(
        json!(candidates),
        json!(current),
        "no note on a chosen control"
    );
}

#[test]
fn additive_log_odds_are_fused_with_supported_activations() {
    let (candidates, record) = convert(&evidence_world(ROWS), fusion(0.9, 0.8));
    let pair = only_pair(&record);
    assert_eq!(pair.outcome, PairOutcome::Fused, "{pair:?}");
    let shares = pair.held_out.expect("scored");
    assert!(shares.exact > 0.95 && shares.portable.expect("valid") > 0.95);
    assert!(shares.portable > Some(shares.fitted_tanh));
    assert!(pair.approximation_error.expect("measured") <= MAX_APPROXIMATION_ERROR);
    assert_eq!(
        (record.attempts, record.evaluations, record.fused),
        (1, 4, 1)
    );

    let squashes: Vec<&str> = candidates[0]
        .operations
        .iter()
        .filter_map(|op| match op {
            CoordinatedStructuralOpJson::AddNeuron { squash, .. } => Some(squash.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(
        squashes,
        ["Cube", "Cube", "TANH"],
        "names NEAT-AI registers"
    );
    assert_eq!(candidates[0].operations.len(), 10);
    let comment = candidates[0].comment.as_deref().expect("a comment");
    assert!(comment.starts_with("Fan-in: "), "{comment}");
}

/// The negative control: a TANH of a plain sum has nothing for `atanh` to find.
#[test]
fn a_plain_weighted_sum_keeps_the_tanh_candidate() {
    let records = linear_world(ROWS);
    for scale in SCALE_OPTIONS {
        let (candidates, record) = convert(&records, fusion(scale, 0.8));
        let pair = only_pair(&record);
        assert_eq!(pair.outcome, PairOutcome::TanhAsGood, "{pair:?}");
        assert_eq!(
            json!(candidates),
            json!(fan_in_to_coordinated_candidates(
                &detect(&records),
                &creature(&[])
            ))
        );
    }
}

#[test]
fn correlated_sources_are_not_counted_twice() {
    let mut noise = Noise::new(5);
    let records = records(ROWS, |_| {
        let shared = 0.6 * noise.next();
        let (a, b) = (shared + 0.35 * noise.next(), shared + 0.35 * noise.next());
        [a, b, 0.6 * (a.atanh() + b.atanh()).tanh()]
    });
    let (_, strict) = convert(&records, fusion(0.9, 0.5));
    let pair = only_pair(&strict);
    assert_eq!(pair.outcome, PairOutcome::Redundant);
    assert!(pair.redundancy.expect("measured") > 0.5);
    assert_eq!(strict.evaluations, 0);
    // A looser threshold lets the same pair be tried.
    let (_, loose) = convert(&records, fusion(0.9, 1.0));
    assert_ne!(only_pair(&loose).outcome, PairOutcome::Redundant);
}

/// The detector drops duplicates itself. Handed one anyway, nothing is fitted.
#[test]
fn a_duplicated_source_is_never_fused() {
    let mut noise = Noise::new(6);
    let duplicates = records(ROWS, |_| {
        let a = 0.9 * noise.next();
        [a, a, 0.3 * a]
    });
    let mut pair = detect(&evidence_world(ROWS));
    pair[0].input_uuids = vec!["a".to_string(), "b".to_string()];
    for (threshold, outcome) in [(0.8, PairOutcome::Redundant), (1.0, PairOutcome::Unusable)] {
        let run = resolve(Some(SEED), fusion(0.9, threshold));
        run.convert(&pair, &creature(&[]), &duplicates, &None);
        let got = only_pair(&run.record()).outcome;
        assert!(got == outcome || got == PairOutcome::Redundant, "{got:?}");
    }
}

#[test]
fn too_few_rows_or_a_bad_value_keep_the_control() {
    let (candidates, record) = convert(&evidence_world(40), fusion(0.9, 0.8));
    assert_eq!(only_pair(&record).outcome, PairOutcome::TooFewRows);
    assert_eq!(candidates.len(), 1);

    let mut records = evidence_world(ROWS);
    let detected = detect(&records);
    records[0].1[3].activation = f32::NAN;
    let run = resolve(Some(SEED), fusion(0.9, 0.8));
    let candidates = run.convert(&detected, &creature(&[]), &records, &None);
    assert_eq!(only_pair(&run.record()).outcome, PairOutcome::Unusable);
    assert_eq!(candidates.len(), 1);
}

/// Inputs this small would need a larger weight than discovery allows.
#[test]
fn a_form_no_engine_can_hold_is_reported_and_not_returned() {
    let records = scaled_evidence_world(ROWS, 0.01);
    let (candidates, record) = convert(&records, fusion(0.9, 0.8));
    let pair = only_pair(&record);
    assert_eq!(pair.outcome, PairOutcome::ExactOnly);
    assert_eq!(pair.held_out.expect("scored").portable, None);
    assert_eq!((record.exact_only, record.fused), (1, 0));
    assert_eq!(candidates[0].operations.len(), 4, "the TANH candidate");
}

#[test]
fn a_passed_deadline_keeps_the_control_and_is_reported() {
    let records = evidence_world(ROWS);
    let run = resolve(Some(SEED), fusion(0.9, 0.8));
    let past = Some(SystemTime::UNIX_EPOCH);
    let candidates = run.convert(&detect(&records), &creature(&[]), &records, &past);
    let record = run.record();
    assert_eq!(only_pair(&record).outcome, PairOutcome::DeadlineReached);
    assert!(record.timed_out);
    assert_eq!(candidates.len(), 1);
}

#[test]
fn a_fused_candidate_replays_exactly() {
    let records = evidence_world(ROWS);
    let (first, _) = convert(&records, fusion(0.9, 0.8));
    // The recorded order must not matter.
    let mut shuffled = records;
    for (_, list) in &mut shuffled {
        list.reverse();
    }
    let run = resolve(Some(SEED), fusion(0.9, 0.8));
    let detected = detect(&evidence_world(ROWS));
    let second = run.convert(&detected, &creature(&[]), &shuffled, &None);
    assert_eq!(json!(first), json!(second));
}

// ── The returned operations ────────────────────────────────────────────

#[test]
fn the_returned_operations_survive_json_and_match_the_exact_formula() {
    let records = evidence_world(ROWS);
    let (candidates, record) = convert(&records, fusion(0.9, 0.8));
    let text = serde_json::to_string(&candidates[0].operations).expect("JSON");
    let mut read = candidates[0].clone();
    read.operations = serde_json::from_str(&text).expect("JSON");
    assert_eq!(candidate_id(&read), candidate_id(&candidates[0]));

    let graph = EmittedGraph::compile(&read.operations, &["a", "b"], "out").expect("valid");
    let (mut before, mut after) = (0.0, 0.0);
    for ((a, b), out) in records[0].1.iter().zip(&records[1].1).zip(&records[2].1) {
        let error = f64::from(out.errors[0]);
        let left = error - graph.contribution([a.activation, b.activation]);
        before += error * error;
        after += left * left;
    }
    assert!(1.0 - after / before > 0.95);
    assert_eq!(record.pairs[0].candidate_id, Some(candidate_id(&read)));
}

/// Every new neuron is placed before the target and reads only earlier ones.
#[test]
fn the_returned_operations_only_feed_forward_and_never_reuse_a_uuid() {
    let records = evidence_world(ROWS);
    let (first, _) = convert(&records, fusion(0.9, 0.8));
    let added = |candidate: &CoordinatedStructuralCandidateJson| -> Vec<String> {
        candidate
            .operations
            .iter()
            .filter_map(|op| match op {
                CoordinatedStructuralOpJson::AddNeuron {
                    neuron_uuid,
                    insert_before_neuron_uuid,
                    ..
                } => {
                    assert_eq!(insert_before_neuron_uuid.as_deref(), Some("out"));
                    Some(neuron_uuid.clone())
                }
                _ => None,
            })
            .collect()
    };
    let uuids = added(&first[0]);

    // Accept the candidate, then detect the same pair again.
    let taken: Vec<&str> = uuids.iter().map(String::as_str).collect();
    let run = resolve(Some(SEED), fusion(0.9, 0.8));
    let again = run.convert(&detect(&records), &creature(&taken), &records, &None);
    assert_eq!(only_pair(&run.record()).outcome, PairOutcome::Fused);
    let fresh = added(&again[0]);
    assert_eq!(fresh.len(), 3);
    assert!(fresh.iter().all(|uuid| !uuids.contains(uuid)));
}

#[test]
fn a_graph_with_a_cycle_an_unknown_name_or_another_operation_is_refused() {
    let (candidates, _) = convert(&evidence_world(ROWS), fusion(0.9, 0.8));
    let good = &candidates[0].operations;
    let compile = |operations: &[CoordinatedStructuralOpJson]| {
        EmittedGraph::compile(operations, &["a", "b"], "out").is_some()
    };
    assert!(compile(good));

    let CoordinatedStructuralOpJson::AddNeuron {
        neuron_uuid: cube, ..
    } = &good[0]
    else {
        panic!("a neuron comes first");
    };
    let CoordinatedStructuralOpJson::AddNeuron {
        neuron_uuid: fused, ..
    } = &good[2]
    else {
        panic!("the fusion neuron comes third");
    };
    for bad in [
        json!({"type": "addSynapse", "fromNeuronUuid": fused, "toNeuronUuid": cube, "weight": 1.0}),
        json!({"type": "addSynapse", "fromNeuronUuid": "gone", "toNeuronUuid": "out", "weight": 1.0}),
        json!({"type": "addNeuron", "neuronUuid": "x", "neuronType": "hidden", "squash": "ATANH", "bias": 0.0}),
        json!({"type": "removeNeuron", "neuronUuid": "b"}),
    ] {
        let mut operations = good.clone();
        operations.push(serde_json::from_value(bad.clone()).expect("an operation"));
        assert!(!compile(&operations), "{bad}");
    }
}

// ── Attribution ────────────────────────────────────────────────────────

#[test]
fn verdicts_join_back_to_the_fused_candidate() {
    let run = resolve(Some(SEED), fusion(0.9, 0.8));
    let records = evidence_world(ROWS);
    let mut candidates = run.convert(&detect(&records), &creature(&[]), &records, &None);
    // A candidate from another module keeps its comment.
    let mut other = candidates[0].clone();
    other.operations.truncate(1);
    other.comment = Some("other: test".to_string());
    candidates.push(other);
    let record = run.attribute(&mut candidates, false);
    assert!(record.contributed);
    assert_eq!(record.returned.len(), 1);

    assert_eq!(candidates[1].comment.as_deref(), Some("other: test"));
    let comment = candidates[0].comment.as_deref().expect("annotated");
    assert!(comment.ends_with("mode=evidence-fusion scale=0.9 redundancy=0.8 fused=true"));
    let (run_id, id) = parse_provenance(comment).expect("carries both IDs");
    assert_eq!(
        (run_id, id),
        (
            record.run_id.as_str(),
            record.returned[0].candidate_id.as_str()
        )
    );
    // A later note from another experiment does not hide this one.
    let later = format!("{comment} | module-ranking/1 run=x candidate=y");
    assert_eq!(parse_provenance(&later), Some((run_id, id)));

    let verdict = |run_id: &str, improved| VerifiedOutcome {
        run_id: run_id.to_string(),
        candidate_id: id.to_string(),
        improved,
        gain: 0.5,
    };
    let unknown = record.join_outcomes(&[verdict("another run", true)]);
    assert_eq!((unknown.unknown, unknown.evaluated), (1, 0));
    let won = record.join_outcomes(&[verdict(run_id, true), verdict(run_id, true)]);
    assert_eq!((won.verified_wins, won.fused_wins), (1, 1));
    assert!(close(won.fused_gain, 0.5));
    let lost = record.join_outcomes(&[verdict(run_id, false)]);
    assert_eq!((lost.evaluated, lost.verified_wins), (1, 0));
    assert!(close(lost.verified_gain, 0.0));
}

/// A drawn control is noted too, so its verdicts can be compared with fusion's.
#[test]
fn a_drawn_control_is_noted_and_a_failed_run_is_recorded() {
    let seed = (0..)
        .find(|seed| {
            !resolve(Some(*seed), EvidenceFusionOverrides::default())
                .record
                .enabled
        })
        .expect("some seed draws the control");
    let run = resolve(Some(seed), EvidenceFusionOverrides::default());
    let records = evidence_world(ROWS);
    let mut candidates = run.convert(&detect(&records), &creature(&[]), &records, &None);
    let record = run.attribute(&mut candidates, false);
    assert!(!record.contributed);
    let comment = candidates[0].comment.as_deref().expect("annotated");
    assert!(
        comment.contains("mode=fan-in scale=none redundancy=none fused=false"),
        "{comment}"
    );

    assert_eq!(run.fail().status, FusionStatus::Failed);
    let text = serde_json::to_string(&record).expect("JSON");
    let read: EvidenceFusionRecordJson = serde_json::from_str(&text).expect("JSON");
    assert_eq!(read, record);
}
