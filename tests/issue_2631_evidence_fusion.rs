//! Issue #2631 — evidence fusion against the TANH fan-in, end to end.
//!
//! Every test drives the shipped entry point, `analyze_parallel`, on two sources
//! whose log-odds add up to the output's error. The verdicts at the end are a
//! replay: they are fixed here, not measured, so the join from a run's record to
//! its verified outcomes has a known answer.

use neat_ai_discovery::analysis::GpuAnalyzer;
use neat_ai_discovery::analysis::experiments::evidence_fusion::{
    EvidenceFusionRecordJson, FusionStatus, PairOutcome, parse_provenance,
};
use neat_ai_discovery::analysis::experiments::{SettingSource, VerifiedOutcome, module_ranking};
use neat_ai_discovery::analyze_parallel_internal;
use neat_ai_discovery::parquet_format::write_records_to_parquet;
use neat_ai_discovery::types::DiscoverRecord;
use rand::{RngExt, SeedableRng, rngs::StdRng};
use serde_json::{Value, json};
use serial_test::serial;

const MODE_ENV: &str = "NEAT_AI_DISCOVERY_FAN_IN_MODE";
const SCALE_ENV: &str = "NEAT_AI_DISCOVERY_FAN_IN_EVIDENCE_SCALE";
const REDUNDANCY_ENV: &str = "NEAT_AI_DISCOVERY_FAN_IN_REDUNDANCY";
const RANKING_ENV: &str = "NEAT_AI_DISCOVERY_MODULE_RANKING";

const OBSERVATIONS: u32 = 600;

/// Sets the experiments' variables for one test and restores them after.
struct Settings([(&'static str, Option<String>); 4]);

impl Settings {
    fn new(mode: Option<&str>, scale: Option<&str>, redundancy: Option<&str>) -> Self {
        let wanted = [
            (MODE_ENV, mode),
            (SCALE_ENV, scale),
            (REDUNDANCY_ENV, redundancy),
            // The other experiment stays at its control unless a test wants both.
            (RANKING_ENV, Some("mean")),
        ];
        let previous = wanted.map(|(key, _)| (key, std::env::var(key).ok()));
        for (key, value) in wanted {
            set(key, value);
        }
        Self(previous)
    }

    fn fusion() -> Self {
        Self::new(Some("evidence-fusion"), Some("0.9"), Some("0.8"))
    }

    fn control() -> Self {
        Self::new(Some("fan-in"), None, None)
    }
}

impl Drop for Settings {
    fn drop(&mut self) {
        for (key, value) in &self.0 {
            set(key, value.as_deref());
        }
    }
}

fn set(key: &str, value: Option<&str>) {
    // SAFETY: every test here is #[serial], so nothing else reads the environment.
    unsafe {
        match value {
            Some(value) => std::env::set_var(key, value),
            None => std::env::remove_var(key),
        }
    }
}

/// Three inputs, of which the first two carry the evidence. The detector reads
/// inputs from `neurons`, so they are listed there.
fn creature() -> Value {
    let neuron = |uuid: &str, kind: &str| json!({"uuid": uuid, "type": kind, "squash": "IDENTITY", "bias": 0.0});
    json!({
        "input": 3,
        "output": 1,
        "neurons": [
            neuron("input-0", "input"),
            neuron("input-1", "input"),
            neuron("input-2", "input"),
            neuron("output-0", "output"),
        ],
        "synapses": [{"fromUUID": "input-2", "toUUID": "output-0", "weight": 0.2}],
    })
}

#[allow(clippy::cast_possible_truncation)] // Synthetic values near 1.
fn records() -> Vec<DiscoverRecord> {
    let mut rng = StdRng::seed_from_u64(2631);
    let mut records = Vec::new();
    for obs in 0..OBSERVATIONS {
        // Mostly unsure, and now and then nearly certain.
        let mut log_odds = || {
            let value: f64 = rng.random_range(-1.0..1.0);
            if rng.random_bool(0.1) {
                3.0 * value.signum()
            } else {
                0.4 * value
            }
        };
        let (u, v) = (log_odds(), log_odds());
        let other: f64 = rng.random_range(-1.0..1.0);
        for (i, value) in [u.tanh(), v.tanh(), other].into_iter().enumerate() {
            let uuid = format!("input-{i}");
            records.push(DiscoverRecord::new(obs, uuid, None, value as f32, vec![]));
        }
        let output = (0.2 * other) as f32;
        let error = 0.6 * (0.3 * (u + v)).tanh();
        records.push(DiscoverRecord::new(
            obs,
            "output-0".to_string(),
            Some(output),
            output,
            vec![error as f32],
        ));
    }
    records
}

struct Fixture {
    _dir: tempfile::TempDir,
    parquet: String,
}

impl Fixture {
    /// `None` on a host without a GPU, where no candidate is ever formed.
    fn new(test: &str) -> Option<Self> {
        if !GpuAnalyzer::gpu_is_available() {
            eprintln!("Skipping {test}: no GPU available");
            return None;
        }
        let dir = tempfile::tempdir().expect("temp dir");
        let parquet = dir.path().join("records.parquet");
        let parquet = parquet.to_str().expect("UTF-8 path").to_string();
        write_records_to_parquet(&parquet, &records()).expect("write parquet");
        Some(Self { _dir: dir, parquet })
    }

    /// Run the entry point, with `changes` laid over the default request.
    fn run(&self, changes: Value) -> Value {
        let mut request = json!({
            "parquetFile": self.parquet,
            "creature": creature(),
            "focusNeurons": ["output-0"],
            "maxSynapseCandidates": 200,
            "includeNeuronAnalysis": false,
            "randomSeed": 42,
        });
        for (key, value) in changes.as_object().expect("an object of changes") {
            request[key] = value.clone();
        }
        let response = analyze_parallel_internal(&request.to_string()).expect("a response");
        serde_json::from_str(&response).expect("response JSON")
    }

    fn analyse(&self, changes: Value) -> Value {
        let response = self.run(changes);
        assert_eq!(response["success"], true, "{response}");
        response
    }
}

fn record(response: &Value) -> EvidenceFusionRecordJson {
    serde_json::from_value(response["experiments"]["evidenceFusion"].clone())
        .expect("every result carries the run's record")
}

/// The returned candidates that carry this experiment's note, with their IDs.
fn noted(response: &Value) -> Vec<(&Value, &str, &str)> {
    response["coordinatedStructuralCandidates"]
        .as_array()
        .expect("coordinated candidates")
        .iter()
        .filter_map(|candidate| {
            let (run, id) = parse_provenance(candidate["comment"].as_str()?)?;
            Some((candidate, run, id))
        })
        .collect()
}

/// The returned fan-in candidates over the two sources of evidence.
fn fan_ins(response: &Value) -> Vec<&Value> {
    let pair = |comment: &str| {
        comment.starts_with("Fan-in: ")
            && comment.contains("input-0")
            && comment.contains("input-1")
    };
    response["coordinatedStructuralCandidates"]
        .as_array()
        .expect("coordinated candidates")
        .iter()
        .filter(|candidate| candidate["comment"].as_str().is_some_and(pair))
        .collect()
}

#[test]
#[serial]
fn a_fused_candidate_replaces_the_tanh_one_in_the_response() {
    let Some(fixture) = Fixture::new("a_fused_candidate_replaces_the_tanh_one_in_the_response")
    else {
        return;
    };
    let _settings = Settings::fusion();
    let response = fixture.analyse(json!({}));
    let record = record(&response);
    assert_eq!(record.status, FusionStatus::Completed);
    assert!(record.enabled && record.contributed, "{record:?}");
    assert_eq!(record.fused, 1);
    let pair = &record.pairs[0];
    let shares = pair.held_out.expect("scored");
    assert!(shares.portable > Some(1.05 * shares.fitted_tanh.max(shares.control)));

    let fan_ins = fan_ins(&response);
    assert_eq!(
        fan_ins.len(),
        1,
        "one candidate per pair, whatever its form"
    );
    let squashes: Vec<&str> = fan_ins[0]["operations"]
        .as_array()
        .expect("operations")
        .iter()
        .filter_map(|op| op["squash"].as_str())
        .collect();
    assert_eq!(squashes, ["Cube", "Cube", "TANH"]);
    let noted = noted(&response);
    assert_eq!(noted.len(), 1);
    assert_eq!(Some(noted[0].2), pair.candidate_id.as_deref());
}

#[test]
#[serial]
fn a_chosen_control_returns_the_tanh_candidate_without_a_note() {
    let Some(fixture) = Fixture::new("a_chosen_control_returns_the_tanh_candidate_without_a_note")
    else {
        return;
    };
    for mode in ["fan-in", "off"] {
        let _settings = Settings::new(Some(mode), Some("0.9"), None);
        let response = fixture.analyse(json!({}));
        let record = record(&response);
        assert!(!record.enabled && !record.contributed);
        assert_eq!(record.scale.source, SettingSource::Inapplicable);
        assert_eq!(record.pairs[0].outcome, PairOutcome::Control);
        assert_eq!((record.evaluations, record.returned.len()), (0, 1));
        let fan_ins = fan_ins(&response);
        assert_eq!(fan_ins.len(), 1);
        assert_eq!(fan_ins[0]["operations"].as_array().map(Vec::len), Some(4));
        assert!(noted(&response).is_empty());
    }
}

#[test]
#[serial]
fn a_run_replays_from_its_seed_whatever_the_thread_count() {
    let Some(fixture) = Fixture::new("a_run_replays_from_its_seed_whatever_the_thread_count")
    else {
        return;
    };
    let _settings = Settings::fusion();
    let replay = |threads| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("thread pool");
        let response = pool.install(|| fixture.analyse(json!({})));
        let operations = fan_ins(&response)[0]["operations"].clone();
        (record(&response), operations)
    };
    let ((first, first_operations), (second, second_operations)) = (replay(1), replay(4));
    assert_eq!(first.run_id, second.run_id);
    assert_eq!(first.pairs[0].candidate_id, second.pairs[0].candidate_id);
    assert_eq!(first_operations, second_operations);
}

#[test]
#[serial]
fn a_missing_seed_is_drawn_recorded_and_replayable() {
    let Some(fixture) = Fixture::new("a_missing_seed_is_drawn_recorded_and_replayable") else {
        return;
    };
    let _settings = Settings::new(None, None, None);
    let drawn = record(&fixture.analyse(json!({"randomSeed": null})));
    assert_eq!(drawn.seed.source, SettingSource::Drawn);
    assert_eq!(drawn.mode.source, SettingSource::Drawn);
    let seed: u64 = drawn.seed.value.parse().expect("a u64 seed");
    let replay = record(&fixture.analyse(json!({"randomSeed": seed})));
    assert_eq!(replay.run_id, drawn.run_id);
    assert_eq!(replay.mode, drawn.mode);
    assert_eq!(replay.scale, drawn.scale);
    assert_eq!(replay.redundancy, drawn.redundancy);
}

/// Each experiment keeps its own record and its own note.
#[test]
#[serial]
fn both_experiments_can_run_and_are_logged_apart() {
    let Some(fixture) = Fixture::new("both_experiments_can_run_and_are_logged_apart") else {
        return;
    };
    let _settings = Settings::fusion();
    set(RANKING_ENV, Some("thompson"));
    let response = fixture.analyse(json!({"moduleOutcomeTracker": {"modules": {
        "fan-in candidate generation": {"attempts": 9, "successes": 4, "candidatesProduced": 9},
    }}}));
    let fusion = record(&response);
    let ranking: module_ranking::ModuleRankingRecordJson =
        serde_json::from_value(response["experiments"]["moduleRanking"].clone())
            .expect("the ranking record");
    assert!(fusion.enabled && ranking.enabled);
    assert_ne!(fusion.run_id, ranking.run_id);
    let comment = fan_ins(&response)[0]["comment"]
        .as_str()
        .expect("annotated");
    let (fusion_run, id) = parse_provenance(comment).expect("fusion note");
    let (ranking_run, same_id) = module_ranking::parse_provenance(comment).expect("ranking note");
    assert_eq!(
        (fusion_run, ranking_run),
        (&*fusion.run_id, &*ranking.run_id)
    );
    assert_eq!(id, same_id, "one candidate has one ID");
}

/// Production creatures list no inputs, which leaves the detector nothing.
#[test]
#[serial]
fn a_creature_that_lists_no_inputs_is_recorded_as_such() {
    let Some(fixture) = Fixture::new("a_creature_that_lists_no_inputs_is_recorded_as_such") else {
        return;
    };
    let _settings = Settings::fusion();
    let mut creature = creature();
    let neurons = creature["neurons"].as_array_mut().expect("neurons");
    neurons.retain(|neuron| neuron["type"] != "input");
    let record = record(&fixture.analyse(json!({"creature": creature})));
    assert_eq!(record.constraint.as_deref(), Some("tooFewInputs"));
    assert_eq!(record.mode.requested, "evidence-fusion");
    assert_eq!(record.mode.source, SettingSource::Constrained);
    assert_eq!((record.attempts, record.contributed), (0, false));
}

#[test]
#[serial]
fn an_invalid_setting_fails_the_run_and_names_the_variable() {
    let Some(fixture) = Fixture::new("an_invalid_setting_fails_the_run_and_names_the_variable")
    else {
        return;
    };
    for (mode, scale, redundancy, named) in [
        (Some("atanh"), None, None, MODE_ENV),
        (None, Some("1"), None, SCALE_ENV),
        (None, Some("NaN"), None, SCALE_ENV),
        (None, None, Some("-0.1"), REDUNDANCY_ENV),
    ] {
        let _settings = Settings::new(mode, scale, redundancy);
        let response = fixture.run(json!({}));
        assert_eq!(response["success"], false);
        let error = response["error"].as_str().expect("an error message");
        assert!(error.contains(named), "{error}");
    }
}

#[test]
#[serial]
fn runs_that_return_nothing_are_still_recorded() {
    let Some(fixture) = Fixture::new("runs_that_return_nothing_are_still_recorded") else {
        return;
    };
    let _settings = Settings::fusion();
    for changes in [
        json!({"maxSynapseCandidates": 0}),
        json!({"includeSynapseAnalysis": false}),
        json!({"analysisDeadlineMs": 1}),
    ] {
        let record = record(&fixture.analyse(changes.clone()));
        assert!(record.enabled && !record.contributed, "{changes}");
        assert!(record.returned.is_empty(), "{changes}");
    }
}

/// Replay fixed verdicts through the IDs a consumer would hold.
#[test]
#[serial]
fn known_verdicts_join_back_to_the_form_that_earned_them() {
    let Some(fixture) = Fixture::new("known_verdicts_join_back_to_the_form_that_earned_them")
    else {
        return;
    };
    let settings = Settings::fusion();
    let response = fixture.analyse(json!({}));
    let record = record(&response);
    let outcomes: Vec<VerifiedOutcome> = noted(&response)
        .into_iter()
        .map(|(_, run, id)| VerifiedOutcome {
            run_id: run.to_string(),
            candidate_id: id.to_string(),
            improved: true,
            gain: 0.25,
        })
        .collect();
    let verdicts = record.join_outcomes(&outcomes);
    assert_eq!((verdicts.evaluated, verdicts.unknown), (1, 0));
    assert_eq!((verdicts.verified_wins, verdicts.fused_wins), (1, 1));
    assert!((verdicts.fused_gain - 0.25).abs() < 1e-9);
    let missing = record.join_outcomes(&[]);
    assert_eq!(
        (missing.evaluated, missing.unknown),
        (0, 1),
        "unknown, not lost"
    );

    // The control's win on the same pair is not credited to fusion.
    drop(settings);
    let _settings = Settings::control();
    let response = fixture.analyse(json!({}));
    let control = self::record(&response);
    let verdicts = control.join_outcomes(&[VerifiedOutcome {
        run_id: control.run_id.clone(),
        candidate_id: control.returned[0].candidate_id.clone(),
        improved: true,
        gain: 0.25,
    }]);
    assert_eq!((verdicts.verified_wins, verdicts.fused_wins), (1, 0));
}
