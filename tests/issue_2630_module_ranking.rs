//! Issue #2630 — Thompson sampling in the module-history ranking, end to end.
//!
//! Every test drives the shipped entry point, `analyze_parallel`, on a creature
//! that enough modules have ideas about for the candidate limit to bite. The
//! verdicts at the end are a replay: they are fixed here, not measured, so the
//! join from a run's record to its verified outcomes has a known answer.

#![allow(clippy::cast_precision_loss)] // Synthetic activations from loop counters.

use neat_ai_discovery::analysis::GpuAnalyzer;
use neat_ai_discovery::analysis::experiments::module_ranking::{
    ModuleRankingRecordJson, RunStatus, parse_provenance,
};
use neat_ai_discovery::analysis::experiments::{SettingSource, VerifiedOutcome};
use neat_ai_discovery::analyze_parallel_internal;
use neat_ai_discovery::parquet_format::write_records_to_parquet;
use neat_ai_discovery::types::DiscoverRecord;
use serde_json::{Value, json};
use serial_test::serial;
use std::collections::{BTreeMap, BTreeSet};

const MODE_ENV: &str = "NEAT_AI_DISCOVERY_MODULE_RANKING";
const MIXING_ENV: &str = "NEAT_AI_DISCOVERY_MODULE_RANKING_MIXING";

const INPUTS: usize = 6;
const HIDDEN: usize = 12;
const OBSERVATIONS: u32 = 200;
const LIMIT: usize = 12;

/// Sets the experiment's two variables for one test and restores them after.
struct Settings([(&'static str, Option<String>); 2]);

impl Settings {
    fn new(mode: Option<&str>, mixing: Option<&str>) -> Self {
        let previous = [MODE_ENV, MIXING_ENV].map(|key| (key, std::env::var(key).ok()));
        for (key, value) in [(MODE_ENV, mode), (MIXING_ENV, mixing)] {
            set(key, value);
        }
        Self(previous)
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

fn connected(input: usize, hidden: usize) -> bool {
    (input + hidden).is_multiple_of(2)
}

fn weight(hidden: usize) -> f32 {
    0.3 + 0.1 * hidden as f32
}

fn bias(hidden: usize) -> f32 {
    if hidden.is_multiple_of(4) { -3.0 } else { 0.1 }
}

fn is_relu(hidden: usize) -> bool {
    hidden.is_multiple_of(3)
}

fn neuron(uuid: String, kind: &str, squash: &str, bias: f32) -> Value {
    json!({"uuid": uuid, "type": kind, "squash": squash, "bias": bias})
}

fn synapse(from: String, to: String, weight: f32) -> Value {
    json!({"fromUUID": from, "toUUID": to, "weight": weight})
}

/// Hidden neurons that are redundant, dead, saturated or mismatched by turns.
fn creature() -> Value {
    let mut neurons: Vec<Value> = (0..INPUTS)
        .map(|i| neuron(format!("input-{i}"), "input", "IDENTITY", 0.0))
        .collect();
    let mut synapses = Vec::new();
    for h in 0..HIDDEN {
        let squash = if is_relu(h) { "ReLU" } else { "TANH" };
        neurons.push(neuron(format!("h-{h}"), "hidden", squash, bias(h)));
        for i in (0..INPUTS).filter(|i| connected(*i, h)) {
            synapses.push(synapse(format!("input-{i}"), format!("h-{h}"), weight(h)));
        }
        synapses.push(synapse(format!("h-{h}"), "output-0".to_string(), 0.2));
    }
    neurons.push(neuron("output-0".to_string(), "output", "IDENTITY", 0.0));
    json!({"input": INPUTS, "output": 1, "neurons": neurons, "synapses": synapses})
}

fn records() -> Vec<DiscoverRecord> {
    let mut records = Vec::new();
    for obs in 0..OBSERVATIONS {
        let x: Vec<f32> = (0..INPUTS)
            .map(|i| (obs as f32 * 0.37 * (i as f32 + 1.0)).sin())
            .collect();
        for (i, value) in x.iter().enumerate() {
            let uuid = format!("input-{i}");
            records.push(DiscoverRecord::new(obs, uuid, None, *value, vec![]));
        }
        let mut output = 0.0;
        for h in 0..HIDDEN {
            let total = bias(h)
                + (0..INPUTS)
                    .filter(|i| connected(*i, h))
                    .map(|i| x[i] * weight(h))
                    .sum::<f32>();
            let activation = if is_relu(h) {
                total.max(0.0)
            } else {
                total.tanh()
            };
            output += 0.2 * activation;
            records.push(DiscoverRecord::new(
                obs,
                format!("h-{h}"),
                Some(total),
                activation,
                vec![0.1 * x[0] * x[1]],
            ));
        }
        records.push(DiscoverRecord::new(
            obs,
            "output-0".to_string(),
            Some(output),
            output,
            vec![0.4 * x[0] * x[1] + 0.2 * x[2]],
        ));
    }
    records
}

/// Verified history: one module well tested and poor, one barely tested.
fn history() -> Value {
    json!({"modules": {
        "bimodal neuron detection": {"attempts": 40, "successes": 3, "candidatesProduced": 80},
        "saturation detection": {"attempts": 3, "successes": 2, "candidatesProduced": 4},
        "oscillating neuron detection": {"attempts": 30, "successes": 15, "candidatesProduced": 60},
    }})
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
        let focus: Vec<String> = (0..HIDDEN)
            .map(|h| format!("h-{h}"))
            .chain(["output-0".to_string()])
            .collect();
        let mut request = json!({
            "parquetFile": self.parquet,
            "creature": creature(),
            "focusNeurons": focus,
            "maxSynapseCandidates": LIMIT,
            "includeNeuronAnalysis": false,
            "randomSeed": 42,
            "moduleOutcomeTracker": history(),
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

fn record(response: &Value) -> ModuleRankingRecordJson {
    serde_json::from_value(response["experiments"]["moduleRanking"].clone())
        .expect("every result carries the run's record")
}

fn coordinated(response: &Value) -> &Vec<Value> {
    response["coordinatedStructuralCandidates"]
        .as_array()
        .expect("coordinated candidates")
}

/// The returned candidates in a fixed order.
///
/// The pipeline already returned candidates of exactly equal gain in either
/// order before this experiment, so two responses are compared as sets.
fn candidate_set(response: &Value) -> BTreeSet<String> {
    let set: BTreeSet<String> = coordinated(response).iter().map(Value::to_string).collect();
    assert!(!set.is_empty());
    set
}

fn returned_ids(record: &ModuleRankingRecordJson) -> BTreeSet<&str> {
    record
        .shortlist
        .iter()
        .map(|entry| entry.candidate_id.as_str())
        .collect()
}

#[test]
#[serial]
fn sampling_changes_the_shortlist_under_the_same_limit() {
    let Some(fixture) = Fixture::new("sampling_changes_the_shortlist_under_the_same_limit") else {
        return;
    };
    // With a deadline the limit takes turns between the candidate kinds, which
    // is how NEAT-AI always calls it. Without one it is by gain alone.
    for deadline in [Value::Null, json!(600_000)] {
        let _settings = Settings::new(Some("mean"), None);
        let control = record(&fixture.analyse(json!({"analysisDeadlineMs": deadline})));
        assert!(!control.enabled && !control.contributed);
        assert!(!control.cuts.is_empty(), "the limit must bite");

        let _settings = Settings::new(Some("thompson"), Some("1"));
        let mut changed = 0;
        for seed in 0..6 {
            let request = json!({"analysisDeadlineMs": deadline, "randomSeed": seed});
            let response = fixture.analyse(request);
            let treated = record(&response);
            assert!(treated.enabled);
            assert_eq!(treated.shortlist.len(), coordinated(&response).len());
            for cut in &treated.cuts {
                assert!(cut.kept <= LIMIT && cut.kept < cut.pool);
                assert_eq!(cut.entered.len(), cut.displaced.len());
            }
            let entered: BTreeSet<&str> = treated
                .shortlist
                .iter()
                .filter(|entry| entry.entered)
                .map(|entry| entry.candidate_id.as_str())
                .collect();
            assert_eq!(treated.contributed, !entered.is_empty());
            changed += usize::from(!entered.is_subset(&returned_ids(&control)));
        }
        assert!(changed > 0, "no seed changed the shortlist ({deadline})");
    }
}

#[test]
#[serial]
fn control_settings_leave_the_candidates_as_they_were() {
    let Some(fixture) = Fixture::new("control_settings_leave_the_candidates_as_they_were") else {
        return;
    };
    let candidates = |mode, mixing| {
        let _settings = Settings::new(Some(mode), mixing);
        let response = fixture.analyse(json!({}));
        let record = record(&response);
        assert_eq!(record.status, RunStatus::Completed);
        assert!(!record.enabled);
        for candidate in coordinated(&response) {
            let comment = candidate["comment"].as_str().unwrap_or_default();
            assert_eq!(parse_provenance(comment), None);
        }
        candidate_set(&response)
    };
    let control = candidates("mean", None);
    assert_eq!(control, candidates("mean", Some("0.5")));
    assert_eq!(control, candidates("thompson", Some("0")));
}

#[test]
#[serial]
fn a_run_replays_from_its_seed_whatever_the_thread_count() {
    let Some(fixture) = Fixture::new("a_run_replays_from_its_seed_whatever_the_thread_count")
    else {
        return;
    };
    let _settings = Settings::new(Some("thompson"), None);
    let replay = |threads| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("thread pool");
        record(&pool.install(|| fixture.analyse(json!({}))))
    };
    let (first, second) = (replay(1), replay(4));
    assert!(first.enabled);
    assert_eq!(first.mixing.source, SettingSource::Drawn);
    assert_eq!(first.run_id, second.run_id);
    assert_eq!(first.mode, second.mode);
    assert_eq!(first.mixing, second.mixing);

    // The detectors themselves do not promise the same pool twice (equal gains
    // come back in any order), so what must replay is every module's draw.
    let draws = |record: &ModuleRankingRecordJson| -> BTreeMap<String, Option<f64>> {
        record
            .modules
            .iter()
            .map(|(name, module)| (name.clone(), module.sample))
            .collect()
    };
    assert!(draws(&first).len() > 10);
    assert_eq!(draws(&first), draws(&second));
}

#[test]
#[serial]
fn a_missing_seed_is_drawn_recorded_and_replayable() {
    let Some(fixture) = Fixture::new("a_missing_seed_is_drawn_recorded_and_replayable") else {
        return;
    };
    let _settings = Settings::new(None, None);
    let drawn = record(&fixture.analyse(json!({"randomSeed": null})));
    assert_eq!(drawn.seed.source, SettingSource::Drawn);
    let seed: u64 = drawn.seed.value.parse().expect("a u64 seed");
    let replay = record(&fixture.analyse(json!({"randomSeed": seed})));
    assert_eq!(replay.run_id, drawn.run_id);
    assert_eq!(replay.mode, drawn.mode);
    assert_eq!(replay.mixing, drawn.mixing);
}

#[test]
#[serial]
fn no_history_is_reported_and_leaves_the_candidates_as_they_were() {
    let Some(fixture) =
        Fixture::new("no_history_is_reported_and_leaves_the_candidates_as_they_were")
    else {
        return;
    };
    let without_history = |mode| {
        let _settings = Settings::new(Some(mode), None);
        fixture.analyse(json!({"moduleOutcomeTracker": null}))
    };
    let requested = without_history("thompson");
    let record = record(&requested);
    assert_eq!(record.constraint.as_deref(), Some("noUsableHistory"));
    assert_eq!(record.mode.requested, "thompson");
    assert_eq!(record.mode.effective, "mean");
    assert_eq!(record.mode.source, SettingSource::Constrained);
    assert_eq!(
        candidate_set(&requested),
        candidate_set(&without_history("mean"))
    );
}

#[test]
#[serial]
fn an_invalid_setting_fails_the_run_and_names_the_variable() {
    let Some(fixture) = Fixture::new("an_invalid_setting_fails_the_run_and_names_the_variable")
    else {
        return;
    };
    for (mode, mixing, named) in [
        (Some("greedy"), None, MODE_ENV),
        (None, Some("1.5"), MIXING_ENV),
        (None, Some("NaN"), MIXING_ENV),
    ] {
        let _settings = Settings::new(mode, mixing);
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
    let _settings = Settings::new(Some("thompson"), Some("0.5"));
    for changes in [
        json!({"maxSynapseCandidates": 0}),
        json!({"includeSynapseAnalysis": false}),
        json!({"analysisDeadlineMs": 1}),
    ] {
        let record = record(&fixture.analyse(changes.clone()));
        assert_ne!(record.status, RunStatus::Completed, "{changes}");
        assert_eq!(record.stages.shortlisted, 0, "{changes}");
        assert_eq!(record.stages.evaluated, None, "unknown, not zero");
        assert!(record.enabled && !record.contributed, "{changes}");
    }
}

/// Replay fixed verdicts, by module, through the IDs a consumer would hold.
#[test]
#[serial]
fn known_verdicts_join_back_to_the_modules_that_earned_them() {
    let Some(fixture) = Fixture::new("known_verdicts_join_back_to_the_modules_that_earned_them")
    else {
        return;
    };
    let _settings = Settings::new(Some("thompson"), Some("1"));
    let response = fixture.analyse(json!({}));
    let record = record(&response);
    let modules: BTreeMap<&str, Option<&str>> = record
        .shortlist
        .iter()
        .map(|entry| (entry.candidate_id.as_str(), entry.module.as_deref()))
        .collect();

    // The first returned candidate gets no verdict. Of the others, only those
    // from modules with little history are accepted, each for a gain of 0.25.
    let mut outcomes = Vec::new();
    let mut expected_wins = 0_u8;
    for candidate in coordinated(&response).iter().skip(1) {
        let comment = candidate["comment"].as_str().expect("annotated");
        let (run_id, candidate_id) = parse_provenance(comment).expect("carries both IDs");
        assert_eq!(run_id, record.run_id);
        let improved = modules[candidate_id].is_some_and(|m| record.modules[m].underexplored);
        expected_wins += u8::from(improved);
        outcomes.push(VerifiedOutcome {
            run_id: run_id.to_string(),
            candidate_id: candidate_id.to_string(),
            improved,
            gain: 0.25,
        });
    }

    let summary = record.join_outcomes(&outcomes);
    assert!(expected_wins > 0);
    assert_eq!(summary.unknown, 1);
    assert_eq!(summary.stages.evaluated, Some(outcomes.len()));
    assert_eq!(
        summary.stages.verified_wins,
        Some(usize::from(expected_wins))
    );
    assert!(summary.stages.generated > summary.stages.ranked);
    assert!(summary.stages.ranked > summary.stages.shortlisted);
    let gain = 0.25 * f64::from(expected_wins);
    assert!((summary.verified_gain - gain).abs() < 1e-9);
    assert!((summary.underexplored_gain - gain).abs() < 1e-9);
    assert!(!summary.modules.contains_key("bimodal neuron detection"));
}
