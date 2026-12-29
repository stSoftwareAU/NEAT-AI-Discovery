//! The calls that a caller in Rust makes without JSON (stSoftwareAU/NEAT-AI#4471).
//!
//! NEAT-AI's own Rust crate records, merges, ranks and analyses through the
//! `*_typed` functions. Each one must give the same answer as its JSON twin and
//! hold its request to the same rules, because nothing else checks a request
//! that never went through serde.

use crate::common::{hidden, make_creature, output, synapse};
use neat_ai_discovery::{
    AnalyzeParallelInput, CreatureJson, MergeParquetInput, NeuronData, RankFocusNeuronsInput,
    ReadDiscoveryInput, RecordDiscoveryInput, TrainingRecord, analyze_parallel_internal,
    analyze_parallel_typed, merge_discovery_parquet_internal, merge_discovery_parquet_typed,
    open_gpu_process_lifecycle_internal, rank_focus_neurons_internal, rank_focus_neurons_typed,
    read_discovery_records, read_discovery_records_typed, record_discovery_internal,
    record_discovery_typed,
};
use serde::Serialize;
use serde_json::{Value, json};
use std::path::Path;

fn creature() -> CreatureJson {
    make_creature(
        vec![hidden("hidden-0", "TANH"), output("output-0", "IDENTITY")],
        vec![
            synapse("input-0", "hidden-0", 0.5),
            synapse("input-1", "output-0", -0.25),
            synapse("hidden-0", "output-0", 0.75),
        ],
    )
}

fn training_data() -> Vec<TrainingRecord> {
    [0.1_f32, -0.4, 0.8]
        .into_iter()
        .map(|x| TrainingRecord {
            input: vec![x, 1.0 - x],
            output: vec![x * 0.3],
            neuron_data: Some(vec![
                NeuronData {
                    neuron_uuid: "hidden-0".to_string(),
                    activation: x.tanh(),
                    value: Some(x),
                    errors: vec![x * 0.01],
                },
                NeuronData {
                    neuron_uuid: "output-0".to_string(),
                    activation: x * 0.2,
                    value: None,
                    errors: vec![x * 0.1],
                },
            ]),
        })
        .collect()
}

fn record_request(dir: &Path) -> RecordDiscoveryInput {
    RecordDiscoveryInput {
        creature: creature(),
        training_data: training_data(),
        temp_dir: dir.to_str().expect("UTF-8 path").to_string(),
        binary_file_path: None,
        record_indices: None,
        timeout_seconds: Some(60),
        task_descriptor: None,
    }
}

/// The request that [`record_request`] makes, as the TypeScript runner sends it.
fn record_request_json(dir: &Path) -> Value {
    let samples: Vec<Value> = training_data()
        .iter()
        .map(|sample| {
            let neurons: Vec<Value> = sample
                .neuron_data
                .iter()
                .flatten()
                .map(|n| {
                    json!({
                        "neuron_uuid": n.neuron_uuid,
                        "activation": n.activation,
                        "value": n.value,
                        "errors": n.errors,
                    })
                })
                .collect();
            json!({"input": sample.input, "output": sample.output, "neuron_data": neurons})
        })
        .collect();
    json!({
        "creature": creature(),
        "training_data": samples,
        "temp_dir": dir,
        "timeout_seconds": 60,
    })
}

fn rank_request(parquet_file: &str) -> RankFocusNeuronsInput {
    RankFocusNeuronsInput {
        parquet_file: parquet_file.to_string(),
        creature: creature(),
        max_results: None,
        cost_of_growth: Some(0.000_1),
        task_descriptor: None,
        analysis_deadline_ms: None,
        epochs_since_last_accepted_candidate: None,
        focus_selection_cursor: Some(7),
        focus_set_size: Some(2),
        max_analysis_memory_mb: Some(512),
    }
}

fn analyse_request(gpu_lifecycle_id: Option<u64>) -> AnalyzeParallelInput {
    let mut request: AnalyzeParallelInput = serde_json::from_value(json!({
        "parquetFile": "/nonexistent/typed_rust_calls.parquet",
        "creature": creature(),
        "focusNeurons": ["output-0"],
    }))
    .expect("a request");
    request.gpu_lifecycle_id = gpu_lifecycle_id;
    request
}

fn wire(answer: &impl Serialize) -> Value {
    // Through text, as a caller of the JSON calls gets it: `to_value` would
    // widen each `f32` instead.
    serde_json::from_str(&serde_json::to_string(answer).unwrap()).expect("a JSON answer")
}

fn parse(answer: anyhow::Result<String>) -> Value {
    serde_json::from_str(&answer.expect("an answer")).expect("a JSON answer")
}

/// One neuron's records in the file at `path`.
fn records_of(path: &str, neuron_uuid: &str) -> Value {
    let answer = wire(&read_discovery_records_typed(&ReadDiscoveryInput {
        parquet_file: path.to_string(),
        neuron_uuid: neuron_uuid.to_string(),
    }));
    assert_eq!(answer["success"], true, "{answer}");
    answer["records"].clone()
}

/// The path of a recorded file, which an answer names by its place in `dir`.
fn file_in(dir: &Path, name: &str) -> String {
    dir.join(name).to_str().expect("UTF-8 path").to_string()
}

/// Records the fixture without JSON and gives the path of the file.
fn recorded(dir: &Path) -> String {
    let answer = record_discovery_typed(record_request(dir));
    assert!(answer.success, "{answer:?}");
    file_in(dir, &answer.file.expect("the recorded file"))
}

#[test]
fn recording_without_json_writes_the_same_records() {
    let typed_dir = tempfile::tempdir().unwrap();
    let json_dir = tempfile::tempdir().unwrap();

    let typed_file = recorded(typed_dir.path());
    let answer = parse(record_discovery_internal(
        &record_request_json(json_dir.path()).to_string(),
    ));

    assert_eq!(answer["success"], true, "{answer}");
    let json_file = file_in(json_dir.path(), answer["file"].as_str().unwrap());
    for uuid in ["input-0", "input-1", "hidden-0", "output-0"] {
        let records = records_of(&typed_file, uuid);
        assert_eq!(records.as_array().unwrap().len(), 3, "{uuid}: {records}");
        assert_eq!(records, records_of(&json_file, uuid), "{uuid}");
    }
}

#[test]
fn an_empty_recording_answers_as_its_json_twin_does() {
    let typed_dir = tempfile::tempdir().unwrap();
    let json_dir = tempfile::tempdir().unwrap();
    let mut request = record_request(typed_dir.path());
    request.training_data.clear();
    let mut body = record_request_json(json_dir.path());
    body["training_data"] = json!([]);

    let typed = wire(&record_discovery_typed(request));
    let from_json = parse(record_discovery_internal(&body.to_string()));

    for field in ["success", "schemaVersion", "error", "errorKind"] {
        assert_eq!(typed[field], from_json[field], "{field}: {typed}");
    }
}

#[test]
fn merging_without_json_keeps_every_chunk() {
    let first = tempfile::tempdir().unwrap();
    let second = tempfile::tempdir().unwrap();
    let chunks = vec![recorded(first.path()), recorded(second.path())];
    let merged = first.path().join("merged.parquet");
    let twin = first.path().join("twin.parquet");

    let typed = wire(&merge_discovery_parquet_typed(MergeParquetInput {
        output_file: merged.to_str().unwrap().to_string(),
        input_files: chunks.clone(),
    }));
    let from_json = parse(merge_discovery_parquet_internal(
        &json!({"outputFile": twin, "inputFiles": chunks}).to_string(),
    ));

    assert_eq!(typed["success"], true, "{typed}");
    assert_eq!(typed["outputFile"], json!(merged));
    assert_eq!(from_json["success"], true, "{from_json}");
    for uuid in ["input-1", "output-0"] {
        let records = records_of(merged.to_str().unwrap(), uuid);
        assert_eq!(records.as_array().unwrap().len(), 6, "{uuid}: {records}");
        assert_eq!(records, records_of(twin.to_str().unwrap(), uuid), "{uuid}");
    }
}

#[test]
fn a_merge_that_fails_answers_as_its_json_twin_does() {
    for input_files in [vec![], vec!["/nonexistent/chunk.parquet".to_string()]] {
        let dir = tempfile::tempdir().unwrap();
        let merged = dir.path().join("merged.parquet");
        let from_json = parse(merge_discovery_parquet_internal(
            &json!({"outputFile": merged, "inputFiles": input_files}).to_string(),
        ));
        let typed = wire(&merge_discovery_parquet_typed(MergeParquetInput {
            output_file: merged.to_str().unwrap().to_string(),
            input_files,
        }));

        assert_eq!(typed["success"], false, "{typed}");
        assert!(typed["errorKind"].is_string(), "{typed}");
        assert_eq!(typed, from_json);
    }
}

#[test]
fn reading_a_file_that_is_not_there_answers_as_its_json_twin_does() {
    let typed = wire(&read_discovery_records_typed(&ReadDiscoveryInput {
        parquet_file: "/nonexistent/records.parquet".to_string(),
        neuron_uuid: "output-0".to_string(),
    }));
    let from_json = parse(read_discovery_records(
        &json!({"parquet_file": "/nonexistent/records.parquet", "neuron_uuid": "output-0"})
            .to_string(),
    ));

    assert_eq!(typed["success"], false, "{typed}");
    assert_eq!(typed, from_json);
}

#[test]
fn ranking_without_json_chooses_the_same_neurons() {
    let dir = tempfile::tempdir().unwrap();
    let file = recorded(dir.path());

    let mut typed = wire(&rank_focus_neurons_typed(rank_request(&file)));
    let mut from_json = parse(rank_focus_neurons_internal(
        &json!({
            "parquetFile": file,
            "creature": creature(),
            "costOfGrowth": 0.000_1,
            "focusSelectionCursor": 7,
            "focusSetSize": 2,
            "maxAnalysisMemoryMb": 512,
        })
        .to_string(),
    ));

    assert_eq!(typed["success"], true, "{typed}");
    assert_eq!(typed["budgetMb"], 512);
    assert!(!typed["neurons"].as_array().unwrap().is_empty(), "{typed}");
    for answer in [&mut typed, &mut from_json] {
        answer.as_object_mut().unwrap().remove("durationMs");
    }
    assert_eq!(typed, from_json);
}

#[test]
fn a_lifecycle_that_is_closed_answers_as_its_json_twin_does() {
    // No lifecycle has this id, so the answer needs no GPU to be the same.
    let closed = u64::MAX;
    let mut body = serde_json::to_value(analyse_request(None)).unwrap();
    body["gpuLifecycleId"] = json!(closed);

    let typed = wire(&analyze_parallel_typed(analyse_request(Some(closed))));

    assert_eq!(typed["success"], false, "{typed}");
    assert_eq!(typed["errorKind"], "gpu_lifecycle_closed", "{typed}");
    assert_eq!(typed, parse(analyze_parallel_internal(&body.to_string())));
}

/// Spoils a request in one way, and names what the refusal must say.
type Spoil<T> = (&'static str, fn(&mut T));

fn assert_refused(answer: &Value, expected: &str) {
    assert_eq!(answer["success"], false, "{expected}: {answer}");
    // A read answers in snake case, every other call in camel case.
    let kind = answer.get("errorKind").or(answer.get("error_kind"));
    assert_eq!(
        kind,
        Some(&json!("data_validation")),
        "{expected}: {answer}"
    );
    let error = answer["error"].as_str().expect("an error");
    assert!(error.contains(expected), "{expected}: {error}");
}

const SPOILT_CREATURES: [Spoil<CreatureJson>; 9] = [
    ("neuron ID \"12\"", |c| c.neurons[0].uuid = "12".into()),
    ("synapse UUID \"3\"", |c| {
        c.synapses[0].from_uuid = "3".into();
    }),
    ("synapse UUID \"4\"", |c| c.synapses[0].to_uuid = "4".into()),
    ("got NaN (Issue #2132)", |c| c.synapses[1].weight = f32::NAN),
    ("got inf (Issue #2132)", |c| {
        c.synapses[1].weight = f32::INFINITY;
    }),
    ("bias", |c| c.neurons[0].bias = f32::NAN),
    ("input", |c| c.input = 0),
    ("output", |c| c.output = 0),
    ("hidden-0", |c| {
        c.synapses.push(synapse("output-0", "hidden-0", 0.1));
    }),
];

#[test]
fn a_creature_that_breaks_a_rule_is_refused_by_every_call() {
    let dir = tempfile::tempdir().unwrap();
    for (expected, spoil) in SPOILT_CREATURES {
        let mut record = record_request(dir.path());
        spoil(&mut record.creature);
        assert_refused(&wire(&record_discovery_typed(record)), expected);

        let mut rank = rank_request("/nonexistent/records.parquet");
        spoil(&mut rank.creature);
        let ranked = wire(&rank_focus_neurons_typed(rank));
        assert_refused(&ranked, expected);
        assert_eq!(ranked["budgetMb"], 512, "{ranked}");

        let mut analyse = analyse_request(None);
        spoil(&mut analyse.creature);
        assert_refused(&wire(&analyze_parallel_typed(analyse)), expected);
    }
}

#[test]
fn a_recording_with_a_number_that_is_not_finite_is_refused() {
    fn neuron(record: &mut TrainingRecord) -> &mut NeuronData {
        &mut record.neuron_data.as_mut().unwrap()[0]
    }
    let spoilt: [Spoil<TrainingRecord>; 6] = [
        ("input", |r| r.input[1] = f32::INFINITY),
        ("output", |r| r.output[0] = f32::NAN),
        ("activation", |r| neuron(r).activation = f32::NAN),
        ("value", |r| neuron(r).value = Some(f32::NEG_INFINITY)),
        ("errors", |r| neuron(r).errors = vec![0.1, f32::NAN]),
        ("neuron ID \"7\"", |r| neuron(r).neuron_uuid = "7".into()),
    ];
    for (expected, spoil) in spoilt {
        let dir = tempfile::tempdir().unwrap();
        let mut request = record_request(dir.path());
        spoil(&mut request.training_data[2]);

        assert_refused(&wire(&record_discovery_typed(request)), expected);
        assert_eq!(
            std::fs::read_dir(dir.path()).unwrap().count(),
            0,
            "{expected}: nothing may be recorded"
        );
    }
}

#[test]
fn a_setting_that_breaks_a_rule_is_refused() {
    let mut rank = rank_request("/nonexistent/records.parquet");
    rank.cost_of_growth = Some(f32::NAN);
    assert_refused(&wire(&rank_focus_neurons_typed(rank)), "costOfGrowth");

    let mut analyse = analyse_request(None);
    analyse.temperature = f32::INFINITY;
    assert_refused(&wire(&analyze_parallel_typed(analyse)), "temperature");

    let mut analyse = analyse_request(None);
    analyse.module_outcome_tracker = Some(
        serde_json::from_value(json!({"modules": {
            "saturation detection": {"attempts": 1, "successes": 2, "candidatesProduced": 3},
        }}))
        .unwrap(),
    );
    assert_refused(
        &wire(&analyze_parallel_typed(analyse)),
        "saturation detection",
    );

    let numeric = ReadDiscoveryInput {
        parquet_file: "/nonexistent/records.parquet".to_string(),
        neuron_uuid: "42".to_string(),
    };
    assert_refused(
        &wire(&read_discovery_records_typed(&numeric)),
        "neuron ID \"42\"",
    );
}

#[test]
fn a_worker_program_that_is_not_there_is_named_before_any_work() {
    for path in ["neat_ai_discovery", "/nonexistent/neat_ai_discovery"] {
        let refused = open_gpu_process_lifecycle_internal(Path::new(path)).unwrap_err();
        let message = refused.to_string();
        assert!(message.contains(path), "{message}");
        assert!(message.contains("absolute path"), "{message}");
    }
}

/// A lifecycle that owns a worker process, driven with a stand-in program.
#[cfg(unix)]
mod worker_process {
    use super::*;
    use neat_ai_discovery::AnalyzeParallelOutput;
    use neat_ai_discovery::analysis::target_failure_tracker::TargetFailureTracker;
    use neat_ai_discovery::teardown_gpu_lifecycle_internal;
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;

    /// Keeps the request frame it is sent beside itself, then gives the answer
    /// that lies there.
    const STAND_IN: &str = "#!/bin/sh\n\
        length=$(dd bs=8 count=1 2>/dev/null | od -An -tu8 | tr -d ' ')\n\
        head -c \"$length\" > \"$0.request\"\n\
        cat \"$0.answer\"\n";

    struct Worker {
        _dir: tempfile::TempDir,
        program: PathBuf,
        lifecycle: u64,
    }

    impl Worker {
        fn answering(answer: &str) -> Self {
            let dir = tempfile::tempdir().unwrap();
            let program = dir.path().join("worker");
            std::fs::write(&program, STAND_IN).unwrap();
            std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o700)).unwrap();
            let frame = serde_json::to_string(&(answer, TargetFailureTracker::new())).unwrap();
            std::fs::write(program.with_extension("answer"), frame).unwrap();
            let lifecycle = open_gpu_process_lifecycle_internal(&program).unwrap();
            Self {
                _dir: dir,
                program,
                lifecycle,
            }
        }

        /// The JSON request that the program was sent.
        fn request(&self) -> Value {
            let frame = std::fs::read(self.program.with_extension("request")).unwrap();
            let (request, _): (String, Value) = serde_json::from_slice(&frame).unwrap();
            serde_json::from_str(&request).unwrap()
        }
    }

    impl Drop for Worker {
        fn drop(&mut self) {
            let _ = teardown_gpu_lifecycle_internal(self.lifecycle, 5_000);
        }
    }

    /// Every field that an analysis request can carry.
    fn full_request() -> Value {
        json!({
            "parquetFile": "/recordings/discovery_data.parquet",
            "creature": creature(),
            "focusNeurons": ["hidden-0", "output-0"],
            "maxSynapseCandidates": 12,
            "maxNeuronCandidates": 5,
            "analysisDeadlineMs": 1_700_000_000_000_u64,
            "includeSynapseAnalysis": true,
            "includeNeuronAnalysis": false,
            "randomSeed": 42,
            "previousNeuronFingerprints": {"hidden-0": {"hash": 99}},
            "moduleOutcomeTracker": {"modules": {"saturation detection": {
                "attempts": 3, "successes": 2, "candidatesProduced": 4, "softFailures": 0.5,
            }}},
            "temperature": 1.5,
            "maxAnalysisMemoryMb": 2048,
            "maxDiscoveryWallClockMinutes": 30,
            "failureCache": [{
                "changeType": "add-neurons",
                "expectedErrorReduction": 0.25,
                "actualErrorReduction": -0.125,
                "targetSquash": "TANH",
                "variantKey": "variant",
                "targetUuid": "output-0",
                "improvedCount": 3,
                "totalCount": 8,
                "ageEpochs": 2,
            }],
            "discoveryOutcomeLog": {
                "outcomes": [true, false], "environmentallyDisabledPasses": 1,
            },
            "costName": "MSE",
            "taskDescriptor": {
                "targetTopology": "Independent",
                "targetRange": "Unbounded",
                "outputSquashFamily": "Unbounded",
                "numOutputs": 1,
            },
        })
    }

    #[test]
    fn the_worker_is_sent_the_whole_request_without_the_callers_lifecycle() {
        let worker = Worker::answering(&wire(&full_answer()).to_string());
        let mut request: AnalyzeParallelInput = serde_json::from_value(full_request()).unwrap();
        request.gpu_lifecycle_id = Some(worker.lifecycle);
        // Any spelling is admitted, and the worker sees the one it knows.
        request.creature.neurons[0].squash = "tanh".to_string();

        let answer = analyze_parallel_typed(request);

        assert!(answer.success, "{answer:?}");
        let mut sent = worker.request();
        let sent = sent.as_object_mut().unwrap();
        assert_eq!(sent.remove("gpuLifecycleId"), Some(Value::Null));
        assert_eq!(Value::Object(sent.clone()), full_request());
    }

    #[test]
    fn the_workers_answer_comes_back_whole() {
        let expected = wire(&full_answer());
        let worker = Worker::answering(&expected.to_string());

        let answer = analyze_parallel_typed(analyse_request(Some(worker.lifecycle)));

        assert_eq!(wire(&answer), expected);
    }

    #[test]
    fn a_worker_that_answers_with_something_else_is_an_error() {
        let worker = Worker::answering(r#"{"unexpected": true}"#);

        let answer = wire(&analyze_parallel_typed(analyse_request(Some(
            worker.lifecycle,
        ))));

        assert_eq!(answer["success"], false, "{answer}");
        let error = answer["error"].as_str().unwrap();
        assert!(error.contains("GPU worker"), "{error}");
        assert!(error.contains("missing field"), "{error}");
    }

    /// An answer with every field set. A field added to an answer fails to
    /// compile here until it is given a value.
    fn full_answer() -> AnalyzeParallelOutput {
        use neat_ai_discovery::analysis::EnvironmentalDisableReason;
        use neat_ai_discovery::analysis::candidate_clustering::CandidateClusterJson;
        use neat_ai_discovery::analysis::creature_drought_alarm::{
            CreatureDroughtAlarm, DroughtClassification,
        };
        use neat_ai_discovery::analysis::discovery_mode::DiscoveryMode;
        use neat_ai_discovery::analysis::drought_diagnostic::DroughtDiagnostic;
        use neat_ai_discovery::analysis::insufficient_recording::InsufficientRecordingDiagnostic;
        use neat_ai_discovery::analysis::module_weights::{
            DiscoveryModuleStatsJson, ModuleOutcomeTracker,
        };
        use neat_ai_discovery::analysis::neuron_fingerprint::compute_neuron_fingerprints;
        use neat_ai_discovery::analysis::shared::GpuDeviceType;
        use neat_ai_discovery::{
            AcceptanceRateJson, AnalysisTimingJson, CalibrationMissEntryJson, CandidateNeuronJson,
            CandidateSynapseJson, ConstantNeuronBiasFoldJson, CoordinatedStructuralCandidateJson,
            CoordinatedStructuralOpJson, CpuTimingBreakdownJson, DiscoveryErrorKind,
            DiversityMetricJson, EnvironmentalGatesJson, FoldedBiasDeltaJson,
            GenerationSignalsJson, GpuAdapterInfoJson, GpuTimingBreakdownJson, McmcDiagnosticsJson,
            NeuronAnalysisMetadataJson, NeuronDiagnosticDetailJson, NeuronDiagnosticJson,
            NeuronDiagnosticReasonJson, NeuronStatsJson, ProposalQualityJson,
            RemoveNeuronCompensationJson, SCHEMA_VERSION, ShaderTimingJson,
            SynapseAnalysisMetadataJson, SynapseDiagnosticDetailJson, SynapseDiagnosticJson,
            SynapseDiagnosticReasonJson, SynapseWeightUpdateCandidateJson, ZeroCandidateSummary,
        };
        use std::collections::HashMap;

        let text = |s: &str| s.to_string();
        let stats = NeuronStatsJson {
            mean_error: 0.1,
            error_variance: 0.2,
            mean_activation: 0.3,
            activation_variance: 0.4,
            error_spike_count: 5,
            activation_spike_count: 6,
            activation_min: -0.7,
            activation_max: 0.8,
        };
        let candidate = CandidateSynapseJson {
            from_neuron_uuid: text("input-0"),
            to_neuron_uuid: text("output-0"),
            from_neuron_index: Some(0),
            to_neuron_index: Some(3),
            weight: 0.1,
            target_neuron_impact: 1.0,
            expected_creature_error_reduction: 0.01,
            expected_creature_score_gain: 0.02,
            improved_count: 8,
            total_count: 10,
            // Internal to the analysis: no JSON carries it.
            improvement_magnitude_ratio: None,
            target_neuron_stats: Some(stats),
            prediction_confidence: 0.8,
            expected_score_gain_confidence_interval: [0.01, 0.03],
            comment: Some(text("a note")),
            variant_key: Some(text("variant")),
        };
        let rate = || AcceptanceRateJson {
            proposed: 4,
            accepted: 1,
            rate: 0.25,
        };
        let timing = || AnalysisTimingJson {
            total_analysis_ms: 12.5,
            gpu: GpuTimingBreakdownJson {
                shader_execution_ms: 8.25,
                buffer_transfer_ms: 1.5,
                shader_timings: HashMap::from([(
                    text("correlation"),
                    ShaderTimingJson {
                        calls: 2,
                        total_ms: 8.0,
                        avg_ms: 4.0,
                    },
                )]),
            },
            cpu: CpuTimingBreakdownJson {
                sample_building_ms: 2.0,
                result_processing_ms: 0.75,
            },
        };
        let adapter = || GpuAdapterInfoJson {
            name: text("adapter"),
            device_type: GpuDeviceType::Integrated,
            unified_memory: true,
            zero_copy_enabled: false,
        };
        let drought = || DroughtDiagnostic {
            consecutive_failures: 9,
            rolling_success_rate: 0.05,
            discovery_mode: DiscoveryMode::Conservative,
            target_cooldown_active_count: 1,
            target_cooldown_skipped: 2,
            dominant_rejection_reason: Some(text("below_threshold")),
            dominant_rejection_count: 3,
            total_candidates_considered: 4,
            total_candidates_rejected: 4,
        };
        let alarm = || CreatureDroughtAlarm {
            creature_uuid: text("creature"),
            epochs_since_last_accepted: 11,
            genuinely_empty_passes: 7,
            environmentally_disabled_passes: 4,
            classification: DroughtClassification::Environmental,
        };
        let short_recording = || InsufficientRecordingDiagnostic {
            focus_neurons_total: 4,
            focus_neurons_with_zero_rows: 3,
            focus_neuron_records_total: 2,
            records_processed: 1,
            threshold_fraction: 0.5,
        };
        let rejections = || HashMap::from([(text("below_threshold"), 3)]);
        let corrections = || HashMap::from([(text("add-neurons"), 0.75)]);
        let mut tracker = ModuleOutcomeTracker::new();
        tracker.record("saturation detection", true);

        AnalyzeParallelOutput {
            success: true,
            schema_version: SCHEMA_VERSION.to_string(),
            helpful_synapses: Some(vec![candidate.clone()]),
            harmful_synapses: Some(vec![CandidateSynapseJson {
                from_neuron_index: None,
                to_neuron_index: None,
                target_neuron_stats: None,
                comment: None,
                variant_key: None,
                ..candidate
            }]),
            synapse_diagnostics: Some(vec![SynapseDiagnosticJson {
                target_neuron_uuid: text("output-0"),
                reason: SynapseDiagnosticReasonJson::ZeroImprovement,
                evaluated_candidates: 3,
                candidates_with_samples: 2,
                target_record_count: 100,
                detail: Some(SynapseDiagnosticDetailJson {
                    source_neuron_uuid: Some(text("input-1")),
                    sample_count: Some(100),
                    source_record_count: Some(99),
                    improved_count: Some(1),
                    worsened_count: Some(2),
                    expected_creature_error_reduction: Some(-0.01),
                    threshold: Some(0.001),
                    suggested_weight: Some(0.3),
                }),
            }]),
            synapse_gpu_used: Some(true),
            synapse_metadata: Some(SynapseAnalysisMetadataJson {
                target_value_available: true,
                saturation_aware_simulation_used: true,
                candidates_found: 6,
                candidates_returned: 5,
                timed_out: true,
                completed_focus_neurons: 1,
                total_focus_neurons: 2,
                starved: true,
                input_index_min_seen_with_records: Some(0),
                input_index_max_seen_with_records: Some(1),
                timing: Some(timing()),
                gpu_info: Some(adapter()),
                discovery_module_stats: vec![DiscoveryModuleStatsJson {
                    module_name: text("saturation detection"),
                    candidates_produced: 4,
                    attempts: 3,
                    successes: 2,
                    success_rate: 0.6,
                    soft_failures: 0.5,
                    gated: true,
                    skipped: Some(text("no focus neurons")),
                }],
                mcmc_diagnostics: Some(McmcDiagnosticsJson {
                    synapse_acceptance: rate(),
                    neuron_acceptance: rate(),
                    coordinated_acceptance: rate(),
                    total_proposed: 12,
                    total_accepted: 3,
                    overall_acceptance_rate: 0.25,
                    proposal_quality: Some(ProposalQualityJson {
                        count: 3,
                        min: 0.1,
                        max: 0.9,
                        mean: 0.5,
                        median: 0.4,
                    }),
                    diversity: Some(DiversityMetricJson {
                        evaluated_unique_sources: 4,
                        evaluated_unique_targets: 3,
                        accepted_unique_sources: 2,
                        accepted_unique_targets: 1,
                    }),
                    calibration_miss_count: 1,
                    calibration_misses: Some(vec![CalibrationMissEntryJson {
                        change_type: text("add-synapses"),
                        target_squash: Some(text("TANH")),
                        variant_key: Some(text("variant")),
                        expected: 0.1,
                        actual: 0.01,
                        ratio: 0.1,
                    }]),
                }),
                rejection_breakdown: rejections(),
                top_level_summary: Some(text("summary")),
                calibration_corrections: corrections(),
                discovery_mode: DiscoveryMode::Normal,
                rolling_success_rate: 0.7,
                failure_cache_suppressed_count: 1,
                novelty_escalation_active: true,
                drought_diagnostic: Some(drought()),
                creature_drought_alarm: Some(alarm()),
                insufficient_recording: Some(short_recording()),
            }),
            helpful_neurons: Some(vec![CandidateNeuronJson {
                source_neuron_uuid: text("input-0"),
                target_neuron_uuid: text("output-0"),
                source_neuron_index: Some(0),
                target_neuron_index: Some(3),
                incoming_weight: 0.6,
                outgoing_weight: -0.4,
                squash: text("RELU"),
                bias: 0.05,
                comment: Some(text("a note")),
                target_neuron_impact: 1.0,
                expected_creature_error_reduction: 0.02,
                expected_creature_score_gain: 0.01,
                improved_count: 7,
                total_count: 10,
                improvement_magnitude_ratio: None,
                target_neuron_stats: Some(stats),
                prediction_confidence: 0.9,
                expected_score_gain_confidence_interval: [0.0, 0.02],
                target_saturation_factor: Some(0.3),
                variant_key: Some(text("variant")),
            }]),
            synapse_weight_updates: Some(vec![SynapseWeightUpdateCandidateJson {
                from_neuron_uuid: text("hidden-0"),
                to_neuron_uuid: text("output-0"),
                from_neuron_index: Some(2),
                to_neuron_index: Some(3),
                old_weight: 0.75,
                new_weight: 0.5,
                delta_weight: -0.25,
                target_neuron_impact: 1.0,
                expected_creature_error_reduction: 0.03,
                expected_creature_score_gain: 0.04,
                improved_count: 9,
                total_count: 10,
                target_neuron_stats: Some(stats),
            }]),
            coordinated_structural_candidates: Some(vec![CoordinatedStructuralCandidateJson {
                operations: vec![
                    CoordinatedStructuralOpJson::RemoveSynapse {
                        from_neuron_uuid: text("input-1"),
                        to_neuron_uuid: text("output-0"),
                    },
                    CoordinatedStructuralOpJson::AddSynapse {
                        from_neuron_uuid: text("input-1"),
                        to_neuron_uuid: text("new"),
                        weight: 0.2,
                    },
                    CoordinatedStructuralOpJson::AddNeuron {
                        neuron_uuid: text("new"),
                        neuron_type: text("hidden"),
                        squash: text("GELU"),
                        bias: 0.1,
                        insert_before_neuron_uuid: Some(text("output-0")),
                    },
                    CoordinatedStructuralOpJson::RemoveNeuron {
                        neuron_uuid: text("hidden-0"),
                    },
                    CoordinatedStructuralOpJson::ChangeSquash {
                        neuron_uuid: text("output-0"),
                        squash: text("TANH"),
                    },
                    CoordinatedStructuralOpJson::SetBias {
                        neuron_uuid: text("output-0"),
                        bias: -0.1,
                    },
                    CoordinatedStructuralOpJson::SetWeight {
                        from_neuron_uuid: text("input-0"),
                        to_neuron_uuid: text("output-0"),
                        weight: 0.3,
                    },
                ],
                expected_creature_score_gain: 0.05,
                comment: Some(text("a note")),
                remove_neuron_compensation: Some(RemoveNeuronCompensationJson {
                    target_neuron_uuid: text("output-0"),
                    survivor_neuron_uuid: text("input-0"),
                    delta_weight: 0.1,
                    sample_count: 50,
                    candidate_variance: 0.2,
                    survivor_variance: 0.3,
                    covariance: 0.15,
                    correlation: 0.6,
                    bias_only_residual_variance: 0.12,
                    redistributed_residual_variance: 0.08,
                    variance_recovered: 0.04,
                    fully_compensable: true,
                }),
                constant_neuron_bias_fold: Some(ConstantNeuronBiasFoldJson {
                    constant_activation: 0.5,
                    activation_variance: 0.000_1,
                    max_residual: 0.002,
                    folded_targets: vec![FoldedBiasDeltaJson {
                        target_neuron_uuid: text("output-0"),
                        bias_delta: 0.375,
                    }],
                }),
            }]),
            candidate_clusters: Some(vec![CandidateClusterJson {
                representative_from_uuid: text("input-0"),
                representative_to_uuid: text("output-0"),
                representative_improvement: 0.1,
                member_count: 2,
                member_from_uuids: vec![text("input-0"), text("input-1")],
                internal_correlation: 0.95,
            }]),
            neuron_diagnostics: Some(vec![NeuronDiagnosticJson {
                target_neuron_uuid: text("output-0"),
                reason: NeuronDiagnosticReasonJson::WeightDegenerate,
                evaluated_sources: 2,
                sources_with_samples: 1,
                target_record_count: 100,
                detail: Some(NeuronDiagnosticDetailJson {
                    source_neuron_uuid: Some(text("input-0")),
                    orientation: Some(text("positive")),
                    sample_count: Some(40),
                    improved_count: Some(20),
                    worsened_count: Some(10),
                    expected_creature_error_reduction: Some(0.001),
                    threshold: Some(0.01),
                    outgoing_weight: Some(0.0),
                }),
            }]),
            neuron_gpu_used: Some(false),
            neuron_metadata: Some(NeuronAnalysisMetadataJson {
                candidates_found: 2,
                candidates_returned: 1,
                timed_out: false,
                completed_focus_neurons: 2,
                total_focus_neurons: 2,
                starved: false,
                timing: Some(timing()),
                gpu_info: Some(adapter()),
                rejection_breakdown: rejections(),
                top_level_summary: Some(text("summary")),
                calibration_corrections: corrections(),
                discovery_mode: DiscoveryMode::Conservative,
                rolling_success_rate: 0.7,
                failure_cache_suppressed_count: 0,
                novelty_escalation_active: false,
                drought_diagnostic: Some(drought()),
                creature_drought_alarm: Some(alarm()),
                insufficient_recording: Some(short_recording()),
            }),
            neuron_fingerprints: Some(compute_neuron_fingerprints(&creature())),
            fingerprint_cache_hits: Some(1),
            fingerprint_cache_misses: Some(2),
            module_outcome_tracker: Some(tracker),
            memory_budget_exceeded: Some(true),
            cancelled: Some(true),
            memory_pressure_cancelled: Some(true),
            environmentally_disabled: Some(EnvironmentalDisableReason::MemoryGated),
            zero_candidate_summary: Some(ZeroCandidateSummary {
                dominant_rejection_reason: Some(text("below_threshold")),
                rejection_breakdown: rejections(),
                drought_diagnostic: Some(drought()),
                creature_drought_alarm: Some(alarm()),
                environmental_gates: EnvironmentalGatesJson {
                    memory_budget_exceeded: true,
                    memory_pressure_cancelled: false,
                    cancelled: false,
                    environmentally_disabled: Some(EnvironmentalDisableReason::GpuWedged),
                },
                starvation_class: text("candidateStarved"),
                generation_signals: GenerationSignalsJson {
                    accepted: 1,
                    gate_side_rejections: 2,
                    upstream_rejections: 3,
                    abundance_rejections: 4,
                    reaching_gate: 5,
                    proposals_formed: 6,
                },
            }),
            experiments: Some(serde_json::from_value(experiments()).unwrap()),
            error: Some(text("an error")),
            error_kind: Some(DiscoveryErrorKind::GpuTransient),
            retryable: Some(true),
        }
    }

    fn experiments() -> Value {
        let setting =
            |value: Value| json!({"requested": value, "effective": value, "source": "drawn"});
        let mut ranking = json!({
            "experiment": "module-ranking",
            "version": 1,
            "runId": "run",
            "seed": {"value": "42", "source": "explicit"},
            "mode": setting(json!("thompson")),
            "constraint": "a reason",
            "inputs": {"creatureId": "creature", "corpusId": "corpus"},
            "budget": {"maxSynapseCandidates": 12, "analysisDeadlineMs": null},
            "elapsedMs": 3,
            "status": "completed",
            "timedOut": false,
            "enabled": true,
            "contributed": true,
        });
        let mut fusion = ranking.clone();
        ranking["mixing"] = setting(json!(0.5));
        ranking["stages"] = json!({"generated": 5, "ranked": 4, "shortlisted": 3, "evaluated": 2});
        ranking["modules"] = json!({"saturation detection": {
            "attempts": 3, "successes": 2, "alpha": 3.0, "beta": 2.0, "posteriorMean": 0.5,
            "underexplored": true, "sample": 0.25, "generated": 5, "ranked": 4, "shortlisted": 3,
        }});
        ranking["cuts"] = json!([{
            "stage": "shortlist", "pool": 5, "kept": 3, "entered": ["a"], "displaced": ["b"],
        }]);
        ranking["shortlist"] = json!([{
            "candidateId": "a", "module": "saturation detection", "controlRank": 4,
            "entered": true, "expectedGain": 0.5,
        }]);
        for (field, value) in [
            ("scale", setting(json!(null))),
            ("redundancy", setting(json!(0.5))),
            ("eligibleInputs", json!(2)),
            ("conversionUs", json!(7)),
            ("attempts", json!(1)),
            ("evaluations", json!(1)),
            ("fused", json!(1)),
            ("exactOnly", json!(0)),
            (
                "pairs",
                json!([{
                    "inputs": ["input-0", "input-1"], "target": "output-0", "outcome": "fused",
                    "candidateId": "a", "trainingRows": 80, "heldOutRows": 20, "redundancy": 0.25,
                    "heldOut": {"control": 1.0, "fittedTanh": 0.5, "exact": 0.25, "portable": 0.5},
                    "approximationError": 0.125,
                }]),
            ),
            (
                "returned",
                json!([{"candidateId": "a", "fused": true, "expectedGain": 0.5}]),
            ),
        ] {
            fusion[field] = value;
        }
        json!({"moduleRanking": ranking, "evidenceFusion": fusion})
    }
}
