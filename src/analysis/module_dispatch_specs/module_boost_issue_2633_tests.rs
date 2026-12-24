//! Issue #2633 — a candidate is weighed by the history of the module that
//! dispatch ran, whatever its comment starts with.

use std::sync::Arc;

use super::*;
use crate::CoordinatedStructuralCandidateJson;
use crate::analysis::discovery_mode::{DiscoveryMode, ModeDecision};
use crate::analysis::experiments::RunContext;
use crate::config::{ModuleRankingMode, ModuleRankingOverrides};
use crate::types::DiscoverRecord;

const BIMODAL: &str = "bimodal neuron detection";

/// `h1` has two well-separated pre-activation modes.
fn creature() -> crate::CreatureJson {
    serde_json::from_value(serde_json::json!({
        "input": 1,
        "output": 1,
        "neurons": [
            {"uuid": "h1", "type": "hidden", "squash": "TANH", "bias": 0.0},
            {"uuid": "o1", "type": "output", "squash": "IDENTITY", "bias": 0.0},
        ],
        "synapses": [
            {"fromUUID": "input-0", "toUUID": "h1", "weight": 1.0},
            {"fromUUID": "h1", "toUUID": "o1", "weight": 0.5},
        ],
    }))
    .expect("a valid creature")
}

fn records(uuid: &str) -> Vec<DiscoverRecord> {
    (0..80_u8)
        .map(|i| {
            let mode = if i % 2 == 0 { -2.0 } else { 2.0 };
            let value = mode + 0.01 * f32::from(i % 10);
            DiscoverRecord::new(
                u32::from(i),
                uuid.to_string(),
                Some(value),
                value.tanh(),
                vec![0.2],
            )
        })
        .collect()
}

fn history(module: &str, successes: u32) -> ModuleOutcomeTracker {
    let mut tracker = ModuleOutcomeTracker::new();
    for attempt in 0..40 {
        tracker.record(module, attempt < successes);
    }
    tracker
}

/// Dispatch every module, merge and boost, as `analyze_all` does, and return the
/// bimodal module's candidate.
fn bimodal_candidate(mut tracker: ModuleOutcomeTracker) -> CoordinatedStructuralCandidateJson {
    let creature = Arc::new(creature());
    let hidden = Arc::new(vec![("h1".to_string(), "TANH".to_string(), 0.0)]);
    let cache = Arc::new(cache::RecordCache::with_loader(
        "test.parquet",
        Arc::new(|_file: &str, uuid: &str| Ok(records(uuid))),
    ));
    let decision = ModeDecision {
        mode: DiscoveryMode::Normal,
        module_escalation_active: false,
        trailing_failure_streak: 0,
        rolling_success_rate: 1.0,
    };
    let detected = prepare_and_detect_discovery_modules(
        &creature,
        &hidden,
        &cache,
        &tracker,
        None,
        CostFunctionHint::Unknown,
        TaskDescriptor::neutral(),
        &decision,
        &Arc::new(EvidenceFusionRun::control()),
    );

    let input = serde_json::from_value(serde_json::json!({
        "parquetFile": "test.parquet",
        "creature": &*creature,
        "focusNeurons": [],
        "randomSeed": 42,
        "moduleOutcomeTracker": &tracker,
    }))
    .expect("a valid input");
    let control = ModuleRankingOverrides {
        mode: Some(ModuleRankingMode::Mean),
        mixing: None,
    };
    let mut ranking = ModuleRankingRun::resolve(&RunContext::new(&input), &input, control);
    ranking.begin_ranking(&tracker);
    let mut syn = shared::AnalyzeSynapsesResult {
        helpful_synapses: Vec::new(),
        harmful_synapses: Vec::new(),
        synapse_weight_updates: Vec::new(),
        coordinated_structural_candidates: Vec::new(),
        candidate_clusters: Vec::new(),
        gpu_used: false,
        no_candidate_reasons: Vec::new(),
        metadata: shared::SynapseAnalysisMetadata::default(),
    };
    discovery_dispatch::merge_discovery_module_results_ranked(
        &mut syn,
        detected,
        None,
        false,
        &mut tracker,
        Some(&mut ranking),
    );
    module_weights::apply_module_boost_to_candidates(
        &mut syn.coordinated_structural_candidates,
        &tracker,
        ranking.proposers(),
    );
    syn.coordinated_structural_candidates
        .into_iter()
        .find(|c| {
            c.comment
                .as_deref()
                .is_some_and(|comment| comment.starts_with("Bimodal neuron h1: "))
        })
        .expect("the bimodal module proposes splitting h1")
}

#[test]
fn a_dispatched_module_is_boosted_when_its_comment_does_not_name_it() {
    let plain = bimodal_candidate(ModuleOutcomeTracker::new());
    for successes in [10, 30] {
        let tracker = history(BIMODAL, successes);
        let boost = tracker.module_boost(BIMODAL);
        assert!((boost - 1.0).abs() > 0.1, "{boost}");

        let boosted = bimodal_candidate(tracker);
        let ratio =
            f64::from(boosted.expected_creature_score_gain / plain.expected_creature_score_gain);
        assert!((ratio - boost).abs() < 1e-5, "{ratio} {boost}");
        assert_eq!(boosted.comment, plain.comment);
    }
}

fn split(neuron_type: &str, gain: f32, comment: &str) -> CoordinatedStructuralCandidateJson {
    CoordinatedStructuralCandidateJson {
        operations: vec![crate::CoordinatedStructuralOpJson::AddNeuron {
            neuron_uuid: "h1-split".to_string(),
            neuron_type: neuron_type.to_string(),
            squash: "TANH".to_string(),
            bias: 0.0,
            insert_before_neuron_uuid: None,
        }],
        expected_creature_score_gain: gain,
        comment: Some(comment.to_string()),
        remove_neuron_compensation: None,
        constant_neuron_bias_fold: None,
    }
}

#[test]
fn the_ensemble_weighs_agreeing_candidates_by_their_proposers() {
    let trusted = split("trusted", 0.4, "Split h1: by mode");
    let other = split("other", 0.5, "Divide h1: by range");
    let mut proposers = CandidateProposers::default();
    proposers.note(BIMODAL, std::slice::from_ref(&trusted));
    proposers.note("restricted range detection", std::slice::from_ref(&other));

    let kept = |tracker| {
        let candidates = vec![trusted.clone(), other.clone()];
        ensemble_scoring::apply_ensemble_scoring(candidates, &tracker, &proposers).candidates
    };
    let kept_type = |candidates: &[CoordinatedStructuralCandidateJson]| {
        serde_json::to_value(&candidates[0].operations[0]).expect("serialises")["neuronType"]
            .clone()
    };
    assert_eq!(kept_type(&kept(ModuleOutcomeTracker::new())), "other");
    let weighted = kept(history(BIMODAL, 30));
    assert_eq!(kept_type(&weighted), "trusted");
    assert_eq!(
        weighted[0].comment.as_deref(),
        Some("Split h1: by mode | Ensemble (2 modules agree: Split h1, Divide h1)")
    );
}

#[test]
fn the_higher_gain_names_the_proposer_of_identical_operations() {
    let mut proposers = CandidateProposers::default();
    proposers.note("low", &[split("same", 0.2, "x: y")]);
    proposers.note("high", &[split("same", 0.3, "x: y")]);
    proposers.note("late", &[split("same", 0.3, "x: y")]);
    assert_eq!(proposers.module_of(&split("same", 0.9, "x: y")), "high");
    assert_eq!(proposers.module_of(&split("unnoted", 0.9, "x: y")), "x");
}
