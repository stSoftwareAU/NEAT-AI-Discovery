//! Issue #2630: replayed verified gain of the module-ranking arms.
//!
//! A closed loop of discovery runs. In each run every module proposes
//! candidates, the shipped merge cuts them to the limit, each survivor is
//! verified, and its verdict goes into the history the next run ranks with. The
//! verdict on every candidate is fixed before any arm sees it, and each arm gets
//! the same starting history, candidates, verdicts, seeds and limit.
//!
//! Arms:
//! - `mean`: the control.
//! - `thompson 0.25 / 0.5 / 1`: the treatment at each mixing strength.
//! - `mean at cuts`: an ablation, not a shipped setting. It gives the treatment
//!   a history so large that every sample equals the posterior mean, which
//!   separates "history now reaches the cuts" from "the weight is sampled".
//!
//! Scenarios: `modules differ` has a few good modules among many poor ones.
//! `modules equal` is the negative control: history carries no information, so
//! no arm should beat another. Each runs with the limit applied by gain and, as
//! NEAT-AI calls it, in turn.
//!
//! The corpus is synthetic and no model is trained, so there is no held-out
//! score to report. Verification dominates a real run, so gain per hour charges
//! [`SECONDS_PER_EVALUATION`] for each one plus the measured ranking time.
//!
//! Run with `cargo bench --bench issue_2630_module_ranking`. It prints a table
//! within a minute of starting. Nothing is asserted about the arms.

#![allow(clippy::cast_precision_loss)] // Counts to averages.

use neat_ai_discovery::analysis::discovery_dispatch::{
    DiscoveryDetectionResult, DiscoveryModuleDetectionEntry, DiscoveryModuleDetectionResults,
    merge_discovery_module_results_ranked,
};
use neat_ai_discovery::analysis::experiments::module_ranking::ModuleRankingRun;
use neat_ai_discovery::analysis::experiments::{RunContext, candidate_id};
use neat_ai_discovery::analysis::module_weights::{ModuleOutcomeTracker, ModuleStats};
use neat_ai_discovery::analysis::shared;
use neat_ai_discovery::config::{ModuleRankingMode, ModuleRankingOverrides};
use neat_ai_discovery::{
    AnalyzeAllInput, CoordinatedStructuralCandidateJson, CoordinatedStructuralOpJson,
};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use serde_json::json;
use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

const PAIRS: u64 = 60;
const RUNS_PER_PAIR: u64 = 40;
const MODULES: usize = 24;
const CANDIDATES_PER_MODULE: usize = 4;
const LIMIT: usize = 16;
const SECONDS_PER_EVALUATION: f64 = 1.0;
/// Verified attempts behind each module that starts with history. Half do.
const STARTING_ATTEMPTS: u32 = 30;
/// Multiplies the evidence until the posterior has no width left.
const NO_UNCERTAINTY: f64 = 1e7;

#[derive(Clone, Copy, PartialEq)]
enum Arm {
    Mean,
    Thompson(f64),
    MeanAtCuts,
}

const ARMS: [(&str, Arm); 5] = [
    ("mean", Arm::Mean),
    ("thompson 0.25", Arm::Thompson(0.25)),
    ("thompson 0.5", Arm::Thompson(0.5)),
    ("thompson 1", Arm::Thompson(1.0)),
    ("mean at cuts", Arm::MeanAtCuts),
];

impl Arm {
    fn settings(self) -> ModuleRankingOverrides {
        let (mode, mixing) = match self {
            Self::Mean => (ModuleRankingMode::Mean, 0.0),
            Self::Thompson(mixing) => (ModuleRankingMode::Thompson, mixing),
            Self::MeanAtCuts => (ModuleRankingMode::Thompson, 1.0),
        };
        ModuleRankingOverrides {
            mode: Some(mode),
            mixing: Some(mixing),
        }
    }

    /// The history the arm samples from.
    fn history(self, tracker: &ModuleOutcomeTracker) -> ModuleOutcomeTracker {
        if self != Self::MeanAtCuts {
            return tracker.clone();
        }
        let modules: HashMap<String, ModuleStats> = (0..MODULES)
            .map(|module| {
                let name = module_name(module);
                let (alpha, beta) = tracker.stats(&name).posterior();
                let successes = alpha / (alpha + beta) * NO_UNCERTAINTY;
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let stats = ModuleStats {
                    attempts: NO_UNCERTAINTY as u32,
                    successes: successes as u32,
                    ..ModuleStats::default()
                };
                (name, stats)
            })
            .collect();
        serde_json::from_value(json!({ "modules": modules })).expect("a tracker")
    }
}

#[derive(Default)]
struct Total {
    evaluations: usize,
    wins: usize,
    gain: f64,
    /// Gain from modules that began the pair with no history.
    fresh_gain: f64,
    zero_win_runs: usize,
    ranking: Duration,
}

impl Total {
    fn gain_per_hour(&self) -> f64 {
        let seconds = self.evaluations as f64 * SECONDS_PER_EVALUATION + self.ranking.as_secs_f64();
        self.gain / seconds * 3600.0
    }
}

fn module_name(module: usize) -> String {
    format!("module {module}")
}

/// The chance that a module's candidate survives verification.
fn success_rate(module: usize, modules_differ: bool) -> f64 {
    match module % 6 {
        _ if !modules_differ => 0.12,
        0 => 0.45,
        1 | 2 => 0.12,
        _ => 0.03,
    }
}

/// Only every other module starts with history, so good ones may be untested.
fn starts_with_history(module: usize) -> bool {
    (module / 6).is_multiple_of(2)
}

fn starting_history(rng: &mut StdRng, modules_differ: bool) -> ModuleOutcomeTracker {
    let mut tracker = ModuleOutcomeTracker::new();
    for module in (0..MODULES).filter(|m| starts_with_history(*m)) {
        for _ in 0..STARTING_ATTEMPTS {
            let improved = rng.random_bool(success_rate(module, modules_differ));
            tracker.record(&module_name(module), improved);
        }
    }
    tracker
}

/// The gain each candidate would show under verification, by candidate ID.
type Verdicts = HashMap<String, (usize, Option<f64>)>;

fn proposals(
    rng: &mut StdRng,
    modules_differ: bool,
) -> (Vec<Vec<CoordinatedStructuralCandidateJson>>, Verdicts) {
    let mut verdicts = Verdicts::new();
    let pools = (0..MODULES)
        .map(|module| {
            (0..CANDIDATES_PER_MODULE)
                .map(|index| {
                    // Kept below the quality-skip threshold of 0.01, which would
                    // otherwise end the merge before every module has had a turn.
                    let predicted = 10_f32.powf(rng.random_range(-3.5_f32..-2.05));
                    let candidate = CoordinatedStructuralCandidateJson {
                        operations: vec![CoordinatedStructuralOpJson::RemoveSynapse {
                            from_neuron_uuid: format!("{module}-{index}"),
                            to_neuron_uuid: format!("target-{module}-{index}"),
                        }],
                        expected_creature_score_gain: predicted,
                        comment: Some(format!("{}: replay", module_name(module))),
                        remove_neuron_compensation: None,
                        constant_neuron_bias_fold: None,
                    };
                    let measured = f64::from(predicted) * rng.random_range(0.2..1.0);
                    let improved = rng.random_bool(success_rate(module, modules_differ));
                    verdicts.insert(
                        candidate_id(&candidate),
                        (module, improved.then_some(measured)),
                    );
                    candidate
                })
                .collect()
        })
        .collect();
    (pools, verdicts)
}

fn detections(
    pools: &[Vec<CoordinatedStructuralCandidateJson>],
) -> DiscoveryModuleDetectionResults {
    let entries = pools
        .iter()
        .enumerate()
        .map(|(module, candidates)| DiscoveryModuleDetectionEntry {
            module_name: module_name(module),
            phase_name: "replay",
            max_candidates: 0,
            result: Some(DiscoveryDetectionResult {
                detected_count: candidates.len(),
                candidates: candidates.clone(),
            }),
            skip_reason: None,
        })
        .collect();
    DiscoveryModuleDetectionResults { entries }
}

fn empty_result() -> shared::AnalyzeSynapsesResult {
    shared::AnalyzeSynapsesResult {
        helpful_synapses: Vec::new(),
        harmful_synapses: Vec::new(),
        synapse_weight_updates: Vec::new(),
        coordinated_structural_candidates: Vec::new(),
        candidate_clusters: Vec::new(),
        gpu_used: false,
        no_candidate_reasons: Vec::new(),
        metadata: shared::SynapseAnalysisMetadata::default(),
    }
}

fn request(seed: u64, history: &ModuleOutcomeTracker) -> AnalyzeAllInput {
    serde_json::from_value(json!({
        "parquetFile": "",
        "creature": { "input": 1, "output": 1, "neurons": [], "synapses": [] },
        "focusNeurons": [],
        "maxSynapseCandidates": LIMIT,
        "randomSeed": seed,
        "moduleOutcomeTracker": history,
    }))
    .expect("a valid request")
}

fn replay(arm: Arm, pair: u64, modules_differ: bool, in_turn: bool) -> Total {
    let mut world = StdRng::seed_from_u64(0x2630_0000 + pair);
    let mut tracker = starting_history(&mut world, modules_differ);
    let mut total = Total::default();
    for run_index in 0..RUNS_PER_PAIR {
        let (pools, verdicts) = proposals(&mut world, modules_differ);
        let detected = detections(&pools);
        let history = arm.history(&tracker);
        let input = request(pair * RUNS_PER_PAIR + run_index, &history);
        let mut result = empty_result();
        // The merge records soft failures of its own, which must not leak from
        // the ablation's inflated history into the real one.
        let mut merge_tracker = tracker.clone();

        let started = Instant::now();
        let mut ranking =
            ModuleRankingRun::resolve(&RunContext::new(&input), &input, arm.settings());
        ranking.begin_ranking(&history);
        merge_discovery_module_results_ranked(
            &mut result,
            detected,
            Some(LIMIT),
            in_turn,
            &mut merge_tracker,
            Some(&mut ranking),
        );
        total.ranking += started.elapsed();
        tracker = merge_tracker;

        let survivors: HashSet<String> = result
            .coordinated_structural_candidates
            .iter()
            .map(candidate_id)
            .collect();
        assert_eq!(survivors.len(), LIMIT, "every arm spends the same budget");
        let mut wins = 0;
        for id in &survivors {
            let (module, gain) = verdicts[id];
            tracker.record(&module_name(module), gain.is_some());
            if let Some(gain) = gain {
                wins += 1;
                total.gain += gain;
                if !starts_with_history(module) {
                    total.fresh_gain += gain;
                }
            }
        }
        total.evaluations += survivors.len();
        total.wins += wins;
        total.zero_win_runs += usize::from(wins == 0);
    }
    total
}

/// The mean and the half-width of its 95% interval.
fn summarise(values: &[f64]) -> (f64, f64) {
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (count - 1.0);
    (mean, 1.96 * (variance / count).sqrt())
}

fn main() {
    println!(
        "{PAIRS} pairs of {RUNS_PER_PAIR} runs, {MODULES} modules x {CANDIDATES_PER_MODULE} \
         candidates, {LIMIT} evaluations per run"
    );
    for (scenario, modules_differ) in [("modules differ", true), ("modules equal", false)] {
        for (limit, in_turn) in [("by gain", false), ("in turn", true)] {
            println!("\n{scenario}, limit applied {limit}");
            println!(
                "{:<14} {:>9} {:>11} {:>18} {:>10} {:>9} {:>11} {:>12}",
                "arm",
                "wins",
                "gain/hour",
                "vs mean (95%)",
                "gain/eval",
                "fresh",
                "0-win runs",
                "ranking/run"
            );
            let mut control = Vec::new();
            for (name, arm) in ARMS {
                let totals: Vec<Total> = (0..PAIRS)
                    .map(|pair| replay(arm, pair, modules_differ, in_turn))
                    .collect();
                let per_hour: Vec<f64> = totals.iter().map(Total::gain_per_hour).collect();
                if arm == Arm::Mean {
                    control.clone_from(&per_hour);
                }
                let changes: Vec<f64> = per_hour
                    .iter()
                    .zip(&control)
                    .map(|(arm, control)| arm / control - 1.0)
                    .collect();
                let (change, interval) = summarise(&changes);
                let sum = |field: fn(&Total) -> f64| totals.iter().map(field).sum::<f64>();
                let gain = sum(|t| t.gain);
                let evaluations = sum(|t| t.evaluations as f64);
                let runs = (PAIRS * RUNS_PER_PAIR) as f64;
                println!(
                    "{name:<14} {:>9} {:>11.3} {:>+9.1}% ±{:>5.1}% {:>10.2e} {:>8.0}% {:>10.1}% {:>9.0} µs",
                    sum(|t| t.wins as f64),
                    summarise(&per_hour).0,
                    100.0 * change,
                    100.0 * interval,
                    gain / evaluations,
                    100.0 * sum(|t| t.fresh_gain) / gain,
                    100.0 * sum(|t| t.zero_win_runs as f64) / runs,
                    sum(|t| t.ranking.as_secs_f64()) / runs * 1e6,
                );
            }
        }
    }
}
