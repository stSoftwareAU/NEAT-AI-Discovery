//! Issue #2631: verified gain of evidence fusion against the TANH fan-in.
//!
//! Each run records two inputs and one output, lets the shipped detector find the
//! pair, converts it under each arm, and verifies the candidate on fresh rows
//! that no arm has seen. Verification runs the returned operations themselves.
//! Every arm gets the same rows, seed, pair and budget: one candidate, one
//! verification.
//!
//! Arms:
//! - `fan-in`: the control.
//! - `fusion 0.5 / 0.75 / 0.9`: the treatment at each evidence scale.
//! - `fusion strict`: scale 0.9 with the strictest redundancy threshold, 0.3.
//!
//! Scenarios:
//! - `rare certainty`: independent sources, mostly unsure and now and then nearly
//!   certain, whose log-odds add up. The case the formula is for.
//! - `even evidence`: the same, with log-odds spread evenly.
//! - `plain sum`: a negative control. The error is a TANH of a weighted sum.
//! - `repeated source`: the second input is a noisy copy of the first, and only
//!   the shared part drives the error. Adding both counts it twice.
//! - `noise`: a negative control. Neither input has anything to do with the
//!   error, so runs should end with no candidate.
//!
//! Gain is the share of the fresh rows' squared error that the candidate removes.
//! Verification dominates a real run, so gain per hour charges
//! [`SECONDS_PER_EVALUATION`] for each one plus the measured search time.
//!
//! Run with `cargo bench --bench issue_2631_evidence_fusion`. Nothing is asserted
//! about the arms.

#![allow(clippy::cast_precision_loss)] // Counts to averages.

use neat_ai_discovery::analysis::experiments::RunContext;
use neat_ai_discovery::analysis::experiments::evidence_fusion::{
    EmittedGraph, EvidenceFusionRun, PairOutcome,
};
use neat_ai_discovery::analysis::recommendation::fan_in::detect_fan_in_candidates;
use neat_ai_discovery::config::{EvidenceFusionOverrides, FanInMode};
use neat_ai_discovery::types::DiscoverRecord;
use neat_ai_discovery::{AnalyzeAllInput, CreatureJson};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use serde_json::json;
use std::time::Instant;

const RUNS: u64 = 300;
const RECORDED_ROWS: u32 = 500;
const FRESH_ROWS: u32 = 2_000;
const SECONDS_PER_EVALUATION: f64 = 1.0;
/// Noise added to every error, as a share of its largest value.
const ERROR_NOISE: f64 = 0.1;

/// `(name, scale, redundancy)`. No scale is the control.
const ARMS: [(&str, Option<f64>, f64); 5] = [
    ("fan-in", None, 0.8),
    ("fusion 0.5", Some(0.5), 0.8),
    ("fusion 0.75", Some(0.75), 0.8),
    ("fusion 0.9", Some(0.9), 0.8),
    ("fusion strict", Some(0.9), 0.3),
];

#[derive(Clone, Copy)]
enum Scenario {
    RareCertainty,
    EvenEvidence,
    PlainSum,
    RepeatedSource,
    Noise,
}

const SCENARIOS: [(&str, Scenario); 5] = [
    ("rare certainty", Scenario::RareCertainty),
    ("even evidence", Scenario::EvenEvidence),
    ("plain sum", Scenario::PlainSum),
    ("repeated source", Scenario::RepeatedSource),
    ("noise", Scenario::Noise),
];

type Observation = ([f32; 2], f32);

impl Scenario {
    #[allow(clippy::cast_possible_truncation)] // Values near 1.
    fn observe(self, rng: &mut StdRng) -> Observation {
        let mut uniform = || rng.random_range(-1.0_f64..1.0);
        let mut rare = || {
            let (certain, value) = (uniform() > 0.8, uniform());
            if certain {
                3.0 * value.signum()
            } else {
                0.4 * value
            }
        };
        let (inputs, error) = match self {
            Self::RareCertainty => {
                let (u, v) = (rare(), rare());
                ([u.tanh(), v.tanh()], (0.3 * (u + v)).tanh())
            }
            Self::EvenEvidence => {
                let (u, v) = (2.0 * uniform(), 2.0 * uniform());
                ([u.tanh(), v.tanh()], (0.3 * (u + v)).tanh())
            }
            Self::PlainSum => {
                let (a, b) = (uniform(), uniform());
                ([a, b], (0.8 * a + 0.8 * b).tanh())
            }
            Self::RepeatedSource => {
                let source = rare();
                let mut copy = || (source + 0.6 * uniform()).tanh();
                ([copy(), copy()], (0.3 * source).tanh())
            }
            Self::Noise => ([uniform(), uniform()], uniform()),
        };
        let error = 0.6 * (error + ERROR_NOISE * uniform());
        (inputs.map(|value| value as f32), error as f32)
    }
}

#[derive(Default)]
struct Total {
    detected: usize,
    evaluations: usize,
    fused: usize,
    exact_only: usize,
    wins: usize,
    /// Gain of every run, zero where nothing was returned or it did not help.
    gains: Vec<f64>,
    search_seconds: f64,
    conversion_seconds: f64,
}

impl Total {
    fn gain_per_hour(&self) -> f64 {
        let seconds = self.evaluations as f64 * SECONDS_PER_EVALUATION + self.search_seconds;
        self.gains.iter().sum::<f64>() / seconds.max(f64::MIN_POSITIVE) * 3600.0
    }
}

fn creature() -> CreatureJson {
    let neuron = |uuid: &str, kind: &str| json!({"uuid": uuid, "type": kind, "squash": "IDENTITY", "bias": 0.0});
    serde_json::from_value(json!({
        "input": 2,
        "output": 1,
        "neurons": [neuron("a", "input"), neuron("b", "input"), neuron("out", "output")],
        "synapses": [],
    }))
    .expect("a valid creature")
}

fn records(observations: &[Observation]) -> Vec<(String, Vec<DiscoverRecord>)> {
    let column = |uuid: &str, value: &dyn Fn(&Observation) -> (f32, Vec<f32>)| {
        let records = (0..)
            .zip(observations)
            .map(|(index, observation)| {
                let (activation, errors) = value(observation);
                DiscoverRecord::new(index, uuid.to_string(), None, activation, errors)
            })
            .collect();
        (uuid.to_string(), records)
    };
    vec![
        column("a", &|(inputs, _)| (inputs[0], vec![])),
        column("b", &|(inputs, _)| (inputs[1], vec![])),
        column("out", &|(_, error)| (0.0, vec![*error])),
    ]
}

fn overrides(scale: Option<f64>, redundancy: f64) -> EvidenceFusionOverrides {
    let mode = if scale.is_some() {
        FanInMode::EvidenceFusion
    } else {
        FanInMode::FanIn
    };
    EvidenceFusionOverrides {
        mode: Some(mode),
        scale,
        redundancy: Some(redundancy),
    }
}

/// Share of the rows' squared error that adding `graph` removes.
fn verified_gain(graph: &EmittedGraph, fresh: &[Observation]) -> f64 {
    let (mut before, mut after) = (0.0, 0.0);
    for (inputs, error) in fresh {
        let error = f64::from(*error);
        before += error * error;
        after += (error - graph.contribution(*inputs)).powi(2);
    }
    1.0 - after / before
}

fn run_once(total: &mut Total, scenario: Scenario, seed: u64, settings: EvidenceFusionOverrides) {
    let creature = creature();
    let mut world = StdRng::seed_from_u64(0x2631_0000 + seed);
    let mut observe = |rows: u32| -> Vec<Observation> {
        (0..rows).map(|_| scenario.observe(&mut world)).collect()
    };
    let (recorded, fresh) = (observe(RECORDED_ROWS), observe(FRESH_ROWS));
    let records = records(&recorded);
    let input: AnalyzeAllInput = serde_json::from_value(json!({
        "parquetFile": "",
        "creature": creature,
        "focusNeurons": [],
        "randomSeed": seed,
    }))
    .expect("a valid request");

    let started = Instant::now();
    let run = EvidenceFusionRun::resolve(&RunContext::new(&input), &input, settings);
    let detected = detect_fan_in_candidates(&creature, &records, &None);
    let detection = started.elapsed();
    let candidates = run.convert(&detected, &creature, &records, &None);
    let search = started.elapsed();
    total.search_seconds += search.as_secs_f64();
    total.conversion_seconds += (search - detection).as_secs_f64();

    let record = run.record();
    total.detected += detected.len();
    total.fused += record.fused;
    total.exact_only += record
        .pairs
        .iter()
        .filter(|pair| pair.outcome == PairOutcome::ExactOnly)
        .count();
    let mut gain = 0.0;
    for candidate in &candidates {
        let graph = EmittedGraph::compile(&candidate.operations, &["a", "b"], "out")
            .expect("supported operations");
        let verified = verified_gain(&graph, &fresh);
        total.evaluations += 1;
        // A candidate that does not help is rejected, so it costs only its time.
        if verified > 0.0 {
            total.wins += 1;
            gain += verified;
        }
    }
    total.gains.push(gain);
}

/// The mean and the half-width of its 95% interval.
fn summarise(values: &[f64]) -> (f64, f64) {
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (count - 1.0);
    (mean, 1.96 * (variance / count).sqrt())
}

/// Mean held-out shares of every form at scale 0.9, over the pairs scored.
fn print_forms(scenario: Scenario) {
    let mut shares = Vec::new();
    for seed in 0..RUNS {
        let creature = creature();
        let mut world = StdRng::seed_from_u64(0x2631_0000 + seed);
        let recorded: Vec<Observation> = (0..RECORDED_ROWS)
            .map(|_| scenario.observe(&mut world))
            .collect();
        let records = records(&recorded);
        let input: AnalyzeAllInput = serde_json::from_value(json!({
            "parquetFile": "", "creature": creature, "focusNeurons": [], "randomSeed": seed,
        }))
        .expect("a valid request");
        let run =
            EvidenceFusionRun::resolve(&RunContext::new(&input), &input, overrides(Some(0.9), 1.0));
        let detected = detect_fan_in_candidates(&creature, &records, &None);
        run.convert(&detected, &creature, &records, &None);
        for pair in run.record().pairs {
            if let (Some(held_out), Some(error)) = (pair.held_out, pair.approximation_error) {
                let portable = held_out.portable.expect("scored with its error");
                shares.push([
                    held_out.control,
                    held_out.fitted_tanh,
                    held_out.exact,
                    portable,
                    error,
                ]);
            }
        }
    }
    if shares.is_empty() {
        println!("held-out shares: no pair was scored");
        return;
    }
    let mean = |i: usize| 100.0 * shares.iter().map(|s| s[i]).sum::<f64>() / shares.len() as f64;
    println!(
        "held-out shares at scale 0.9: current {:.1}%, fitted TANH {:.1}%, exact {:.1}%, \
         returned form {:.1}% ({} pairs, mean worst approximation error {:.3})",
        mean(0),
        mean(1),
        mean(2),
        mean(3),
        shares.len(),
        mean(4) / 100.0,
    );
}

fn main() {
    println!(
        "{RUNS} paired runs per scenario, {RECORDED_ROWS} recorded rows, verified on \
         {FRESH_ROWS} fresh rows"
    );
    for (name, scenario) in SCENARIOS {
        println!("\n{name}");
        println!(
            "{:<14} {:>8} {:>8} {:>6} {:>6} {:>10} {:>10} {:>19} {:>10} {:>12}",
            "arm",
            "attempts",
            "fused",
            "exact",
            "wins",
            "gain/run",
            "gain/hour",
            "vs fan-in (95%)",
            "0-win runs",
            "convert/run"
        );
        let mut control = Vec::new();
        for (arm, scale, redundancy) in ARMS {
            let mut total = Total::default();
            for seed in 0..RUNS {
                run_once(&mut total, scenario, seed, overrides(scale, redundancy));
            }
            if scale.is_none() {
                control.clone_from(&total.gains);
            }
            let changes: Vec<f64> = total
                .gains
                .iter()
                .zip(&control)
                .map(|(arm, control)| arm - control)
                .collect();
            let (change, interval) = summarise(&changes);
            let zero_wins = total.gains.iter().filter(|gain| **gain <= 0.0).count();
            println!(
                "{arm:<14} {:>8} {:>8} {:>6} {:>6} {:>9.1}% {:>10.0} {:>+9.2} ±{:>4.2} pts {:>9.1}% {:>9.0} µs",
                total.detected,
                total.fused,
                total.exact_only,
                total.wins,
                100.0 * summarise(&total.gains).0,
                total.gain_per_hour(),
                100.0 * change,
                100.0 * interval,
                100.0 * zero_wins as f64 / RUNS as f64,
                total.conversion_seconds / RUNS as f64 * 1e6,
            );
        }
        print_forms(scenario);
    }
}
