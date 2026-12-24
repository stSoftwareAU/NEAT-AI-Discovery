//! Evidence fusion as an alternative to the TANH fan-in (Issue #2631).
//!
//! ## The two arms
//!
//! [`fan_in`] finds pairs of inputs that jointly predict a target's error. The
//! **control** turns each pair into one TANH neuron, as before. The
//! **treatment** also fits an evidence-fusion neuron to the same pair, and
//! returns that one instead when it does better on rows it was not fitted to.
//! Either way a detected pair becomes at most one candidate, so both arms have
//! the same candidate budget.
//!
//! ## The formula
//!
//! With signed evidence `x` in `(-1, 1)`, read as `x = 2p - 1` for a probability
//! `p`, `atanh(x)` is half the log-odds of `p`. Independent sources add in
//! log-odds, so the fused evidence is
//!
//! ```text
//! y = tanh(b + w_a * atanh(x_a) + w_b * atanh(x_b))
//! ```
//!
//! That is Bayes' rule only when each source is calibrated, the sources are
//! independent given the answer, both weights are 1 and `b` is
//! `(1 - sources) * atanh(prior)`, with the prior signed like `x`. The fit here
//! chooses other weights, and recorded activations are not calibrated
//! probabilities, so what it builds is a **heuristic** with that shape and not a
//! posterior. Correlated sources would count the same evidence twice, so pairs
//! above the redundancy threshold keep the control's candidate.
//!
//! When `x` is itself `tanh(u)`, `atanh` only recovers `u`, and the formula is
//! an ordinary TANH fan-in on `u`. It can help only where the recorded inputs
//! are bounded evidence rather than linear sums.
//!
//! ## What is returned
//!
//! No engine has an `atanh` activation, so [`fuse_evidence`] is a reference used
//! only here. A returned candidate approximates it with activations every engine
//! has: `atanh(x) ~ c1 * x + c3 * x^3` on the range the inputs are scaled to,
//! one `Cube` neuron per input, and one `TANH` neuron. The operations themselves
//! are then evaluated, and they are what has to win. A pair that only the exact
//! formula improves is recorded as `exactOnly` and keeps the control's
//! candidate.
//!
//! [`fan_in`]: crate::analysis::recommendation::fan_in

use super::{
    BudgetJson, Fnv, RunContext, RunInputsJson, RunSeedJson, SettingJson, SettingSource,
    VerifiedOutcome, append_provenance, candidate_id, parse_note, source_of, verdicts_for,
    whole_ms,
};
use crate::activations::target_simulation_fn;
use crate::analysis::constants::{MAX_INCOMING_WEIGHT, MIN_DISCOVERY_SAMPLE_COUNT};
use crate::analysis::detection::helpers::{existing_neuron_uuids, first_free_neuron_uuid};
use crate::analysis::detection::stats::pearson_correlation;
use crate::analysis::recommendation::fan_in::{
    FanInCandidate, GAIN_SCALE, MIN_COMBINED_BENEFIT_RATIO, eligible_input_uuids,
    fan_in_to_coordinated_candidates, target_impact,
};
use crate::analysis::remove_neuron_net_gain::analysis_cost_of_growth;
use crate::analysis::shared::AnalyzeAllResult;
use crate::analysis::utils::{deadline_passed, derive_seed};
use crate::config::{EvidenceFusionOverrides, FanInMode};
use crate::ffi_types::{AnalyzeAllInput, CoordinatedStructuralCandidateJson};
use crate::types::DiscoverRecord;
use crate::{CoordinatedStructuralOpJson, CreatureJson};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant, SystemTime};

/// Bumped when the meaning of a setting or a recorded field changes.
const VERSION: u32 = 1;

/// Evidence scales a run draws from when the scale is unset.
const SCALE_OPTIONS: [f64; 3] = [0.5, 0.75, 0.9];

/// Redundancy thresholds a run draws from when the threshold is unset. The
/// detector already drops pairs above 0.8, so 0.8 adds no further screen.
const REDUNDANCY_OPTIONS: [f64; 3] = [0.3, 0.5, 0.8];

/// Separates this experiment's random stream from every other user of the seed.
const SEED_SALT: u64 = 0x2631_e71d_0f05_10b5;

/// How close to -1 or 1 an input may come before `atanh`.
///
/// `atanh` is infinite at both ends, so one saturated input would outweigh every
/// other source. The clamp caps it at `atanh(1 - 1e-6)`, about 7.25.
pub const EVIDENCE_EPSILON: f64 = 1e-6;

/// Share of the rows kept out of every fit, and used only to compare them.
const HELD_OUT_SHARE: f64 = 0.25;

/// Spreads tried for the input of the TANH neuron, in standard units. Small ones
/// stay near linear and large ones saturate.
const SPREADS: [f64; 4] = [0.25, 0.5, 1.0, 2.0];

/// The largest difference allowed, on any row, between the activation of the
/// returned graph and that of the exact formula.
const MAX_APPROXIMATION_ERROR: f64 = 0.05;

/// What a fused candidate adds beyond the control's one neuron and three synapses.
const EXTRA_NEURONS: f32 = 2.0;
const EXTRA_SYNAPSES: f32 = 4.0;

/// Growth cost of a synapse relative to a neuron, as NEAT-AI charges it.
const SYNAPSE_GROWTH_SHARE: f32 = 0.1;

/// Exact evidence fusion: `tanh(bias + sum(weight * atanh(x)))`.
///
/// `terms` holds `(weight, x)` pairs. Each `x` is clamped to
/// [`EVIDENCE_EPSILON`] inside `(-1, 1)`. `None` when any value is not finite.
#[must_use]
pub fn fuse_evidence(bias: f64, terms: &[(f64, f64)]) -> Option<f64> {
    let mut total = bias;
    for (weight, x) in terms {
        if !x.is_finite() {
            return None;
        }
        total += weight * evidence(*x);
    }
    total.is_finite().then(|| total.tanh())
}

fn evidence(x: f64) -> f64 {
    let limit = 1.0 - EVIDENCE_EPSILON;
    x.clamp(-limit, limit).atanh()
}

/// Least-squares `(c1, c3)` for `atanh(x) ~ c1 * x + c3 * x^3` on `[-scale, scale]`.
#[must_use]
pub fn atanh_cubic(scale: f64) -> (f64, f64) {
    const STEPS: u32 = 256;
    let (mut s2, mut s4, mut s6, mut t1, mut t3) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for step in 1..=STEPS {
        // Both sides are odd, so the positive half gives the same fit.
        let x = scale * f64::from(step) / f64::from(STEPS);
        let (square, exact) = (x * x, evidence(x));
        s2 += square;
        s4 += square * square;
        s6 += square * square * square;
        t1 += x * exact;
        t3 += x * square * exact;
    }
    let determinant = s2 * s6 - s4 * s4;
    (
        (t1 * s6 - t3 * s4) / determinant,
        (t3 * s2 - t1 * s4) / determinant,
    )
}

/// The record of one run, returned whichever arm it was in.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvidenceFusionRecordJson {
    pub experiment: String,
    pub version: u32,
    /// Hash of the experiment, version, seed, settings and inputs.
    pub run_id: String,
    pub seed: RunSeedJson,
    /// `fan-in` (control) or `evidence-fusion`.
    pub mode: SettingJson<String>,
    /// Where the largest recorded input lands before `atanh`. No effective value
    /// in a control run.
    pub scale: SettingJson<Option<f64>>,
    /// Largest correlation between two sources' evidence that may be fused.
    pub redundancy: SettingJson<Option<f64>>,
    /// Why the run could not honour the requested mode, when it could not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constraint: Option<String>,
    pub inputs: RunInputsJson,
    pub budget: BudgetJson,
    /// Input neurons the fan-in detector can see. With none it finds no pairs.
    pub eligible_inputs: usize,
    pub elapsed_ms: u64,
    /// Time spent turning detected pairs into candidates, in microseconds.
    pub conversion_us: u64,
    pub status: FusionStatus,
    /// Whether a deadline cut the analysis or this experiment short.
    pub timed_out: bool,
    /// Whether pairs were offered to evidence fusion.
    pub enabled: bool,
    /// Whether a fused candidate was returned. Never evidence of a gain by
    /// itself.
    pub contributed: bool,
    /// Pairs turned into candidates. One attempt per pair in either arm.
    pub attempts: usize,
    /// Fits scored on the held-out rows.
    pub evaluations: usize,
    /// Pairs whose candidate is a fused one.
    pub fused: usize,
    /// Pairs that the exact formula improves and the returned form does not.
    pub exact_only: usize,
    /// Every detected pair, in the detector's order.
    pub pairs: Vec<FusionPairJson>,
    /// The fan-in candidates the run returned, fused or not.
    pub returned: Vec<ReturnedFanInJson>,
}

/// How the run ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum FusionStatus {
    /// Detected pairs became candidates.
    Completed,
    /// The detector ran and found no pair.
    NoPairs,
    /// The run returned, or gave the fan-in detector no turn, before a pair
    /// could be found.
    DetectorNotReached,
    /// The analysis returned an error.
    Failed,
}

/// One detected pair and what became of it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FusionPairJson {
    pub inputs: Vec<String>,
    pub target: String,
    pub outcome: PairOutcome,
    /// The candidate the pair became. Absent when it became none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub training_rows: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_out_rows: Option<usize>,
    /// Absolute correlation of the two sources' evidence on the training rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub redundancy: Option<f64>,
    /// How each form did on the held-out rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_out: Option<HeldOutJson>,
    /// Largest difference in activation between the returned graph and the exact
    /// formula, over every row.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approximation_error: Option<f64>,
}

/// What a detected pair became, and why.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum PairOutcome {
    /// A control run: the TANH candidate, with nothing else tried.
    Control,
    /// Fused: the returned form beat both TANH forms on held-out rows.
    Fused,
    /// The two sources repeat each other more than the threshold allows.
    Redundant,
    /// Too few shared rows to both fit and check.
    TooFewRows,
    /// A value was not finite, or nothing could be fitted to the pair.
    Unusable,
    /// The exact formula won, but no form the engines support did.
    ExactOnly,
    /// A TANH form did as well.
    TanhAsGood,
    /// The deadline passed before the pair was tried.
    DeadlineReached,
}

/// Share of the held-out squared error each form removes. Negative = it adds
/// error.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HeldOutJson {
    /// The control's candidate as it would be returned.
    pub control: f64,
    /// A TANH fan-in fitted the same way as the fusion.
    pub fitted_tanh: f64,
    /// The exact formula, which no engine supports.
    pub exact: f64,
    /// The operations that would be returned. Absent when none were valid.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub portable: Option<f64>,
}

/// One returned fan-in candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReturnedFanInJson {
    pub candidate_id: String,
    pub fused: bool,
    pub expected_gain: f32,
}

/// What verification said about a run's fan-in candidates.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FusionVerdicts {
    pub evaluated: usize,
    /// Returned candidates with no verdict. Neither wins nor losses.
    pub unknown: usize,
    pub verified_wins: usize,
    pub verified_gain: f64,
    /// Wins and measured gain from fused candidates alone.
    pub fused_wins: usize,
    pub fused_gain: f64,
}

impl EvidenceFusionRecordJson {
    /// Join verdicts to this run by run and candidate ID.
    ///
    /// Verdicts from other runs, for candidates this run did not return, and
    /// repeats of the same candidate are ignored.
    #[must_use]
    pub fn join_outcomes(&self, outcomes: &[VerifiedOutcome]) -> FusionVerdicts {
        let mut verdicts = verdicts_for(&self.run_id, outcomes);
        let mut summary = FusionVerdicts::default();
        for returned in &self.returned {
            let Some(verdict) = verdicts.remove(returned.candidate_id.as_str()) else {
                summary.unknown += 1;
                continue;
            };
            summary.evaluated += 1;
            if !verdict.improved {
                continue;
            }
            summary.verified_wins += 1;
            summary.verified_gain += verdict.gain;
            if returned.fused {
                summary.fused_wins += 1;
                summary.fused_gain += verdict.gain;
            }
        }
        summary
    }
}

/// Read `(run ID, candidate ID)` back out of a returned candidate's comment.
#[must_use]
pub fn parse_provenance(comment: &str) -> Option<(&str, &str)> {
    parse_note(comment, PROVENANCE_PREFIX)
}

const PROVENANCE_PREFIX: &str = "evidence-fusion/1 ";

/// The experiment's state for one run.
///
/// The settings are fixed by [`Self::resolve`]. The fan-in detector runs on a
/// worker thread, so what it did is kept behind a lock.
#[derive(Debug)]
pub struct EvidenceFusionRun {
    started: Instant,
    seed: u64,
    /// The effective scale and redundancy threshold. `None` in a control run.
    tuning: Option<Tuning>,
    /// Whether returned candidates get a provenance note. Off when the operator
    /// chose the control, so that output is exactly what it was before the
    /// experiment existed.
    annotates: bool,
    /// The settings, with nothing filled in about what happened.
    record: EvidenceFusionRecordJson,
    progress: Mutex<Progress>,
}

#[derive(Debug, Clone, Copy)]
struct Tuning {
    scale: f64,
    redundancy: f64,
}

#[derive(Debug, Default)]
struct Progress {
    detector_ran: bool,
    conversion: Duration,
    evaluations: usize,
    pairs: Vec<FusionPairJson>,
    /// Whether each proposed candidate is a fused one, by candidate ID.
    proposed: HashMap<String, bool>,
}

impl EvidenceFusionRun {
    /// Fix this run's settings: explicit values first, the rest drawn.
    ///
    /// Every draw is always taken, so setting one option does not change what
    /// the same seed draws for the others.
    #[must_use]
    pub fn resolve(
        context: &RunContext,
        input: &AnalyzeAllInput,
        overrides: EvidenceFusionOverrides,
    ) -> Self {
        let mut rng = StdRng::seed_from_u64(derive_seed(context.seed, "settings", SEED_SALT));
        let drawn_mode = if rng.random_bool(0.5) {
            FanInMode::EvidenceFusion
        } else {
            FanInMode::FanIn
        };
        let drawn_scale = SCALE_OPTIONS[rng.random_range(0..SCALE_OPTIONS.len())];
        let drawn_redundancy = REDUNDANCY_OPTIONS[rng.random_range(0..REDUNDANCY_OPTIONS.len())];

        let eligible_inputs = eligible_input_uuids(&input.creature).len();
        let requested_mode = overrides.mode.unwrap_or(drawn_mode);
        let constrained = requested_mode == FanInMode::EvidenceFusion && eligible_inputs < 2;
        if constrained && overrides.mode.is_some() {
            tracing::warn!(
                eligible_inputs,
                "Issue #2631: evidence fusion was requested, but the fan-in detector needs at \
                 least two input neurons listed in creature.neurons, so this run keeps the current fan-in"
            );
        }
        let enabled = requested_mode == FanInMode::EvidenceFusion && !constrained;
        let effective_mode = if enabled {
            FanInMode::EvidenceFusion
        } else {
            FanInMode::FanIn
        };
        let mode = SettingJson {
            requested: requested_mode.as_str().to_string(),
            effective: effective_mode.as_str().to_string(),
            source: if constrained {
                SettingSource::Constrained
            } else {
                source_of(overrides.mode.is_some())
            },
        };
        let setting = |explicit: Option<f64>, drawn: f64| {
            let requested = Some(explicit.unwrap_or(drawn));
            SettingJson {
                requested,
                effective: requested.filter(|_| enabled),
                source: if enabled {
                    source_of(explicit.is_some())
                } else {
                    SettingSource::Inapplicable
                },
            }
        };
        let scale = setting(overrides.scale, drawn_scale);
        let redundancy = setting(overrides.redundancy, drawn_redundancy);

        Self {
            started: Instant::now(),
            seed: context.seed,
            tuning: scale
                .effective
                .zip(redundancy.effective)
                .map(|(scale, redundancy)| Tuning { scale, redundancy }),
            annotates: overrides.mode != Some(FanInMode::FanIn),
            record: EvidenceFusionRecordJson {
                experiment: "evidence-fusion".to_string(),
                version: VERSION,
                run_id: run_id(context, &mode, &scale, &redundancy),
                seed: context.seed_json.clone(),
                mode,
                scale,
                redundancy,
                constraint: constrained.then(|| "tooFewInputs".to_string()),
                inputs: context.inputs.clone(),
                budget: context.budget.clone(),
                eligible_inputs,
                elapsed_ms: 0,
                conversion_us: 0,
                status: FusionStatus::DetectorNotReached,
                timed_out: false,
                enabled,
                contributed: false,
                attempts: 0,
                evaluations: 0,
                fused: 0,
                exact_only: 0,
                pairs: Vec::new(),
                returned: Vec::new(),
            },
            progress: Mutex::new(Progress::default()),
        }
    }

    /// A run that keeps the current fan-in, for tests of other modules.
    #[cfg(test)]
    pub(crate) fn control() -> Self {
        let input: AnalyzeAllInput = serde_json::from_value(serde_json::json!({
            "parquetFile": "",
            "creature": { "input": 1, "output": 1, "neurons": [], "synapses": [] },
            "focusNeurons": [],
            "randomSeed": 0,
        }))
        .expect("a valid input");
        let overrides = EvidenceFusionOverrides {
            mode: Some(FanInMode::FanIn),
            ..EvidenceFusionOverrides::default()
        };
        Self::resolve(&RunContext::new(&input), &input, overrides)
    }

    /// Turn the detected pairs into candidates, one each at most.
    ///
    /// A control run returns exactly what
    /// [`fan_in_to_coordinated_candidates`] does. A treatment run swaps in a
    /// fused candidate where that did better on held-out rows, then sorts by
    /// expected gain again. Once the deadline passes, the pairs left keep the
    /// control's candidate.
    pub fn convert(
        &self,
        detected: &[FanInCandidate],
        creature: &CreatureJson,
        neuron_records: &[(String, impl AsRef<[DiscoverRecord]>)],
        deadline: &Option<SystemTime>,
    ) -> Vec<CoordinatedStructuralCandidateJson> {
        let started = Instant::now();
        let mut progress = Progress {
            detector_ran: true,
            ..Progress::default()
        };
        let fitter = self
            .tuning
            .map(|tuning| Fitter::new(tuning, self.seed, creature, neuron_records));
        let mut candidates = Vec::with_capacity(detected.len());
        for pair in detected {
            let mut record = FusionPairJson {
                inputs: pair.input_uuids.clone(),
                target: pair.target_uuid.clone(),
                outcome: PairOutcome::Control,
                candidate_id: None,
                training_rows: None,
                held_out_rows: None,
                redundancy: None,
                held_out: None,
                approximation_error: None,
            };
            let control =
                fan_in_to_coordinated_candidates(std::slice::from_ref(pair), creature).pop();
            let fused = match (&fitter, &control) {
                (None, _) => None,
                (Some(_), None) => {
                    record.outcome = PairOutcome::Unusable;
                    None
                }
                (Some(_), Some(_)) if deadline_passed(deadline) => {
                    record.outcome = PairOutcome::DeadlineReached;
                    None
                }
                (Some(fitter), Some(control)) => {
                    let fused = fitter.fuse(pair, control, &mut record);
                    if let Some(held_out) = &record.held_out {
                        progress.evaluations += 3 + usize::from(held_out.portable.is_some());
                    }
                    fused
                }
            };
            let is_fused = fused.is_some();
            if let Some(candidate) = fused.or(control) {
                let id = candidate_id(&candidate);
                progress.proposed.insert(id.clone(), is_fused);
                record.candidate_id = Some(id);
                candidates.push(candidate);
            }
            progress.pairs.push(record);
        }
        if progress.proposed.values().any(|fused| *fused) {
            candidates.sort_by(|a, b| {
                b.expected_creature_score_gain
                    .total_cmp(&a.expected_creature_score_gain)
            });
        }
        progress.conversion = started.elapsed();
        *self.progress() = progress;
        candidates
    }

    /// The record so far, without the candidates the run returns.
    #[must_use]
    pub fn record(&self) -> EvidenceFusionRecordJson {
        let progress = self.progress();
        let count = |outcome| {
            progress
                .pairs
                .iter()
                .filter(|pair| pair.outcome == outcome)
                .count()
        };
        EvidenceFusionRecordJson {
            elapsed_ms: whole_ms(self.started.elapsed()),
            conversion_us: u64::try_from(progress.conversion.as_micros()).unwrap_or(u64::MAX),
            status: match (progress.detector_ran, progress.pairs.is_empty()) {
                (false, _) => FusionStatus::DetectorNotReached,
                (true, true) => FusionStatus::NoPairs,
                (true, false) => FusionStatus::Completed,
            },
            timed_out: count(PairOutcome::DeadlineReached) > 0,
            attempts: progress.pairs.len(),
            evaluations: progress.evaluations,
            fused: count(PairOutcome::Fused),
            exact_only: count(PairOutcome::ExactOnly),
            pairs: progress.pairs.clone(),
            ..self.record.clone()
        }
    }

    /// Complete the record, and note the run on the fan-in candidates it returns.
    pub(crate) fn finish(&self, result: &mut AnalyzeAllResult) -> EvidenceFusionRecordJson {
        match result.synapse.as_mut() {
            Some(synapse) => self.attribute(
                &mut synapse.coordinated_structural_candidates,
                synapse.metadata.timed_out,
            ),
            None => self.record(),
        }
    }

    fn attribute(
        &self,
        candidates: &mut [CoordinatedStructuralCandidateJson],
        timed_out: bool,
    ) -> EvidenceFusionRecordJson {
        let mut record = self.record();
        record.timed_out |= timed_out;
        let progress = self.progress();
        for candidate in candidates {
            let id = candidate_id(candidate);
            let Some(&fused) = progress.proposed.get(&id) else {
                continue;
            };
            if self.annotates {
                append_provenance(candidate, &provenance(&record, &id, fused));
            }
            record.returned.push(ReturnedFanInJson {
                candidate_id: id,
                fused,
                expected_gain: candidate.expected_creature_score_gain,
            });
        }
        record.contributed = record.returned.iter().any(|returned| returned.fused);
        record
    }

    /// Complete the record of a run that returned an error.
    pub(crate) fn fail(&self) -> EvidenceFusionRecordJson {
        EvidenceFusionRecordJson {
            status: FusionStatus::Failed,
            ..self.record()
        }
    }

    /// A detector that panicked is already reported, and leaves nothing half
    /// written here, so a poisoned lock is still good.
    fn progress(&self) -> MutexGuard<'_, Progress> {
        self.progress.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

fn provenance(record: &EvidenceFusionRecordJson, id: &str, fused: bool) -> String {
    let number = |setting: &SettingJson<Option<f64>>| {
        setting
            .effective
            .map_or_else(|| "none".to_string(), |value| value.to_string())
    };
    format!(
        "{PROVENANCE_PREFIX}run={} candidate={id} mode={} scale={} redundancy={} fused={fused}",
        record.run_id,
        record.mode.effective,
        number(&record.scale),
        number(&record.redundancy),
    )
}

fn run_id(
    context: &RunContext,
    mode: &SettingJson<String>,
    scale: &SettingJson<Option<f64>>,
    redundancy: &SettingJson<Option<f64>>,
) -> String {
    let mut hash = Fnv::new();
    hash.text("evidence-fusion");
    hash.bytes(&VERSION.to_le_bytes());
    hash.bytes(&context.seed.to_le_bytes());
    hash.text(&mode.effective);
    for setting in [scale, redundancy] {
        hash.bytes(&setting.effective.unwrap_or(0.0).to_le_bytes());
    }
    hash.text(&context.inputs.creature_id);
    hash.text(context.inputs.corpus_id.as_deref().unwrap_or_default());
    hash.id()
}

/// Fits evidence fusion to one pair at a time, from the run's recorded rows.
struct Fitter<'a> {
    tuning: Tuning,
    seed: u64,
    creature: &'a CreatureJson,
    existing: HashSet<&'a str>,
    records: HashMap<&'a str, &'a [DiscoverRecord]>,
    /// The cubic that stands in for `atanh` at this run's scale.
    cubic: (f64, f64),
}

impl<'a> Fitter<'a> {
    fn new(
        tuning: Tuning,
        seed: u64,
        creature: &'a CreatureJson,
        neuron_records: &'a [(String, impl AsRef<[DiscoverRecord]>)],
    ) -> Self {
        Self {
            tuning,
            seed,
            creature,
            existing: existing_neuron_uuids(creature),
            records: neuron_records
                .iter()
                .map(|(uuid, records)| (uuid.as_str(), records.as_ref()))
                .collect(),
            cubic: atanh_cubic(tuning.scale),
        }
    }

    /// Try the fusion on one pair. `Some` only when it should replace `control`.
    fn fuse(
        &self,
        pair: &FanInCandidate,
        control: &CoordinatedStructuralCandidateJson,
        record: &mut FusionPairJson,
    ) -> Option<CoordinatedStructuralCandidateJson> {
        let [a, b] = pair.input_uuids.as_slice() else {
            record.outcome = PairOutcome::Unusable;
            return None;
        };
        let rows = self.rows(a, b, &pair.target_uuid);
        let held_out_rows = rows.iter().filter(|row| row.held_out).count();
        let training_rows = rows.len() - held_out_rows;
        record.training_rows = Some(training_rows);
        record.held_out_rows = Some(held_out_rows);
        if training_rows.min(held_out_rows) < MIN_DISCOVERY_SAMPLE_COUNT {
            record.outcome = PairOutcome::TooFewRows;
            return None;
        }
        match self.compare(pair, [a, b], control, &rows, record) {
            Some(comparison) => self.decide(pair, comparison, record),
            None => {
                if record.outcome != PairOutcome::Redundant {
                    record.outcome = PairOutcome::Unusable;
                }
                None
            }
        }
    }

    /// The rows both inputs and the target share, in observation order.
    ///
    /// Which rows are held out depends on the run seed and the position alone,
    /// so every pair of a run is split the same way.
    fn rows(&self, a: &str, b: &str, target: &str) -> Vec<Row> {
        let activations = |uuid: &str| -> HashMap<u32, f32> {
            self.records
                .get(uuid)
                .into_iter()
                .flat_map(|records| records.iter())
                .map(|record| (record.obs_index, record.activation))
                .collect()
        };
        let (a, b) = (activations(a), activations(b));
        let mut rows: Vec<(u32, [f32; 2], f32)> = self
            .records
            .get(target)
            .into_iter()
            .flat_map(|records| records.iter())
            .filter_map(|record| {
                let index = record.obs_index;
                let inputs = [*a.get(&index)?, *b.get(&index)?];
                Some((index, inputs, *record.errors.first()?))
            })
            .collect();
        rows.sort_by_key(|(index, ..)| *index);
        rows.dedup_by_key(|(index, ..)| *index);
        let mut rng = StdRng::seed_from_u64(derive_seed(self.seed, "held-out", SEED_SALT));
        rows.into_iter()
            .map(|(_, inputs, error)| Row {
                inputs,
                error: f64::from(error),
                held_out: rng.random_bool(HELD_OUT_SHARE),
            })
            .collect()
    }

    /// Fit every form on the training rows and score it on the held-out ones.
    /// `None` when the pair is redundant or nothing can be fitted.
    fn compare(
        &self,
        pair: &FanInCandidate,
        inputs: [&str; 2],
        control: &CoordinatedStructuralCandidateJson,
        rows: &[Row],
        record: &mut FusionPairJson,
    ) -> Option<Comparison> {
        let finite =
            |row: &Row| row.error.is_finite() && row.inputs.iter().all(|value| value.is_finite());
        if !rows.iter().all(finite) {
            return None;
        }
        // The largest training input maps to the scale, so the cubic covers it.
        let factor = |input: usize| {
            let largest = rows
                .iter()
                .filter(|row| !row.held_out)
                .map(|row| f64::from(row.inputs[input]).abs())
                .fold(0.0, f64::max);
            (largest > 0.0).then(|| self.tuning.scale / largest)
        };
        let factors = [factor(0)?, factor(1)?];
        let scaled = |row: &Row| [0, 1].map(|i| factors[i] * f64::from(row.inputs[i]));
        let as_evidence = |row: &Row| scaled(row).map(evidence);

        let redundancy = redundancy(rows, as_evidence);
        record.redundancy = Some(redundancy);
        if redundancy > self.tuning.redundancy {
            record.outcome = PairOutcome::Redundant;
            return None;
        }

        let tanh = Fit::new(rows, scaled)?;
        let exact = Fit::new(rows, as_evidence)?;
        let current = EmittedGraph::compile(&control.operations, &inputs, &pair.target_uuid)?;
        let operations = self.operations(pair, inputs, factors, &exact);
        let portable = operations.and_then(|operations| {
            let graph = EmittedGraph::compile(&operations, &inputs, &pair.target_uuid)?;
            let approximation_error = rows
                .iter()
                .map(|row| {
                    let returned = graph.contribution(row.inputs) / exact.output;
                    (returned - exact.activation(as_evidence(row))).abs()
                })
                // `max` skips NaN, so a graph that yields one must not pass.
                .fold(0.0, |worst, error| {
                    if error.is_nan() {
                        f64::INFINITY
                    } else {
                        f64::max(worst, error)
                    }
                });
            Some((operations, graph, approximation_error))
        });

        let error: f64 = held_out(rows).map(|row| row.error * row.error).sum();
        if error <= 0.0 {
            return None;
        }
        let share = |contribution: &dyn Fn(&Row) -> f64| {
            let removed: f64 = held_out(rows)
                .map(|row| {
                    let added = contribution(row);
                    added * (2.0 * row.error - added)
                })
                .sum();
            removed / error
        };
        let shares = HeldOutJson {
            control: share(&|row| current.contribution(row.inputs)),
            fitted_tanh: share(&|row| tanh.output * tanh.activation(scaled(row))),
            exact: share(&|row| exact.output * exact.activation(as_evidence(row))),
            portable: portable
                .as_ref()
                .map(|(_, graph, _)| share(&|row| graph.contribution(row.inputs))),
        };
        record.held_out = Some(shares);
        record.approximation_error = portable.as_ref().map(|(_, _, error)| *error);

        // The detector's gain is an error sum over every row, so a held-out
        // share is put back on that scale.
        let every_row = error * count(rows.len()) / count(held_out(rows).count());
        let target_type = self
            .creature
            .neurons
            .iter()
            .find(|neuron| neuron.uuid == pair.target_uuid)
            .map(|neuron| neuron.neuron_type.as_str());
        Some(Comparison {
            shares,
            gain_per_share: every_row * f64::from(target_impact(target_type) * GAIN_SCALE),
            portable: portable.map(|(operations, _, error)| (operations, error)),
        })
    }

    /// Keep the control's candidate unless the returned form clearly beats it.
    fn decide(
        &self,
        pair: &FanInCandidate,
        comparison: Comparison,
        record: &mut FusionPairJson,
    ) -> Option<CoordinatedStructuralCandidateJson> {
        let Comparison {
            shares,
            gain_per_share,
            portable,
        } = comparison;
        let best_tanh = shares.control.max(shares.fitted_tanh).max(0.0) * gain_per_share;
        let bar =
            best_tanh * f64::from(MIN_COMBINED_BENEFIT_RATIO) + f64::from(extra_growth_cost());
        let winner = portable.zip(shares.portable).and_then(|(portable, share)| {
            let (operations, approximation_error) = portable;
            let gain = share * gain_per_share;
            (approximation_error <= MAX_APPROXIMATION_ERROR && gain > bar)
                .then_some((operations, gain, share))
        });
        let Some((operations, gain, share)) = winner else {
            record.outcome = if shares.exact * gain_per_share > bar {
                PairOutcome::ExactOnly
            } else {
                PairOutcome::TanhAsGood
            };
            return None;
        };
        #[allow(clippy::cast_possible_truncation)] // Checked for overflow below.
        let gain = gain as f32;
        if !gain.is_finite() {
            record.outcome = PairOutcome::Unusable;
            return None;
        }
        record.outcome = PairOutcome::Fused;
        Some(CoordinatedStructuralCandidateJson {
            remove_neuron_compensation: None,
            constant_neuron_bias_fold: None,
            operations,
            expected_creature_score_gain: gain,
            comment: Some(format!(
                "Fan-in: {} converge to {} via approximate evidence fusion (removes {:.1}% of \
                 held-out error, TANH {:.1}%)",
                pair.input_uuids.join(" and "),
                pair.target_uuid,
                100.0 * share,
                100.0 * shares.control.max(shares.fitted_tanh),
            )),
        })
    }

    /// The candidate's operations: a `Cube` neuron per input, then the TANH
    /// neuron that adds both cubics and feeds the target. `None` when a weight
    /// is zero, not finite or larger than discovery allows.
    fn operations(
        &self,
        pair: &FanInCandidate,
        inputs: [&str; 2],
        factors: [f64; 2],
        fit: &Fit,
    ) -> Option<Vec<CoordinatedStructuralOpJson>> {
        let id = {
            let mut hash = Fnv::new();
            for text in [inputs[0], inputs[1], pair.target_uuid.as_str()] {
                hash.text(text);
            }
            hash.id()
        };
        let uuid = |part: &str| {
            first_free_neuron_uuid(&self.existing, |salt| {
                if salt == 0 {
                    format!("evidence-{part}-{id}")
                } else {
                    format!("evidence-{part}-{id}-{salt}")
                }
            })
        };
        let (cubes, fusion) = ([uuid("a"), uuid("b")], uuid("fusion"));
        let neuron = |uuid: &str, squash: &str, bias: f32| CoordinatedStructuralOpJson::AddNeuron {
            neuron_uuid: uuid.to_string(),
            neuron_type: "hidden".to_string(),
            squash: squash.to_string(),
            bias,
            insert_before_neuron_uuid: Some(pair.target_uuid.clone()),
        };
        let synapse = |from: &str, to: &str, weight: f64| {
            let weight = small_weight(weight).filter(|weight| *weight != 0.0)?;
            Some(CoordinatedStructuralOpJson::AddSynapse {
                from_neuron_uuid: from.to_string(),
                to_neuron_uuid: to.to_string(),
                weight,
            })
        };
        let (linear, cubic) = self.cubic;
        let mut operations = vec![
            neuron(&cubes[0], "Cube", 0.0),
            neuron(&cubes[1], "Cube", 0.0),
            neuron(&fusion, "TANH", small_weight(fit.bias)?),
        ];
        for i in 0..2 {
            let weight = fit.weights[i];
            operations.push(synapse(inputs[i], &cubes[i], factors[i])?);
            operations.push(synapse(&cubes[i], &fusion, weight * cubic)?);
            operations.push(synapse(inputs[i], &fusion, weight * linear * factors[i])?);
        }
        operations.push(synapse(&fusion, &pair.target_uuid, fit.output)?);
        Some(operations)
    }
}

/// Every form's held-out share, and the returned form's operations.
struct Comparison {
    shares: HeldOutJson,
    /// Turns a held-out share into the detector's gain units.
    gain_per_share: f64,
    /// The operations and their approximation error, when they are valid.
    portable: Option<(Vec<CoordinatedStructuralOpJson>, f64)>,
}

/// One recorded row of a pair.
struct Row {
    inputs: [f32; 2],
    error: f64,
    held_out: bool,
}

fn held_out(rows: &[Row]) -> impl Iterator<Item = &Row> {
    rows.iter().filter(|row| row.held_out)
}

/// A training row for a fit: the two terms and the error to explain.
type FitRow = ([f64; 2], f64);

/// `output * tanh(bias + weights . terms)`, fitted to the training rows.
#[derive(Debug, Clone, Copy)]
struct Fit {
    bias: f64,
    weights: [f64; 2],
    output: f64,
}

impl Fit {
    /// Fit the direction by linear regression, then the spread and the output
    /// weight. `None` when the terms are constant or tied to each other, or do
    /// not explain any error.
    fn new(rows: &[Row], terms: impl Fn(&Row) -> [f64; 2]) -> Option<Self> {
        let training: Vec<FitRow> = rows
            .iter()
            .filter(|row| !row.held_out)
            .map(|row| (terms(row), row.error))
            .collect();
        let rows = count(training.len());
        let mean = |value: &dyn Fn(&FitRow) -> f64| training.iter().map(value).sum::<f64>() / rows;
        let centre = [mean(&|(z, _)| z[0]), mean(&|(z, _)| z[1])];
        let mean_error = mean(&|(_, e)| *e);
        let (dz0, dz1) = (
            |z: &[f64; 2]| z[0] - centre[0],
            |z: &[f64; 2]| z[1] - centre[1],
        );
        let s00 = mean(&|(z, _)| dz0(z) * dz0(z));
        let s11 = mean(&|(z, _)| dz1(z) * dz1(z));
        let s01 = mean(&|(z, _)| dz0(z) * dz1(z));
        let t0 = mean(&|(z, e)| dz0(z) * (e - mean_error));
        let t1 = mean(&|(z, e)| dz1(z) * (e - mean_error));
        let determinant = s00 * s11 - s01 * s01;
        // NaN and a constant or repeated term all fail this.
        if !(determinant > 1e-12 * s00 * s11 && s00 > 0.0 && s11 > 0.0) {
            return None;
        }
        let slopes = [
            (t0 * s11 - t1 * s01) / determinant,
            (t1 * s00 - t0 * s01) / determinant,
        ];
        let intercept = mean_error - slopes[0] * centre[0] - slopes[1] * centre[1];
        let line = |z: &[f64; 2]| intercept + slopes[0] * z[0] + slopes[1] * z[1];
        let size = mean(&|(z, _)| line(z) * line(z)).sqrt();
        if !(size > 0.0 && size.is_finite()) {
            return None;
        }

        let mut best: Option<(f64, Self)> = None;
        for spread in SPREADS {
            let gain = spread / size;
            let mut fit = Self {
                bias: gain * intercept,
                weights: slopes.map(|slope| gain * slope),
                output: 0.0,
            };
            let activity = mean(&|(z, _)| fit.activation(*z).powi(2));
            let match_error = mean(&|(z, e)| fit.activation(*z) * e);
            fit.output = match_error / activity;
            let removed = match_error * fit.output;
            if removed.is_finite() && removed > best.map_or(0.0, |(most, _)| most) {
                best = Some((removed, fit));
            }
        }
        best.map(|(_, fit)| fit)
    }

    fn activation(&self, terms: [f64; 2]) -> f64 {
        (self.bias + self.weights[0] * terms[0] + self.weights[1] * terms[1]).tanh()
    }
}

/// Absolute correlation of the two sources' evidence on the training rows.
///
/// This is correlation overall, not given the answer. Two good sources of the
/// same answer correlate through it, so the screen errs towards the control.
fn redundancy(rows: &[Row], terms: impl Fn(&Row) -> [f64; 2]) -> f64 {
    #[allow(clippy::cast_possible_truncation)] // The clamp keeps evidence small.
    let source = |i: usize| -> Vec<f32> {
        rows.iter()
            .filter(|row| !row.held_out)
            .map(|row| terms(row)[i] as f32)
            .collect()
    };
    f64::from(pearson_correlation(&source(0), &source(1)).abs())
}

/// Narrow a weight or bias, unless it is larger than discovery allows.
fn small_weight(weight: f64) -> Option<f32> {
    #[allow(clippy::cast_possible_truncation)] // Range-checked first.
    (weight.abs() <= f64::from(MAX_INCOMING_WEIGHT)).then_some(weight as f32)
}

/// What NEAT-AI charges for the neurons and synapses a fused candidate adds
/// beyond the control's.
fn extra_growth_cost() -> f32 {
    analysis_cost_of_growth() * (EXTRA_NEURONS + SYNAPSE_GROWTH_SHARE * EXTRA_SYNAPSES)
}

#[allow(clippy::cast_precision_loss)] // Row counts are far below 2^52.
fn count(value: usize) -> f64 {
    value as f64
}

/// The neurons a candidate adds, ready to run with the weights it would apply.
///
/// This is what the comparison scores, so a mistake in the operations, a lost
/// weight or an unsupported activation shows up as a worse candidate or none.
#[derive(Debug)]
pub struct EmittedGraph {
    neurons: Vec<EmittedNeuron>,
    target: EmittedNeuron,
}

#[derive(Debug)]
struct EmittedNeuron {
    squash: fn(f32) -> f32,
    bias: f32,
    /// `(source, weight)`: a source below 2 is an input, then the new neurons in
    /// order.
    incoming: Vec<(usize, f32)>,
}

impl EmittedGraph {
    /// Read the operations. `None` when one is not an added neuron or synapse,
    /// names an unknown neuron or activation, or feeds a neuron from a later one.
    #[must_use]
    pub fn compile(
        operations: &[CoordinatedStructuralOpJson],
        inputs: &[&str; 2],
        target: &str,
    ) -> Option<Self> {
        use CoordinatedStructuralOpJson as Op;
        let mut order: HashMap<&str, usize> = inputs
            .iter()
            .enumerate()
            .map(|(i, uuid)| (*uuid, i))
            .collect();
        let mut neurons = Vec::new();
        for op in operations {
            if let Op::AddNeuron {
                neuron_uuid,
                squash,
                bias,
                ..
            } = op
            {
                let position = inputs.len() + neurons.len();
                if order.insert(neuron_uuid, position).is_some() {
                    return None;
                }
                neurons.push(EmittedNeuron {
                    squash: target_simulation_fn(squash)?,
                    bias: *bias,
                    incoming: Vec::new(),
                });
            }
        }
        let mut target_neuron = EmittedNeuron {
            squash: |total| total,
            bias: 0.0,
            incoming: Vec::new(),
        };
        for op in operations {
            match op {
                Op::AddNeuron { .. } => {}
                Op::AddSynapse {
                    from_neuron_uuid,
                    to_neuron_uuid,
                    weight,
                } => {
                    let source = *order.get(from_neuron_uuid.as_str())?;
                    let neuron = if to_neuron_uuid == target {
                        &mut target_neuron
                    } else {
                        let position = *order.get(to_neuron_uuid.as_str())?;
                        if source >= position {
                            return None;
                        }
                        neurons.get_mut(position.checked_sub(inputs.len())?)?
                    };
                    neuron.incoming.push((source, *weight));
                }
                _ => return None,
            }
        }
        Some(Self {
            neurons,
            target: target_neuron,
        })
    }

    /// What the new neurons add to the target's input for one row.
    #[must_use]
    pub fn contribution(&self, inputs: [f32; 2]) -> f64 {
        let mut values = Vec::with_capacity(inputs.len() + self.neurons.len());
        values.extend(inputs);
        for neuron in &self.neurons {
            let activation = neuron.activate(&values);
            values.push(activation);
        }
        f64::from(self.target.activate(&values))
    }
}

impl EmittedNeuron {
    fn activate(&self, values: &[f32]) -> f32 {
        let total: f32 = self
            .incoming
            .iter()
            .map(|(source, weight)| values[*source] * weight)
            .sum();
        (self.squash)(self.bias + total)
    }
}

#[cfg(test)]
#[path = "evidence_fusion_tests.rs"]
mod tests;
