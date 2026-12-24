//! Thompson sampling in the module-history ranking (Issue #2630).
//!
//! ## The two arms
//!
//! Module history is a Beta posterior per discovery module
//! ([`ModuleStats::posterior`]). The **control** ranks with the posterior mean
//! only, after the shortlist has already been cut: the cuts themselves ignore
//! history. The **treatment** draws one sample per module from the same
//! posterior and blends it into the weight used at each ranking point:
//!
//! ```text
//! weight   = (1 - mixing) * current weight + mixing * sampled weight
//! priority = gain * weight
//! ```
//!
//! The sampled weight is `2 * sample`, clamped to `[0.5, 2]`, which is the scale
//! [`ModuleOutcomeTracker::module_boost`] already uses. The current weight is 1
//! at a cut and the existing boost at the diversity rerank, where the sample
//! **replaces** part of the boost rather than multiplying it again. Mixing 0 is
//! therefore exactly the control.
//!
//! ## What it changes
//!
//! Only which coordinated candidates survive a cut, and their order. The number
//! kept, the split between candidate kinds, the per-module budgets, the
//! per-target caps, the gain floors and every reported gain are the control's.
//! The first cut, inside the synapse pass, has only that pass's own candidates
//! and no module history to weigh, so it is left alone.
//!
//! ## What it needs
//!
//! `moduleOutcomeTracker` with at least one verified attempt. Without it there
//! is nothing to sample from, and the run is recorded as a control run with the
//! reason `noUsableHistory`.

use super::thompson::sample_beta;
use super::{
    Fnv, RunInputsJson, RunSeedJson, SettingJson, SettingSource, append_provenance, candidate_id,
    run_inputs, run_seed,
};
use crate::analysis::constants::MIN_BOOST_SAMPLES;
use crate::analysis::module_weights::{ModuleOutcomeTracker, ModuleStats, comment_module_name};
use crate::analysis::shared::AnalyzeAllResult;
use crate::analysis::utils::derive_seed;
use crate::config::{ModuleRankingMode, ModuleRankingOverrides};
use crate::ffi_types::{AnalyzeAllInput, CoordinatedStructuralCandidateJson};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;

/// Bumped when the meaning of a setting or a recorded field changes.
const VERSION: u32 = 1;

/// Mixing strengths a run draws from when the strength is unset. Zero is left
/// out because the drawn mode already supplies the control arm.
const MIXING_OPTIONS: [f64; 3] = [0.25, 0.5, 1.0];

/// Separates this experiment's random stream from every other user of the seed.
const SEED_SALT: u64 = 0x2630_7a11_0c0b_e7a5;

/// The record of one run, returned whichever arm it was in.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModuleRankingRecordJson {
    pub experiment: String,
    pub version: u32,
    /// Hash of the version, seed, settings and inputs.
    pub run_id: String,
    pub seed: RunSeedJson,
    /// `mean` (control) or `thompson`.
    pub mode: SettingJson<String>,
    /// Share of the weight taken from the sample, 0 to 1.
    pub mixing: SettingJson<f64>,
    /// Why the run could not honour the requested mode, when it could not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constraint: Option<String>,
    pub inputs: RunInputsJson,
    pub budget: BudgetJson,
    pub elapsed_ms: u64,
    pub status: RunStatus,
    /// Whether a deadline cut the synapse analysis short.
    pub timed_out: bool,
    /// Whether samples took part in the ranking.
    pub enabled: bool,
    /// Whether the returned shortlist holds a candidate that the control would
    /// have cut from the same pool. Never evidence of a gain by itself.
    pub contributed: bool,
    pub stages: StageCountsJson,
    /// Every module with history or candidates in this run.
    pub modules: BTreeMap<String, ModuleRecordJson>,
    /// Each cut that had to drop a coordinated candidate, in order.
    pub cuts: Vec<CutJson>,
    /// The returned coordinated candidates, in order.
    pub shortlist: Vec<ShortlistEntryJson>,
}

/// The limits the run worked within. Both arms get the same ones.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BudgetJson {
    pub max_synapse_candidates: Option<usize>,
    pub analysis_deadline_ms: Option<u64>,
}

/// How the run ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum RunStatus {
    /// Candidates were ranked and returned.
    Completed,
    /// The ranking ran and nothing was left to return.
    NoCandidates,
    /// The run returned before the ranking, for example at a deadline, a memory
    /// limit or an unchanged creature.
    RankingNotReached,
    /// The analysis returned an error.
    Failed,
}

/// Candidate counts at each stage.
///
/// Discovery proposes candidates and NEAT-AI evaluates them, so the last two
/// are absent (unknown, not zero) until [`ModuleRankingRecordJson::join_outcomes`]
/// is given the verdicts.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StageCountsJson {
    /// Proposed by the discovery modules.
    pub generated: usize,
    /// Left after the validity checks, budgets, floors and per-target cap.
    pub ranked: usize,
    /// Returned by the run.
    pub shortlisted: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluated: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified_wins: Option<usize>,
}

/// One module's posterior, its draw and its candidates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModuleRecordJson {
    pub attempts: u32,
    pub successes: u32,
    pub alpha: f64,
    pub beta: f64,
    pub posterior_mean: f64,
    /// Fewer attempts than the existing boost needs before it trusts a module.
    pub underexplored: bool,
    /// The Beta sample. Absent when the run did not sample.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample: Option<f64>,
    pub generated: usize,
    pub ranked: usize,
    pub shortlisted: usize,
}

/// One cut of the coordinated candidate pool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CutJson {
    /// The merge that caused the cut: `compression` or a module name.
    pub stage: String,
    pub pool: usize,
    pub kept: usize,
    /// Candidates kept that the control would have dropped from this pool.
    pub entered: Vec<String>,
    /// Candidates dropped that the control would have kept.
    pub displaced: Vec<String>,
}

/// One returned coordinated candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ShortlistEntryJson {
    pub candidate_id: String,
    /// The module whose history ranked it. Absent when none could be identified.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub module: Option<String>,
    /// Where the control's rerank would have put it among these candidates.
    pub control_rank: usize,
    /// Whether a cut kept it that the control would not have.
    pub entered: bool,
    pub expected_gain: f32,
}

/// A downstream verdict on one returned candidate.
#[derive(Debug, Clone, PartialEq)]
pub struct VerifiedOutcome {
    pub run_id: String,
    pub candidate_id: String,
    /// Whether full verification accepted the candidate.
    pub improved: bool,
    /// The measured gain, counted only when `improved`.
    pub gain: f64,
}

/// What verification said about a run's shortlist.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VerifiedSummary {
    pub stages: StageCountsJson,
    /// Returned candidates with no verdict. Neither wins nor losses.
    pub unknown: usize,
    pub verified_gain: f64,
    /// Wins among candidates the control would have cut.
    pub entered_wins: usize,
    /// Wins and measured gain per module.
    pub modules: BTreeMap<String, (usize, f64)>,
    /// Measured gain from modules with little history.
    pub underexplored_gain: f64,
}

impl ModuleRankingRecordJson {
    /// Join verdicts to this run by run and candidate ID.
    ///
    /// Verdicts from other runs, for candidates this run did not return, and
    /// repeats of the same candidate are ignored.
    #[must_use]
    pub fn join_outcomes(&self, outcomes: &[VerifiedOutcome]) -> VerifiedSummary {
        let mut verdicts: HashMap<&str, &VerifiedOutcome> = HashMap::new();
        for outcome in outcomes.iter().filter(|o| o.run_id == self.run_id) {
            verdicts.entry(&outcome.candidate_id).or_insert(outcome);
        }

        let mut summary = VerifiedSummary::default();
        let (mut evaluated, mut wins) = (0, 0);
        for entry in &self.shortlist {
            let Some(verdict) = verdicts.remove(entry.candidate_id.as_str()) else {
                summary.unknown += 1;
                continue;
            };
            evaluated += 1;
            if !verdict.improved {
                continue;
            }
            wins += 1;
            summary.verified_gain += verdict.gain;
            summary.entered_wins += usize::from(entry.entered);
            if let Some(module) = &entry.module {
                let (module_wins, gain) = summary.modules.entry(module.clone()).or_default();
                *module_wins += 1;
                *gain += verdict.gain;
                if self.modules.get(module).is_some_and(|m| m.underexplored) {
                    summary.underexplored_gain += verdict.gain;
                }
            }
        }
        summary.stages = StageCountsJson {
            evaluated: Some(evaluated),
            verified_wins: Some(wins),
            ..self.stages.clone()
        };
        summary
    }
}

/// Read `(run ID, candidate ID)` back out of a returned candidate's comment.
#[must_use]
pub fn parse_provenance(comment: &str) -> Option<(&str, &str)> {
    let note = comment.rsplit(" | ").next()?;
    let mut fields = note.strip_prefix(PROVENANCE_PREFIX)?.split(' ');
    let run = fields.next()?.strip_prefix("run=")?;
    let candidate = fields.next()?.strip_prefix("candidate=")?;
    Some((run, candidate))
}

const PROVENANCE_PREFIX: &str = "module-ranking/1 ";

/// The experiment's state for one run.
///
/// The settings and the draws are fixed by [`Self::resolve`] and
/// [`Self::begin_ranking`]; everything after that only applies and records them.
#[derive(Debug)]
pub struct ModuleRankingRun {
    started: Instant,
    seed: u64,
    /// Whether returned candidates get a provenance note. Off when the operator
    /// chose the current ranking or there is no history, so that output is
    /// exactly what it was before the experiment existed.
    annotates: bool,
    ranking_began: bool,
    record: ModuleRankingRecordJson,
    /// The module that proposed a candidate, by candidate ID. Many comments do
    /// not start with the name the history is kept under.
    proposed_by: HashMap<String, String>,
    entered: HashSet<String>,
    /// Candidate IDs in the order the control's rerank gives them.
    control_order: Vec<String>,
}

impl ModuleRankingRun {
    /// Fix this run's settings: explicit values first, the rest drawn.
    ///
    /// Both draws are always taken, so setting one option does not change what
    /// the same seed draws for the other.
    #[must_use]
    pub fn resolve(input: &AnalyzeAllInput, overrides: ModuleRankingOverrides) -> Self {
        let (seed, seed_json) = run_seed(input.random_seed);
        let mut rng = StdRng::seed_from_u64(derive_seed(seed, "settings", SEED_SALT));
        let drawn_mode = if rng.random_bool(0.5) {
            ModuleRankingMode::Thompson
        } else {
            ModuleRankingMode::Mean
        };
        let drawn_mixing = MIXING_OPTIONS[rng.random_range(0..MIXING_OPTIONS.len())];

        let opted_out =
            overrides.mode == Some(ModuleRankingMode::Mean) || overrides.mixing == Some(0.0);
        let has_history = input
            .module_outcome_tracker
            .as_ref()
            .is_some_and(|tracker| tracker.all_stats().values().any(|s| s.attempts > 0));

        let requested_mode = overrides.mode.unwrap_or(drawn_mode);
        let constrained = requested_mode == ModuleRankingMode::Thompson && !has_history;
        let effective_mode = if constrained {
            ModuleRankingMode::Mean
        } else {
            requested_mode
        };
        if constrained && overrides.mode.is_some() {
            tracing::warn!(
                "Issue #2630: Thompson module ranking was requested, but moduleOutcomeTracker has \
                 no verified attempts, so this run uses the current ranking"
            );
        }
        let mode = SettingJson {
            requested: requested_mode.as_str().to_string(),
            effective: effective_mode.as_str().to_string(),
            source: if constrained {
                SettingSource::Constrained
            } else {
                source_of(overrides.mode.is_some())
            },
        };
        let requested_mixing = overrides.mixing.unwrap_or(drawn_mixing);
        let sampling = effective_mode == ModuleRankingMode::Thompson;
        let mixing = SettingJson {
            requested: requested_mixing,
            effective: if sampling { requested_mixing } else { 0.0 },
            source: if sampling {
                source_of(overrides.mixing.is_some())
            } else {
                SettingSource::Inapplicable
            },
        };

        let inputs = run_inputs(input);
        let record = ModuleRankingRecordJson {
            experiment: "module-ranking".to_string(),
            version: VERSION,
            run_id: run_id(seed, &mode, &mixing, &inputs),
            seed: seed_json,
            enabled: mixing.effective > 0.0,
            mode,
            mixing,
            constraint: constrained.then(|| "noUsableHistory".to_string()),
            inputs,
            budget: BudgetJson {
                max_synapse_candidates: input.max_synapse_candidates,
                analysis_deadline_ms: input.analysis_deadline_ms,
            },
            elapsed_ms: 0,
            status: RunStatus::RankingNotReached,
            timed_out: false,
            contributed: false,
            stages: StageCountsJson::default(),
            modules: BTreeMap::new(),
            cuts: Vec::new(),
            shortlist: Vec::new(),
        };
        Self {
            started: Instant::now(),
            seed,
            annotates: has_history && !opted_out,
            ranking_began: false,
            record,
            proposed_by: HashMap::new(),
            entered: HashSet::new(),
            control_order: Vec::new(),
        }
    }

    /// Take the history the control ranks with, and draw every module's sample.
    ///
    /// Called once, before the first cut, with the tracker as it stood at the
    /// start of the run. Outcomes the run records later do not move a draw.
    pub fn begin_ranking(&mut self, tracker: &ModuleOutcomeTracker) {
        self.ranking_began = true;
        for (name, stats) in tracker.all_stats() {
            self.add_module(name, stats);
        }
    }

    /// Whether samples take part in this run's ranking.
    #[must_use]
    pub fn enabled(&self) -> bool {
        self.record.enabled
    }

    /// The record so far.
    #[must_use]
    pub fn record(&self) -> &ModuleRankingRecordJson {
        &self.record
    }

    /// Note a module's proposals, before any of them is filtered.
    pub(crate) fn note_generated(&mut self, module: &str, count: usize) {
        self.record.stages.generated += count;
        self.module_mut(module).generated += count;
    }

    /// Note the candidates a module sends into the ranking.
    pub(crate) fn note_ranked(
        &mut self,
        module: &str,
        candidates: &[CoordinatedStructuralCandidateJson],
    ) {
        self.record.stages.ranked += candidates.len();
        self.module_mut(module).ranked += candidates.len();
        for candidate in candidates {
            self.proposed_by
                .entry(candidate_id(candidate))
                .or_insert_with(|| module.to_string());
        }
    }

    /// Choose which `keep` candidates of `pool` survive a cut, in pool order.
    ///
    /// The control keeps the first `keep`: the pool is in gain order, or, in a
    /// deadline run, in arrival order. The treatment weighs the same measure, so
    /// a candidate moves only by as much as its module's weight differs from its
    /// neighbours'. In a deadline run that measure is `1 / position`.
    pub(crate) fn cut(
        &mut self,
        stage: &str,
        pool: Vec<CoordinatedStructuralCandidateJson>,
        keep: usize,
        in_gain_order: bool,
    ) -> Vec<CoordinatedStructuralCandidateJson> {
        let size = pool.len();
        let mut cut = CutJson {
            stage: stage.to_string(),
            pool: size,
            kept: keep.min(size),
            entered: Vec::new(),
            displaced: Vec::new(),
        };
        let priorities: Vec<f64> = pool
            .iter()
            .enumerate()
            .map(|(position, candidate)| {
                let measure = if in_gain_order {
                    f64::from(candidate.expected_creature_score_gain)
                } else {
                    1.0 / usize_to_f64(position + 1)
                };
                measure * self.weight(self.module_of(candidate).as_deref(), 1.0)
            })
            .collect();
        let mut order: Vec<usize> = (0..size).collect();
        order.sort_by(|a, b| priorities[*b].total_cmp(&priorities[*a]));
        let mut survives = vec![false; size];
        for index in order.into_iter().take(keep) {
            survives[index] = true;
        }
        for (index, candidate) in pool.iter().enumerate() {
            match (index < keep, survives[index]) {
                (false, true) => cut.entered.push(candidate_id(candidate)),
                (true, false) => cut.displaced.push(candidate_id(candidate)),
                _ => {}
            }
        }
        self.entered.extend(cut.entered.iter().cloned());
        self.record.cuts.push(cut);
        pool.into_iter()
            .zip(survives)
            .filter_map(|(candidate, survives)| survives.then_some(candidate))
            .collect()
    }

    /// Record a cut made by the control.
    pub(crate) fn note_control_cut(&mut self, stage: &str, pool: usize, kept: usize) {
        self.record.cuts.push(CutJson {
            stage: stage.to_string(),
            pool,
            kept,
            entered: Vec::new(),
            displaced: Vec::new(),
        });
    }

    /// The factor that turns a boosted gain into this run's ranking priority.
    ///
    /// The gain already carries `boost`, so the factor swaps the sampled share
    /// in for the same share of the boost instead of adding a second weighting.
    pub(crate) fn rerank_factor(
        &self,
        candidate: &CoordinatedStructuralCandidateJson,
        tracker: &ModuleOutcomeTracker,
    ) -> f64 {
        let boost = tracker.module_boost(comment_module_name(candidate));
        self.weight(self.module_of(candidate).as_deref(), boost) / boost
    }

    /// Record the order the control's rerank gives the same candidates.
    pub(crate) fn note_control_order(&mut self, control: &[CoordinatedStructuralCandidateJson]) {
        self.control_order = control.iter().map(candidate_id).collect();
    }

    /// Complete the record, and note the run on the candidates it returns.
    pub(crate) fn finish(mut self, result: &mut AnalyzeAllResult) -> ModuleRankingRecordJson {
        if let Some(synapse) = result.synapse.as_mut() {
            self.record.timed_out = synapse.metadata.timed_out;
            self.record_shortlist(&synapse.coordinated_structural_candidates);
            if self.annotates {
                for candidate in &mut synapse.coordinated_structural_candidates {
                    let note = self.provenance(candidate);
                    append_provenance(candidate, &note);
                }
            }
        }
        self.record.status = match (self.ranking_began, self.record.shortlist.is_empty()) {
            (false, _) => RunStatus::RankingNotReached,
            (true, true) => RunStatus::NoCandidates,
            (true, false) => RunStatus::Completed,
        };
        self.close()
    }

    /// Complete the record of a run that returned an error.
    pub(crate) fn fail(mut self) -> ModuleRankingRecordJson {
        self.record.status = RunStatus::Failed;
        self.close()
    }

    fn close(mut self) -> ModuleRankingRecordJson {
        self.record.elapsed_ms =
            u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.record
    }

    fn record_shortlist(&mut self, returned: &[CoordinatedStructuralCandidateJson]) {
        let ids: Vec<String> = returned.iter().map(candidate_id).collect();
        let returned_ids: HashSet<&str> = ids.iter().map(String::as_str).collect();
        let mut control_ranks: HashMap<&str, usize> = HashMap::new();
        for id in self.control_order.iter().map(String::as_str) {
            if returned_ids.contains(id) {
                let next = control_ranks.len();
                control_ranks.entry(id).or_insert(next);
            }
        }
        let shortlist: Vec<ShortlistEntryJson> = returned
            .iter()
            .zip(&ids)
            .enumerate()
            .map(|(rank, (candidate, id))| ShortlistEntryJson {
                candidate_id: id.clone(),
                module: self.module_of(candidate),
                control_rank: control_ranks.get(id.as_str()).copied().unwrap_or(rank),
                entered: self.entered.contains(id),
                expected_gain: candidate.expected_creature_score_gain,
            })
            .collect();
        for module in shortlist.iter().filter_map(|entry| entry.module.as_deref()) {
            self.module_mut(module).shortlisted += 1;
        }
        self.record.contributed = shortlist.iter().any(|entry| entry.entered);
        self.record.stages.shortlisted = shortlist.len();
        self.record.shortlist = shortlist;
    }

    fn provenance(&self, candidate: &CoordinatedStructuralCandidateJson) -> String {
        let id = candidate_id(candidate);
        format!(
            "{PROVENANCE_PREFIX}run={} candidate={id} mode={} mixing={} entered={}",
            self.record.run_id,
            self.record.mode.effective,
            self.record.mixing.effective,
            self.entered.contains(&id),
        )
    }

    /// The module whose history applies to a candidate.
    ///
    /// The comment's name wins when it has history, because the control's boost
    /// looks it up the same way. Otherwise it is the module that proposed it.
    fn module_of(&self, candidate: &CoordinatedStructuralCandidateJson) -> Option<String> {
        let commented = comment_module_name(candidate);
        if self
            .record
            .modules
            .get(commented)
            .is_some_and(|m| m.attempts > 0)
        {
            return Some(commented.to_string());
        }
        self.proposed_by.get(&candidate_id(candidate)).cloned()
    }

    /// Blend a module's sampled weight into the weight the control uses.
    fn weight(&self, module: Option<&str>, current: f64) -> f64 {
        let sample = module
            .and_then(|name| self.record.modules.get(name))
            .and_then(|module| module.sample);
        match sample {
            Some(sample) => {
                let mixing = self.record.mixing.effective;
                (1.0 - mixing) * current + mixing * (2.0 * sample).clamp(0.5, 2.0)
            }
            None => current,
        }
    }

    /// A module's record. One without history draws from the `Beta(1, 1)` prior.
    fn module_mut(&mut self, name: &str) -> &mut ModuleRecordJson {
        if !self.record.modules.contains_key(name) {
            self.add_module(name, &ModuleStats::default());
        }
        self.record
            .modules
            .get_mut(name)
            .expect("the module was just added")
    }

    /// Add a module and draw its sample.
    ///
    /// Each module has its own stream, keyed by name, so the draw does not
    /// depend on which modules came first or on how many there are.
    fn add_module(&mut self, name: &str, stats: &ModuleStats) {
        let (alpha, beta) = stats.posterior();
        let sample = self.enabled().then(|| {
            let context = format!("module:{name}");
            let mut rng = StdRng::seed_from_u64(derive_seed(self.seed, &context, SEED_SALT));
            sample_beta(alpha, beta, &mut rng)
        });
        self.record.modules.insert(
            name.to_string(),
            ModuleRecordJson {
                attempts: stats.attempts,
                successes: stats.successes,
                alpha,
                beta,
                posterior_mean: stats.success_rate(),
                underexplored: (stats.attempts as usize) < MIN_BOOST_SAMPLES,
                sample,
                generated: 0,
                ranked: 0,
                shortlisted: 0,
            },
        );
    }
}

fn source_of(explicit: bool) -> SettingSource {
    if explicit {
        SettingSource::Explicit
    } else {
        SettingSource::Drawn
    }
}

fn run_id(
    seed: u64,
    mode: &SettingJson<String>,
    mixing: &SettingJson<f64>,
    inputs: &RunInputsJson,
) -> String {
    let mut hash = Fnv::new();
    hash.bytes(&VERSION.to_le_bytes());
    hash.bytes(&seed.to_le_bytes());
    hash.text(&mode.effective);
    hash.bytes(&mixing.effective.to_le_bytes());
    hash.text(&inputs.creature_id);
    hash.text(inputs.corpus_id.as_deref().unwrap_or_default());
    hash.id()
}

#[allow(clippy::cast_precision_loss)] // Pool positions are far below 2^52.
fn usize_to_f64(value: usize) -> f64 {
    value as f64
}

#[cfg(test)]
#[path = "module_ranking_tests.rs"]
mod tests;
