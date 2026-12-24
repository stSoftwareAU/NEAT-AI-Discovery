//! Discovery experiments: settings drawn once per run, and what they did.
//!
//! A **run** is one top-level [`analyze_all`](crate::analysis::analyze_all)
//! call. Each experiment resolves its settings before any work starts, shares
//! them unchanged across every module and thread, and returns one record on
//! every path out of the run, including the control arm and an early exit.
//!
//! This module holds what the experiments share: the run seed, the input
//! identity, stable candidate IDs and the provenance note added to returned
//! candidates. Each experiment has its own submodule:
//!
//! - [`module_ranking`]: Thompson sampling in the module-history ranking
//!   (Issue #2630).
//! - [`evidence_fusion`]: evidence fusion as an alternative to the TANH fan-in
//!   (Issue #2631).

pub mod evidence_fusion;
pub mod module_ranking;
mod thompson;

use crate::ffi_types::{AnalyzeAllInput, CoordinatedStructuralCandidateJson};
use crate::{CoordinatedStructuralOpJson, CreatureJson};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::time::Duration;

/// Run records returned as `experiments` on the analysis response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiscoveryExperimentsJson {
    /// Module-history ranking (Issue #2630).
    pub module_ranking: module_ranking::ModuleRankingRecordJson,
    /// Evidence fusion against the TANH fan-in (Issue #2631).
    pub evidence_fusion: evidence_fusion::EvidenceFusionRecordJson,
}

/// Where a setting's value came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SettingSource {
    /// Set by the operator.
    Explicit,
    /// Unset, so drawn from the documented options for this run.
    Drawn,
    /// Requested, but this run could not honour it; the effective value differs.
    Constrained,
    /// Has no effect given the other settings.
    Inapplicable,
}

/// One setting: what was asked for or drawn, and what the run used.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SettingJson<T> {
    pub requested: T,
    pub effective: T,
    pub source: SettingSource,
}

/// The seed every experiment in a run derives its own stream from.
///
/// Serialised as a string because a JavaScript number cannot hold every `u64`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunSeedJson {
    pub value: String,
    pub source: SettingSource,
}

/// What the run analysed, so two records can be matched as a pair.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RunInputsJson {
    /// Hash of the starting creature.
    pub creature_id: String,
    /// Hash of the recorded corpus' length and Parquet footer. Absent when the
    /// file could not be read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corpus_id: Option<String>,
}

/// The limits the run worked within. Every arm gets the same ones.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BudgetJson {
    pub max_synapse_candidates: Option<usize>,
    pub analysis_deadline_ms: Option<u64>,
}

/// What every experiment in one run shares: its seed, inputs and budget.
#[derive(Debug, Clone)]
pub struct RunContext {
    seed: u64,
    seed_json: RunSeedJson,
    inputs: RunInputsJson,
    budget: BudgetJson,
}

impl RunContext {
    /// Fix the seed and identify the inputs, once per run.
    #[must_use]
    pub fn new(input: &AnalyzeAllInput) -> Self {
        let (seed, seed_json) = run_seed(input.random_seed);
        Self {
            seed,
            seed_json,
            inputs: run_inputs(input),
            budget: BudgetJson {
                max_synapse_candidates: input.max_synapse_candidates,
                analysis_deadline_ms: input.analysis_deadline_ms,
            },
        }
    }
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

/// The verdicts that belong to a run, by candidate ID. The first one wins.
fn verdicts_for<'a>(
    run_id: &str,
    outcomes: &'a [VerifiedOutcome],
) -> HashMap<&'a str, &'a VerifiedOutcome> {
    let mut verdicts: HashMap<&str, &VerifiedOutcome> = HashMap::new();
    for outcome in outcomes.iter().filter(|o| o.run_id == run_id) {
        verdicts.entry(&outcome.candidate_id).or_insert(outcome);
    }
    verdicts
}

/// The seed for this run: the caller's `randomSeed`, or a fresh one.
///
/// A fresh seed is only used by the experiments. It is **not** passed back into
/// `randomSeed`, so the other random streams behave as they did before.
fn run_seed(requested: Option<u64>) -> (u64, RunSeedJson) {
    let (value, source) = match requested {
        Some(seed) => (seed, SettingSource::Explicit),
        None => (rand::random::<u64>(), SettingSource::Drawn),
    };
    let json = RunSeedJson {
        value: value.to_string(),
        source,
    };
    (value, json)
}

/// Bytes hashed from the end of the Parquet file, where its footer is.
const CORPUS_TAIL_BYTES: u64 = 4096;

fn run_inputs(input: &AnalyzeAllInput) -> RunInputsJson {
    RunInputsJson {
        creature_id: creature_id(&input.creature),
        corpus_id: corpus_id(&input.parquet_file),
    }
}

fn creature_id(creature: &CreatureJson) -> String {
    let mut hash = Fnv::new();
    for neuron in &creature.neurons {
        hash.text(&neuron.uuid);
        hash.text(&neuron.neuron_type);
        hash.text(&neuron.squash);
        hash.weight(neuron.bias);
    }
    for synapse in &creature.synapses {
        hash.text(&synapse.from_uuid);
        hash.text(&synapse.to_uuid);
        hash.weight(synapse.weight);
    }
    hash.id()
}

fn corpus_id(path: &str) -> Option<String> {
    let mut file = std::fs::File::open(path).ok()?;
    let length = file.metadata().ok()?.len();
    file.seek(SeekFrom::Start(length.saturating_sub(CORPUS_TAIL_BYTES)))
        .ok()?;
    let mut tail = Vec::new();
    file.take(CORPUS_TAIL_BYTES).read_to_end(&mut tail).ok()?;
    let mut hash = Fnv::new();
    hash.bytes(&length.to_le_bytes());
    hash.bytes(&tail);
    Some(hash.id())
}

/// A stable ID for a candidate, from the operations it would apply.
///
/// The comment, the predicted gain and the compensation fields are left out, so
/// the ID does not change as the pipeline rescores or annotates the candidate.
#[must_use]
pub fn candidate_id(candidate: &CoordinatedStructuralCandidateJson) -> String {
    use CoordinatedStructuralOpJson as Op;
    let mut hash = Fnv::new();
    for op in &candidate.operations {
        match op {
            Op::RemoveSynapse {
                from_neuron_uuid,
                to_neuron_uuid,
            } => hash.op(0, &[from_neuron_uuid, to_neuron_uuid], None),
            Op::AddSynapse {
                from_neuron_uuid,
                to_neuron_uuid,
                weight,
            } => hash.op(1, &[from_neuron_uuid, to_neuron_uuid], Some(*weight)),
            Op::AddNeuron {
                neuron_uuid,
                neuron_type,
                squash,
                bias,
                insert_before_neuron_uuid,
            } => hash.op(
                2,
                &[
                    neuron_uuid,
                    neuron_type,
                    squash,
                    insert_before_neuron_uuid.as_deref().unwrap_or_default(),
                ],
                Some(*bias),
            ),
            Op::RemoveNeuron { neuron_uuid } => hash.op(3, &[neuron_uuid], None),
            Op::ChangeSquash {
                neuron_uuid,
                squash,
            } => hash.op(4, &[neuron_uuid, squash], None),
            Op::SetBias { neuron_uuid, bias } => hash.op(5, &[neuron_uuid], Some(*bias)),
            Op::SetWeight {
                from_neuron_uuid,
                to_neuron_uuid,
                weight,
            } => hash.op(6, &[from_neuron_uuid, to_neuron_uuid], Some(*weight)),
        }
    }
    hash.id()
}

/// Append an experiment note to a candidate's comment.
///
/// The note goes last, after ` | `, so consumers that read the module name from
/// the start of the comment still find it.
fn append_provenance(candidate: &mut CoordinatedStructuralCandidateJson, note: &str) {
    let comment = candidate.comment.as_deref().unwrap_or("unknown");
    candidate.comment = Some(format!("{comment} | {note}"));
}

/// Read `(run ID, candidate ID)` out of the note that starts with `prefix`.
///
/// A candidate can carry one note per experiment, so every segment is searched.
fn parse_note<'a>(comment: &'a str, prefix: &str) -> Option<(&'a str, &'a str)> {
    let note = comment
        .split(" | ")
        .find_map(|segment| segment.strip_prefix(prefix))?;
    let mut fields = note.split(' ');
    let run = fields.next()?.strip_prefix("run=")?;
    let candidate = fields.next()?.strip_prefix("candidate=")?;
    Some((run, candidate))
}

fn whole_ms(elapsed: Duration) -> u64 {
    u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
}

fn source_of(explicit: bool) -> SettingSource {
    if explicit {
        SettingSource::Explicit
    } else {
        SettingSource::Drawn
    }
}

/// 64-bit FNV-1a. Rust's own hasher is randomised between processes.
struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn bytes(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 = (self.0 ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }

    /// Hash a string and a terminator, so `("ab", "c")` differs from `("a", "bc")`.
    fn text(&mut self, text: &str) {
        self.bytes(text.as_bytes());
        self.bytes(&[0xff]);
    }

    fn weight(&mut self, weight: f32) {
        self.bytes(&weight.to_bits().to_le_bytes());
    }

    fn op(&mut self, tag: u8, texts: &[&str], weight: Option<f32>) {
        self.bytes(&[tag]);
        for text in texts {
            self.text(text);
        }
        if let Some(weight) = weight {
            self.weight(weight);
        }
    }

    fn id(&self) -> String {
        format!("{:016x}", self.0)
    }
}
