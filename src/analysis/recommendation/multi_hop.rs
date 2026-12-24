//! Multi-hop candidate analysis module (Issue #230).
//!
//! Current discovery only considers single-hop improvements (adding one synapse or neuron).
//! For deep networks, multi-hop improvements (adding a path of 2-3 connections) may be more
//! effective. This module analyses intermediate neurons to find deeper structural improvements.
//!
//! See `docs/DISCOVERY_TYPES.md` § "Multi-Hop Candidate Analysis" for full documentation.
//!
//! ## Detection Method
//!
//! 1. **Identify target neurons with errors**: Focus on output and hidden neurons that have
//!    recorded errors.
//! 2. **Find correlated intermediates**: For each target, find neurons whose activation
//!    correlates with the target's error but are not directly connected.
//! 3. **Build multi-hop paths**: Chain source → intermediate(s) → target paths where each
//!    hop has a correlation-based improvement estimate.
//! 4. **Prune aggressively**: Limit depth to 3 hops max, filter by correlation threshold,
//!    and skip already-connected pairs.
//!
//! ## Recommended Actions
//!
//! When multi-hop opportunities are detected, we recommend:
//! 1. **Add bypass synapse**: Connect the best source directly to the target.
//! 2. **Add relay neuron**: Insert a new hidden neuron along the path to relay information.
//!
//! These are emitted as `CoordinatedStructuralCandidateJson` with `AddNeuron` and/or
//! `AddSynapse` operations.

#![allow(clippy::cast_precision_loss)] // Intentional numeric casts for GPU/neural network computation (Issue #873)
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::analysis::detection::helpers::{
    build_record_map, existing_neuron_uuids, first_free_neuron_uuid,
};
use crate::analysis::detection::stats::pearson_correlation_activations;
use crate::analysis::utils::deadline_passed;
use crate::analysis::utils::top_k::select_top_k_by;
use crate::types::DiscoverRecord;
use crate::{CoordinatedStructuralCandidateJson, CoordinatedStructuralOpJson, CreatureJson};
use std::time::SystemTime;

/// Maximum path length (number of nodes) for multi-hop analysis.
/// A path of 4 nodes = 3 hops. Deeper paths have diminishing returns and exponential cost.
const MAX_PATH_LENGTH: usize = 4;

// MIN_SAMPLES_FOR_CORRELATION moved to constants.rs (Issue #424)
use crate::analysis::constants::MIN_DISCOVERY_SAMPLE_COUNT as MIN_SAMPLES_FOR_CORRELATION;

/// Minimum absolute Pearson correlation between a neuron's activation and a target's
/// error to consider the neuron as a useful intermediate.
const CORRELATION_THRESHOLD: f32 = 0.3;

/// Maximum number of intermediate candidates to consider per target neuron.
/// Controls combinatorial explosion.
const MAX_INTERMEDIATES_PER_TARGET: usize = 10;

/// Maximum total candidates returned to limit computational cost.
const MAX_TOTAL_CANDIDATES: usize = 50;

/// A multi-hop candidate describing a path of neurons that could improve the target.
#[derive(Debug, Clone)]
pub struct MultiHopCandidate {
    /// Ordered path of neuron UUIDs: [source, intermediate1, ..., target].
    pub path: Vec<String>,
    /// Estimated creature score improvement from adding this path.
    pub estimated_improvement: f32,
    /// Mean correlation strength along the path.
    pub correlation_strength: f32,
}

/// Detect multi-hop candidates by finding neurons whose activations correlate with
/// target errors but are not directly connected.
///
/// # Arguments
/// * `creature` - The creature's network topology (neurons and synapses).
/// * `neuron_records` - List of `(neuron_uuid, records)` tuples with recorded
///   activations and errors.
/// * `deadline` - Discovery deadline (Issue #2183). Checked before each target and
///   each source scored for it (Issue #2635); once it passes, or global cancellation is
///   requested, the scan stops and returns the candidates found so far, logging a
///   warning.
///
/// # Returns
/// A list of `MultiHopCandidate` sorted by estimated improvement (best first).
pub fn detect_multi_hop_candidates(
    creature: &CreatureJson,
    neuron_records: &[(String, impl AsRef<[DiscoverRecord]>)],
    deadline: &Option<SystemTime>,
) -> Vec<MultiHopCandidate> {
    if neuron_records.is_empty() {
        return Vec::new();
    }

    // Build topology: existing synapse connections
    let existing_synapses: HashSet<(&str, &str)> = creature
        .synapses
        .iter()
        .map(|s| (s.from_uuid.as_str(), s.to_uuid.as_str()))
        .collect();

    // Classify neurons by type
    let output_uuids: BTreeSet<&str> = creature
        .neurons
        .iter()
        .filter(|n| n.neuron_type == "output")
        .map(|n| n.uuid.as_str())
        .collect();

    let input_uuids = creature.input_uuids();

    let hidden_uuids: BTreeSet<&str> = creature
        .neurons
        .iter()
        .filter(|n| n.neuron_type == "hidden")
        .map(|n| n.uuid.as_str())
        .collect();

    // Issue #2635: sources are read from their records, so a wide creature does not
    // hold an activation map per input.
    let records_by_uuid = build_record_map(neuron_records);

    // Build per-neuron error-by-obs maps
    let mut error_by_obs: HashMap<&str, HashMap<u32, f32>> = HashMap::new();

    for (uuid, records) in neuron_records {
        let records = records.as_ref();
        let uuid_str = uuid.as_str();
        let mut err_map = HashMap::new();
        for r in records {
            if let Some(&err) = r.errors.first() {
                err_map.insert(r.obs_index, err);
            }
        }
        if !err_map.is_empty() {
            error_by_obs.insert(uuid_str, err_map);
        }
    }

    // Find target neurons: output neurons (and potentially hidden neurons) with error data
    let target_uuids: Vec<&str> = output_uuids
        .iter()
        .chain(hidden_uuids.iter())
        .filter(|&&uuid| {
            error_by_obs
                .get(uuid)
                .is_some_and(|e| e.len() >= MIN_SAMPLES_FOR_CORRELATION)
        })
        .copied()
        .collect();

    if target_uuids.is_empty() {
        return Vec::new();
    }

    // Neurons that can serve as intermediates or sources (input + hidden)
    let source_candidate_uuids: Vec<&str> = input_uuids
        .iter()
        .map(String::as_str)
        .chain(hidden_uuids.iter().copied())
        .filter(|uuid| {
            records_by_uuid
                .get(uuid)
                .is_some_and(|r| r.len() >= MIN_SAMPLES_FOR_CORRELATION)
        })
        .collect();

    let mut all_candidates: Vec<MultiHopCandidate> = Vec::new();

    let warn_stopped = |processed: usize| {
        // Issue #2183: stop loudly so a truncated scan never looks complete.
        tracing::warn!(
            detector = "multi-hop",
            processed,
            total = target_uuids.len(),
            "multi-hop scan stopped early (deadline passed or cancelled) — returning partial candidates"
        );
    };

    'targets: for (processed, &target_uuid) in target_uuids.iter().enumerate() {
        if deadline_passed(deadline) {
            warn_stopped(processed);
            break;
        }
        let target_errors = match error_by_obs.get(target_uuid) {
            Some(e) => e,
            None => continue,
        };

        // Find intermediates: neurons whose activation correlates with this target's error
        // but are NOT directly connected to the target.
        let mut intermediates: Vec<(&str, f32)> = Vec::new();

        for &source_uuid in &source_candidate_uuids {
            if deadline_passed(deadline) {
                warn_stopped(processed);
                break 'targets;
            }
            if source_uuid == target_uuid {
                continue;
            }

            // Skip if already directly connected to target
            if existing_synapses.contains(&(source_uuid, target_uuid)) {
                continue;
            }

            let source_records = match records_by_uuid.get(source_uuid) {
                Some(r) => *r,
                None => continue,
            };

            let corr = pearson_correlation_activations(
                source_records,
                target_errors,
                MIN_SAMPLES_FOR_CORRELATION,
            );

            if corr.abs() >= CORRELATION_THRESHOLD {
                intermediates.push((source_uuid, corr));
            }
        }

        // Keep the strongest intermediates by absolute correlation (best first)
        let intermediates = rank_intermediates(intermediates);
        let target_mean_abs_error = compute_mean_abs_error(target_errors);

        // Build two-hop candidates: source → intermediate → target
        for &(intermediate_uuid, corr) in &intermediates {
            // Each one can scan every source again for a three-hop path.
            if deadline_passed(deadline) {
                warn_stopped(processed);
                break 'targets;
            }

            // For a two-hop path, find a source that connects to or correlates
            // with the intermediate
            let estimated_improvement = corr.abs() * target_mean_abs_error * 0.01;

            // Issue #2182: `+inf` and NaN both win `<= 0.0`; reject them explicitly.
            if !estimated_improvement.is_finite() || estimated_improvement <= 0.0 {
                continue;
            }

            // Simple two-hop: just the intermediate directly to target
            all_candidates.push(MultiHopCandidate {
                path: vec![intermediate_uuid.to_string(), target_uuid.to_string()],
                estimated_improvement,
                correlation_strength: corr.abs(),
            });

            // Try to extend to three-hop if path length allows
            if all_candidates.len() < MAX_TOTAL_CANDIDATES && MAX_PATH_LENGTH >= 3 {
                let three_hop_ctx = ThreeHopContext {
                    intermediate_uuid,
                    target_uuid,
                    intermediate_target_corr: corr,
                    source_candidates: &source_candidate_uuids,
                    records_by_uuid: &records_by_uuid,
                    existing_synapses: &existing_synapses,
                    output_uuids: &output_uuids,
                    target_mean_abs_error,
                };
                find_three_hop_extensions(&three_hop_ctx, &mut all_candidates);
            }
        }
    }

    // Drop non-finite gains, then keep the best candidates by estimated improvement
    all_candidates.retain(|c| c.estimated_improvement.is_finite());
    rank_final_candidates(all_candidates)
}

/// Keep the `MAX_INTERMEDIATES_PER_TARGET` strongest intermediates by absolute
/// correlation, best first, with ties in input order (Issue #2615).
fn rank_intermediates(intermediates: Vec<(&str, f32)>) -> Vec<(&str, f32)> {
    select_top_k_by(intermediates, MAX_INTERMEDIATES_PER_TARGET, |a, b| {
        b.1.abs().total_cmp(&a.1.abs())
    })
}

/// Keep the `MAX_TOTAL_CANDIDATES` best candidates by estimated improvement, best
/// first, with ties in input order (Issue #2615).
fn rank_final_candidates(candidates: Vec<MultiHopCandidate>) -> Vec<MultiHopCandidate> {
    select_top_k_by(candidates, MAX_TOTAL_CANDIDATES, |a, b| {
        b.estimated_improvement.total_cmp(&a.estimated_improvement)
    })
}

/// Context for extending two-hop candidates into three-hop candidates.
struct ThreeHopContext<'a> {
    intermediate_uuid: &'a str,
    target_uuid: &'a str,
    intermediate_target_corr: f32,
    source_candidates: &'a [&'a str],
    records_by_uuid: &'a HashMap<&'a str, &'a [DiscoverRecord]>,
    existing_synapses: &'a HashSet<(&'a str, &'a str)>,
    output_uuids: &'a BTreeSet<&'a str>,
    target_mean_abs_error: f32,
}

/// Extend a two-hop candidate (intermediate → target) to a three-hop candidate
/// (source → intermediate → target) by finding sources whose activation correlates
/// with the intermediate's activation.
fn find_three_hop_extensions(ctx: &ThreeHopContext<'_>, candidates: &mut Vec<MultiHopCandidate>) {
    let intermediate_activations: HashMap<u32, f32> =
        match ctx.records_by_uuid.get(ctx.intermediate_uuid) {
            Some(records) => records
                .iter()
                .map(|r| (r.obs_index, r.activation))
                .collect(),
            None => return,
        };

    for &source_uuid in ctx.source_candidates {
        if source_uuid == ctx.intermediate_uuid || source_uuid == ctx.target_uuid {
            continue;
        }

        // Skip output neurons as intermediates
        if ctx.output_uuids.contains(source_uuid) {
            continue;
        }

        // Skip if source already connected to intermediate
        if ctx
            .existing_synapses
            .contains(&(source_uuid, ctx.intermediate_uuid))
        {
            continue;
        }

        // Skip if source already connected to target
        if ctx
            .existing_synapses
            .contains(&(source_uuid, ctx.target_uuid))
        {
            continue;
        }

        let source_records = match ctx.records_by_uuid.get(source_uuid) {
            Some(r) => *r,
            None => continue,
        };

        // Check correlation between source activation and intermediate activation
        let source_intermediate_corr = pearson_correlation_activations(
            source_records,
            &intermediate_activations,
            MIN_SAMPLES_FOR_CORRELATION,
        );

        // Issue #2182: a NaN correlation loses `<` and would be kept.
        if !source_intermediate_corr.is_finite()
            || source_intermediate_corr.abs() < CORRELATION_THRESHOLD
        {
            continue;
        }

        // Combined correlation: geometric mean of the two correlations
        let combined_corr =
            (source_intermediate_corr.abs() * ctx.intermediate_target_corr.abs()).sqrt();

        let estimated_improvement = combined_corr * ctx.target_mean_abs_error * 0.005;

        if !estimated_improvement.is_finite() || estimated_improvement <= 0.0 {
            continue;
        }

        candidates.push(MultiHopCandidate {
            path: vec![
                source_uuid.to_string(),
                ctx.intermediate_uuid.to_string(),
                ctx.target_uuid.to_string(),
            ],
            estimated_improvement,
            correlation_strength: combined_corr,
        });

        if candidates.len() >= MAX_TOTAL_CANDIDATES {
            return;
        }
    }
}

/// Compute mean absolute error from an error-by-obs map.
///
/// Returns `0.0` when the f32 sum overflows (Issue #2182), so the caller's
/// `<= 0.0` gate drops the candidate instead of ranking it at `+inf`. Errors are
/// summed in `obs_index` order so identical runs agree (Issue #2634).
fn compute_mean_abs_error(errors: &HashMap<u32, f32>) -> f32 {
    if errors.is_empty() {
        return 0.0;
    }

    let ordered: BTreeMap<u32, f32> = errors.iter().map(|(&obs, &e)| (obs, e)).collect();
    let sum: f32 = ordered.values().map(|e| e.abs()).sum();
    if !sum.is_finite() {
        return 0.0;
    }
    sum / errors.len() as f32
}

/// Generate a deterministic UUID for a multi-hop relay neuron.
fn multi_hop_relay_uuid(path: &[String], index: usize) -> String {
    let mut key = format!("multi-hop-relay|{index}");
    for uuid in path {
        key.push('|');
        key.push_str(uuid);
    }
    // FNV-1a 64-bit
    let mut hash: u64 = 0xcbf29ce484222325;
    for b in key.as_bytes() {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("mh-{hash:016x}")
}

/// Convert multi-hop candidates into coordinated structural candidates.
///
/// Each candidate produces a coordinated structural operation:
/// - **Two-hop** (source → target): Add a bypass synapse from source to target.
/// - **Three-hop** (source → intermediate → target): Add a relay neuron with
///   synapses from source to relay and relay to target.
///
/// Issue #2499: the creature's existing neuron UUIDs are collected once per call.
/// A relay UUID that names an existing neuron is re-salted (`-1`, `-2`, …) so it is
/// never emitted as a duplicate.
///
/// # Arguments
/// * `candidates` - Detected multi-hop candidates.
/// * `creature` - The creature topology (needed for neuron lookup and placement).
pub fn multi_hop_to_coordinated_candidates(
    candidates: &[MultiHopCandidate],
    creature: &CreatureJson,
) -> Vec<CoordinatedStructuralCandidateJson> {
    let existing = existing_neuron_uuids(creature);

    // Find the first output neuron UUID for insert_before placement
    let first_output_uuid = creature
        .neurons
        .iter()
        .find(|n| n.neuron_type == "output")
        .map(|n| n.uuid.clone());

    let mut results = Vec::new();

    for (idx, candidate) in candidates.iter().enumerate() {
        let path_len = candidate.path.len();

        // Issue #2182: never re-rank a non-finite gain on the way out.
        if path_len < 2 || !candidate.estimated_improvement.is_finite() {
            continue;
        }

        if path_len == 2 {
            // Two-hop: add bypass synapse source → target
            let source = &candidate.path[0];
            let target = &candidate.path[1];

            // Compute weight based on correlation direction
            let weight = if candidate.correlation_strength > 0.0 {
                0.1
            } else {
                -0.1
            };

            results.push(CoordinatedStructuralCandidateJson {
                remove_neuron_compensation: None,
                constant_neuron_bias_fold: None,
                operations: vec![CoordinatedStructuralOpJson::AddSynapse {
                    from_neuron_uuid: source.clone(),
                    to_neuron_uuid: target.clone(),
                    weight,
                }],
                expected_creature_score_gain: candidate.estimated_improvement,
                comment: Some(format!(
                    "Multi-hop bypass: {} → {} (correlation {:.2})",
                    source, target, candidate.correlation_strength
                )),
            });
        } else {
            // Three-hop or more: add relay neuron with synapses
            let source = &candidate.path[0];
            let target = &candidate.path[path_len - 1];

            // Issue #2499: keep the legacy relay UUID when free, else the first free `-salt`.
            let legacy_uuid = multi_hop_relay_uuid(&candidate.path, idx);
            let relay_uuid = first_free_neuron_uuid(&existing, |salt| {
                if salt == 0 {
                    legacy_uuid.clone()
                } else {
                    format!("{legacy_uuid}-{salt}")
                }
            });

            // Determine insert position: before the target or before the first output
            let insert_before = if creature
                .neurons
                .iter()
                .any(|n| n.uuid == *target && n.neuron_type == "output")
            {
                Some(target.clone())
            } else {
                first_output_uuid.clone()
            };

            let operations = vec![
                // Add relay neuron
                CoordinatedStructuralOpJson::AddNeuron {
                    neuron_uuid: relay_uuid.clone(),
                    neuron_type: "hidden".to_string(),
                    squash: "TANH".to_string(),
                    bias: 0.0,
                    insert_before_neuron_uuid: insert_before,
                },
                // Add synapse from source to relay
                CoordinatedStructuralOpJson::AddSynapse {
                    from_neuron_uuid: source.clone(),
                    to_neuron_uuid: relay_uuid.clone(),
                    weight: 0.5,
                },
                // Add synapse from relay to target
                CoordinatedStructuralOpJson::AddSynapse {
                    from_neuron_uuid: relay_uuid,
                    to_neuron_uuid: target.clone(),
                    weight: 0.1,
                },
            ];

            let path_str = candidate.path.join(" → ");
            results.push(CoordinatedStructuralCandidateJson {
                remove_neuron_compensation: None,
                constant_neuron_bias_fold: None,
                operations,
                expected_creature_score_gain: candidate.estimated_improvement,
                comment: Some(format!(
                    "Multi-hop relay: {} (correlation {:.2})",
                    path_str, candidate.correlation_strength
                )),
            });
        }
    }

    // Sort by expected improvement (best first)
    results.sort_by(|a, b| {
        b.expected_creature_score_gain
            .total_cmp(&a.expected_creature_score_gain)
    });

    results
}

// Issue #2615: kept outside the chunk 8b sweep directories with the other
// implementation tests, so the audit ledger covers production files only.
#[cfg(test)]
#[path = "../implementation_tests/issue_2615_multi_hop_ranking_test.rs"]
mod ranking_tests;
