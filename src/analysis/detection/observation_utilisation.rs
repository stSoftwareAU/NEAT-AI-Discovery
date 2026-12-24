//! Observation utilisation detection module (Issue #543).
//!
//! Builds on the existing `observation_range.rs` (Issue #398) to generate
//! actionable candidates for input neurons with low effective utilisation.
//!
//! While `observation_range.rs` characterises the effective range and sentinel
//! values as metadata, this module goes further by recommending concrete
//! structural changes: bias adjustments on downstream neurons that compensate
//! for the sentinel-induced offset.
//!
//! ## Detection Approach
//!
//! 1. Reuse the sentinel detection logic from `observation_range.rs`.
//! 2. For inputs where sentinels are detected and utilisation is low,
//!    recommend a bias compensation on each downstream target of the input.
//!
//! ## Candidate Generation
//!
//! When an underutilised observation is found, we recommend one coordinated
//! structural candidate per downstream target. Each candidate carries a single
//! `SetBias` operation that sets the target's absolute bias to its current
//! bias minus (effective centre x weight).

use std::collections::HashMap;
use std::time::SystemTime;

use crate::CreatureJson;
use crate::analysis::utils::deadline_passed;
use crate::types::DiscoverRecord;
use crate::{CoordinatedStructuralCandidateJson, CoordinatedStructuralOpJson};

use super::observation_range;

/// Minimum utilisation ratio to consider an input "underutilised".
/// Below this threshold, the sentinel values occupy too much of the range.
const MAX_UTILISATION_FOR_DETECTION: f32 = 0.80;

/// Result of detecting an underutilised observation.
#[derive(Debug, Clone)]
pub struct UnderutilisedObservation {
    /// UUID of the input neuron.
    pub neuron_uuid: String,
    /// Detected sentinel values.
    pub sentinel_values: Vec<f32>,
    /// Fraction of the full range that is effectively used.
    pub utilisation_ratio: f32,
    /// Minimum of the effective (non-sentinel) range.
    pub effective_min: f32,
    /// Maximum of the effective (non-sentinel) range.
    pub effective_max: f32,
    /// Number of samples analysed.
    pub sample_count: usize,
    /// Estimated improvement from compensating for sentinel values.
    pub estimated_improvement: f32,
    /// Human-readable explanation.
    pub reason: String,
}

/// Detect underutilised observations from recorded samples.
///
/// Uses the sentinel detection from `observation_range.rs` and filters to
/// observations with low utilisation ratios that would benefit from bias compensation.
///
/// # Arguments
/// * `creature` - The creature's network topology (identifies input neurons).
/// * `neuron_records` - List of `(neuron_uuid, records)` tuples; needs the inputs'
///   and the outputs' records.
///
/// # Returns
/// A list of `UnderutilisedObservation` for inputs with sentinel-dominated ranges,
/// sorted by utilisation ratio (lowest first).
pub fn detect_underutilised_observations(
    creature: &CreatureJson,
    neuron_records: &[(String, impl AsRef<[DiscoverRecord]>)],
) -> Vec<UnderutilisedObservation> {
    // Reuse the observation range detection logic
    let ranges = observation_range::detect_observation_ranges(creature, neuron_records);

    let mut results: Vec<UnderutilisedObservation> = ranges
        .into_iter()
        .filter(|r| r.utilisation_ratio < MAX_UTILISATION_FOR_DETECTION)
        .map(|r| {
            let sentinel_desc = r
                .sentinel_values
                .iter()
                .map(|v| format!("{v:.1}"))
                .collect::<Vec<_>>()
                .join(", ");

            let estimated_improvement = (1.0 - r.utilisation_ratio) * 0.005;

            UnderutilisedObservation {
                neuron_uuid: r.neuron_uuid,
                sentinel_values: r.sentinel_values,
                utilisation_ratio: r.utilisation_ratio,
                effective_min: r.effective_min,
                effective_max: r.effective_max,
                sample_count: r.sample_count,
                estimated_improvement,
                reason: format!(
                    "Utilisation {:.0}% — sentinel value(s) [{}] occupy significant range fraction",
                    r.utilisation_ratio * 100.0,
                    sentinel_desc,
                ),
            }
        })
        .collect();

    // Sort by utilisation ratio ascending (most underutilised first)
    results.sort_by(|a, b| a.utilisation_ratio.total_cmp(&b.utilisation_ratio));

    results
}

/// Convert underutilised observation results to coordinated structural candidates.
///
/// For each underutilised input, recommends a bias adjustment on downstream
/// synapses to centre the effective range around zero, improving gradient flow.
/// Each target keeps the first matching synapse weight, including when duplicate
/// source-target synapses are present.
///
/// `SetBias` is absolute, so the emitted bias is the target's current bias plus
/// the compensation. Targets absent from `creature.neurons` are skipped, because
/// no absolute bias can be computed for them.
pub fn observation_utilisation_to_coordinated_candidates(
    observations: &[UnderutilisedObservation],
    creature: &CreatureJson,
) -> Vec<CoordinatedStructuralCandidateJson> {
    observation_utilisation_to_coordinated_candidates_with_deadline(observations, creature, &None)
        .candidates
}

/// Why observation candidate conversion stopped early.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ObservationUtilisationStop {
    /// The analysis deadline elapsed or cancellation was requested.
    DeadlinePassed,
}

/// Candidates produced by a deadline-aware observation conversion.
#[derive(Debug, Clone)]
pub(crate) struct ObservationUtilisationScan {
    /// Candidates completed before the scan stopped.
    pub(crate) candidates: Vec<CoordinatedStructuralCandidateJson>,
    /// Set when the deadline or cancellation stopped the scan.
    pub(crate) stop: Option<ObservationUtilisationStop>,
}

/// Deadline-aware conversion used by the discovery dispatcher.
///
/// Topology construction is linear in the synapse count. Deadline checks run
/// before preprocessing, periodically while indexing synapses, per observation,
/// and periodically while processing high-fan-out inputs. Candidates completed
/// before a stop remain in the result.
pub(crate) fn observation_utilisation_to_coordinated_candidates_with_deadline(
    observations: &[UnderutilisedObservation],
    creature: &CreatureJson,
    deadline: &Option<SystemTime>,
) -> ObservationUtilisationScan {
    observation_utilisation_to_coordinated_candidates_observed(
        observations,
        creature,
        deadline,
        || {},
    )
}

const DEADLINE_CHECK_INTERVAL: usize = 64;

fn observation_utilisation_to_coordinated_candidates_observed(
    observations: &[UnderutilisedObservation],
    creature: &CreatureJson,
    deadline: &Option<SystemTime>,
    mut on_synapse: impl FnMut(),
) -> ObservationUtilisationScan {
    let mut candidates = Vec::new();
    if deadline_passed(deadline) {
        return ObservationUtilisationScan {
            candidates,
            stop: Some(ObservationUtilisationStop::DeadlinePassed),
        };
    }

    // Keep an ordered edge list for output ordering and a first-weight index to
    // preserve the previous duplicate-synapse behaviour.
    let mut outgoing: HashMap<&str, Vec<(&str, f32)>> = HashMap::new();
    let mut first_weights: HashMap<(&str, &str), f32> = HashMap::new();
    // Neuron uuid -> current bias, so SetBias can carry the target's bias forward.
    // First occurrence wins, matching the synapse index.
    let mut biases: HashMap<&str, f32> = HashMap::new();
    for neuron in &creature.neurons {
        biases.entry(neuron.uuid.as_str()).or_insert(neuron.bias);
    }
    for (index, synapse) in creature.synapses.iter().enumerate() {
        if index % DEADLINE_CHECK_INTERVAL == 0 && deadline_passed(deadline) {
            return ObservationUtilisationScan {
                candidates,
                stop: Some(ObservationUtilisationStop::DeadlinePassed),
            };
        }
        on_synapse();
        let from = synapse.from_uuid.as_str();
        let to = synapse.to_uuid.as_str();
        let weight = *first_weights.entry((from, to)).or_insert(synapse.weight);
        outgoing.entry(from).or_default().push((to, weight));
    }

    for obs in observations {
        if deadline_passed(deadline) {
            return ObservationUtilisationScan {
                candidates,
                stop: Some(ObservationUtilisationStop::DeadlinePassed),
            };
        }
        let Some(downstream_targets) = outgoing.get(obs.neuron_uuid.as_str()) else {
            continue;
        };

        // Compute a bias offset to centre the effective range
        let effective_centre = (obs.effective_min + obs.effective_max) / 2.0;

        // For each downstream target, recommend adjusting the target's bias
        // to compensate for the sentinel-induced offset
        for (index, &(target_uuid, current_weight)) in downstream_targets.iter().enumerate() {
            if index % DEADLINE_CHECK_INTERVAL == 0 && deadline_passed(deadline) {
                return ObservationUtilisationScan {
                    candidates,
                    stop: Some(ObservationUtilisationStop::DeadlinePassed),
                };
            }

            if current_weight.abs() < 1e-8 {
                continue;
            }

            // The bias adjustment compensates for the sentinel offset
            // When sentinel values are present, the mean input shifts
            let bias_compensation = -effective_centre * current_weight;

            if bias_compensation.abs() < 1e-6 {
                continue;
            }

            // Targets absent from creature.neurons have no current bias to build on, so skip them.
            let Some(&current_bias) = biases.get(target_uuid) else {
                continue;
            };

            // SetBias is absolute: emit the current bias plus the compensation, not the compensation alone.
            candidates.push(CoordinatedStructuralCandidateJson {
                remove_neuron_compensation: None,
                constant_neuron_bias_fold: None,
                operations: vec![CoordinatedStructuralOpJson::SetBias {
                    neuron_uuid: target_uuid.to_string(),
                    bias: current_bias + bias_compensation,
                }],
                expected_creature_score_gain: obs.estimated_improvement,
                comment: Some(format!(
                    "Observation utilisation (Issue #543): {} has sentinel value(s), \
                     adjust bias on {} to compensate for effective centre offset {:.3}. {}",
                    obs.neuron_uuid, target_uuid, effective_centre, obs.reason,
                )),
            });
        }
    }

    ObservationUtilisationScan {
        candidates,
        stop: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::utils::deadline_override::DeadlineOverrideGuard;
    use crate::{NeuronJson, SynapseJson};

    fn make_creature() -> CreatureJson {
        CreatureJson {
            neurons: vec![
                NeuronJson {
                    uuid: "input-0".to_string(),
                    neuron_type: "input".to_string(),
                    squash: "IDENTITY".to_string(),
                    bias: 0.0,
                },
                NeuronJson {
                    uuid: "output-0".to_string(),
                    neuron_type: "output".to_string(),
                    squash: "TANH".to_string(),
                    bias: 0.0,
                },
            ],
            synapses: vec![SynapseJson {
                from_uuid: "input-0".to_string(),
                to_uuid: "output-0".to_string(),
                weight: 0.5,
                synapse_type: None,
            }],
            input: 1,
            output: 1,
        }
    }

    #[test]
    fn test_empty_records_returns_empty() {
        let creature = make_creature();
        let records: Vec<(String, Vec<DiscoverRecord>)> = vec![];
        let result = detect_underutilised_observations(&creature, &records);
        assert!(result.is_empty());
    }

    #[test]
    fn test_conversion_produces_set_bias() {
        let creature = make_creature();
        let obs = vec![UnderutilisedObservation {
            neuron_uuid: "input-0".to_string(),
            sentinel_values: vec![-1.0],
            utilisation_ratio: 0.3,
            effective_min: 0.2,
            effective_max: 0.8,
            sample_count: 50,
            estimated_improvement: 0.005,
            reason: "Test".to_string(),
        }];

        let candidates = observation_utilisation_to_coordinated_candidates(&obs, &creature);
        assert!(!candidates.is_empty());

        // Should have a SetBias operation targeting the downstream neuron
        match &candidates[0].operations[0] {
            CoordinatedStructuralOpJson::SetBias { neuron_uuid, .. } => {
                assert_eq!(neuron_uuid, "output-0");
            }
            other => panic!("Expected SetBias, got {other:?}"),
        }
    }

    fn star_fixture(size: usize) -> (CreatureJson, Vec<UnderutilisedObservation>) {
        let mut creature = make_creature();
        creature.neurons.truncate(1);
        creature.synapses = (0..size)
            .map(|index| SynapseJson {
                from_uuid: "input-0".to_string(),
                to_uuid: format!("output-{index}"),
                weight: 0.5,
                synapse_type: None,
            })
            .collect();
        creature.neurons.extend((0..size).map(|index| NeuronJson {
            uuid: format!("output-{index}"),
            neuron_type: "output".to_string(),
            squash: "TANH".to_string(),
            bias: 0.0,
        }));
        creature.output = size;
        let observations = vec![UnderutilisedObservation {
            neuron_uuid: "input-0".to_string(),
            sentinel_values: vec![-1.0],
            utilisation_ratio: 0.3,
            effective_min: 0.2,
            effective_max: 0.8,
            sample_count: 50,
            estimated_improvement: 0.005,
            reason: "test".to_string(),
        }];
        (creature, observations)
    }

    #[test]
    fn issue_2379_observation_topology_work_grows_linearly_and_scans_the_fan_out() {
        let mut work = Vec::new();
        for size in [32, 128] {
            let (creature, observations) = star_fixture(size);
            let mut visits = 0;
            let scan = observation_utilisation_to_coordinated_candidates_observed(
                &observations,
                &creature,
                &None,
                || visits += 1,
            );
            assert_eq!(scan.stop, None);
            assert_eq!(
                scan.candidates.len(),
                size,
                "every fan-out target is reached"
            );
            work.push(visits);
        }
        assert_eq!(work, vec![32, 128]);
        assert_eq!(work[1], work[0] * 4);
    }

    #[test]
    fn issue_2379_observation_deadline_stops_before_work_and_during_fan_out() {
        let (creature, observations) = star_fixture(130);
        {
            let _guard = DeadlineOverrideGuard::with_sequence(vec![true]);
            let mut visits = 0;
            let scan = observation_utilisation_to_coordinated_candidates_observed(
                &observations,
                &creature,
                &None,
                || visits += 1,
            );
            assert_eq!(scan.stop, Some(ObservationUtilisationStop::DeadlinePassed));
            assert_eq!(visits, 0, "the pre-work cancellation check must run first");
        }
        {
            // Preprocessing checks at indices 0, 64 and 128, followed by the
            // observation check, then fan-out checks at targets 0 and 64.
            let _guard = DeadlineOverrideGuard::with_sequence(vec![
                false, false, false, false, false, false, true,
            ]);
            let scan = observation_utilisation_to_coordinated_candidates_with_deadline(
                &observations,
                &creature,
                &None,
            );
            assert_eq!(scan.stop, Some(ObservationUtilisationStop::DeadlinePassed));
            assert_eq!(scan.candidates.len(), 64, "completed targets are retained");
        }
    }

    fn observation_with_range(
        neuron_uuid: &str,
        effective_min: f32,
        effective_max: f32,
    ) -> UnderutilisedObservation {
        UnderutilisedObservation {
            neuron_uuid: neuron_uuid.to_string(),
            sentinel_values: vec![-1.0],
            utilisation_ratio: 0.3,
            effective_min,
            effective_max,
            sample_count: 50,
            estimated_improvement: 0.005,
            reason: "Test".to_string(),
        }
    }

    fn set_bias_value(candidate: &CoordinatedStructuralCandidateJson) -> f32 {
        match &candidate.operations[0] {
            CoordinatedStructuralOpJson::SetBias { bias, .. } => *bias,
            other => panic!("Expected SetBias, got {other:?}"),
        }
    }

    #[test]
    fn test_set_bias_carries_current_bias_forward() {
        let mut creature = make_creature();
        // neurons[1] is output-0, the target of input-0.
        creature.neurons[1].bias = 0.1;
        // centre 0.6 * weight 0.5 => compensation -0.3, so the absolute bias is 0.1 - 0.3 = -0.2.
        let obs = vec![observation_with_range("input-0", 0.4, 0.8)];

        let candidates = observation_utilisation_to_coordinated_candidates(&obs, &creature);
        assert_eq!(candidates.len(), 1);
        match &candidates[0].operations[0] {
            CoordinatedStructuralOpJson::SetBias { neuron_uuid, bias } => {
                assert_eq!(neuron_uuid, "output-0");
                assert!(
                    (bias - -0.2).abs() < 1e-6,
                    "expected current bias + compensation = -0.2, got {bias}"
                );
                assert!(
                    (bias - -0.3).abs() > 1e-6,
                    "SetBias must not be the bare compensation, got {bias}"
                );
            }
            other => panic!("Expected SetBias, got {other:?}"),
        }
    }

    #[test]
    fn test_set_bias_is_per_observation_for_a_shared_target() {
        let mut creature = make_creature();
        // neurons[1] is output-0, shared by both inputs.
        creature.neurons[1].bias = 0.1;
        creature.neurons.push(NeuronJson {
            uuid: "input-1".to_string(),
            neuron_type: "input".to_string(),
            squash: "IDENTITY".to_string(),
            bias: 0.0,
        });
        creature.synapses.push(SynapseJson {
            from_uuid: "input-1".to_string(),
            to_uuid: "output-0".to_string(),
            weight: 0.5,
            synapse_type: None,
        });
        creature.input = 2;
        // input-0: centre 0.6 * 0.5 => -0.3, so 0.1 - 0.3 = -0.2.
        // input-1: centre 0.2 * 0.5 => -0.1, so 0.1 - 0.1 = 0.0.
        let obs = vec![
            observation_with_range("input-0", 0.4, 0.8),
            observation_with_range("input-1", 0.0, 0.4),
        ];

        let candidates = observation_utilisation_to_coordinated_candidates(&obs, &creature);
        assert_eq!(candidates.len(), 2);
        let values: Vec<f32> = candidates.iter().map(set_bias_value).collect();
        assert!(
            (values[0] - -0.2).abs() < 1e-6,
            "input-0 candidate expected -0.2, got {}",
            values[0]
        );
        assert!(
            values[1].abs() < 1e-6,
            "input-1 candidate expected 0.0, got {}",
            values[1]
        );
    }

    #[test]
    fn test_target_missing_from_neurons_is_skipped() {
        let mut creature = make_creature();
        // Point the only synapse at a uuid that is not in creature.neurons.
        creature.synapses[0].to_uuid = "missing-0".to_string();
        let obs = vec![observation_with_range("input-0", 0.4, 0.8)];

        let candidates = observation_utilisation_to_coordinated_candidates(&obs, &creature);
        assert!(candidates.is_empty(), "got {} candidates", candidates.len());
    }
}
