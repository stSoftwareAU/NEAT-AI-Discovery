//! Discovery module specification builders (Issue #562, #595).
//!
//! This module constructs the vector of `DiscoveryModuleSpec` entries that are
//! dispatched in parallel by `run_discovery_modules_parallel`. Each spec wraps a
//! detection module's load-records → detect → convert-to-candidates pipeline.
//!
//! Sub-modules group related specs by concern:
//! - `neuron_specs` — neuron-focused dispatch specs
//! - `synapse_specs` — synapse-focused dispatch specs
//! - `structural_specs` — structural discovery specs
//! - `scoring_specs` — scoring and recommendation specs
//!
//! ## `discovery_spec!` macro (Issue #773)
//!
//! The `discovery_spec!` macro eliminates the repetitive clone-guard-detect-convert
//! boilerplate shared by ~33 discovery module specs. See `macros.rs` for details.

#[macro_use]
mod macros;
mod neuron_specs;
mod scoring_specs;
mod structural_specs;
mod synapse_specs;

use std::sync::Arc;

use super::cost_function_hint::CostFunctionHint;
use super::detection::topology_cache::CreatureTopologyCache;
use super::experiments::evidence_fusion::EvidenceFusionRun;
use super::experiments::module_ranking::ModuleRankingRun;
use super::task_descriptor::TaskDescriptor;
use super::{
    cache, candidate_clustering, candidate_diversity, discovery_dispatch, ensemble_scoring,
    module_weights::{self, CandidateBudgetConfig, CandidateProposers, ModuleOutcomeTracker},
    shared, utils,
};

/// Build all discovery module specs for parallel dispatch.
///
/// Each module follows the detect → convert-to-candidates pipeline. The returned
/// specs are consumed by `run_discovery_modules_parallel` which runs the detection
/// closures concurrently and merges results sequentially.
///
/// Issue #754: A shared `CreatureTopologyCache` is pre-computed once and passed
/// to all detection modules, eliminating redundant `HashMap` / `HashSet`
/// construction across 30+ modules.
///
/// Issue #2183: `deadline` is captured by the recommendation-core scans
/// (multi-hop, fan-in, gradient) so each stops mid-scan once it passes.
/// Issue #2347: `deadline` is also forwarded into the symmetric-cancellation
/// pair scan, bounding it alongside its fan-in and candidate-count ceilings.
/// Issue #2348: it is also captured by the co-adaptation pairwise scan.
/// Issue #2349: `deadline` is also forwarded to the symmetry-breaking pair
/// scan, so it stops at the deadline or on global cancellation too.
/// Issue #2358: it is also forwarded to the output-conflict candidate conversion.
/// Issue #2379: it is forwarded into observation-utilisation conversion and
/// dominant-input detection, which report partial results when stopped.
/// Issue #2350: it is also captured by the fan-in polarity conflict converter,
/// which stops mid-candidate once it passes.
/// Issue #2631: `evidence_fusion` holds this run's fan-in settings and record.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_discovery_module_specs(
    creature: &Arc<crate::CreatureJson>,
    hidden_neurons: &Arc<Vec<(String, String, f32)>>,
    shared_cache: &Arc<cache::RecordCache>,
    topo: &Arc<CreatureTopologyCache>,
    cost_hint: CostFunctionHint,
    task_descriptor: TaskDescriptor,
    deadline: Option<std::time::SystemTime>,
    evidence_fusion: &Arc<EvidenceFusionRun>,
) -> Vec<discovery_dispatch::DiscoveryModuleSpec> {
    let mut modules: Vec<discovery_dispatch::DiscoveryModuleSpec> = Vec::with_capacity(32);

    neuron_specs::append_neuron_specs(
        &mut modules,
        creature,
        hidden_neurons,
        shared_cache,
        topo,
        cost_hint,
        deadline,
    );
    synapse_specs::append_synapse_specs(
        &mut modules,
        creature,
        hidden_neurons,
        shared_cache,
        topo,
        deadline,
    );
    structural_specs::append_structural_specs(
        &mut modules,
        creature,
        hidden_neurons,
        shared_cache,
        topo,
        deadline,
        evidence_fusion,
    );
    scoring_specs::append_scoring_specs(
        &mut modules,
        creature,
        shared_cache,
        cost_hint,
        task_descriptor,
        deadline,
    );

    modules
}

/// Prepare and run discovery module detection phases without merging (Issue #1004).
///
/// Builds module specs, allocates candidate budgets, and runs all detection
/// closures in parallel. Returns the detection results for deferred merging
/// via [`discovery_dispatch::merge_discovery_module_results`].
///
/// This separation allows the detection phase to overlap with other concurrent
/// work (e.g., candidate compression) before merging results sequentially.
///
/// ## Deadline enforcement (Issue #1029)
///
/// The `deadline` parameter is forwarded to [`discovery_dispatch::detect_discovery_modules_parallel`]
/// so that modules are skipped when the analysis time budget is exhausted,
/// preventing the detection phase from running indefinitely.
///
/// ## Removed: starvation wrapper (Issue #1793)
///
/// A `..._with_starvation` twin of this function used to take a
/// `ModuleStarvationTracker` and a `current_epoch`, and this function delegated
/// to it with a hard-coded `None` / `0`. The tracker was never populated in
/// production, so the pair was removed rather than wired — see the decision on
/// Issue #1793. The population-wide [`ModuleOutcomeTracker`] gate below is the
/// surviving per-module suppressor.
///
/// ## Creature-scale module tiering (Issue #1547)
///
/// When the creature is large (`hidden_neurons.len()` exceeds
/// [`crate::config::module_tiering_hidden_neuron_threshold`]) and no drought /
/// novelty escalation is active
/// (`mode_decision.module_escalation_active == false`), expensive-tier discovery
/// modules are filtered out of the dispatched set before detection. On
/// escalation passes, below the threshold, or with tiering disabled (threshold
/// `0`), the full set is dispatched exactly as before.
///
/// Issue #1803: escalation is taken from
/// [`ModeDecision::module_escalation_active`](super::discovery_mode::ModeDecision::module_escalation_active),
/// not from `mode == Conservative`, so a deep drought that has passed the
/// risk-bias cooldown keeps the expensive modules.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_and_detect_discovery_modules(
    creature: &Arc<crate::CreatureJson>,
    hidden_neurons: &Arc<Vec<(String, String, f32)>>,
    shared_cache: &Arc<cache::RecordCache>,
    tracker: &ModuleOutcomeTracker,
    deadline: Option<std::time::SystemTime>,
    cost_hint: CostFunctionHint,
    task_descriptor: TaskDescriptor,
    mode_decision: &super::discovery_mode::ModeDecision,
    evidence_fusion: &Arc<EvidenceFusionRun>,
) -> discovery_dispatch::DiscoveryModuleDetectionResults {
    // Issue #754: Pre-compute topology cache once for all detection modules.
    let topo = Arc::new(CreatureTopologyCache::new(creature));
    let mut modules = build_discovery_module_specs(
        creature,
        hidden_neurons,
        shared_cache,
        &topo,
        cost_hint,
        task_descriptor,
        deadline,
        evidence_fusion,
    );

    // Issue #1547: Creature-scale module tiering — on large creatures outside
    // escalation, drop expensive-tier modules before dispatch so post-processing
    // budget is not spent on super-linear scans. Escalation passes keep the full
    // set (and log that they did, so a missing re-enable is diagnosable).
    let tiered_out = apply_module_tiering(&mut modules, hidden_neurons.len(), mode_decision);

    // Issue #967: Allocate candidate budgets based on module success rates.
    let config = CandidateBudgetConfig::default();
    let module_names: Vec<String> = modules.iter().map(|m| m.module_name.clone()).collect();
    let budgets = module_weights::allocate_candidate_budgets(&module_names, tracker, &config);
    for module in &mut modules {
        if let Some(&budget) = budgets.get(&module.module_name) {
            module.max_candidates = budget;
        }
    }

    let mut results =
        discovery_dispatch::detect_discovery_modules_parallel(modules, deadline, Some(tracker));

    // Issue #1925: tiered-out modules are removed before dispatch, so without
    // this they vanish from the response entirely — the largest single block of
    // never-asked-for strategies on a production-scale creature, previously
    // visible only in a log line. Re-attach them as skipped entries so the merge
    // phase counts them and `discoveryModuleStats` still lists them.
    results.entries.extend(tiered_out.into_iter().map(|spec| {
        discovery_dispatch::DiscoveryModuleDetectionEntry::skipped(
            spec.module_name,
            spec.phase_name,
            discovery_dispatch::ModuleSkipReason::TieredOut,
        )
    }));

    results
}

/// Filter expensive-tier discovery modules out of the dispatch set on large
/// creatures outside escalation (Issue #1547).
///
/// The predicate is [`super::module_tiering::should_skip_module`], so this
/// filtering shares exactly the logic exercised by the unit and integration
/// tests. When escalation is active on a large creature, nothing is filtered and
/// a re-enable line is logged — its absence during a drought pass is the
/// documented diagnostic signal. Emission is delegated to
/// [`super::module_tiering::log_tiering_decision`] so the streak length, rolling
/// success rate and resulting module count travel together (Issue #1803).
///
/// Returns the specs that were tiered out, so the caller can re-attach them as
/// skipped detection entries and the drop stays countable rather than
/// log-only (Issue #1925).
fn apply_module_tiering(
    modules: &mut Vec<discovery_dispatch::DiscoveryModuleSpec>,
    hidden_neuron_count: usize,
    mode_decision: &super::discovery_mode::ModeDecision,
) -> Vec<discovery_dispatch::DiscoveryModuleSpec> {
    use super::module_tiering;

    let threshold = crate::config::module_tiering_hidden_neuron_threshold();
    let escalation_active = mode_decision.module_escalation_active;
    let mut tiered_out: Vec<discovery_dispatch::DiscoveryModuleSpec> = Vec::new();

    if module_tiering::tiering_applies(hidden_neuron_count, threshold, escalation_active) {
        let mut kept: Vec<discovery_dispatch::DiscoveryModuleSpec> =
            Vec::with_capacity(modules.len());
        for spec in modules.drain(..) {
            if module_tiering::should_skip_module(
                &spec.module_name,
                hidden_neuron_count,
                threshold,
                escalation_active,
            ) {
                tiered_out.push(spec);
            } else {
                kept.push(spec);
            }
        }
        *modules = kept;
    }

    let skipped: Vec<String> = tiered_out.iter().map(|s| s.module_name.clone()).collect();
    module_tiering::log_tiering_decision(
        mode_decision,
        hidden_neuron_count,
        threshold,
        modules.len(),
        &skipped,
    );

    tiered_out
}

/// Synthesise cross-detection candidates for co-flagged neurons (Issue #963).
///
/// When multiple detection modules flag the same neuron with compatible operations,
/// a combined coordinated candidate is synthesised containing all operations.
/// Individual candidates are always preserved — synthesis is additive.
pub(crate) fn synthesise_cross_detection_candidates(syn: &mut shared::AnalyzeSynapsesResult) {
    use crate::observability::PhaseTimer;

    if syn.coordinated_structural_candidates.is_empty() {
        return;
    }

    crate::watchdog::beat("analysis::analyze_all → cross-detection synthesis starting");
    let _timer = PhaseTimer::new("cross_detection_synthesis");

    let before_count = syn.coordinated_structural_candidates.len();

    let result = super::detection::cross_detection_synthesis::synthesise_cross_detection_candidates(
        std::mem::take(&mut syn.coordinated_structural_candidates),
    );

    syn.coordinated_structural_candidates = result.candidates;

    if result.synthesised_count > 0 && utils::verbose_enabled() {
        tracing::debug!(
            before = before_count,
            after = syn.coordinated_structural_candidates.len(),
            synthesised = result.synthesised_count,
            "Cross-detection synthesis: synthesised combined candidate(s) for co-flagged neuron(s)"
        );
    }

    // Update metadata to reflect synthesised candidates.
    syn.metadata.candidates_returned = syn.helpful_synapses.len()
        + syn.harmful_synapses.len()
        + syn.coordinated_structural_candidates.len();

    crate::watchdog::beat("analysis::analyze_all → cross-detection synthesis finished");
}

/// Perform cross-module deduplication on coordinated structural candidates.
pub(crate) fn deduplicate_cross_module_candidates(syn: &mut shared::AnalyzeSynapsesResult) {
    use crate::observability::PhaseTimer;

    if syn.coordinated_structural_candidates.is_empty() {
        return;
    }

    crate::watchdog::beat("analysis::analyze_all → cross-module deduplication starting");
    let _dedup_timer = PhaseTimer::new("cross_module_deduplication");

    let before_count = syn.coordinated_structural_candidates.len();
    let dedup_result = candidate_clustering::deduplicate_cross_module_candidates(std::mem::take(
        &mut syn.coordinated_structural_candidates,
    ));
    syn.coordinated_structural_candidates = dedup_result.candidates;

    if dedup_result.duplicates_removed > 0 && utils::verbose_enabled() {
        tracing::debug!(
            duplicates_removed = dedup_result.duplicates_removed,
            before_count = before_count,
            remaining = syn.coordinated_structural_candidates.len(),
            "Cross-module deduplication: removed duplicate(s) from coordinated candidate(s)"
        );
    }

    if dedup_result.conflicts_detected > 0 && utils::verbose_enabled() {
        tracing::debug!(
            conflicts_detected = dedup_result.conflicts_detected,
            "Cross-module deduplication: neuron conflict(s) detected (remove vs modify)"
        );
    }

    // Update metadata to reflect the deduplicated count.
    syn.metadata.candidates_returned = syn.helpful_synapses.len()
        + syn.harmful_synapses.len()
        + syn.coordinated_structural_candidates.len();

    crate::watchdog::beat("analysis::analyze_all → cross-module deduplication finished");
}

/// Perform candidate clustering to reduce redundant ablation tests.
pub(crate) fn cluster_synapse_candidates(
    syn: &mut shared::AnalyzeSynapsesResult,
    creature: &crate::CreatureJson,
) {
    use crate::observability::PhaseTimer;

    crate::watchdog::beat("analysis::analyze_all → candidate clustering starting");
    let _clustering_timer = PhaseTimer::new("candidate_clustering");

    let mut clusterable: Vec<candidate_clustering::ClusterableCandidate> = Vec::new();

    for c in &syn.helpful_synapses {
        clusterable.push(candidate_clustering::ClusterableCandidate {
            from_neuron_uuid: c.from_neuron_uuid.clone(),
            to_neuron_uuid: c.to_neuron_uuid.clone(),
            expected_improvement: c.expected_creature_score_gain,
            neuron_type: creature
                .neurons
                .iter()
                .find(|n| n.uuid == c.from_neuron_uuid)
                .map_or_else(|| "input".to_string(), |n| n.neuron_type.clone()),
        });
    }

    for c in &syn.harmful_synapses {
        clusterable.push(candidate_clustering::ClusterableCandidate {
            from_neuron_uuid: c.from_neuron_uuid.clone(),
            to_neuron_uuid: c.to_neuron_uuid.clone(),
            expected_improvement: c.expected_creature_score_gain,
            neuron_type: creature
                .neurons
                .iter()
                .find(|n| n.uuid == c.from_neuron_uuid)
                .map_or_else(|| "input".to_string(), |n| n.neuron_type.clone()),
        });
    }

    let clusters = candidate_clustering::cluster_candidates(&clusterable);

    if !clusters.is_empty() && utils::verbose_enabled() {
        let total_clustered: usize = clusters.iter().map(|c| c.member_count).sum();
        tracing::debug!(
            cluster_count = clusters.len(),
            clustered_candidates = total_clustered,
            total_candidates = clusterable.len(),
            "Candidate clustering: cluster(s) covering candidate(s)"
        );
    }

    syn.candidate_clusters = clusters;

    crate::watchdog::beat("analysis::analyze_all → candidate clustering finished");
}

/// Apply diversity-aware reranking to coordinated structural candidates (Issue #610).
///
/// Penalises candidates that are structurally similar to higher-ranked candidates,
/// promoting diverse mutation exploration over redundant clusters.
///
/// When the module-ranking experiment samples, its weight replaces the module
/// boost for the order only (Issue #2630). `tracker` is the one the boost used.
pub(crate) fn apply_diversity_reranking(
    syn: &mut shared::AnalyzeSynapsesResult,
    tracker: &ModuleOutcomeTracker,
    ranking: &mut ModuleRankingRun,
) {
    use crate::observability::PhaseTimer;

    if syn.coordinated_structural_candidates.len() <= 1 {
        return;
    }

    crate::watchdog::beat("analysis::analyze_all → diversity reranking starting");
    let _timer = PhaseTimer::new("diversity_reranking");

    let before_order: Vec<f32> = syn
        .coordinated_structural_candidates
        .iter()
        .map(|c| c.expected_creature_score_gain)
        .collect();

    let config = candidate_diversity::DiversityConfig::default();
    let boosted = std::mem::take(&mut syn.coordinated_structural_candidates);
    syn.coordinated_structural_candidates = if ranking.enabled() {
        let control = candidate_diversity::rerank_with_diversity(boosted.clone(), &config);
        ranking.note_control_order(&control);
        candidate_diversity::rerank_with_diversity_by(boosted, &config, |candidate| {
            #[allow(clippy::cast_possible_truncation)] // A factor within [0.25, 4].
            let factor = ranking.rerank_factor(candidate, tracker) as f32;
            candidate.expected_creature_score_gain * factor
        })
    } else {
        candidate_diversity::rerank_with_diversity(boosted, &config)
    };

    if utils::verbose_enabled() {
        let after_order: Vec<f32> = syn
            .coordinated_structural_candidates
            .iter()
            .map(|c| c.expected_creature_score_gain)
            .collect();
        let reordered = before_order != after_order;
        tracing::debug!(
            candidates = syn.coordinated_structural_candidates.len(),
            reordered,
            "Diversity reranking: applied structural diversity penalty"
        );
    }

    crate::watchdog::beat("analysis::analyze_all → diversity reranking finished");
}

/// Apply ensemble scoring to combine predictions across discovery modules (Issue #572).
///
/// Groups coordinated structural candidates by their target neuron/synapse,
/// boosts candidates that multiple modules agree on, and penalises candidates
/// where modules disagree on the direction of change.
pub(crate) fn apply_ensemble_scoring(
    syn: &mut shared::AnalyzeSynapsesResult,
    tracker: &ModuleOutcomeTracker,
    proposers: &CandidateProposers,
) {
    use crate::observability::PhaseTimer;

    if syn.coordinated_structural_candidates.is_empty() {
        return;
    }

    crate::watchdog::beat("analysis::analyze_all → ensemble scoring starting");
    let _timer = PhaseTimer::new("ensemble_scoring");

    let before_count = syn.coordinated_structural_candidates.len();

    let result = ensemble_scoring::apply_ensemble_scoring(
        std::mem::take(&mut syn.coordinated_structural_candidates),
        tracker,
        proposers,
    );

    syn.coordinated_structural_candidates = result.candidates;

    if utils::verbose_enabled() {
        tracing::debug!(
            before = before_count,
            after = syn.coordinated_structural_candidates.len(),
            ensemble = result.ensemble_candidates,
            single_module = result.single_module_candidates,
            "Ensemble scoring: combined cross-module predictions"
        );
    }

    // Update metadata to reflect post-ensemble counts.
    syn.metadata.candidates_returned = syn.helpful_synapses.len()
        + syn.harmful_synapses.len()
        + syn.coordinated_structural_candidates.len();

    crate::watchdog::beat("analysis::analyze_all → ensemble scoring finished");
}

#[cfg(test)]
#[path = "module_boost_issue_2633_tests.rs"]
mod module_boost_issue_2633_tests;

#[cfg(test)]
#[path = "issue_2640_new_neuron_wiring_tests.rs"]
mod issue_2640_new_neuron_wiring_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::DiscoverRecord;
    use crate::{CreatureJson, NeuronJson, SynapseJson};
    use std::time::{Duration, SystemTime};

    fn test_creature() -> CreatureJson {
        CreatureJson {
            neurons: vec![
                NeuronJson {
                    uuid: "h1".to_string(),
                    neuron_type: "hidden".to_string(),
                    squash: "TANH".to_string(),
                    bias: 0.0,
                },
                NeuronJson {
                    uuid: "o1".to_string(),
                    neuron_type: "output".to_string(),
                    squash: "IDENTITY".to_string(),
                    bias: 0.0,
                },
            ],
            synapses: vec![SynapseJson {
                from_uuid: "h1".to_string(),
                to_uuid: "o1".to_string(),
                weight: 0.5,
                synapse_type: None,
            }],
            input: 1,
            output: 1,
        }
    }

    fn empty_cache() -> cache::RecordCache {
        cache::RecordCache::with_loader(
            "test.parquet",
            Arc::new(
                |_file: &str, _uuid: &str| -> anyhow::Result<Vec<DiscoverRecord>> { Ok(vec![]) },
            ),
        )
    }

    /// Verify that `build_discovery_module_specs` produces the expected number
    /// of module specs and that each spec has a non-empty name and phase.
    #[test]
    fn test_build_discovery_module_specs_produces_all_modules() {
        let creature = Arc::new(test_creature());
        let hidden: Arc<Vec<(String, String, f32)>> =
            Arc::new(vec![("h1".to_string(), "TANH".to_string(), 0.0)]);
        let cache = Arc::new(empty_cache());
        let topo = Arc::new(
            super::super::detection::topology_cache::CreatureTopologyCache::new(&creature),
        );

        let specs = build_discovery_module_specs(
            &creature,
            &hidden,
            &cache,
            &topo,
            CostFunctionHint::Unknown,
            TaskDescriptor::neutral(),
            None,
            &Arc::new(EvidenceFusionRun::control()),
        );

        // We expect 49 modules across all four spec groups (batch-successful
        // is disabled by default, Issue #1059; merge-redundant-neuron added in
        // Issue #1633; output-competition wired up in Issue #2185).
        assert_eq!(
            specs.len(),
            49,
            "Expected 49 discovery module specs, got {}",
            specs.len()
        );

        // Every spec must have a non-empty module name and phase name.
        for (i, spec) in specs.iter().enumerate() {
            assert!(
                !spec.module_name.is_empty(),
                "Module spec {i} has empty module_name"
            );
            assert!(
                !spec.phase_name.is_empty(),
                "Module spec {i} has empty phase_name"
            );
        }
    }

    /// Issue #1925: tiering must hand the dropped specs back rather than
    /// discarding them, so the caller can re-attach them as skipped entries and
    /// the suppression is counted instead of being log-only.
    #[test]
    fn tiering_returns_the_specs_it_removed() {
        use super::super::discovery_mode::{DiscoveryMode, ModeDecision};

        let mut modules: Vec<discovery_dispatch::DiscoveryModuleSpec> =
            ["multi-hop analysis", "dead neuron detection"]
                .iter()
                .map(|name| discovery_dispatch::DiscoveryModuleSpec {
                    module_name: (*name).to_string(),
                    phase_name: "tiering_test_phase",
                    max_candidates: 0,
                    detect_fn: Box::new(|| None),
                })
                .collect();

        let decision = ModeDecision {
            mode: DiscoveryMode::Normal,
            module_escalation_active: false,
            trailing_failure_streak: 0,
            rolling_success_rate: 1.0,
        };

        // Well above DEFAULT_MODULE_TIERING_HIDDEN_THRESHOLD (1000), matching
        // the production-scale creature in the #1920 study.
        let tiered_out = apply_module_tiering(&mut modules, 1662, &decision);

        assert_eq!(
            tiered_out
                .iter()
                .map(|s| s.module_name.as_str())
                .collect::<Vec<_>>(),
            vec!["multi-hop analysis"],
            "the expensive module must be returned, not silently dropped"
        );
        assert_eq!(
            modules
                .iter()
                .map(|s| s.module_name.as_str())
                .collect::<Vec<_>>(),
            vec!["dead neuron detection"],
            "standard-tier modules stay in the dispatch set"
        );
    }

    /// Verify that all module specs have unique phase names (no duplicates).
    #[test]
    fn test_discovery_module_specs_have_unique_phase_names() {
        let creature = Arc::new(test_creature());
        let hidden: Arc<Vec<(String, String, f32)>> =
            Arc::new(vec![("h1".to_string(), "TANH".to_string(), 0.0)]);
        let cache = Arc::new(empty_cache());
        let topo = Arc::new(
            super::super::detection::topology_cache::CreatureTopologyCache::new(&creature),
        );

        let specs = build_discovery_module_specs(
            &creature,
            &hidden,
            &cache,
            &topo,
            CostFunctionHint::Unknown,
            TaskDescriptor::neutral(),
            None,
            &Arc::new(EvidenceFusionRun::control()),
        );
        let mut phase_names: Vec<&str> = specs.iter().map(|s| s.phase_name).collect();
        let total = phase_names.len();
        phase_names.sort();
        phase_names.dedup();
        assert_eq!(
            phase_names.len(),
            total,
            "Duplicate phase names found in discovery module specs"
        );
    }

    /// Issue #2185: a two-output creature whose outputs co-fire, used to prove
    /// the output-competition recommender is actually dispatched.
    fn two_output_creature() -> CreatureJson {
        CreatureJson {
            neurons: vec![
                NeuronJson {
                    uuid: "in-1".to_string(),
                    neuron_type: "input".to_string(),
                    squash: "IDENTITY".to_string(),
                    bias: 0.0,
                },
                NeuronJson {
                    uuid: "o1".to_string(),
                    neuron_type: "output".to_string(),
                    squash: "LOGISTIC".to_string(),
                    bias: 0.0,
                },
                NeuronJson {
                    uuid: "o2".to_string(),
                    neuron_type: "output".to_string(),
                    squash: "LOGISTIC".to_string(),
                    bias: 0.0,
                },
            ],
            synapses: vec![
                SynapseJson {
                    from_uuid: "in-1".to_string(),
                    to_uuid: "o1".to_string(),
                    weight: 0.5,
                    synapse_type: None,
                },
                SynapseJson {
                    from_uuid: "in-1".to_string(),
                    to_uuid: "o2".to_string(),
                    weight: 0.5,
                    synapse_type: None,
                },
            ],
            input: 1,
            output: 2,
        }
    }

    /// Both outputs fire strongly on the same 40 observations — the
    /// competition pattern lateral inhibition is meant to resolve.
    fn co_firing_cache() -> cache::RecordCache {
        cache::RecordCache::with_loader(
            "test.parquet",
            Arc::new(
                |_file: &str, uuid: &str| -> anyhow::Result<Vec<DiscoverRecord>> {
                    let activation = if uuid == "o1" { 0.85 } else { 0.80 };
                    Ok((0..40)
                        .map(|i| {
                            DiscoverRecord::new(
                                i,
                                uuid.to_string(),
                                Some(0.0),
                                activation,
                                vec![0.0],
                            )
                        })
                        .collect())
                },
            ),
        )
    }

    fn specs_for(
        creature: &Arc<CreatureJson>,
        record_cache: cache::RecordCache,
        descriptor: TaskDescriptor,
    ) -> Vec<discovery_dispatch::DiscoveryModuleSpec> {
        let hidden: Arc<Vec<(String, String, f32)>> = Arc::new(vec![]);
        let cache = Arc::new(record_cache);
        let topo =
            Arc::new(super::super::detection::topology_cache::CreatureTopologyCache::new(creature));
        build_discovery_module_specs(
            creature,
            &hidden,
            &cache,
            &topo,
            CostFunctionHint::Unknown,
            descriptor,
            None,
            &Arc::new(EvidenceFusionRun::control()),
        )
    }

    /// Issue #2185: the output-competition recommender added by Issue #1321 was
    /// never dispatched — no `discovery_spec!` entry existed, so a `OneHot`
    /// creature with competing outputs could never receive the inhibitory
    /// synapse the module was built to propose.
    #[test]
    fn output_competition_is_dispatched_under_a_one_hot_descriptor() {
        let creature = Arc::new(two_output_creature());
        let specs = specs_for(
            &creature,
            co_firing_cache(),
            TaskDescriptor::from_name("CATEGORICAL_ERROR", 2),
        );

        let spec = specs
            .into_iter()
            .find(|s| s.phase_name == "output_competition_detection")
            .expect("output competition must be registered as a discovery module");

        let result = (spec.detect_fn)().expect("co-firing outputs must produce a candidate");
        assert_eq!(result.detected_count, 1, "one competing output pair");

        let ops: Vec<&crate::CoordinatedStructuralOpJson> = result
            .candidates
            .iter()
            .flat_map(|c| c.operations.iter())
            .collect();
        assert_eq!(ops.len(), 1, "one inhibitory synapse proposed");
        match ops[0] {
            crate::CoordinatedStructuralOpJson::AddSynapse {
                from_neuron_uuid,
                to_neuron_uuid,
                weight,
            } => {
                assert_eq!(from_neuron_uuid, "o1");
                assert_eq!(to_neuron_uuid, "o2");
                assert!(*weight < 0.0, "lateral inhibition must be negative");
            }
            other => panic!("expected AddSynapse, got {other:?}"),
        }
    }

    /// The dispatcher must honour the module's own topology gate: a neutral
    /// descriptor means the task is not one-of-N, so nothing is proposed.
    #[test]
    fn output_competition_stays_silent_under_a_neutral_descriptor() {
        let creature = Arc::new(two_output_creature());
        let specs = specs_for(&creature, co_firing_cache(), TaskDescriptor::neutral());

        let spec = specs
            .into_iter()
            .find(|s| s.phase_name == "output_competition_detection")
            .expect("output competition must be registered as a discovery module");

        assert!(
            (spec.detect_fn)().is_none(),
            "a non-role-aware topology must emit nothing"
        );
    }

    /// Verify that detection closures for empty hidden neurons return None
    /// (modules with hidden guards should short-circuit).
    #[test]
    fn test_discovery_specs_with_empty_hidden_return_none() {
        let creature = Arc::new(test_creature());
        let hidden: Arc<Vec<(String, String, f32)>> = Arc::new(vec![]);
        let cache = Arc::new(empty_cache());
        let topo = Arc::new(
            super::super::detection::topology_cache::CreatureTopologyCache::new(&creature),
        );

        let specs = build_discovery_module_specs(
            &creature,
            &hidden,
            &cache,
            &topo,
            CostFunctionHint::Unknown,
            TaskDescriptor::neutral(),
            None,
            &Arc::new(EvidenceFusionRun::control()),
        );

        // With empty hidden neurons and no records, all modules should return None.
        for spec in specs {
            let result = (spec.detect_fn)();
            assert!(
                result.is_none(),
                "Module '{}' returned Some with empty hidden neurons and no records",
                spec.module_name,
            );
        }
    }

    /// Issue #2348: a forward-only creature with two hidden neurons whose
    /// activations are perfectly correlated, feeding the co-adaptation
    /// pairwise scan dispatched by `build_discovery_module_specs`.
    fn co_adaptation_creature() -> CreatureJson {
        CreatureJson {
            neurons: vec![
                NeuronJson {
                    uuid: "in-0".to_string(),
                    neuron_type: "input".to_string(),
                    squash: "IDENTITY".to_string(),
                    bias: 0.0,
                },
                NeuronJson {
                    uuid: "h1".to_string(),
                    neuron_type: "hidden".to_string(),
                    squash: "TANH".to_string(),
                    bias: 0.0,
                },
                NeuronJson {
                    uuid: "h2".to_string(),
                    neuron_type: "hidden".to_string(),
                    squash: "TANH".to_string(),
                    bias: 0.0,
                },
                NeuronJson {
                    uuid: "o1".to_string(),
                    neuron_type: "output".to_string(),
                    squash: "TANH".to_string(),
                    bias: 0.0,
                },
            ],
            synapses: vec![
                SynapseJson {
                    from_uuid: "in-0".to_string(),
                    to_uuid: "h1".to_string(),
                    weight: 1.0,
                    synapse_type: None,
                },
                SynapseJson {
                    from_uuid: "in-0".to_string(),
                    to_uuid: "h2".to_string(),
                    weight: 1.0,
                    synapse_type: None,
                },
                SynapseJson {
                    from_uuid: "h1".to_string(),
                    to_uuid: "o1".to_string(),
                    weight: 0.5,
                    synapse_type: None,
                },
                SynapseJson {
                    from_uuid: "h2".to_string(),
                    to_uuid: "o1".to_string(),
                    weight: 0.5,
                    synapse_type: None,
                },
            ],
            input: 1,
            output: 1,
        }
    }

    /// `h1` and `h2` carry identical, varying-over-`obs_index` activations —
    /// perfectly correlated and comfortably above `MIN_DISCOVERY_SAMPLE_COUNT`
    /// (20).
    #[allow(clippy::cast_precision_loss)] // synthetic activation waveform over tiny indices (Issue #2348)
    fn co_adaptation_cache() -> cache::RecordCache {
        cache::RecordCache::with_loader(
            "test.parquet",
            Arc::new(
                |_file: &str, _uuid: &str| -> anyhow::Result<Vec<DiscoverRecord>> {
                    Ok((0..40)
                        .map(|i| {
                            let activation = (i as f32 * 0.37).sin();
                            DiscoverRecord::new(
                                i,
                                "shared".to_string(),
                                Some(0.0),
                                activation,
                                vec![0.0],
                            )
                        })
                        .collect())
                },
            ),
        )
    }

    /// Issue #2348: the dispatch closure for `co_adaptation_detection` must
    /// thread the dispatch deadline into
    /// `co_adaptation::detect_co_adapted_neurons_with_deadline`. A deadline an
    /// hour in the future must not stop the pairwise scan from finding the
    /// co-adapted `h1`/`h2` pair.
    #[test]
    fn co_adaptation_spec_detects_pairs_before_the_deadline() {
        let creature = Arc::new(co_adaptation_creature());
        let hidden: Arc<Vec<(String, String, f32)>> = Arc::new(vec![
            ("h1".to_string(), "TANH".to_string(), 0.0),
            ("h2".to_string(), "TANH".to_string(), 0.0),
        ]);
        let cache = Arc::new(co_adaptation_cache());
        let topo = Arc::new(
            super::super::detection::topology_cache::CreatureTopologyCache::new(&creature),
        );
        let deadline = Some(std::time::SystemTime::now() + std::time::Duration::from_secs(3_600));

        let specs = build_discovery_module_specs(
            &creature,
            &hidden,
            &cache,
            &topo,
            CostFunctionHint::Unknown,
            TaskDescriptor::neutral(),
            deadline,
            &Arc::new(EvidenceFusionRun::control()),
        );

        let spec = specs
            .into_iter()
            .find(|s| s.phase_name == "co_adaptation_detection")
            .expect("co-adaptation detection must be registered as a discovery module");

        let result = (spec.detect_fn)()
            .expect("a live deadline must let the pairwise scan find the correlated pair");
        assert!(
            result.detected_count >= 1,
            "expected at least one co-adapted pair, got {}",
            result.detected_count
        );
    }

    /// Issue #2348: an already-elapsed deadline must stop the pairwise scan
    /// before any pair is evaluated, proving the dispatch closure actually
    /// threads `deadline` through rather than passing `&None`.
    #[test]
    fn co_adaptation_spec_honours_an_elapsed_deadline() {
        let creature = Arc::new(co_adaptation_creature());
        let hidden: Arc<Vec<(String, String, f32)>> = Arc::new(vec![
            ("h1".to_string(), "TANH".to_string(), 0.0),
            ("h2".to_string(), "TANH".to_string(), 0.0),
        ]);
        let cache = Arc::new(co_adaptation_cache());
        let topo = Arc::new(
            super::super::detection::topology_cache::CreatureTopologyCache::new(&creature),
        );
        let deadline = Some(std::time::SystemTime::UNIX_EPOCH);

        let specs = build_discovery_module_specs(
            &creature,
            &hidden,
            &cache,
            &topo,
            CostFunctionHint::Unknown,
            TaskDescriptor::neutral(),
            deadline,
            &Arc::new(EvidenceFusionRun::control()),
        );

        let spec = specs
            .into_iter()
            .find(|s| s.phase_name == "co_adaptation_detection")
            .expect("co-adaptation detection must be registered as a discovery module");

        assert!(
            (spec.detect_fn)().is_none(),
            "an elapsed deadline must stop the scan before any pair is evaluated"
        );
    }

    /// Issue #2350: a hidden neuron `h-0` with five `+2.0` incoming synapses
    /// and three `-2.0` incoming synapses has strong fan-in polarity conflict
    /// (conflict score well above `MIN_CONFLICT_SCORE`), feeding the fan-in
    /// polarity conflict detection dispatched by `build_discovery_module_specs`.
    fn fanin_polarity_creature() -> CreatureJson {
        let mut neurons: Vec<NeuronJson> = (0..8)
            .map(|i| NeuronJson {
                uuid: format!("in-{i}"),
                neuron_type: "input".to_string(),
                squash: "IDENTITY".to_string(),
                bias: 0.0,
            })
            .collect();
        neurons.push(NeuronJson {
            uuid: "h-0".to_string(),
            neuron_type: "hidden".to_string(),
            squash: "TANH".to_string(),
            bias: 0.0,
        });
        neurons.push(NeuronJson {
            uuid: "out-0".to_string(),
            neuron_type: "output".to_string(),
            squash: "IDENTITY".to_string(),
            bias: 0.0,
        });

        let mut synapses: Vec<SynapseJson> = Vec::new();
        for i in 0..5 {
            synapses.push(SynapseJson {
                from_uuid: format!("in-{i}"),
                to_uuid: "h-0".to_string(),
                weight: 2.0,
                synapse_type: None,
            });
        }
        for i in 5..8 {
            synapses.push(SynapseJson {
                from_uuid: format!("in-{i}"),
                to_uuid: "h-0".to_string(),
                weight: -2.0,
                synapse_type: None,
            });
        }
        synapses.push(SynapseJson {
            from_uuid: "h-0".to_string(),
            to_uuid: "out-0".to_string(),
            weight: 1.0,
            synapse_type: None,
        });

        CreatureJson {
            neurons,
            synapses,
            input: 8,
            output: 1,
        }
    }

    /// Every neuron gets 30 records (comfortably above `MIN_DISCOVERY_SAMPLE_COUNT`
    /// of 20) — the detector only consults the sample count, not the content.
    fn fanin_polarity_cache() -> cache::RecordCache {
        cache::RecordCache::with_loader(
            "test.parquet",
            Arc::new(
                |_file: &str, uuid: &str| -> anyhow::Result<Vec<DiscoverRecord>> {
                    Ok((0..30)
                        .map(|i| {
                            DiscoverRecord::new(i, uuid.to_string(), Some(0.1), 0.1, vec![0.0])
                        })
                        .collect())
                },
            ),
        )
    }

    /// Issue #2350: the dispatch closure for `fanin_polarity_conflict_detection`
    /// must thread the dispatch deadline into
    /// `fanin_polarity_conflicts_to_coordinated_candidates_with_deadline`. A
    /// deadline an hour in the future must not stop the conversion from
    /// producing the `h-0` candidate.
    #[test]
    fn fanin_polarity_spec_detects_conflicts_before_the_deadline() {
        let creature = Arc::new(fanin_polarity_creature());
        let hidden: Arc<Vec<(String, String, f32)>> =
            Arc::new(vec![("h-0".to_string(), "TANH".to_string(), 0.0)]);
        let cache = Arc::new(fanin_polarity_cache());
        let topo = Arc::new(
            super::super::detection::topology_cache::CreatureTopologyCache::new(&creature),
        );
        let deadline = Some(std::time::SystemTime::now() + std::time::Duration::from_secs(3_600));

        let specs = build_discovery_module_specs(
            &creature,
            &hidden,
            &cache,
            &topo,
            CostFunctionHint::Unknown,
            TaskDescriptor::neutral(),
            deadline,
            &Arc::new(EvidenceFusionRun::control()),
        );

        let spec = specs
            .into_iter()
            .find(|s| s.phase_name == "fanin_polarity_conflict_detection")
            .expect("fan-in polarity conflict detection must be registered as a discovery module");

        let result = (spec.detect_fn)()
            .expect("a live deadline must let the conversion produce the conflicted candidate");
        assert!(
            result.detected_count >= 1,
            "expected at least one fan-in polarity conflict, got {}",
            result.detected_count
        );
        assert!(
            !result.candidates.is_empty(),
            "expected the conversion to emit at least one coordinated candidate"
        );
    }

    /// Issue #2350: an already-elapsed deadline must stop the conversion scan
    /// before any candidate is converted, proving the dispatch closure
    /// actually threads `deadline` through rather than passing `&None`.
    #[test]
    fn fanin_polarity_spec_honours_an_elapsed_deadline() {
        let creature = Arc::new(fanin_polarity_creature());
        let hidden: Arc<Vec<(String, String, f32)>> =
            Arc::new(vec![("h-0".to_string(), "TANH".to_string(), 0.0)]);
        let cache = Arc::new(fanin_polarity_cache());
        let topo = Arc::new(
            super::super::detection::topology_cache::CreatureTopologyCache::new(&creature),
        );
        let deadline = Some(std::time::SystemTime::UNIX_EPOCH);

        let specs = build_discovery_module_specs(
            &creature,
            &hidden,
            &cache,
            &topo,
            CostFunctionHint::Unknown,
            TaskDescriptor::neutral(),
            deadline,
            &Arc::new(EvidenceFusionRun::control()),
        );

        let spec = specs
            .into_iter()
            .find(|s| s.phase_name == "fanin_polarity_conflict_detection")
            .expect("fan-in polarity conflict detection must be registered as a discovery module");

        assert!(
            (spec.detect_fn)().is_none(),
            "an elapsed deadline must stop the conversion before any candidate is produced"
        );
    }

    /// Issue #2479: a forward-only creature with `fan_in` inputs `in-0..`, one
    /// hidden neuron `h0` (squash `hidden_squash`) fed by all of them, and one
    /// output `o0` (squash `output_squash`) fed by `h0`. Each deadline-aware
    /// site below is driven through this shape with a small record fixture.
    fn deadline_site_creature(
        hidden_squash: &str,
        output_squash: &str,
        fan_in: usize,
    ) -> CreatureJson {
        let mut neurons: Vec<NeuronJson> = (0..fan_in)
            .map(|i| NeuronJson {
                uuid: format!("in-{i}"),
                neuron_type: "input".to_string(),
                squash: "IDENTITY".to_string(),
                bias: 0.0,
            })
            .collect();
        neurons.push(NeuronJson {
            uuid: "h0".to_string(),
            neuron_type: "hidden".to_string(),
            squash: hidden_squash.to_string(),
            bias: 0.0,
        });
        neurons.push(NeuronJson {
            uuid: "o0".to_string(),
            neuron_type: "output".to_string(),
            squash: output_squash.to_string(),
            bias: 0.0,
        });
        let mut synapses: Vec<SynapseJson> = (0..fan_in)
            .map(|i| SynapseJson {
                from_uuid: format!("in-{i}"),
                to_uuid: "h0".to_string(),
                weight: 1.0,
                synapse_type: None,
            })
            .collect();
        synapses.push(SynapseJson {
            from_uuid: "h0".to_string(),
            to_uuid: "o0".to_string(),
            weight: 1.0,
            synapse_type: None,
        });
        CreatureJson {
            neurons,
            synapses,
            input: fan_in,
            output: 1,
        }
    }

    /// Issue #2479: 40 records with activation and pre-activation rising across
    /// [0.1, 0.3] (far below the threshold for TANH range, dynamic-range and
    /// output-compression checks) and errors alternating 0.8 / 0.2, so |error| is
    /// uncorrelated with activation (rank correlation near 0).
    #[allow(clippy::cast_precision_loss)]
    fn narrow_range_records(uuid: &str) -> Vec<DiscoverRecord> {
        (0..40u32)
            .map(|i| {
                let activation = 0.1 + 0.2 * (i as f32) / 39.0;
                let error = if i % 2 == 0 { 0.8 } else { 0.2 };
                DiscoverRecord::new(
                    i,
                    uuid.to_string(),
                    Some(activation),
                    activation,
                    vec![error],
                )
            })
            .collect()
    }

    /// Issue #2479: 40 records with half the samples at the sentinel `-1.0` and
    /// half in [0.5, 0.9]. As the recorder writes them, only the output `o0`
    /// carries errors: constant at the sentinel, varying elsewhere, which the
    /// sentinel-cluster rule accepts.
    #[allow(clippy::cast_precision_loss)]
    fn sentinel_records(uuid: &str) -> Vec<DiscoverRecord> {
        let errors = |error: f32| {
            if uuid == "o0" { vec![error] } else { vec![] }
        };
        (0..40u32)
            .map(|i| {
                if i < 20 {
                    DiscoverRecord::new(i, uuid.to_string(), Some(-1.0), -1.0, errors(0.1))
                } else {
                    let activation = 0.5 + 0.4 * ((i - 20) as f32) / 19.0;
                    let error = if i % 2 == 0 { 0.0 } else { 0.5 };
                    DiscoverRecord::new(
                        i,
                        uuid.to_string(),
                        Some(activation),
                        activation,
                        errors(error),
                    )
                }
            })
            .collect()
    }

    /// Issue #2479: 40 RELU records with pre-activation `(i - 20) / 10`,
    /// activation `max(0, value)` and a consistent error near 0.15, the shape
    /// the squash-rescale detector is known to qualify (Issue #548 fixture).
    #[allow(clippy::cast_precision_loss)]
    fn squash_rescale_records(uuid: &str) -> Vec<DiscoverRecord> {
        (0..40u32)
            .map(|i| {
                let value = (i as f32 - 20.0) / 10.0;
                DiscoverRecord::new(
                    i,
                    uuid.to_string(),
                    Some(value),
                    value.max(0.0),
                    vec![0.15 + (i as f32 * 0.002).sin() * 0.02],
                )
            })
            .collect()
    }

    /// Issue #2479: a record cache whose loader serves `records(uuid)` for any
    /// neuron the spec asks about.
    fn deadline_site_cache(records: fn(&str) -> Vec<DiscoverRecord>) -> cache::RecordCache {
        cache::RecordCache::with_loader(
            "test.parquet",
            Arc::new(
                move |_file: &str, uuid: &str| -> anyhow::Result<Vec<DiscoverRecord>> {
                    Ok(records(uuid))
                },
            ),
        )
    }

    /// Issue #2479: build the dispatch specs for `creature` with `deadline` and
    /// run the detect closure registered under `phase`.
    fn run_deadline_site(
        creature: &CreatureJson,
        records: fn(&str) -> Vec<DiscoverRecord>,
        phase: &str,
        deadline: Option<SystemTime>,
    ) -> Option<discovery_dispatch::DiscoveryDetectionResult> {
        let creature = Arc::new(creature.clone());
        let hidden_squash = creature
            .neurons
            .iter()
            .find(|n| n.neuron_type == "hidden")
            .expect("the site creature has one hidden neuron")
            .squash
            .clone();
        let hidden: Arc<Vec<(String, String, f32)>> =
            Arc::new(vec![("h0".to_string(), hidden_squash, 0.0)]);
        let cache = Arc::new(deadline_site_cache(records));
        let topo = Arc::new(
            super::super::detection::topology_cache::CreatureTopologyCache::new(&creature),
        );
        let specs = build_discovery_module_specs(
            &creature,
            &hidden,
            &cache,
            &topo,
            CostFunctionHint::Unknown,
            TaskDescriptor::neutral(),
            deadline,
            &Arc::new(EvidenceFusionRun::control()),
        );
        let spec = specs
            .into_iter()
            .find(|s| s.phase_name == phase)
            .unwrap_or_else(|| panic!("{phase} must be registered as a discovery module"));
        (spec.detect_fn)()
    }

    /// Issue #2479: a live deadline must let the site emit at least one candidate
    /// (positive control), and an already-elapsed deadline must leave it with
    /// fewer. A site that drops its `deadline` keeps the full candidate set under
    /// an elapsed deadline and fails the second assertion.
    fn assert_site_threads_deadline(
        phase: &str,
        creature: &CreatureJson,
        records: fn(&str) -> Vec<DiscoverRecord>,
    ) {
        let live_deadline = Some(SystemTime::now() + Duration::from_secs(3_600));
        let live = run_deadline_site(creature, records, phase, live_deadline)
            .unwrap_or_else(|| panic!("{phase}: a live deadline must produce a detection"));
        assert!(
            !live.candidates.is_empty(),
            "{phase}: positive control must emit at least one candidate under a live deadline"
        );

        let elapsed = run_deadline_site(creature, records, phase, Some(SystemTime::UNIX_EPOCH));
        let elapsed_count = elapsed.map_or(0, |result| result.candidates.len());
        assert!(
            elapsed_count < live.candidates.len(),
            "{phase}: an elapsed deadline must leave fewer candidates ({elapsed_count}) than a live deadline ({}); the dispatch closure is not threading its deadline",
            live.candidates.len(),
        );
    }

    /// Issue #2479: `bottleneck_detection` must convert through
    /// `bottleneck_neurons_to_coordinated_candidates_with_deadline`.
    #[test]
    fn bottleneck_spec_threads_deadline_to_conversion() {
        assert_site_threads_deadline(
            "bottleneck_detection",
            &deadline_site_creature("TANH", "IDENTITY", 3),
            narrow_range_records,
        );
    }

    /// Issue #2479: `restricted_range_detection` must convert through
    /// `restricted_range_to_coordinated_candidates_with_deadline`.
    #[test]
    fn restricted_range_spec_threads_deadline_to_conversion() {
        assert_site_threads_deadline(
            "restricted_range_detection",
            &deadline_site_creature("TANH", "IDENTITY", 1),
            narrow_range_records,
        );
    }

    /// Issue #2479: `operating_point_analysis` must convert through
    /// `operating_point_to_coordinated_candidates_with_deadline`.
    #[test]
    fn operating_point_spec_threads_deadline_to_conversion() {
        assert_site_threads_deadline(
            "operating_point_analysis",
            &deadline_site_creature("TANH", "IDENTITY", 1),
            narrow_range_records,
        );
    }

    /// Issue #2479: `monotonicity_detection` must convert through
    /// `non_monotonic_neurons_to_coordinated_candidates_with_deadline`.
    #[test]
    fn monotonicity_spec_threads_deadline_to_conversion() {
        assert_site_threads_deadline(
            "monotonicity_detection",
            &deadline_site_creature("TANH", "IDENTITY", 1),
            narrow_range_records,
        );
    }

    /// Issue #2479: `squash_weight_rescale_detection` must detect through
    /// `detect_squash_weight_rescale_candidates_with_deadline`, so an elapsed
    /// deadline stops the detection before any hidden neuron is evaluated.
    #[test]
    fn squash_weight_rescale_spec_threads_deadline_to_detection() {
        assert_site_threads_deadline(
            "squash_weight_rescale_detection",
            &deadline_site_creature("RELU", "IDENTITY", 1),
            squash_rescale_records,
        );
    }

    /// Issue #2479: `sentinel_value_gating` must convert through
    /// `sentinel_gating_to_coordinated_candidates_with_deadline`.
    #[test]
    fn sentinel_gating_spec_threads_deadline_to_conversion() {
        assert_site_threads_deadline(
            "sentinel_value_gating",
            &deadline_site_creature("TANH", "IDENTITY", 1),
            sentinel_records,
        );
    }

    /// Issue #2637: `observation_utilisation_detection` must load the outputs'
    /// records too, and convert with its deadline.
    #[test]
    fn observation_utilisation_spec_threads_deadline_to_conversion() {
        assert_site_threads_deadline(
            "observation_utilisation_detection",
            &deadline_site_creature("TANH", "IDENTITY", 1),
            sentinel_records,
        );
    }

    /// Issue #2479: `output_range_compression_detection` must convert through
    /// `output_range_compression_to_coordinated_candidates_with_deadline`.
    #[test]
    fn output_range_compression_spec_threads_deadline_to_conversion() {
        assert_site_threads_deadline(
            "output_range_compression_detection",
            &deadline_site_creature("TANH", "TANH", 1),
            narrow_range_records,
        );
    }
}
