//! Synapse analysis orchestration
//!
//! Contains the core `analyze_synapses_with_cache_impl` function that coordinates
//! the multi-phase synapse analysis pipeline: building creature lookups, setting
//! up focus targets, running parallel per-target analysis, and assembling results.

use crate::AnalyzeSynapsesInput;
use anyhow::{Context, Result};

use crate::analysis::constants::TARGETS_PER_WAVE;
use crate::analysis::diagnostics::{
    TargetDiagnostics, require_unique_focus, target_saturated_should_abort_pass,
};
use crate::analysis::gpu::{GpuAnalyzer, GpuWorkQueue};
use crate::analysis::shared::AnalyzeSynapsesResult;
use crate::analysis::utils::{
    build_deadline, deadline_passed, log_analysis_start, order_focus_targets,
};

use super::metadata::AtomicMetadata;
use super::preparation;
use super::results::{FinaliseParams, finalise_synapse_results};
use super::target_analysis;
use crate::analysis::cache::RecordCache;

use super::metadata::MergedResults;

use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Internal implementation of synapse analysis with cache.
/// This is called from the public API functions below.
///
/// The `gpu_queue` parameter is mandatory - callers should create it once and reuse it
/// across multiple calls for better performance (avoids ~100ms initialisation overhead).
pub(crate) fn analyze_synapses_with_cache_impl(
    input: &AnalyzeSynapsesInput,
    cache: Arc<RecordCache>,
    gpu_queue: Arc<GpuWorkQueue>,
) -> Result<AnalyzeSynapsesResult> {
    // Phase 1: Build creature lookup maps
    let lookups = preparation::build_creature_lookups(input);

    // Phase 2: Focus target and diagnostics setup
    let unique_focus = require_unique_focus(&input.focus_neurons, "analyse_synapses")
        .context("synapse analysis input validation failed")?;
    let diagnostics = Arc::new(TargetDiagnostics::new(&unique_focus));
    let timing_collector = Arc::new(crate::analysis::shared::TimingCollector::new(
        crate::analysis::utils::gpu_timing_enabled(),
    ));
    let deadline = build_deadline(input.analysis_deadline_ms);

    let mut focus_order: Vec<String> = unique_focus.iter().map(|s| (*s).clone()).collect();
    let focus_neuron_type_map: HashMap<&str, &str> = input
        .creature
        .neurons
        .iter()
        .map(|n| (n.uuid.as_str(), n.neuron_type.as_str()))
        .collect();
    order_focus_targets(&mut focus_order, input.random_seed, &focus_neuron_type_map);

    // Issue #1130: drop targets currently in cooldown after focus filtering,
    // before we incur any per-target analysis cost.
    // Issue #1204: thread the discovery outcome log so cooldown relaxes during
    // a drought when mode/drought signals are available.
    let cooldown_skipped =
        apply_target_cooldown(&mut focus_order, input.discovery_outcome_log.as_ref());

    log_analysis_start(
        "synapse",
        input.analysis_deadline_ms,
        focus_order.len(),
        &focus_order,
    );

    let total_focus_count = focus_order.len();
    let completed_count = Arc::new(AtomicUsize::new(0));

    // GPU is required for analysis. Return a structured error instead of panicking
    // so the TypeScript layer receives a JSON response it can handle gracefully.
    GpuAnalyzer::require_available()?;

    // Phase 3: Shared atomic state for parallel processing (lock-free)
    let metadata = Arc::new(AtomicMetadata::new());
    let analysis_timed_out = Arc::new(AtomicBool::new(false));

    // Phase 4: Compute constant-source threshold
    let constant_source_effect_threshold =
        preparation::compute_constant_source_threshold_from_cache(input, cache.as_ref());

    // Phase 5: Build shared context for per-target analysis
    let mut acceptance_tracker =
        crate::analysis::synapse::adaptive_proposal::AcceptanceTracker::new();
    // Issue #1021: MCMC diagnostics tracker for acceptance rate and diversity metrics
    let mcmc_tracker =
        Arc::new(crate::analysis::diagnostics::mcmc_diagnostics::McmcDiagnosticsTracker::new());
    // Issue #1164: within-batch target-failure short-circuit. Lives for the
    // duration of this orchestration call only.
    let within_batch_failures =
        Arc::new(crate::analysis::within_batch_failures::WithinBatchFailureTracker::new());
    // Issue #1798: per-batch counters for the evaluation drop sites. Same
    // lifetime and sharing model as the within-batch tracker above.
    let evaluation_drops =
        Arc::new(crate::analysis::evaluation_drops::EvaluationDropCounters::new());
    // Issue #1802: per-pass candidate reconciliation ledger for this surface.
    let ledger = Arc::new(crate::analysis::candidate_reconciliation::CandidateLedger::new());
    // Issue #2600: per-pass accounting for the removal population, sharing
    // the same lifetime and model as the additive ledger.
    let harmful_counts =
        Arc::new(crate::analysis::harmful_removal_counts::HarmfulRemovalCounts::default());
    let ctx = Arc::new(target_analysis::TargetAnalysisContext {
        ordered_neurons: Arc::new(lookups.ordered_neurons),
        order_map: Arc::new(lookups.order_map),
        neuron_index: Arc::new(lookups.neuron_index),
        existing_synapses: Arc::new(lookups.existing_synapses),
        existing_synapse_weights: Arc::new(lookups.existing_synapse_weights),
        synapses_by_target: Arc::new(lookups.synapses_by_target),
        neuron_squash_map: Arc::new(lookups.neuron_squash_map),
        neuron_type_map: Arc::new(lookups.neuron_type_map),
        input_neuron_uuids: Arc::new(lookups.input_neuron_uuids),
        used_inputs: Arc::new(lookups.used_inputs),
        neuron_bias_map: Arc::new(lookups.neuron_bias_map),
        constant_source_effect_threshold,
        diagnostics: diagnostics.clone(),
        timing_collector: timing_collector.clone(),
        deadline,
        threshold: 0.0,
        temperature: input.temperature,
        mcmc_tracker: mcmc_tracker.clone(),
        harmful_counts: harmful_counts.clone(),
        within_batch_failures: within_batch_failures.clone(),
        evaluation_drops: evaluation_drops.clone(),
        ledger: ledger.clone(),
    });

    // Phase 6: Process each focus neuron in parallel — thread-local collection (Issue #744)
    //
    // Each thread returns its own TargetAnalysisResults, avoiding mutex contention.
    // Results are merged in a single-threaded pass after the parallel section.
    //
    // Issue #2634: targets run in waves of `TARGETS_PER_WAVE`. What one target
    // learns from others is settled between waves, in focus order, so it cannot
    // depend on which of them happened to finish first.
    let mut per_target_results: Vec<Option<target_analysis::TargetAnalysisResults>> = Vec::new();
    for wave in focus_order.chunks(TARGETS_PER_WAVE) {
        // Issue #4140: skip the remaining targets once target_saturated dominates.
        let saturated = diagnostics.target_saturated_drop_count();
        let productive = per_target_results
            .iter()
            .flatten()
            .any(target_analysis::TargetAnalysisResults::is_productive);
        if target_saturated_should_abort_pass(saturated, saturated, productive) {
            tracing::warn!(
                saturated_drops = saturated,
                "pass aborted: saturation-dominant (target_saturated), remaining targets skipped"
            );
            break;
        }
        let wave_results = wave
            .par_iter()
            .map(|target_uuid| -> Result<Option<target_analysis::TargetAnalysisResults>> {
                if analysis_timed_out.load(Ordering::Relaxed)
                    || deadline_passed(&deadline)
                {
                    if deadline_passed(&deadline) {
                        analysis_timed_out.store(true, Ordering::Relaxed);
                    }
                    return Ok(None);
                }

                let target_results = target_analysis::analyse_single_target(
                    target_uuid,
                    input,
                    cache.as_ref(),
                    &gpu_queue,
                    &ctx,
                    acceptance_tracker.clone(),
                )
                .with_context(|| {
                    format!("failed during synapse analysis for target neuron {target_uuid}")
                })?;

                // Update lock-free atomic metadata
                metadata.merge_atomic(&target_results);

                let completed =
                    completed_count.fetch_add(1, Ordering::Relaxed) + 1;
                crate::watchdog::beat(format!(
                    "synapse analysis → completed {completed}/{total_focus_count} (last target {target_uuid})"
                ));
                Ok(Some(target_results))
            })
            .collect::<Result<Vec<_>>>()?;
        for search in wave_results
            .iter()
            .flatten()
            .flat_map(|result| &result.weight_searches)
        {
            acceptance_tracker.record_search(search);
        }
        per_target_results.extend(wave_results);
    }

    // Issue #1164: surface the within-batch short-circuit savings.
    let within_batch_skips = within_batch_failures.skip_count();
    if within_batch_skips > 0 {
        tracing::info!(
            phase = "synapse",
            within_batch_skipped = within_batch_skips,
            failed_targets = within_batch_failures.failed_target_count(),
            failure_limit = within_batch_failures.failure_limit(),
            "Short-circuited same-target candidates after within-batch failure (Issue #1164)"
        );
    }

    // Phase 7: Single-threaded merge (fast, no contention)
    let collectors = MergedResults::from_per_target(
        per_target_results,
        analysis_timed_out.load(Ordering::Relaxed),
        metadata,
    );

    // Phase 8: Collect results and build final output
    // Issue #1165: scan the failure cache for prediction-vs-actual calibration
    // mismatches and emit structured diagnostic logs + per-entry records on
    // the MCMC tracker before the summary is built.
    if let Some(cache) = input.failure_cache.as_deref() {
        mcmc_tracker.record_calibration_misses_from_cache(
            cache,
            crate::config::calibration_miss_threshold(),
        );
    }
    let mcmc_summary = mcmc_tracker.build_summary();
    // Issue #2601: the per-source sums are read after finalisation; take them
    // out before the collectors move into the finaliser.
    let removal_gain_by_source = collectors.removal_gain_by_source.clone();
    let mut result = finalise_synapse_results(FinaliseParams {
        collectors,
        completed_count,
        total_focus_count,
        diagnostics,
        timing_collector,
        input,
        cache,
        order_map: &ctx.order_map,
        harmful_counts: harmful_counts.clone(),
        mcmc_summary,
        deadline,
    })?;
    // Issue #1796: turn the within-batch short-circuit skips into a rejection
    // reason so the starvation classifier (which reads only the breakdown) can
    // see them. Folded once, from the aggregate count, so the per-candidate
    // result-collection loop stays allocation-free.
    crate::analysis::within_batch_failures::fold_within_batch_skips(
        &within_batch_failures,
        &mut result.metadata.rejection_breakdown,
    );
    // Issue #1798: same treatment for the evaluation drop site — a work item
    // whose samples were all filtered out never reaches the accept gate.
    // Folded once from the aggregate counter, so the per-candidate
    // result-collection loop stays plain integer increments.
    crate::analysis::evaluation_drops::fold_evaluation_drops(
        &evaluation_drops,
        &mut result.metadata.rejection_breakdown,
    );
    // Issue #1791: surface the real cooldown filter return value so the drought
    // diagnostic's `target_cooldown_skipped` metric reflects actual suppression.
    result.metadata.target_cooldown_skipped = cooldown_skipped;
    // Issue #1797: also record it as a rejection reason — the starvation
    // classifier reads only the breakdown, so a dropped target is otherwise
    // invisible to the decision that un-suppresses it.
    crate::analysis::target_failure_tracker::fold_target_cooldown_skips(
        cooldown_skipped,
        &mut result.metadata.rejection_breakdown,
    );
    // Issue #1802: the breakdown is now final for this surface, so reconcile it
    // against the ledger. Every helpful work item that entered result collection
    // must have a recorded verdict; an unaccounted residual is warned about,
    // surfaced as `unaccounted_drop`, and fails CI under strict mode.
    // Issue #2601: propose removing a hidden neuron when the pass predicts
    // that removing all of its outgoing synapses lowers loss — the pure
    // decision over the per-source sums the harmful path already computed.
    {
        let (proposals, measured_terms, unscored) =
            crate::analysis::remove_neuron_net_gain::propose_measured_neuron_removals(
                &input.creature,
                &removal_gain_by_source,
            );
        for _ in 0..unscored {
            result
                .metadata
                .rejection_breakdown
                .record(crate::analysis::diagnostics::rejection_reasons::REMOVAL_UNSCORED_OUTGOING);
        }
        result
            .metadata
            .removal_measured_terms
            .extend(measured_terms);
        result.coordinated_structural_candidates.extend(proposals);
    }

    // Issue #2600: fold the removal-population reasons into the same
    // breakdown, then reconcile the surface — considered equals emitted plus
    // every named reason, asserted under strict mode in debug builds. The
    // emitted count is the final list, after the floor, the finite gate and
    // the cap have each recorded their drops.
    harmful_counts.record_emitted(result.harmful_synapses.len());
    harmful_counts.fold(&mut result.metadata.rejection_breakdown);
    result.metadata.candidate_reconciliation =
        Some(crate::analysis::candidate_reconciliation::reconcile(
            crate::analysis::candidate_reconciliation::SURFACE_SYNAPSE,
            &ledger,
            &mut result.metadata.rejection_breakdown,
        ));
    result.metadata.harmful_reconciliation =
        Some(crate::analysis::candidate_reconciliation::reconcile(
            crate::analysis::harmful_removal_counts::SURFACE_HARMFUL,
            harmful_counts.ledger(),
            &mut result.metadata.rejection_breakdown,
        ));
    Ok(result)
}

/// Drop focus targets in cooldown via the global target-failure tracker
/// (Issue #1130). Returns the number of targets removed so callers can include
/// it in diagnostics alongside the `cooldown_skipped` reason-name convention
/// from Issue #1129.
fn apply_target_cooldown(
    focus_order: &mut Vec<String>,
    discovery_outcome_log: Option<&crate::analysis::discovery_mode::DiscoveryOutcomeLog>,
) -> u32 {
    use crate::analysis::target_failure_tracker::{
        filter_cooldown_targets, filter_cooldown_targets_adaptive, global_tracker,
    };

    let tracker_lock = match global_tracker().lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    if tracker_lock.is_empty() {
        return 0;
    }
    let current_epoch = tracker_lock.current_epoch();
    match discovery_outcome_log {
        Some(log) if !log.is_empty() => {
            let mode = crate::analysis::discovery_mode::decide_mode(
                log,
                crate::config::low_success_rate_threshold(),
                crate::config::conservative_mode_max_epochs(),
            );
            let drought_failures = log.consecutive_trailing_failures();
            filter_cooldown_targets_adaptive(
                focus_order,
                &tracker_lock,
                current_epoch,
                mode,
                drought_failures,
            )
        }
        _ => filter_cooldown_targets(focus_order, &tracker_lock, current_epoch),
    }
}

#[cfg(test)]
mod within_batch_rejection_tests {
    use crate::analysis::diagnostics::rejection_reasons::REJECTION_WITHIN_BATCH_TARGET_SHORT_CIRCUIT;
    use crate::analysis::shared::SynapseAnalysisMetadata;
    use crate::analysis::within_batch_failures::{
        WithinBatchFailureTracker, fold_within_batch_skips,
    };

    /// Drive a batch of same-target candidates through the tracker exactly as
    /// `target_analysis::evaluation::collect_and_process_helpful_results` does:
    /// the first candidate is evaluated and fails (zero improved samples),
    /// every later candidate for that target is short-circuited.
    fn drive_same_target_batch(tracker: &WithinBatchFailureTracker, target: &str, following: u32) {
        assert!(
            !tracker.should_skip(target),
            "the first same-target candidate must be evaluated"
        );
        tracker.record_failure(target);
        for _ in 0..following {
            assert!(
                tracker.should_skip(target),
                "later same-target candidates must be short-circuited"
            );
            tracker.record_skip();
        }
    }

    /// Issue #1796: the short-circuited candidates must surface as
    /// `within_batch_target_short_circuit` in the synapse metadata breakdown
    /// rather than being dropped silently.
    #[test]
    fn within_batch_skips_recorded_as_rejections() {
        const FOLLOWING: u32 = 3;
        let tracker = WithinBatchFailureTracker::with_threshold(1);
        drive_same_target_batch(&tracker, "target-A", FOLLOWING);

        let mut metadata = SynapseAnalysisMetadata::default();
        let folded = fold_within_batch_skips(&tracker, &mut metadata.rejection_breakdown);

        assert_eq!(folded, FOLLOWING);
        assert_eq!(
            metadata
                .rejection_breakdown
                .counts()
                .get(REJECTION_WITHIN_BATCH_TARGET_SHORT_CIRCUIT),
            Some(&FOLLOWING),
            "the surfaced breakdown must report every short-circuited candidate"
        );
        // The recorded counter and the aggregate log source agree, and this
        // surface contributes its own tracker's count only (no double count).
        assert_eq!(metadata.rejection_breakdown.total(), tracker.skip_count());
    }

    /// Each surface owns a distinct tracker, so the two fold-ins cannot double
    /// count: a synapse fold never picks up the neuron surface's skips.
    #[test]
    fn per_surface_trackers_do_not_double_count() {
        let synapse_tracker = WithinBatchFailureTracker::with_threshold(1);
        let neuron_tracker = WithinBatchFailureTracker::with_threshold(1);
        drive_same_target_batch(&synapse_tracker, "target-A", 2);
        drive_same_target_batch(&neuron_tracker, "target-A", 7);

        let mut metadata = SynapseAnalysisMetadata::default();
        fold_within_batch_skips(&synapse_tracker, &mut metadata.rejection_breakdown);

        assert_eq!(
            metadata
                .rejection_breakdown
                .counts()
                .get(REJECTION_WITHIN_BATCH_TARGET_SHORT_CIRCUIT),
            Some(&2),
            "the synapse breakdown must count only the synapse surface's skips"
        );
    }
}
