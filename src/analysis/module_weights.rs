//! Per-module success rate tracking for adaptive discovery weighting (Issue #485).
//!
//! Tracks which discovery modules produce candidates that are accepted or rejected
//! by NEAT-AI's ablation testing. Uses Bayesian smoothing (Beta(1,1) prior) to
//! provide robust success rate estimates even with limited data.
//!
//! ## Design
//!
//! - Each discovery module (saturation, dead neuron, bottleneck, etc.) gets its own
//!   success/failure counter.
//! - Boost factors are computed from Bayesian success rates, clamped to [0.5, 2.0].
//! - Modules with insufficient data receive a neutral boost (1.0).
//! - No module is ever entirely starved — the minimum boost is 0.5, not 0.0.
//!
//! ## Usage
//!
//! The tracker is populated during `run_discovery_modules_parallel()` with the number
//! of candidates each module produced. Accept/reject outcomes are recorded externally
//! by the NEAT-AI controller when ablation results are available.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)] // Intentional numeric casts for GPU/neural network computation (Issue #873)
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use super::constants::{MIN_BOOST_SAMPLES, MODULE_GATE_THRESHOLD};

/// Per-module success/failure statistics.
///
/// Tracks how many candidates from each discovery module have been accepted or
/// rejected, plus total candidates produced and pre-filtering soft failures.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ModuleStats {
    /// Total number of candidates from this module that were ablation-tested.
    pub attempts: u32,
    /// Number of candidates from this module that passed ablation testing.
    pub successes: u32,
    /// Total candidates produced by this module (may exceed attempts if some
    /// candidates have not yet been tested).
    pub candidates_produced: u32,
    /// Weighted count of pre-filtering failures (Issue #1060).
    ///
    /// When candidates are filtered out during post-processing (e.g., below
    /// threshold, deduplicated, budget exceeded), they are recorded here with
    /// a configurable weight (default 0.5× a real ablation failure). This
    /// provides negative feedback for modules that consistently generate
    /// candidates that fail filtering, addressing survivorship bias.
    #[serde(default)]
    pub soft_failures: f64,
}

impl ModuleStats {
    /// Returns the Bayesian success rate using Beta distribution posterior mean.
    ///
    /// Uses a Beta(1,1) prior, incorporating both real ablation failures and
    /// weighted pre-filtering soft failures (Issue #1060):
    /// - No data → 0.5 (neutral prior)
    /// - Converges to raw success rate with many samples
    /// - Soft failures increase the effective failure count
    /// - Never returns exactly 0.0 or 1.0
    ///
    /// Total for any field values (Issue #2222): a deserialised record can
    /// break the invariants `record()` keeps, so `successes` is clamped to
    /// `attempts` and a non-finite or negative `soft_failures` counts as 0.0.
    /// The result is always finite and within [0, 1].
    pub fn success_rate(&self) -> f64 {
        let (alpha, beta) = self.posterior();
        alpha / (alpha + beta)
    }

    /// The Beta posterior parameters `(alpha, beta)` behind
    /// [`Self::success_rate`], sanitised in the same way (Issue #2630).
    ///
    /// Both are at least 1. A module with no evidence returns the `(1, 1)` prior.
    pub fn posterior(&self) -> (f64, f64) {
        let soft_failures = if self.soft_failures.is_finite() && self.soft_failures > 0.0 {
            self.soft_failures
        } else {
            0.0
        };
        let successes = self.successes.min(self.attempts);
        let real_failures = (self.attempts - successes) as f64;
        (successes as f64 + 1.0, real_failures + soft_failures + 1.0)
    }
}

/// Tracker for per-discovery-module outcomes.
///
/// Serialisable to JSON for persistence alongside the creature, enabling
/// cross-run module effectiveness memory.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ModuleOutcomeTracker {
    modules: HashMap<String, ModuleStats>,
}

impl Default for ModuleOutcomeTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl ModuleOutcomeTracker {
    /// Creates a new empty tracker.
    pub fn new() -> Self {
        Self {
            modules: HashMap::new(),
        }
    }

    /// Returns true if no modules have been tracked.
    pub fn is_empty(&self) -> bool {
        self.modules.is_empty()
    }

    /// Returns the number of distinct modules being tracked.
    pub fn module_count(&self) -> usize {
        self.modules.len()
    }

    /// Records an accept/reject outcome for a module's candidate.
    pub fn record(&mut self, module_name: &str, succeeded: bool) {
        let stats = self.modules.entry(module_name.to_string()).or_default();
        stats.attempts += 1;
        if succeeded {
            stats.successes += 1;
        }
    }

    /// Records the number of candidates produced by a module in a single run.
    pub fn record_candidates(&mut self, module_name: &str, count: usize) {
        let stats = self.modules.entry(module_name.to_string()).or_default();
        stats.candidates_produced += count as u32;
    }

    /// Records pre-filtering failures for a module (Issue #1060).
    ///
    /// When candidates are filtered out during post-processing (e.g., below
    /// threshold, deduplicated, budget exceeded), they are recorded as soft
    /// failures with a configurable weight. This provides negative feedback
    /// for modules that consistently generate candidates that fail filtering.
    ///
    /// # Arguments
    ///
    /// * `module_name` — Name of the module whose candidates were filtered.
    /// * `count` — Number of candidates filtered out.
    /// * `weight` — Weight per filtered candidate (typically `SOFT_FAILURE_WEIGHT`).
    pub fn record_soft_failures(&mut self, module_name: &str, count: usize, weight: f64) {
        if count == 0 || weight <= 0.0 {
            return;
        }
        let stats = self.modules.entry(module_name.to_string()).or_default();
        stats.soft_failures += count as f64 * weight.clamp(0.0, 1.0);
    }

    /// Returns the statistics for a given module.
    ///
    /// Returns default (empty) stats for unknown modules.
    pub fn stats(&self, module_name: &str) -> ModuleStats {
        self.modules.get(module_name).cloned().unwrap_or_default()
    }

    /// Returns all module statistics as a map.
    pub fn all_stats(&self) -> &HashMap<String, ModuleStats> {
        &self.modules
    }

    /// Applies a decay factor to all module statistics (Issue #603).
    ///
    /// Multiplies `attempts` and `successes` by the given `factor` (clamped to [0.0, 1.0]),
    /// rounding down. This prevents historical data from permanently biasing allocation
    /// by gradually reducing the weight of old outcomes.
    ///
    /// - `factor = 1.0` — no change (preserve all history)
    /// - `factor = 0.5` — halve all counts (moderate decay)
    /// - `factor = 0.0` — clear all counts (full reset)
    ///
    /// The success rate is approximately preserved because both numerator and denominator
    /// are scaled by the same factor.
    pub fn apply_decay(&mut self, factor: f64) {
        let factor = factor.clamp(0.0, 1.0);
        for stats in self.modules.values_mut() {
            stats.attempts = (stats.attempts as f64 * factor).round() as u32;
            stats.successes = (stats.successes as f64 * factor).round() as u32;
            stats.candidates_produced = (stats.candidates_produced as f64 * factor).round() as u32;
            stats.soft_failures *= factor;
            // Ensure successes never exceeds attempts after rounding.
            if stats.successes > stats.attempts {
                stats.successes = stats.attempts;
            }
        }
    }

    /// Returns a scoring boost factor for candidates from the given module.
    ///
    /// The boost is based on the Bayesian success rate. Modules with higher
    /// success rates get a larger boost.
    ///
    /// Returns 1.0 (neutral) when:
    /// - The module is unknown (no data)
    /// - There are fewer than [`MIN_BOOST_SAMPLES`] attempts (insufficient data)
    ///
    /// The boost factor is computed as: `2.0 * success_rate`, clamped to [0.5, 2.0].
    pub fn module_boost(&self, module_name: &str) -> f64 {
        let Some(stats) = self.modules.get(module_name) else {
            return 1.0;
        };

        if (stats.attempts as usize) < MIN_BOOST_SAMPLES {
            return 1.0;
        }

        let rate = stats.success_rate();
        (2.0 * rate).clamp(0.5, 2.0)
    }

    /// Returns whether a module is gated (should be skipped) based on its
    /// historical success rate (Issue #1060).
    ///
    /// A module is gated when:
    /// 1. It has at least [`MIN_BOOST_SAMPLES`] attempts (sufficient data)
    /// 2. Its Bayesian success rate is below `threshold`
    ///
    /// Modules with insufficient data are never gated, allowing the system
    /// to gather data before making gating decisions.
    pub fn is_gated(&self, module_name: &str, threshold: f64) -> bool {
        let Some(stats) = self.modules.get(module_name) else {
            return false;
        };

        if (stats.attempts as usize) < MIN_BOOST_SAMPLES {
            return false;
        }

        stats.success_rate() < threshold
    }

    /// Returns whether a module is gated using the default threshold
    /// ([`MODULE_GATE_THRESHOLD`]).
    pub fn is_gated_default(&self, module_name: &str) -> bool {
        self.is_gated(module_name, MODULE_GATE_THRESHOLD)
    }
}

/// Allocate time budgets to discovery modules based on historical yield (Issue #603).
///
/// Returns a map from module name to allocated time in milliseconds. The allocation
/// strategy is:
///
/// 1. **Sufficient history**: Modules with >= [`MIN_BOOST_SAMPLES`] attempts get time
///    proportional to their Bayesian success rate, with a minimum floor of 0.5 to
///    prevent starvation.
/// 2. **Sparse history**: Modules with fewer attempts get a neutral weight (1.0),
///    equivalent to proportional allocation.
/// 3. **Decay factor**: The `decay_factor` parameter (0.0–1.0) blends between equal
///    allocation (0.0) and fully history-driven allocation (1.0). This prevents
///    historical data from permanently biasing the allocation.
///
/// # Arguments
///
/// * `module_names` — The names of modules to allocate time for.
/// * `tracker` — Historical outcome tracker with per-module success/failure data.
/// * `total_ms` — Total time budget to distribute across all modules.
/// * `decay_factor` — How much historical data influences allocation (0.0 = equal, 1.0 = full).
pub fn allocate_time_budgets(
    module_names: &[String],
    tracker: &ModuleOutcomeTracker,
    total_ms: u64,
    decay_factor: f64,
) -> HashMap<String, u64> {
    let mut budgets = HashMap::new();
    if module_names.is_empty() || total_ms == 0 {
        return budgets;
    }

    let decay_factor = decay_factor.clamp(0.0, 1.0);

    // Compute a weight for each module based on historical yield.
    // Modules with sufficient data get a weight derived from their Bayesian success rate.
    // Modules without sufficient data get a neutral weight (1.0).
    let equal_weight = 1.0;
    let min_adaptive_weight = 0.5;

    let weights: Vec<f64> = module_names
        .iter()
        .map(|name| {
            let stats = tracker.stats(name);
            let adaptive_weight = if (stats.attempts as usize) >= MIN_BOOST_SAMPLES {
                // Use success rate as the weight, with a floor to prevent starvation.
                stats.success_rate().max(min_adaptive_weight)
            } else {
                // Insufficient data — neutral weight.
                equal_weight
            };
            // Blend between equal and adaptive based on decay factor.
            equal_weight * (1.0 - decay_factor) + adaptive_weight * decay_factor
        })
        .collect();

    let total_weight: f64 = weights.iter().sum();
    if total_weight <= 0.0 {
        // Safety: shouldn't happen with the floor, but fall back to equal.
        let per_module = total_ms / module_names.len() as u64;
        for name in module_names {
            budgets.insert(name.clone(), per_module);
        }
        return budgets;
    }

    // Distribute time proportionally, handling rounding.
    let mut allocated: u64 = 0;
    for (i, name) in module_names.iter().enumerate() {
        let share = if i == module_names.len() - 1 {
            // Last module gets the remainder to avoid rounding loss.
            total_ms - allocated
        } else {
            let fraction = weights[i] / total_weight;
            (total_ms as f64 * fraction).round() as u64
        };
        budgets.insert(name.clone(), share);
        allocated += share;
    }

    budgets
}

/// Configuration for adaptive candidate budget allocation (Issue #967).
///
/// Controls how candidate generation budgets are distributed across discovery
/// modules based on their historical success rates.
#[derive(Debug, Clone)]
pub struct CandidateBudgetConfig {
    /// Base number of candidates per module before adaptive scaling.
    pub base_candidates: usize,
    /// Maximum total candidates across all modules (global cap).
    pub global_max_candidates: usize,
    /// Minimum allocation factor (floor). Modules never receive fewer than
    /// `base_candidates * min_allocation_factor` candidates.
    pub min_allocation_factor: f64,
    /// Maximum allocation factor (ceiling). Modules never receive more than
    /// `base_candidates * max_allocation_factor` candidates.
    pub max_allocation_factor: f64,
}

impl Default for CandidateBudgetConfig {
    fn default() -> Self {
        Self {
            base_candidates: 10,
            global_max_candidates: 500,
            min_allocation_factor: 0.5,
            max_allocation_factor: 2.0,
        }
    }
}

/// Allocate candidate generation budgets to discovery modules based on historical
/// success rates (Issue #967).
///
/// Each module receives a number of candidate slots proportional to its Bayesian
/// success rate, clamped to [`CandidateBudgetConfig::min_allocation_factor`] –
/// [`CandidateBudgetConfig::max_allocation_factor`] times the base allocation.
/// The total is capped by [`CandidateBudgetConfig::global_max_candidates`].
///
/// Modules with insufficient history (fewer than [`MIN_BOOST_SAMPLES`] attempts)
/// receive the base allocation (neutral).
///
/// # Arguments
///
/// * `module_names` — Names of modules to allocate budgets for.
/// * `tracker` — Historical outcome tracker with per-module success/failure data.
/// * `config` — Budget allocation configuration.
///
/// # Returns
///
/// A map from module name to allocated candidate count.
pub fn allocate_candidate_budgets(
    module_names: &[String],
    tracker: &ModuleOutcomeTracker,
    config: &CandidateBudgetConfig,
) -> HashMap<String, usize> {
    let mut budgets = HashMap::new();
    if module_names.is_empty() {
        return budgets;
    }

    // Compute per-module allocation factors based on success rate.
    let factors: Vec<f64> = module_names
        .iter()
        .map(|name| {
            let stats = tracker.stats(name);
            if (stats.attempts as usize) < MIN_BOOST_SAMPLES {
                // Insufficient data — neutral allocation.
                1.0
            } else {
                // Scale factor: 2.0 * success_rate, clamped to [min, max].
                let rate = stats.success_rate();
                (2.0 * rate).clamp(config.min_allocation_factor, config.max_allocation_factor)
            }
        })
        .collect();

    // Compute raw budgets (before global cap).
    let mut raw_budgets: Vec<usize> = factors
        .iter()
        .map(|&factor| {
            let raw = (config.base_candidates as f64 * factor).round() as usize;
            // Ensure every module gets at least 1 candidate.
            raw.max(1)
        })
        .collect();

    // Apply global cap: scale down proportionally if total exceeds cap.
    let total: usize = raw_budgets.iter().sum();
    if total > config.global_max_candidates {
        let scale = config.global_max_candidates as f64 / total as f64;
        for budget in &mut raw_budgets {
            *budget = ((*budget as f64) * scale).round() as usize;
            // Ensure every module still gets at least 1 candidate after scaling.
            if *budget == 0 {
                *budget = 1;
            }
        }
    }

    // Log allocation decisions for observability.
    if super::utils::verbose_enabled() {
        let total_allocated: usize = raw_budgets.iter().sum();
        tracing::debug!(
            modules = module_names.len(),
            base = config.base_candidates,
            global_cap = config.global_max_candidates,
            total_allocated,
            "Candidate budget allocation (Issue #967)"
        );
        for (i, name) in module_names.iter().enumerate() {
            let stats = tracker.stats(name);
            tracing::debug!(
                module = %name,
                budget = raw_budgets[i],
                factor = format!("{:.2}", factors[i]),
                success_rate = format!("{:.3}", stats.success_rate()),
                attempts = stats.attempts,
                "Module candidate budget"
            );
        }
    }

    for (i, name) in module_names.iter().enumerate() {
        budgets.insert(name.clone(), raw_budgets[i]);
    }

    budgets
}

/// Per-module statistics for JSON metadata output.
///
/// A flattened representation of module stats suitable for inclusion in
/// the analysis metadata JSON response.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiscoveryModuleStatsJson {
    /// Name of the discovery module.
    pub module_name: String,
    /// Number of candidates this module produced in the current run.
    pub candidates_produced: usize,
    /// Number of candidates previously tested via ablation (from tracker).
    pub attempts: u32,
    /// Number of previously tested candidates that succeeded (from tracker).
    pub successes: u32,
    /// Bayesian success rate (0.0–1.0). 0.5 when no data available.
    pub success_rate: f64,
    /// Weighted count of pre-filtering soft failures (Issue #1060).
    pub soft_failures: f64,
    /// Whether this module is currently gated (skipped) due to low success
    /// rate (Issue #1060).
    pub gated: bool,
    /// Stable rejection reason naming why this module was never run, when it
    /// was not (Issue #1925). Absent when the module ran — `candidates_produced`
    /// then reports what it actually found.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skipped: Option<String>,
}

/// The module name a candidate's comment starts with: the text before the first
/// `:` or `|`, or `"unknown"` when there is no comment.
pub(crate) fn comment_module_name(candidate: &crate::CoordinatedStructuralCandidateJson) -> &str {
    candidate
        .comment
        .as_deref()
        .and_then(|comment| comment.split([':', '|']).next())
        .map_or("unknown", str::trim)
}

/// Which module proposed each candidate, as dispatch recorded it.
///
/// History is kept under the dispatch name, and many comments don't start with
/// it (`Bimodal neuron h-10: ...` comes from `bimodal neuron detection`), so
/// everything that weighs a candidate by its module's history asks here
/// (Issue #2633). Candidates are matched by their operations, which no scoring
/// step changes.
#[derive(Debug, Default)]
pub struct CandidateProposers {
    /// Candidate ID to the proposing module and the gain it proposed.
    by_id: HashMap<String, (String, f32)>,
}

impl CandidateProposers {
    /// Record that `module` proposed `candidates`.
    ///
    /// When two modules propose the same operations, the higher gain names the
    /// proposer, because cross-module deduplication keeps that candidate.
    pub fn note(&mut self, module: &str, candidates: &[crate::CoordinatedStructuralCandidateJson]) {
        for candidate in candidates {
            let gain = candidate.expected_creature_score_gain;
            let id = super::experiments::candidate_id(candidate);
            if self.by_id.get(&id).is_none_or(|(_, noted)| gain > *noted) {
                self.by_id.insert(id, (module.to_string(), gain));
            }
        }
    }

    /// The module whose history applies to `candidate`: the one that proposed
    /// it, or the name its comment starts with when no module did.
    #[must_use]
    pub fn module_of<'a>(
        &'a self,
        candidate: &'a crate::CoordinatedStructuralCandidateJson,
    ) -> &'a str {
        self.by_id
            .get(&super::experiments::candidate_id(candidate))
            .map_or_else(
                || comment_module_name(candidate),
                |(module, _)| module.as_str(),
            )
    }
}

/// Apply module boost factors to coordinated structural candidate expected gains (Issue #792).
///
/// Multiplies each candidate's `expected_creature_score_gain` by the tracker's
/// `module_boost()` for the module `proposers` names. Candidates from unknown
/// modules or an empty tracker receive a neutral boost (1.0).
pub fn apply_module_boost_to_candidates(
    candidates: &mut [crate::CoordinatedStructuralCandidateJson],
    tracker: &ModuleOutcomeTracker,
    proposers: &CandidateProposers,
) {
    if tracker.is_empty() {
        return;
    }

    for candidate in candidates.iter_mut() {
        let boost = tracker.module_boost(proposers.module_of(candidate));
        if (boost - 1.0).abs() > f64::EPSILON {
            candidate.expected_creature_score_gain *= boost as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ModuleStats, comment_module_name};

    #[test]
    fn a_comment_names_its_module_before_the_first_separator() {
        let mut candidate = crate::CoordinatedStructuralCandidateJson {
            remove_neuron_compensation: None,
            constant_neuron_bias_fold: None,
            operations: vec![],
            expected_creature_score_gain: 0.01,
            comment: None,
        };
        assert_eq!(comment_module_name(&candidate), "unknown");
        for comment in ["saturation detection: found 3", "saturation detection | x"] {
            candidate.comment = Some(comment.to_string());
            assert_eq!(comment_module_name(&candidate), "saturation detection");
        }
    }

    fn stats(attempts: u32, successes: u32, soft_failures: f64) -> ModuleStats {
        ModuleStats {
            attempts,
            successes,
            candidates_produced: 0,
            soft_failures,
        }
    }

    fn assert_bounded(rate: f64) {
        assert!(
            rate.is_finite() && (0.0..=1.0).contains(&rate),
            "got {rate}"
        );
    }

    #[test]
    fn success_rate_well_formed_records_are_unchanged() {
        assert_eq!(stats(0, 0, 0.0).success_rate(), 0.5);
        // Beta(1,1) posterior mean: (3 + 1) / (10 + 2 + 1.5).
        assert_eq!(stats(10, 3, 1.5).success_rate(), 4.0 / 13.5);
        assert_eq!(stats(0, 0, 2.0).success_rate(), 1.0 / 4.0);
    }

    #[test]
    fn success_rate_clamps_successes_to_attempts() {
        let rate = stats(10, 20, 0.0).success_rate();
        assert_bounded(rate);
        assert_eq!(rate, stats(10, 10, 0.0).success_rate());
        assert_eq!(stats(0, u32::MAX, 0.0).success_rate(), 0.5);
        assert_bounded(stats(1, u32::MAX, f64::MAX).success_rate());
    }

    #[test]
    fn success_rate_ignores_negative_soft_failures() {
        let rate = stats(10, 10, -12.0).success_rate();
        assert_bounded(rate);
        assert_eq!(rate, stats(10, 10, 0.0).success_rate());
        assert_eq!(stats(0, 0, -1.0).success_rate(), 0.5);
    }

    #[test]
    fn success_rate_ignores_non_finite_soft_failures() {
        for soft in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let rate = stats(10, 4, soft).success_rate();
            assert_bounded(rate);
            assert_eq!(rate, stats(10, 4, 0.0).success_rate(), "soft {soft}");
            // With no attempts the 0.5 prior must still apply.
            assert_eq!(stats(0, 0, soft).success_rate(), 0.5, "soft {soft}");
        }
    }

    #[test]
    fn success_rate_stays_finite_at_f64_max_soft_failures() {
        let rate = stats(10, 10, f64::MAX).success_rate();
        assert_bounded(rate);
        assert!(rate < 1e-300, "got {rate}");
    }
}
#[test]
fn every_module_gets_at_least_one_candidate_even_with_zero_successes() {
    // Issue #2600: a removal-emitting module with no recorded success
    // must still receive a budget of at least one candidate, before and
    // after the global cap.
    let mut tracker = ModuleOutcomeTracker::default();
    let names: Vec<String> = (0..5).map(|i| format!("module-{i}")).collect();
    let config = CandidateBudgetConfig::default();

    // No recorded attempts: neutral allocation, base candidates each —
    // the invariant under test is the at-least-one floor.
    let budgets = allocate_candidate_budgets(&names, &tracker, &config);
    for name in &names {
        assert!(
            budgets.get(name).copied().unwrap_or(0) >= 1,
            "{name} without history"
        );
    }

    // A module with many recorded failures still gets at least one.
    for _ in 0..50 {
        tracker.record("module-3", false);
    }
    let budgets = allocate_candidate_budgets(&names, &tracker, &config);
    assert!(
        budgets.get("module-3").copied().unwrap_or(0) >= 1,
        "a zero-success removal module must keep a budget"
    );

    // The guarantee survives a global cap smaller than the module count.
    let tiny = CandidateBudgetConfig {
        global_max_candidates: 2,
        ..config
    };
    let many: Vec<String> = (0..12).map(|i| format!("m-{i}")).collect();
    let budgets = allocate_candidate_budgets(&many, &tracker, &tiny);
    for name in &many {
        assert!(
            budgets.get(name).copied().unwrap_or(0) >= 1,
            "{name} under a tiny cap"
        );
    }
}
