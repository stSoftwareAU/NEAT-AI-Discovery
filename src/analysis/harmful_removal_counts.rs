//! Per-pass accounting for synapse-removal candidates (Issue #2600).
//!
//! The harmful population was deliberately outside the #1802 ledger: nothing
//! counted the existing synapses considered for removal, and nothing named why
//! one was not emitted. This module gives it the same contract the additive
//! populations have:
//!
//! - **considered** — every existing synapse that entered the removal path in
//!   a pass, recorded once at the batch-formation point
//!   (`prepare_harmful_samples`);
//! - **accounted** — every verdict: emitted, or dropped under one of the named
//!   reasons below. Each reason is recorded both here (for the conservation
//!   assertion) and on the caller-facing rejection breakdown (so the
//!   starvation classifier sees the population);
//! - **conservation** — in debug builds, `considered` must equal
//!   `accounted`, asserted through
//!   [`crate::analysis::candidate_reconciliation::reconcile`] with the
//!   [`SURFACE_HARMFUL`] surface at the same finalisation point the synapse
//!   surface uses.
//!
//! No environment variable and no threshold are added; the counts fold into
//! the existing [`RejectionBreakdown`] with additive reason keys.

use std::sync::atomic::{AtomicU32, Ordering};

use crate::analysis::candidate_reconciliation::CandidateLedger;
use crate::analysis::diagnostics::RejectionBreakdown;
use crate::analysis::diagnostics::rejection_reasons::{
    REMOVAL_BELOW_GAIN_FLOOR, REMOVAL_NO_MATCHED_SAMPLES, REMOVAL_NON_FINITE_GAIN,
    REMOVAL_NON_POSITIVE_GAIN, REMOVAL_SKIPPED_BY_DEADLINE, REMOVAL_SOURCE_RECORDS_MISSING,
    REMOVAL_TRUNCATED_BY_CAP,
};

/// Ledger surface name for the removal population, reported in reconciliation
/// logs and assertion messages.
pub const SURFACE_HARMFUL: &str = "harmful";

/// Per-pass counters for the synapse-removal population.
///
/// One instance per analysis pass, shared by every target; the per-target
/// loops stay allocation-free plain integer increments, and the counts fold
/// into the breakdown once at finalisation. The conservation ledger is part
/// of the struct, so every record site sees one unit.
pub struct HarmfulRemovalCounts {
    /// The conservation ledger (considered vs accounted).
    ledger: CandidateLedger,
    /// Existing synapses that entered the removal path.
    pub considered: AtomicU32,
    /// Removal candidates emitted.
    pub emitted: AtomicU32,
    /// Source neuron had no records (cache miss or empty records).
    pub source_records_missing: AtomicU32,
    /// Source and target records matched no samples.
    pub no_matched_samples: AtomicU32,
    /// The scorer predicted a non-positive reduction.
    pub non_positive_gain: AtomicU32,
    /// The post-calibration gain floor dropped the candidate.
    pub below_gain_floor: AtomicU32,
    /// A non-finite gain was rejected before ranking.
    pub non_finite_gain: AtomicU32,
    /// The candidate cap truncated the candidate.
    pub truncated_by_cap: AtomicU32,
    /// The analysis deadline arrived before the synapse was scored.
    pub skipped_by_deadline: AtomicU32,
}

fn add(counter: &AtomicU32, count: usize) {
    if count == 0 {
        return;
    }
    counter.fetch_add(u32::try_from(count).unwrap_or(u32::MAX), Ordering::Relaxed);
}

impl Default for HarmfulRemovalCounts {
    fn default() -> Self {
        Self {
            ledger: CandidateLedger::new(),
            considered: AtomicU32::new(0),
            emitted: AtomicU32::new(0),
            source_records_missing: AtomicU32::new(0),
            no_matched_samples: AtomicU32::new(0),
            non_positive_gain: AtomicU32::new(0),
            below_gain_floor: AtomicU32::new(0),
            non_finite_gain: AtomicU32::new(0),
            truncated_by_cap: AtomicU32::new(0),
            skipped_by_deadline: AtomicU32::new(0),
        }
    }
}

impl HarmfulRemovalCounts {
    /// A synapse entered the removal path (batch formation; never a drop site).
    pub fn record_considered(&self, count: usize) {
        add(&self.considered, count);
        self.ledger.record_considered(count);
    }

    /// A verdict under one of the named reasons.
    pub fn record_reason(&self, reason: &AtomicU32, count: usize) {
        add(reason, count);
        self.ledger.record_accounted(count);
    }

    /// An emitted candidate.
    pub fn record_emitted(&self, count: usize) {
        add(&self.emitted, count);
        self.ledger.record_accounted(count);
    }

    /// The conservation ledger, for the finalisation reconcile.
    pub fn ledger(&self) -> &CandidateLedger {
        &self.ledger
    }

    /// Fold every reason count into the caller-facing breakdown.
    pub fn fold(&self, breakdown: &mut RejectionBreakdown) {
        breakdown.record_many_u32(
            REMOVAL_SOURCE_RECORDS_MISSING,
            Self::read(&self.source_records_missing),
        );
        breakdown.record_many_u32(
            REMOVAL_NO_MATCHED_SAMPLES,
            Self::read(&self.no_matched_samples),
        );
        breakdown.record_many_u32(
            REMOVAL_NON_POSITIVE_GAIN,
            Self::read(&self.non_positive_gain),
        );
        breakdown.record_many_u32(REMOVAL_BELOW_GAIN_FLOOR, Self::read(&self.below_gain_floor));
        breakdown.record_many_u32(REMOVAL_NON_FINITE_GAIN, Self::read(&self.non_finite_gain));
        breakdown.record_many_u32(REMOVAL_TRUNCATED_BY_CAP, Self::read(&self.truncated_by_cap));
        breakdown.record_many_u32(
            REMOVAL_SKIPPED_BY_DEADLINE,
            Self::read(&self.skipped_by_deadline),
        );
    }

    fn read(counter: &AtomicU32) -> u32 {
        counter.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn considered_equals_emitted_plus_reasons() {
        let counts = HarmfulRemovalCounts::default();
        counts.record_considered(4);
        counts.record_emitted(1);
        counts.record_reason(&counts.source_records_missing, 1);
        counts.record_reason(&counts.no_matched_samples, 1);
        counts.record_reason(&counts.non_positive_gain, 1);
        let (considered, accounted) = (counts.ledger().considered(), counts.ledger().accounted());
        assert_eq!(considered, accounted, "the ledger must balance");
    }

    #[test]
    fn an_uncounted_drop_breaks_the_balance() {
        let counts = HarmfulRemovalCounts::default();
        counts.record_considered(2);
        counts.record_emitted(1);
        assert!(
            counts.ledger().considered() != counts.ledger().accounted(),
            "one verdict is missing"
        );
    }

    #[test]
    fn the_reasons_fold_into_the_breakdown_by_name() {
        let counts = HarmfulRemovalCounts::default();
        counts.record_reason(&counts.skipped_by_deadline, 3);
        counts.record_reason(&counts.truncated_by_cap, 2);
        let mut breakdown = crate::analysis::diagnostics::RejectionBreakdown::new();
        counts.fold(&mut breakdown);
        for (reason, counter) in [
            (
                super::REMOVAL_SOURCE_RECORDS_MISSING,
                &counts.source_records_missing,
            ),
            (
                super::REMOVAL_SKIPPED_BY_DEADLINE,
                &counts.skipped_by_deadline,
            ),
            (super::REMOVAL_TRUNCATED_BY_CAP, &counts.truncated_by_cap),
        ] {
            let count = counter.load(Ordering::Relaxed);
            if count > 0 {
                assert_eq!(
                    breakdown.counts().get(reason).copied().unwrap_or(0),
                    count,
                    "the reason {reason} must reach the breakdown"
                );
            }
        }
    }
}
