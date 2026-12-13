//! Tests for GPU batch evaluation functionality.
//!
//! Tests cover:
//! - GPU batch evaluation edge cases
//! - Batch result merging

#![allow(clippy::cast_precision_loss)] // Intentional numeric casts for GPU/neural network computation (Issue #873)
use super::common::*;

#[test]
fn merge_batch_results_preserves_order_with_empty_samples() {
    let flags = vec![false, true, false, true];
    let merged = GpuAnalyzer::merge_batch_results(
        &flags,
        vec![
            HelpfulStats {
                positive_count: 1,
                ..HelpfulStats::default()
            },
            HelpfulStats {
                positive_count: 2,
                ..HelpfulStats::default()
            },
        ],
    );

    assert_eq!(
        merged.len(),
        flags.len(),
        "Merged results should match input batch length"
    );
    assert_eq!(
        merged[0].positive_count, 1,
        "First non-empty sample should remain first"
    );
    assert_eq!(
        merged[1].positive_count, 0,
        "Empty samples should produce default stats"
    );
    assert_eq!(
        merged[2].positive_count, 2,
        "Second non-empty sample should remain in original position"
    );
    assert_eq!(
        merged[3].positive_count, 0,
        "Trailing empty samples should also produce defaults"
    );
}
