//! Gradient flow analysis (Issue #206).
//!
//! Computes gradient flow statistics for neurons to identify those with high
//! learning potential. Analyses activation function derivatives, saturation
//! ratios, and dead neuron ratios.

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)] // Intentional numeric casts for GPU/neural network computation (Issue #873)
use crate::CreatureJson;
use crate::activations::{normalise_squash_name, scalar_slope};
use crate::parquet_format::read_all_records_grouped_by_neuron;
use crate::types::DiscoverRecord;
use anyhow::{Context, Result};

use std::collections::HashMap;

use super::ranking::is_selectable_type;

/// Statistics about gradient flow through a neuron.
///
/// These metrics help identify neurons with high learning potential by analysing:
/// 1. How much error signal can flow through the neuron (gradient magnitude)
/// 2. Whether the neuron is stuck in a saturated region (saturation ratio)
/// 3. Whether the neuron is effectively dead (dead ratio for ReLU-family)
///
/// # Usage in Focus Ranking
///
/// Neurons with high gradient magnitude and low saturation/dead ratios have higher
/// learning potential and should be prioritised for discovery analysis.
///
/// # Example
///
/// ```ignore
/// let stats = GradientFlowStats {
///     avg_gradient_magnitude: 0.75,  // Good gradient flow
///     saturation_ratio: 0.1,          // 10% saturated samples
///     dead_ratio: 0.0,                // No dead samples (not ReLU)
/// };
/// ```
#[derive(Debug, Clone, Copy)]
pub struct GradientFlowStats {
    /// Average gradient magnitude across all samples.
    ///
    /// For a neuron with activation function f(x), this is the average of |f'(x)|
    /// weighted by the error magnitude. Higher values indicate the neuron can
    /// effectively propagate error signals for learning.
    pub avg_gradient_magnitude: f32,

    /// Ratio of samples where the neuron is in a saturated region (0.0 to 1.0).
    ///
    /// Saturation thresholds by activation:
    /// - TANH: |value| > 3 (gradient < 0.01)
    /// - LOGISTIC: |value| > 5 (output near 0 or 1)
    /// - `HARD_TANH`: |value| > 1 (clamped to ±1)
    ///
    /// High saturation ratio means the neuron cannot effectively learn because
    /// the gradient is near zero in the saturated region.
    pub saturation_ratio: f32,

    /// Ratio of samples where the neuron has zero gradient (0.0 to 1.0).
    ///
    /// Primarily relevant for ReLU-family activations:
    /// - `ReLU`: value < 0 (completely dead - zero output and gradient)
    /// - RELU6: value < 0 or value > 6 (dead at both ends)
    /// - SELU: value < 0 has reduced but non-zero gradient
    ///
    /// High dead ratio means the neuron cannot learn from most samples.
    /// For non-ReLU activations, this will typically be 0.0.
    pub dead_ratio: f32,
}

impl Default for GradientFlowStats {
    fn default() -> Self {
        Self {
            avg_gradient_magnitude: 1.0, // Assume full gradient for unknown activations
            saturation_ratio: 0.0,       // Assume not saturated
            dead_ratio: 0.0,             // Assume not dead
        }
    }
}

/// Saturation thresholds for various activation functions.
/// These thresholds define when the gradient becomes effectively zero.
mod saturation_thresholds {
    /// TANH: |x| > 3 means tanh'(x) < 0.01 (effectively saturated)
    pub const TANH_THRESHOLD: f32 = 3.0;

    /// LOGISTIC: |x| > 5 means sigmoid'(x) < 0.007 (effectively saturated)
    pub const LOGISTIC_THRESHOLD: f32 = 5.0;

    /// `HARD_TANH`: |x| >= 1 means output is clamped (gradient = 0)
    pub const HARD_TANH_THRESHOLD: f32 = 1.0;

    /// ARCTAN: |x| > 10 means arctan'(x) < 0.01
    pub const ARCTAN_THRESHOLD: f32 = 10.0;

    /// SOFTSIGN: |x| > 10 means softsign'(x) < 0.008
    pub const SOFTSIGN_THRESHOLD: f32 = 10.0;

    /// Gradient threshold below which we consider the sample "saturated"
    pub const GRADIENT_SATURATION_THRESHOLD: f32 = 0.01;
}

/// The slope of `squash` at `value`, without its sign, and whether the sample is
/// dead: a rectifier that gives nothing and learns nothing.
///
/// The slope is NEAT-AI-core's, the one that training uses. An aggregate
/// function has none of its own, and neither has a name that nobody knows. For
/// both, the gradient is taken to pass through.
fn compute_activation_gradient(squash: &str, value: f32) -> (f32, bool) {
    let gradient = scalar_slope(squash, value).map_or(1.0, f32::abs);
    let is_rectifier = matches!(&*normalise_squash_name(squash), "RELU" | "RELU6");
    (gradient, is_rectifier && value <= 0.0)
}

/// Check if a neuron sample is in a saturated region based on its activation function.
///
/// Saturation means the gradient is effectively zero, preventing learning.
fn is_saturated(squash: &str, value: f32, gradient: f32) -> bool {
    use saturation_thresholds::*;

    // Use function-specific thresholds for common activations
    let saturated_by_threshold = match &*normalise_squash_name(squash) {
        "TANH" => value.abs() > TANH_THRESHOLD,
        "LOGISTIC" => value.abs() > LOGISTIC_THRESHOLD,
        "HARD_TANH" | "CLIPPED" => value.abs() >= HARD_TANH_THRESHOLD,
        "ARCTAN" => value.abs() > ARCTAN_THRESHOLD,
        "SOFTSIGN" => value.abs() > SOFTSIGN_THRESHOLD,
        "RELU6" => !(0.0..=6.0).contains(&value),
        // For other functions, rely on gradient threshold
        _ => false,
    };

    // Also check gradient magnitude as a fallback
    saturated_by_threshold || gradient < GRADIENT_SATURATION_THRESHOLD
}

/// Compute gradient flow statistics for all neurons in a creature.
///
/// This function analyses discovery records to compute gradient flow metrics
/// for each selectable neuron. The metrics help identify neurons with high
/// learning potential by measuring:
///
/// 1. **Gradient magnitude**: Average |f'(value)| across samples
/// 2. **Saturation ratio**: Fraction of samples in saturated region
/// 3. **Dead ratio**: Fraction of samples with zero gradient (ReLU-family)
///
/// # Arguments
/// * `parquet_file` - Path to parquet file containing discovery records
/// * `creature` - The creature to analyse
///
/// # Returns
/// Map from neuron UUID to `GradientFlowStats`
///
/// # Example
///
/// ```ignore
/// let stats = compute_gradient_flow_stats("records.parquet", &creature)?;
/// for (uuid, flow_stats) in &stats {
///     println!("{}: gradient={:.3}, saturated={:.1}%, dead={:.1}%",
///         uuid,
///         flow_stats.avg_gradient_magnitude,
///         flow_stats.saturation_ratio * 100.0,
///         flow_stats.dead_ratio * 100.0
///     );
/// }
/// ```
pub fn compute_gradient_flow_stats(
    parquet_file: &str,
    creature: &CreatureJson,
) -> Result<HashMap<String, GradientFlowStats>> {
    // Build squash map for efficient lookup
    let squash_map = build_squash_map(creature);

    // Load records grouped by neuron
    let records = read_all_records_grouped_by_neuron(parquet_file)
        .context("Failed to read discovery records for gradient flow analysis")?;

    // Compute stats for each neuron
    let stats: HashMap<String, GradientFlowStats> = creature
        .neurons
        .iter()
        .filter(|n| is_selectable_type(&n.neuron_type))
        .filter_map(|neuron| {
            let squash = squash_map.get(&neuron.uuid)?;
            let neuron_records = records.get(&neuron.uuid)?;

            if neuron_records.is_empty() {
                return Some((neuron.uuid.clone(), GradientFlowStats::default()));
            }

            let mut total_gradient = 0.0f64;
            let mut saturated_count = 0u32;
            let mut dead_count = 0u32;
            let mut valid_count = 0u32;

            for record in neuron_records {
                // Use pre-activation value if available, otherwise skip
                let value = match record.value {
                    Some(v) if v.is_finite() => v,
                    _ => continue,
                };

                let (gradient, is_dead) = compute_activation_gradient(squash, value);

                if !gradient.is_finite() {
                    continue;
                }

                valid_count += 1;
                total_gradient += gradient as f64;

                if is_dead {
                    dead_count += 1;
                }

                if is_saturated(squash, value, gradient) {
                    saturated_count += 1;
                }
            }

            if valid_count == 0 {
                return Some((neuron.uuid.clone(), GradientFlowStats::default()));
            }

            let avg_gradient_magnitude = (total_gradient / valid_count as f64) as f32;
            let saturation_ratio = saturated_count as f32 / valid_count as f32;
            let dead_ratio = dead_count as f32 / valid_count as f32;

            Some((
                neuron.uuid.clone(),
                GradientFlowStats {
                    avg_gradient_magnitude,
                    saturation_ratio,
                    dead_ratio,
                },
            ))
        })
        .collect();

    Ok(stats)
}

/// Compute gradient flow stats for a single neuron from its discovery records.
///
/// This is a helper function for use within `rank_focus_neurons` where records
/// are already loaded and we want to avoid re-loading the parquet file.
///
/// # Arguments
/// * `neuron_uuid` - UUID of the neuron
/// * `squash_map` - Map from neuron UUID to squash name
/// * `records` - Discovery records for this neuron
///
/// # Returns
/// `GradientFlowStats` for the neuron
pub(super) fn compute_gradient_flow_for_neuron(
    neuron_uuid: &str,
    squash_map: &HashMap<String, String>,
    records: &[DiscoverRecord],
) -> GradientFlowStats {
    let squash = match squash_map.get(neuron_uuid) {
        Some(s) => s.as_str(),
        None => return GradientFlowStats::default(),
    };

    if records.is_empty() {
        return GradientFlowStats::default();
    }

    let mut total_gradient = 0.0f64;
    let mut saturated_count = 0u32;
    let mut dead_count = 0u32;
    let mut valid_count = 0u32;

    for record in records {
        // Use pre-activation value if available, otherwise skip
        let value = match record.value {
            Some(v) if v.is_finite() => v,
            _ => continue,
        };

        let (gradient, is_dead) = compute_activation_gradient(squash, value);

        if !gradient.is_finite() {
            continue;
        }

        valid_count += 1;
        total_gradient += gradient as f64;

        if is_dead {
            dead_count += 1;
        }

        if is_saturated(squash, value, gradient) {
            saturated_count += 1;
        }
    }

    if valid_count == 0 {
        return GradientFlowStats::default();
    }

    let avg_gradient_magnitude = (total_gradient / valid_count as f64) as f32;
    let saturation_ratio = saturated_count as f32 / valid_count as f32;
    let dead_ratio = dead_count as f32 / valid_count as f32;

    GradientFlowStats {
        avg_gradient_magnitude,
        saturation_ratio,
        dead_ratio,
    }
}

/// Compute a ranking factor from gradient flow statistics.
///
/// This factor adjusts the base ranking score (error × impact) to prioritise
/// neurons with high learning potential:
///
/// ```text
/// factor = (1 - saturation_ratio) × (1 - dead_ratio) × gradient_boost
/// ```
///
/// where `gradient_boost = 0.5 + 0.5 × clamp(avg_gradient_magnitude, 0, 1)`
/// ensures the factor is always positive and rewards higher gradient magnitudes.
///
/// # Returns
/// A factor in range (0.0, 1.0] that multiplies the base ranking score.
pub(super) fn compute_gradient_flow_factor(stats: &GradientFlowStats) -> f32 {
    // Factor for saturation: 1.0 when no saturation, 0.0 when fully saturated
    let saturation_factor = (1.0 - stats.saturation_ratio).max(0.0);

    // Factor for dead neurons: 1.0 when no dead samples, 0.0 when fully dead
    let dead_factor = (1.0 - stats.dead_ratio).max(0.0);

    // Factor for gradient magnitude: boost neurons with higher gradient
    // Clamp to [0, 1] range for consistent scaling, then apply 0.5 + 0.5*x
    // This ensures factor is always >= 0.5 (never completely kills the score)
    let clamped_gradient = stats.avg_gradient_magnitude.clamp(0.0, 1.0);
    let gradient_boost = 0.5 + 0.5 * clamped_gradient;

    // Combine factors multiplicatively
    // Minimum factor is ~0.01 to ensure neurons aren't completely hidden
    (saturation_factor * dead_factor * gradient_boost).max(0.01)
}

/// Build a map from neuron UUID to squash function name.
///
/// Issue #983: Use `clone()` instead of `to_uppercase()` since squash strings
/// are already normalised to uppercase at load time (Issue #771).
pub(super) fn build_squash_map(creature: &CreatureJson) -> HashMap<String, String> {
    creature
        .neurons
        .iter()
        .map(|n| (n.uuid.clone(), n.squash.clone()))
        .collect()
}
