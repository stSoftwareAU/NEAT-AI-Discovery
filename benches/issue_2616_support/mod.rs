//! Shared synthetic fixture for the Issue #2616 redundant-path benchmarks.
//!
//! Uses only API that exists on the pre-change base so every bench including it
//! compiles against both the old and new source.

use neat_ai_discovery::analysis::detection::redundant_path::{
    ExistingPathContribution, MAX_REDUNDANT_PATH_FAN_IN,
};
use neat_ai_discovery::analysis::samples::HelpfulSample;

/// Weight distribution of the fixture.
#[derive(Clone, Copy)]
pub enum Weights {
    /// Uniform in [-1, 1).
    Random,
    /// Magnitude drawn from {0.25, 0.5} with a random sign, so many ties.
    Tied,
}

impl Weights {
    pub fn label(self) -> &'static str {
        match self {
            Weights::Random => "random",
            Weights::Tied => "tied",
        }
    }
}

/// `SplitMix64` PRNG with caller-supplied fixed seeds.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    #[allow(clippy::cast_precision_loss)]
    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

#[allow(clippy::cast_precision_loss)]
fn samples(pattern: usize, count: usize) -> Vec<HelpfulSample> {
    (0..count)
        .map(|k| HelpfulSample {
            activation: ((k * (pattern + 1)) % 17) as f32 / 16.0,
            avg_error: ((k % 5) as f32 - 2.0) * 0.05,
            target_value: None,
            target_activation: None,
        })
        .collect()
}

/// Build `n_valid` valid paths (40 samples each) with one invalid path
/// (10 samples) after every 7 valid ones.
pub fn paths(n_valid: usize, weights: Weights, seed: u64) -> Vec<ExistingPathContribution> {
    let mut rng = SplitMix64(seed);
    let mut out = Vec::with_capacity(n_valid + n_valid / 7 + 1);
    for i in 0..n_valid {
        let pattern = (rng.next_u64() % 3) as usize;
        let weight = match weights {
            Weights::Random => rng.next_f32().mul_add(2.0, -1.0),
            Weights::Tied => {
                let magnitude = if rng.next_u64() & 1 == 0 { 0.25 } else { 0.5 };
                if rng.next_u64() & 1 == 0 {
                    magnitude
                } else {
                    -magnitude
                }
            }
        };
        out.push(ExistingPathContribution {
            source_uuid: format!("valid-{i}"),
            existing_weight: weight,
            samples: samples(pattern, 40),
        });
        if (i + 1) % 7 == 0 {
            out.push(ExistingPathContribution {
                source_uuid: format!("invalid-{i}"),
                existing_weight: rng.next_f32(),
                samples: samples(0, 10),
            });
        }
    }
    out
}

/// The pre-change fan-in selection (full stable sort), copied verbatim from
/// base commit 4ed4e1e for before/after comparison.
// The enclosing bench includes this module but does not call this function.
#[allow(dead_code)]
pub fn pre_change_select(
    paths: &[ExistingPathContribution],
) -> (Vec<(usize, &ExistingPathContribution)>, usize) {
    let mut valid: Vec<(usize, &ExistingPathContribution)> = paths
        .iter()
        .enumerate()
        .filter(|(_, p)| p.samples.len() >= 30)
        .collect();
    let paths_skipped = valid.len().saturating_sub(MAX_REDUNDANT_PATH_FAN_IN);
    if paths_skipped > 0 {
        valid.sort_by(|(_, a), (_, b)| b.existing_weight.abs().total_cmp(&a.existing_weight.abs()));
        valid.truncate(MAX_REDUNDANT_PATH_FAN_IN);
        valid.sort_by_key(|(i, _)| *i);
    }
    (valid, paths_skipped)
}
