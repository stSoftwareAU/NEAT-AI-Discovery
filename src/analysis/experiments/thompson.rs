//! Beta sampling for Thompson draws.

use rand::{RngExt, rngs::StdRng};

/// Above this a Beta parameter no longer changes the sample measurably, and
/// larger values would overflow the gamma sampler.
const MAX_SHAPE: f64 = 1e15;

/// Draw from `Beta(alpha, beta)` as a ratio of two gamma samples.
///
/// Both parameters must be at least 1, which every module posterior is.
pub(super) fn sample_beta(alpha: f64, beta: f64, rng: &mut StdRng) -> f64 {
    let x = sample_gamma(alpha, rng);
    let y = sample_gamma(beta, rng);
    x / (x + y)
}

/// Marsaglia and Tsang (2000), valid for `shape >= 1`.
fn sample_gamma(shape: f64, rng: &mut StdRng) -> f64 {
    let d = shape.clamp(1.0, MAX_SHAPE) - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let normal = sample_normal(rng);
        let v = (1.0 + c * normal).powi(3);
        if v <= 0.0 {
            continue;
        }
        let uniform: f64 = rng.random::<f64>().max(f64::MIN_POSITIVE);
        if uniform.ln() < 0.5 * normal * normal + d * (1.0 - v + v.ln()) {
            return d * v;
        }
    }
}

/// One standard normal sample (Box-Muller).
fn sample_normal(rng: &mut StdRng) -> f64 {
    let radius = (-2.0 * rng.random::<f64>().max(f64::MIN_POSITIVE).ln()).sqrt();
    radius * (std::f64::consts::TAU * rng.random::<f64>()).cos()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    fn mean_and_variance(alpha: f64, beta: f64) -> (f64, f64) {
        const DRAWS: usize = 40_000;
        let mut rng = StdRng::seed_from_u64(7);
        let samples: Vec<f64> = (0..DRAWS)
            .map(|_| sample_beta(alpha, beta, &mut rng))
            .collect();
        assert!(samples.iter().all(|s| (0.0..=1.0).contains(s)));
        #[allow(clippy::cast_precision_loss)]
        let n = DRAWS as f64;
        let mean = samples.iter().sum::<f64>() / n;
        let variance = samples.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / n;
        (mean, variance)
    }

    #[test]
    fn samples_match_the_beta_moments() {
        for (alpha, beta) in [(1.0, 1.0), (3.0, 7.5), (40.0, 10.0), (500.0, 500.0)] {
            let total: f64 = alpha + beta;
            let expected_mean = alpha / total;
            let expected_variance = alpha * beta / (total * total * (total + 1.0));
            let (mean, variance) = mean_and_variance(alpha, beta);
            assert!((mean - expected_mean).abs() < 0.01, "Beta({alpha}, {beta})");
            assert!(
                (variance / expected_variance - 1.0).abs() < 0.05,
                "Beta({alpha}, {beta}): variance {variance} vs {expected_variance}"
            );
        }
    }

    #[test]
    fn extreme_parameters_stay_finite() {
        let mut rng = StdRng::seed_from_u64(1);
        for (alpha, beta) in [(1.0, f64::MAX), (4.3e9, 1.0), (f64::MAX, f64::MAX)] {
            let sample = sample_beta(alpha, beta, &mut rng);
            assert!(sample.is_finite() && (0.0..=1.0).contains(&sample));
        }
    }
}
