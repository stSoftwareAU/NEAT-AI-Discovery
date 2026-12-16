//! Activation (squash) functions and name handling.
//!
//! The squash formulas and the squash name table are owned by NEAT-AI-core's
//! dependency-free `neat-compact-f32` crate (`neat_compact_f32::squash`, which
//! `neat-core` re-exports). Discovery uses it instead of `neat-core` so it does not
//! pick up neat-core's `serde_json` float parsing, and so it cannot drift from the
//! NEAT-AI TypeScript/WASM behaviour (Issue #2611).
//!
//! This module only adds:
//! - case-insensitive, trimmed name lookup on top of core's case-sensitive table,
//! - the scalar/aggregate split (aggregate neurons such as MINIMUM/MAXIMUM/IF
//!   cannot be expressed as a pure `f(value)`, so they are treated as non-scalar),
//! - the emit-magnitude bounds used by the impact calculation, and
//! - the approximate inverses used when a target value is missing.
//!
//! Notes:
//! - Discovery records store `value` (pre-activation) and `activation` (post-squash) for
//!   each neuron, and analysis uses **value-domain** errors (see README), so we re-apply
//!   the target squash when simulating candidate contributions.
//! - HYPOT/HYPOTv2 and MEAN are retired in core and are no longer recognised.
//! - SOFTMAX is recognised as core's logistic surrogate.

#![allow(clippy::cast_possible_truncation)] // Intentional numeric casts for GPU/neural network computation (Issue #873)
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::OnceLock;

pub use neat_compact_f32::squash::SquashType;
use neat_compact_f32::squash::{
    SELU_ALPHA, SELU_LAMBDA, apply_squash, squash_name, squash_type_from_name,
};

/// Uppercase, canonical-ish name for an activation.
///
/// We normalise to an uppercase string so matching is case-insensitive and robust to
/// historical naming differences between projects (eg `Softplus` vs `SOFTPLUS`).
pub fn normalise_squash_name(name: &str) -> Cow<'_, str> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Cow::Borrowed("");
    }
    // Fast path: already uppercase ASCII.
    if trimmed.bytes().all(|b| !b.is_ascii_lowercase()) {
        return Cow::Borrowed(trimmed);
    }
    Cow::Owned(trimmed.to_ascii_uppercase())
}

/// Upper-cased canonical core names, built once from core's own name table.
fn uppercase_name_table() -> &'static HashMap<String, SquashType> {
    static TABLE: OnceLock<HashMap<String, SquashType>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut map = HashMap::new();
        for code in 0..=u8::MAX {
            let ty = SquashType::from(code);
            map.entry(squash_name(ty).to_ascii_uppercase())
                .or_insert(ty);
        }
        map
    })
}

/// Parse a squash name into core's [`SquashType`].
///
/// Core owns the name table (canonical names and aliases); this only adds Discovery's
/// historical case-insensitivity and whitespace trimming. Returns `None` for unknown or
/// retired names (eg HYPOT).
pub fn parse_squash(name: &str) -> Option<SquashType> {
    let trimmed = name.trim();
    if let Some(ty) = squash_type_from_name(trimmed) {
        return Some(ty);
    }
    if let Some(ty) = squash_type_from_name(&normalise_squash_name(name)) {
        return Some(ty);
    }
    uppercase_name_table()
        .get(&trimmed.to_ascii_uppercase())
        .copied()
}

/// Returns true if this library explicitly recognises the squash name (including aliases).
///
/// This does **not** mean we can perfectly simulate it as `f(value)` (aggregate squashes are
/// recognised but not scalar), only that we won't treat it as "unknown".
pub fn is_known_squash_name(name: &str) -> bool {
    parse_squash(name).is_some()
}

/// Returns true if the squash is an *aggregate* neuron (not a pure `f(value)`).
pub fn is_aggregate_squash(name: &str) -> bool {
    parse_squash(name).is_some_and(SquashType::is_aggregate)
}

/// Apply a scalar squash `f(x)` for the given activation name.
///
/// Returns `None` for aggregate squashes (eg MINIMUM/MAXIMUM/IF) because they are not
/// representable as a simple scalar function of a pre-activation value.
pub fn apply_scalar_squash(name: &str, x: f32) -> Option<f32> {
    target_simulation_fn(name).map(|f| f(x))
}

/// Dispatch-only mapping from a core squash type to a scalar function pointer.
///
/// The match is exhaustive on purpose (no `_` arm): a new core variant must fail to
/// compile here so it is classified as scalar or aggregate deliberately.
fn simulation_fn_for(ty: SquashType) -> Option<fn(f32) -> f32> {
    macro_rules! dispatch {
        (scalar: [$($s:ident),* $(,)?], aggregate: [$($a:ident),* $(,)?]) => {
            match ty {
                $(SquashType::$s => Some((|x| apply_squash(SquashType::$s, x)) as fn(f32) -> f32),)*
                $(SquashType::$a => None,)*
            }
        };
    }
    dispatch!(
        scalar: [
            Identity, Relu, Relu6, LeakyRelu, Selu, Elu, Logistic, Tanh, HardTanh, Softsign,
            Softplus, Swish, Mish, Gelu, Sine, Cosine, Tan, ArcTan, Gaussian, BentIdentity,
            BipolarSigmoid, Bipolar, Step, Complement, Absolute, Square, Cube, Sqrt, StdInverse,
            Exponential, LogSigmoid, Isru
        ],
        aggregate: [Minimum, Maximum, If]
    )
}

/// Returns a function pointer for target simulation.
///
/// This is a subset of `apply_scalar_squash` for performance: it returns `fn(f32) -> f32`
/// so hot loops can avoid repeated string matching.
///
/// Notes:
/// - We intentionally return `None` for aggregate squashes (MINIMUM, MAXIMUM, etc.)
///   because they cannot be represented as `f(value)`.
/// - STEP and BIPOLAR both return their threshold functions. While these are discrete,
///   the simulation correctly predicts output flips when a synapse contribution crosses
///   the zero threshold (see README: "Threshold-crossing model for STEP/BIPOLAR").
pub fn target_simulation_fn(name: &str) -> Option<fn(f32) -> f32> {
    parse_squash(name).and_then(simulation_fn_for)
}

/// Returns the maximum absolute output magnitude for bounded scalar squashes (Issue #1300).
///
/// This is used by the impact calculation to bound per-synapse contributions so the sum
/// of inbound contributions into a neuron cannot exceed what the squash can actually emit
/// (the "saturation ceiling"). For example, a TANH neuron emits values in `[-1, 1]`, so the
/// magnitude is `1.0`; ten upstream synapses each feeding pre-activation `10` still share
/// the same `±1` emit ceiling rather than each independently contributing `10`.
///
/// # Return value
///
/// - `Some(M)` where `M > 0` is the largest `|f(x)|` the squash can produce.
/// - `None` for unbounded squashes (IDENTITY, RELU, ELU, LEAKYRELU, SELU, EXPONENTIAL,
///   SOFTPLUS, CUBE, SQUARE, etc.) and aggregate squashes (MIN/MAX/IF — handled by
///   selection statistics instead).
///
/// # Notes
///
/// - `STEP` outputs `{0, 1}` → magnitude `1.0`.
/// - `BIPOLAR` outputs `{-1, +1}` → magnitude `1.0`.
/// - `HARD_TANH`/`CLIPPED` clamps to `[-1, 1]` → magnitude `1.0`.
/// - `GAUSSIAN` outputs `(0, 1]` → magnitude `1.0`.
/// - `ARCTAN` outputs `(-π/2, π/2)` → magnitude `π/2 ≈ 1.5708`.
/// - `RELU6` clamps to `[0, 6]` → magnitude `6.0`.
#[must_use]
pub fn squash_emit_magnitude(name: &str) -> Option<f32> {
    match parse_squash(name)? {
        // Bounded to ±1
        SquashType::Tanh
        | SquashType::Logistic
        | SquashType::HardTanh
        | SquashType::Softsign
        | SquashType::BipolarSigmoid
        | SquashType::Isru
        | SquashType::Step
        | SquashType::Bipolar
        | SquashType::Gaussian => Some(1.0),
        // ARCTAN: (-π/2, π/2)
        SquashType::ArcTan => Some(std::f32::consts::FRAC_PI_2),
        // RELU6: [0, 6]
        SquashType::Relu6 => Some(6.0),
        // LOGSIGMOID: (-∞, 0]; unbounded below — treat as unbounded.
        // Unbounded scalar squashes and aggregate squashes (MIN/MAX/IF, handled by
        // selection stats) have no emit ceiling.
        _ => None,
    }
}

/// Returns an approximate inverse function for monotonic activations (Issue #906).
///
/// When `target_value` is missing but `target_activation` is available, the inverse function
/// computes `target_value ≈ inverse(target_activation)` so that saturation-aware simulation
/// can proceed without falling back to the linear model.
///
/// Only activations where a reasonable inverse exists are supported:
/// - Monotonic, bounded activations with closed-form inverses (TANH, LOGISTIC, SOFTSIGN, etc.)
/// - Piecewise-linear activations (`HARD_TANH`, ELU, `LEAKYRELU`, SELU, `RELU6`)
/// - Approximately invertible activations (GELU, MISH, SWISH via Newton's method)
///
/// Non-monotonic activations (SINE, GAUSSIAN, SQUARE, ABSOLUTE) return `None`.
///
/// Core has no inverse with this clamping contract, so the inverse maths lives here; the
/// Newton loops take their forward value from core's `apply_squash`.
pub fn approximate_inverse_fn(name: &str) -> Option<fn(f32) -> f32> {
    match parse_squash(name)? {
        // Piecewise-linear: identity in valid range
        SquashType::HardTanh => Some(|y| y.clamp(-1.0, 1.0)),
        SquashType::Relu6 => Some(|y| y.clamp(0.0, 6.0)),

        // Closed-form inverses for monotonic bounded activations
        SquashType::Tanh => Some(|y| y.clamp(-0.999, 0.999).atanh()),
        SquashType::Logistic => Some(|y| {
            let y = y.clamp(0.001, 0.999);
            (y / (1.0 - y)).ln()
        }),
        SquashType::Softsign => Some(|y| {
            let y = y.clamp(-0.999, 0.999);
            y / (1.0 - y.abs())
        }),
        SquashType::BipolarSigmoid => Some(|y| {
            // bipolar_sigmoid(x) = 2*sigmoid(x) - 1 = tanh(x/2)
            // inverse: 2*atanh(y)
            let y = y.clamp(-0.999, 0.999);
            2.0 * y.atanh()
        }),
        SquashType::Isru => Some(|y| {
            // ISRU(x) = x/sqrt(1+x^2), inverse: y/sqrt(1-y^2)
            let y = y.clamp(-0.999, 0.999);
            y / (1.0 - y * y).sqrt()
        }),
        SquashType::ArcTan => Some(f32::tan),
        SquashType::LogSigmoid => Some(|y| {
            // logsigmoid(x) = -ln(1+exp(-x)) = y => 1+exp(-x) = exp(-y) => x = -ln(exp(-y)-1)
            // For y in (-inf, 0), exp(-y) > 1 so exp(-y)-1 > 0
            let y = y.min(-0.001);
            -((-y).exp() - 1.0).max(1e-10).ln()
        }),

        // Piecewise-invertible activations
        SquashType::Elu => Some(|y| {
            if y >= 0.0 {
                y
            } else {
                (y + 1.0).max(0.001).ln()
            }
        }),
        SquashType::LeakyRelu => Some(|y| if y >= 0.0 { y } else { y / 0.01 }),
        SquashType::Selu => Some(|y| {
            if y >= 0.0 {
                y / SELU_LAMBDA
            } else {
                (y / (SELU_LAMBDA * SELU_ALPHA) + 1.0).max(0.001).ln()
            }
        }),
        SquashType::Softplus => Some(|y| {
            // softplus(x) = ln(1+exp(x)), inverse: ln(exp(y)-1)
            let y = y.max(0.001);
            (y.exp() - 1.0).max(1e-10).ln()
        }),

        // Newton's method for approximately invertible activations (4 iterations)
        SquashType::Gelu => Some(|y| {
            let mut x = if y >= 0.0 {
                y
            } else if y > -0.2 {
                y * 1.5
            } else {
                -1.0
            };
            for _ in 0..4 {
                let x3 = x * x * x;
                let tanh_arg = 0.797_884_6_f32 * (x + 0.044_715_f32 * x3);
                let tanh_val = tanh_arg.tanh();
                let gelu_x = apply_squash(SquashType::Gelu, x);
                let sech2 = 1.0 - tanh_val * tanh_val;
                let d_tanh_arg = 0.797_884_6_f32 * (1.0 + 3.0 * 0.044_715_f32 * x * x);
                let derivative = 0.5 * (1.0 + tanh_val) + 0.5 * x * sech2 * d_tanh_arg;
                if derivative.abs() > 1e-10 {
                    x -= (gelu_x - y) / derivative;
                }
            }
            x
        }),
        SquashType::Mish => Some(|y| {
            let mut x = y;
            for _ in 0..4 {
                let exp_x = x.exp();
                let softplus = (1.0 + exp_x).ln();
                let tanh_sp = softplus.tanh();
                let mish_x = apply_squash(SquashType::Mish, x);
                let sigmoid = exp_x / (1.0 + exp_x);
                let derivative = tanh_sp + x * (1.0 - tanh_sp * tanh_sp) * sigmoid;
                if derivative.abs() > 1e-10 {
                    x -= (mish_x - y) / derivative;
                }
            }
            x
        }),
        SquashType::Swish => Some(|y| {
            let mut x = y;
            for _ in 0..4 {
                let sigmoid = if x >= 0.0 {
                    1.0 / (1.0 + (-x).exp())
                } else {
                    let exp_x = x.exp();
                    exp_x / (1.0 + exp_x)
                };
                let swish_x = apply_squash(SquashType::Swish, x);
                let derivative = sigmoid + x * sigmoid * (1.0 - sigmoid);
                if derivative.abs() > 1e-10 {
                    x -= (swish_x - y) / derivative;
                }
            }
            x
        }),

        // IDENTITY: trivially invertible
        SquashType::Identity => Some(|y| y),
        // COMPLEMENT/INVERSE: self-inverse (1-(1-x) = x)
        SquashType::Complement => Some(|y| 1.0 - y),

        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verify STEP and BIPOLAR both return simulation functions for consistent handling.
    /// This was a bug fix in v0.2.18 where STEP returned None, causing it to fall back
    /// to the linear error model while BIPOLAR got proper threshold simulation.
    #[test]
    fn step_and_bipolar_both_have_simulation_functions() {
        let step_fn = target_simulation_fn("STEP");
        let bipolar_fn = target_simulation_fn("BIPOLAR");

        assert!(
            step_fn.is_some(),
            "STEP must return a simulation function for consistent handling with BIPOLAR"
        );
        assert!(
            bipolar_fn.is_some(),
            "BIPOLAR must return a simulation function"
        );

        // Verify both functions work correctly
        let step = step_fn.unwrap();
        let bipolar = bipolar_fn.unwrap();

        // STEP: 0 for x <= 0, 1 for x > 0
        assert_eq!(step(-1.0), 0.0);
        assert_eq!(step(0.0), 0.0);
        assert_eq!(step(0.001), 1.0);
        assert_eq!(step(1.0), 1.0);

        // BIPOLAR: -1 for x <= 0, 1 for x > 0
        assert_eq!(bipolar(-1.0), -1.0);
        assert_eq!(bipolar(0.0), -1.0);
        assert_eq!(bipolar(0.001), 1.0);
        assert_eq!(bipolar(1.0), 1.0);
    }

    /// Case-insensitive matching should work for STEP/BIPOLAR.
    #[test]
    fn step_bipolar_case_insensitive() {
        assert!(target_simulation_fn("step").is_some());
        assert!(target_simulation_fn("Step").is_some());
        assert!(target_simulation_fn("STEP").is_some());

        assert!(target_simulation_fn("bipolar").is_some());
        assert!(target_simulation_fn("Bipolar").is_some());
        assert!(target_simulation_fn("BIPOLAR").is_some());
    }

    /// Aggregate squashes should return None (they cannot be simulated as f(x)).
    #[test]
    fn aggregate_squashes_return_none() {
        assert!(target_simulation_fn("MINIMUM").is_none());
        assert!(target_simulation_fn("MAXIMUM").is_none());
        assert!(target_simulation_fn("IF").is_none());
        assert!(target_simulation_fn("MEAN").is_none());
        // MEAN is retired in core.
        assert!(!is_known_squash_name("MEAN"));
        assert!(target_simulation_fn("HYPOT").is_none());
    }

    // =========================================================================
    // Issue #906: Approximate inverse function tests
    // =========================================================================

    /// Verify inverse functions exist for all expected monotonic activations.
    #[test]
    fn inverse_fn_exists_for_monotonic_activations() {
        let invertible = [
            "TANH",
            "LOGISTIC",
            "SOFTSIGN",
            "BIPOLAR_SIGMOID",
            "ISRU",
            "HARD_TANH",
            "CLIPPED",
            "RELU6",
            "ELU",
            "LEAKYRELU",
            "SELU",
            "SOFTPLUS",
            "ARCTAN",
            "LOGSIGMOID",
            "GELU",
            "MISH",
            "SWISH",
            "IDENTITY",
            "COMPLEMENT",
        ];
        for name in &invertible {
            assert!(
                approximate_inverse_fn(name).is_some(),
                "{name} should have an approximate inverse function"
            );
        }
    }

    /// Non-monotonic activations should not have an inverse.
    #[test]
    fn inverse_fn_none_for_non_monotonic() {
        let non_invertible = ["SINE", "COSINE", "GAUSSIAN", "SQUARE", "ABSOLUTE", "STEP"];
        for name in &non_invertible {
            assert!(
                approximate_inverse_fn(name).is_none(),
                "{name} should not have an approximate inverse function"
            );
        }
    }

    /// Verify round-trip accuracy: `inverse(forward(x)) ≈ x` for closed-form inverses.
    #[test]
    fn inverse_round_trip_closed_form() {
        let test_values = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0];

        // TANH
        let fwd = target_simulation_fn("TANH").unwrap();
        let inv = approximate_inverse_fn("TANH").unwrap();
        for &x in &test_values {
            let roundtrip = inv(fwd(x));
            assert!(
                (roundtrip - x).abs() < 0.01,
                "TANH round-trip failed: x={x}, got {roundtrip}"
            );
        }

        // LOGISTIC
        let fwd = target_simulation_fn("LOGISTIC").unwrap();
        let inv = approximate_inverse_fn("LOGISTIC").unwrap();
        for &x in &test_values {
            let roundtrip = inv(fwd(x));
            assert!(
                (roundtrip - x).abs() < 0.01,
                "LOGISTIC round-trip failed: x={x}, got {roundtrip}"
            );
        }

        // SOFTSIGN
        let fwd = target_simulation_fn("SOFTSIGN").unwrap();
        let inv = approximate_inverse_fn("SOFTSIGN").unwrap();
        for &x in &test_values {
            let roundtrip = inv(fwd(x));
            assert!(
                (roundtrip - x).abs() < 0.01,
                "SOFTSIGN round-trip failed: x={x}, got {roundtrip}"
            );
        }

        // ELU
        let fwd = target_simulation_fn("ELU").unwrap();
        let inv = approximate_inverse_fn("ELU").unwrap();
        for &x in &test_values {
            let roundtrip = inv(fwd(x));
            assert!(
                (roundtrip - x).abs() < 0.01,
                "ELU round-trip failed: x={x}, got {roundtrip}"
            );
        }
    }

    /// Verify round-trip accuracy for Newton's method inverses (GELU, MISH, SWISH).
    ///
    /// Note: GELU/MISH/SWISH have small non-monotonic regions for negative x, so
    /// we test in the monotonic region (x >= -0.5) where the inverse is well-defined.
    #[test]
    fn inverse_round_trip_newton() {
        let test_values = [-0.5, 0.0, 0.5, 1.0, 1.5, 2.0];

        for name in &["GELU", "MISH", "SWISH"] {
            let fwd = target_simulation_fn(name).unwrap();
            let inv = approximate_inverse_fn(name).unwrap();
            for &x in &test_values {
                let roundtrip = inv(fwd(x));
                assert!(
                    (roundtrip - x).abs() < 0.05,
                    "{name} round-trip failed: x={x}, got {roundtrip}"
                );
            }
        }
    }
}
