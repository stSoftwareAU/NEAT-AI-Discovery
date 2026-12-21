//! Issue #2618: SOFTSIGN and SQUARE on a non-finite pre-activation, through
//! Discovery's own call paths.
//!
//! Since #2611 the squash maths comes from NEAT-AI-core
//! (`neat_compact_f32::squash::apply_squash`). Before NEAT-AI-core#1045 two of
//! its arms turned a non-finite input into an ordinary finite value:
//! `SOFTSIGN(+inf)`, `SOFTSIGN(-inf)` and `SOFTSIGN(NaN)` all came out as
//! `-0.99` (so `+inf` had the wrong sign), and `SQUARE(NaN)` came out as `1e6`.
//! A caller that drops bad samples with `is_finite()` could not see them.
//!
//! The behaviour core chose, pinned here as it reaches Discovery: an infinite
//! pre-activation saturates at the arm's own bound with the input's sign, and
//! NaN stays NaN. So `has_sufficient_output_variance` drops a NaN sample and
//! keeps an infinite one at the bound of its sign.
//!
//! No expected value comes from the squash under test: the SOFTSIGN bound is
//! derived from the JS `±0.99` activation range and the SQUARE ceiling is the
//! documented `1e6` output clamp (#2151).

use neat_ai_discovery::activations::{apply_scalar_squash, target_simulation_fn};
use neat_ai_discovery::analysis::activation::has_sufficient_output_variance;
use neat_ai_discovery::analysis::samples::HelpfulSample;

/// The largest f32 whose f64 value is strictly below the JS `0.99` bound.
fn softsign_bound() -> f32 {
    let mut bound = 0.99_f32;
    while f64::from(bound) >= 0.99 {
        bound = f32::from_bits(bound.to_bits() - 1);
    }
    bound
}

/// SQUARE's output ceiling (#2151), exact in f32.
const SQUARE_CEILING: f32 = 1_000_000.0;

/// Both of Discovery's scalar squash paths for `name` at `x`.
fn both_paths(name: &str, x: f32) -> [f32; 2] {
    let by_name = apply_scalar_squash(name, x).unwrap_or_else(|| panic!("{name} is scalar"));
    let by_fn = target_simulation_fn(name).unwrap_or_else(|| panic!("{name} is scalar"))(x);
    [by_name, by_fn]
}

fn sample(activation: f32) -> HelpfulSample {
    HelpfulSample {
        activation,
        avg_error: 0.1,
        target_value: None,
        target_activation: None,
    }
}

#[test]
fn softsign_saturates_an_infinite_pre_activation_by_its_sign() {
    let bound = softsign_bound();
    for got in both_paths("SOFTSIGN", f32::INFINITY) {
        assert_eq!(got, bound, "SOFTSIGN(+inf)");
    }
    for got in both_paths("SOFTSIGN", f32::NEG_INFINITY) {
        assert_eq!(got, -bound, "SOFTSIGN(-inf)");
    }
    // Infinity lands where the largest finite input already saturates.
    assert_eq!(both_paths("SOFTSIGN", f32::MAX), [bound, bound]);
    assert_eq!(both_paths("SOFTSIGN", -f32::MAX), [-bound, -bound]);
}

#[test]
fn softsign_and_square_keep_a_nan_pre_activation_as_nan() {
    for name in ["SOFTSIGN", "SQUARE"] {
        for got in both_paths(name, f32::NAN) {
            assert!(got.is_nan(), "{name}(NaN) = {got}, expected NaN");
        }
    }
}

#[test]
fn square_saturates_an_infinite_pre_activation_at_its_ceiling() {
    for x in [f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(both_paths("SQUARE", x), [SQUARE_CEILING; 2], "SQUARE({x})");
    }
}

/// A SOFTSIGN neuron saturated near `+0.99` stays saturated when one sample's
/// pre-activation overflows to `+inf`: that sample joins the `+0.99` side
/// instead of adding a `-0.99` output that looks like variance.
#[test]
fn overflowing_sample_does_not_make_a_saturated_softsign_neuron_look_varied() {
    let softsign = target_simulation_fn("SOFTSIGN").expect("SOFTSIGN is scalar");
    let weight = 1.0e38_f32;
    let bias = 0.0_f32;

    for sign in [1.0_f32, -1.0] {
        let finite: Vec<HelpfulSample> =
            [1.0, 2.0, 3.0].iter().map(|&a| sample(sign * a)).collect();
        let mut with_overflow = finite.clone();
        with_overflow.push(sample(sign * 4.0));

        // Preconditions: the inputs vary, only the last pre-activation overflows,
        // and the finite samples alone are already saturated.
        for s in &finite {
            assert!((weight * s.activation + bias).is_finite());
        }
        assert_eq!(weight * sign * 4.0 + bias, sign * f32::INFINITY);
        assert!(
            !has_sufficient_output_variance(&finite, weight, bias, softsign),
            "sign {sign}: the finite samples must already be saturated"
        );

        assert!(
            !has_sufficient_output_variance(&with_overflow, weight, bias, softsign),
            "sign {sign}: an overflowing pre-activation must not make the neuron look varied"
        );
    }
}

/// With an infinite weight, an input of `0` gives a NaN pre-activation
/// (`inf * 0`) and an input of `±1` gives `±inf`. The NaN samples are dropped and
/// the infinite ones are kept at their bound, so only the two `±1` samples are
/// counted. Their input is constant, which the check allows.
#[test]
fn nan_pre_activation_sample_is_dropped_and_infinite_ones_are_kept() {
    let weight = f32::INFINITY;
    let bias = 0.0_f32;
    assert!((weight * 0.0 + bias).is_nan());
    for (input, pre_activation) in [(1.0_f32, f32::INFINITY), (-1.0, f32::NEG_INFINITY)] {
        assert_eq!(weight * input + bias, pre_activation);
    }

    for name in ["SOFTSIGN", "SQUARE"] {
        let squash = target_simulation_fn(name).expect("scalar squash");

        // Only NaN pre-activations: nothing is counted, so there is no evidence.
        let all_nan = [sample(0.0), sample(0.0), sample(0.0)];
        assert!(
            !has_sufficient_output_variance(&all_nan, weight, bias, squash),
            "{name}: NaN samples must not be counted"
        );

        for side in [1.0_f32, -1.0] {
            let mixed = [sample(0.0), sample(0.0), sample(side), sample(side)];
            assert!(
                has_sufficient_output_variance(&mixed, weight, bias, squash),
                "{name}, {side:+}inf side: the NaN samples must be dropped and the infinite \
                 samples kept, leaving two samples with constant input"
            );
        }
    }
}
