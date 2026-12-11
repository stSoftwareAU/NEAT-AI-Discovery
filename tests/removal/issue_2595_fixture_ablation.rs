//! Issue #2595: the removal fixtures and the forward-pass ablation reference.
//!
//! Each fixture's ablation delta is asserted against its hand-worked literal
//! (see the fixture doc comments in `tests/removal_fixtures/mod.rs`). All
//! tests run without a GPU.

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)] // Intentional numeric casts for GPU/neural network computation (Issue #873)

use super::removal_fixtures::{
    Edit, FixtureNet, harmful_and_useful_hidden_neurons, harmful_non_small_weight_synapse,
    harmful_small_weight_synapse, helpful_synapse, magnitude_synapse, near_zero_synapse,
    overshoot_synapse, saturating_tanh_target,
};

/// Absolute tolerance for the simple linear fixtures: every value is exact in
/// binary (0.1 is not, but the arithmetic is deterministic), so 1e-12 leaves
/// generous headroom while catching any structural drift.
const LINEAR_TOL: f64 = 1e-12;
/// Tolerance for fixtures involving `tanh` in f64: implementations may differ
/// by ulps across platforms.
const TANH_TOL: f64 = 1e-9;

#[test]
fn harmful_small_weight_deltas_match_literals() {
    let net = harmful_small_weight_synapse();
    assert_relative(net.loss_f64(&Edit::Baseline), 1.01, LINEAR_TOL);
    assert_relative(
        net.ablation_delta(&Edit::remove_synapse("input-0", "output-0")),
        0.01,
        LINEAR_TOL,
    );
    assert_relative(
        net.ablation_delta(&Edit::flip_synapse("input-0", "output-0")),
        0.0,
        LINEAR_TOL,
    );
}

#[test]
fn harmful_non_small_weight_deltas_match_literals() {
    let net = harmful_non_small_weight_synapse();
    assert_relative(net.loss_f64(&Edit::Baseline), 5.0, LINEAR_TOL);
    assert_relative(
        net.ablation_delta(&Edit::remove_synapse("input-0", "output-0")),
        4.0,
        LINEAR_TOL,
    );
    assert_relative(
        net.ablation_delta(&Edit::flip_synapse("input-0", "output-0")),
        0.0,
        LINEAR_TOL,
    );
}

#[test]
fn helpful_synapse_removal_raises_loss() {
    let net = helpful_synapse();
    assert_relative(net.loss_f64(&Edit::Baseline), 2.5, LINEAR_TOL);
    // Loss falls for the harmful fixtures and rises for the helpful one.
    assert_relative(
        net.ablation_delta(&Edit::remove_synapse("input-0", "output-0")),
        -7.5,
        LINEAR_TOL,
    );
    assert_relative(
        net.ablation_delta(&Edit::flip_synapse("input-0", "output-0")),
        -20.0,
        LINEAR_TOL,
    );
}

#[test]
fn harmful_and_useful_hidden_neuron_deltas_match_literals() {
    let net = harmful_and_useful_hidden_neurons();
    assert_relative(net.loss_f64(&Edit::Baseline), 3.25, LINEAR_TOL);
    // Removing the harmful neuron lowers loss, both raw and with the
    // mean-preserving bias fold (Issue #1559 application).
    assert_relative(
        net.ablation_delta(&Edit::remove_neuron("hidden-H")),
        2.75,
        LINEAR_TOL,
    );
    assert_relative(
        net.ablation_delta(&Edit::remove_neuron_with_bias_fold("hidden-H")),
        0.75,
        LINEAR_TOL,
    );
    // Removing the useful neuron raises loss.
    assert_relative(
        net.ablation_delta(&Edit::remove_neuron("hidden-U")),
        -3.0,
        LINEAR_TOL,
    );
    assert_relative(
        net.ablation_delta(&Edit::remove_neuron_with_bias_fold("hidden-U")),
        1.0,
        LINEAR_TOL,
    );
}

#[test]
fn useful_neuron_error_magnitude_exceeds_harmful_neuron() {
    let net = harmful_and_useful_hidden_neurons();
    let records = net.generate_records();

    let mean_abs_error = |uuid: &str| -> f32 {
        let errors: Vec<f32> = records
            .iter()
            .filter(|r| r.neuron_uuid == uuid)
            .flat_map(|r| r.errors.iter().copied())
            .collect();
        assert!(!errors.is_empty(), "{uuid}: no recorded errors");
        errors.iter().map(|e| e.abs()).sum::<f32>() / errors.len() as f32
    };

    let harmful_err = mean_abs_error("hidden-H");
    let useful_err = mean_abs_error("hidden-U");
    assert!(
        useful_err > harmful_err,
        "the useful neuron must record a larger error magnitude than the \
         harmful neuron, yet {useful_err} <= {harmful_err}"
    );
}

#[test]
fn overshoot_deltas_match_literals() {
    let net = overshoot_synapse();
    assert_relative(net.loss_f64(&Edit::Baseline), 1.0, LINEAR_TOL);
    assert_relative(
        net.ablation_delta(&Edit::remove_synapse("input-0", "output-0")),
        85.0 / 101.0,
        LINEAR_TOL,
    );
    assert_relative(
        net.ablation_delta(&Edit::flip_synapse("input-0", "output-0")),
        -48.0 / 101.0,
        LINEAR_TOL,
    );
}

#[test]
fn magnitude_deltas_match_literals() {
    let net = magnitude_synapse();
    assert_relative(net.loss_f64(&Edit::Baseline), 1.47 / 99.0, LINEAR_TOL);
    assert_relative(
        net.ablation_delta(&Edit::remove_synapse("input-0", "output-0")),
        -182.91 / 99.0,
        LINEAR_TOL,
    );
    assert_relative(
        net.ablation_delta(&Edit::flip_synapse("input-0", "output-0")),
        -767.76 / 99.0,
        LINEAR_TOL,
    );
}

#[test]
fn saturating_tanh_delta_differs_from_linear_estimate() {
    let net = saturating_tanh_target();
    assert_relative(
        net.loss_f64(&Edit::Baseline),
        1.580_025_658_385_973_8,
        TANH_TOL,
    );
    let real_delta = net.ablation_delta(&Edit::remove_synapse("input-0", "output-0"));
    assert_relative(real_delta, 0.580_025_658_385_973_8, TANH_TOL);
    assert_relative(
        net.ablation_delta(&Edit::flip_synapse("input-0", "output-0")),
        0.0,
        TANH_TOL,
    );

    // A linear (identity-squash) estimate of the removal delta: the loss if
    // the contribution were ±1 instead of ±tanh(1) is
    // (1.2384058440442352² + 0.7615941559557648²) / 2 = 1.0568373464744443.
    let linear_remove_loss = 1.056_837_346_474_444_3;
    let linear_delta = net.loss_f64(&Edit::Baseline) - linear_remove_loss;
    assert_relative(linear_delta, 0.523_188_311_911_529_5, TANH_TOL);
    assert!(
        (real_delta - linear_delta).abs() > 0.05,
        "the linear estimate must differ from the real forward-pass delta, \
         got real {real_delta} vs linear {linear_delta}"
    );
}

#[test]
fn near_zero_delta_is_inside_f32_f64_rounding_noise() {
    let net = near_zero_synapse();
    let delta = net.ablation_delta(&Edit::remove_synapse("input-0", "output-0"));

    // Hand-worked literal: (2·0.1·1e-9 + 1e-18 + 2·1e-3·1e-9 + 1e-18) / 2.
    assert_relative(delta, 1.01e-10, 1e-15);
    assert!(
        delta > 0.0,
        "the near-zero removal must lower loss microscopically, got {delta}"
    );

    // The delta is smaller than the gap between the fixture's f32 and f64
    // evaluations: the f32 pipeline rounds the 0.1-scale residual to zero.
    let gap = (net.loss_f32(&Edit::Baseline) as f64 - net.loss_f64(&Edit::Baseline)).abs();
    assert!(
        delta.abs() < gap,
        "the near-zero delta ({delta}) must be smaller than the f32/f64 \
         evaluation gap ({gap})"
    );
}

#[test]
fn fixtures_are_deterministic() {
    let nets: Vec<FixtureNet> = vec![
        harmful_small_weight_synapse(),
        harmful_non_small_weight_synapse(),
        helpful_synapse(),
        harmful_and_useful_hidden_neurons(),
        overshoot_synapse(),
        magnitude_synapse(),
        saturating_tanh_target(),
        near_zero_synapse(),
    ];
    for net in nets {
        let first = net.generate_records();
        let second = net.generate_records();
        assert_eq!(first, second, "{}: records must be deterministic", net.name);
        assert!(!first.is_empty(), "{}: no records generated", net.name);
    }
}

#[test]
fn output_records_carry_the_value_domain_residual() {
    // The output-neuron error must be the exact value-domain residual
    // `target − output` (docs/COST_FUNCTION_NOTES.md contract).
    let net = helpful_synapse();
    let records = net.generate_records();
    for (obs, targets) in net.targets.iter().enumerate() {
        let output = records
            .iter()
            .find(|r| r.neuron_uuid == "output-0" && r.obs_index == obs as u32)
            .unwrap_or_else(|| panic!("missing output-0 record for obs {obs}"));
        // output = w·x + bias = 1.0·x + 0.0
        let x = net.inputs[obs][0];
        let expected = targets[0] - x;
        assert!(
            (output.errors[0] as f64 - expected).abs() < 1e-6,
            "obs {obs}: recorded error {} != value-domain residual {expected}",
            output.errors[0]
        );
    }
}

/// Assert `actual` equals `expected` within `tol`, printing both.
fn assert_relative(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "expected {expected} within {tol}, got {actual}"
    );
}
