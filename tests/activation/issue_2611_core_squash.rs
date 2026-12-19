//! Issue #2611: squash maths and the name table are owned by NEAT-AI-core (`neat_compact_f32::squash`).
//!
//! These tests exercise `neat_ai_discovery::activations` and prove that core's behaviour
//! (including its fixes) reaches Discovery, and that Discovery's case-insensitive lookup
//! still resolves every name.

use neat_ai_discovery::activations::{
    apply_scalar_squash, approximate_inverse_fn, is_aggregate_squash, is_known_squash_name,
    target_simulation_fn,
};

#[test]
fn core_fix_isru_and_bent_identity_large_inputs_reach_discovery() {
    let isru = apply_scalar_squash("ISRU", 1e20).unwrap();
    assert!(isru.is_finite());
    assert!((isru - 1.0).abs() < 1e-3, "ISRU(1e20) = {isru}");

    let bent = apply_scalar_squash("BENT_IDENTITY", 1e20).unwrap();
    assert!(bent.is_finite());
    assert!(
        ((bent - 1.5e20) / 1.5e20).abs() < 1e-3,
        "BENT(1e20) = {bent}"
    );

    let isru_fn = target_simulation_fn("ISRU").unwrap();
    let bent_fn = target_simulation_fn("BENT_IDENTITY").unwrap();
    assert!((isru_fn(1e20) - 1.0).abs() < 1e-3);
    let b = bent_fn(1e20);
    assert!(b.is_finite() && ((b - 1.5e20) / 1.5e20).abs() < 1e-3);
}

#[test]
fn softsign_is_clamped_to_js_activation_range() {
    let pos = apply_scalar_squash("SOFTSIGN", 1000.0).unwrap();
    assert!(pos < 0.99 && pos > 0.98, "SOFTSIGN(1000) = {pos}");
    let neg = apply_scalar_squash("SOFTSIGN", -1000.0).unwrap();
    assert_eq!(neg, -pos);
}

#[test]
fn mixed_case_and_upper_case_names_resolve_identically() {
    let groups: &[&[&str]] = &[
        &["Softplus", "SOFTPLUS", "softplus"],
        &["LeakyReLU", "LEAKYRELU"],
        &["StdInverse", "STDINVERSE"],
        &["ArcTan", "ARCTAN"],
        &["Cube", "CUBE"],
    ];
    for group in groups {
        for x in [0.7_f32, -0.7] {
            let first = apply_scalar_squash(group[0], x)
                .unwrap_or_else(|| panic!("{} must resolve", group[0]));
            for name in &group[1..] {
                let v =
                    apply_scalar_squash(name, x).unwrap_or_else(|| panic!("{name} must resolve"));
                assert_eq!(first, v, "{name}({x}) differs from {}", group[0]);
                let via_fn = target_simulation_fn(name).unwrap()(x);
                assert_eq!(first, via_fn);
            }
        }
    }

    let leaky = apply_scalar_squash("LEAKYRELU", -0.7).unwrap();
    assert!((leaky - (-0.007)).abs() < 1e-6, "LEAKYRELU(-0.7) = {leaky}");
    let cube = apply_scalar_squash("CUBE", 0.7).unwrap();
    assert!((cube - 0.343).abs() < 1e-5, "CUBE(0.7) = {cube}");
}

#[test]
fn softmax_is_core_logistic_surrogate() {
    assert_eq!(apply_scalar_squash("SOFTMAX", 0.0), Some(0.5));
    assert!(!is_aggregate_squash("SOFTMAX"));
}

#[test]
fn parse_squash_is_trimmed_and_case_insensitive() {
    assert!(is_known_squash_name(" tanh "));
    let padded = apply_scalar_squash(" tanh ", 0.5).expect("tanh resolves");
    assert_eq!(Some(padded), apply_scalar_squash("TANH", 0.5));
    assert!((padded - 0.5_f32.tanh()).abs() < 1e-6);
    assert!(!is_known_squash_name("NOT_A_SQUASH"));
}

#[test]
fn inverse_follows_core_softsign_limit() {
    let inv = approximate_inverse_fn("SOFTSIGN").unwrap();
    // Core clamps SOFTSIGN to 0.99, so the smallest pre-activation reaching it is about 99.
    let x = inv(0.995);
    assert!((x - 99.0).abs() < 1.0, "inverse(0.995) = {x}");
    let half = inv(0.5);
    assert!((half - 1.0).abs() < 1e-4, "inverse(0.5) = {half}");
}

#[test]
fn inverse_of_arctan_saturates_with_the_right_sign() {
    let inv = approximate_inverse_fn("ARCTAN").unwrap();
    let hi = inv(1.6);
    assert!(hi > 1e6, "inverse(1.6) = {hi}");
    let lo = inv(-1.6);
    assert!(lo < -1e6, "inverse(-1.6) = {lo}");
    let mid = inv(0.5);
    assert!((mid - 0.5_f32.tan()).abs() < 1e-4, "inverse(0.5) = {mid}");
}

#[test]
fn inverse_round_trips_core_forward_for_every_invertible_squash() {
    let names = [
        "HARD_TANH",
        "RELU6",
        "TANH",
        "LOGISTIC",
        "SOFTSIGN",
        "BIPOLAR_SIGMOID",
        "ISRU",
        "ARCTAN",
        "LOGSIGMOID",
        "ELU",
        "LEAKYRELU",
        "SELU",
        "SOFTPLUS",
        "GELU",
        "MISH",
        "SWISH",
        "IDENTITY",
        "COMPLEMENT",
    ];
    for name in names {
        let fwd = target_simulation_fn(name).unwrap_or_else(|| panic!("{name} forward"));
        let inv = approximate_inverse_fn(name).unwrap_or_else(|| panic!("{name} inverse"));
        for x in [-0.5_f32, 0.0, 0.5, 1.0, 2.0] {
            if name == "RELU6" && x < 0.0 {
                continue;
            }
            let y = fwd(x);
            let back = fwd(inv(y));
            assert!(
                (back - y).abs() < 1e-5 * (1.0 + y.abs()),
                "{name}: x={x} y={y} fwd(inv(y))={back}"
            );
        }
    }
}

#[test]
fn inverse_keeps_the_saturation_guards() {
    let inv = |n: &str, y: f32| approximate_inverse_fn(n).unwrap()(y);
    assert!((inv("TANH", 1.0) - 3.800_201).abs() < 1e-3);
    assert!((inv("LOGISTIC", 0.0) + 6.906_755).abs() < 1e-3);
    assert_eq!(inv("HARD_TANH", 5.0), 1.0);
    assert_eq!(inv("HARD_TANH", -5.0), -1.0);
    assert_eq!(inv("RELU6", 0.0), 0.0);
    assert!((inv("ELU", -1.0) + 6.907_755).abs() < 1e-3);
}

#[test]
fn core_output_clamps_and_non_finite_handling_reach_discovery() {
    let value = |name: &str, x: f32| apply_scalar_squash(name, x).unwrap();

    // Core #2151 output clamps: the old local formulas were unbounded.
    assert_eq!(value("CUBE", 200.0), 1e6);
    assert_eq!(value("SQUARE", 2000.0), 1e6);
    assert_eq!(value("TAN", 1.57), 1000.0);

    // SELU caps the pre-activation at 709 (core SELU_PREACTIVATION_CAP).
    let selu = value("SELU", 1000.0);
    assert!((selu - 744.9).abs() < 1.0, "SELU(1000) = {selu}");

    // LogSigmoid floor matches core's TypeScript behaviour.
    let logsigmoid = value("LOGSIGMOID", -800.0);
    assert!(
        (logsigmoid + 9.007e15).abs() < 1e13,
        "LOGSIGMOID(-800) = {logsigmoid}"
    );

    // Non-finite inputs follow core.
    assert_eq!(value("SQRT", f32::INFINITY), f32::INFINITY);
    assert!(value("GAUSSIAN", f32::NAN).is_nan());
}
