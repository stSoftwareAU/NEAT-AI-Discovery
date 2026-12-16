//! Issue #2611: squash maths and the name table are owned by NEAT-AI-core (`neat_compact_f32::squash`).
//!
//! These tests exercise `neat_ai_discovery::activations` and prove that core's behaviour
//! (including its fixes) reaches Discovery, and that Discovery's case-insensitive lookup
//! still resolves every name.

use neat_ai_discovery::activations::{
    SquashType, apply_scalar_squash, is_aggregate_squash, parse_squash, target_simulation_fn,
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
    assert_eq!(parse_squash(" tanh "), Some(SquashType::Tanh));
    assert_eq!(parse_squash("NOT_A_SQUASH"), None);
}
