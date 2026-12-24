//! Issue #2636 — a fan-in candidate's predicted gain is what its returned
//! operations deliver.
//!
//! Each test runs the operations with the weights they carry and measures the
//! squared error they remove on the rows the pair was detected from.

use neat_ai_discovery::analysis::experiments::evidence_fusion::EmittedGraph;
use neat_ai_discovery::analysis::recommendation::fan_in::{
    detect_fan_in_candidates, fan_in_to_coordinated_candidates,
};
use neat_ai_discovery::types::DiscoverRecord;
use neat_ai_discovery::{CreatureJson, NeuronJson};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

const INPUTS: [&str; 2] = ["input-0", "input-1"];
const TARGET: &str = "target";
const ROWS: u32 = 400;

/// The detector's documented factor from error reduction to expected gain.
const GAIN_SCALE: f64 = 0.01;

/// `(inputs, target error)`.
type Row = ([f32; 2], f32);

/// Independent inputs, and an error of about `size` that both of them explain.
fn rows(size: f32) -> Vec<Row> {
    let mut rng = StdRng::seed_from_u64(2636);
    (0..ROWS)
        .map(|_| {
            let mut value = || rng.random_range(-1.0_f32..1.0);
            let (a, b, noise) = (value(), value(), value());
            ([a, b], size * (0.6 * a - 0.5 * b + 0.05 * noise))
        })
        .collect()
}

fn creature(target_type: &str) -> CreatureJson {
    let neuron = |uuid: &str, neuron_type: &str| NeuronJson {
        uuid: uuid.to_string(),
        neuron_type: neuron_type.to_string(),
        squash: "IDENTITY".to_string(),
        bias: 0.0,
    };
    CreatureJson {
        input: INPUTS.len(),
        output: 1,
        neurons: vec![neuron(TARGET, target_type)],
        synapses: Vec::new(),
    }
}

fn records(rows: &[Row]) -> Vec<(String, Vec<DiscoverRecord>)> {
    let list = |uuid: &str, value: &dyn Fn(&Row) -> (f32, Vec<f32>)| {
        let records = (0..)
            .zip(rows)
            .map(|(index, row)| {
                let (activation, errors) = value(row);
                DiscoverRecord::new(index, uuid.to_string(), None, activation, errors)
            })
            .collect();
        (uuid.to_string(), records)
    };
    vec![
        list(INPUTS[0], &|(inputs, _)| (inputs[0], vec![])),
        list(INPUTS[1], &|(inputs, _)| (inputs[1], vec![])),
        list(TARGET, &|(_, error)| (0.0, vec![*error])),
    ]
}

/// The predicted gain of the pair's candidate, the squared error that running
/// its operations removes, and the squared error there was.
fn predicted_and_removed(rows: &[Row], target_type: &str) -> (f64, f64, f64) {
    let creature = creature(target_type);
    let detected = detect_fan_in_candidates(&creature, &records(rows), &None);
    let candidates = fan_in_to_coordinated_candidates(&detected, &creature);
    assert_eq!(candidates.len(), 1, "one pair of inputs, one target");
    let graph =
        EmittedGraph::compile(&candidates[0].operations, &INPUTS, TARGET).expect("a valid graph");

    let (mut error, mut left) = (0.0, 0.0);
    for (inputs, target_error) in rows {
        let target_error = f64::from(*target_error);
        error += target_error.powi(2);
        left += (target_error - graph.contribution(*inputs)).powi(2);
    }
    let predicted = f64::from(candidates[0].expected_creature_score_gain);
    (predicted, error - left, error)
}

/// Errors well inside TANH's near-linear range, near its limit and far past it.
const ERROR_SIZES: [f32; 3] = [0.05, 1.0, 20.0];

#[test]
fn the_predicted_gain_is_what_the_returned_operations_remove() {
    for (target_type, impact) in [("output", 1.0), ("hidden", 0.5)] {
        for size in ERROR_SIZES {
            let (predicted, removed, _) = predicted_and_removed(&rows(size), target_type);
            let delivered = removed * impact * GAIN_SCALE;
            assert!(
                (predicted / delivered - 1.0).abs() < 1e-3,
                "{target_type}, errors of {size}: predicted {predicted}, delivered {delivered}"
            );
        }
    }
}

#[test]
fn the_returned_operations_apply_the_whole_fitted_correction() {
    for size in ERROR_SIZES {
        let (_, removed, error) = predicted_and_removed(&rows(size), "output");
        let share = removed / error;
        assert!(
            share > 0.95,
            "errors of {size}: {share} of the error removed"
        );
    }
}
