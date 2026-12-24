//! Issue #2635: a production creature can have thousands of inputs, so the scans over
//! them must stop part-way through one target, not only between targets.

use super::recommendation::{
    fan_in::detect_fan_in_candidates, multi_hop::detect_multi_hop_candidates,
};
use crate::analysis::utils::deadline_override::DeadlineOverrideGuard;
use crate::types::DiscoverRecord;
use crate::{CreatureJson, NeuronJson};

const INPUTS: usize = 4;

/// One output whose error is the sum of four uncorrelated, unconnected inputs.
fn fixture() -> (CreatureJson, Vec<(String, Vec<DiscoverRecord>)>) {
    let sign = |input: usize, obs: u32| {
        if (obs >> input).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        }
    };
    let records = |uuid: &str, f: &dyn Fn(u32) -> (f32, Vec<f32>)| {
        let records = (0..64)
            .map(|obs| {
                let (activation, errors) = f(obs);
                DiscoverRecord::new(obs, uuid.to_string(), Some(activation), activation, errors)
            })
            .collect();
        (uuid.to_string(), records)
    };
    let mut all: Vec<_> = (0..INPUTS)
        .map(|i| records(&format!("input-{i}"), &|obs| (sign(i, obs), Vec::new())))
        .collect();
    all.push(records("out", &|obs| {
        (0.0, vec![(0..INPUTS).map(|i| 0.25 * sign(i, obs)).sum()])
    }));
    let creature = CreatureJson {
        neurons: vec![NeuronJson {
            uuid: "out".to_string(),
            neuron_type: "output".to_string(),
            squash: "IDENTITY".to_string(),
            bias: 0.0,
        }],
        synapses: Vec::new(),
        input: INPUTS,
        output: 1,
    };
    (creature, all)
}

/// Checks: one before the target, then one per input. The last input's check stops it.
fn stop_at_the_last_input() -> DeadlineOverrideGuard {
    let mut sequence = vec![false; INPUTS];
    sequence.push(true);
    DeadlineOverrideGuard::with_sequence(sequence)
}

#[test]
fn fan_in_stops_part_way_through_the_inputs() {
    let (creature, records) = fixture();
    assert!(!detect_fan_in_candidates(&creature, &records, &None).is_empty());
    let _guard = stop_at_the_last_input();
    assert!(detect_fan_in_candidates(&creature, &records, &None).is_empty());
}

#[test]
fn multi_hop_stops_part_way_through_the_sources() {
    let (creature, records) = fixture();
    assert_eq!(
        detect_multi_hop_candidates(&creature, &records, &None).len(),
        INPUTS
    );
    let _guard = stop_at_the_last_input();
    assert!(detect_multi_hop_candidates(&creature, &records, &None).is_empty());
}

#[test]
fn multi_hop_keeps_the_paths_found_before_it_stops() {
    let (creature, records) = fixture();
    // Every source is scored, then the scan stops before extending the third path.
    let mut sequence = vec![false; 1 + INPUTS + 2];
    sequence.push(true);
    let _guard = DeadlineOverrideGuard::with_sequence(sequence);
    let found = detect_multi_hop_candidates(&creature, &records, &None);
    assert_eq!(found.len(), 2);
}
