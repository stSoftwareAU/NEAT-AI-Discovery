//! Issue #2596: the removal-ranking study, kept as a point-in-time record.
//!
//! The three-way comparison itself — the shader sign vote, the negated-weight
//! scorer and the ablation reference — is recorded in
//! `docs/analysis/removal-ablation-ranking-2593.md`. The sign-vote shader,
//! its GPU pipelines and the test-only CPU mirror were deleted by #2598, so
//! what remains tested here is the contract the study left behind: the
//! scorer agrees with the ablation reference on 9 of the 10 candidates (the
//! near-zero exception is below f32 record precision), and the opposing
//! detector's per-fixture output is pinned. All tests run without a GPU.

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)] // Intentional numeric casts for GPU/neural network computation (Issue #873)

use super::removal_fixtures::{
    Edit, FixtureNet, harmful_and_useful_hidden_neurons, harmful_non_small_weight_synapse,
    harmful_small_weight_synapse, helpful_synapse, magnitude_synapse, near_zero_synapse,
    overshoot_synapse, saturating_tanh_target,
};
use neat_ai_discovery::analysis::detection::opposing_synapse::detect_opposing_synapses;
use neat_ai_discovery::analysis::synapse::compute_synapse_improvement_and_count;
use neat_ai_discovery::types::DiscoverRecord;
use std::collections::HashMap;

/// One candidate synapse across every fixture.
struct Candidate {
    net: FixtureNet,
    from: &'static str,
    to: &'static str,
}

/// The full candidate set: every synapse of every fixture whose target has
/// recorded errors (the harmful path evaluates each existing synapse into a
/// focus neuron).
fn all_candidates() -> Vec<Candidate> {
    vec![
        Candidate {
            net: harmful_small_weight_synapse(),
            from: "input-0",
            to: "output-0",
        },
        Candidate {
            net: harmful_non_small_weight_synapse(),
            from: "input-0",
            to: "output-0",
        },
        Candidate {
            net: helpful_synapse(),
            from: "input-0",
            to: "output-0",
        },
        Candidate {
            net: harmful_and_useful_hidden_neurons(),
            from: "hidden-H",
            to: "output-0",
        },
        Candidate {
            net: harmful_and_useful_hidden_neurons(),
            from: "hidden-U",
            to: "output-0",
        },
        Candidate {
            net: harmful_and_useful_hidden_neurons(),
            from: "input-2",
            to: "output-0",
        },
        Candidate {
            net: overshoot_synapse(),
            from: "input-0",
            to: "output-0",
        },
        Candidate {
            net: magnitude_synapse(),
            from: "input-0",
            to: "output-0",
        },
        Candidate {
            net: saturating_tanh_target(),
            from: "input-0",
            to: "output-0",
        },
        Candidate {
            net: near_zero_synapse(),
            from: "input-0",
            to: "output-0",
        },
    ]
}

fn weight_of(net: &FixtureNet, from: &str, to: &str) -> f32 {
    net.synapses
        .iter()
        .find(|s| s.from_uuid == from && s.to_uuid == to)
        .unwrap_or_else(|| panic!("{}: no synapse {from}→{to}", net.name))
        .weight as f32
}

fn squash_of(net: &FixtureNet, uuid: &str) -> Option<&'static str> {
    net.neurons
        .iter()
        .find(|n| n.uuid == uuid)
        .map(|n| n.squash.as_str())
}

/// The scorer's removal prediction: the owner called with the weight
/// negated, exactly as the harmful path will do after #2597.
fn scorer_removal_gain(net: &FixtureNet, from: &str, to: &str) -> f32 {
    let samples = net.samples_for_synapse(from, to);
    let baseline: f32 = samples.iter().map(|s| s.avg_error * s.avg_error).sum();
    compute_synapse_improvement_and_count(
        &samples,
        -weight_of(net, from, to),
        baseline,
        squash_of(net, to),
    )
    .0
}

/// The two emission decisions per candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Verdicts {
    scorer: bool,
    ablation: bool,
}

fn verdicts(candidate: &Candidate) -> Verdicts {
    let net = &candidate.net;
    let scorer = scorer_removal_gain(net, candidate.from, candidate.to);
    let ablation = net.ablation_delta(&Edit::remove_synapse(candidate.from, candidate.to));
    Verdicts {
        scorer: scorer > 0.0,
        ablation: ablation > 0.0,
    }
}

#[test]
fn scorer_agrees_with_ablation_on_nine_of_ten_candidates() {
    // Literal count: the negated-weight scorer ranks nine of the ten
    // candidates the same as the ablation reference (agreement on the
    // emitted set and order). The exception is the near-zero fixture: its
    // ~1e-10 ablation delta is below f32 record precision, so the scorer —
    // which reads f32 records — returns a zero gain while the f64 ablation
    // reference sees a positive delta. The study records this as a measured
    // precision limit, not a sign error.
    let agreements = all_candidates()
        .iter()
        .map(|c| {
            let v = verdicts(c);
            (v.scorer == v.ablation) as usize
        })
        .sum::<usize>();
    assert_eq!(
        agreements, 9,
        "the scorer must agree with the ablation reference on 9 of the 10 \
         candidates, got {agreements}"
    );
}

/// Pinned `detect_opposing_synapses` output per fixture.
///
/// The rows below were updated by #2599, which moved the detector from the
/// correlation rule to the shared scorer. Under the old rule the helpful
/// fixture produced one bogus removal candidate (correlation 1.0, estimated
/// improvement 0.075) and every harmful synapse was missed; under the new
/// rule the helpful fixture yields nothing, each harmful synapse whose
/// ablation delta is positive yields a removal candidate, and the near-zero
/// fixture stays silent (its mean contribution is below the dormancy screen).
/// A change to the detector or a fixture fails this test until the rows (and
/// the study doc) are updated deliberately.
#[test]
fn pinned_opposing_synapse_outputs_under_current_rule() {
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
        let creature = net.creature_json();
        let records = net.generate_records();
        let grouped = group_records_by_neuron(&records);
        let detected = detect_opposing_synapses(&creature, &grouped);
        match net.name {
            "helpful_synapse" => {
                // The scorer predicts no positive gain for either edit.
                assert_eq!(detected.len(), 0, "{}", net.name);
            }
            "harmful_small_weight_synapse" => {
                assert_eq!(detected.len(), 1, "{}", net.name);
                let candidate = &detected[0];
                assert!(candidate.recommend_removal, "{}", net.name);
                assert!(
                    (candidate.estimated_improvement - 1.0 / 101.0).abs() < 1e-6,
                    "{}: estimated improvement {} != 1/101",
                    net.name,
                    candidate.estimated_improvement
                );
            }
            "harmful_non_small_weight_synapse" => {
                assert_eq!(detected.len(), 1, "{}", net.name);
                let candidate = &detected[0];
                assert!(candidate.recommend_removal, "{}", net.name);
                assert!(
                    (candidate.estimated_improvement - 0.8).abs() < 1e-6,
                    "{}: estimated improvement {} != 0.8",
                    net.name,
                    candidate.estimated_improvement
                );
            }
            "overshoot_synapse" => {
                assert_eq!(detected.len(), 1, "{}", net.name);
                let candidate = &detected[0];
                assert!(candidate.recommend_removal, "{}", net.name);
                assert!(
                    (candidate.estimated_improvement - 85.0 / 101.0).abs() < 1e-6,
                    "{}: estimated improvement {} != 85/101",
                    net.name,
                    candidate.estimated_improvement
                );
            }
            "saturating_tanh_target" => {
                assert_eq!(detected.len(), 1, "{}", net.name);
                assert!(detected[0].recommend_removal, "{}", net.name);
                assert!(detected[0].estimated_improvement > 0.0, "{}", net.name);
            }
            _ => {
                assert_eq!(
                    detected.len(),
                    0,
                    "{}: the scorer must not flag this fixture",
                    net.name
                );
            }
        }
    }
}

fn group_records_by_neuron(records: &[DiscoverRecord]) -> Vec<(String, Vec<DiscoverRecord>)> {
    let mut map: HashMap<String, Vec<DiscoverRecord>> = HashMap::new();
    for record in records {
        map.entry(record.neuron_uuid.clone())
            .or_default()
            .push(record.clone());
    }
    map.into_iter().collect()
}
