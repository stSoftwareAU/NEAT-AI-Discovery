//! Issue #2596: compare today's removal rankings with the ablation reference.
//!
//! For every synapse fixture this module computes three numbers:
//! 1. the shader sign-vote fraction (what the harmful path emits today),
//! 2. the loss-aware scorer called with the weight negated (what #2597 moves
//!    the harmful path to),
//! 3. the ablation reference delta from the forward-pass evaluator.
//!
//! The disagreement table below is asserted to equal the *computed*
//! disagreements, so it cannot go stale: any change to the vote, the scorer
//! or a fixture fails the test until the table (and the pinned opposing rows)
//! are updated deliberately. All tests run without a GPU except the parity
//! test, which skips itself when no GPU is present.

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)] // Intentional numeric casts for GPU/neural network computation (Issue #873)

use super::removal_fixtures::{
    Edit, FixtureNet, harmful_and_useful_hidden_neurons, harmful_non_small_weight_synapse,
    harmful_small_weight_synapse, helpful_synapse, magnitude_synapse, mirror_harmful_vote,
    mirror_harmful_vote_fraction, near_zero_synapse, overshoot_synapse, saturating_tanh_target,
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

/// The three emission decisions per candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Verdicts {
    vote: bool,
    scorer: bool,
    ablation: bool,
}

fn verdicts(candidate: &Candidate) -> Verdicts {
    let net = &candidate.net;
    let samples = net.samples_for_synapse(candidate.from, candidate.to);
    let vote = mirror_harmful_vote_fraction(&samples, weight_of(net, candidate.from, candidate.to));
    let scorer = scorer_removal_gain(net, candidate.from, candidate.to);
    let ablation = net.ablation_delta(&Edit::remove_synapse(candidate.from, candidate.to));
    Verdicts {
        vote: vote > 0.0,
        scorer: scorer > 0.0,
        ablation: ablation > 0.0,
    }
}

/// The disagreement table: every candidate where the vote disagrees with the
/// ablation reference on whether to emit. This is the named table the study
/// (`docs/analysis/removal-ablation-ranking-2593.md`) carries; the test
/// asserts the computed table equals it, so it cannot go stale.
const EXPECTED_VOTE_DISAGREEMENTS: &[&str] = &[
    "harmful_and_useful_hidden_neurons hidden-H→output-0: vote=no ablation=yes",
    "harmful_and_useful_hidden_neurons hidden-U→output-0: vote=yes ablation=no",
    "harmful_and_useful_hidden_neurons input-2→output-0: vote=yes ablation=no",
    "harmful_non_small_weight_synapse input-0→output-0: vote=no ablation=yes",
    "harmful_small_weight_synapse input-0→output-0: vote=no ablation=yes",
    "helpful_synapse input-0→output-0: vote=yes ablation=no",
    "magnitude_synapse input-0→output-0: vote=yes ablation=no",
    "near_zero_synapse input-0→output-0: vote=no ablation=yes",
    "overshoot_synapse input-0→output-0: vote=no ablation=yes",
    "saturating_tanh_target input-0→output-0: vote=no ablation=yes",
];

#[test]
fn computed_disagreements_equal_the_named_table() {
    let mut computed: Vec<String> = all_candidates()
        .iter()
        .filter_map(|c| {
            let v = verdicts(c);
            (v.vote != v.ablation).then(|| {
                format!(
                    "{} {}→{}: vote={} ablation={}",
                    c.net.name,
                    c.from,
                    c.to,
                    yes_no(v.vote),
                    yes_no(v.ablation)
                )
            })
        })
        .collect();
    computed.sort();
    let mut expected: Vec<String> = EXPECTED_VOTE_DISAGREEMENTS
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    expected.sort();
    assert_eq!(
        computed, expected,
        "the vote-vs-ablation disagreement table changed; update the named \
         table and the study doc deliberately"
    );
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

#[test]
fn vote_agrees_with_ablation_on_zero_candidates() {
    // Literal count: today's sign vote gets the emission decision wrong on
    // every candidate of this fixture set.
    let agreements = all_candidates()
        .iter()
        .map(|c| {
            let v = verdicts(c);
            (v.vote == v.ablation) as usize
        })
        .sum::<usize>();
    assert_eq!(
        agreements, 0,
        "the sign vote must disagree with the ablation reference on all 10 \
         candidates, got {agreements}"
    );
}

#[test]
fn mirror_matches_hand_counted_votes() {
    let small = harmful_small_weight_synapse();
    let samples = small.samples_for_synapse("input-0", "output-0");
    let (harmful, helpful, total) = mirror_harmful_vote(&samples, 0.1);
    assert_eq!((harmful, helpful, total), (10, 10, 20));

    let helpful_net = helpful_synapse();
    let samples = helpful_net.samples_for_synapse("input-0", "output-0");
    let (harmful, helpful, total) = mirror_harmful_vote(&samples, 1.0);
    assert_eq!((harmful, helpful, total), (20, 0, 20));

    let overshoot = overshoot_synapse();
    let samples = overshoot.samples_for_synapse("input-0", "output-0");
    let (harmful, helpful, total) = mirror_harmful_vote(&samples, 1.0);
    assert_eq!((harmful, helpful, total), (1, 100, 101));

    let magnitude = magnitude_synapse();
    let samples = magnitude.samples_for_synapse("input-0", "output-0");
    let (harmful, helpful, total) = mirror_harmful_vote(&samples, 1.0);
    assert_eq!((harmful, helpful, total), (97, 2, 99));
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

/// GPU parity for the CPU sign-vote mirror: the shader must agree with the
/// mirror on every fixture. Skips when no GPU is present (Issue #2596).
#[test]
fn gpu_shader_matches_cpu_mirror() {
    crate::skip_without_gpu!();

    let analyzer = neat_ai_discovery::analysis::gpu::GpuAnalyzer::new()
        .expect("GPU analyzer should be created");

    let batch: Vec<(Vec<_>, f32)> = all_candidates()
        .iter()
        .map(|c| {
            (
                c.net.samples_for_synapse(c.from, c.to),
                weight_of(&c.net, c.from, c.to),
            )
        })
        .collect();
    let batch_refs: Vec<(&[neat_ai_discovery::analysis::samples::HelpfulSample], f32)> = batch
        .iter()
        .map(|(samples, weight)| (samples.as_slice(), *weight))
        .collect();

    let stats = analyzer
        .evaluate_harmful_batch(&batch_refs)
        .expect("GPU harmful batch evaluation should succeed");

    for (candidate, gpu_stats) in all_candidates().iter().zip(stats.iter()) {
        let samples = candidate
            .net
            .samples_for_synapse(candidate.from, candidate.to);
        let (mirror_harmful, mirror_helpful, _) = mirror_harmful_vote(
            &samples,
            weight_of(&candidate.net, candidate.from, candidate.to),
        );
        assert_eq!(
            gpu_stats.harmful_count, mirror_harmful,
            "{} {}→{}: shader harmful count differs from the CPU mirror",
            candidate.net.name, candidate.from, candidate.to
        );
        assert_eq!(
            gpu_stats.helpful_count, mirror_helpful,
            "{} {}→{}: shader helpful count differs from the CPU mirror",
            candidate.net.name, candidate.from, candidate.to
        );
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

fn yes_no(value: bool) -> &'static str {
    if value { "yes" } else { "no" }
}
