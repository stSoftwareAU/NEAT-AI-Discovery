//! Issue #2614: pre-change reference implementations and seeded fixtures.
//!
//! Shared by the differential tests and the benches. The reference bodies are
//! verbatim copies of the full `sort_by` + `truncate` code from before the
//! partial-selection change (`git show HEAD~1`).

#![allow(dead_code)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_precision_loss)]

pub mod fan_in_pre_change;

use neat_ai_discovery::CreatureJson;
use neat_ai_discovery::analysis::recommendation::fan_in::{
    FanInCandidate, MAX_FAN_IN_CANDIDATES, MAX_INPUTS_PER_TARGET,
};
use neat_ai_discovery::focus::{AllocationStrategy, NeuronInfo, NeuronLayer};
use std::collections::{HashMap, HashSet};

/// Mirrors the private `INPUT_ERROR_CORRELATION_THRESHOLD` in `fan_in.rs`.
pub const REFERENCE_THRESHOLD: f32 = 0.3;

// ---------------------------------------------------------------------------
// Pre-change references
// ---------------------------------------------------------------------------

/// Pre-change `rank_input_scores`: filter, full stable sort, truncate.
pub fn reference_rank_input_scores<T>(
    mut input_scores: Vec<(&str, f32, T)>,
) -> Vec<(&str, f32, T)> {
    input_scores.retain(|(_, corr, _)| corr.is_finite() && corr.abs() >= REFERENCE_THRESHOLD);
    input_scores.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()).then_with(|| a.0.cmp(b.0)));
    input_scores.truncate(MAX_INPUTS_PER_TARGET);
    input_scores
}

/// Pre-change fan-in candidate cap: full stable sort, truncate.
pub fn reference_cap_fan_in_candidates(mut candidates: Vec<FanInCandidate>) -> Vec<FanInCandidate> {
    candidates.sort_by(|a, b| {
        b.estimated_improvement
            .total_cmp(&a.estimated_improvement)
            .then_with(|| a.target_uuid.cmp(&b.target_uuid))
            .then_with(|| a.input_uuids.cmp(&b.input_uuids))
    });
    candidates.truncate(MAX_FAN_IN_CANDIDATES);
    candidates
}

/// Private copy of the crate's `allocate_focus_budget` (unchanged by #2614).
fn allocate_focus_budget(
    total: usize,
    layers: &[NeuronLayer],
    strategy: AllocationStrategy,
) -> Vec<usize> {
    if layers.is_empty() {
        return Vec::new();
    }

    match strategy {
        AllocationStrategy::Equal => {
            let per_layer = total / layers.len();
            let remainder = total % layers.len();
            let mut alloc = vec![per_layer; layers.len()];
            for i in 0..remainder {
                let idx = layers.len() - 1 - i;
                alloc[idx] += 1;
            }
            alloc
        }
        AllocationStrategy::Proportional => {
            let total_neurons: usize = layers.iter().map(|l| l.neurons.len()).sum();
            if total_neurons == 0 {
                return vec![0; layers.len()];
            }
            let mut alloc: Vec<usize> = layers
                .iter()
                .map(|l| (total * l.neurons.len()) / total_neurons)
                .collect();
            let allocated: usize = alloc.iter().sum();
            let remainder = total.saturating_sub(allocated);
            for i in 0..remainder {
                let idx = layers.len() - 1 - (i % layers.len());
                alloc[idx] += 1;
            }
            alloc
        }
        AllocationStrategy::OutputFirst => {
            let mut alloc = vec![0usize; layers.len()];
            let mut remaining = total;
            for i in (0..layers.len()).rev() {
                if remaining == 0 {
                    break;
                }
                let take = (remaining / 2).max(1).min(layers[i].neurons.len());
                alloc[i] = take;
                remaining = remaining.saturating_sub(take);
            }
            for i in (0..layers.len()).rev() {
                if remaining == 0 {
                    break;
                }
                let can_take = layers[i].neurons.len().saturating_sub(alloc[i]);
                let take = can_take.min(remaining);
                alloc[i] += take;
                remaining = remaining.saturating_sub(take);
            }
            alloc
        }
    }
}

/// Pre-change `hierarchical_focus_selection`: full per-layer sorts.
pub fn reference_hierarchical_focus_selection(
    _creature: &CreatureJson,
    layers: &[NeuronLayer],
    max_focus: usize,
    strategy: AllocationStrategy,
    scores: &HashMap<String, f32>,
) -> Vec<String> {
    if layers.is_empty() || max_focus == 0 {
        return Vec::new();
    }

    let allocations = allocate_focus_budget(max_focus, layers, strategy);

    let mut selected: Vec<String> = Vec::with_capacity(max_focus);
    let mut unused_slots = 0usize;

    for (i, layer) in layers.iter().enumerate() {
        let allocation = allocations[i] + unused_slots;
        unused_slots = 0;

        if allocation == 0 {
            continue;
        }

        let mut layer_neurons: Vec<(&NeuronInfo, f32)> = layer
            .neurons
            .iter()
            .map(|n| (n, scores.get(&n.uuid).copied().unwrap_or(0.0)))
            .collect();

        layer_neurons.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.uuid.cmp(&b.0.uuid)));

        let to_select = allocation.min(layer_neurons.len());
        for (neuron, _score) in layer_neurons.into_iter().take(to_select) {
            selected.push(neuron.uuid.clone());
        }

        unused_slots = allocation.saturating_sub(to_select);
    }

    if selected.len() < max_focus && unused_slots > 0 {
        let already_selected: HashSet<_> = selected.iter().cloned().collect();

        for layer in layers.iter().rev() {
            if unused_slots == 0 {
                break;
            }

            let mut remaining: Vec<(&NeuronInfo, f32)> = layer
                .neurons
                .iter()
                .filter(|n| !already_selected.contains(&n.uuid))
                .map(|n| (n, scores.get(&n.uuid).copied().unwrap_or(0.0)))
                .collect();

            remaining.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.uuid.cmp(&b.0.uuid)));

            for (neuron, _score) in remaining {
                if unused_slots == 0 {
                    break;
                }
                selected.push(neuron.uuid.clone());
                unused_slots -= 1;
            }
        }
    }

    selected.truncate(max_focus);
    selected
}

// ---------------------------------------------------------------------------
// Seeded PRNG
// ---------------------------------------------------------------------------

/// Minimal `SplitMix64` generator (no `rand` dependency).
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform-ish value in `0..n` (`n` must be non-zero).
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    /// Value in `[0, 1)`.
    pub fn unit_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Fisher-Yates shuffle.
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = self.below(i + 1);
            items.swap(i, j);
        }
    }
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// `n` qualifying inputs: UUIDs `in-{i:05}` in shuffled order, correlations from
/// `distinct_values` magnitudes in `[0.3, 1.0)` with random sign (frequent ties).
pub fn scored_inputs(seed: u64, n: usize, distinct_values: usize) -> Vec<(String, f32)> {
    let mut rng = SplitMix64::new(seed);
    let distinct = distinct_values.max(1);
    let mut ids: Vec<usize> = (0..n).collect();
    rng.shuffle(&mut ids);
    ids.into_iter()
        .map(|i| {
            let k = rng.below(distinct);
            let magnitude = 0.3 + (k as f32) * (0.69 / distinct as f32);
            let sign = if rng.below(2) == 0 { 1.0 } else { -1.0 };
            (format!("in-{i:05}"), sign * magnitude)
        })
        .collect()
}

/// `n` neurons spread over `layer_count` uneven layers (sizes sum to `n`, some
/// possibly empty), plus a score map from a small value set; about one neuron
/// in eight has no score.
pub fn focus_layers(
    seed: u64,
    n: usize,
    layer_count: usize,
) -> (Vec<NeuronLayer>, HashMap<String, f32>) {
    const SCORES: [f32; 6] = [-1.0, 0.0, 0.5, 1.0, 2.0, 3.0];
    let mut rng = SplitMix64::new(seed);
    let layer_count = layer_count.max(1);

    let mut sizes = vec![0usize; layer_count];
    for _ in 0..n {
        // Nested draw skews towards low layers (uneven sizes).
        let r = rng.below(layer_count);
        sizes[rng.below(r + 1)] += 1;
    }

    let mut ids: Vec<usize> = (0..n).collect();
    rng.shuffle(&mut ids);
    let mut ids = ids.into_iter();

    let mut scores = HashMap::new();
    let layers = sizes
        .iter()
        .enumerate()
        .map(|(depth, &size)| {
            let neurons = ids
                .by_ref()
                .take(size)
                .map(|i| {
                    let uuid = format!("n-{i:05}");
                    if rng.below(8) != 0 {
                        scores.insert(uuid.clone(), SCORES[rng.below(SCORES.len())]);
                    }
                    NeuronInfo {
                        uuid,
                        neuron_type: "hidden".to_string(),
                    }
                })
                .collect();
            NeuronLayer {
                depth: depth + 1,
                neurons,
            }
        })
        .collect();
    (layers, scores)
}

/// `n` fan-in candidates: improvements from a small set, three targets, input
/// pairs from a small pool (so keys repeat) and a unique `reason` / weights
/// payload per candidate.
pub fn fan_in_candidates(seed: u64, n: usize) -> Vec<FanInCandidate> {
    const IMPROVEMENTS: [f32; 5] = [0.5, 1.0, 2.0, 4.0, 8.0];
    let mut rng = SplitMix64::new(seed);
    (0..n)
        .map(|i| {
            let a = rng.below(6);
            let b = rng.below(6);
            FanInCandidate {
                input_uuids: vec![format!("in-{a}"), format!("in-{b}")],
                target_uuid: format!("target-{}", rng.below(3)),
                input_weights: vec![rng.unit_f32(), rng.unit_f32()],
                output_weight: rng.unit_f32(),
                activation: if rng.below(2) == 0 { "TANH" } else { "GELU" }.to_string(),
                estimated_improvement: IMPROVEMENTS[rng.below(IMPROVEMENTS.len())],
                mean_input_error_correlation: rng.unit_f32(),
                input_mutual_correlation: rng.unit_f32(),
                sample_count: i,
                reason: format!("cand-{i}"),
            }
        })
        .collect()
}
