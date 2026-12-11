//! Deterministic removal fixtures and a forward-pass ablation reference
//! (Issue #2595).
//!
//! These fixtures are the shared input data for the removal-scoring sub-issues
//! (#2596, #2597, #2599). Every consumer computes the same three numbers per
//! fixture — the shader sign vote, the loss-aware scorer, and the ablation
//! reference below — so their agreement (or disagreement) is measurable
//! (`docs/analysis/removal-ablation-ranking-2593.md`).
//!
//! # Conventions (stated once, per Issue #2595)
//!
//! - **Residual sign**: output-neuron records carry the exact value-domain
//!   residual `target − output` (the contract in `docs/COST_FUNCTION_NOTES.md`,
//!   where MSE is `target − output`). A positive error means the neuron's
//!   output is *below* target.
//! - **Hidden-neuron errors**: linearised backprop —
//!   `err_h = Σ_{(h→t, w)} w · err_t` over h's outgoing synapses. This is the
//!   single attribution rule every neuron fixture uses.
//! - **Forward passes and losses are evaluated in f64** (the "unchanged
//!   basis"): mean over samples of the mean squared residual over output
//!   neurons.
//! - **Typed aggregation (MAXIMUM/MINIMUM/IF) is not covered**: no committed
//!   per-sample fixture replays it from recorded values, so the comparison
//!   note records it as unsupported (Issue #2595 assumption).
//! - **Determinism**: inputs are closed-form, so regenerating a fixture twice
//!   yields identical records and losses (asserted by a test).
//!
//! # Ablation reference
//!
//! [`FixtureNet::ablation_delta`] returns `loss(baseline) − loss(edit)`, so a
//! positive delta means the edit lowers loss. [`FixtureNet::ordered_edits`]
//! ranks a set of candidate edits by that delta, which the later sub-issues
//! compare their rankings against.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp
)] // Test-only f64 forward evaluator; intentional numeric casts (Issue #873)

use neat_ai_discovery::analysis::samples::HelpfulSample;
use neat_ai_discovery::types::DiscoverRecord;
use neat_ai_discovery::{CreatureJson, NeuronJson, SynapseJson};

// =============================================================================
// Network specification
// =============================================================================

/// Supported squash functions for fixture neurons (Issue #2595 limits the
/// evaluator to IDENTITY, TANH and RELU).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Squash {
    Identity,
    Tanh,
    Relu,
}

impl Squash {
    pub fn apply_f64(self, value: f64) -> f64 {
        match self {
            Squash::Identity => value,
            Squash::Tanh => value.tanh(),
            Squash::Relu => value.max(0.0),
        }
    }

    fn apply_f32(self, value: f32) -> f32 {
        match self {
            Squash::Identity => value,
            Squash::Tanh => value.tanh(),
            Squash::Relu => value.max(0.0),
        }
    }

    /// The squash name used by the NEAT-AI data model.
    pub fn as_str(self) -> &'static str {
        match self {
            Squash::Identity => "IDENTITY",
            Squash::Tanh => "TANH",
            Squash::Relu => "RELU",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NeuronType {
    Hidden,
    Output,
}

impl NeuronType {
    fn as_str(self) -> &'static str {
        match self {
            NeuronType::Hidden => "hidden",
            NeuronType::Output => "output",
        }
    }
}

/// A fixture neuron. `uuid` convention: inputs are `input-N` (not listed as
/// neurons, per the NEAT-AI data model), neurons listed in **evaluation
/// order** (forward-only).
#[derive(Debug, Clone)]
pub struct NeuronSpec {
    pub uuid: String,
    pub neuron_type: NeuronType,
    pub squash: Squash,
    pub bias: f64,
}

impl NeuronSpec {
    pub fn new(uuid: &str, neuron_type: NeuronType, squash: Squash, bias: f64) -> Self {
        Self {
            uuid: uuid.to_string(),
            neuron_type,
            squash,
            bias,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SynapseSpec {
    pub from_uuid: String,
    pub to_uuid: String,
    pub weight: f64,
}

impl SynapseSpec {
    pub fn new(from_uuid: &str, to_uuid: &str, weight: f64) -> Self {
        Self {
            from_uuid: from_uuid.to_string(),
            to_uuid: to_uuid.to_string(),
            weight,
        }
    }
}

/// A complete deterministic fixture: a forward-only network plus its inputs
/// and targets. `inputs[obs][input_idx]` and `targets[obs][output_idx]`.
#[derive(Debug, Clone)]
pub struct FixtureNet {
    pub name: &'static str,
    pub input_count: usize,
    pub output_count: usize,
    pub neurons: Vec<NeuronSpec>,
    pub synapses: Vec<SynapseSpec>,
    pub inputs: Vec<Vec<f64>>,
    pub targets: Vec<Vec<f64>>,
}

impl FixtureNet {
    pub fn new(name: &'static str, input_count: usize) -> Self {
        Self {
            name,
            input_count,
            output_count: 0,
            neurons: Vec::new(),
            synapses: Vec::new(),
            inputs: Vec::new(),
            targets: Vec::new(),
        }
    }

    pub fn push_neuron(&mut self, neuron: NeuronSpec) {
        if neuron.neuron_type == NeuronType::Output {
            self.output_count += 1;
        }
        self.neurons.push(neuron);
    }

    pub fn push_synapse(&mut self, synapse: SynapseSpec) {
        self.synapses.push(synapse);
    }

    /// Add `count` samples with the same inputs and targets.
    pub fn push_samples(&mut self, inputs: &[f64], targets: &[f64], count: usize) {
        assert_eq!(
            inputs.len(),
            self.input_count,
            "{}: input arity mismatch",
            self.name
        );
        assert_eq!(
            targets.len(),
            self.output_count,
            "{}: target arity mismatch",
            self.name
        );
        for _ in 0..count {
            self.inputs.push(inputs.to_vec());
            self.targets.push(targets.to_vec());
        }
    }

    fn output_neurons(&self) -> Vec<usize> {
        self.neurons
            .iter()
            .enumerate()
            .filter(|(_, n)| n.neuron_type == NeuronType::Output)
            .map(|(i, _)| i)
            .collect()
    }

    fn source_value(&self, source: &str, inputs: &[f64], activations: &[f64]) -> f64 {
        if let Some(idx) = source
            .strip_prefix("input-")
            .and_then(|s| s.parse::<usize>().ok())
        {
            return inputs[idx];
        }
        self.neurons
            .iter()
            .position(|n| n.uuid == source)
            .map_or(0.0, |i| activations[i])
    }

    /// Forward pass in f64: returns per-obs, per-neuron `(value, activation)`.
    ///
    /// `Edit` mutations are applied structurally (synapses dropped/negated,
    /// neurons dropped, bias folds applied) before evaluation.
    fn forward_f64(&self, edit: &Edit) -> Vec<Vec<(f64, f64)>> {
        let mut biases: Vec<f64> = self.neurons.iter().map(|n| n.bias).collect();

        // Bias-fold compensation (Issue #1559 semantics): fold the removed
        // neuron's mean baseline contribution into each downstream target's
        // bias. Computed from the *baseline* forward pass, so evaluate it
        // first when needed.
        if let Edit::RemoveNeuronWithBiasFold { uuid } = edit {
            let baseline = self.forward_f64(&Edit::Baseline);
            let Some(removed_idx) = self.neurons.iter().position(|n| &n.uuid == uuid) else {
                return baseline;
            };
            let mean_activation: f64 =
                baseline.iter().map(|obs| obs[removed_idx].1).sum::<f64>() / baseline.len() as f64;
            for synapse in &self.synapses {
                if synapse.from_uuid == *uuid
                    && let Some(target_idx) =
                        self.neurons.iter().position(|n| n.uuid == synapse.to_uuid)
                {
                    biases[target_idx] += synapse.weight * mean_activation;
                }
            }
        }

        let dropped_neuron = match edit {
            Edit::RemoveNeuron { uuid } | Edit::RemoveNeuronWithBiasFold { uuid } => Some(uuid),
            _ => None,
        };

        let mut all_obs = Vec::with_capacity(self.inputs.len());
        for inputs in &self.inputs {
            let mut values = vec![0.0; self.neurons.len()];
            let mut activations = vec![0.0; self.neurons.len()];
            for (i, neuron) in self.neurons.iter().enumerate() {
                if dropped_neuron.is_some_and(|uuid| uuid == &neuron.uuid) {
                    // Removed neuron contributes nothing downstream.
                    values[i] = 0.0;
                    activations[i] = 0.0;
                    continue;
                }
                let mut value = biases[i];
                for synapse in &self.synapses {
                    if synapse.to_uuid != neuron.uuid {
                        continue;
                    }
                    if dropped_neuron.is_some_and(|uuid| uuid == &synapse.from_uuid) {
                        continue;
                    }
                    match edit {
                        Edit::RemoveSynapse { from_uuid, to_uuid }
                            if from_uuid == &synapse.from_uuid && to_uuid == &synapse.to_uuid =>
                        {
                            continue;
                        }
                        Edit::FlipSynapse { from_uuid, to_uuid }
                            if from_uuid == &synapse.from_uuid && to_uuid == &synapse.to_uuid =>
                        {
                            value += -synapse.weight
                                * self.source_value(&synapse.from_uuid, inputs, &activations);
                            continue;
                        }
                        _ => {}
                    }
                    value += synapse.weight
                        * self.source_value(&synapse.from_uuid, inputs, &activations);
                }
                values[i] = value;
                activations[i] = neuron.squash.apply_f64(value);
            }
            all_obs.push(values.into_iter().zip(activations).collect());
        }
        all_obs
    }

    /// Forward pass in f32 (per-op f32 arithmetic), used to measure the
    /// f32/f64 evaluation gap of the near-zero fixture.
    fn forward_f32(&self, edit: &Edit) -> Vec<Vec<(f32, f32)>> {
        let mut biases: Vec<f32> = self.neurons.iter().map(|n| n.bias as f32).collect();
        if let Edit::RemoveNeuronWithBiasFold { uuid } = edit {
            let baseline = self.forward_f32(&Edit::Baseline);
            let Some(removed_idx) = self.neurons.iter().position(|n| &n.uuid == uuid) else {
                return baseline;
            };
            let mean_activation: f32 =
                baseline.iter().map(|obs| obs[removed_idx].1).sum::<f32>() / baseline.len() as f32;
            for synapse in &self.synapses {
                if synapse.from_uuid == *uuid
                    && let Some(target_idx) =
                        self.neurons.iter().position(|n| n.uuid == synapse.to_uuid)
                {
                    biases[target_idx] += (synapse.weight as f32) * mean_activation;
                }
            }
        }
        let dropped_neuron = match edit {
            Edit::RemoveNeuron { uuid } | Edit::RemoveNeuronWithBiasFold { uuid } => Some(uuid),
            _ => None,
        };
        let mut all_obs = Vec::with_capacity(self.inputs.len());
        for inputs in &self.inputs {
            let inputs: Vec<f32> = inputs.iter().map(|&x| x as f32).collect();
            let mut values = vec![0.0f32; self.neurons.len()];
            let mut activations = vec![0.0f32; self.neurons.len()];
            for (i, neuron) in self.neurons.iter().enumerate() {
                if dropped_neuron.is_some_and(|uuid| uuid == &neuron.uuid) {
                    values[i] = 0.0;
                    activations[i] = 0.0;
                    continue;
                }
                let mut value = biases[i];
                for synapse in &self.synapses {
                    if synapse.to_uuid != neuron.uuid {
                        continue;
                    }
                    if dropped_neuron.is_some_and(|uuid| uuid == &synapse.from_uuid) {
                        continue;
                    }
                    let source = self.source_value_f32(&synapse.from_uuid, &inputs, &activations);
                    match edit {
                        Edit::RemoveSynapse { from_uuid, to_uuid }
                            if from_uuid == &synapse.from_uuid && to_uuid == &synapse.to_uuid =>
                        {
                            continue;
                        }
                        Edit::FlipSynapse { from_uuid, to_uuid }
                            if from_uuid == &synapse.from_uuid && to_uuid == &synapse.to_uuid =>
                        {
                            value += -(synapse.weight as f32) * source;
                            continue;
                        }
                        _ => {}
                    }
                    value += (synapse.weight as f32) * source;
                }
                values[i] = value;
                activations[i] = neuron.squash.apply_f32(value);
            }
            all_obs.push(values.into_iter().zip(activations).collect());
        }
        all_obs
    }

    fn source_value_f32(&self, source: &str, inputs: &[f32], activations: &[f32]) -> f32 {
        if let Some(idx) = source
            .strip_prefix("input-")
            .and_then(|s| s.parse::<usize>().ok())
        {
            return inputs[idx];
        }
        self.neurons
            .iter()
            .position(|n| n.uuid == source)
            .map_or(0.0, |i| activations[i])
    }

    /// Mean squared loss over samples and output neurons, in f64.
    pub fn loss_f64(&self, edit: &Edit) -> f64 {
        let pass = self.forward_f64(edit);
        let outputs = self.output_neurons();
        let mut total = 0.0f64;
        let mut count = 0usize;
        for (obs, targets) in pass.iter().zip(self.targets.iter()) {
            for (out_idx, neuron_idx) in outputs.iter().enumerate() {
                let residual = targets[out_idx] - obs[*neuron_idx].1;
                total += residual * residual;
                count += 1;
            }
        }
        total / count as f64
    }

    /// Mean squared loss over samples and output neurons, in f32.
    pub fn loss_f32(&self, edit: &Edit) -> f32 {
        let pass = self.forward_f32(edit);
        let outputs = self.output_neurons();
        let mut total = 0.0f32;
        let mut count = 0usize;
        for (obs, targets) in pass.iter().zip(self.targets.iter()) {
            for (out_idx, neuron_idx) in outputs.iter().enumerate() {
                let residual = targets[out_idx] as f32 - obs[*neuron_idx].1;
                total += residual * residual;
                count += 1;
            }
        }
        total / count as f32
    }

    /// Ablation delta: `loss(baseline) − loss(edit)`. Positive = the edit
    /// lowers loss.
    pub fn ablation_delta(&self, edit: &Edit) -> f64 {
        self.loss_f64(&Edit::Baseline) - self.loss_f64(edit)
    }

    /// Rank the given edits by ablation gain (highest first) for the later
    /// sub-issues to compare their rankings against.
    pub fn ordered_edits(&self, edits: &[Edit]) -> Vec<(Edit, f64)> {
        let mut ordered: Vec<(Edit, f64)> = edits
            .iter()
            .cloned()
            .map(|edit| {
                let delta = self.ablation_delta(&edit);
                (edit, delta)
            })
            .collect();
        ordered.sort_by(|a, b| b.1.total_cmp(&a.1));
        ordered
    }

    /// Generate one `DiscoverRecord` per neuron per sample from a single
    /// baseline forward pass, under the conventions in the module header.
    pub fn generate_records(&self) -> Vec<DiscoverRecord> {
        let pass = self.forward_f64(&Edit::Baseline);
        let outputs = self.output_neurons();

        // Residual per obs per output neuron (target − output), in order.
        let mut output_errors: Vec<Vec<f64>> = vec![vec![0.0; self.neurons.len()]; pass.len()];
        for (obs, targets) in self.targets.iter().enumerate() {
            for (out_idx, neuron_idx) in outputs.iter().enumerate() {
                output_errors[obs][*neuron_idx] = targets[out_idx] - pass[obs][*neuron_idx].1;
            }
        }

        let mut records = Vec::new();
        for (obs, obs_values) in pass.iter().enumerate() {
            // Input neurons: value = input, no error.
            for (idx, input) in self.inputs[obs].iter().enumerate() {
                records.push(DiscoverRecord::new(
                    obs as u32,
                    format!("input-{idx}"),
                    Some(*input as f32),
                    *input as f32,
                    vec![0.0],
                ));
            }
            // Neurons in reverse (forward-only) order so downstream errors
            // are known when hidden errors are attributed.
            for idx in (0..self.neurons.len()).rev() {
                let neuron = &self.neurons[idx];
                let (value, activation) = obs_values[idx];
                let error = if neuron.neuron_type == NeuronType::Output {
                    output_errors[obs][idx]
                } else {
                    // Linearised backprop: Σ w · err_downstream.
                    self.synapses
                        .iter()
                        .filter(|s| s.from_uuid == neuron.uuid)
                        .map(|s| {
                            let downstream = self
                                .neurons
                                .iter()
                                .position(|n| n.uuid == s.to_uuid)
                                .map_or(0.0, |d| output_errors[obs][d]);
                            s.weight * downstream
                        })
                        .sum()
                };
                if neuron.neuron_type != NeuronType::Output {
                    output_errors[obs][idx] = error;
                }
                records.push(DiscoverRecord::new(
                    obs as u32,
                    neuron.uuid.clone(),
                    Some(value as f32),
                    activation as f32,
                    vec![error as f32],
                ));
            }
        }
        records
    }

    /// Build the scorer's `HelpfulSample`s for one synapse, mirroring exactly
    /// what production does: `TargetMap::from_records` (mean of the target
    /// neuron's finite errors per obs) then `build_samples_from` (match source
    /// records by obs, skip non-finite values).
    pub fn samples_for_synapse(&self, from_uuid: &str, to_uuid: &str) -> Vec<HelpfulSample> {
        let records = self.generate_records();
        let target_records: Vec<&DiscoverRecord> = records
            .iter()
            .filter(|r| r.neuron_uuid == to_uuid)
            .collect();
        let source_records: Vec<&DiscoverRecord> = records
            .iter()
            .filter(|r| r.neuron_uuid == from_uuid)
            .collect();

        let mut samples = Vec::with_capacity(source_records.len());
        for source in &source_records {
            let Some(target) = target_records
                .iter()
                .find(|t| t.obs_index == source.obs_index)
            else {
                continue;
            };
            if target.errors.is_empty() || !target.activation.is_finite() {
                continue;
            }
            let mut sum = 0.0f32;
            let mut count = 0;
            for error in &target.errors {
                if error.is_finite() {
                    sum += *error;
                    count += 1;
                }
            }
            if count == 0 || !source.activation.is_finite() || !sum.is_finite() {
                continue;
            }
            let avg_error = sum / count as f32;
            samples.push(HelpfulSample {
                activation: source.activation,
                avg_error,
                target_value: target.value,
                target_activation: Some(target.activation),
            });
        }
        samples
    }

    /// The `CreatureJson` for this fixture (inputs are represented only by
    /// `input`, per the NEAT-AI data model).
    pub fn creature_json(&self) -> CreatureJson {
        CreatureJson {
            input: self.input_count,
            output: self.output_count,
            neurons: self
                .neurons
                .iter()
                .map(|n| NeuronJson {
                    uuid: n.uuid.clone(),
                    neuron_type: n.neuron_type.as_str().to_string(),
                    squash: n.squash.as_str().to_string(),
                    bias: n.bias as f32,
                })
                .collect(),
            synapses: self
                .synapses
                .iter()
                .map(|s| SynapseJson {
                    from_uuid: s.from_uuid.clone(),
                    to_uuid: s.to_uuid.clone(),
                    weight: s.weight as f32,
                    synapse_type: None,
                })
                .collect(),
        }
    }
}

// =============================================================================
// Edits
// =============================================================================

/// A structural edit the ablation reference can evaluate.
#[derive(Debug, Clone, PartialEq)]
pub enum Edit {
    /// The unmodified creature.
    Baseline,
    /// Remove one synapse.
    RemoveSynapse { from_uuid: String, to_uuid: String },
    /// Flip the sign of one synapse's weight.
    FlipSynapse { from_uuid: String, to_uuid: String },
    /// Remove one hidden neuron and every synapse touching it.
    RemoveNeuron { uuid: String },
    /// Remove one hidden neuron and fold its mean downstream contribution
    /// into each target's bias (Issue #1559 mean-preserving application).
    RemoveNeuronWithBiasFold { uuid: String },
}

impl Edit {
    pub fn remove_synapse(from: &str, to: &str) -> Self {
        Edit::RemoveSynapse {
            from_uuid: from.to_string(),
            to_uuid: to.to_string(),
        }
    }

    pub fn flip_synapse(from: &str, to: &str) -> Self {
        Edit::FlipSynapse {
            from_uuid: from.to_string(),
            to_uuid: to.to_string(),
        }
    }

    pub fn remove_neuron(uuid: &str) -> Self {
        Edit::RemoveNeuron {
            uuid: uuid.to_string(),
        }
    }

    pub fn remove_neuron_with_bias_fold(uuid: &str) -> Self {
        Edit::RemoveNeuronWithBiasFold {
            uuid: uuid.to_string(),
        }
    }
}

// =============================================================================
// Fixtures
// =============================================================================

/// Single input→output synapse, weight 0.1 (small). The synapse helps the
/// positive-input samples and hurts the negative-input samples; removing it
/// lowers loss by a small amount.
///
/// Hand-worked literals (f64): baseline 1.01; remove delta +0.01;
/// flip delta 0.0 (the fixture is symmetric under sign flip).
pub fn harmful_small_weight_synapse() -> FixtureNet {
    let mut net = FixtureNet::new("harmful_small_weight_synapse", 1);
    net.push_neuron(NeuronSpec::new(
        "output-0",
        NeuronType::Output,
        Squash::Identity,
        0.0,
    ));
    net.push_synapse(SynapseSpec::new("input-0", "output-0", 0.1));
    net.push_samples(&[1.0], &[1.0], 10);
    net.push_samples(&[-1.0], &[1.0], 10);
    net
}

/// Single input→output synapse, weight 2.0 (non-small). Same sample pattern
/// as [`harmful_small_weight_synapse`].
///
/// Hand-worked literals (f64): baseline 5.0; remove delta +4.0;
/// flip delta 0.0.
pub fn harmful_non_small_weight_synapse() -> FixtureNet {
    let mut net = FixtureNet::new("harmful_non_small_weight_synapse", 1);
    net.push_neuron(NeuronSpec::new(
        "output-0",
        NeuronType::Output,
        Squash::Identity,
        0.0,
    ));
    net.push_synapse(SynapseSpec::new("input-0", "output-0", 2.0));
    net.push_samples(&[1.0], &[1.0], 10);
    net.push_samples(&[-1.0], &[1.0], 10);
    net
}

/// A clearly helpful synapse with varying activation: removing it raises
/// loss. The contribution correlates *positively* (+1.0) with the recorded
/// residual, so today's correlation-based opposing detector flags it for
/// removal, and the shader's sign vote calls every non-zero sample harmful —
/// both are wrong, which is what the removal sub-issues measure.
///
/// Hand-worked literals (f64): baseline 2.5; remove delta −7.5;
/// flip delta −20.0.
pub fn helpful_synapse() -> FixtureNet {
    let mut net = FixtureNet::new("helpful_synapse", 1);
    net.push_neuron(NeuronSpec::new(
        "output-0",
        NeuronType::Output,
        Squash::Identity,
        0.0,
    ));
    net.push_synapse(SynapseSpec::new("input-0", "output-0", 1.0));
    // x = 1 vs target 2: output 1, residual +1, contribution +1.
    net.push_samples(&[1.0], &[2.0], 10);
    // x = 2 vs target 4: output 2, residual +2, contribution +2.
    net.push_samples(&[2.0], &[4.0], 10);
    net
}

/// One harmful hidden neuron (`hidden-H`) and one useful high-error hidden
/// neuron (`hidden-U`). `hidden-U`'s recorded error magnitude exceeds
/// `hidden-H`'s, yet removing `hidden-H` lowers loss and removing `hidden-U`
/// raises it — magnitude is not harm (Issue #2593).
///
/// Hand-worked literals (f64): baseline 3.25; remove `hidden-H` +2.75;
/// remove `hidden-H` with bias fold +0.75; remove `hidden-U` −3.0;
/// remove `hidden-U` with bias fold +1.0. `hidden-H` mean |error| 0.75;
/// `hidden-U` mean |error| 3.0.
pub fn harmful_and_useful_hidden_neurons() -> FixtureNet {
    let mut net = FixtureNet::new("harmful_and_useful_hidden_neurons", 3);
    net.push_neuron(NeuronSpec::new(
        "hidden-H",
        NeuronType::Hidden,
        Squash::Relu,
        0.0,
    ));
    net.push_neuron(NeuronSpec::new(
        "hidden-U",
        NeuronType::Hidden,
        Squash::Relu,
        0.0,
    ));
    net.push_neuron(NeuronSpec::new(
        "output-0",
        NeuronType::Output,
        Squash::Identity,
        0.0,
    ));
    net.push_synapse(SynapseSpec::new("input-0", "hidden-H", 1.0));
    net.push_synapse(SynapseSpec::new("hidden-H", "output-0", -0.5));
    net.push_synapse(SynapseSpec::new("input-1", "hidden-U", 1.0));
    net.push_synapse(SynapseSpec::new("hidden-U", "output-0", 2.0));
    net.push_synapse(SynapseSpec::new("input-2", "output-0", 1.0));
    net.push_samples(&[1.0, 1.0, 1.0], &[3.0], 1);
    net.push_samples(&[3.0, 0.0, 1.0], &[2.0], 1);
    net
}

/// Overshoot: one sample's contribution points the right way (reduces the
/// residual) but is more than twice the residual (|c| = 3 > 2·|e| = 2), so
/// removing or flipping it on that sample raises loss; the other 100 samples
/// are mildly harmful, so the *aggregate* removal lowers loss while a flip
/// does not. The vote counts samples, not magnitude: the 100 helpful-voting
/// samples bury the one harmful-voting overshoot sample, so the vote-based
/// rule emits nothing even though removal helps.
///
/// Hand-worked literals (f64): baseline 1.0; remove delta 85/101;
/// flip delta −48/101.
pub fn overshoot_synapse() -> FixtureNet {
    let mut net = FixtureNet::new("overshoot_synapse", 1);
    net.push_neuron(NeuronSpec::new(
        "output-0",
        NeuronType::Output,
        Squash::Identity,
        0.0,
    ));
    net.push_synapse(SynapseSpec::new("input-0", "output-0", 1.0));
    // Overshooting sample: output = 3 vs target 4, residual +1, |c| = 3.
    net.push_samples(&[3.0], &[4.0], 1);
    // Mildly harmful samples: output = −1 vs target 0, residual +1, c = −1.
    net.push_samples(&[-1.0], &[0.0], 100);
    net
}

/// Magnitude: many small harmful samples (97, contribution +0.1 against
/// residual +0.1) versus a few large helpful samples (2, contribution −10
/// against residual +0.5). The vote counts samples, so it says "harmful"
/// (95/99); the loss is dominated by the two large samples, so both removal
/// and flipping raise loss.
///
/// Hand-worked literals (f64): baseline 1.47/99; remove delta −182.91/99;
/// flip delta −767.76/99.
pub fn magnitude_synapse() -> FixtureNet {
    let mut net = FixtureNet::new("magnitude_synapse", 1);
    net.push_neuron(NeuronSpec::new(
        "output-0",
        NeuronType::Output,
        Squash::Identity,
        0.0,
    ));
    net.push_synapse(SynapseSpec::new("input-0", "output-0", 1.0));
    // Small harmful samples: output = 0.1 vs target 0.2, residual +0.1,
    // contribution +0.1 (same sign as the residual).
    net.push_samples(&[0.1], &[0.2], 97);
    // Large helpful samples: output = −10 vs target −9.5, residual +0.5,
    // contribution −10 (opposite sign).
    net.push_samples(&[-10.0], &[-9.5], 2);
    net
}

/// Saturating TANH target: the synapse's contribution saturates, so a linear
/// (identity-squash) estimate of the removal delta differs from the real
/// forward-pass delta.
///
/// Hand-worked literals (f64): baseline (e0² + e1²)/2 with
/// e0 = 1 − tanh(1), e1 = 1 + tanh(1); remove delta = baseline − 1.0;
/// flip delta 0.0 (symmetric). The linear estimate of the removal delta is
/// baseline − 1.0568373464744443.
pub fn saturating_tanh_target() -> FixtureNet {
    let mut net = FixtureNet::new("saturating_tanh_target", 1);
    net.push_neuron(NeuronSpec::new(
        "output-0",
        NeuronType::Output,
        Squash::Tanh,
        0.0,
    ));
    net.push_synapse(SynapseSpec::new("input-0", "output-0", 1.0));
    net.push_samples(&[1.0], &[1.0], 10);
    net.push_samples(&[-1.0], &[1.0], 10);
    net
}

/// Near-zero: an IDENTITY target with weight −1e-9. Removing the synapse
/// lowers loss by ~1.01e-10 — real in f64 but far inside f32 rounding noise:
/// the 0.1-scale samples' residual rounds to zero in f32, so the f64 delta
/// is smaller than the gap between the fixture's f32 and f64 evaluations.
/// The 1e-3-scale samples keep the signal in f32, so the loss-aware scorer
/// still sees a tiny *positive* raw gain (≈2e-10) that the post-calibration
/// gain floor drops.
///
/// Hand-worked literals (f64): remove delta = (2·0.1·1e-9 + 1e-18 +
/// 2·1e-3·1e-9 + 1e-18) / 2 ≈ 1.01e-10.
pub fn near_zero_synapse() -> FixtureNet {
    let mut net = FixtureNet::new("near_zero_synapse", 1);
    net.push_neuron(NeuronSpec::new(
        "output-0",
        NeuronType::Output,
        Squash::Identity,
        0.0,
    ));
    net.push_synapse(SynapseSpec::new("input-0", "output-0", -1e-9));
    // Output = −1e-9 vs target 0.1: residual 0.1 + 1e-9; invisible in f32.
    net.push_samples(&[1.0], &[0.1], 10);
    // Output = −1e-9 vs target 1e-3: residual 1e-3 + 1e-9; kept in f32.
    net.push_samples(&[1.0], &[1e-3], 10);
    net
}

// =============================================================================
// Sign-vote mirror (Issue #2596)
// =============================================================================

/// Test-only CPU mirror of the `src/shaders/harmful.wgsl` sign vote,
/// including its epsilon gate: a sample votes "harmful" when both |activation|
/// and `|avg_error|` exceed `EPSILON` and `sign(activation × weight)` equals
/// `sign(avg_error)`; "helpful" when both exceed `EPSILON` and the signs
/// differ; otherwise neither.
///
/// Returns `(harmful_count, helpful_count, total_count)`.
pub fn mirror_harmful_vote(samples: &[HelpfulSample], weight: f32) -> (u32, u32, u32) {
    let epsilon = neat_ai_discovery::analysis::samples::EPSILON;
    let mut harmful = 0u32;
    let mut helpful = 0u32;
    for sample in samples {
        if sample.activation.abs() > epsilon && sample.avg_error.abs() > epsilon {
            let signal_sign = signum(sample.activation * weight);
            let error_sign = signum(sample.avg_error);
            if signal_sign != 0.0 && error_sign != 0.0 {
                if signal_sign == error_sign {
                    harmful += 1;
                } else {
                    helpful += 1;
                }
            }
        }
    }
    (harmful, helpful, samples.len() as u32)
}

fn signum(value: f32) -> f32 {
    if value > 0.0 {
        1.0
    } else if value < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// The vote fraction the harmful path emits today:
/// `(harmful_count − helpful_count) / total_count` (Issue #2596).
pub fn mirror_harmful_vote_fraction(samples: &[HelpfulSample], weight: f32) -> f32 {
    let (harmful, helpful, total) = mirror_harmful_vote(samples, weight);
    if total == 0 {
        return 0.0;
    }
    (harmful as f32 - helpful as f32) / total as f32
}
