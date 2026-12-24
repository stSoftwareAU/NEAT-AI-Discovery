# 🧬 Discovery Types

This document is the **single source of truth** for all discovery types used by
NEAT-AI-Discovery. It covers detection criteria, recommended actions, candidate
output format, and production success/failure rates.

> **Last updated**: 28 Aug 2026

## 📑 Table of Contents

- [Overview](#overview)
- [Discovery Type Summary](#discovery-type-summary)
- [Detailed Descriptions](#detailed-descriptions)
  - Activation & Neuron State
    - [Saturated Neuron Detection](#saturated-neuron-detection)
    - [Dead Neuron Detection](#dead-neuron-detection)
    - [Oscillating Neuron Detection](#oscillating-neuron-detection)
    - [Bimodal Neuron Detection](#bimodal-neuron-detection)
    - [Restricted Range Detection](#restricted-range-detection)
    - [Operating Point Analysis](#operating-point-analysis)
    - [Unbounded Capping Detection](#unbounded-capping-detection)
    - [Activation Mismatch Detection](#activation-mismatch-detection)
    - [Monotonicity Detection](#monotonicity-detection)
    - [Error Plateau Detection](#error-plateau-detection)
    - [Output Range Compression Detection](#output-range-compression-detection)
    - [Output Squash Mismatch Detection](#output-squash-mismatch-detection)
    - [Activation Function Recommendation](#activation-function-recommendation)
    - [Bias Perturbation Detection](#bias-perturbation-detection)
    - [Squash + Weight Rescale Detection](#squash--weight-rescale-detection)
    - [High Error Squash Exploration](#high-error-squash-exploration)
    - [Low-Impact Neuron Detection](#low-impact-neuron-detection)
  - Weight & Synapse
    - [Dormant Synapse Detection](#dormant-synapse-detection)
    - [Opposing Synapse Detection](#opposing-synapse-detection)
    - [Weight Coherence Detection](#weight-coherence-detection)
    - [Weight Magnitude Reset Detection](#weight-magnitude-reset-detection)
    - [Weight Polarity Flip Detection](#weight-polarity-flip-detection)
    - [Noise-to-Signal Ratio Detection](#noise-to-signal-ratio-detection)
    - [Fan-in Polarity Conflict Detection](#fan-in-polarity-conflict-detection)
    - [Gradient-Based Synapse Adjustment](#gradient-based-synapse-adjustment)
    - [Compound Degradation Detection](#compound-degradation-detection)
  - Structural & Topology
    - [Bottleneck Neuron Detection](#bottleneck-neuron-detection)
    - [Correlated Error Pattern Detection](#correlated-error-pattern-detection)
    - [Redundant Path Pruning](#redundant-path-pruning)
    - [Topology-Aware Structure Analysis](#topology-aware-structure-analysis)
    - [Topology Diversification Detection](#topology-diversification-detection)
    - [Skip Connection Detection](#skip-connection-detection)
    - [Symmetry Breaking Detection](#symmetry-breaking-detection)
    - [Co-Adaptation Detection](#co-adaptation-detection)
    - [Merge Redundant Neuron Detection](#merge-redundant-neuron-detection)
    - [Output Conflict Detection](#output-conflict-detection)
    - [Hard Sample Cluster Detection](#hard-sample-cluster-detection)
    - [Multi-Hop Candidate Analysis](#multi-hop-candidate-analysis)
    - [Combo Successful](#combo-successful)
    - [Fan-in Candidates](#fan-in-candidates)
      - [Evidence Fusion](#evidence-fusion)
    - [Cross-Detection Synthesis](#cross-detection-synthesis)
  - Range & Input Analysis
    - [Bounded Range Detection](#bounded-range-detection)
    - [Sentinel Gating Detection](#sentinel-gating-detection)
    - [Observation Utilisation Detection](#observation-utilisation-detection)
    - [Input Sensitivity Detection](#input-sensitivity-detection)
  - Scoring & Recommendation
    - [Output Bias Drift Detection](#output-bias-drift-detection)
    - [Sample-Weighted Discovery](#sample-weighted-discovery)
    - [Add Neurons](#add-neurons)
    - [Add Synapses](#add-synapses)
    - [Remove Low-Impact Neurons](#remove-low-impact-neurons)
    - [Remove Harmful Synapse](#remove-harmful-synapse)
    - [Remove Neuron (High Error)](#remove-neuron-high-error)
    - [Batch-Successful Grouping](#batch-successful-grouping)
    - [Module-History Ranking](#module-history-ranking)
- [Coordinated Structural Candidates](#coordinated-structural-candidates)
- [Production Success Rates](#production-success-rates)
- [Analysis and Recommendations](#analysis-and-recommendations)
- [Related Documentation](#related-documentation)

---

## 🔍 Overview

Discovery types represent different mutation strategies that NEAT-AI-Discovery
suggests to improve a creature's score. The Rust library analyses recorded neuron
activations and errors to propose candidates, which are then validated by NEAT-AI
through ablation testing.

The workflow is:

```mermaid
graph LR
    subgraph Rust["🦀 NEAT-AI-Discovery (Rust)"]
        direction TB
        R1["📊 Analyse recordings"]
        R2["💡 Propose candidates"]
        R3["📈 Predict improvement"]
    end
    subgraph TS["🟦 NEAT-AI (TypeScript)"]
        direction TB
        T1["📥 Receive candidates"]
        T2["🧬 Apply mutation to clone"]
        T3["🏋️ Re-score against full training set"]
        T4["📝 Record success/failure"]
    end
    Rust -->|"candidates"| TS
    style Rust fill:#fdf2e9,stroke:#e67e22,color:#333
    style TS fill:#eaf2f8,stroke:#3498db,color:#333
```

### 🎚️ Cost-Function Compatibility

Every discovery type listed below is **cost-agnostic by construction** — it
consumes the per-neuron residuals from `DiscoverRecord.errors` rather than
NEAT-AI's configured cost function. All seven NEAT-AI built-in cost functions
are supported:

`MSE`, `MAE`, `MAPE`, `MSLE`, `HINGE`, `CROSS_ENTROPY`, `CATEGORICAL_ERROR`.

Where individual modules report an "expected improvement" the number is
**sum-of-squared residual (SSE) reduction** computed against the recorded
residuals. SSE reduction equals the network's actual loss reduction only when
the cost is `MSE`; under the other six costs it is a useful ranking signal but
not the configured loss reduction.

Two per-cost caveats are worth flagging here:

- `CATEGORICAL_ERROR` produces quantised `{0, 1}` residuals — distribution-
  sensitive detectors (`bimodal_neuron`, `sample_weighted`, `fan_in`,
  `monotonicity`, `error_distribution`) have been hardened for this regime
  (Issue #1247). `monotonicity` explicitly skips affected neurons via
  `analysis::quantised_error::is_quantised_zero_one`.
- The two `activation + error ≈ target` reconstruction sites
  (`output_squash_mismatch`, `high_error_squash_exploration`) accept a
  `CostFunctionHint` and gate themselves off for non-linear-residual costs
  (`MAPE`, `MSLE`, `HINGE`, `CATEGORICAL_ERROR`) when the caller passes one
  (Issue #1250).

For the full per-consumer audit, the per-cost validity matrix, and the
checklist for adding a new cost to NEAT-AI, see
[COST_FUNCTION_NOTES.md](COST_FUNCTION_NOTES.md).

---

## 📋 Discovery Type Summary

Each table carries a **Prior art** column naming the published work the detector
implements or rediscovers. The citations are keys into the bibliography in
[PRIOR_ART.md](PRIOR_ART.md#-bibliography), which holds the full reference and a
link for each one. Detector names are the caller-facing contract and are **not**
renamed to match the literature (Issue #2025); where a detector has no close
published precedent the cell says so rather than reaching for the nearest famous
paper.

### 🧠 Activation & Neuron State

| Discovery Type | Source Module | Issue | Candidate Operations | Status | Prior art |
|----------------|--------------|-------|---------------------|--------|--------|
| [Saturated Neuron](#saturated-neuron-detection) | `detection/saturation.rs` | #342 | `changeSquash`, `setBias` | 🟢 Active | Glorot & Bengio 2010; Ioffe & Szegedy 2015 |
| [Dead Neuron](#dead-neuron-detection) | `detection/dead_neuron.rs` | #341 | `removeNeuron` | 🟢 Active | Lu et al. 2019 (dying ReLU) |
| [Oscillating Neuron](#oscillating-neuron-detection) | `detection/oscillating_neuron.rs` | #358 | `changeSquash`, `setBias` | 🟢 Active | No close precedent found (nearest: Riedmiller & Braun 1993, sign-change damping) |
| [Bimodal Neuron](#bimodal-neuron-detection) | `detection/bimodal_neuron.rs` | #640 | `addNeuron`, `addSynapse` | 🟢 Active | Wu et al. 2020 (Firefly neuron splitting) |
| [Restricted Range](#restricted-range-detection) | `detection/restricted_range.rs` | #399 | `changeSquash`, `setBias`, `setWeight` | 🟢 Active | Glorot & Bengio 2010; Ioffe & Szegedy 2015 |
| [Operating Point](#operating-point-analysis) | `detection/operating_point.rs` | #401 | `setBias`, `setWeight` | 🟢 Active | Glorot & Bengio 2010; LeCun et al. 1998 |
| [Unbounded Capping](#unbounded-capping-detection) | `detection/unbounded_capping.rs` | #441 | `changeSquash` | 🟢 Active | Howard et al. 2017 (ReLU6) |
| [Activation Mismatch](#activation-mismatch-detection) | `detection/activation_mismatch.rs` | #543 | `changeSquash`, `setBias` | 🟢 Active | Ramachandran et al. 2017; He et al. 2015 |
| [Monotonicity](#monotonicity-detection) | `detection/monotonicity.rs` | #643 | `addNeuron`, `changeSquash` | 🟢 Active | Sill 1997 |
| [Error Plateau](#error-plateau-detection) | `detection/error_plateau.rs` | #545 | `changeSquash`, `setBias` | 🟢 Active | No close precedent found (nearest: Glorot & Bengio 2010, saturation-induced flat regions) |
| [Output Range Compression](#output-range-compression-detection) | `detection/output_range_compression.rs` | #645 | `changeSquash` | 🟢 Active | Ioffe & Szegedy 2015 |
| [Output Squash Mismatch](#output-squash-mismatch-detection) | `detection/output_squash_mismatch.rs` | #545 | `changeSquash` | 🟢 Active | Ramachandran et al. 2017; Agostinelli et al. 2015 |
| [Activation Recommendation](#activation-function-recommendation) | `recommendation/activation_recommendation.rs` | #431 | `changeSquash` | 🟢 Active | Ramachandran et al. 2017; He et al. 2015; Agostinelli et al. 2015 |
| [Bias Perturbation](#bias-perturbation-detection) | `detection/bias_perturbation.rs` | #551 | `setBias` | 🟢 Active | Zeiler & Fergus 2014 (occlusion sensitivity) |
| [Squash + Weight Rescale](#squash--weight-rescale-detection) | `detection/squash_weight_rescale.rs` | #548 | `changeSquash`, `setWeight` | 🟢 Active | Chen et al. 2016; Nagel et al. 2019 |
| [High Error Squash Exploration](#high-error-squash-exploration) | `detection/high_error_squash_exploration.rs` | #788 | `changeSquash` | 🟢 Active | Ramachandran et al. 2017; Auer et al. 2002 |
| [Low-Impact Neuron](#low-impact-neuron-detection) | `detection/low_impact_neuron.rs` | #793 | `removeNeuron` | 🟢 Active | LeCun et al. 1989 (OBD); Molchanov et al. 2017 |

### ⚖️ Weight & Synapse

| Discovery Type | Source Module | Issue | Candidate Operations | Status | Prior art |
|----------------|--------------|-------|---------------------|--------|--------|
| [Dormant Synapse](#dormant-synapse-detection) | `detection/dormant_synapse.rs` | #359 | `removeSynapse` | 🟢 Active | Han et al. 2015 |
| [Opposing Synapse](#opposing-synapse-detection) | `detection/opposing_synapse.rs` | #360 | `removeSynapse`, `setWeight` | 🟢 Active | Han et al. 2015; Srinivas & Babu 2015 |
| [Weight Coherence](#weight-coherence-detection) | `detection/weight_coherence.rs` | #437 | `setWeight`, `removeSynapse` | 🟢 Active | Molchanov et al. 2019 |
| [Weight Magnitude Reset](#weight-magnitude-reset-detection) | `detection/weight_magnitude_reset.rs` | #550 | `setWeight` | 🟢 Active | Frankle & Carbin 2019 |
| [Weight Polarity Flip](#weight-polarity-flip-detection) | `detection/weight_polarity_flip.rs` | #644 | `setWeight` | 🟢 Active | Riedmiller & Braun 1993 (RPROP) |
| [Noise-to-Signal](#noise-to-signal-ratio-detection) | `detection/noise_signal.rs` | #434 | `removeNeuron`, `removeSynapse`, `setWeight` | 🟢 Active | Han et al. 2015; LeCun et al. 1989 |
| [Fan-in Polarity Conflict](#fan-in-polarity-conflict-detection) | `detection/fanin_polarity_conflict.rs` | #641 | `addNeuron`, `addSynapse` | 🟢 Active | Wu et al. 2020 |
| [Gradient Discovery](#gradient-based-synapse-adjustment) | `recommendation/gradient_discovery.rs` | #421 | `setWeight` | 🟢 Active | Rumelhart et al. 1986; LeCun et al. 1998 |
| [Compound Degradation](#compound-degradation-detection) | `detection/compound_degradation.rs` | #929 | `coordinatedStructural` (`setBias` + `setWeight`) | 🟢 Active | Harik & Goldberg 1997 (linkage learning) |

### 🏗️ Structural & Topology

| Discovery Type | Source Module | Issue | Candidate Operations | Status | Prior art |
|----------------|--------------|-------|---------------------|--------|--------|
| [Bottleneck Neuron](#bottleneck-neuron-detection) | `detection/bottleneck.rs` | #343 | `addNeuron`, `addSynapse` | 🟢 Active | Chen et al. 2016; Evci et al. 2022 |
| [Correlated Error](#correlated-error-pattern-detection) | `detection/correlated_error.rs` | #344 | `addNeuron`, `addSynapse` | 🟢 Active | Fahlman & Lebiere 1990 (Cascade-Correlation) |
| [Redundant Path](#redundant-path-pruning) | `detection/redundant_path.rs` | #164 | `removeSynapse`, `setWeight` | 🟢 Active | Srinivas & Babu 2015; Luo et al. 2017 |
| [Topology Structure](#topology-aware-structure-analysis) | `detection/topology.rs` | #422 | `addSynapse` | 🟢 Active | Elsken et al. 2019 |
| [Topology Diversification](#topology-diversification-detection) | `detection/topology_diversification.rs` | #549 | `addNeuron` | 🟢 Active | Lehman & Stanley 2011 (novelty search) |
| [Skip Connection](#skip-connection-detection) | `detection/skip_connection.rs` | #570 | `addSynapse` | 🟢 Active | He et al. 2016 (ResNet) |
| [Symmetry Breaking](#symmetry-breaking-detection) | `detection/symmetry_breaking.rs` | #569 | `setBias`, `setWeight`, `changeSquash` | 🟢 Active | Wu et al. 2020; Chen et al. 2016 |
| [Co-Adaptation](#co-adaptation-detection) | `detection/co_adaptation.rs` | #571 | `removeNeuron`, `setWeight` | 🟢 Active | Hinton et al. 2012 (dropout framing) |
| [Merge Redundant Neuron](#merge-redundant-neuron-detection) | `merge_redundant_neuron.rs` | #1633 | `setWeight`/`addSynapse`, `setBias`, `removeNeuron` | 🟢 Active | Srinivas & Babu 2015 |
| [Output Conflict](#output-conflict-detection) | `detection/output_conflict.rs` | #639 | `addSynapse`, `addNeuron` | 🟢 Active | Yu et al. 2020 (gradient surgery) |
| [Hard Sample Cluster](#hard-sample-cluster-detection) | `detection/hard_sample_cluster.rs` | #642 | `addNeuron`, `addSynapse` | 🟢 Active | Freund & Schapire 1997; Shrivastava et al. 2016; Lin et al. 2017 |
| [Multi-Hop](#multi-hop-candidate-analysis) | `recommendation/multi_hop.rs` | #230 | `addNeuron`, `addSynapse` | 🟢 Active | Bach et al. 2015 (path credit assignment) |
| [Combo Successful](#combo-successful) | `recommendation/epistatic/` | #415 | Multiple | 🟡 Fixed | Harik & Goldberg 1997; Thierens 2010 |
| [Fan-in Candidates](#fan-in-candidates) | `recommendation/fan_in.rs` | #908, #2631 | `coordinatedStructural` (`addNeuron` + `addSynapse`) | 🟢 Active | Evci et al. 2022; Wu et al. 2020 |
| [Cross-Detection Synthesis](#cross-detection-synthesis) | `detection/cross_detection_synthesis.rs` | #963 | `coordinatedStructural` (multiple) | 🟢 Active | Thierens 2010 |

### 📐 Range & Input Analysis

| Discovery Type | Source Module | Issue | Candidate Operations | Status | Prior art |
|----------------|--------------|-------|---------------------|--------|--------|
| [Bounded Range](#bounded-range-detection) | `detection/bounded_range.rs` | #395 | `addNeuron`, `addSynapse` | 🟢 Active | LeCun et al. 1998 |
| [Sentinel Gating](#sentinel-gating-detection) | `detection/sentinel_gating.rs` | #400 | `addNeuron`, `addSynapse` | 🟢 Active | Little & Rubin 2002 (missing-data indicators) |
| [Observation Utilisation](#observation-utilisation-detection) | `detection/observation_utilisation.rs` | #543 | `setBias` | 🟢 Active | Guyon & Elisseeff 2003 |
| [Input Sensitivity](#input-sensitivity-detection) | `detection/input_sensitivity.rs` | #435 | `setWeight`, `addNeuron`, `addSynapse`, `removeSynapse`, `setBias` | 🟢 Active | Simonyan et al. 2014 (gradient saliency) |

### 💡 Scoring & Recommendation

| Discovery Type | Source Module | Issue | Candidate Operations | Status | Prior art |
|----------------|--------------|-------|---------------------|--------|--------|
| [Output Bias Drift](#output-bias-drift-detection) | `recommendation/output_bias_drift.rs` | #361 | `setBias` | 🟢 Active | Nagel et al. 2019 (bias correction) |
| [Sample-Weighted](#sample-weighted-discovery) | `recommendation/sample_weighted.rs` | #423 | `setBias` | 🟢 Active | Freund & Schapire 1997; Lin et al. 2017 |
| [Add Neurons](#add-neurons) | `neuron/` | — | `addNeuron` | 🟢 Active | Fahlman & Lebiere 1990; Chen et al. 2016; Wu et al. 2020; Evci et al. 2022 |
| [Add Synapses](#add-synapses) | `synapse/` | #413 | `addSynapse` | 🟡 Fixed | Evci et al. 2022 (GradMax) |
| [Remove Low-Impact](#remove-low-impact-neurons) | `neuron/` | — | `removeNeuron` | 🟢 Active | LeCun et al. 1989; Molchanov et al. 2017 |
| [Remove Harmful Synapse](#remove-harmful-synapse) | `synapse/` | #416 | `removeSynapse` | 🟢 Active — scored by the #2597 loss-aware scorer; removals are counted per reason (#2600), hidden-neuron removals are proposed from the same scores (#2601), and the confirmed-win report is pinned (#2602) | Hassibi & Stork 1993 (OBS); Molchanov et al. 2017 |
| [Remove Neuron (Error)](#remove-neuron-high-error) | `focus/` | #414 | `removeNeuron` | ⛔ Disabled | LeCun et al. 1989; Zhou et al. 2018 |
| [Batch-Successful Grouping](#batch-successful-grouping) | `recommendation/batch_successful/` | #965 | `coordinatedStructural` (multiple) | ⛔ Disabled by default | Harik & Goldberg 1997; González et al. 2016 |

[Module-History Ranking](#module-history-ranking) (Issue #2630) proposes nothing
itself. It is a per-run experiment in which of the coordinated candidates above
survive the shortlist limit.

### 🏷️ Status Legend

| Status | Meaning |
|--------|---------|
| 🟢 Active | Working and producing results |
| 🟡 Fixed | Issue addressed, awaiting production validation |
| 🟠 Not tested | Rust produces candidates but NEAT-AI does not test them yet |
| ⚠️ Low volume | Working but rarely suggested |
| 🔴 Not working | Being tested but 0% success rate |
| ⛔ Disabled | Off in the shipped defaults — either permanently disabled due to a fundamental flaw, or gated behind an opt-in environment variable |

---

## 📖 Detailed Descriptions

**Input neurons** (Issue #2635): every type below that works on input neurons
takes them from the creature's `input` count (`input-0` to
`input-{input - 1}`). Production creatures do not list them in `neurons`; an
input neuron that is listed is used once.

### Saturated Neuron Detection

**Source**: `src/analysis/detection/saturation.rs` (Issue #342)

**Purpose**: Identifies neurons that are permanently saturated (stuck at
activation ceiling or floor) and recommends activation function changes or bias
adjustments. Saturated neurons pass no gradient information and block learning
in their region of the network.

**Detection criteria**:

1. **Activation near bounds**: For TANH, mean activation > 0.85 or < −0.85
   across samples (Issue #417: lowered from 0.95 to catch near-saturated
   neurons earlier). For LOGISTIC, mean activation > 0.90 or < 0.10
   (lowered from 0.95/0.05). For HARD_TANH, mean activation > 0.95
   (lowered from 0.99).
2. **Low relative variance**: Input varies but output does not (activation
   function is squashing all variation). Maximum std dev: 0.08 (Issue #417:
   raised from 0.05 to accommodate near-saturated neurons).
3. **Uses a bounded activation**: Only bounded activations (TANH, LOGISTIC,
   HARD_TANH, etc.) can saturate. Unbounded activations (RELU, IDENTITY) are
   excluded, except RELU dead-zone detection (all activations at zero).

**Recommended actions**:

1. **Change activation function**: Switch from TANH to IDENTITY to restore
   signal flow.
2. **Adjust bias**: Shift bias to move the neuron's operating point away from
   saturation.

**Output**: Emitted as `coordinatedStructuralCandidates` with `changeSquash`
and/or `setBias` operations.

---

### Bottleneck Neuron Detection

**Source**: `src/analysis/detection/bottleneck.rs` (Issue #343)

**Purpose**: Identifies hidden neurons that form information bottlenecks —
single points where many input signals converge through one neuron before
reaching outputs. A bottleneck limits the network's ability to represent
complex input combinations because one neuron's activation range must encode
all upstream information.

**Detection criteria**:

1. **High fan-in**: Many incoming connections (≥ `MIN_FAN_IN_FOR_BOTTLENECK`).
2. **High fan-in / fan-out ratio**: Significantly more inputs than outputs.
3. **Error concentration**: The neuron carries a disproportionate share of
   output error.
4. **Not an output neuron**: Output neurons are natural convergence points
   and are excluded.

**Recommended actions**:

1. **Add parallel neuron**: Create a new hidden neuron sharing a subset of
   inputs/outputs to increase capacity at the bottleneck.
2. **Add bypass synapse**: Add a direct connection from an upstream neuron
   to a downstream neuron, reducing dependency on the bottleneck.

**Output**: Emitted as `coordinatedStructuralCandidates` with `addNeuron`
and/or `addSynapse` operations.

---

### Dead Neuron Detection

**Source**: `src/analysis/detection/dead_neuron.rs` (Issue #341)

**Purpose**: Identifies neurons that have become effectively dead (always
outputting zero or near-zero activation) and recommends their removal. Dead
neurons waste computation without contributing to the network's output.

**Detection criteria**:

1. **Near-zero activation**: Mean absolute activation < 1e-6 across all
   samples.
2. **Zero variance**: Standard deviation of activation ≈ 0 (always outputs
   the same value).
3. **Fewer than 1% active samples**: Less than 1% of samples show activation
   above 0.01.
4. **Minimum 20 samples**: Required for statistical reliability.
5. **Hidden neurons only**: Output and input neurons are excluded.

**Removal confidence** combines activation proximity to zero (40%), variance
proximity to zero (40%), and sample count (20%, plateaus at 1000 samples).

**Recommended actions**:

1. **Remove the neuron**: Dead neurons consume GPU resources during both
   training and inference without contributing useful information.

**Output**: Emitted as `coordinatedStructuralCandidates` with `removeNeuron`
operations.

**Scan bounds (Issue #2370)**: the output-reachability of the dead hidden
neurons is computed in one shared pass over the creature's fan-out graph, not
one traversal per dead neuron. The pass is an iterative Tarjan
strongly-connected-components decomposition, so it is cycle-safe and cannot
recurse without bound. Its cost is O(V+E) plus the size of the output sets it
merges: each component's reachable-output set is built once, and a component
that adds no direct outputs and has a single successor shares that successor's
set without copying it. Merges remove duplicates as they go, so only the
distinct output ids a component keeps are charged, and the total kept across
all merges is capped at 8,000,000 ids (`MAX_REACHABILITY_MERGE_WORK` in
`src/analysis/detection/dead_neuron.rs`). The time a merge spends scanning
successor sets, duplicates included, is bounded by a deadline check every 4,096
elements. Each distinct output set's sorted name list is built once and shared
by the dead neurons that reach it, and the output names handed to candidates
are capped by the same 8,000,000 figure (counted separately), so a dead chain
above a wide fan-out cannot build dead-count × output-count names without
bound. When either cap is hit, the scan stops with
`ScanTruncation::CandidateCeiling` and keeps the candidates whose outputs were
already complete.
`detect_dead_neurons_with_deadline` also takes the analysis deadline and checks
it and the global cancellation flag on every walk iteration and once for each
dead neuron whose component is already memoised; a stop for either reason reports
`ScanTruncation::DeadlinePassed` on the returned `DeadNeuronScan`, and keeps the
candidates completed so far. A stop during the hidden-neuron (dead-criteria)
scan returns no candidates, because their output reachability cannot be
computed. The discovery spec uses the deadline variant and logs a tracing
warning on truncation. `detect_dead_neurons` keeps its signature and runs with
no deadline.

---

### Dormant Synapse Detection

**Source**: `src/analysis/detection/dormant_synapse.rs` (Issue #359, #1632)

**Purpose**: Identifies synapses that contribute negligible signal to their
target neuron. Dormant synapses waste computation during both forward pass and
discovery analysis without providing meaningful information flow.

**Detection criteria** (contribution-first — Issue #1632):

Dormancy is judged on **contribution** (`weight × source_activation`), not on
weight magnitude. A large weight whose source neuron is gated to ~0 across every
observation carries no signal and is removable; the previous weight-magnitude
gate hid these (166 such synapses were missed in production).

1. **Negligible mean contribution**: The mean absolute contribution
   (`|weight × source_activation|`) across samples is below a threshold — the
   primary dormancy criterion, applied regardless of weight magnitude.
2. **No single-observation spike**: The *maximum* absolute contribution is also
   negligible, so a synapse that is strongly active on even one observation is
   protected from removal.
3. **Not the sole connection**: The target neuron has other incoming synapses
   (removing the only input would be destructive).

**Recommended actions**:

1. **Remove the synapse**: Reduces network complexity and may allow the
   controller to allocate evaluation budget to more promising candidates.

**Output**: Emitted as `coordinatedStructuralCandidates` with `removeSynapse`
operations.

---

### Opposing Synapse Detection

**Source**: `src/analysis/detection/opposing_synapse.rs` (Issue #360)

**Purpose**: Identifies synapses whose contribution consistently works against
error reduction: under the recorded `target − output` residual, a synapse
opposes the error when its contribution (`weight × source_activation`) has
the opposite sign from the target's error.

**Detection criteria**:

1. **Positive predicted gain (Issue #2599)**: the shared loss-aware scorer
   (`compute_synapse_removal_gain`, the same owner as the harmful-synapse
   path since #2597) predicts a positive loss reduction for removing the
   synapse, or a larger positive reduction for flipping its weight.
2. **Meaningful contribution**: The synapse has a non-negligible mean absolute
   contribution (distinguishing from dormant synapses).
3. **Sufficient samples**: Enough recorded samples for statistical reliability.

The Pearson contribution–error correlation is reported as a diagnostic field
only — it no longer gates detection.

**Recommended actions**:

1. **Remove the synapse**: When the owner predicts a positive gain for
   removing it that is at least the predicted gain of flipping it.
2. **Flip the weight sign**: When the owner predicts a larger positive gain
   for the flip (the composite remove-and-re-add edit, modelled as removing
   a synapse of weight `2w`).

**Output**: Emitted as `coordinatedStructuralCandidates` with `removeSynapse`
or `setWeight` operations.

---

### Output Bias Drift Detection

**Source**: `src/analysis/recommendation/output_bias_drift.rs` (Issue #361)

**Purpose**: Identifies output neurons with a consistent error sign bias —
neurons whose errors are predominantly positive (predicting too low) or
predominantly negative (predicting too high) across training samples. This
systematic bias indicates the neuron's bias parameter needs adjustment.

**Detection criteria**:

1. **Consistent error sign**: More than a threshold fraction of errors share
   the same sign (e.g., > 70% positive or > 70% negative).
2. **Meaningful mean error**: The absolute mean error is above a minimum
   threshold (not just noise).
3. **Sufficient samples**: Enough recorded samples for statistical reliability.
4. **Output neurons only**: Hidden and input neurons are excluded (their errors
   are indirect).

**Recommended actions**:

1. **Set bias**: Adjust the output neuron's bias by the negative of the mean
   error to centre the predictions.

**Output**: Emitted as `coordinatedStructuralCandidates` with a `setBias`
operation.

---

### Oscillating Neuron Detection

**Source**: `src/analysis/detection/oscillating_neuron.rs` (Issue #358)

**Purpose**: Identifies hidden neurons whose activations oscillate between
positive and negative values across training samples, indicating the neuron
is fighting between two contradictory functions. Oscillating neurons may
benefit from an activation function change or bias adjustment to stabilise
their output.

**Detection criteria**:

1. **Sign changes**: The activation crosses zero frequently (more than 15%
   of consecutive sample pairs show sign changes; Issue #417: lowered from
   30% to catch mildly oscillating neurons).
2. **Balanced signs**: Both positive and negative activations appear in
   at least 10% of samples (Issue #417: lowered from 20% to catch more
   oscillating neurons).
3. **Meaningful magnitude**: The mean absolute activation is above a minimum
   threshold (distinguishing from dead neurons).
4. **Hidden neurons only**: Input and output neurons are excluded.

**Recommended actions**:

1. **Change activation function**: Switch to ABSOLUTE or RELU to stabilise
   sign.
2. **Adjust bias**: Shift the operating point to favour the dominant sign.

**Output**: Emitted as `coordinatedStructuralCandidates` with `changeSquash`
and/or `setBias` operations.

---

### Bimodal Neuron Detection

**Source**: `src/analysis/detection/bimodal_neuron.rs` (Issue #640)

**Purpose**: Detects hidden neurons whose pre-activation distribution is
bimodal or multimodal. Such neurons effectively serve two distinct input
regimes within a single neuron, limiting representational capacity. Splitting
into separate neurons allows each to specialise on one regime.

**Detection criteria**:

1. **Bimodal distribution**: The pre-activation values cluster into two or
   more distinct modes (detected via histogram analysis).
2. **Sufficient separation**: The modes are well-separated relative to their
   widths.
3. **Minimum samples**: At least 20 samples for statistical reliability.
4. **Hidden neurons only**: Input and output neurons are excluded.

**Recommended actions**:

1. **Add neuron**: Split the bimodal neuron by adding a new hidden neuron to
   handle one of the two activation regimes. The new neuron reads the
   original's incoming synapses at their own weights (at most the 15
   strongest) and feeds every neuron the original feeds at half the original
   weight.

**Output**: Emitted as `coordinatedStructuralCandidates` with `addNeuron` and
`addSynapse` operations. No candidate is emitted if the original neuron has no
incoming or no outgoing synapse.

---

### Restricted Range Detection

**Source**: `src/analysis/detection/restricted_range.rs` (Issue #399)

**Purpose**: Detects hidden neurons confined to a narrow sub-range of their
activation function's output domain. A neuron using TANH but only producing
values in [0.2, 0.4] wastes most of its representational capacity.

**Detection criteria**:

1. **Narrow output range**: The neuron's activation range uses less than a
   configured fraction of the activation function's full output domain.
2. **Consistent confinement**: The restriction holds across the majority of
   training samples.
3. **Hidden neurons only**: Input and output neurons are excluded.

**Recommended actions**:

1. **Change activation function**: Switch to a function whose output domain
   better matches the observed operating range.
2. **Adjust bias**: Shift the operating point to utilise more of the range.
3. **Adjust weight**: Scale incoming weights to spread the input across the
   active zone.

**Output**: Emitted as `coordinatedStructuralCandidates` with `changeSquash`,
`setBias`, or `setWeight` operations.

---

### Operating Point Analysis

**Source**: `src/analysis/detection/operating_point.rs` (Issue #401)

**Purpose**: Analyses hidden neuron pre-activation distributions against the
squash function's active zone. Detects neurons whose operating point is
shifted away from the dynamic region of their activation function, resulting
in underutilisation of the function's gradient capacity.

**Detection criteria**:

1. **Off-centre operating point**: The mean pre-activation value is
   significantly offset from the activation function's optimal region.
2. **Low dynamic range utilisation**: The neuron operates in a flat region
   of the activation curve.
3. **Hidden neurons only**: Input and output neurons are excluded.

**Recommended actions**:

1. **Adjust bias**: Shift the neuron's operating point toward the dynamic
   zone of its activation function.
2. **Adjust incoming weights**: Scale weights to move the pre-activation
   distribution into the active zone.

**Output**: Emitted as `coordinatedStructuralCandidates` with `setBias` or
`setWeight` operations.

---

### Unbounded Capping Detection

**Source**: `src/analysis/detection/unbounded_capping.rs` (Issue #441)

**Purpose**: Identifies neurons with unbounded activation functions (RELU,
IDENTITY, LEAKYRELU, etc.) that are producing high activations ("spiking")
and recommends capping them with a bounded version (e.g., RELU → RELU6).
High activations from unbounded functions can introduce noise into the
network.

**Detection criteria**:

1. **Uses an unbounded activation**: RELU, IDENTITY, LEAKYRELU, SOFTPLUS,
   ELU, SELU, SWISH, MISH, GELU, EXPONENTIAL, SQUARE, CUBE.
2. **High activations**: Maximum activation exceeds the capping threshold
   (e.g., > 6.0 for RELU → RELU6).
3. **Consistent spiking**: At least 30% of samples exceed the threshold
   (not just occasional spikes).
4. **Hidden neurons only**: Output neurons are excluded.

**Recommended actions**:

1. **Change RELU → RELU6**: Cap activations at 6.0 to reduce noise.
2. **Change LEAKYRELU → RELU6**: Cap positive activations (loses negative
   leak, but caps the positive side).
3. **Change IDENTITY → HARD_TANH or RELU6**: For high positive activations,
   use RELU6; for mixed activations, use HARD_TANH.

**Output**: Emitted as `coordinatedStructuralCandidates` with `changeSquash`
operations.

---

### Activation Mismatch Detection

**Source**: `src/analysis/detection/activation_mismatch.rs` (Issue #543)

**Purpose**: Detects neurons with poorly matched activation functions that
waste information. Examples include RELU neurons with negative bias (gating
out useful signal) or bounded activations that are underutilised.

**Detection criteria**:

1. **RELU with negative bias**: The neuron's bias pushes most inputs into the
   dead zone, wasting the neuron's capacity.
2. **Bounded activation underutilised**: The neuron uses a bounded function
   (TANH, LOGISTIC) but its inputs never reach the active region.
3. **Hidden neurons only**: Input and output neurons are excluded.
4. **Minimum samples**: At least 20 samples for reliable analysis.

**Recommended actions**:

1. **Change activation function**: Switch to a function that better matches
   the observed input distribution.
2. **Adjust bias**: Correct bias offset to restore useful signal flow.

**Output**: Emitted as `coordinatedStructuralCandidates` with `changeSquash`
and/or `setBias` operations.

---

### Monotonicity Detection

**Source**: `src/analysis/detection/monotonicity.rs` (Issue #643)

**Purpose**: Detects hidden neurons with non-monotonic activation–error
relationships. When a neuron's activation increases but the error both
improves and worsens depending on the region, the neuron is trying to serve
conflicting purposes and may benefit from being split or having its activation
changed.

**Detection criteria**:

1. **Non-monotonic relationship**: The activation–error curve reverses
   direction (positive correlation in some regions, negative in others).
2. **Sufficient samples**: Enough data points to establish the relationship
   reliably.
3. **Hidden neurons only**: Input and output neurons are excluded.

**Recommended actions**:

1. **Add neuron**: Split the neuron to handle different activation regions
   separately.
2. **Change activation function**: Switch to a function better suited to the
   observed relationship.

**Output**: Emitted as `coordinatedStructuralCandidates` with `addNeuron` or
`changeSquash` operations. The deterministic split-neuron UUID is retained
when free and salted when it collides with a UUID already in the creature.

---

### Error Plateau Detection

**Source**: `src/analysis/detection/error_plateau.rs` (Issue #545)

**Purpose**: Detects output neurons stuck in error stagnation — high mean
error combined with low error variance — indicating a local minimum plateau.
The neuron is consistently wrong by a similar amount but unable to improve
through normal weight adjustments.

**Detection criteria**:

1. **High mean error**: The output neuron has significant average error.
2. **Low error variance**: Error is consistent across samples (not noisy).
3. **Output neurons only**: Only output neurons with direct error
   measurements are analysed.
4. **Minimum samples**: At least 20 samples for reliability.

**Recommended actions**:

1. **Change activation function**: Escape the local minimum by changing the
   output function, altering the error surface.
2. **Adjust bias**: Shift the operating point to explore different regions.

**Output**: Emitted as `coordinatedStructuralCandidates` with `changeSquash`
and/or `setBias` operations.

---

### Output Range Compression Detection

**Source**: `src/analysis/detection/output_range_compression.rs` (Issue #645)

**Purpose**: Detects output neurons operating in a compressed sub-range of
their activation function's domain, reducing dynamic resolution. An output
using TANH but only producing values in [0.1, 0.3] is wasting most of its
output precision.

**Detection criteria**:

1. **Compressed output range**: The neuron's actual output range is a small
   fraction of the activation function's theoretical range.
2. **Output neurons only**: Only output neurons are analysed.
3. **Minimum samples**: At least 20 samples for reliability.

**Recommended actions**:

1. **Change activation function**: Switch to a function whose range better
   matches the observed output distribution.

**Output**: Emitted as `coordinatedStructuralCandidates` with `changeSquash`
operations.

---

### Output Squash Mismatch Detection

**Source**: `src/analysis/detection/output_squash_mismatch.rs` (Issue #545)

**Purpose**: Detects when output neurons use activation functions mismatched
to their target data range. For example, using HARD_TANH (output range
[-1, 1]) when the target data lies in [0, 1] (better suited to LOGISTIC).

**Detection criteria**:

1. **Range mismatch**: The activation function's output range does not match
   the observed target data distribution.
2. **Output neurons only**: Only output neurons are analysed.
3. **Minimum samples**: At least 20 samples for reliable distribution
   analysis.
4. **Finite error only**: neurons whose mean absolute error is NaN or infinite
   (including an `f32` sum overflow of finite errors) are skipped, so no
   output squash mismatch candidate carries a non-finite
   `expectedCreatureScoreGain`.

**Recommended actions**:

1. **Change activation function**: Switch to a function whose output range
   matches the target data range.

**Output**: Emitted as `coordinatedStructuralCandidates` with `changeSquash`
operations.

---

### Activation Function Recommendation

**Source**: `src/analysis/recommendation/activation_recommendation.rs` (Issue #431)

**Purpose**: Provides **proactive** activation function recommendations based
on input distribution analysis. Unlike reactive `changeSquash` candidates
triggered by saturation or oscillation detection, this module analyses input
patterns BEFORE problems occur and suggests activations that match the data
characteristics.

**Input distribution matching**:

1. **Gaussian inputs → TANH or SOFTPLUS**: Bell-curve distributed inputs work
   well with smooth, symmetric activations that map the full range.
2. **Sparse inputs → RELU variants**: Inputs with many zeros benefit from
   activations that preserve the sparsity pattern.
3. **Bounded inputs → LOGISTIC or HARD_TANH**: Inputs constrained to a tight
   range (e.g., [0,1]) match bounded activations.
4. **Uniform inputs**: Evenly distributed inputs are flexible; smooth
   activations like TANH, IDENTITY, or GELU work well.

**Output range analysis**:

1. **Binary outputs**: Recommend LOGISTIC, STEP, or BIPOLAR.
2. **Unit interval [0,1]**: Recommend LOGISTIC.
3. **Symmetric unit [-1,1]**: Recommend TANH or HARD_TANH.
4. **Unbounded**: Recommend IDENTITY or RELU.

**Gradient flow analysis**:

The module also considers gradient flow risk:
- Penalises TANH/LOGISTIC if inputs would cause saturation.
- Penalises RELU if many inputs are negative (information loss).

**Detection criteria**:

1. **Minimum 20 samples**: Required for reliable distribution analysis.
2. **Classification possible**: Input distribution must be classifiable.
3. **Significant improvement**: Recommended activation must score higher than
   current activation by at least 0.001.
4. **Different activation**: Does not recommend the same activation currently
   in use.

**Recommended actions**:

1. **Change activation function**: Switch to an activation that better matches
   the observed input distribution pattern.

**Output**: Emitted as `coordinatedStructuralCandidates` with `changeSquash`
operations.

**Expected improvement**: 20% reduction in saturation/oscillation issues
through proactive matching of activation to data characteristics.

---

### Bias Perturbation Detection

**Source**: `src/analysis/detection/bias_perturbation.rs` (Issue #551)

**Purpose**: Identifies neurons in suboptimal activation regimes and
recommends large bias shifts to escape local minima. Unlike small
gradient-based bias adjustments, this module proposes regime-shifting
perturbations that move the neuron's operating point to a fundamentally
different part of its activation function.

**Detection criteria**:

1. **Suboptimal regime**: The neuron operates in a region of its activation
   function where the gradient is too small (e.g., deep saturation) or the
   output is dominated by bias rather than input.
2. **High error despite stable activation**: The neuron has consistent
   activation but is contributing to significant error.
3. **Hidden neurons only**: Input and output neurons are excluded.
4. **Minimum samples**: At least 20 samples for reliability.

**Recommended actions**:

1. **Set bias**: Apply a large bias shift to move the neuron to a different
   activation regime (e.g., from saturated to linear region).

**Output**: Emitted as `coordinatedStructuralCandidates` with `setBias`
operations.

---

### Squash + Weight Rescale Detection

**Source**: `src/analysis/detection/squash_weight_rescale.rs` (Issue #548)

**Purpose**: Coordinates activation function changes with compensating
weight adjustments to preserve the neuron's operating point. When changing
a neuron's squash function (e.g., TANH → RELU), the downstream weights
must be rescaled to maintain equivalent signal magnitude, preventing
disruptive output changes.

**Detection criteria**:

1. **Better activation available**: A different activation function would
   improve the neuron's signal processing (detected by other modules).
2. **Downstream synapses exist**: The neuron has outgoing connections that
   need weight compensation.
3. **Hidden neurons only**: Input and output neurons are excluded.

**Recommended actions**:

1. **Change activation + adjust weights**: Atomically change the squash
   function and rescale all downstream synapse weights to preserve the
   operating point.

**Output**: Emitted as `coordinatedStructuralCandidates` with `changeSquash`
and `setWeight` operations applied atomically.

---

### High Error Squash Exploration

**Source**: `src/analysis/detection/high_error_squash_exploration.rs` (Issue #788)

**Purpose**: Proactively explores alternative activation functions for hidden
neurons that exhibit high prediction error. Unlike reactive modules (saturation,
mismatch), this module triggers on **error magnitude** — if a neuron's mean
absolute error is above a threshold, it simulates what each candidate activation
function would produce from the neuron's pre-activation values and recommends
the one that best reduces error.

This increases `changeSquash` candidate volume for a candidate type that
enjoys a high success rate (~65% in production).

**Detection criteria**:

1. **Pre-activation data available**: At least `MIN_SAMPLES` records with
   pre-activation (`value`) data.
2. **High mean absolute error**: Mean absolute error ≥ 0.10.
3. **Error reduction achievable**: At least one alternative activation
   function reduces error by ≥ 15% relative to the current activation.
4. **Not already linear**: Neurons with `IDENTITY` activation are excluded
   (they are already the most flexible).

**Recommended actions**:

1. **Change activation**: Replace the current squash function with the
   candidate that achieves the largest error reduction.

**Output**: Emitted as `coordinatedStructuralCandidates` with `changeSquash`
operations.

---

### Low-Impact Neuron Detection

**Source**: `src/analysis/detection/low_impact_neuron.rs` (Issue #793)

**Purpose**: Identifies hidden neurons whose activations are consistently
near-zero but above the dead-neuron threshold. These neurons sit in the
"twilight zone" between truly dead (< 1e-6) and meaningfully active (> 0.04)
— they contribute virtually nothing to the network's output yet still consume
complexity budget. Removing them simplifies the creature without meaningful
accuracy loss.

This module complements `dead_neuron.rs` by broadening the removal pool
with a tiered confidence approach.

**Detection criteria**:

1. **Mean absolute activation** between the dead threshold (1e-6) and
   the low-impact ceiling (0.04). Issue #892 widened the ceiling after
   production evidence showed successful `remove-low-impact` candidates with
   mean activation up to ~0.04.
2. **Low activation variance**: The neuron is consistently near-zero, not
   sporadically spiking. The absolute standard-deviation ceiling widened with
   it (Issue #892) and is now 0.02.
3. **Hidden neurons only**: Output and input neurons are excluded.
4. **Sufficient samples**: At least `MIN_DISCOVERY_SAMPLE_COUNT` records.

**Confidence scoring**:

- **Activation proximity**: Lower mean absolute activation = higher confidence.
- **Variance consistency**: Lower standard deviation relative to mean = higher confidence.
- **Sample sufficiency**: More samples = higher confidence (plateaus at 500).

**Output**: Emitted as `coordinatedStructuralCandidates` with `removeNeuron`
operations.

---

### Noise-to-Signal Ratio Detection

**Source**: `src/analysis/detection/noise_signal.rs` (Issue #434)

**Purpose**: Part of the "Brilliant but Brittle" initiative (Issue #432). This
module identifies neurons and synapses with high noise-to-signal ratios that
contribute to brittle predictions when bad or missing observations wildly
affect outputs.

**Detection criteria for noisy neurons**:

1. **Low activation variance**: The neuron's activation varies little across
   samples, indicating it doesn't respond to meaningful input patterns.
2. **High error variance**: The neuron's error varies significantly, indicating
   unpredictable contribution to network output.
3. **Poor correlation**: Activation changes don't correlate with error reduction.
4. **Noise-to-signal ratio > threshold**: The ratio of error variance to
   activation variance exceeds the configurable threshold (default: 2.0).
5. **Hidden neurons only**: Input and output neurons are excluded.
6. **Minimum 20 samples**: Required for statistical reliability.

**Detection criteria for noisy synapses**:

1. **Large weight**: Amplifies variance from upstream neurons (≥ 0.1).
2. **Noisy source**: Source neuron has high variance but poor error correlation
   with the target.
3. **Low signal contribution**: The synapse contributes more noise (variance)
   than signal (error reduction).
4. **Noise exceeds signal by 2×**: Noise contribution is at least twice the
   signal contribution.

**Environment variable**:

- `NEAT_AI_DISCOVERY_NOISE_SIGNAL_THRESHOLD`: Configure the noise-to-signal
  ratio threshold for neuron detection (default: 2.0).

**Recommended actions**:

1. **Remove noisy neurons**: Hidden neurons with poor signal-to-noise are
   candidates for removal via `removeNeuron`.
2. **Remove noisy synapses**: Synapses that amplify noise without signal benefit
   can be removed via `removeSynapse`.
3. **Reduce synapse weight**: For synapses with some signal contribution,
   `setWeight` reduces the weight by 50% to dampen noise while preserving
   some signal.

**Output**: Emitted as `coordinatedStructuralCandidates` with `removeNeuron`,
`removeSynapse`, or `setWeight` operations.

---

### Weight Coherence Detection

**Source**: `src/analysis/detection/weight_coherence.rs` (Issue #437)

**Purpose**: Part of the "Brilliant but Brittle" initiative. Validates weight
configurations for coherence across three sub-detectors: incoherent weight
ratios, near-constant output paths, and symmetric weight cancellation.

**Detection criteria — Incoherent weight ratios**:

1. **Extreme ratio**: The ratio between a neuron's largest and smallest
   incoming weight magnitudes exceeds a threshold, meaning some inputs are
   effectively ignored while others dominate.
2. **Hidden neurons only**: Input and output neurons are excluded.

**Detection criteria — Near-constant paths**:

1. **Tiny combined weight**: The product of incoming and outgoing weights
   is so small that the neuron contributes a near-constant signal regardless
   of input variation.

**Detection criteria — Symmetric cancellation**:

1. **Opposing weights**: Two synapses with nearly equal magnitude but
   opposite signs feed the same target, cancelling each other's contribution.
2. **Bounded pair scan**: Targets whose weighted fan-in exceeds
   `MAX_FANIN_FOR_CANCELLATION_SCAN` (256) are skipped and counted, since the
   per-target pair scan is O(k²); the whole scan also stops once it has found
   `MAX_SYMMETRIC_CANCELLATION_CANDIDATES` (1024) candidates or the analysis
   deadline is reached, and a truncated or target-skipping scan is logged.
   Each source neuron's `obs_index → activation` map is built once and reused
   across all pairs and targets, instead of being rebuilt per pair.

**Recommended actions**:

1. **Adjust weights**: Rebalance incoherent weight ratios via `setWeight`.
2. **Remove synapses**: Prune near-constant or cancelling paths via
   `removeSynapse`.

**Output**: Emitted as `coordinatedStructuralCandidates` with `setWeight`
or `removeSynapse` operations.

---

### Weight Magnitude Reset Detection

**Source**: `src/analysis/detection/weight_magnitude_reset.rs` (Issue #550)

**Purpose**: Identifies synapses stuck in local weight minima — weights that
are suboptimal but where small gradient steps cannot escape the current
basin. Generates exploratory `setWeight` candidates with large magnitude
changes to jump to a different region of the loss surface.

**Detection criteria**:

1. **Stuck weight**: The synapse weight has not changed significantly across
   recent training iterations despite ongoing error.
2. **Persistent error**: The synapse's target neuron still has meaningful
   error that could benefit from weight change.
3. **Sufficient samples**: At least 20 samples for reliability.

**Recommended actions**:

1. **Reset weight magnitude**: Apply a large weight change to escape the
   local minimum (e.g., double, halve, or negate the current weight).

**Output**: Emitted as `coordinatedStructuralCandidates` with `setWeight`
operations.

---

### Weight Polarity Flip Detection

**Source**: `src/analysis/detection/weight_polarity_flip.rs` (Issue #644)

**Purpose**: Detects synapses where the gradient sign is consistently
opposite to the weight sign, indicating the weight should be negated.
Rather than waiting for many small gradient descent steps to cross zero,
this module recommends a direct sign inversion.

**Detection criteria**:

1. **Gradient–weight sign disagreement**: The computed gradient consistently
   indicates the weight should move in the opposite direction (toward sign
   reversal).
2. **Sufficient consistency**: The sign disagreement holds across a majority
   of training samples.
3. **Meaningful magnitude**: The gradient and weight both have non-trivial
   magnitude.

**Recommended actions**:

1. **Flip weight polarity**: Negate the synapse weight to align with the
   gradient direction.

**Output**: Emitted as `coordinatedStructuralCandidates` with `setWeight`
operations.

---

### Fan-in Polarity Conflict Detection

**Source**: `src/analysis/detection/fanin_polarity_conflict.rs` (Issue #641)

**Purpose**: Identifies hidden neurons receiving incoming synapses with
conflicting polarities — a mix of strong positive and strong negative
weights that partially cancel each other. This wastes representational
capacity as the neuron tries to combine contradictory signals.

**Detection criteria**:

1. **Mixed polarity fan-in**: The neuron has incoming synapses with both
   significant positive and significant negative weights.
2. **Partial cancellation**: The positive and negative contributions
   substantially offset each other.
3. **Hidden neurons only**: Input and output neurons are excluded.

**Recommended actions**:

1. **Add neuron**: Split the conflicting inputs by routing positive-weight
   and negative-weight paths through separate neurons.
2. **Add synapse**: Add bypass connections for the dominant polarity group.

**Output**: Emitted as `coordinatedStructuralCandidates` with `addNeuron`
and/or `addSynapse` operations. The legacy synthetic UUID is retained when
free; a numeric salt is added if it is already in the creature. Synapse
operations use the selected UUID.

---

### Correlated Error Pattern Detection

**Source**: `src/analysis/detection/correlated_error.rs` (Issue #344)

**Purpose**: Identifies groups of output neurons that exhibit correlated error
patterns across samples, suggesting they share a common missing cause.
Recommends structural changes that address the shared cause rather than
treating each output independently.

**Detection method**:

1. **Compute error correlation matrix**: For each pair of output neurons,
   compute the Pearson correlation of their per-sample errors.
2. **Cluster correlated outputs**: Group outputs with correlation > threshold
   (0.7).
3. **Identify shared error samples**: Find samples where all neurons in a
   cluster err in the same direction.
4. **Find predictive inputs**: Identify which input neuron activations predict
   the shared error pattern. The 15 strongest are connected to the new neuron
   (`MAX_NEW_NEURON_INPUTS`).

**Bounds** (Issue #2346): the n_outputs² correlation matrix is only built when
eligible outputs (output neurons with at least 20 records, at least one
carrying errors) are at or below `MAX_CORRELATED_ERROR_OUTPUTS` (1,000); above
it the scan returns no groups (`OutputCeilingExceeded`). Above
`MAX_CORRELATED_ERROR_INPUTS` (10,000) input-typed neurons, the
predictive-input search is skipped per group (`InputCeilingExceeded`), so
groups are still emitted with empty `predictive_input_uuids`. The
deadline-aware entry point checks the shared analysis deadline before matrix
allocation, per matrix row and pair, at the start and end of each group,
and per candidate input. Cancellation while building the matrix returns no
groups; cancellation during group analysis keeps groups completed before
cancellation.

**Recommended actions**:

1. **Add shared hidden neuron**: A new neuron connecting predictive inputs to
   all outputs in the correlated group, addressing the shared missing cause.

**Output**: Emitted as `coordinatedStructuralCandidates` with `addNeuron` and
`addSynapse` operations. The legacy FNV-derived neuron UUID is retained when
free; a numeric salt is added on collision and the selected UUID is used by
synapse operations.

---

### Multi-Hop Candidate Analysis

**Source**: `src/analysis/recommendation/multi_hop.rs` (Issue #230)

**Purpose**: Current discovery only considers single-hop improvements (adding
one synapse or neuron). For deep networks, multi-hop improvements (adding a
path of 2–3 connections) may be more effective. This module analyses
intermediate neurons to find deeper structural improvements.

**Detection method**:

1. **Identify target neurons with errors**: Focus on output and hidden neurons
   that have recorded errors.
2. **Find correlated intermediates**: For each target, find neurons whose
   activation correlates with the target's error but are not directly
   connected.
3. **Build multi-hop paths**: Chain source → intermediate(s) → target paths
   where each hop has a correlation-based improvement estimate.
4. **Prune aggressively**: Limit depth to 3 hops max, filter by correlation
   threshold, and skip already-connected pairs.

**Recommended actions**:

1. **Add bypass synapse**: Connect the best source directly to the target
   (2-hop path).
2. **Add relay neuron**: Insert a new hidden neuron along the path to relay
   information (3-hop path).

**Output**: Emitted as `coordinatedStructuralCandidates` with `addNeuron`
and/or `addSynapse` operations.

---

### Redundant Path Pruning

**Source**: `src/analysis/detection/redundant_path.rs` (Issue #164)

**Discovery type**: `COORDINATED_PRUNE_AND_REWEIGHT`

**Purpose**: Detect that two existing paths feeding the same output compute
the same thing, prune the redundant path, and renormalise the survivor's
weight.

**Detection criteria**:

1. **Highly correlated activations**: Pearson correlation ≥ 0.85 between the
   two sources' activation patterns.
2. **Anti-correlated error gradients**: Both paths push the error in the same
   direction (strengthens redundancy case).
3. **Shared downstream synapses**: Both sources feed into the same target
   neuron.

**How it works**:

1. For each target neuron, collect the existing synapse sources with at least
   30 recorded activation samples, keeping only the 64 with the largest
   absolute weight (see Scan bounds).
2. For each pair of those sources, compute the Pearson activation
   correlation.
3. If correlation ≥ 0.85, the weaker synapse (by absolute weight) is a prune
   candidate.
4. The survivor's weight is renormalised to `keep_weight + prune_weight` (sum
   of both weights).

**Scan bounds (Issue #2374)**: the pair scan is capped per target at the 64
existing incoming paths with the largest |weight| (at most 2,016 pairs per
target); the weaker paths beyond those 64 are skipped and a warning is logged.
The scan stops once 256 redundant-path candidates have been emitted. The
analysis deadline and the global cancellation flag are checked before every
pair; if either is hit the scan returns its partial results and logs a warning
naming the stop reason (`DeadlinePassed` for the deadline, `CandidateCeiling`
for the candidate cap). See
[docs/discoveries/redundant-path.md](discoveries/redundant-path.md#scan-bounds)
for details.

**Example scenario**:
```mermaid
graph LR
    I0["🔵 input-0<br/><i>linear ramp</i>"] -->|"w=0.5"| O["🎯 output-0"]
    I1["🔵 input-1<br/><i>identical ramp</i>"] -.->|"w=0.3 ❌ remove"| O
    style I0 fill:#2ecc71,stroke:#333,color:#fff
    style I1 fill:#e74c3c,stroke:#333,color:#fff
    style O fill:#3498db,stroke:#333,color:#fff
```

> **Detected**: correlation = 0.99 → redundant
> **Result**: `removeSynapse(input-1 → output-0)` + `setWeight(input-0 → output-0, weight=0.8)`

**Output**: Emitted as `coordinatedStructuralCandidates` with `removeSynapse`
and `setWeight` operations.

---

### Topology-Aware Structure Analysis

**Source**: `src/analysis/detection/topology.rs` (Issue #422)

**Purpose**: Analyses overall network structure to identify topology-based
improvements. Unlike per-neuron detectors (saturation, dead neuron), this
module takes a holistic view of path lengths and connectivity balance to
suggest structural changes that improve information flow.

**Detection criteria — Long path**:

1. **Shortest path to output > 3 hops**: Uses reverse BFS from all outputs
   to compute shortest path length for each hidden neuron.
2. **Sufficient samples**: At least 20 recorded samples for the neuron.
3. **Positive error**: The neuron carries meaningful error (no improvement
   expected if error is zero).
4. **No existing shortcut**: Only suggests skip connections where one does
   not already exist.

**Detection criteria — Connectivity imbalance**:

1. **Fan-in ratio ≥ 3.0**: The most-connected hidden neuron has at least
   3× the fan-in of the least-connected hidden neuron.
2. **Starved neurons flagged**: Neurons with fan-in below the imbalance
   threshold are candidates for additional connections.
3. **Sufficient samples**: At least 20 recorded samples.

**Recommended actions**:

1. **Add skip connection** (long path): Connect a distant hidden neuron
   directly to an output, shortening the effective path and reducing
   gradient attenuation.
2. **Add input connection** (connectivity imbalance): Connect an unused
   input to a starved hidden neuron to balance information flow.

**Output**: Emitted as `coordinatedStructuralCandidates` with `addSynapse`
operations.

**Expected improvement**: 10–15% success rate for topology-based suggestions,
complementing existing activation-based discovery.

**Scan bounds and cancellation**: The detector selects one output UUID for
long-path candidates because every output has reverse-BFS distance zero and a
hidden neuron more than three hops away cannot already connect directly to an
output. It copies the cached input UUID set once, then stops at the first
unconnected input for each starved neuron. If `H` is the hidden-neuron count,
`I` the input count, and `E_s` the existing input edges examined during those
searches, this selection work is `O(H + I + E_s)`, with `E_s ≤ E` (the
creature's edge count): every rejected input is an existing edge to a
different target. Copying the input UUIDs alone does not remove the possible
`O(H·I)` upper bound when the graph itself contains those edges. Preparation
and reverse BFS are `O(M + R + V + E)`, where `M` is the record-row count, `R`
the total error-element count, and `V` the neuron count. Candidate ordering
adds an uninterruptible `O(C log C)` sort for `C` candidates.

Deadline and global-cancellation checks run during record and error-element
processing, hidden-neuron qualification, output collection, reverse BFS,
input copying, and the long-path, fan-in, and imbalance scans. A local topology
cache is built without checks when the caller does not provide one, and the
candidate sort cannot be interrupted; cancellation is reported after the sort
if then observed. `BoundedScan` retains completed candidates in gain order and
reports `DeadlinePassed` when an interruptible scan stops.

---

### Topology Diversification Detection

**Source**: `src/analysis/detection/topology_diversification.rs` (Issue #549)

**Purpose**: Detects when the network topology is too simple for the
problem complexity and recommends adding neurons to increase the
dimensionality of the solution space. Unlike bottleneck detection (which
finds local convergence points), this module assesses global network
capacity.

**Detection criteria**:

1. **Low topological complexity**: The network has fewer hidden neurons
   than the problem dimensionality suggests.
2. **Persistent error**: The network has significant remaining error that
   cannot be reduced with existing structure.
3. **Sufficient samples**: At least 20 samples for analysis.

**Traversal cost**: Input reachability and maximum hidden depth are computed
iteratively in validated neuron evaluation order, in O(N + S) time and storage
for N neurons and S synapses. Synapses with dangling endpoints are omitted from
the depth graph, matching the pipeline's tolerance of unresolved neuron UUIDs.

**Recommended actions**:

1. **Add neuron**: Insert a new hidden neuron to increase the network's
   representational capacity.

**Output**: Emitted as `coordinatedStructuralCandidates` with `addNeuron`
operations.

---

### Skip Connection Detection

**Source**: `src/analysis/detection/skip_connection.rs` (Issue #570)

**Purpose**: Analyses topological depth and gradient attenuation to identify
deep hidden neurons that would benefit from residual-style skip connections.
Deep neurons suffer from vanishing gradient effects; a skip connection
provides a shorter gradient path.

**Detection criteria**:

1. **Depth from the inputs**: Each neuron's topological depth is the longest
   path from any input. Inputs come from the creature's `input` count
   (`input-0` to `input-{input - 1}`) and need not be listed in `neurons`
   (Issue #2523). A neuron is deep when its depth is at least 3
   (`MIN_DEEP_DEPTH`). Only hidden neurons with at least
   `MIN_DISCOVERY_SAMPLE_COUNT` recorded samples are considered.
2. **Gradient attenuation**: The deep neuron's mean absolute error divided by
   the mean error of the shallow hidden neurons (depth 2 or less, ignoring
   those with zero error) is below `ATTENUATION_THRESHOLD` (0.5).
3. **Shallow source available**: At least one input or depth-1 hidden neuron
   is not already connected to the deep neuron, and the estimated improvement
   (depth gap × attenuation severity × 0.005) is positive.

**Recommended actions**:

1. **Add skip synapse**: `addSynapse` **from** the first unconnected depth-0
   source (an input), else the first unconnected depth-1 source (a hidden
   neuron), **to** the deep neuron. The synapse never targets an output
   neuron. The initial weight is `0.01 × min(mean error, 1)`, close to zero so
   existing behaviour is not disrupted.

**Cost and cancellation** (Issue #2368): The depth pass is a Kahn topological
pass, O(V + E). A cyclic synapse graph returns no candidates, reported as
`SkipConnectionStop::CycleDetected`, instead of looping. Each deep target scans
shallow sources only until its first unconnected one (depth-0 sources before
depth-1), so the pair search is bounded by the target's existing in-edges plus
one per target. The analysis deadline and global cancellation are checked
before the depth pass, once per neuron popped, and once per deep target. A stop
in the depth pass yields no candidates, because the depths are incomplete. A
stop in the target loop keeps the candidates gathered so far. The dispatch spec
logs a warning with the reason.

**Output**: Emitted as `coordinatedStructuralCandidates` with `addSynapse`
operations.

---

### Symmetry Breaking Detection

**Source**: `src/analysis/detection/symmetry_breaking.rs` (Issue #569)

**Purpose**: Identifies pairs of hidden neurons with near-identical weight
configurations and activation functions. Symmetric neurons waste network
capacity by computing effectively the same function. Breaking the symmetry
allows each neuron to specialise.

**Detection criteria**:

1. **Near-identical weights**: Both neurons have very similar incoming and
   outgoing synapse weights.
2. **Same activation**: Both neurons use the same squash function.
3. **High activation correlation**: Activation patterns are highly
   correlated across training samples.
4. **At least 2 hidden neurons**: Cannot detect symmetry with fewer.

**Recommended actions**:

1. **Adjust bias**: Shift one neuron's bias to break the symmetry.
2. **Adjust weight**: Modify one neuron's incoming weight to differentiate.
3. **Change activation**: Give one neuron a different squash function.

**Output**: Emitted as `coordinatedStructuralCandidates` with `setBias`,
`setWeight`, or `changeSquash` operations.

---

### Co-Adaptation Detection

**Source**: `src/analysis/detection/co_adaptation.rs` (Issue #571)

**Purpose**: Identifies pairs of hidden neurons with highly correlated
activations, indicating they have co-adapted to compute redundant
representations. Unlike symmetry breaking (which detects identical weights),
co-adaptation detects functional redundancy even when weight configurations
differ.

**Detection criteria**:

1. **High activation correlation**: Pearson correlation ≥ 0.9 between the
   two neurons' activation patterns across training samples.
2. **Both hidden neurons**: Only hidden-to-hidden pairs are considered.
3. **Sufficient samples**: At least 20 samples for statistical reliability.

**Scan bounds**: the pairwise comparison is capped at the first 256 eligible
hidden neurons (creature evaluation order) — at most 32,640 pairs — and stops
once 256 co-adapted pairs are found; the scan also checks the discovery
deadline and the global cancellation flag before each outer row and returns
its partial results if either is hit. See
[docs/discoveries/co-adaptation.md](discoveries/co-adaptation.md#-scan-bounds)
for details.

**Recommended actions**:

1. **Remove neuron**: Remove the weaker of the two co-adapted neurons.
2. **Adjust weight**: Rescale the survivor's outgoing weights to compensate.

**Output**: Emitted as `coordinatedStructuralCandidates` with `removeNeuron`
and/or `setWeight` operations.

---

### Merge Redundant Neuron Detection

**Source**: `src/analysis/merge_redundant_neuron.rs` (Issue #1633)

**Purpose**: Consolidates redundant hidden neurons. When two hidden neurons
carry essentially the same signal (activations correlated at `|r| > 0.999`),
one is pure width — it costs forward-pass and discovery-analysis budget without
adding representational capacity. Where [Co-Adaptation](#co-adaptation-detection)
only *observes* the correlation, this generator **folds** the redundant neuron's
per-sample signal into its twin so the neuron can be removed while preserving the
network's output.

**How the fold works**:

The linear relationship between the removed neuron `r` and the kept twin `k` is
fitted by least squares over the recorded window: `a_r ≈ α·a_k + β`. For each
outgoing connection `r → t` with weight `w`, the removed neuron contributes
`w·a_r ≈ w·α·a_k + w·β` to target `t`. That contribution is redirected onto the
twin:

- the twin edge `k → t` gains weight `α·w` (a `setWeight` on an existing edge, or
  an `addSynapse` when the twin has no edge to `t`), and
- target `t`'s bias gains the constant `β·w` (a `setBias`).

The redundant neuron and every synapse touching it are then removed with a single
`removeNeuron`.

**Detection criteria**:

1. **High positive correlation**: Pearson correlation ≥ 0.999 (configurable).
   Anti-correlated pairs are deliberately excluded — production snapshot mining
   (Issue #1631) found genuine duplicates, not opposing pairs.
2. **Both hidden neurons** with at least 20 aligned samples.
3. **Not directly connected**: a pair joined by a synapse is skipped to avoid
   creating a self-loop.
4. **Lower-impact removed**: the neuron with the smaller downstream impact
   (`mean|activation| × Σ|outgoing weight|`) is folded into its higher-impact
   twin. Each neuron participates in at most one emitted candidate.

**Evaluate-before-accept**: each candidate carries the maximum per-sample residual
the fold would introduce, so NEAT-AI validates it on the recorded window through
the same evaluate-before-accept ablation gate as the #1623 bias-fold work — a pair
that only *looks* redundant is rejected rather than deleted blind.

**Output**: Emitted as `coordinatedStructuralCandidates` with `setWeight` /
`addSynapse`, `setBias`, and `removeNeuron` operations.

---

### Output Conflict Detection

**Source**: `src/analysis/detection/output_conflict.rs` (Issue #639)

**Purpose**: Identifies hidden neurons whose per-output error contributions
conflict — the neuron helps reduce error for some output neurons while
simultaneously increasing error for others. Such neurons are serving
contradictory purposes and should be specialised.

**Detection criteria**:

1. **Conflicting contributions**: The neuron's activation reduces error for
   some outputs but increases error for others.
2. **Multiple outputs**: At least 2 output neurons must exist for conflict
   to be detected.
3. **Hidden neurons only**: Only hidden neurons are analysed.

**Recommended actions**:

1. **Add synapse**: Add targeted connections to help the conflicted neuron
   specialise for specific outputs.
2. **Add neuron**: Split the neuron so each copy can serve different outputs.

**Output**: Emitted as `coordinatedStructuralCandidates` with `addSynapse`
and/or `addNeuron` operations.

---

### Hard Sample Cluster Detection

**Source**: `src/analysis/detection/hard_sample_cluster.rs` (Issue #642)

**Purpose**: Identifies observation groups that are consistently high-error
across all output neurons. These "hard samples" represent input patterns
that the network has not learned to handle. The module finds which input
features discriminate hard samples from easy ones and recommends structural
changes to improve performance on those patterns.

**Detection criteria**:

1. **Consistently high error**: The observation has above-average error
   across all (or most) output neurons.
2. **Clustered**: Multiple hard observations share similar input feature
   patterns.
3. **Discriminative inputs**: Input neuron activations that distinguish hard
   from easy observations can be identified. The 15 strongest are connected to
   the new neuron (`MAX_NEW_NEURON_INPUTS`).

**Recommended actions**:

1. **Add neuron**: Insert a new hidden neuron targeting the discriminative
   input features.
2. **Add synapse**: Connect discriminative inputs to existing neurons that
   handle the problematic output.

**Output**: Emitted as `coordinatedStructuralCandidates` with `addNeuron`
and/or `addSynapse` operations.

---

### Gradient-Based Synapse Adjustment

**Source**: `src/analysis/recommendation/gradient_discovery.rs` (Issue #421)

**Purpose**: Computes local gradients (∂error/∂weight) for each synapse and
proposes weight adjustments in the error-reducing direction. Unlike
correlation-based methods that measure association strength, gradient-based
discovery provides directional information about which way to adjust weights
for maximum error reduction.

**Detection criteria**:

1. **High gradient magnitude**: The absolute mean gradient exceeds a minimum
   threshold (0.01), indicating the synapse has significant error-reduction
   potential through weight adjustment.
2. **Sufficient samples**: At least 10 recorded samples for statistical
   reliability.
3. **Gradient consistency**: The ratio of mean gradient magnitude to standard
   deviation exceeds 0.3, ensuring the gradient direction is reliable rather
   than noise-driven.

**Gradient computation**:

For each synapse (source → target), the local gradient is computed as:

```
∂error/∂weight ≈ mean(source_activation × target_error)
```

This approximates how much the target error would change for a small weight
perturbation, using the chain rule of differentiation.

**Recommended actions**:

- **SetWeight**: Adjust the weight by a small step in the gradient descent
  direction: `new_weight = old_weight - learning_rate × gradient`.
  The learning rate is conservative (0.1) since NEAT-AI validates via ablation.

**Output**: Emitted as `coordinatedStructuralCandidates` with `setWeight`
operations.

**Expected improvement**: 25–30% success rate for weight adjustment candidates,
more accurate than correlation-based methods for predicting improvement direction.

---

### Compound Degradation Detection

**Source**: `src/analysis/detection/compound_degradation.rs` (Issue #929)

Detects coordinated degradations where multiple parameters (bias + weight) need
simultaneous correction. Neither fix alone fully explains the performance loss —
both must be restored together.

**Detection criteria**:

1. **Bias drift**: A hidden neuron has consistent, non-zero mean error suggesting
   the bias is wrong.
2. **Weight error correlation**: A synapse has error correlated with its source
   activation, suggesting the weight is wrong.
3. **Same forward path**: Both corrections are on the same forward path to an
   output neuron.
4. **Combined improvement**: The combined correction is predicted to improve the
   creature's score.

**Recommended actions**:

- **SetBias**: Correct the neuron's operating point.
- **SetWeight**: Correct the synapse's contribution.
- Both applied atomically as a `coordinatedStructural` candidate.

**Scan bounds (Issue #2367)**: Only the strongest 256 bias corrections and 256
weight corrections (by estimated improvement) enter the pairing step, bounding it
to 65,536 pairs. Each neuron's reachable outputs (within three hops) are computed
once with a visited set, not once per pair, and at most 256 candidates are
emitted (strongest first). The pairing step checks the analysis deadline and
global cancellation once per bias row and returns the candidates found so far.

**Expected improvement**: Addresses cases where individual `setBias` or
`setWeight` candidates fail because only part of the degradation is corrected.

---

### Bounded Range Detection

**Source**: `src/analysis/detection/bounded_range.rs` (Issue #395)

**Purpose**: Detects input and hidden neurons with sentinel value clusters at
their activation boundaries. Many real-world datasets use special values
(e.g., -1, 0, NaN-replacements) to indicate missing or invalid data. These
sentinel values distort the neuron's effective operating range and should be
gated out.

**Detection criteria**:

1. **Boundary clusters**: A significant fraction of activation values are
   clustered at the minimum or maximum of the observed range.
2. **Bimodal distribution**: The activation distribution splits into a
   sentinel cluster and a data cluster.
3. **Input or hidden neurons**: Both input and hidden neurons are analysed.
4. **Minimum samples**: At least 20 samples for reliability.
5. **Useful spread**: The useful (non-sentinel) values spread over more than
   `SENTINEL_TOLERANCE` (0.02), so a two-valued signal is not flagged.

**Recommended actions**:

1. **Add gating neuron**: Insert a RELU-gated neuron that suppresses the
   sentinel region, passing through only the data region. The gate is placed
   before the earliest neuron it feeds (`insertBeforeNeuronUuid`).
2. **Add synapses**: Connect the source to the gate, and the gate to each
   neuron the source feeds, at the source's own weight to that neuron. A source
   that feeds nothing gives no candidate. When the sentinel sits above the
   useful range, the gate reads the source inverted (source → gate weight −1,
   bias +centre, outgoing weights negated).

**Output**: Emitted as `coordinatedStructuralCandidates` with `addNeuron`
and `addSynapse` operations.

The candidate converter indexes source-target synapses in one topology pass,
preserving synapse order and the first weight for duplicate connections. The
discovery path checks the shared analysis deadline and cancellation while it
builds that index and processes high-fan-out inputs; candidates completed
before a stop are retained.

---

### Sentinel Gating Detection

**Source**: `src/analysis/detection/sentinel_gating.rs` (Issue #400)

**Purpose**: Detects input neurons whose sentinel values carry no useful
signal. A sentinel value (e.g., -1 for "missing data") is otherwise processed
as a normal input. This module proposes gated neuron structures using STEP
activation to mask sentinel regions.

**Detection criteria**:

1. **Sentinel value presence**: The input has a distinct cluster of values
   at a boundary (e.g., exactly -1 or 0).
2. **Error decorrelation**: The outputs' error variance at the sentinel's
   observations is *lower* than at the rest, indicating the sentinel does not
   influence the outputs. An input has no recorded error of its own, so each
   input sample is matched on `obs_index` to the output neurons' recorded
   errors and the variance is summed over the outputs (Issue #2637). Shared
   with observation range detection — the single accept/reject rule lives in
   `src/analysis/detection/sentinel_cluster.rs` (Issue #2042).
3. **Separation**: The cluster is clear of the useful range by at least
   `MIN_SENTINEL_GAP`.
4. **Input neurons only**: Only input neurons are analysed.
5. **Minimum samples**: At least 20 samples with a recorded output error.

**Recommended actions**:

1. **Add gating neuron**: Insert a STEP neuron that outputs 0 for sentinel
   values and 1 for data values.
2. **Add synapse**: Connect the gate to the downstream path, effectively
   multiplying the input by the gate output.

**Output**: Emitted as `coordinatedStructuralCandidates` with `addNeuron`
and `addSynapse` operations. The legacy gate UUID is retained when free; if
already present in the creature, conversion salts it and uses that UUID in the
gate's synapses. The gate is inserted before the earliest neuron it feeds
(`insertBeforeNeuronUuid`), so a forward-only creature accepts its synapses into
hidden neurons.

---

### Observation Utilisation Detection

**Source**: `src/analysis/detection/observation_utilisation.rs` (Issue #543)

**Purpose**: Builds on observation range analysis to detect underutilised
input neurons. Inputs with low effective range (most values clustered in a
tiny region) are not contributing meaningful information to the network.
Proposes a bias adjustment on each downstream target to compensate for the
sentinel-induced offset. The sentinel clusters come from the same rule as
sentinel gating, judged by the outputs' errors (Issue #2637).

**Detection criteria**:

1. **Low effective range**: The input neuron's non-sentinel values span a
   very narrow range relative to the theoretical range.
2. **Low utilisation score**: The ratio of effective range to total observed
   range is below a threshold.
3. **Input neurons only**: Only input neurons are analysed.

**Recommended actions**:

1. **Set bias**: For each downstream target of an underutilised input, set
   the target's absolute bias to its current bias minus (effective centre x
   synapse weight), where effective centre is the midpoint of the effective
   range. Negligible synapse weights and compensations are skipped, as are
   targets absent from the creature.

**Output**: Emitted as `coordinatedStructuralCandidates`, one per downstream
target, each carrying a single `setBias` operation.

---

### Input Sensitivity Detection

**Source**: `src/analysis/detection/input_sensitivity.rs` (Issue #435)

**Purpose**: Part of the "Brilliant but Brittle" initiative. Analyses how
sensitive predictions are to input changes. Detects two problems: dominant
inputs with excessive leverage over outputs, and threshold effects where
small input changes cause disproportionate output swings.

**Detection criteria — Dominant inputs**:

1. **High leverage**: A single input's weight-times-activation accounts for
   a large fraction of the output neuron's total input.
2. **Disproportionate influence**: The input's contribution variance is
   much larger than other inputs.

**Detection criteria — Threshold effects**:

1. **Discontinuous response**: Small input changes near a threshold cause
   large output changes (e.g., near a STEP function's boundary).
2. **High local gradient**: The effective gradient at the operating point is
   much larger than the average gradient.

**Recommended actions**:

1. **Reduce weight**: Dampen dominant inputs via `setWeight`.
2. **Add dampening neuron**: Insert an IDENTITY neuron in series between the
   input and the steep neuron. The input → dampening synapse keeps the existing
   weight, the dampening → steep synapse is 0.3 (`WEIGHT_REDUCTION_FACTOR`), and
   the direct input → steep synapse is removed. No candidate is emitted if that
   synapse is not in the creature.
3. **Adjust bias**: Shift the operating point away from thresholds.

**Output**: Emitted as `coordinatedStructuralCandidates` with `setWeight`,
`addNeuron`, `addSynapse`, `removeSynapse`, or `setBias` operations.
Threshold-effect conversion receives the
creature topology so its dampening UUID can retain the legacy spelling when
free or be salted around an existing UUID. The `setBias` and `setWeight`
actions are unchanged.

Dominant-input detection builds an output-connected source set alongside its
synapse lookup, so checking a hidden target does not rescan that neuron's
fan-out for each input. The discovery path checks the shared analysis deadline
and cancellation during topology construction and input processing.

---

### Sample-Weighted Discovery

**Source**: `src/analysis/recommendation/sample_weighted.rs` (Issue #423)

**Purpose**: Prioritises high-error samples during discovery analysis by
weighting each sample proportionally to its absolute error magnitude. This
ensures that difficult samples receive more attention during candidate
evaluation, rather than being averaged away by easy samples.

**Detection criteria**:

1. **Error-weighted analysis**: Samples with higher absolute error receive
   proportionally more weight in the analysis.
2. **Stratification**: Separates easy (low-error) from hard (high-error)
   samples to identify neurons that disproportionately affect hard samples.
3. **Minimum samples**: At least 20 samples for reliable stratification.

**Recommended actions**:

1. **Adjust bias**: Apply bias correction proportional to the weighted mean
   error (bias_adjustment = -weighted_mean_error × 0.1).

**Output**: Emitted as `coordinatedStructuralCandidates` with `setBias`
operations.

---

### Add Neurons

**Source**: `src/analysis/neuron/`

**Purpose**: Add a new hidden neuron by inserting it between a source and
target neuron.

**How it works**:

1. Rust analyses which (source → target) pairs would benefit from an
   intermediate computation.
2. Suggests a new hidden neuron with:
   - Incoming synapse from source neuron
   - Outgoing synapse to target neuron
   - Squash function (activation function) from a candidate set
   - Bias value to shift the activation

**Example success**:
```json
{
  "changeType": "add-neurons",
  "scoreDelta": 9.92e-7,
  "rustRequest": {
    "neuronCandidate": {
      "incomingWeight": 0.35,
      "outgoingWeight": 0.01,
      "bias": 1.2,
      "squash": "ABSOLUTE",
      "expectedCreatureScoreGain": 0.000010214326
    }
  }
}
```

**Output**: Emitted as `neuronCandidates` in the analysis result with
`addNeuron` operations.

---

### Add Synapses

**Source**: `src/analysis/synapse/` (Issue #413)

**Purpose**: Add a new synapse connection between existing neurons.

**How it works**:

1. Rust analyses which neuron pairs would benefit from a direct connection.
2. Suggests a weight for the new synapse based on correlation analysis.
3. Target neurons get signals from the source that can reduce their error.

**Issue #413 Fix**: Predictions were inverting for targets with saturating
activation functions (HARD_TANH, TANH, LOGISTIC, etc.). The synapse weight was
computed using a linear least-squares model but evaluated against a
saturation-aware model. When the target neuron operates near saturation, the
linear-model weight overshoots into the saturated region, causing inverted
predictions (expected +0.00016, actual −0.00015).

**Root cause**: Linear vs saturation model mismatch. The add-neuron path already
handled this by searching over multiple weight candidates, but the add-synapse
path used only the single linear-model weight.

**Fix**: For saturating target activations, the add-synapse path now searches
over multiple weight candidates (variations on the linear-model weight),
matching the approach used by add-neuron candidates. The candidate with the
best predicted improvement is selected.

**Weight search** (Issue #1019): once a target type has accumulated
`ADAPTIVE_PROPOSAL_MIN_HISTORY` outcomes, the live path samples
`ADAPTIVE_PROPOSAL_CANDIDATE_COUNT` = 12 weights from an adaptive proposal
distribution centred on the linear-model weight. The fixed 9-variant grid is
only the no-history **fallback**.

**Current status**: 🟡 Fixed (Issue #413) — awaiting production validation.
Target: 15–20% success rate (up from 10%).

**Output**: Emitted as `helpfulSynapses` in the analysis result with
`addSynapse` operations.

---

### Remove Low-Impact Neurons

> **Issue #2601**: the analysis path now also proposes a sole-op `RemoveNeuron`
> for a hidden neuron when the same pass predicts that removing all of its
> outgoing synapses lowers loss — the measured error term is added to the
> complexity saving by the net-gain rule, so a neuron that worsens loss is
> proposed while a useful high-error neuron is not.

**Source**: `src/analysis/neuron/`

**Purpose**: Remove neurons that contribute less than the cost of their
complexity.

**How it works**:

1. Rust computes each neuron's `activation_weighted_impact`.
2. The neuron is a candidate when its **boosted** complexity savings beat that
   impact by at least the noise floor. The criterion lives in one place —
   [docs/FOCUS_SELECTION.md § 4.1](FOCUS_SELECTION.md#41-removal-is-the-near-opposite-axis-to-focus-issue-1767)
   — and is not restated here. A sole-op `RemoveNeuron` must additionally clear
   the net-gain rule (`src/analysis/remove_neuron_net_gain.rs`, Issue #1812).
3. Removing these neurons reduces complexity without meaningful accuracy loss.

**Example success**:
```json
{
  "changeType": "remove-low-impact",
  "scoreDelta": 1.3e-7,
  "rustRequest": {
    "removalCandidate": {
      "impact": 1.1132797e-10,
      "reason": "Removal improves score: saves 1.20e-7 (boosted 1.5×) > impact 2.14e-11 (net +1.20e-7), 2 synapses, costOfGrowth=1.00e-7"
    }
  }
}
```

**Output**: Emitted as `removalCandidates` in the analysis result with
`removeNeuron` operations.

---

### Remove Harmful Synapse

**Source**: `src/analysis/synapse/`

**Purpose**: Remove existing synapses that are actively increasing creature
error.

**How it works**:

1. For each existing synapse targeting a focus neuron, Rust builds the
   source activation / target error sample pairs from the recorded data.
2. The removal is scored by the shared loss-aware scorer
   (`compute_synapse_removal_gain`, Issue #2597): the owner
   `compute_synapse_improvement_and_count` called with the synapse weight
   negated, so the predicted gain is a loss reduction in the same units and
   sign as helpful-synapse additions.
3. A synapse is proposed for removal only when the predicted reduction is
   positive. `expected_creature_error_reduction`, `improved_count`,
   `total_count` and `improvement_magnitude_ratio` all come from the owner's
   result.
4. Near-zero gains are dropped by the existing
   `apply_min_expected_gain_floor_for_synapses` floor — no separate
   threshold or environment variable.

**Detection criteria**:

1. **Positive predicted loss reduction**: removing the synapse lowers the
   squared residual sum over the recorded samples (under the `target −
   output` residual contract of `docs/COST_FUNCTION_NOTES.md`).
2. **Minimum samples**: At least one sample must exist for evaluation.

**Issue #416 Fix**: Previously, all existing synapses were returned in
`harmful_synapses` regardless of whether they were actually harmful. This
resulted in candidates with negative `expected_creature_score_gain` being
included, which NEAT-AI correctly filtered out on its side. The fix adds a
threshold check (`neuron_error_improvement > 0.0`) to only include truly
harmful synapses.

**Issue #2597**: The decision previously used the GPU shader sign vote
(`(harmful_count − helpful_count) / total_count > 0`). The #2596 study
measured that vote against the #2595 ablation reference: it disagreed with
the real loss change on every fixture (it read the residual with the sign
inverted from the recorded `target − output` contract). The vote is gone
from the decision path; the scorer agrees with the ablation reference on
9 of 10 fixtures, with the one disagreement being a gain below f32 record
precision (see `docs/analysis/removal-ablation-ranking-2593.md`). Removal
candidates no longer receive the add-synapse failure-cache correction: a
failed addition is not evidence that a removal will fail.

**Issue #2598**: The sign-vote shader, its pipelines, the queue request and
their stats plumbing were deleted entirely — the removal decision is pure
CPU scoring, and no documentation describes the shader as live.

**Current status**: 🟢 Active (Issue #416 fixed, Issues #2597/#2598 applied)

**Output**: Emitted as `harmfulSynapses` in the analysis result with
`removeSynapse` operations.

---

### Remove Neuron (High Error)

**Source**: `src/focus/` (previously active, now disabled)

**Purpose**: Remove neurons with extremely high error magnitude (harmful
neurons).

**How it worked**:

1. Rust identified neurons with raw_error ≥ 10× max_output_error.
2. These neurons were presumed to be destabilising the network.
3. Removing them was predicted to improve the overall score.

**Current status**: ⛔ **Disabled** (Issue #414)

Production data showed a 0% success rate (0 successes from 2 attempts). The
fundamental assumption was flawed:

**Root cause: High error ≠ harmful neuron**

A neuron with high recorded error is often:
1. **Handling difficult samples**: It's the only computation path for hard cases
2. **Receiving bad inputs**: The error is a symptom, not a cause
3. **Fighting incorrect biases**: It's compensating for problems elsewhere

Removing such neurons typically makes performance **worse** because:
- Difficult samples lose their only computation path
- The network loses the only neuron attempting to handle a specific pattern

Error magnitude measures how **wrong** the neuron's output is, not how
**harmful** the neuron is to the network's overall score. This is why predicted
improvements (based on error magnitude) did not match actual outcomes.

**Resolution**: This discovery type has been disabled. The legitimate
"remove-low-impact" discovery (based on activation_weighted_impact < costOfGrowth)
remains active with a 17.6% success rate.

**Output**: No longer emitted (disabled).

---

### Combo Successful

**Purpose**: Apply multiple individually-successful changes together for
compounding gains.

**How it works**:

1. Multiple candidates that passed individual ablation tests are combined.
2. The combined mutation is applied and re-scored.
3. If synergistic, the combo should improve score more than individual changes.

**Issue #415 Fix**: Interference detection was added to filter out incompatible
candidate pairs before they're proposed as coordinated candidates. The following
interference patterns are now detected and filtered:

1. **Conflicting Weights**: Two candidates targeting the same synapse with
   opposite sign weights (cancelling each other out).

2. **Saturation Risk**: Combined contributions that would push a target neuron
   into activation saturation, making the combined effect sub-additive.

3. **Redundant Contribution**: Two candidates with highly correlated activation
   patterns (≥90% correlation). These are redundant — adding both is no better
   than adding one with adjusted weight.

**Interference Detection Algorithm**:
- For each pair of candidate sources, compute Pearson correlation of activations
- If correlation ≥ 0.9, mark as redundant and filter out
- For saturating activation functions, check if combined contribution exceeds
  the saturation threshold (1.5×)
- Filter conflicting weight candidates (same source, opposite signs)

**Current status**: 🟡 Fixed — Interference filtering now prevents incompatible
combinations. The combo-successful discovery should only propose pairs that have
a reasonable chance of success (complementary activation patterns, no redundancy,
no saturation risk).

**Note**: The fix is in the Rust library's epistatic detection module. NEAT-AI
(TypeScript) may still need to be updated to take advantage of the improved
candidate filtering.

---

### Fan-in Candidates

**Source**: `src/analysis/recommendation/fan_in.rs` (Issue #908)

Generates "fan-in" candidates where multiple inputs converge to a single hidden
neuron. When correlated input pairs are detected — i.e. inputs whose activations
jointly predict a target's error — a fan-in candidate is emitted.

```text
input-A --+
          +--> [hidden (non-linear)] --> target
input-B --+
```

**Detection method**:

1. **Identify target neurons** (output, hidden) with error records.
2. **Find correlated inputs**: For each target, find input neurons whose activation
   correlates with the target error.
3. **Check complementarity**: For each pair of correlated inputs, check whether they
   have complementary activation patterns (low mutual correlation) — this indicates
   an interaction effect.
4. **Fit the neuron**: Least-squares regression on the target error sets the
   direction of the input weights. Their size and the output weight then come
   from fitting the TANH neuron itself, and the predicted gain is the squared
   error that neuron removes, so it matches what the candidate delivers
   (Issue #2636).
5. **Emit candidate**: `coordinatedStructural` with `addNeuron` (non-linear
   hidden), two `addSynapse` (inputs → hidden), and one `addSynapse`
   (hidden → target).

**Activation preference**: Non-linear activations (TANH, GELU) are preferred because
IDENTITY would reduce the fan-in to a linear combination, missing interaction effects.

#### Evidence Fusion

**Source**: `src/analysis/experiments/evidence_fusion.rs` (Issue #2631)

**Purpose**: Tests whether adding up two bounded inputs as evidence makes a
better fan-in than a TANH of their weighted sum. Pair selection, target errors
and correlation screening are the fan-in detector's own, and each detected pair
still becomes at most one candidate.

**The two arms**:

| Mode | Candidate for a detected pair |
|------|-------------------------------|
| `fan-in` (control) | The TANH candidate above, unchanged. |
| `evidence-fusion` | An approximate evidence-fusion neuron where it beats every TANH form on rows it was not fitted to, by the detector's own 1.05 ratio plus the cost of its extra neurons and synapses. Otherwise the control's candidate. |

**The formula**: `y = tanh(b + w_a * atanh(x_a) + w_b * atanh(x_b))`, with each
`x` clamped to `1e-6` inside `(-1, 1)`. Read a signed input as `x = 2p - 1` for a
probability `p`, and `atanh(x)` is half the log-odds of `p`. Log-odds of
independent sources add up, so:

- It is Bayes' rule only when every source is calibrated, the sources are
  independent given the answer, the weights are 1, and `b` is
  `(1 - sources) * atanh(prior)`, with the prior on the same signed scale.
- Recorded activations are not calibrated probabilities, and the weights here are
  fitted to the target's error. The candidate is a heuristic with that shape,
  not a posterior.
- Two copies of one source count the same evidence twice and make the unit-weight
  formula overconfident. Pairs whose evidence correlates above the redundancy
  threshold therefore keep the control's candidate. That screen measures overall
  correlation, which good sources of the same answer also have, so it errs
  towards the control.
- When `x = tanh(u)`, `atanh` only recovers `u`, and the formula is a TANH fan-in
  on `u`. It adds nothing that a fan-in on the linear inputs would not.

**What is returned**: no engine has an `atanh` activation, so the exact formula
stays inside the experiment. The candidate approximates it with activations that
NEAT-AI already has: `atanh(x) ~ c1 * x + c3 * x^3`, as one `Cube` neuron per
input and one `TANH` neuron. The comparison runs those operations, not the
formula. A candidate is rejected when its activation is more than 0.05 from the
exact one on any row, or a weight is larger than discovery allows. A pair that
only the exact formula improves is recorded as `exactOnly`.

**Settings**: `NEAT_AI_DISCOVERY_FAN_IN_MODE`,
`NEAT_AI_DISCOVERY_FAN_IN_EVIDENCE_SCALE` and
`NEAT_AI_DISCOVERY_FAN_IN_REDUNDANCY`, all in
[CONFIGURATION.md](CONFIGURATION.md). A setting left unset is drawn once per
analysis from `randomSeed`, or from a seed that is drawn and recorded, on a
random stream of its own.

**Two inputs are required**: a creature with fewer keeps the control, and the run
records the constraint `tooFewInputs`.

**Run record**: `experiments.evidenceFusion` in the response holds the run ID,
seed, settings and their source, inputs, budget and status. For every detected
pair it holds the outcome, the row counts, the measured redundancy, the
approximation error and the held-out share of error removed by the current
candidate, a TANH fitted the same way, the exact formula and the returned form.
`enabled`, `contributed` (a fused candidate was returned) and verified wins are
kept apart as in [Module-History Ranking](#module-history-ranking), and
`join_outcomes` matches verdicts the same way. Returned fan-in candidates carry
the run ID, candidate ID, settings and whether they are fused after ` | ` at the
end of their comment, unless the control was chosen explicitly.

**Synthetic result**: `cargo bench --bench issue_2631_evidence_fusion` compares
the arms over 300 paired runs per scenario, each with one candidate and one
verification on 2,000 fresh rows. Gain is the share of the fresh squared error
removed, and gain per hour charges one second per verification:

| Scenario | Control gain | Fused at 0.5 / 0.75 / 0.9 | Gain at 0.5 / 0.75 / 0.9 | Gain per hour, control and 0.9 |
|------|------|------|------|------|
| Rare certainty | 85.5% | 0 / 271 / 300 of 300 | 85.5% / 90.6% / 94.1% | 3,076 and 3,386 |
| Even evidence | 95.1% | 0 / 0 / 0 | 95.1% / 95.1% / 95.1% | 3,422 and 3,421 |
| Plain weighted sum (negative control) | 98.5% | 0 / 0 / 0 | 98.5% / 98.5% / 98.5% | 3,547 and 3,545 |
| Repeated source | 62.8% | 2 / 295 / 290 | 62.8% / 69.4% / 74.4% | 2,261 and 2,678 |
| Noise (negative control) | none found | 0 / 0 / 0 | none found | 0 and 0 |

The held-out shares at scale 0.9 compare the forms on the same rows:

| Scenario | Current candidate | Fitted TANH | Exact formula | Returned form |
|------|------|------|------|------|
| Rare certainty | 85.4% | 85.1% | 94.3% | 94.0% |
| Even evidence | 95.1% | 95.0% | 97.7% | 97.3% |
| Plain weighted sum | 98.6% | 98.5% | 96.9% | 96.9% |
| Repeated source | 62.5% | 61.8% | 75.2% | 74.2% |

What it shows, on synthetic data only:

- The control and the fitted TANH now agree. Until Issue #2636 the control
  applied about a tenth of the correction it was fitted for and removed 12% to
  17% of the error, which made fusion look far better than it is.
- Evidence fusion itself adds 9 to 12 points where inputs are mostly unsure and
  now and then nearly certain. With evenly spread evidence it adds 2, too little
  to replace a TANH, and it loses on a plain weighted sum. Neither negative
  control produced a fused candidate.
- The approximation costs at most one point against the exact formula. In
  "rare certainty" at scale 0.75, one of 300 runs gained from the exact formula
  alone. That is no case for a new activation.
- For a repeated source the fitted weights averaged two noisy copies and did not
  overcount them, so fusing helped. The strictest threshold, 0.3, rejects all 300
  of those pairs, and here that caution costs the whole gain.
- Every run with a detected pair won in every arm, so wins do not separate the
  arms. Every noise run was a zero-win run. Converting a pair takes about 0.35 ms
  against 4 µs for the control.

Production value is unknown until verified outcomes are joined to real runs.

---

### Cross-Detection Synthesis

**Source**: `src/analysis/detection/cross_detection_synthesis.rs` (Issue #963)

When multiple detection modules independently flag the same neuron, this module
synthesises combined remediation candidates that address multiple issues
simultaneously rather than generating independent single-issue candidates.

**Synthesis rules** — compatible operation combinations:

| Combination | Example Triggers |
|-------------|-----------------|
| `changeSquash` + `setBias` | Saturation + restricted range |
| `changeSquash` + `setWeight` | Saturation + weight magnitude |
| `removeNeuron` + `removeSynapse` | Dead neuron + dormant synapse |
| `setBias` + `setWeight` | Bias perturbation + weight issue |

**Incompatible combinations** (not synthesised):
- `removeNeuron` + any modification (`changeSquash`, `setBias`, `setWeight`) —
  cannot modify a neuron that is being removed.

**Integration**: Called from `orchestration::analyze_all` after discovery modules
run and before ensemble scoring. Synthesised candidates are added alongside (not
replacing) the individual candidates from each module.

---

### Batch-Successful Grouping

**Source**: `src/analysis/recommendation/batch_successful/` (Issue #965)

Groups multiple individually high-confidence candidates into combined operations
for batch application. Unlike epistatic pair detection (which finds synergistic
pairs that individually fail), this module batches proven winners for combined
testing.

**Current status**: ⛔ **Disabled by default** (Issue #1059). The module
recorded zero production successes, so dispatch is gated on
`batch_successful_enabled()` and the module is skipped unless
`NEAT_AI_DISCOVERY_BATCH_SUCCESSFUL=1` is set. See
[docs/CONFIGURATION.md](CONFIGURATION.md) for the environment variable. The
detection strategy below describes the module as it behaves once re-enabled for
experimentation.

**Detection strategy**:

1. **Evaluate individual candidates**: Source → target pairs from recorded data.
   The synapse weight comes from the canonical
   `calculate_optimal_outgoing_weight` (Issue #2043), so the same validity
   checks apply here as everywhere else: an `EPSILON` activation-energy floor,
   rejection of non-finite or below-epsilon weights, and the
   `MAX_OUTGOING_WEIGHT` clamp.
2. **Identify high-confidence candidates**: Candidates with high predicted
   improvement (individually successful), measured against the emitted
   (clamped) weight.
3. **Check for conflicts**: No duplicate source → target pairs allowed.
4. **Group non-conflicting candidates**: Batches of 2–4 operations.
5. **Apply discount**: `COORDINATED_OPERATION_DISCOUNT^(N-1)` via the merge pipeline.

**Rationale**: If adding synapse A improves the score and adding synapse B improves
the score, adding both A and B together may produce an even better result.

**Output**: Emitted as `coordinatedStructuralCandidates` with multiple `addSynapse`
operations grouped together.

---

### Module-History Ranking

**Source**: `src/analysis/experiments/module_ranking.rs` (Issue #2630)

**Purpose**: Tests whether Thompson sampling over each module's record finds
better candidates than ranking by the posterior mean. A module with little
history has a wide posterior, so its samples sometimes rank it above a module
with a known, middling record.

**The two arms**:

| Mode | Ranking weight |
|------|----------------|
| `mean` (control) | The current ranking. Limits keep candidates by predicted gain, or in arrival order in a deadline run. Module history enters only afterwards, as a boost on the final order. |
| `thompson` | `(1 - mixing) * current weight + mixing * clamp(2 * sample, 0.5, 2)`, applied where the limit is enforced and in the final order. |

Each module gets one sample per run, from the same Beta posterior that
`ModuleStats::success_rate` averages. In the final order the sample replaces
its share of the boost rather than multiplying it again, so `mixing = 0` is
exactly the control.

**What stays the same**: the number of candidates returned, the split between
candidate kinds, module budgets, per-target caps, gain floors, the diversity
rerank and every reported gain. The first cut, inside the synapse pass, sees
only that pass's own candidates and is left alone. The quality-based early stop
(Issue #1074) can trigger at a different module, because it reads the pool that
the earlier cuts left.

**Which module a candidate belongs to**: the module that dispatch ran to propose
it. The module boost and the ensemble weighting use the same record
(Issue #2633). A candidate that no module proposed, such as a cross-detection
synthesis, goes by the name its comment starts with.

**Settings**: `NEAT_AI_DISCOVERY_MODULE_RANKING` and
`NEAT_AI_DISCOVERY_MODULE_RANKING_MIXING`, both in
[CONFIGURATION.md](CONFIGURATION.md). A setting left unset is drawn once per
analysis from `randomSeed`, or from a seed that is drawn and recorded. The draw
has its own random stream, so it changes nothing else that uses the seed.

**History is required**: samples come from `moduleOutcomeTracker`. With no
verified attempts in it, the run keeps the current ranking and records the
constraint `noUsableHistory`. A caller that does not send the tracker therefore
sees no change.

**Run record**: `experiments.moduleRanking` in the response holds the run ID,
seed, settings and their source (`explicit`, `drawn` or `constrained`), inputs,
budget, status, every module's posterior and sample, each cut with the
candidates that entered and were displaced, and the returned shortlist beside
its control rank. Three claims are kept apart:

- `enabled`: samples took part in the ranking.
- `contributed`: the shortlist holds a candidate the control would have cut
  from the same pool.
- A verified win: only known downstream. `join_outcomes` matches verdicts to a
  run by run ID and candidate ID. A candidate with no verdict counts as
  unknown, never as a win or a loss.

Returned candidates carry the run ID, candidate ID, mode and mixing after ` | `
at the end of their comment. The note is left off when the control was chosen
explicitly or there is no history.

**Synthetic result**: `cargo bench --bench issue_2630_module_ranking` replays
60 pairs of 40 runs with known verdicts. Every arm gets the same starting
history, candidates, verdicts, seeds and 16 evaluations per run. Figures are
verified gain per hour against the control, with a 95% interval, charging one
second per evaluation:

| Arm | Modules differ, limit by gain | Modules differ, in arrival order | Modules equal, limit by gain | Modules equal, in arrival order |
|-----|------|------|------|------|
| `thompson` 0.25 | +5.2% ± 0.8% | +42.6% ± 3.9% | -0.1% ± 0.5% | +15.4% ± 3.0% |
| `thompson` 0.5 | +10.4% ± 1.1% | +66.7% ± 5.0% | -0.3% ± 0.7% | +14.3% ± 3.1% |
| `thompson` 1 | +19.7% ± 2.0% | +94.9% ± 5.7% | -2.0% ± 1.0% | +10.4% ± 4.2% |
| Posterior mean at the cuts (ablation) | +22.1% ± 1.8% | +91.7% ± 9.1% | -0.8% ± 0.7% | +5.2% ± 2.3% |

What it shows, on synthetic data only:

- Nearly all of the gain comes from letting history reach the cuts. The
  ablation does that with no sampling and matches full sampling, so this
  replay is **no evidence that sampling itself helps**.
- "Modules equal" is the negative control. With the limit by gain nothing
  improves, and full sampling costs 2%. In arrival order the gain per candidate
  rises without any more verified wins: the control fills the limit from the
  first modules to arrive, and any reweighting spreads it over the best
  candidates of more modules.
- In arrival order, modules that began with no history supply none of the
  control's gain and 24% to 41% of the treatment's. With the limit by gain
  their share does not move.
- Ranking costs about 0.2 ms per run against 0.07 ms for the control.

No model is trained, so there is no held-out score. Production value is
unknown until verified outcomes are joined to real runs.

---

## 🧬 Coordinated Structural Candidates

Most discovery types emit their candidates as `coordinatedStructuralCandidates`,
which group dependent edits into a single atomic candidate. NEAT-AI evaluates
the entire group in one ablation test.

**Operation vocabulary** (as of 1 Feb 2026):

| Operation | Parameters | Description |
|-----------|-----------|-------------|
| `removeSynapse` | `fromNeuronUuid`, `toNeuronUuid` | Remove a connection |
| `addSynapse` | `fromNeuronUuid`, `toNeuronUuid`, `weight` | Add a connection |
| `addNeuron` | `neuronUuid`, `neuronType`, `squash`, `bias`, `insertBeforeNeuronUuid?` | Add a hidden neuron |
| `removeNeuron` | `neuronUuid` | Remove a neuron |
| `changeSquash` | `neuronUuid`, `squash` | Change activation function |
| `setBias` | `neuronUuid`, `bias` | Adjust bias |
| `setWeight` | `fromNeuronUuid`, `toNeuronUuid`, `weight` | Adjust weight |

All 7 operation types are implemented in NEAT-AI's
`ApplyCoordinatedStructuralCandidate.ts` (verified Issue #337).

**Example** (redundant path pruning):
```json
{
  "coordinatedStructuralCandidates": [
    {
      "expectedCreatureScoreGain": 0.001,
      "comment": "Redundant path pruning: activation correlation 0.99",
      "operations": [
        { "type": "removeSynapse", "fromNeuronUuid": "input-1", "toNeuronUuid": "output-0" },
        { "type": "setWeight", "fromNeuronUuid": "input-0", "toNeuronUuid": "output-0", "weight": 0.8 }
      ]
    }
  ]
}
```

**Forward-only note**: For forward-only creatures,
`addNeuron.insertBeforeNeuronUuid` is used to place the neuron in the
`neurons[]` array before the target neuron so subsequent
`addSynapse(newNeuron → target)` respects the forward-only ordering constraint.

---

## 📊 Production Success Rates

| Discovery Type | Successes | Failures | Success Rate | Status |
|----------------|-----------|----------|--------------|--------|
| **add-neurons** | 556 | 8,944 | 5.9% | 🟢 Active |
| **add-synapses** | 1 | 9 | 10.0% | 🟡 Fixed (#413) |
| **coordinated-structural** | — | — | — | 🟢 Active |
| **change-squash** | 2 | 9 | 18.2% | 🟡 Fixed (#417) |
| **remove-low-impact** | 65 | 304 | 17.6% | 🟢 Active |
| **remove-harmful-synapse** | — | — | — | 🟢 Active (#416) — **no production rate has been measured yet**; the synthetic confirmed-win rate is pinned at 5/5 by #2602 |
| **remove-neuron (high error)** | 0 | 2 | 0.0% | ⛔ Disabled (#414) |
| **dead-neuron-removal** | — | — | — | 🟢 Active |
| **redundant-path-pruning** | — | — | — | 🟢 Active |
| **combo-successful** | 0 | 8 | 0.0% | 🟡 Fixed (#415) |

**Total**: 624 successes / 9,276 failures (6.3% overall success rate)

---

## 🔬 Analysis and Recommendations

### ✅ What is Working

1. **add-neurons** (5.9% success rate, 556 successes) — Our primary source of
   successful discoveries. The gentle nudge variants with tight outgoing weights
   perform well.

2. **remove-low-impact** (17.6% success rate, 65 successes) — Reliable way to
   reduce complexity. Impact-weighted predictions are reasonably accurate.

3. **change-squash** (18.2% success rate when suggested) — High success rate
   but previously very rarely suggested. Issue #417 addressed this by lowering
   detection thresholds and integrating proactive activation recommendations.

### 🔍 What Needs Investigation

1. *(None currently — previous items addressed by Issues #413–#417.)*

### ❌ What is Not Working

1. **remove-neuron (high error)** — ⛔ **DISABLED (Issue #414)**. High error
   neurons are often handling difficult samples, not causing harm. Error
   magnitude does not translate to score impact.

### 🔧 What Was Fixed

1. **combo-successful** — 🟡 **FIXED (Issue #415)**. Interference detection was
   added to filter out incompatible candidate pairs before proposing them as
   coordinated candidates. The fix detects three interference patterns:
   - Conflicting weights (opposite sign weights on same synapse)
   - Saturation risk (combined contributions exceeding activation bounds)
   - Redundant contribution (≥90% activation correlation)

2. **add-synapses** — 🟡 **FIXED (Issue #413)**. Predictions were inverting for
   targets with saturating activations. The weight was computed using a linear
   model but evaluated against a saturation-aware model, causing overshoot into
   the saturated region. The fix searches over multiple weight candidates for
   saturating targets, matching the approach already used by add-neuron
   candidates.

3. **remove-harmful-synapse** — 🟢 **FIXED (Issue #416)**. The harmful synapse
   detection was including ALL existing synapses without filtering, resulting
   in candidates with negative `expected_creature_score_gain`. NEAT-AI correctly
   filtered these out, but no candidates with positive expected gain were being
   generated because truly harmful synapses are relatively rare.

   **Root cause**: Missing threshold check in `src/analysis/synapse/`.
   The code was creating candidates for every synapse without checking if
   `neuron_error_improvement > 0.0`.

   **Fix**: Added a threshold check to only include candidates where removing
   the synapse would actually improve the score (positive expected gain).

4. **change-squash** — 🟡 **FIXED (Issue #417)**. The change-squash discovery
   type had an 18.2% success rate (highest among active types) but very low
   volume — only 11 total samples across all experiments.

   **Root cause**: Detection thresholds were too conservative. Saturation
   threshold (TANH) was 0.95, oscillation sign-change threshold was 0.30,
   and the proactive activation recommendation engine was not integrated.

   **Fix**: Three changes to increase candidate volume:
   - Lowered saturation thresholds (TANH: 0.95→0.85, LOGISTIC: 0.95/0.05→0.90/0.10,
     HARD_TANH: 0.99→0.95) to catch neurons approaching saturation
   - Lowered oscillation thresholds (sign change fraction: 0.30→0.15,
     minority sign fraction: 0.20→0.10) to catch milder oscillation
   - Integrated proactive activation recommendation engine (Issue #431) into
     the analysis pipeline to recommend activation changes based on input
     distribution analysis before problems occur

### 🎯 Recommended Actions

| Priority | Action | Rationale |
|----------|--------|-----------|
| Done | Verify coordinated-structural implementation (Issue #337) | NEAT-AI implements all 7 operation types |
| Done | Disable remove-neuron (high error) (Issue #414) | 0% success rate; fundamental assumption flawed |
| Done | Add interference detection (Issue #415) | Filter incompatible pairs before combo-successful |
| Done | Fix harmful synapse threshold filtering (Issue #416) | Candidates with non-positive expected gain were included |
| Done | Fix add-synapses prediction inversion (Issue #413) | Saturation-aware weight search for bounded targets |
| Done | Increase change-squash suggestion rate (Issue #417) | Lowered thresholds, integrated proactive recommendations |
| Low | Optimise add-neurons variants | Already working, but room for improvement |

---

## 📚 Related Documentation

- [Prior Art](PRIOR_ART.md) — The bibliography behind the `Prior art` column,
  and the framings for the pipeline and the impact model
- [Impact Calculation](IMPACT_CALCULATION.md) — How neuron impact is computed
- [Analysis Deep Dive](ANALYSIS_DEEP_DIVE.md) — Detailed analysis workflow and
  detection algorithms
- [README](../README.md) — Main project documentation
