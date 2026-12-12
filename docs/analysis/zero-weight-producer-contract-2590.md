# Zero-weight producer contract — the #2590 audit and gate

> **Point-in-time study, as at 2026-12-11.**

**Issue**: #2590 — reject redundant zero-weight proposals before expensive
discovery evaluation. **Core contract**: NEAT-AI-core#908 (compaction must
never create zero-weight synapses), built on #894 (fixed-point compaction)
and #893 (role-aware exact zero pruning) — see the core PRs #934/#935.

## The contract

A zero delta to a live weight is not an added edge. Discovery never proposes
an `AddSynapse` at exactly `±0.0` or a `SetWeight` to exactly `0.0`, because
core never manufactures zero-weight synapses: the proposal would either be
rejected by the consumer or introduce a redundant edge the canonical
compaction must then clean up.

## Audit findings (this repository)

| Site | Finding |
|---|---|
| `analysis/synapse/` helpful path | `calculate_optimal_outgoing_weight`'s weight search rejects `|w| ≤ EPSILON`, so exact zero never reaches a candidate (Issue #2043 owns the formula) |
| `analysis/synapse/` existing-weight updates | `clamp_weight_update_delta` refuses a degenerate (zero) delta — a zero-delta `SetWeight` is dropped before emission |
| `analysis/remove_neuron_bias_fold.rs` | The local fold deletes neurons and folds biases; it never manufactures an edge. The `−0.0` in its test fixture is an input edge the fold correctly leaves alone |
| `analysis/remove_neuron_compensation.rs` | `delta_weight: 0.0` is a redistribution *analysis* result ("nothing to redistribute"), not a graph edge |
| `analysis/detection/skip_connection.rs` | Computed weight `0.01 × min(1, mean_error)` cancels to exactly zero when the mean error is zero — **guarded** (the proposal is skipped) |
| `analysis/recommendation/batch_successful` | Least-squares weight can cancel to zero when `Σ(e·a) = 0`; the improvement gate rejects it, and the batch gate below is the belt-and-braces |
| GPU shader paths | The harmful sign-vote shader is unreferenced after #2597 (deleted in #2598); no shader manufactures weights |

## The gate

`candidate_aggregation::reject_zero_weight_proposals` runs **once per
completed structural edit batch**, at the two aggregation points in
`discovery_dispatch.rs` — before the per-target cap, the gain floor and
promotion. It drops exact-zero `AddSynapse`/`SetWeight` operations from
multi-op groups (a group left empty goes too), records the drops under
`REJECTION_ZERO_WEIGHT_PROPOSAL`, and is idempotent. Meaningful small
nonzero weights pass untouched; only exact zeros go.

The canonical compaction of the resulting structure stays on the consumer
side with the core contract — Discovery proposes, core compacts, and no
local epsilon or competing graph rewrite exists here.

## Tests

`candidate_aggregation.rs` unit tests cover signed zero (`+0.0`/`−0.0`),
a sub-epsilon nonzero weight surviving, multi-op stripping, emptied groups
and idempotence. The core side carries the cancellation, underflow,
orphan-cascade and no-manufacture suites (`compact_no_zero_manufacture.rs`).

## Dependency

This work pins `neat-compact-f32` to the core branch
`issue-908-no-zero-weight-manufacture`; the pin moves to the release tag the
family cuts after core PRs #934/#895-series merge.
