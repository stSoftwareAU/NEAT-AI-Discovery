# Compaction convergence audit — Discovery against the shared core API (Issue #2586)

Migration step 4F of the family compaction tracker
([NEAT-AI-core#775](https://github.com/stSoftwareAU/NEAT-AI-core/issues/775)).
It audits Discovery's Rust discovery, removal and repair paths for compaction
that duplicates the canonical `compact_creature` API, which
[NEAT-AI-core#779](https://github.com/stSoftwareAU/NEAT-AI-core/issues/779)
published in core release `v0.27.1`.

> **Point-in-time study, as at 2026-12-07 — updated by the follow-up below.**
> The original audit on 2026-12-01 compared Discovery at
> commit `08f1f51357e10134e3da0e61d1f56354260429ee` against NEAT-AI-core tag
> `v0.27.1` (commit `4598b3fe2a734fe0b91860f9ae8a0af2a7caf0a9`). Original verdict: no
> path converged onto a core primitive without new compaction behaviour, so no
> code changed in that audit.

## Current convergence (2026-12-07)

[Core #924](https://github.com/stSoftwareAU/NEAT-AI-core/pull/924) extracted
both existing mutations without changing their rules. [Core #926](https://github.com/stSoftwareAU/NEAT-AI-core/pull/926)
isolates that implementation in the dependency-free `neat-compact-f32` workspace
crate. The Discovery cutover uses published core tag `v0.31.10` (recorded in `Cargo.toml`)
and deletes the former mutation bodies. Public Discovery signatures remain;
proposal selection, recorded statistics and acceptance gates remain local.

The exact legacy contract includes ordered per-row f32 bias writes, f32 products
and additions, one-level branch deletion, and the first endpoint-matching edge
merge regardless of role. Existing metadata and vector order remain unchanged.
These are extracted existing operations, not new compaction rules.

The package boundary is necessary for parsing parity. A direct `neat-core`
dependency would unify its mandatory `serde_json/float_roundtrip` feature into
Discovery: `1.0000000596046448` then parses to f32 bits `0x3f800001`, whereas
Discovery's established f64-to-f32 path yields `0x3f800000`. The lightweight
crate has no JSON dependency; narrow record traits mutate Discovery's own DTOs.
Core's existing public wrapper API and exact f64 parsing remain intact.

Five original-implementation characterisation fixtures pin the rewrite contract.
Discovery's `shared_rewrites_preserve_existing_neuron_json_midpoint_rounding`
regression pins its actual `NeuronJson` parsing. Core additionally tests an
isolated consumer and its dependency graph, so workspace feature unification
cannot hide a regression. External callers of the public Discovery helpers are
unknown; finding only test callers inside this repository does not make their
signatures or behaviour disposable.

## Original verdict (2026-12-01)

**None found.** Discovery rewrites a creature in two places, and neither has a
core primitive it can call while its behaviour stays the same. Discovery declares
no NEAT-AI-core dependency (`Cargo.toml` and `fuzz/Cargo.toml` have none), so
there is no released pin to update. The issue forbids adding a compaction rule,
so neither path was moved.

```mermaid
flowchart TD
    S["src/ scan: every site that mutates a CreatureJson"] --> A["remove_neuron_bias_fold.rs<br/>fold_and_remove_constant_neuron"]
    S --> B["dominated_branch_collapse.rs<br/>collapse_dominated_branch"]
    S --> C["candidate emitters<br/>(merge, redundant path, remove-neuron)"]
    A --> X["core remove_neuron_by_bias_fold<br/>reconnects, cascades, refuses aggregates"]
    B --> Y["core cleanup splices IDENTITY relays only<br/>no MAX/MIN dominance rule"]
    C --> Z["emit operations for NEAT-AI to apply<br/>no rewrite in Discovery"]
    X --> V["no behaviour-preserving convergence"]
    Y --> V
    Z --> V
```

## Method

- Searched `src/` for every function that takes `&mut CreatureJson` or edits
  `creature.neurons` / `creature.synapses` (`retain`, `push`, a `bias` or
  `weight` assignment).
- For each hit, traced its callers to see whether a production or FFI path
  reaches it.
- Compared each rewrite with the core primitive that covers the same rule in
  `neat-core/src/compact_creature.rs` (the `Safe`, `Aggressive`, `PostPrune`
  and `TraceDependent` modes), `neat-core/src/compact_remove_neuron.rs` and
  `neat-core/src/prune_cleanup.rs` at `v0.27.1`.

## Findings

| Discovery path | What it rewrites | Callers | Nearest core primitive | Why it does not converge |
| --- | --- | --- | --- | --- |
| `remove_neuron_bias_fold.rs::fold_and_remove_constant_neuron` (Issue #1623) | Folds `weight × mean activation` into each target's bias, then deletes the neuron and every synapse touching it, behind the evaluate-before-accept residual gate | Known in-repo callers are unit and integration tests; the public export may have external callers; no FFI entry point found | `compact_remove_neuron.rs::remove_neuron_by_bias_fold` (the `TraceDependent` rewrite) | Core adds a zero-weight reconnect from a randomly drawn input to any target left with fewer than two inbound synapses. It also cascades the removal to feeders left with no outward synapse, refuses `IF`/`MINIMUM`/`MAXIMUM`/`MEAN`/`HYPOT`/`HYPOTv2` targets, and needs a width-valid `CreatureExport`. Calling it would change Discovery's output, which the issue forbids |
| `dominated_branch_collapse.rs::collapse_dominated_branch` (Issue #1711) | Removes analytically dominated MAX/MIN branches. When a single survivor remains, it folds the aggregate to a pass-through (`w_in × w_out`, plus the aggregate bias into each target) | Known in-repo callers are unit and integration tests; the public export may have external callers; no FFI entry point found | `prune_cleanup.rs::cleanup_creature` (relay splice, dead-structure removal) | Core has no dominance rule. Its splice covers `IDENTITY` relays only, not a single-input `MAXIMUM`/`MINIMUM`, and its dead-structure pass cascades further than Discovery's one-level `remove_branch`. Converging would need a new core rule, which the issue forbids |
| `merge_redundant_neuron.rs::redundant_pairs_to_coordinated_candidates`, `detection/redundant_path.rs`, the remove-neuron candidate builders | Nothing: they emit candidate operations | Production discovery pipeline | none — NEAT-AI applies the candidate through its own evaluate-before-accept gate | Strategy and data collection, which stays local by the issue's own terms |

`utils/variant_generation.rs` clamps fields of a candidate copy and never
touches a creature, so it is out of scope.

## What stays local

Choosing which neuron or branch to fold, the recorded-activation statistics,
and both evaluate-before-accept gates are Discovery's strategy and data
collection. The issue keeps them local whatever the outcome.

## Re-audit trigger

Re-run this audit when either holds:

- core gains a primitive that reproduces either rewrite above exactly; or
- a Discovery production or FFI path starts calling either rewrite. A
  public helper needs compatibility regardless of its in-repo caller count.
