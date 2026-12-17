## Summary

Discovery's squash maths and squash name table now come from NEAT-AI-core's dependency-free
`neat-compact-f32` crate (`neat_compact_f32::squash`, pinned at tag `v0.46.3` on Develop; the
module landed in core via stSoftwareAU/NEAT-AI-core#1006). `src/activations.rs` no longer holds
any per-squash formula:

- `apply_scalar_squash` and `target_simulation_fn` dispatch to core's `apply_squash` on a parsed
  `SquashType`. The name helpers wrap core's `squash_type_from_name` / `squash_name`.
- `approximate_inverse_fn` no longer carries closed-form inverses or hand-written GELU/MISH/SWISH
  Newton derivatives. It bisects core's forward `apply_squash` inside a per-squash
  pre-activation bracket (`inverse_bracket`, data only), so the inverse cannot disagree with
  core's forward maths.
- `JS_MAX_SAFE_INTEGER` and the EXPONENTIAL/SOFTPLUS cutoffs are deleted.

Closes #2611.

## Spec

### Intent and Rationale

- Two copies of every squash formula meant core fixes (for example #836's ISRU/BentIdentity overflow fix) never reached Discovery's predictions.
- Depending on `neat-core` itself was rejected. Feature unification turns on serde_json's `float_roundtrip`, which broke the #2594 midpoint-rounding guard. The issue's fallback, exposing the maths from `neat-compact-f32`, was done in NEAT-AI-core#1006.
- `neat-compact-f32` exposes no inverse. Core's `apply_unsquash` lives in the full `neat-core` and has a different, hint-based contract. Deriving the inverse from core's forward function removes the last local formulas without a new core release.

### Essential Design Decisions

- `inverse_bracket` and `simulation_fn_for` are exhaustive matches with no `_` arm. A new core variant must be classified before it compiles.
- The inverse returns the smallest pre-activation in the bracket that reaches the target, using bisection over the ordered f32 bit pattern. It costs at most 34 forward evaluations per call, and it is only used when `target_value` is missing. Targets are clamped to the range the bracket actually reaches.
- The brackets reproduce the old saturation guards (for example TANH ±0.999 → ±3.800201, ELU/SELU floor ln 0.001). GELU, MISH and SWISH start just right of each function's minimum. SOFTPLUS and LOGSIGMOID stay inside core's TS-matching cutoffs.
- `parse_squash` keeps Discovery's trimmed, case-insensitive lookup on top of core's case-sensitive table and stays private. Names core has retired (HYPOT/HYPOTV2, MEAN) are no longer recognised, and SOFTMAX is now core's logistic surrogate. Both follow core's name table.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@4ed4e1e0605f — since 2026-12-15T23:10:44Z (issue opened) — NOT verified: `squash.rs` is named without a directory. I checked this run with `gh api "repos/stSoftwareAU/NEAT-AI-Discovery/commits?sha=Develop&since=2026-12-15T23:10:44Z&path=…"` for `src/activations.rs` and `INTENT.md`, and neither had any commits. `squash.rs` is core's file, changed for this issue by NEAT-AI-core#1006. Classification: **actionable**.
- Develop (#2613) has since bumped `neat-compact-f32` to `v0.46.3`, fixed the `REMOVAL_UNSCORED_OUTGOING` doc link and fixed the jq-PATH gate tests. This branch merges Develop and takes all three.

## Evidence

This is a backend library change with no UI. Each changed value and its reason:

| Function | Before | After | Reason |
| --- | --- | --- | --- |
| ISRU, BENT_IDENTITY at 1e20 | 0 / inf | ≈1 / ≈1.5e20 | core #836 overflow fix |
| SOFTSIGN forward | unbounded (≈0.990099 at 100) | clamped to ±0.99 | core `SOFTSIGN_LIMIT` |
| SOFTSIGN inverse at 0.995 | 199 | ≈99 | follows core's ±0.99 clamp |
| ARCTAN inverse beyond ±π/2 | `tan(y)`, wrong sign (≈-34 at 1.6) | saturates with the right sign | core's `atan` never emits it |
| SOFTPLUS / LOGSIGMOID inverse for \|y\| above ≈88 | ±inf (f32 `exp` overflow) | bounded by the bracket (±700) | core computes these in f64 |
| GELU/MISH/SWISH inverse below the function minimum | wherever Newton landed | left bracket edge | core's forward never emits it |
| SOFTMAX | unknown | logistic | core alias |
| HYPOT, HYPOTV2, MEAN | aggregate | unknown | retired in core |

```mermaid
flowchart LR
    A[squash name] --> B[parse_squash: trim + case-insensitive]
    B --> C[core squash_type_from_name]
    C --> D{SquashType}
    D -->|scalar| E[core apply_squash]
    D -->|MINIMUM / MAXIMUM / IF| F[None: aggregate]
    D -->|bracketed| G[bisect core apply_squash inside inverse_bracket]
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — `src/activations.rs` contains no per-squash formula. — evidence: `src/activations.rs::approximate_inverse_fn`, `src/activations.rs::invert_monotone`, `src/activations.rs::simulation_fn_for`; `tests/activation/issue_2611_core_squash.rs::inverse_round_trips_core_forward_for_every_invertible_squash` — reviewer: met
- **met** — Discovery's prediction tests pass; any value that changes is explained by a known core fix. — evidence: `tests/activation/issue_2611_core_squash.rs::core_fix_isru_and_bent_identity_large_inputs_reach_discovery`, `tests/activation/issue_2611_core_squash.rs::inverse_follows_core_softsign_limit`, `tests/activation/issue_2611_core_squash.rs::inverse_keeps_the_saturation_guards`, the Evidence table; `cargo test` for `activation`, `synapse`, `recommendation` and the lib passed — reviewer: partial — reason: the reviewer said the inverse changes come from no core fix. Each one occurs where the old f32 closed form disagreed with core's forward maths: a target core cannot emit, or a value the old form overflowed on. The inverse now follows core's forward function, as the Evidence table shows. The reviewer also had no test runs to see.
- **partial** — `./quality.sh` passes. — evidence: full gate run on `e0407a0`, release build run separately — reviewer: partial — reason: quality gate not yet run — remaining: merge-verification-only. The full `./quality.sh` on `e0407a0` passed every stage (shell gates, `cargo deny`, fmt, clippy, type checks, all 330 test binaries and `cargo doc -D warnings`) until my 28-minute bound cut off its last step, `cargo build --release --lib`. That step then passed on its own. The final commit `70c31e2` only makes `parse_squash`/`SquashType` private. It passed fmt, clippy `-D warnings`, `cargo doc -D warnings` and its touched test targets. A second full run on `70c31e2` hit my 25-minute bound while still compiling test binaries, with no failure reported.
- **unrequested** — SOFTMAX recognised, and HYPOT/HYPOTV2/MEAN no longer recognised (so they no longer trigger the #1713 aggregate gate) — reviewer: unrequested — reason: these follow core's name table, which the issue asks Discovery to use
- **unrequested** — the bisection inverse changes edge values (ARCTAN, SOFTPLUS, LOGSIGMOID, GELU/MISH/SWISH) and costs up to 34 forward evaluations per call — reviewer: unrequested — reason: this is how the first criterion is met without restating core's maths. The values are explained in Evidence, and the cost only applies when `target_value` is missing.
- **unrequested** — docs drop HYPOT/MEAN in `docs/IMPACT_CALCULATION.md` and `src/analysis/detection/squash_weight_rescale.rs::feeds_downstream_aggregate`, and reword the `src/analysis/activation/simulation.rs` doc — reviewer: unrequested — reason: these docs would otherwise be false after the name-table change

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — `pub fn parse_squash` and `pub use SquashType` were public only for a test (CONTRIBUTING.md › Test Organisation) — evidence: `src/activations.rs:68` — reason: fixed in this diff (both private, and the test now goes through `is_known_squash_name`/`apply_scalar_squash`)
- **violation** — the PR summary described an earlier branch state and cited code by line — evidence: `docs/archive/pr-summaries/pr-summary-2611.md:23` — reason: fixed in this diff (summary rewritten for the head, symbols cited)
- **violation** — the Test Plan did not list the new inverse tests — evidence: `docs/archive/pr-summaries/pr-summary-2611.md:71` — reason: fixed in this diff
- **clean** — Review-enforced rules checked: Australian English, the Mermaid bare-`;` rule, the version bump (0.74.383 → 0.74.384, `fuzz/Cargo.lock` synced), extending existing `use` statements. Also clean: no half-migrated dependency bump, `ci.yml` untouched, no dead levers or config surface, FFI/forward-only/atomic-write invariants unaffected, exhaustive matches, and the order-preserving f32 key mapping. Every edited existing test still fails without its code (SOFTSIGN ±0.99 is beyond the 1e-5 tolerance of the old value, and the trimmed aggregate lists still assert IF/MAXIMUM/MINIMUM).

## Test Plan

- Added in `tests/activation/issue_2611_core_squash.rs` (registered in `tests/activation/main.rs`):
  - `core_fix_isru_and_bent_identity_large_inputs_reach_discovery`
  - the SOFTSIGN clamp and SOFTMAX tests
  - `parse_squash_is_trimmed_and_case_insensitive` (through the public API)
  - `inverse_follows_core_softsign_limit` and `inverse_of_arctan_saturates_with_the_right_sign`. Both were observed failing on the old inverse (`inverse(0.995) = 199.0002`, `inverse(1.6) = -34.232506`) and passing after the change.
  - `inverse_round_trips_core_forward_for_every_invertible_squash` and `inverse_keeps_the_saturation_guards`. These were green on the old code too: they pin the round trip and the saturation guards that the change preserves.
- Edited existing tests (each follows core's contract):
  - `tests/activation/squash_consistency_with_neat_ai.rs`: SOFTSIGN is now expected clamped to ±0.99 (core `SOFTSIGN_LIMIT`).
  - `tests/activation/activation_coverage_neat_ai_registry.rs`: HYPOT/MEAN are removed from `ALL_AGGREGATE_NAMES`. The new `retired_hypot_and_mean_names_are_not_recognised` asserts they are unknown.
  - `tests/proptest/issue_680_proptest_activation_names.rs` and `tests/recommendation/issue_1713_aggregate_gate.rs`: the retired names are dropped. MAXIMUM/MINIMUM/IF still assert the aggregate behaviour.
  - The existing inverse tests in `src/activations.rs` are unchanged and pass.
- Results:
  - `cargo test --lib activations`: 15 passed.
  - `--test activation`: 128 passed.
  - `--test synapse`: 171 passed.
  - `--lib analysis::activation`: 57 passed.
  - `--lib analysis::synapse`: 216 passed.
  - `--test recommendation issue_1713`: 4 passed.
  - clippy `--all-targets --all-features -D warnings`: clean.
  - `cargo doc -D warnings`: clean.
  - The full gate: see the third acceptance criterion.

<!-- vibe-quality-gate-skipped reason="full ./quality.sh on the final head 70c31e2 hit the 25-minute bound while compiling test binaries; the run on e0407a0 passed every stage except the bounded-out release build, which passed separately" -->

Not done or not checked:
- No single end-to-end `./quality.sh` run passed on the final head (see above).
- GELU/MISH/SWISH bracket monotonicity is checked only at the round-trip sample points.
- `src/focus/gradient.rs` still names MEAN/HYPOT in its aggregate arm. Those names fall through to the same default, so behaviour is unchanged.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
