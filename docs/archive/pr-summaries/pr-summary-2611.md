## Summary

Discovery's forward squash maths and squash name table now come from NEAT-AI-core's
dependency-free `neat-compact-f32` crate (`neat_compact_f32::squash`, tag `v0.45.1`,
released from stSoftwareAU/NEAT-AI-core#1006). The squash formulas and the WASM-matching constants
are gone from `src/activations.rs`. `apply_scalar_squash` and `target_simulation_fn` dispatch to
core's `apply_squash` on a parsed `SquashType`. The name helpers wrap core's
`squash_type_from_name` / `squash_name`. The approximate inverses still carry their own maths
(see Acceptance Criteria). Part of #2611.

## Spec

### Intent and Rationale

- Two copies of every squash formula meant core fixes (for example #836's ISRU/BentIdentity overflow fix) never reached Discovery's predictions.
- Depending on `neat-core` itself was tried first and rejected: it enables serde_json's `float_roundtrip`, which broke `core_structural_rewrite::shared_rewrites_preserve_existing_neuron_json_midpoint_rounding` (the #2594 guard). The issue's fallback, exposing the squash maths from `neat-compact-f32`, was done in NEAT-AI-core#1006 instead.

### Essential Design Decisions

- `parse_squash` keeps Discovery's historical case-insensitive, trimmed lookup on top of core's case-sensitive table. The upper-cased fallback table is built from core's own `squash_name`, so no name list is restated here.
- `simulation_fn_for` matches every `SquashType` variant with no `_` arm, so a new core variant fails to compile until it is classified as scalar or aggregate.
- Names core has retired are no longer recognised: HYPOT/HYPOTV2 and MEAN (MEAN was retired in core between v0.38.0 and v0.45.1). SOFTMAX is now recognised as core's logistic surrogate. These follow core's name table on purpose. They are not Discovery-side choices.
- `approximate_inverse_fn` keeps its closed-form inverses and its Newton loops. `neat-compact-f32` exposes no inverse or derivative to delegate to. The Newton loops take their forward value from core's `apply_squash`.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@6f419f257d0a — since 2026-12-15T23:10:44Z (issue opened) — NOT verified: `squash.rs` is named without a directory. Checked here with `gh api repos/stSoftwareAU/NEAT-AI-Discovery/commits?sha=Develop&since=2026-12-15T23:10:44Z&path=…` for `src/activations.rs` and `INTENT.md`: no commits. `squash.rs` is core's file, changed by NEAT-AI-core#1006 for this issue. Classification: **actionable**.
- NEAT-AI-core#1006 merged on 2026-12-16 and shipped in release `v0.45.1`. Discovery pins that tag.
- Locally, two `./quality.sh` tests fail because of this container rather than this diff. They run `quality.sh` with `PATH=/usr/bin:/bin`, but this container's `jq` is at `/usr/local/bin/jq`.

## Evidence

Backend/library change, so there is no UI. Changed values, each traced to a core rule:

| Squash | Before | After | Core reason |
| --- | --- | --- | --- |
| ISRU, BENT_IDENTITY at 1e20 | 0 / inf | ≈1 / ≈1.5e20 | core #836 overflow fix |
| SOFTSIGN | unbounded (≈0.990099 at 100) | clamped to ±0.99 | core `SOFTSIGN_LIMIT` (JS activation range) |
| SOFTMAX | unknown | logistic | core alias (NEAT-AI's per-neuron surrogate) |
| HYPOT, HYPOTV2, MEAN | aggregate | unknown | retired in core |

```mermaid
flowchart LR
    A[squash name] --> B[parse_squash: trim + case-insensitive]
    B --> C[neat_compact_f32::squash::squash_type_from_name]
    C --> D{SquashType}
    D -->|scalar| E[apply_squash]
    D -->|MINIMUM / MAXIMUM / IF| F[None: aggregate]
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **partial** — `src/activations.rs` contains no per-squash formula. — evidence: `src/activations.rs` (forward formulas, `JS_MAX_SAFE_INTEGER` and the EXPONENTIAL/SOFTPLUS cutoffs deleted; dispatch goes through `apply_squash`) — reviewer: partial — reason: `approximate_inverse_fn` still holds per-squash inverse maths, and its GELU/MISH/SWISH Newton derivatives are written out by hand, because `neat-compact-f32` exposes no inverse or derivative yet
- **met** — Discovery's prediction tests pass; any value that changes is explained by a known core fix. — evidence: `tests/activation/issue_2611_core_squash.rs::core_fix_isru_and_bent_identity_large_inputs_reach_discovery`, `tests/activation/squash_consistency_with_neat_ai.rs` (SOFTSIGN clamp), the Evidence table; `cargo test --lib --tests --all-features --no-fail-fast` passed all targets except the two jq-environment tests named below — reviewer: partial — reason: the reviewer saw only the diff and could not see the runs; the tests were run here, and the SOFTSIGN clamp is core's `SOFTSIGN_LIMIT`
- **partial** — `./quality.sh` passes. — evidence: the full local gate passed shell checks, `cargo deny`, fmt, clippy `-D warnings`, `cargo doc -D warnings` (after the link fix below), the release build and every test target except `issue_1865_quality_gate_no_dep_mutation` and `issue_2506_fuzz_lockfile_sync` — reviewer: missing — reason: CI not yet verified — remaining: merge-verification-only. Both local failures are `jq: command not found` from a `PATH=/usr/bin:/bin` sandbox in this container, which has jq only at `/usr/local/bin`. This diff touches neither test nor `scripts/cargo-build-cleanup.sh`
- **unrequested** — fixed a broken intra-doc link to `REMOVAL_UNSCORED_OUTGOING` in `src/analysis/remove_neuron_net_gain.rs` — reviewer: unrequested — reason: `cargo doc -D warnings` in `./quality.sh` already failed on Develop at this link, which blocks this issue's gate criterion
- **unrequested** — SOFTMAX recognised; HYPOT/HYPOTV2/MEAN no longer recognised (and so no longer trigger the #1713 aggregate gate) — reviewer: unrequested — reason: these follow core's name table, which the issue asks Discovery to use
- **unrequested** — new public `activations::parse_squash` and the `SquashType` re-export — reviewer: unrequested — reason: the parsed-`SquashType` path item 2 of the issue asks for

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — PR summary file missing (CONTRIBUTING.md › PR Summary File) — evidence: `docs/archive/pr-summaries/pr-summary-2611.md` — reason: fixed in this diff
- **violation** — doc on the #1713 gate still listed MEAN as an aggregate — evidence: `src/analysis/detection/squash_weight_rescale.rs:73` — reason: fixed in this diff
- **violation** — leftover proptest failure seed from a development run — evidence: `tests/proptest/issue_680_proptest_activation_names.rs` — reason: fixed in this diff (the seed file `tests/proptest-regressions/issue_680_proptest_activation_names.txt` is removed)
- **clean** — version bump 0.74.382 → 0.74.383; internal tag pin with no half-migrated build; Australian English; no `file.rs:line` citations added; Mermaid bare-`;` rule (review-enforced) checked; no dead levers or config surface; `ci.yml` untouched; forward-only/atomic-write/FFI invariants unaffected; the exhaustive `dispatch!` match. Changed test expectations still fail without their code: SOFTSIGN ±100 differs from 0.99 by ~1e-4, beyond the 1e-5 tolerance; the aggregate lists and the #1713 loop still assert IF/MAXIMUM/MINIMUM; the new #2611 tests fail on the old local maths.

## Test Plan

- Added `tests/activation/issue_2611_core_squash.rs` (registered in `tests/activation/main.rs`): ISRU/BENT_IDENTITY at 1e20 (core #836 fix), the SOFTSIGN clamp, mixed-case and upper-case names resolving identically through `apply_scalar_squash` and `target_simulation_fn`, SOFTMAX as logistic, and trimmed case-insensitive `parse_squash`.
- Edited existing tests (each change follows core's contract):
  - `tests/activation/squash_consistency_with_neat_ai.rs`: the SOFTSIGN expectation is now clamped to ±0.99 (core `SOFTSIGN_LIMIT`).
  - `tests/activation/activation_coverage_neat_ai_registry.rs`: HYPOT and MEAN are removed from `ALL_AGGREGATE_NAMES`. The new `retired_hypot_and_mean_names_are_not_recognised` asserts that they are now unknown, non-aggregate and non-scalar.
  - `tests/proptest/issue_680_proptest_activation_names.rs`: the retired names are removed from `AGGREGATE_SQUASH_NAMES`.
  - `tests/recommendation/issue_1713_aggregate_gate.rs`: the loop is now MAXIMUM/MINIMUM/IF.
  - In each case the remaining names still assert the aggregate behaviour.
- Results on this head:
  - `cargo clippy --all-targets --all-features -D warnings` (plus the pre-push lints): clean.
  - `cargo test --lib`: 1893 passed, including the #2594 midpoint-rounding guard.
  - `--test activation`: 124 passed.
  - `--test proptest`: 119 passed.
  - `--test recommendation issue_1713`: 4 passed.
  - `cargo test --lib --tests --all-features --no-fail-fast`: every target passed except the two jq-environment tests above.
  - `cargo doc -D warnings` and `cargo build --release --lib` passed.

Not done or not checked: the inverse-maths remainder above. `src/focus/gradient.rs` keeps its own per-squash gradient table, whose aggregate arm still names MEAN/HYPOT. Those names fall through to the same `(1.0, false)` default, so behaviour is unchanged. The full `./quality.sh` has not passed end to end in this container because of the jq PATH issue.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
