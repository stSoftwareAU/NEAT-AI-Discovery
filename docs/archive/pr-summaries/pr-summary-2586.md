# PR Summary — Issue #2586: compaction migration 4F audit

## Summary

This PR audits Discovery's Rust discovery, removal and repair paths against the
canonical `compact_creature` API. NEAT-AI-core#779 published that API in core
`v0.27.1`. **No duplicated compaction was found that can converge without new
compaction behaviour**, so no compaction code changed. The audit is recorded in
`docs/analysis/compaction-convergence-audit-2586.md`. Discovery declares no
NEAT-AI-core dependency, so there was no released pin to update.

Running every test exposed two failures in the quality gate, both already present
on `Develop` and unrelated to compaction. This PR fixes them:

- `cargo deny` failed on RUSTSEC-2026-0595 (`parquet` 60.1.0). This PR bumps
  `parquet` and its lockstep arrow crates to 60.2.0. It also failed on
  RUSTSEC-2026-0543 (`chrono` unmaintained, no safe upgrade), which this PR
  ignores with a stated reason.
- `benchmark_compare_without_baseline_reports_error` failed on any host without
  `bc`. This PR moves it into a sandbox.

Closes #2586.

## Spec

### Intent and Rationale

- The issue asks for convergence only where a shared core primitive applies, with
  no new compaction behaviour. When none exists, it asks for the audit to be
  recorded, with no unnecessary code.
- Discovery rewrites a creature in only two places:
  `remove_neuron_bias_fold.rs::fold_and_remove_constant_neuron` and
  `dominated_branch_collapse.rs::collapse_dominated_branch`. Both are library
  helpers that only tests call, and no FFI entry point reaches them. Neither
  matches a core primitive exactly.

### Essential Design Decisions

- The audit does not call core `remove_neuron_by_bias_fold`. That function adds
  a zero-weight reconnect drawn at random, cascades the removal to feeders,
  refuses aggregate targets and needs a `CreatureExport` with a valid width.
  Calling it would change Discovery's output, which the issue forbids.
- The audit leaves the dominated-branch collapse alone. Core has no MAX/MIN
  dominance rule, and its cleanup splices only `IDENTITY` relays. Converging
  would need a new core rule, which the issue forbids.
- This PR adds no `neat-core` dependency just for two helpers that only tests
  call.
- RUSTSEC-2026-0543 is ignored rather than fixed, because `chrono` enters only
  through the Arrow crates and no fixed version exists. The ignore is registered
  in `JUSTIFIED_IGNORES` against `chrono`. With `unused-ignored-advisory = "deny"`,
  `cargo deny` fails loudly once `chrono` leaves `Cargo.lock`. This follows the
  earlier RUSTSEC-2024-0436 (`paste`) precedent.

### Undiscoverable Facts

- NEAT-AI-core#779 closed on 2026-12-01. The release audited was tag `v0.27.1`,
  commit `4598b3fe2a734fe0b91860f9ae8a0af2a7caf0a9`.
- crates.io lists `parquet` and the arrow crates at 60.2.0 as published on
  2026-11-21. That is outside the 24h quarantine window.
- The worker container has no `bc` and no root access, so the old
  `issue_576` test could not pass on it.

## Evidence

Backend, docs and dependency changes only. No UI files changed.

```mermaid
flowchart TD
    S["src/ scan: every CreatureJson mutation"] --> A["fold_and_remove_constant_neuron (test-only)"]
    S --> B["collapse_dominated_branch (test-only)"]
    S --> C["candidate emitters: no rewrite"]
    A --> X["core remove_neuron_by_bias_fold differs: reconnect, cascade, refusals"]
    B --> Y["core has no dominance rule"]
    X --> V["no behaviour-preserving convergence, so audit recorded"]
    Y --> V
    C --> V
```

- Audit record: `docs/analysis/compaction-convergence-audit-2586.md`, indexed
  in `docs/analysis/README.md`.
- `./quality.sh < /dev/null` passed on the final head
  ("✅ All quality checks passed!"), including `cargo deny check` (advisories ok)
  and the full test suite, which covers the candidate-contract and FFI tests.

## Test Plan

- `./quality.sh < /dev/null` — passed on the final head.
- `cargo test -q --test issue_1990_analysis_docs_contract` — passed (9). This
  checks that the new study has a dated header and an index row.
- `cargo test -q --test issue_1917_stale_advisory_suppression` — passed (5).
  `tests/issue_1917_stale_advisory_suppression.rs`: `JUSTIFIED_IGNORES` gains
  `("RUSTSEC-2026-0543", "chrono")`. The existing
  `every_advisory_ignore_names_a_crate_still_in_the_graph` test ties the new
  ignore to `chrono` being in `Cargo.lock`. No assertion was removed.
- `tests/regression/issue_576_benchmark_regression_tracking.rs` —
  `benchmark_compare_without_baseline_reports_error` was edited, and
  `cargo test -q --test regression issue_576` passed (5).
  - **Removed:** the loose "any of `baseline` / `Comparing` / `Summary`"
    assertion. It accepted two host-dependent outcomes. One was the real
    comparison run when `target/criterion` exists. The other was the #2572
    `bc` refusal, which never names the baseline, so the test failed on hosts
    without `bc`.
  - **Still guarded:** the missing-baseline behaviour. A sandbox with no
    `target/criterion` and a `bc` stub that is never reached now asserts a
    non-zero exit, `No baseline found` and the `--save-baseline` advice. As a
    positive control, the `bc` gate was passed and the stub was never invoked.
  - **Covered elsewhere:** the comparison path is still covered by
    `tests/issue_2572_benchmark_compare_requires_bc.rs::compare_with_bc_reaches_a_verdict`.
  - **Checked by hand:** the executor confirmed the rewritten test fails when the
    sandbox gains a `target/criterion` directory.
- `cargo test -q --lib parquet_format` (52) and `cargo test -q --lib record`
  (114) passed after the parquet bump.

Not done or not checked:

- No CI run has been observed yet.
- The `deno.lock` rule does not apply, because this is a Rust repo.
- I did not search GitHub for an existing issue about the `bc` test, because the
  API rate limit was hit.
- The `chrono` ignore needs removing once Arrow drops `chrono`. The
  `unused-ignored-advisory = "deny"` setting forces that.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
