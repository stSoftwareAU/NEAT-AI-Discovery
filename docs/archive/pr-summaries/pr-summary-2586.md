# PR Summary — Issue #2586: compaction migration 4F audit

> Historical audit summary follows. The dated 2026-12-07 follow-up below records
> the subsequent behaviour-preserving extraction and supersedes its no-cutover conclusion.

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


## Follow-up — 2026-12-07

### Follow-up summary

The existing constant-fold and dominated-branch mutation bodies now delegate to
NEAT-AI-core's dependency-free `neat-compact-f32` package. Public helper signatures,
record collection, evaluation and acceptance remain local and unchanged. The
original audit correctly found that the then-existing f64 core primitives were
not interchangeable; extracting the exact legacy f32 rewrites resolves that gap
without adding a rule. Unknown external users of these public exports remain
supported.

The package is consumed through published core tag `v0.31.10` and the copied
canonical `family-pins.sh`. Existing `bump-deps.sh` and family-sync automation
refresh internal pins while preserving external quarantine and audit gates.
`deny.toml` permits only the exact core git URL; other unknown git sources remain
denied. Source-proven first-party git lock entries use the existing internal
exemption; registry packages and lookalike URLs do not.

Root and fuzz locks contain the narrowly approved serde_json 1.0.157 fix for
RUSTSEC-2026-0649 (same remediation as core #922). The owner approved this named
security update across the family. No active-exploitation claim, advisory ignore or
permanent quarantine change is introduced. The existing dependency policy also
refreshes eligible ancillary packages after its normal 24-hour gate; the final
resolved graph is tested together.

### Follow-up evidence

- Five characterisation cases passed against the original Discovery mutations
  and the extracted core implementation. Four injected rewrite faults were
  detected, and the restored tests pass.
- The actual adapter passes 14 branch-collapse tests, five constant-fold tests,
  and the actual `NeuronJson` midpoint regression with serde_json 1.0.157.
- A direct core dependency changes midpoint input from f32 bits `0x3f800000` to
  `0x3f800001` through feature unification. The dependency-free package preserves
  Discovery's parser contract; enabling the feature intentionally fails core's
  isolated consumer regression. Core retains its mandatory float_roundtrip.
- Nineteen shell/quarantine tests pass, including real canonical-helper pin
  refresh through bump-deps, offline preservation, and malicious URL lookalikes.
  A cargo-deny metadata probe accepts the exact core source and rejects a
  third-party git source without network access.
- Published-tag validation completed every local quality stage: audit, build,
  lint, type checks, 6,903 passing tests, strict documentation and release build.
  The five ignored tests are the existing opt-in Issue #612 GPU stress tests;
  no ignore was added. The 31 focused workflow/quarantine contracts also pass.
- This was not one uninterrupted green `./quality.sh` invocation. The default
  run exhausted the workspace disk while linking 327 integration binaries.
  The rerun used only `CARGO_PROFILE_DEV_DEBUG=0` and
  `CARGO_PROFILE_TEST_DEBUG=0` to omit local debug symbols, with jobs set to one
  and incremental compilation disabled. Debug assertions, overflow checks,
  optimisation, features and test coverage were unchanged; a controlled profile
  probe verified assertion and overflow behaviour. Remote CI keeps its default
  profiles and the existing runner disk-cleanup pattern.
- The complete test run then exposed four pre-existing public documentation
  links to the private `GpuInitPermit::run_driver_step` method. Replacing only
  their link markup with inline code fixed strict rustdoc; the exact remaining
  documentation and release stages passed afterwards. Executable code was
  unchanged after the complete test run. No warning suppression or visibility
  change was introduced.
- Remote coverage exposed host Cargo startup-file leakage into the family-pin
  fixture. Its child process now uses the fixture's temporary home directory.
  The old test failed deterministically with a hostile parent `.cargo/env`;
  the corrected test and all 31 contracts pass under that setup without
  weakening any pin, lockfile or quarantine assertion. Production code and
  workflows are unchanged by this test-isolation correction.
- The audit passed with repository-pinned cargo-deny 0.20.2 and the unchanged
  existing chrono advisory exception. The workflow passes actionlint; normal
  maintainer review and fresh actual-head remote CI remain required.

### Follow-up test plan

Run the existing full `./quality.sh` against the published package pin, including
all candidate/FFI and shell-policy tests. Keep rejection/no-op snapshots, exact
f32 arithmetic and metadata fixtures, and the actual JSON midpoint regression.
Observe required remote CI and maintainer review before merging.
