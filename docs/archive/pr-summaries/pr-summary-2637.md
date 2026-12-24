## Summary

Sentinel gating and observation range judged an input by its own recorded errors, but the recorder writes none for inputs, so neither could emit a candidate on recorded data. They now judge an input by the outputs' errors at the same `obs_index`. Closes #2637.

- `sentinel_cluster.rs` matches each input sample to the outputs' errors and compares their variance at the sentinel with the rest. Both detectors use it.
- The dispatch specs for sentinel gating and observation utilisation now load the outputs' records as well as the inputs'. Without that the fix would never reach a real run.
- The gate proposed for a sentinel above the useful range (for example `+1`) was inverted: on at the sentinel, off for real data. This fix makes that case reachable, so it is corrected here.

## Spec

### Intent and Rationale

- The issue allows either the outputs' errors or those of the neurons the input feeds. This uses the outputs: they are few, and the creature is scored on them.

### Essential Design Decisions

- Variance is computed per output and then summed. Averaging the errors first would let opposite errors on two outputs cancel.
- An input sample counts only when every output that has recorded errors has one for that observation. The 20-sample minimum and `sample_count` now count matched samples.
- `assess_sentinel_cluster` takes one row of output errors per sample instead of one error. Both detectors' own signatures are unchanged, but their records must now include the outputs'.
- `deny.toml` now sets `unmaintained = "all"`, which the issue did not ask for. cargo-deny changed its default to direct dependencies only (EmbarkStudios/cargo-deny#924), so with 0.22.3 the existing chrono ignore matched nothing and `./quality.sh` stopped before building. CI pins 0.20.2. With the ignore removed, chrono is still reported, so nothing is hidden.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@5990ddbcd287 — since 2026-12-24T05:09:30Z (issue opened) — 0 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: actionable.
- The accept rule is still "lower variance", with no margin for chance. On recorded data it can now accept a cluster whose output error variance is only slightly lower.

## Evidence

Backend change, no UI.

```mermaid
flowchart LR
    A[Input records, no errors] --> C[Match on obs_index]
    B[Output records, with errors] --> C
    C --> D[Output error variance: sentinel vs rest]
    D --> E[Sentinel gating]
    D --> F[Observation range] --> G[Observation utilisation]
```

- `cargo test --lib --all-features`: 1951 passed, 0 failed.
- 36 integration suites, chosen because they cover the changed code, docs or `deny.toml`: 1856 passed, 0 failed, 5 ignored.
- `./quality.sh`: script checks, `cargo deny check`, build, format, clippy and type checks passed. It reached a 30-minute limit while compiling the test binaries, so its test, rustdoc and release-build steps did not finish.

<!-- vibe-quality-gate-skipped reason="the full gate reached a 30-minute limit while compiling the test binaries from cold; the library suite and the 36 affected integration suites were run instead" -->

## Reproduction

- **symptom** — with inputs recorded as the recorder writes them, neither detector emits a candidate
- **status** — `verified` — the regression test was observed failing against the unfixed code and passing after the fix
- **regression test** — `tests/issue_2637_sentinel_output_errors.rs::recorded_inputs_yield_a_candidate_from_each_detector`

## Test Plan

Added:

- `tests/issue_2637_sentinel_output_errors.rs`, nine tests. The first records through the real `record_discovery_data`, checks the input's `errors` are empty, and gets a candidate from each detector. The others cover rejection when the output error varies more at the sentinel, matching on `obs_index` rather than position, unmatched samples (19 matched rejected, 20 accepted), opposite errors on two outputs, a second output that outweighs the first, an output with no or partial errors, no output errors at all, and the gate for a sentinel below and above the useful range.
- `observation_utilisation_spec_threads_deadline_to_conversion` in `src/analysis/module_dispatch_specs/mod.rs`: the spec emits a candidate when only the output carries errors.

Against the unfixed detectors and specs, five of the first eight new tests failed, and so did both dispatch tests (sentinel gating and observation utilisation). The three that passed expect no candidate. The gate test failed for `+1` before the gate fix.

Edited fixtures. No assertion was changed or removed:

- `tests/detection/issue_398_observation_range_detection.rs`, `tests/detection/issue_400_sentinel_value_gating.rs`, `tests/detection/issue_2042_sentinel_cluster_shared.rs`, `tests/detection/issue_543_observation_utilisation.rs`, `tests/issue_2635_unlisted_inputs.rs` and `sentinel_records` in `src/analysis/module_dispatch_specs/mod.rs` put errors on the input, which the recorder never does. The errors now sit on the output, through the new `as_recorded` helper in `tests/common/mod.rs` where it fits. Where two inputs share an output, they share its errors.
- `tests/detection/issue_543_observation_utilisation.rs` used a constant error in the useful range and passed only through `f32` rounding. That error now varies.
- `tests/issue_2355_sentinel_cluster_quadratic.rs` and `benches/sentinel_cluster_partition.rs` pass one-output rows to the new signature.

Not checked: tests that need a GPU (none here), and the benchmark, which was compiled but not run.
