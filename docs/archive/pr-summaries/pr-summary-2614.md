## Summary

Replaces full `sort_by` + `truncate` with partial top-k selection in the fan-in input window (`rank_input_scores`), the final fan-in candidate cap (new `cap_fan_in_candidates`), and both hierarchical focus-selection passes (`src/focus/allocation.rs`). All four call one helper, `src/analysis/utils/top_k.rs::select_top_k_by`. Its results are identical to before, including ties: it breaks equal keys on original position, which reproduces what the old stable sort did. Allocation and peak-memory figures are not reported, and the enclosing fan-in sweep stops at 1,024 inputs. Part of #2614.

## Spec

### Intent and Rationale

- Sorting thousands of inputs to keep 15, or candidates to keep 30, wastes work. `select_nth_unstable_by` followed by sorting only the kept prefix gives the same ordered result at O(n + k log k).
- One owner (`select_top_k_by`) serves all four sites, so the "stable sort then truncate" rule lives in one place.

### Essential Design Decisions

- The comparator is (existing key, then original index). That makes it a total order, so the selected and ordered prefix equals what stable `sort_by` + `truncate` produced. This holds for duplicate keys and NaN or ±inf scores too, because `total_cmp` is total.
- Lists no longer than `2 * k` take the old full stable sort (a `SIMPLE-ON-PURPOSE` cutoff). The first bench run measured partial selection slower just above k: `rank_input_scores` n=16 went from 149 to 270 ns, and `select_top_k` n=100, k=50 from 738 to 949 ns.
- `MAX_FAN_IN_CANDIDATES` and `cap_fan_in_candidates` are now `pub`, following the precedent of `rank_input_scores` and `MAX_INPUTS_PER_TARGET`, so integration tests and benches can drive them. Public signatures of existing functions are unchanged.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@4ed4e1e0605f — since 2026-12-17T23:21:44Z (issue opened) — 0 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: **actionable**.
- `hierarchical_focus_selection` has no caller in `src/`; only the re-export in `src/focus/mod.rs` reaches it (the Standards reviewer found this with grep). The issue names it explicitly, so it is changed anyway, but the focus gain does not reach a production path today.
- The crate already installs a `#[global_allocator]` (`src/tracking_alloc.rs`), so a bench cannot install a counting allocator. Allocation counts and peak memory were therefore not measured.

## Evidence

Backend-only Rust change. No UI.

**Deterministic work (comparator calls per call, printed by the bench before timing):**

| workload | n | reference | partial |
|---|---|---|---|
| rank_input_scores | 100 | 692 | 320 |
| rank_input_scores | 1,000 | 10,510 | 2,308 |
| rank_input_scores | 10,000 | 141,983 | 19,439 |
| fan_in_candidate_cap | 1,000 | 10,555 | 1,916 |
| fan_in_candidate_cap | 10,000 | 117,955 | 19,837 |
| select_top_k (k=15) | 10,000 | 123,939 | 20,602 |

These counts are from the first run, before the `2 * k` cutoff. Rows with n > 2k are unchanged by the cutoff. Rows with n ≤ 2k (rank n=16 and 32, cap n=31) now take the reference path.

**Timings.** These are indicative only: they were taken in a shared container that runs other jobs in parallel, and nothing is asserted on them. Commands:

- `cargo bench --bench issue_2614_partial_selection -- --warm-up-time 1 --measurement-time 2 --noplot`
- `cargo bench --bench issue_2614_enclosing -- --warm-up-time 1 --measurement-time 2 --noplot`

Environment: 21 logical CPUs (`lscpu` reports no model name), rustc 1.99.1 (58cf8f9c3 2026-10-13), release profile. Each cell is criterion's [low, median, high] estimate over 100 samples. The run below is at head, with the `2 * k` cutoff.

| affected operation | reference | partial |
|---|---|---|
| rank_input_scores n=16 | 148.3 ns | 148.1 ns |
| rank_input_scores n=32 | 439.9 ns | 463.7 ns |
| rank_input_scores n=100 | 2.046 µs | 1.237 µs |
| rank_input_scores n=1,000 | 43.5 µs | 10.6 µs |
| rank_input_scores n=10,000 | 1.028 ms | 125.3 µs |
| fan_in_candidate_cap n=31 | 853.9 ns | 870.7 ns |
| fan_in_candidate_cap n=1,000 | 195.1 µs | 90.1 µs |
| fan_in_candidate_cap n=10,000 | 2.272 ms | 746.2 µs |
| focus narrow (10) n=8 | 726.8 ns | 649.8 ns |
| focus broad (n/2) n=8 | 310.6 ns | 340.3 ns |
| focus narrow (10) n=1,000 | 39.4 µs | 19.4 µs |
| focus narrow (10) n=10,000 | 643.9 µs | 205.7 µs |
| focus broad (n/2) n=10,000 | 761.2 µs | 706.4 µs |

The full ranges for all 46 ids are in the bench output. Residual regressions are at most about 30 ns (rank n=32, focus broad n=8).

**Enclosing workloads (production code only).** The "head" baseline was saved with `--save-baseline head`. The pre-change `fan_in.rs` and `allocation.rs` were then swapped in and run with `--baseline head`:

| enclosing workload | head | pre-change | pre-change vs head |
|---|---|---|---|
| fan_in_detection 8 inputs | 55.7 µs | 55.6 µs | −0.27 % |
| fan_in_detection 64 | 251.4 µs | 251.3 µs | −0.08 % (p=0.23, no change) |
| fan_in_detection 256 | 524.4 µs | 528.1 µs | +0.70 % |
| fan_in_detection 1,024 | 1.629 ms | 1.656 ms | +1.65 % |
| focus_enclosing narrow 1,000 | 444.0 µs | 462.1 µs | +4.14 % |
| focus_enclosing narrow 10,000 | 4.755 ms | 5.112 ms | +7.53 % |
| focus_enclosing broad 10,000 | 5.215 ms | 5.267 ms | +0.99 % |

Owner step: repeat the bench pair on a quiet machine to confirm the indicative gains.

```mermaid
flowchart LR
    A[items] --> B{len at most 2k}
    B -- yes --> C[stable sort, truncate k]
    B -- no --> D[enumerate, select_nth by key then index]
    D --> E[truncate k, sort prefix by key then index]
    C --> F[top k, old order]
    E --> F
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **partial** — Add deterministic Rust differential tests against the pre-change implementation kept in test or benchmark code — evidence: `tests/issue_2614_partial_selection.rs` against `tests/issue_2614_support/mod.rs` (verbatim pre-change `rank_input_scores`, candidate cap and `hierarchical_focus_selection` with `allocate_focus_budget`). Cases covered: NaN, ±inf, threshold equality, ± ties, duplicate keys, 0/14/15/16 inputs, missing scores, empty and uneven layers, zero and oversized quota, redistribution, and SplitMix64 seeded sweeps. Comparisons include f32 bit patterns — reviewer: partial — reason: evaluated pairs and candidate gains are only checked by `detect_full_equals_detect_on_reference_top_inputs`, which compares production on the full creature against production on the reference's top-15 restriction (one fixture, one seed, 25 inputs). That stays under the `2 * k` cutoff, so it does not reach the partial path. There is no pre-change copy of `detect_fan_in_candidates`. The functions return no errors, so there are no errors to compare.
- **partial** — Add a reproducible release-mode Rust benchmark using synthetic fixtures — evidence: `benches/issue_2614_partial_selection.rs`, `benches/issue_2614_enclosing.rs`, the timings above — reviewer: partial — reason: allocations and peak memory are not measured, because the crate's own global allocator blocks a counting allocator. The enclosing fan-in sweep stops at 1,024 inputs, not 10,000. The fan-in limits are fixed constants, so only focus and `select_top_k` sweep narrow and broad limits.
- **partial** — Include the evidence in the PR — evidence: this summary's Evidence section — reviewer: partial — reason: the reviewer said it "cannot be judged from the diff, except the last clause" (Rust-only, public contracts preserved: met). The evidence is here, but the allocation and peak-memory figures it asks for are missing.
- **unrequested** — `MAX_FAN_IN_CANDIDATES` made `pub`, and new public `cap_fan_in_candidates` and `analysis::utils::top_k::select_top_k_by` — reviewer: unrequested — reason: needed so the integration tests and benches can drive the cap and the helper. Additive, and no existing contract changes.
- **unrequested** — the `select_top_k` bench group and comparator-call report — reviewer: unrequested — reason: deterministic work evidence that stands in for the allocation figures that could not be collected.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — An Assertion That Holds Either Way Is Not Coverage (fixtures below the partial-path threshold) — evidence: `tests/issue_2614_partial_selection.rs` — reason: fixed in this diff for `rank_duplicate_keys_keep_input_order` (now 40 items) and `cap_exact_ties_and_duplicate_keys_keep_input_order` (now 70). Not fixed for `detect_full_equals_detect_on_reference_top_inputs` (25 inputs), which this run ran out of time to rebuild. The partial path is covered by the seeded sweeps (n=64, n=500) and `src/analysis/utils/top_k.rs::keeps_earlier_item_among_equal_keys`.
- **violation** — Guard wiring at the shipped entry point (`hierarchical_focus_selection` has no `src/` caller) — evidence: `src/focus/allocation.rs` — reason: required by #2614, which names this file and function. It is recorded under Undiscoverable Facts.
- **violation** — Do not make APIs public just for testing — evidence: `src/analysis/recommendation/fan_in.rs`, `src/analysis/utils/top_k.rs` — reason: not fixed in this run. It follows the existing `pub` precedent of `rank_input_scores` and `MAX_INPUTS_PER_TARGET`, which are exposed for the Issue #2181 integration test.
- **violation** — PR summary file absent — evidence: `docs/archive/pr-summaries/pr-summary-2614.md` — reason: fixed in this diff.
- **clean** — Australian English; no line-number citations; no wall-clock assertions in tests; no new dependencies; no CI or workflow edits; AGENTS.md invariants untouched; every named test is in the diff. The reviewer found no rule marked "review only".

## Test Plan

- Added `tests/issue_2614_partial_selection.rs` (21 differential tests) and `tests/issue_2614_support/mod.rs` (pre-change references, SplitMix64, fixtures). Result at head: `cargo test -q --test issue_2614_partial_selection` passed, 21 of 21. These are refactor-parity tests, so they are expected to pass on the base code as well; they do not demonstrate a red-to-green change.
- Added unit tests in `src/analysis/utils/top_k.rs` (`keeps_earlier_item_among_equal_keys` takes the partial path with 7 items and k = 3; `k_at_least_len_returns_all_stably_sorted`; `k_zero_returns_empty`). `cargo test -q --lib top_k` passed.
- Existing suites: `cargo test -q --test issue_2181_fan_in_non_finite_correlation_ranking` passed (4), and `cargo test -q --test focus` passed (187). No existing test was edited.
- `docs/BENCHMARKS.md` lists both new suites, and the suite counts are corrected to 50 (the second count was already stale at 47). `cargo test -q --test issue_1685_doc_link_integrity` passed (9).
- `cargo clippy -q --all-targets --all-features -- -D warnings` was clean on the final head.
- Full `./quality.sh`: the first run failed in `issue_1685_doc_link_integrity` (missing BENCHMARKS.md rows), which is fixed above. A second run on the final code passed clippy, docs and every test suite (331 `test result: ok`, no failures), then hit the run's 840 s cap during "Building release library", so the later stages did not run.

<!-- vibe-quality-gate-skipped reason="budget: second ./quality.sh run passed every test suite, then hit the 840 s run cap during the release-library build; the stages after it did not run" -->

Not done or not checked:

- Allocation counts and peak memory.
- An enclosing fan-in sweep above 1,024 inputs.
- Running the timings on a quiet machine.
- The `./quality.sh` stages after "Building release library".
