## Summary

Replaces full `sort_by` + `truncate` with partial top-k selection in the fan-in input window (`rank_input_scores`), the final fan-in candidate cap (new `cap_fan_in_candidates`), and both hierarchical focus-selection passes (`src/focus/allocation.rs`). All four call one helper, `src/analysis/utils/top_k.rs::select_top_k_by`. Its results are identical to before, including ties: it breaks equal keys on original position, which reproduces what the old stable sort did. The helper selects over a vector of positions rather than copying the items, so it also needs less peak heap than the old stable sort's scratch buffer. Allocation counts and peak heap are measured for the affected operation only, not for the enclosing workloads. Part of #2614.

## Spec

### Intent and Rationale

- Sorting thousands of inputs to keep 15, or candidates to keep 30, wastes work. `select_nth_unstable_by` followed by sorting only the kept prefix gives the same ordered result at O(n + k log k).
- One owner (`select_top_k_by`) serves all four sites, so the "stable sort then truncate" rule lives in one place.

### Essential Design Decisions

- The comparator is (existing key, then original index). That makes it a total order, so the selected and ordered prefix equals what stable `sort_by` + `truncate` produced. This holds for duplicate keys and NaN or ±inf scores too, because `total_cmp` is total.
- Selection runs over a `Vec<usize>` of positions, comparing `items[a]` with `items[b]`. The kept items are then moved out through an in-place `Vec<Option<T>>` view. An earlier version enumerated the items into `Vec<(usize, T)>` instead. `benches/issue_2614_allocations.rs` showed that version used more peak heap than the old sort (+11 % for rank, +50 % for focus at n = 10,000, narrow limit), so it was replaced. All three production element types have a niche, so `Option<T>` is the same size as `T` and the view adds no allocation.
- Lists no longer than `2 * k` take the old full stable sort (a `SIMPLE-ON-PURPOSE` cutoff). The first bench run measured partial selection slower just above k: `rank_input_scores` n=16 went from 149 to 270 ns, and `select_top_k` n=100, k=50 from 738 to 949 ns.
- `MAX_FAN_IN_CANDIDATES` and `cap_fan_in_candidates` are now `pub`, following the precedent of `rank_input_scores` and `MAX_INPUTS_PER_TARGET`, so integration tests and benches can drive them. Public signatures of existing functions are unchanged.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@4ed4e1e0605f — since 2026-12-17T23:21:44Z (issue opened) — 0 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: **actionable**.
- `hierarchical_focus_selection` has no caller in `src/`; only the re-export in `src/focus/mod.rs` reaches it (the Standards reviewer found this with grep). The issue names it explicitly, so it is changed anyway, but the focus gain does not reach a production path today.
- The crate installs a private `#[global_allocator]` (`src/lib.rs`), so no binary that links it can add a counting allocator. `benches/issue_2614_allocations.rs` therefore never references `neat_ai_discovery`. It compiles the production `src/analysis/utils/top_k.rs` through `#[path]`, installs its own counting allocator, and uses element types that copy the production layouts field for field. For the same reason, the enclosing workloads (`detect_fan_in_candidates`, focus selection) cannot be allocation-counted from a bench.

## Evidence

Backend-only Rust change. No UI.

**Deterministic work (comparator calls per call, printed by `issue_2614_partial_selection` before timing, at head):**

| workload | n | reference | partial |
|---|---|---|---|
| rank_input_scores | 32 | 188 | 119 |
| rank_input_scores | 100 | 692 | 320 |
| rank_input_scores | 1,000 | 10,510 | 2,308 |
| rank_input_scores | 10,000 | 141,983 | 19,439 |
| fan_in_candidate_cap | 1,000 | 10,555 | 2,237 |
| fan_in_candidate_cap | 10,000 | 117,955 | 22,962 |
| select_top_k (k=15) | 10,000 | 123,939 | 20,602 |
| select_top_k (k=n/2) | 10,000 | 123,939 | 123,939 |

**Allocations and peak heap (affected operation, deterministic, at head).** Command: `cargo bench --bench issue_2614_allocations`. Per single call: allocation count, bytes allocated, and peak live heap above the starting level. The input is built before the counters reset. Broad limits (k = n/2) and every n ≤ 2k take the reference path, so they are identical (for example, rank n=10,000 broad: 1 allocation, 720,000 B, both). Narrow limits:

| workload (narrow k) | n | reference allocs / peak | partial allocs / peak |
|---|---|---|---|
| rank (15) | 32 | 0 / 0 B | 2 / 1,336 B |
| rank (15) | 100 | 1 / 7,200 B | 2 / 1,880 B |
| rank (15) | 1,000 | 1 / 72,000 B | 2 / 9,080 B |
| rank (15) | 10,000 | 1 / 720,000 B | 2 / 81,080 B |
| cap (30) | 100 | 1 / 14,400 B | 2 / 5,120 B |
| cap (30) | 10,000 | 1 / 1,440,000 B | 2 / 84,320 B |
| focus (10) | 32 | 0 / 0 B | 2 / 416 B |
| focus (10) | 100 | 0 / 0 B | 2 / 960 B |
| focus (10) | 1,000 | 1 / 16,000 B | 2 / 8,160 B |
| focus (10) | 10,000 | 1 / 160,000 B | 2 / 80,160 B |

The only increases are at n = 32–100, where the old stable sort's scratch fits on the stack: at most 2 allocations and 1,336 B more. The full table (n = 8, 16, 32, 100, 1,000, 4,096, 10,000 × narrow and broad, for rank, cap and focus) is in the bench output.

**Timings.** These are indicative only: they were taken in a shared container that runs other jobs in parallel, and nothing is asserted on them. Commands:

- `cargo bench --bench issue_2614_partial_selection -- --warm-up-time 1 --measurement-time 1 --noplot`
- `cargo bench --bench issue_2614_enclosing -- --warm-up-time 1 --measurement-time 2 --noplot`

Environment: aarch64, 21 logical CPUs (`lscpu` reports no model name), rustc 1.99.1 (58cf8f9c3 2026-10-13), release (`bench`) profile. Each cell is criterion's median over 100 samples, and the [low, high] interval follows in brackets. The run below is at head.

| affected operation | reference | partial |
|---|---|---|
| rank_input_scores n=8 | 32.5 ns [32.4, 32.6] | 33.7 ns [33.6, 33.8] |
| rank_input_scores n=16 | 148.2 ns [147.6, 148.8] | 148.2 ns [147.3, 149.0] |
| rank_input_scores n=32 | 440.3 ns [440.1, 440.6] | 440.8 ns [440.0, 441.6] |
| rank_input_scores n=100 | 2.150 µs [2.116, 2.187] | 1.020 µs [1.014, 1.028] |
| rank_input_scores n=1,000 | 47.5 µs [47.4, 47.7] | 7.15 µs [7.12, 7.17] |
| rank_input_scores n=10,000 | 1.045 ms [1.044, 1.046] | 80.8 µs [80.2, 81.5] |
| fan_in_candidate_cap n=8 | 84.6 ns [84.0, 85.4] | 86.7 ns [86.3, 87.1] |
| fan_in_candidate_cap n=31 | 868.1 ns [863.6, 872.7] | 873.8 ns [869.5, 878.1] |
| fan_in_candidate_cap n=100 | 9.45 µs [9.42, 9.49] | 8.21 µs [8.14, 8.29] |
| fan_in_candidate_cap n=1,000 | 197.5 µs [195.7, 199.4] | 92.3 µs [90.3, 94.3] |
| fan_in_candidate_cap n=10,000 | 2.339 ms [2.313, 2.369] | 1.034 ms [1.020, 1.054] |
| focus narrow (10) n=8 | 687.4 ns [686.0, 688.8] | 641.7 ns [639.8, 644.1] |
| focus broad (n/2) n=8 | 301.2 ns [300.6, 301.9] | 349.2 ns [348.1, 350.3] |
| focus narrow (10) n=100 | 2.516 µs [2.511, 2.521] | 2.132 µs [2.126, 2.139] |
| focus broad (n/2) n=100 | 3.643 µs [3.633, 3.656] | 3.657 µs [3.652, 3.663] |
| focus narrow (10) n=1,000 | 41.0 µs [40.8, 41.2] | 20.5 µs [20.4, 20.6] |
| focus broad (n/2) n=1,000 | 52.9 µs [52.7, 53.1] | 49.5 µs [49.4, 49.5] |
| focus narrow (10) n=10,000 | 655.8 µs [654.2, 657.5] | 218.4 µs [216.7, 220.2] |
| focus broad (n/2) n=10,000 | 785.9 µs [782.2, 790.2] | 739.5 µs [735.4, 745.2] |
| select_top_k n=8, k=15 | 16.0 ns [15.9, 16.2] | 19.9 ns [19.8, 19.9] |
| select_top_k n=100, k=15 | 730.5 ns [727.1, 733.6] | 620.9 ns [619.5, 622.8] |
| select_top_k n=1,000, k=15 | 9.98 µs [9.97, 9.98] | 4.50 µs [4.48, 4.51] |
| select_top_k n=4,096, k=15 | 48.96 µs [48.77, 49.18] | 16.09 µs [16.06, 16.11] |
| select_top_k n=10,000, k=15 | 134.3 µs [134.1, 134.7] | 42.5 µs [42.3, 42.7] |
| select_top_k n=10,000, k=5,000 | 135.3 µs [134.7, 135.9] | 135.1 µs [134.6, 135.6] |

The full ranges for all ids, including every broad `select_top_k` size, are in the bench output. Residual regressions are at most about 48 ns (focus broad n=8, which takes the full-sort path in both). Two earlier runs of the same bench on previous versions of the helper are not repeated here. The first, before the `2 * k` cutoff, measured rank n=16 at 149 → 270 ns. The second, with a 6-allocation index extraction, measured rank n=32 at 427 → 610 ns. Both were fixed before this run.

**Enclosing workloads (production code only).** The "head" baseline was saved with `--save-baseline head2`. A copy of the tree with the pre-change `fan_in.rs` and `allocation.rs` swapped in then ran with `--baseline head2`. This pair was measured on the intermediate helper (the position index with the 6-allocation extraction), not the final one. The difference between them is only how the k kept items are moved out. Medians with criterion's change estimate:

| enclosing workload | head | pre-change | pre-change vs head [low, high] |
|---|---|---|---|
| fan_in_detection 8 inputs | 55.9 µs | 55.9 µs | +0.11 % [−0.23, +0.37] (no change) |
| fan_in_detection 64 | 258.7 µs | 253.7 µs | −1.28 % [−1.96, −0.70] |
| fan_in_detection 256 | 542.5 µs | 538.0 µs | −1.84 % [−2.23, −1.47] |
| fan_in_detection 1,024 | 1.676 ms | 1.679 ms | +0.19 % [−0.49, +0.79] (no change) |
| fan_in_detection 4,096 | 7.43 ms | 8.69 ms | +16.9 % [+13.3, +20.6] |
| fan_in_detection 10,000 | 18.57 ms | 19.42 ms | +4.58 % [+1.20, +8.19] |
| focus_enclosing narrow 100 | 44.7 µs | 48.8 µs | +9.70 % [+6.77, +12.6] |
| focus_enclosing broad 100 | 47.6 µs | 47.5 µs | +1.25 % [+0.15, +2.56] |
| focus_enclosing narrow 1,000 | 465.0 µs | 488.9 µs | +3.85 % [+2.32, +5.53] |
| focus_enclosing broad 1,000 | 493.8 µs | 490.8 µs | −0.11 % [−1.43, +1.10] (no change) |
| focus_enclosing narrow 10,000 | 5.58 ms | 5.41 ms | −2.98 % [−5.09, −0.92] |
| focus_enclosing broad 10,000 | 5.91 ms | 5.97 ms | +1.04 % [−1.50, +3.42] (no change) |

A positive change means pre-change is slower. The two runs were sequential on a busy machine, so single-digit differences are within its noise. The enclosing runs show no consistent regression, but they do not isolate the selection gain either: the selection is a small share of `detect_fan_in_candidates`, where the correlation pass over every input dominates.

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

- **partial** — Add deterministic Rust differential tests against the pre-change implementation kept in test or benchmark code — evidence: `tests/issue_2614_partial_selection.rs` against `tests/issue_2614_support/mod.rs` (verbatim pre-change `rank_input_scores`, candidate cap and `hierarchical_focus_selection` with `allocate_focus_budget`). Cases covered: NaN, ±inf, threshold equality, ± ties, duplicate keys, 0/14/15/16 inputs, missing scores, empty and uneven layers, zero and oversized quota, redistribution, and SplitMix64 seeded sweeps. Comparisons include f32 bit patterns — reviewer: partial — reason: evaluated pairs and candidate gains are only checked by `detect_full_equals_detect_on_reference_top_inputs`, which compares production on the full creature against production on the reference's top-15 restriction (one fixture, one seed). There is no pre-change copy of `detect_fan_in_candidates`. Since the review, that fixture was enlarged to 34 qualifying inputs, so it now reaches the partial path. The functions return no errors, so there are no errors to compare.
- **partial** — Add a reproducible release-mode Rust benchmark using synthetic fixtures — evidence: `benches/issue_2614_partial_selection.rs`, `benches/issue_2614_enclosing.rs`, the timings above — reviewer: partial — reason: allocations and peak memory are not measured, because the crate's own global allocator blocks a counting allocator. The enclosing fan-in sweep stops at 1,024 inputs, not 10,000. The fan-in limits are fixed constants, so only focus and `select_top_k` sweep narrow and broad limits.
- **partial** — Include the evidence in the PR — evidence: this summary's Evidence section — reviewer: partial — reason: the reviewer said it "cannot be judged from the diff, except the last clause" (Rust-only, public contracts preserved: met). The evidence is here, but the allocation and peak-memory figures it asks for are missing.
- **unrequested** — `MAX_FAN_IN_CANDIDATES` made `pub`, and new public `cap_fan_in_candidates` and `analysis::utils::top_k::select_top_k_by` — reviewer: unrequested — reason: needed so the integration tests and benches can drive the cap and the helper. Additive, and no existing contract changes.
- **unrequested** — the `select_top_k` bench group and comparator-call report — reviewer: unrequested — reason: deterministic work evidence that stands in for the allocation figures that could not be collected.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — An Assertion That Holds Either Way Is Not Coverage (fixtures below the partial-path threshold) — evidence: `tests/issue_2614_partial_selection.rs` — reason: fixed in this diff for `rank_duplicate_keys_keep_input_order` (now 40 items) and `cap_exact_ties_and_duplicate_keys_keep_input_order` (now 70). Also fixed for `detect_full_equals_detect_on_reference_top_inputs`: its fixture now has 34 qualifying inputs (above 2 × 15), and its positive control asserts that.
- **violation** — Guard wiring at the shipped entry point (`hierarchical_focus_selection` has no `src/` caller) — evidence: `src/focus/allocation.rs` — reason: required by #2614, which names this file and function. It is recorded under Undiscoverable Facts.
- **violation** — Do not make APIs public just for testing — evidence: `src/analysis/recommendation/fan_in.rs`, `src/analysis/utils/top_k.rs` — reason: required by #2614, which asks for a release-mode benchmark that measures the affected operation apart from its enclosing workload. Criterion benches in `benches/` are external crates and can reach only `pub` items. This follows the existing `pub` precedent of `rank_input_scores` and `MAX_INPUTS_PER_TARGET`.
- **violation** — PR summary file absent — evidence: `docs/archive/pr-summaries/pr-summary-2614.md` — reason: fixed in this diff.
- **clean** — Australian English; no line-number citations; no wall-clock assertions in tests; no new dependencies; no CI or workflow edits; AGENTS.md invariants untouched; every named test is in the diff. The reviewer found no rule marked "review only".

## Test Plan

- Added `tests/issue_2614_partial_selection.rs` (21 differential tests) and `tests/issue_2614_support/mod.rs` (pre-change references, SplitMix64, fixtures). Result at head: `cargo test -q --test issue_2614_partial_selection` passed, 21 of 21. These are refactor-parity tests, so they are expected to pass on the base code as well; they do not demonstrate a red-to-green change.
- Added unit tests in `src/analysis/utils/top_k.rs` (`keeps_earlier_item_among_equal_keys` takes the partial path with 7 items and k = 3; `k_at_least_len_returns_all_stably_sorted`; `k_zero_returns_empty`). `cargo test -q --lib top_k` passed.
- Existing suites: `cargo test -q --test issue_2181_fan_in_non_finite_correlation_ranking` passed (4), and `cargo test -q --test focus` passed (187). No existing test was edited.
- `docs/BENCHMARKS.md` lists both new suites, and the suite counts are corrected to 50 (the second count was already stale at 47). `cargo test -q --test issue_1685_doc_link_integrity` passed (9).
- `cargo clippy -q --all-targets --all-features -- -D warnings` was clean on the final head.
- Full `./quality.sh`: the first run failed in `issue_1685_doc_link_integrity` (missing BENCHMARKS.md rows), which is fixed above. The final run on the head passed: exit 0, 331 `test result: ok` lines, "All quality checks passed!".

Not done or not checked:

- Allocation counts and peak memory.
- An enclosing fan-in sweep above 1,024 inputs.
- Running the timings on a quiet machine.
