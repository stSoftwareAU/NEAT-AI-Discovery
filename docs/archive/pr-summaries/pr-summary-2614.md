## Summary

Replaces full `sort_by` + `truncate` with partial top-k selection in the fan-in input window (`rank_input_scores`), the final fan-in candidate cap (new `cap_fan_in_candidates`), and both hierarchical focus-selection passes (`src/focus/allocation.rs`). All four call one helper, `src/analysis/utils/top_k.rs::select_top_k_by`. Its results are identical to before, including ties: it breaks equal keys on original position, which reproduces what the old stable sort did. The helper selects over a vector of positions rather than copying the items. From n = 1,000 up it needs less peak heap than the old stable sort's scratch buffer. At n = 32–100 it adds up to 2 allocations and 1,336 B, where the old sort used its stack scratch and no heap. Allocation counts and peak heap are measured for the affected operation only, not for the enclosing workloads. Part of #2614.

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

**Enclosing workloads (production code only), on the final helper.** `issue_2614_enclosing` ran three times, back to back, against one baseline. (1) Head, saved with `--save-baseline head3`. (2) An A/A run: the same head build again with `--baseline head3`, which shows the machine's noise between identical code. (3) A copy of the tree with the pre-change `fan_in.rs` and `allocation.rs` swapped in, rebuilt and run with `--baseline head3`. Cells are criterion medians, and the change column is criterion's [low, median, high] estimate against head. A positive change means slower than head.

| enclosing workload | head | A/A rerun of head | pre-change |
|---|---|---|---|
| fan_in_detection 8 inputs | 55.9 µs | 55.7 µs, [−0.21, −0.08, +0.07] % | 58.0 µs, [+9.7, +18.9, +28.3] % |
| fan_in_detection 64 | 253.4 µs | 252.4 µs, [−0.69, −0.45, −0.25] % | 259.9 µs, [+8.7, +14.5, +20.7] % |
| fan_in_detection 256 | 531.1 µs | 529.9 µs, [−0.46, −0.28, −0.11] % | 542.2 µs, [+4.8, +8.0, +10.9] % |
| fan_in_detection 1,024 | 1.567 ms | 1.645 ms, [+4.7, +5.0, +5.3] % | 1.803 ms, [+13.8, +15.1, +16.6] % |
| fan_in_detection 4,096 | 6.034 ms | 6.551 ms, [+8.0, +8.6, +9.0] % | 7.852 ms, [+28.5, +30.1, +31.6] % |
| fan_in_detection 10,000 | 16.97 ms | 16.75 ms, [−3.6, −1.3, +1.0] % | 21.21 ms, [+21.8, +25.0, +28.4] % |
| focus_enclosing narrow 100 | 46.1 µs | 44.0 µs, [−7.7, −5.8, −4.0] % | 44.8 µs, [−6.1, −4.1, −2.3] % |
| focus_enclosing broad 100 | 47.4 µs | 46.2 µs, [−2.8, −1.8, −1.0] % | 45.9 µs, [−3.4, −2.4, −1.6] % |
| focus_enclosing narrow 1,000 | 451.3 µs | 446.4 µs, [−1.5, −1.0, −0.5] % | 468.3 µs, [+3.6, +4.2, +4.6] % |
| focus_enclosing broad 1,000 | 481.5 µs | 478.2 µs, [−0.4, +0.0, +0.4] % | 482.9 µs, [+0.4, +0.8, +1.2] % |
| focus_enclosing narrow 10,000 | 4.771 ms | 4.829 ms, [+0.4, +1.2, +2.0] % | 5.940 ms, [+22.8, +24.5, +26.3] % |
| focus_enclosing broad 10,000 | 5.294 ms | 5.383 ms, [+0.8, +1.7, +2.5] % | 6.980 ms, [+28.7, +31.9, +35.4] % |

The A/A run moves by up to ±8.6 % with identical code, so differences that size mean nothing here. Pre-change is slower than head on every fan-in size, by 8–30 %. That includes 8 inputs, where both versions take the same full-sort path, so part of that gap is machine load in the third run rather than the change. The large-n gaps (+25 % at 10,000 inputs and at focus 10,000) are well beyond the A/A noise and point the same way as the operation-level numbers, but one run on a shared machine does not establish them. Small focus workloads (n = 100) show no regression beyond the A/A noise.

An earlier pair, measured on an intermediate helper (the position index with a 6-allocation extraction), is superseded by this one.

Owner step: repeat the bench pair on a quiet machine to confirm the indicative gains.

```mermaid
flowchart LR
    A[items] --> B{len at most 2k}
    B -- yes --> C[stable sort, truncate k]
    B -- no --> D[positions 0..n, select_nth by key then position]
    D --> E[truncate k, sort kept positions, move items out]
    C --> F[top k, old order]
    E --> F
```

## Follow-up: closing the open evidence gaps

PR #2619 merged the change but left three gaps, so #2614 stayed open. This follow-up adds evidence only; production code is unchanged.

- **Redistribution path test.** `focus_redistribution_second_pass_takes_partial_path` in `tests/issue_2614_partial_selection.rs` builds two layers (100 neurons and 1), so the second, redistribution pass ranks a pool of 98 for 1 slot (above `2 * k`) with scores that are not already in order. It asserts those two preconditions, then compares every allocation strategy with the pre-change reference.
- **Peak memory for the enclosing workloads.** `benches/issue_2614_enclosing.rs` now prints a `PEAK` line per workload before timing: the rise in the process's resident-set high-water mark during one untimed call, read through `benches/support/peak_rss.rs` (the same helper #2615's benches use). Allocation counts remain impossible for these workloads, because the library's own `#[global_allocator]` rules out a counting one.
- **Repeated, interleaved before/after.** Two binaries of `issue_2614_enclosing` were built once each: head, and the same tree with the pre-#2619 `fan_in.rs` and `allocation.rs` swapped in. They then ran alternately, head then pre-change, six times, with `--warm-up-time 1 --measurement-time 3 --noplot`. Environment: x86_64, Intel(R) Xeon(R) Processor @ 2.80GHz, 4 logical CPUs, rustc 1.99.0 (b940084d7 2026-09-28), release (`bench`) profile, shared container. Comparing pairs run back to back cancels most of the load drift that spoiled the single run above. A ratio above 1 means pre-change was slower.

| enclosing workload | head median of 6 | pre-change median of 6 | pre-change / head per pair | median ratio | head faster in |
|---|---|---|---|---|---|
| fan_in_detection/8 | 97.3 µs | 96.9 µs | 1.00, 1.01, 1.00, 0.97, 0.99, 1.01 | 1.00 | 3 of 6 |
| fan_in_detection/64 | 438.7 µs | 440.0 µs | 1.02, 1.01, 1.00, 1.01, 0.98, 1.00 | 1.01 | 4 of 6 |
| fan_in_detection/256 | 932.0 µs | 943.7 µs | 1.07, 1.03, 1.01, 1.01, 1.00, 1.01 | 1.01 | 5 of 6 |
| fan_in_detection/1024 | 3.356 ms | 3.275 ms | 1.01, 0.90, 1.00, 0.93, 0.95, 1.07 | 0.98 | 3 of 6 |
| fan_in_detection/4096 | 14.495 ms | 16.756 ms | 1.08, 0.95, 1.27, 1.17, 1.16, 1.11 | 1.14 | 5 of 6 |
| fan_in_detection/10000 | 39.441 ms | 41.624 ms | 1.03, 0.86, 1.24, 1.04, 1.08, 1.08 | 1.06 | 5 of 6 |
| focus_enclosing/narrow/100 | 77.4 µs | 77.3 µs | 0.99, 0.99, 1.01, 0.99, 1.00, 1.03 | 1.00 | 3 of 6 |
| focus_enclosing/broad/100 | 80.8 µs | 79.8 µs | 0.97, 0.98, 0.99, 0.98, 1.00, 0.99 | 0.98 | 0 of 6 |
| focus_enclosing/narrow/1000 | 752.6 µs | 773.5 µs | 1.00, 1.03, 1.03, 1.02, 1.03, 1.06 | 1.03 | 5 of 6 |
| focus_enclosing/broad/1000 | 806.9 µs | 801.8 µs | 0.99, 1.00, 0.99, 0.98, 0.99, 1.00 | 0.99 | 2 of 6 |
| focus_enclosing/narrow/10000 | 11.043 ms | 11.302 ms | 1.14, 1.06, 1.01, 0.93, 1.24, 0.91 | 1.03 | 4 of 6 |
| focus_enclosing/broad/10000 | 12.091 ms | 11.597 ms | 1.09, 1.02, 0.96, 0.89, 1.08, 0.86 | 0.99 | 3 of 6 |

| workload | head peak KiB (min–max of 6) | pre-change peak KiB (min–max of 6) |
|---|---|---|
| fan_in_detection/8 | 72–76 | 12–140 |
| fan_in_detection/64 | 0–0 | 0–0 |
| fan_in_detection/256 | 200–204 | 216–216 |
| fan_in_detection/1024 | 792–792 | 856–856 |
| fan_in_detection/4096 | 2680–2844 | 3048–3172 |
| fan_in_detection/10000 | 7472–7628 | 8224–8400 |
| focus_enclosing/narrow/100 | 0–120 | 0–64 |
| focus_enclosing/broad/100 | 0–0 | 0–0 |
| focus_enclosing/narrow/1000 | 0–0 | 0–0 |
| focus_enclosing/broad/1000 | 0–0 | 0–0 |
| focus_enclosing/narrow/10000 | 0–0 | 0–0 |
| focus_enclosing/broad/10000 | 0–0 | 0–0 |

Reading: fan-in detection is faster at 4,096 inputs (median 14 %, head faster in 5 of 6 pairs) and 10,000 inputs (6 %, 5 of 6), and needs about 10 % less peak memory there (7.5 MB against 8.3 MB at 10,000). Below that, and for focus selection at every size, the two are level: medians within 3 % and no consistent direction, except focus broad at n = 100, where head was 1 to 3 % slower in all six pairs (about 1 µs of 80 µs). That workload takes the full-sort path in both versions, so the cost is the helper's extra call and length check. Focus selection's peak memory reads 0 KiB for both at most sizes: the layer computation reuses memory freed earlier in the process, so a page-granular high-water mark cannot separate them. The earlier single run's +24 to +32 % at the largest sizes was mostly machine load; the paired runs show a smaller, steady gain for fan-in and none for focus, whose function has no production caller (see Undiscoverable Facts).

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **partial** — Add deterministic Rust differential tests against the pre-change implementation kept in test or benchmark code — evidence: `tests/issue_2614_partial_selection.rs` (25 tests) against `tests/issue_2614_support/mod.rs` (pre-change rank, cap and focus selection) and `tests/issue_2614_support/fan_in_pre_change.rs` (the Develop `detect_fan_in_candidates`; the reviewer checked only paths and imports differ). `detect_differential_*` covers evaluated pairs and candidate gains as bit patterns over 0/14/15/16/31/34/100/300 inputs and 24 fixed seeds — reviewer: partial — reason: the existing suite was not shown passing on the final helper (only `issue_2181…`, `focus` and `issue_1685…` were re-run after the last code change), and no test asserts that focus redistribution takes the partial path. Since the review, the full `cargo test` suite passed on the final helper (see Test Plan). The redistribution gap is closed by `focus_redistribution_second_pass_takes_partial_path` (see Follow-up).
- **partial** — Add a reproducible release-mode Rust benchmark using synthetic fixtures — evidence: `benches/issue_2614_partial_selection.rs`, `benches/issue_2614_allocations.rs`, `benches/issue_2614_enclosing.rs` (fan-in 8–10,000 inputs, focus 100–10,000 at narrow and broad limits) — reviewer: partial — reason: allocations and peak memory are reported for the affected operation only, not the enclosing workloads (an out-of-process max-RSS measurement was not tried), and the enclosing pre-change run was done once, not interleaved, with its same-path control moving +18.9 %.
- **partial** — Include the evidence in the PR — evidence: this summary's Evidence and Test Plan sections; the `src/` diff is Rust-only and leaves existing signatures unchanged — reviewer: partial — reason: a reproducible benefit on representative workloads is not shown. The fan-in 10,000 gain (+25.0 %) overlaps the run's same-path drift (+18.9 %), and the focus gain is on a function with no `src/` caller. The reviewer's overstatement finding (peak-heap claim in the Summary) was fixed after the review.
- **unrequested** — `MAX_FAN_IN_CANDIDATES` made `pub`, new public `cap_fan_in_candidates`, and new public module `analysis::utils::top_k` with `select_top_k_by` — reviewer: unrequested — reason: needed so the integration tests and benches can drive the cap and the helper. Additive, and no existing contract changes.
- **unrequested** — the `select_top_k` bench group and comparator-call report — reviewer: unrequested — reason: deterministic work evidence beyond the named operations.
- **unrequested** — `docs/BENCHMARKS.md` suite counts unified at 51 (they previously disagreed, 48 and 47) — reviewer: unrequested — reason: the doc-link integrity test requires the count to match the registered benches.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — An Assertion That Holds Either Way Is Not Coverage (fixtures below the partial-path threshold) — evidence: `tests/issue_2614_partial_selection.rs` — reason: fixed in this diff for `rank_duplicate_keys_keep_input_order` (now 40 items) and `cap_exact_ties_and_duplicate_keys_keep_input_order` (now 70). Also fixed for `detect_full_equals_detect_on_reference_top_inputs`: its fixture now has 34 qualifying inputs (above 2 × 15), and its positive control asserts that.
- **violation** — Guard wiring at the shipped entry point (`hierarchical_focus_selection` has no `src/` caller) — evidence: `src/focus/allocation.rs` — reason: required by #2614, which names this file and function. It is recorded under Undiscoverable Facts.
- **violation** — Do not make APIs public just for testing — evidence: `src/analysis/recommendation/fan_in.rs`, `src/analysis/utils/top_k.rs` — reason: required by #2614, which asks for a release-mode benchmark that measures the affected operation apart from its enclosing workload. Criterion benches in `benches/` are external crates and can reach only `pub` items. This follows the existing `pub` precedent of `rank_input_scores` and `MAX_INPUTS_PER_TARGET`.
- **violation** — PR summary file absent — evidence: `docs/archive/pr-summaries/pr-summary-2614.md` — reason: fixed in this diff.
- **clean** — Australian English; no line-number citations; no wall-clock assertions in tests; no new dependencies; no CI or workflow edits; AGENTS.md invariants untouched; every named test is in the diff. The reviewer found no rule marked "review only".

## Test Plan

- Added `tests/issue_2614_partial_selection.rs` (25 differential tests), `tests/issue_2614_support/mod.rs` (pre-change references, SplitMix64, fixtures) and `tests/issue_2614_support/fan_in_pre_change.rs` (the Develop `detect_fan_in_candidates` with its private helpers, paths changed only). Result at head: `cargo test -q --test issue_2614_partial_selection` passed, 25 of 25. These are refactor-parity tests, so they are expected to pass on the base code as well; they do not demonstrate a red-to-green change.
- The four `detect_differential_*` tests compare every field of every candidate, with each float as its bit pattern: 0/14/15/16/31/34/100/300 qualifying inputs, a multi-target fixture that reaches the cap's partial path (at least 93 candidates before the cap), a hand-built fixture for threshold equality, ± ties, duplicates, NaN/±inf and missing records, and 24 fixed seeds. The agent that wrote them ran the detect tests 300 times without a failure. They guard against hash-map sample order changing a 32-bit float sum.
- Added unit tests in `src/analysis/utils/top_k.rs` (`keeps_earlier_item_among_equal_keys` takes the partial path with 7 items and k = 3; `k_at_least_len_returns_all_stably_sorted`; `k_zero_returns_empty`). `cargo test -q --lib top_k` passed on the final helper.
- Existing suites on the final helper: `cargo test -q --test issue_2181_fan_in_non_finite_correlation_ranking` passed (4), `cargo test -q --test focus` passed (187), and `cargo test -q --test issue_1685_doc_link_integrity` passed (9). No existing test was edited.
- `docs/BENCHMARKS.md` lists all three new suites, and the suite counts are 51.
- `cargo clippy -q --all-targets --all-features -- -D warnings` was clean on the final helper.
- Full `./quality.sh` last passed before the commit that rewrote the helper's extraction and added the detect tests. On the final helper, `cargo test -q --no-fail-fast` (the whole existing suite: unit, integration and doc tests) passed: exit 0, 331 `test result: ok` lines, none failed. The worker re-runs `./quality.sh` on the head.

Not done or not checked:

- Allocation counts for the enclosing workloads (`detect_fan_in_candidates`, focus selection). The crate's private global allocator blocks a counting allocator in any binary that links it. Peak memory for them is now reported (see Follow-up).
- Running the timings on a quiet machine. The follow-up's six interleaved pairs replace the single before/after run.

Follow-up checks:

- `cargo test -q --test issue_2614_partial_selection` passed, 26 of 26, including the new redistribution test.
- `cargo bench --bench issue_2614_enclosing --no-run` builds on head and on the pre-change tree.
