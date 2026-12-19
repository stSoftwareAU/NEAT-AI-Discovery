# PR Summary — Issue #2616

## Summary

The redundant-path scan's fan-in cap no longer sorts every valid path. A new
private helper, `select_redundant_path_fan_in` in
`src/analysis/detection/redundant_path.rs`, partitions the valid paths with
`select_nth_unstable_by` on descending `|existing_weight|` (`f32::total_cmp`)
then ascending original index. It then truncates to `MAX_REDUNDANT_PATH_FAN_IN`
(64) and sorts the survivors back into original index order before the pair
loop. The pair loop, its per-pair deadline check and the candidate ceiling are
unchanged. The survivors are exactly those the old stable sort kept, in the same
order. Allocation and peak-memory figures are not measured, and the production
pair order is checked only indirectly. Part of #2616.

## Spec

### Intent and Rationale

- A full O(P log P) stable sort was run only to find the top 64 of P paths. A
  partition is O(P) on average. With random weights the selection step is
  1.6×–6× faster at every fan-in measured (65 to 100,000).
- The index tie-break turns the comparator into a total order, so the partition
  keeps the same set as the old stable sort, whose input was already in index
  order. This holds for NaN, ±infinity and exact ties too.

### Essential Design Decisions

- The helper is private. Head selection is benchmarked through the existing
  public `detect_redundant_paths_with_deadline` with an already-elapsed
  deadline (`Some(SystemTime::UNIX_EPOCH)`). The scan filters and ranks, then
  its first pair-loop deadline check stops it before any pair is evaluated.
  This slightly overstates head's cost, so the comparison is conservative.
- A threshold variant was tried and rejected. It partitioned a contiguous
  `f32` copy of the magnitudes, then kept the stronger paths and the earliest
  ties in one in-order pass, so no final sort was needed. On tied weights at
  100,000 paths it took 815 µs, against 587 µs pre-change and 566 µs for the
  shipped comparator. It also allocated a key array. The shipped design is the
  one the issue names.
- Tied weights are the known trade-off. With only two magnitudes, the
  pre-change stable sort is already fast, so head is level to 11% slower there
  (see Evidence). Evolved weights are continuous, so the random sweep is the
  representative workload, and there head wins at every size.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@4ed4e1e0605f — since 2026-12-17T23:21:45Z (issue opened) — 0 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: **actionable**.
- The new in-crate test module adds a file under `src/analysis/detection`.
  `tests/issue_2154_chunk_08a_finalisation.rs`,
  `tests/issue_2280_chunk_08a_ledger_scaffold.rs` and
  `tests/issue_2282_chunk_08a_graph_sweep.rs` pin that directory's file
  set and capacity-grep figure against
  `docs/audits/security-sweep-chunk-08a-detection-neuron.md`. Following the
  #2374 precedent for `redundant_path_deadline_tests.rs`, the ledger gains a
  row and a `#2616` reconciliation: 57 files, capacity figure 102, of which 87
  are production rows and 15 are test-only hits.
- During the baseline run the pre-change `redundant_path.rs` was temporarily
  swapped in, and a periodic worker WIP snapshot committed it. Commit
  `832c7e6` restores the head file. The "before" baseline was taken on the
  true pre-change source.
- Benchmarks ran on a shared aarch64 Linux VM: 21 cores visible, 54 GiB RAM,
  CPU model not reported. Toolchain: rustc 1.99.1 (58cf8f9c3 2026-10-13), cargo
  1.99.1, Criterion 0.8, release profile (`opt-level = 3`, `lto = "fat"`,
  `codegen-units = 1`).

## Evidence

Purely backend Rust; no UI file is touched. Correctness evidence is the
differential test module. All timings below were taken on a **shared, parallel
host** and are **indicative only**. Nothing asserts on them, and no timing runs
in CI.

**Commands**

```bash
# Affected operation (pre-change verbatim copy vs head) and pair evaluation alone
cargo bench --bench issue_2616_redundant_path_selection
# Enclosing workload, before/after via Criterion baselines (this bench uses only base API)
git checkout 4ed4e1e -- src/analysis/detection/redundant_path.rs
cargo bench --bench issue_2616_redundant_path_enclosing -- --save-baseline before
git checkout HEAD -- src/analysis/detection/redundant_path.rs
cargo bench --bench issue_2616_redundant_path_enclosing -- --baseline before
```

Fixtures come from fixed-seed SplitMix64 in `benches/issue_2616_support/mod.rs`.
Each valid path has 40 samples. One invalid path (10 samples) follows every 7
valid ones. Criterion settings are 20 samples, 1 s warm-up and 3 s
measurement. Intervals are Criterion's 95% confidence bounds.

**Filtering and ranking alone** (`issue_2616_selection`). Final run, with head
timed through the public scan and an elapsed deadline:

| fan-in (valid) | random: pre-change | random: head | tied: pre-change | tied: head |
|---|---|---|---|---|
| 65 | 913 ns [912, 915] | 592 ns [589, 595] | 666 ns [662, 672] | 637 ns [634, 640] |
| 80 | 1.150 µs | 613 ns | 631 ns | 662 ns |
| 256 | 2.781 µs | 1.356 µs | 1.029 µs | 1.009 µs |
| 1,024 | 10.97 µs | 3.08 µs | 3.07 µs | 3.42 µs |
| 10,000 | 189.1 µs [186.6, 191.4] | 45.3 µs [45.1, 45.5] | 52.4 µs | 54.3 µs |
| 100,000 | 2.955 ms [2.944, 2.973] | 491 µs [488, 494] | 558 µs [554, 562] | 590 µs [588, 592] |

An earlier run called the helper directly, while it was still public. It gave
the same picture: random 908 ns → 532 ns at 65 and 2.99 ms → 477 µs at
100,000; tied 3.09 → 3.37 µs at 1,024, 53.7 → 63.2 µs at 10,000 and
559 → 566 µs at 100,000.

**Pair evaluation alone** (`issue_2616_pair_evaluation`, exactly 64 valid paths,
so the cap never fires): random 193.4 µs [193.1, 193.9], tied 181.4 µs
[181.0, 181.9]. Pair evaluation dominates the scan until fan-in reaches about
10,000.

**Enclosing workload** (`issue_2616_enclosing`, whole
`detect_redundant_paths_with_deadline`, Criterion change against the pre-change
baseline):

| fan-in | random | tied |
|---|---|---|
| 65 | +1.8% [+1.6, +2.0] | +1.0% [+0.9, +1.2] |
| 256 | +1.4% [+1.2, +1.5] | +0.8% [+0.7, +0.9] |
| 1,024 | −1.9% [−2.1, −1.7] | +1.2% [+1.0, +1.3] |
| 10,000 | **−38.7%** [−39.1, −38.3] (399 → 243 µs) | +4.2% [+1.0, +7.5] |
| 100,000 | **−77.6%** [−77.7, −77.5] (3.18 ms → 716 µs) | +3.8% [+2.9, +4.6] |

A pre-change-against-pre-change run of the same bench (A/A noise) moved by
−1.6% to +2.8%, including +2.8% at tied/100,000. The ±1–2% at 65–1,024 is
within code-layout noise: the selection step there is faster at head, and it
is under 1% of the scan.

**Allocations.** Not measured. Both versions allocate the same `valid_paths`
`Vec`. The pre-change `sort_by` is a stable sort, which per the std
documentation allocates a scratch buffer. Head uses only `select_nth_unstable_by`
and `sort_unstable_by_key`, which work in place. That comparison is
documentation-based, not counted.

Owner step: repeat the two enclosing-bench commands above on a quiet machine to
confirm the before/after timings.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **partial** — Add deterministic Rust differential tests against the pre-change implementation kept in test or benchmark code. Test fan-in just below, at and above the cap, equal magnitudes of opposite signs, repeated weights, invalid paths and empty input. Compare retained indices, pair visitation order, emitted candidates and truncation reasons with no deadline and deterministic simulated cutoffs. Compare complete ordered results and errors exactly, including floating-point bit patterns wherever applicable. Use fixed seeds and identical inputs, worker counts and backend. Run the existing suite. — evidence: `src/analysis/detection/redundant_path_selection_tests.rs` (`fan_in_below_at_and_above_the_cap_matches_reference`, `equal_magnitudes_of_opposite_signs_match_reference`, `repeated_weights_keep_the_earliest_indices`, `heavy_invalidity_above_the_cap_matches_reference`, `empty_and_single_path_inputs_match_reference`, `simulated_deadline_cutoffs_match_reference`) — reviewer: partial — reason: the production pair order is checked only through the pair count, the identical retained order and the unchanged loop, because the public `on_pair` callback takes no arguments; the simulated cutoffs use one above-cap fixture
- **partial** — Add a reproducible release-mode Rust benchmark using synthetic fixtures. Sweep near-cap to very high fan-in with random and tied weights. Separate filtering and ranking time from pair evaluation. Report the command, hardware, toolchain, repeated before/after timings with variability, allocations and peak memory. Measure the affected operation and its enclosing workload separately. Keep wall-clock thresholds out of CI. — evidence: `benches/issue_2616_redundant_path_selection.rs`, `benches/issue_2616_redundant_path_enclosing.rs`, Evidence section above — reviewer: partial — reason: allocation counts and peak memory are not measured, because the crate's `#[global_allocator]` (`TrackingAlloc`) tracks only live bytes and blocks a counting allocator in benches; the timings are from a shared host
- **met** — Include the evidence in the PR. Only retain changes with a reproducible benefit and no material regression on representative workloads. If the experiment loses, record the result and keep existing behaviour. Keep the change in Rust and preserve existing public contracts. — evidence: Evidence section above; `src/analysis/detection/redundant_path.rs` — reviewer: partial — reason: the reviewer could not see the PR evidence. The benefit reproduced across two selection runs and the enclosing run (random −39% at 10,000 and −78% at 100,000). Tied-weight changes are +1% to +11% on selection and +4% on the scan, close to the +2.8% A/A noise. The losing threshold variant is recorded. Only Rust changed, and no public signature changed or was added.
- **unrequested** — chunk-08a audit ledger row and `#2616` reconciliation, plus `EXPECTED_FILE_COUNT` and `ROW_COUNT` 56 → 57 and a `TEST_ONLY_ROWS` entry in the three ledger tests — reviewer: unrequested — reason: forced by the new in-crate test file under `src/analysis/detection`, which those tests pin
- **unrequested** — `docs/BENCHMARKS.md` suite count 48 → 50 and two suite rows — reviewer: unrequested — reason: the docs owed for the two new benchmark suites

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — CONTRIBUTING.md "Do not make APIs public just for testing": `select_redundant_path_fan_in` was `pub` only for the bench — evidence: `src/analysis/detection/redundant_path.rs:121` — reason: fixed in this diff (the helper is private; the bench times head selection through the public scan with an elapsed deadline)
- **violation** — CONTRIBUTING.md benchmarks "Must not: Verify correctness": the selection bench asserted that the old and new selections agreed — evidence: `benches/issue_2616_redundant_path_selection.rs:57` — reason: fixed in this diff (every assert removed; the differential tests own correctness)
- **violation** — CONTRIBUTING.md PR Summary File: the summary was missing at review time — evidence: `docs/archive/pr-summaries/pr-summary-2616.md` — reason: fixed in this diff
- **clean** — forward-only and atomic-record invariants untouched; no dead levers or config surface; `.github/workflows/ci.yml` untouched; review-enforced rules checked: no Mermaid with a bare `;`, Australian English, code cited by symbol rather than line number. `#[serial]` is on the deadline-override test. Positive preconditions are pinned. The edited `EXPECTED_FILE_COUNT` still fails without the new file on disk, as its path-set check does.

## Test Plan

- Added `src/analysis/detection/redundant_path_selection_tests.rs`, an in-crate module wired in by `#[path]`. It keeps the pre-change selection and the scan verbatim from `4ed4e1e`; the reference scan's `on_pair` also reports the two original indices. It compares head against that reference on:
  - retained indices, `paths_skipped` and the pair sequence and count;
  - every candidate field as bit patterns (`to_bits`), in order, and `truncation`;
  - fan-in of 63, 64, 65, 200 and 1,000, with random and tied weights;
  - opposite-sign ties, repeated weights, heavy invalidity, all-invalid, one valid path, empty input, single path, NaN and ±infinity;
  - the candidate ceiling, and deadline cutoffs after 0, 1, 7, 100 and 2,015 pairs, using `DeadlineOverrideGuard` with a fixed sequence.
- Literal expectations independent of the reference:
  - `opposite_sign_tie_at_the_top_keeps_both_and_the_earliest_of_the_rest` expects indices `0..64` and 2 skipped.
  - `repeated_weights_keep_the_earliest_indices` expects `0..64`.
  - The cutoff test expects `DeadlinePassed` with exactly k pairs, and `CandidateCeiling` at 2,015.
  - This is a refactor, so these tests also pass on the pre-change code. They prove the output is unchanged, not that a bug was fixed.
- Edited `tests/issue_2154_chunk_08a_finalisation.rs`: `EXPECTED_FILE_COUNT` 56 → 57. Edited `tests/issue_2280_chunk_08a_ledger_scaffold.rs`: `ROW_COUNT` 56 → 57, the new file added to the `graph` section list, and `files_swept_has_exactly_56_rows` renamed to `files_swept_has_exactly_57_rows`. Edited `tests/issue_2282_chunk_08a_graph_sweep.rs`: the new file added to `TEST_ONLY_ROWS`, which takes the graph-section row count from 11 to 12. The old values are obsolete because the directory now holds 57 `.rs` files and the graph section gained one test-only row. All three tests still require the ledger and the on-disk path set to match exactly, so no assertion was removed.
- Existing suites run on the head code:
  - `cargo test --lib analysis::detection::redundant_path`: 24 passed.
  - `cargo test --test issue_2374_redundant_path_scan_bounds --test issue_2374_redundant_path_pair_scan`: 1 + 8 passed.
  - All eight `tests/issue_*_chunk_08a_*.rs` targets: 56 passed.
  - `cargo clippy --lib --tests --benches -- -D warnings` and `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --lib`: clean.
- Full gate on head `c1a6610`: `./quality.sh < /dev/null` passed (exit 0, "All quality checks passed!", 330 `test result: ok` lines). Earlier runs failed on the three chunk-08a ledger tests above, which are now updated.
