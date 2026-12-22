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
order, and the pair visitation order is unchanged. Differential tests against a
verbatim pre-change copy, and benches for time, peak heap and allocator call
counts, back the change.

Part of #2616

Acceptance criterion 1 is delivered in part: the full pair-visitation
comparison remains open (see Acceptance Criteria), so the issue stays open.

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
  deadline (`Some(SystemTime::UNIX_EPOCH)`), which filters and ranks, then
  stops at the first pair-loop deadline check. The benches use only API that
  exists on the base, so they also run against the pre-change
  `redundant_path.rs` for like-for-like "before" figures.
- Production's pair order is recovered without changing the public `on_pair`
  callback, which takes no arguments: the test steps a simulated deadline
  cutoff one pair at a time on fixtures where every pair emits a candidate,
  and diffs the candidate sets. The candidate ceiling (256) bounds this to the
  first 255 pairs; beyond that, pair counts and outputs are compared.
- A threshold variant was tried and rejected. It partitioned a contiguous
  `f32` copy of the magnitudes, then kept the stronger paths and the earliest
  ties in one in-order pass. On tied weights at 100,000 paths it took 815 µs,
  against 587 µs pre-change and 566 µs for the shipped comparator, and it
  allocated a key array.
- Tied weights are the known trade-off. With only two magnitudes the
  pre-change stable sort is already fast, so head is level to 11% slower there
  on selection time and +1% to +4% on the whole scan. Evolved weights are
  continuous, so the random sweep is the representative workload, and there
  head wins at every size.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@4ed4e1e0605f — since 2026-12-17T23:21:45Z (issue opened) — 0 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: **actionable**.
- The crate's `#[global_allocator]` (`TrackingAlloc`) exposes only live bytes,
  and a bench cannot install a second global allocator. Allocator call counts
  therefore come from glibc's `mtrace()`, enabled by preloading
  `libc_malloc_debug.so.0` (glibc 2.41 on the host). No valgrind or heaptrack
  is installed.
- The worker's periodic WIP snapshot twice committed the pre-change
  `redundant_path.rs` while it was checked out for a "before" bench run
  (`e26db5e`, `3f643ea`); `832c7e6` and `1105ee9` put the head file back. The
  head tree matches the tested change.
- Benchmarks ran on a shared aarch64 Linux VM: 21 cores visible, 54 GiB RAM,
  CPU model not reported. Toolchain: rustc 1.99.1 (58cf8f9c3 2026-10-13), cargo
  1.99.1, Criterion 0.8, release profile (`opt-level = 3`, `lto = "fat"`,
  `codegen-units = 1`).

## Evidence

Purely backend Rust; no UI file is touched. Correctness evidence is the
differential test module. All timings below were taken on a **shared, parallel
host** and are **indicative only**. Nothing asserts on them, and no timing runs
in CI. Allocator call counts are deterministic (identical in all three traced
runs of every row).

**Commands**

```bash
# Affected operation (pre-change verbatim copy vs head) and pair evaluation alone
cargo bench --bench issue_2616_redundant_path_selection
# Peak heap bytes and allocator call counts (counts need glibc's malloc debug library)
LD_PRELOAD=libc_malloc_debug.so.0 MALLOC_TRACE=/tmp/issue_2616_mtrace.log \
  cargo bench --bench issue_2616_redundant_path_memory
# Enclosing workload, before/after via Criterion baselines (this bench uses only base API)
git checkout 4ed4e1e -- src/analysis/detection/redundant_path.rs
cargo bench --bench issue_2616_redundant_path_enclosing -- --save-baseline before
git checkout HEAD -- src/analysis/detection/redundant_path.rs
cargo bench --bench issue_2616_redundant_path_enclosing -- --baseline before
# "Before" peak heap and call counts: run the memory bench with the base file checked out
```

Fixtures come from fixed-seed SplitMix64 in `benches/issue_2616_support/mod.rs`.
Each valid path has 40 samples. One invalid path (10 samples) follows every 7
valid ones. Criterion settings are 20 samples, 1 s warm-up and 3 s
measurement. Intervals are Criterion's 95% confidence bounds.

**Filtering and ranking alone** (`issue_2616_selection`, head timed through the
public scan with an elapsed deadline):

| fan-in (valid) | random: pre-change | random: head | tied: pre-change | tied: head |
|---|---|---|---|---|
| 65 | 913 ns [912, 915] | 592 ns [589, 595] | 666 ns [662, 672] | 637 ns [634, 640] |
| 80 | 1.150 µs | 613 ns | 631 ns | 662 ns |
| 256 | 2.781 µs | 1.356 µs | 1.029 µs | 1.009 µs |
| 1,024 | 10.97 µs | 3.08 µs | 3.07 µs | 3.42 µs |
| 10,000 | 189.1 µs [186.6, 191.4] | 45.3 µs [45.1, 45.5] | 52.4 µs | 54.3 µs |
| 100,000 | 2.955 ms [2.944, 2.973] | 491 µs [488, 494] | 558 µs [554, 562] | 590 µs [588, 592] |

An earlier repeat that called the helper directly gave the same picture:
random 908 ns → 532 ns at 65 and 2.99 ms → 477 µs at 100,000; tied
3.09 → 3.37 µs at 1,024, 53.7 → 63.2 µs at 10,000 and 559 → 566 µs at 100,000.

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

**Allocator call counts per call** (`issue_2616_redundant_path_memory`, glibc
`mtrace`, before = the same bench run with the pre-change `redundant_path.rs`).
Random and tied weights gave identical counts; frees equal allocations in
every row, and realloc counts (the `collect` growing) are identical before and
after.

| n | pre-change copy | scan stopped before pairs: before → head | whole scan: before → head |
|---|---|---|---|
| 65 | 1 | 2 → 2 | 1,027 → 1,027 |
| 256 | 1 | 2 → 2 | 1,027 → 1,027 |
| 1,024 | 2 | 3 → **2** | 1,028 → **1,027** |
| 10,000 | 2 | 3 → **2** | 1,028 → **1,027** |
| 100,000 | 2 | 3 → **2** | 1,028 → **1,027** |

The stopped scan's count includes the `candidates` `Vec::with_capacity(64)`.
The one call head saves is the stable sort's heap scratch buffer, which the
pre-change `sort_by` needs once its scratch outgrows the 4 KB stack buffer
(between 256 and 1,024 paths). `select_nth_unstable_by` and
`sort_unstable_by_key` are `core::slice` methods and never allocate.

**Peak heap memory** (`issue_2616_redundant_path_memory`): peak live bytes
above baseline from the crate's tracking allocator, read by a spinning sampler
thread (a lower bound), 5 runs per row; min, median and max were identical in
every row. Random weights shown; tied differs by under 0.5 KB on the whole scan
and not at all elsewhere.

| n | pre-change copy | scan stopped before pairs: before → head | whole scan: before → head |
|---|---|---|---|
| 65 | 2,048 | 9,728 → 9,728 | 135,444 → 135,444 |
| 256 | 4,096 | 11,776 → 11,776 | 137,894 → 137,894 |
| 1,024 | 32,768 | 32,768 → **24,064** | 150,400 → 150,400 |
| 10,000 | 422,144 | 422,144 → **269,824** | 422,144 → **396,660** |
| 100,000 | 3,697,152 | 3,697,152 → **2,104,832** | 3,697,152 → **2,232,131** |

The stopped scan's figures include the 7,680 B `candidates` capacity
(64 × 120 B). The head figures come from the earlier run of the same bench and
the before figures from this run with the base file checked out; both were
stable across all five runs.

Owner step: repeat the two enclosing-bench commands above on a quiet machine to
confirm the before/after timings.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **partial** — Add deterministic Rust differential tests against the pre-change implementation kept in test or benchmark code. Test fan-in just below, at and above the cap, equal magnitudes of opposite signs, repeated weights, invalid paths and empty input. Compare retained indices, pair visitation order, emitted candidates and truncation reasons with no deadline and deterministic simulated cutoffs. Compare complete ordered results and errors exactly, including floating-point bit patterns wherever applicable. Use fixed seeds and identical inputs, worker counts and backend. Run the existing suite. — evidence: `src/analysis/detection/redundant_path_selection_tests.rs` (`fan_in_below_at_and_above_the_cap_matches_reference`, `equal_magnitudes_of_opposite_signs_match_reference`, `repeated_weights_keep_the_earliest_indices`, `heavy_invalidity_above_the_cap_matches_reference`, `empty_and_single_path_inputs_match_reference`, `simulated_deadline_cutoffs_match_reference`, `production_pair_visitation_order_matches_reference`); full `./quality.sh` passed on head — reviewer: missing — reason: the final review ran while a worker WIP snapshot (`3f643ea`) had reverted `redundant_path.rs` to the base, so it judged the module "orphaned"; `1105ee9` restored the file, the module compiles and its tests pass in the gate. The reviewer judged the content, once wired in, "close to met"; its earlier review's gaps (cutoffs on one fixture, pair order on two) were closed in `b302069` with seven cutoff fixtures and five pair-order fixtures. The function returns no error and runs single-threaded on the CPU, so there is no error, worker-count or backend axis. **Remaining:** pair visitation order is compared in full only for the first 255 pairs (`MAX_REDUNDANT_PATH_CANDIDATES` - 1), because the public `on_pair` callback takes no arguments and the order is recovered by stepping simulated deadline cutoffs on fixtures where every pair emits a candidate. Beyond 255 pairs only the pair count, sorted candidates and truncation reason are compared, so a different order among later non-emitting visits would go unnoticed. The full comparison needs an observation hook for the visited pair sequence and is left to the open issue
- **met** — Add a reproducible release-mode Rust benchmark using synthetic fixtures. Sweep near-cap to very high fan-in with random and tied weights. Separate filtering and ranking time from pair evaluation. Report the command, hardware, toolchain, repeated before/after timings with variability, allocations and peak memory. Measure the affected operation and its enclosing workload separately. Keep wall-clock thresholds out of CI. — evidence: `benches/issue_2616_redundant_path_selection.rs`, `benches/issue_2616_redundant_path_enclosing.rs`, `benches/issue_2616_redundant_path_memory.rs`, Evidence section above — reviewer: partial — reason: the reviewer judged the benches "can produce every required measurement" but saw the "head" rows running base code at the snapshot head (fixed in `1105ee9`); before/after allocator counts and peak heap are now reported above, from runs against the pre-change and head `redundant_path.rs`. The CPU model is not exposed by the VM
- **met** — Include the evidence in the PR. Only retain changes with a reproducible benefit and no material regression on representative workloads. If the experiment loses, record the result and keep existing behaviour. Keep the change in Rust and preserve existing public contracts. — evidence: Evidence section above; `src/analysis/detection/redundant_path.rs` — reviewer: missing — reason: the reviewer saw no production change at the snapshot head (restored in `1105ee9`) and said that, once restored, contracts are preserved and the change is Rust only; it asked for an explicit call on the tied-weight +3.8–4.2%, recorded under Essential Design Decisions: random weights are the representative workload and win −39% at 10,000 and −78% at 100,000, with lower peak heap and one fewer allocation from 1,024 up
- **unrequested** — chunk-08a audit ledger row and `#2616` reconciliation, plus `EXPECTED_FILE_COUNT` and `ROW_COUNT` 56 → 57 and a `TEST_ONLY_ROWS` entry in the three ledger tests — reviewer: unrequested — reason: forced by the new in-crate test file under `src/analysis/detection`, which those tests pin
- **unrequested** — `docs/BENCHMARKS.md` suite count 51 → 54 and three suite rows — reviewer: unrequested — reason: the docs owed for the three new benchmark suites
- **unrequested** — glibc `mtrace` FFI and log parser in `benches/issue_2616_redundant_path_memory.rs` — reviewer: unrequested — reason: the only way to count allocator calls here, because the crate's global allocator exposes live bytes only; it serves the criterion's "allocations"
- **unrequested** — the `redundant_path.rs` module doc reworded to mention partial selection — reviewer: unrequested — reason: the old wording described the full sort this change removes

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **clean** — no violations. The repository has no `CODING-STANDARDS.md`, so the reviewer checked `CONTRIBUTING.md` and `AGENTS.md`. Review-enforced rules checked: Australian English, code cited by symbol not line number, no API made public for testing, in-crate tests justified by private access, outcome-not-implementation tests, positive preconditions (no assertion that holds either way), no assertions or timing thresholds in benches, `#[serial]` on tests that touch global state, no over-engineering, no Mermaid `;` hazard, no new candidate types. The three edited ledger tests still fail without the new file and its audit row. Its optional note that a stale `MALLOC_TRACE` log could be reported as fresh counts was fixed in this diff (the log is removed before tracing).

## Test Plan

- Added `src/analysis/detection/redundant_path_selection_tests.rs`, an in-crate module wired in by `#[path]`. It keeps the pre-change selection and scan verbatim from `4ed4e1e`; the reference scan's `on_pair` also reports the two original indices. It compares head against that reference on:
  - retained indices, `paths_skipped` and the pair sequence and count;
  - every candidate field as bit patterns (`to_bits`), in order, and `truncation`;
  - fan-in of 63, 64, 65, 200 and 1,000, with random and tied weights;
  - opposite-sign ties, repeated weights, heavy invalidity, all-invalid, one valid path, empty input, single path, NaN and ±infinity;
  - the candidate ceiling;
  - `simulated_deadline_cutoffs_match_reference`: cutoffs after 0, 1, 7, 100 and 2,015 pairs (`DeadlineOverrideGuard` with a fixed sequence) on random n=90 (literal truncations) and on tied, opposite-sign, repeated, heavy-invalidity, at-cap (64 valid) and below-cap (63 valid) fixtures, each with a positive control that cutoffs 0 and 1 report `DeadlinePassed`;
  - `production_pair_visitation_order_matches_reference`: on random, tied, repeated, opposite-sign and at-cap fixtures of 100 or 75 paths with invalid ones mixed in, cutoffs after 0 to 255 pairs recover production's first 255 visited pairs, which must equal the reference trace and nested i<j over the retained indices.
- Literal expectations independent of the reference: indices `0..64` and 2 skipped for the opposite-sign tie at the top; `0..64` for repeated weights; `DeadlinePassed` with exactly k pairs and `CandidateCeiling` at 2,015. This is a refactor, so these tests also pass on the pre-change code; they prove the output is unchanged, not that a bug was fixed.
- Edited `tests/issue_2154_chunk_08a_finalisation.rs` (`EXPECTED_FILE_COUNT` 56 → 57), `tests/issue_2280_chunk_08a_ledger_scaffold.rs` (`ROW_COUNT` 56 → 57, the new file in the `graph` section list, `files_swept_has_exactly_56_rows` renamed to `files_swept_has_exactly_57_rows`) and `tests/issue_2282_chunk_08a_graph_sweep.rs` (the new file in `TEST_ONLY_ROWS`). The old values are obsolete because the directory now holds 57 `.rs` files; all three still require the ledger and the on-disk path set to match exactly, so no assertion was removed.
- `benches/issue_2616_support/mod.rs` owns `pre_change_select`, shared by the selection and memory benches; the memory bench shares one `run_variant` between its peak and call-count tables.
- On the final tree: `cargo test --lib analysis::detection::redundant_path` passed 25; the three chunk-08a ledger tests passed 9, 6 and 6; `cargo clippy --all-targets -- -D warnings` and `cargo fmt -- --check` were clean.
- Full gate on head `1105ee9`: `./quality.sh < /dev/null` passed (exit 0, "All quality checks passed!", 330 `test result: ok` lines, no failure).
- Not checked: the memory bench's "counts not measured" skip line (run without the preload) was not exercised; the before/after timings have not been repeated on a quiet machine (Owner step above).
