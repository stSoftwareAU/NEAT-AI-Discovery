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
order, and the pair visitation order is unchanged. Allocation call counts are
not measured (peak heap bytes are). Part of #2616.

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
  That path also allocates the scan's `candidates` `Vec::with_capacity(64)`, so
  head's figures are slightly overstated and the comparison is conservative.
- Production's pair order is recovered without changing the public `on_pair`
  callback, which takes no arguments: the test steps a simulated deadline
  cutoff one pair at a time on a fixture where every pair emits a candidate,
  and diffs the candidate sets.
- A threshold variant was tried and rejected. It partitioned a contiguous
  `f32` copy of the magnitudes, then kept the stronger paths and the earliest
  ties in one in-order pass, so no final sort was needed. On tied weights at
  100,000 paths it took 815 µs, against 587 µs pre-change and 566 µs for the
  shipped comparator, and it allocated a key array.
- Tied weights are the known trade-off. With only two magnitudes, the
  pre-change stable sort is already fast, so head is level to 11% slower there
  on selection time (see Evidence). Evolved weights are continuous, so the
  random sweep is the representative workload, and there head wins at every
  size.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@4ed4e1e0605f — since 2026-12-17T23:21:45Z (issue opened) — 0 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: **actionable**.
- The new in-crate test module adds a file under `src/analysis/detection`.
  `tests/issue_2154_chunk_08a_finalisation.rs`,
  `tests/issue_2280_chunk_08a_ledger_scaffold.rs` and
  `tests/issue_2282_chunk_08a_graph_sweep.rs` pin that directory's file set
  and capacity-grep figure against
  `docs/audits/security-sweep-chunk-08a-detection-neuron.md`. Following the
  #2374 precedent for `redundant_path_deadline_tests.rs`, the ledger gains a
  row and a `#2616` reconciliation: 57 files, capacity figure 102, of which 87
  are production rows and 15 are test-only hits. The pair-order test builds
  its deadline sequence without `vec![…; k]` so the figure stays at 102.
- The crate's `#[global_allocator]` (`TrackingAlloc`) exposes only live bytes,
  and a bench cannot install a second global allocator, so allocation call
  counts cannot be taken in-process. No valgrind or heaptrack is installed on
  the host.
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
# Peak heap bytes for pre-change selection, head selection and the whole scan
cargo bench --bench issue_2616_redundant_path_memory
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

**Peak heap memory** (`issue_2616_redundant_path_memory`): peak live bytes above baseline as
read from the crate's tracking allocator by a spinning sampler thread (a lower
bound), 5 runs per row; min, median and max were identical in every row, so one
figure is shown. Random and tied weights gave identical `pre_change` and `head`
figures; `enclosing` differs by under 0.5 KB between them (random shown).

| n | pre_change selection | head (selection + 7,680 B `candidates` capacity) | head selection alone | whole scan (head) |
|---|---|---|---|---|
| 65 | 2,048 | 9,728 | 2,048 | 135,444 |
| 256 | 4,096 | 11,776 | 4,096 | 137,894 |
| 1,024 | 32,768 | 24,064 | 16,384 | 150,400 |
| 10,000 | 422,144 | 269,824 | 262,144 | 396,660 |
| 100,000 | 3,697,152 | 2,104,832 | 2,097,152 | 2,232,131 |

"Head selection alone" subtracts the scan's `candidates` `Vec::with_capacity(64)`
(64 × 120 B = 7,680 B), allocated before the first deadline check. The shared
`valid_paths` `Vec` is the whole of head's selection peak; the pre-change sort
adds its stable-sort scratch buffer on top (16 KB at 1,024, 1.6 MB at 100,000).
`select_nth_unstable_by` and `sort_unstable_by_key` are `core::slice` methods,
and `core` cannot allocate. Allocation call counts are not measured.

Owner step: repeat the two enclosing-bench commands above on a quiet machine to
confirm the before/after timings.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Add deterministic Rust differential tests against the pre-change implementation kept in test or benchmark code. Test fan-in just below, at and above the cap, equal magnitudes of opposite signs, repeated weights, invalid paths and empty input. Compare retained indices, pair visitation order, emitted candidates and truncation reasons with no deadline and deterministic simulated cutoffs. Compare complete ordered results and errors exactly, including floating-point bit patterns wherever applicable. Use fixed seeds and identical inputs, worker counts and backend. Run the existing suite. — evidence: `src/analysis/detection/redundant_path_selection_tests.rs` (`fan_in_below_at_and_above_the_cap_matches_reference`, `equal_magnitudes_of_opposite_signs_match_reference`, `repeated_weights_keep_the_earliest_indices`, `heavy_invalidity_above_the_cap_matches_reference`, `empty_and_single_path_inputs_match_reference`, `simulated_deadline_cutoffs_match_reference`, `production_pair_visitation_order_matches_reference`); existing suite run in `./quality.sh` (Test Plan) — reviewer: met
- **partial** — Add a reproducible release-mode Rust benchmark using synthetic fixtures. Sweep near-cap to very high fan-in with random and tied weights. Separate filtering and ranking time from pair evaluation. Report the command, hardware, toolchain, repeated before/after timings with variability, allocations and peak memory. Measure the affected operation and its enclosing workload separately. Keep wall-clock thresholds out of CI. — evidence: `benches/issue_2616_redundant_path_selection.rs`, `benches/issue_2616_redundant_path_enclosing.rs`, `benches/issue_2616_redundant_path_memory.rs`, Evidence section above — reviewer: partial — reason: allocation call counts are not measured, because the crate's `TrackingAlloc` global allocator exposes only live bytes and blocks a counting allocator; peak heap bytes are measured, as a sampled lower bound, and the timings are from a shared host
- **partial** — Include the evidence in the PR. Only retain changes with a reproducible benefit and no material regression on representative workloads. If the experiment loses, record the result and keep existing behaviour. Keep the change in Rust and preserve existing public contracts. — evidence: Evidence section above; `src/analysis/detection/redundant_path.rs` — reviewer: partial — reason: the evidence is here and the benefit reproduced (random −39% at 10,000 and −78% at 100,000 on the scan, lower peak heap from 1,024 up); only Rust changed and no public signature changed; the evidence lacks allocation call counts, as for the criterion above
- **unrequested** — chunk-08a audit ledger row and `#2616` reconciliation, plus `EXPECTED_FILE_COUNT` and `ROW_COUNT` 56 → 57 and a `TEST_ONLY_ROWS` entry in the three ledger tests — reviewer: unrequested — reason: forced by the new in-crate test file under `src/analysis/detection`, which those tests pin
- **unrequested** — `docs/BENCHMARKS.md` suite count 48 → 51 and three suite rows — reviewer: unrequested — reason: the docs owed for the three new benchmark suites

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **clean** — no violations. The repository has no `CODING-STANDARDS.md`, so the reviewer checked `CONTRIBUTING.md` and `AGENTS.md`; neither names a review-only rule. Checked and compliant: Australian English, code cited by symbol not line number, no Mermaid with a bare `;`, `#[serial]` on both `DeadlineOverrideGuard` tests, in-crate tests justified by private access with no API made public for testing, no timing assertions in tests and no assertions in benches, positive preconditions asserted, no new dependencies, `ci.yml` untouched. The three edited ledger tests still fail without the new file and its audit row. Optional notes not chased: `SplitMix64` and the pre-change selection exist both in the bench support module and the in-crate test module (the in-crate copy cannot be shared with an external bench crate), and the reference keeps the literal `30` because it is a verbatim pre-change copy.

## Test Plan

- Added `src/analysis/detection/redundant_path_selection_tests.rs`, an in-crate module wired in by `#[path]`. It keeps the pre-change selection and scan verbatim from `4ed4e1e`; the reference scan's `on_pair` also reports the two original indices. It compares head against that reference on:
  - retained indices, `paths_skipped` and the pair sequence and count;
  - every candidate field as bit patterns (`to_bits`), in order, and `truncation`;
  - fan-in of 63, 64, 65, 200 and 1,000, with random and tied weights;
  - opposite-sign ties, repeated weights, heavy invalidity, all-invalid, one valid path, empty input, single path, NaN and ±infinity;
  - the candidate ceiling, and deadline cutoffs after 0, 1, 7, 100 and 2,015 pairs, using `DeadlineOverrideGuard` with a fixed sequence;
  - `production_pair_visitation_order_matches_reference`: for random and tied fixtures of 100 paths (invalid ones mixed in, survivors not `0..64`), cutoffs after 0 to 255 pairs recover production's first 255 visited pairs, which must equal the reference trace and nested i<j over the retained indices.
- Literal expectations independent of the reference: indices `0..64` and 2 skipped for the opposite-sign tie at the top; `0..64` for repeated weights; `DeadlinePassed` with exactly k pairs and `CandidateCeiling` at 2,015. This is a refactor, so these tests also pass on the pre-change code; they prove the output is unchanged, not that a bug was fixed.
- Edited `tests/issue_2154_chunk_08a_finalisation.rs` (`EXPECTED_FILE_COUNT` 56 → 57), `tests/issue_2280_chunk_08a_ledger_scaffold.rs` (`ROW_COUNT` 56 → 57, the new file in the `graph` section list, `files_swept_has_exactly_56_rows` renamed to `files_swept_has_exactly_57_rows`) and `tests/issue_2282_chunk_08a_graph_sweep.rs` (the new file in `TEST_ONLY_ROWS`). The old values are obsolete because the directory now holds 57 `.rs` files; all three still require the ledger and the on-disk path set to match exactly, so no assertion was removed.
- `benches/issue_2616_support/mod.rs` now owns `pre_change_select`, shared by the selection and memory benches.
- On head `b1d3ccd`: `cargo test --lib analysis::detection::redundant_path` passed 25; the three chunk-08a ledger tests passed 9, 6 and 6; `cargo clippy --benches -- -D warnings` and `cargo fmt -- --check` were clean.
- Full gate on head `b1d3ccd`: `./quality.sh < /dev/null` ran every stage through tests and docs (330 `test result: ok` lines, no failure) and was stopped by its 1,500 s `timeout` during its last step, `cargo build -q --release --lib`. That step was then run on its own and passed (exit 0).
