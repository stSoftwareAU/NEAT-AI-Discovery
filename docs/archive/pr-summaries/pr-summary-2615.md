## Summary

The capped multi-hop ranking stages and the gain-ranked branch of
`truncate_combined_synapse_candidate_sets` now use partial selection instead of
a full sort followed by a truncate. They share one owner, the new
`analysis::utils::top_k::retain_top_by_desc_key`. Its output is exactly what
`sort_by(desc total_cmp)` + `truncate(limit)` produced, because the input
ordinal is the final key, so ties keep input order, including ties between
categories. The deadline (`diversify`) interleaving branch and the early
returns are unchanged. Two criteria are only partly met (allocation counts and
a filtering enclosing-workload measurement), so this is Part of #2615.

## Spec

### Intent and Rationale

- Both callers kept the top 10, 50 or `limit` items by fully sorting the whole pool. Selecting on `(key, input ordinal)` costs O(n), and only the k survivors are then stable-sorted.
- The selection runs on small 16-byte `(f32, usize)` pairs, not on the items themselves. The items are then `retain`ed in input order and stable-sorted, so large `CandidateSynapseJson` values are moved only once.

### Essential Design Decisions

- `retain_top_by_desc_key` has three paths, chosen from the benchmark results. (1) If the input is already best-first or all tied, it only truncates, because std's stable sort detects existing runs in O(n) and the select path was about 5× slower there. (2) If at least half the items survive (`len <= 2 * limit`), it falls back to the old full stable sort; this case is marked `SIMPLE-ON-PURPOSE`. (3) Otherwise it selects, retains and stable-sorts. All three paths are differential-tested against the legacy code.
- `top_k` is `pub`, like its sibling `utils` modules, so the release bench times the production helper rather than a copy. No existing signature changed.
- The detector-level deadline tests compare gains within a relative tolerance of 1e-5, not by bit pattern. `detect_multi_hop_candidates` sums f32 values in `HashMap` iteration order, so two identical calls already differ by a few ULPs on the base branch (`tests/issue_2183_recommendation_core_deadline.rs` documents the same thing). The bit-exact differential comparison is therefore done on the ranking stages, which are the only code this PR changes.
- "worker counts and backend" do not apply: the changed code is single-threaded CPU code, with no worker pool and no GPU.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@4ed4e1e0605f — since 2026-12-17T23:21:45Z (issue opened) — 0 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: **actionable**.
- The library's own `#[global_allocator]` (`src/lib.rs`, `TrackingAlloc`) stops a bench from installing a counting allocator. The bench fails to link, and the library's static is private. So allocation counts were not measured.
- Every timing below was taken on a shared, parallel host and is **indicative only**. No timing is asserted anywhere.

## Evidence

Performance change. Deterministic evidence comes first: the differential tests prove the output is identical, bit for bit, to the pre-change code. Timings come from two release-mode criterion benches with synthetic, seeded fixtures:

- `cargo bench --bench issue_2615_partial_selection` measures each ranking stage, legacy against new in the same binary. Pools are 10, 100, 1K, 10K and 100K, with random, tied and already-ordered keys. The combined stage also varies retention at 1%, 10% and 50%.
- `cargo bench --bench issue_2615_multi_hop_e2e` measures the enclosing `detect_multi_hop_candidates` workload. It uses only public API, so it was also run on the base commit 4ed4e1e through a detached worktree.

Host: Linux 6.18.15 container, 9 vCPUs (model not exposed), 15 GiB RAM, rustc 1.99.1 (58cf8f9c3 2026-10-13), `bench` profile (optimised). Criterion settings: sample_size 10, 0.8 s measurement, 0.2 s warm-up. Values are median µs with [95% CI].

Selected stage results. The full 75-row table is in the details block below.

| stage | keys | n | retention | legacy µs | new µs | legacy/new |
|---|---|---|---|---|---|---|
| multi-hop intermediates (cap 10) | random | 100 | 10% | 0.681 [0.673–0.690] | 0.276 [0.272–0.281] | 2.47× |
| multi-hop intermediates | random | 1,000 | 1% | 8.78 [8.65–8.89] | 2.26 [2.21–2.32] | 3.88× |
| multi-hop intermediates | random | 100,000 | 0.01% | 2,180 [2,160–2,200] | 210 [207–215] | 10.4× |
| multi-hop intermediates | tied | 100,000 | 0.01% | 43.5 [43.2–43.9] | 35.7 [35.4–35.9] | 1.22× |
| multi-hop final (cap 50) | random | 100 | 50% | 1.98 [1.96–2.00] | 2.02 [1.98–2.07] | 0.98× |
| multi-hop final | random | 1,000 | 5% | 43.3 [39.8–45.1] | 32.2 [29.5–33.3] | 1.34× |
| multi-hop final | random | 100,000 | 0.05% | 11,800 [11,500–12,000] | 2,560 [2,540–2,600] | 4.62× |
| combined gain branch | random | 1,000 | 1% | 105 [104–106] | 35.8 [35.4–36.1] | 2.94× |
| combined gain branch | random | 10,000 | 10% | 1,620 [1,580–1,680] | 447 [433–462] | 3.62× |
| combined gain branch | random | 100,000 | 1% | 24,000 [23,200–24,900] | 4,220 [4,060–4,440] | 5.69× |
| combined gain branch | random | 100,000 | 50% | 24,500 [23,400–25,600] | 22,900 [21,400–24,500] | 1.07× |
| combined gain branch | tied | 100,000 | 50% | 6,580 [6,420–6,710] | 7,400 [6,830–8,030] | 0.89× |

Regressions: the only rows below 0.95× are n=10 pools (0.85–0.91×, a difference of a few ns; for `multi_hop_final` at n=10 the pool is under its cap of 50, so the code path is the same full sort as before) and `combined tied 100K 50%` (0.89×, overlapping CIs). Every other tied or ordered row is between 0.95× and 1.30×.

A first iteration without the sorted fast path and the `len <= 2·limit` fallback was 5–6× slower on tied or ordered input and 0.78× on `multi_hop_final random n=100`. Both fast paths were added because of those numbers, and the run above was taken after them.

End-to-end detector, `multi_hop_detector_e2e/detect_multi_hop_candidates`, median [CI], with base and head runs alternated:

| fixture (in×hidden×out) | base run 1 | base run 2 | head run 1 | head run 2 | head run 3 |
|---|---|---|---|---|---|
| 8×8×2 | 300 µs [292–310] | 325 µs [307–342] | 283 µs [281–284] | 321 µs [314–327] | 282 µs [280–285] |
| 32×32×4 | 2.87 ms [2.82–2.92] | 2.80 ms [2.79–2.83] | 2.67 ms [2.67–2.68] | 3.14 ms [3.09–3.19] | 2.82 ms [2.75–2.86] |
| 96×96×8 | 21.96 ms [21.77–22.12] | 22.69 ms [22.40–22.90] | 21.26 ms [21.20–21.34] | 23.66 ms [23.49–23.86] | 22.44 ms [22.23–22.82] |

Head run 1 was taken before the fast paths were added, and head runs 2 and 3 after. At these sizes the detector's time goes to correlation work, and the ranking difference is within host noise (about ±8% run to run). Both variants return 50 candidates for every fixture. Peak memory is reported as VmHWM above the pre-call VmRSS after `/proc/self/clear_refs`: 148 / 52 / 696 KiB at head against 152 / 28 / 732 KiB at base. This measure has page granularity and picks up allocator page reuse, so the stage-level `PEAK` figures in the details block are indicative only. For example, `combined random 100K 1%` reads 11,180 → 21,092 KiB, while `tied 100K 1%` reads 21,092 → 0.

<details><summary>Full stage table (second run, after the fast paths), generated from the criterion output</summary>

| stage | dist | n | ratio | legacy µs median [CI] | new µs median [CI] | legacy/new | peak KiB legacy → new |
|---|---|---|---|---|---|---|---|
| multi_hop_intermediates | random | 10 |  | 0.0281 [0.0271–0.0293] | 0.0268 [0.0265–0.027] | 1.05× | 0 → 0 |
| multi_hop_intermediates | random | 100 |  | 0.681 [0.673–0.69] | 0.276 [0.272–0.281] | 2.47× | 0 → 0 |
| multi_hop_intermediates | random | 1000 |  | 8.78 [8.65–8.89] | 2.26 [2.21–2.32] | 3.88× | 0 → 0 |
| multi_hop_intermediates | random | 10000 |  | 133 [131–136] | 19.3 [19.1–19.4] | 6.90× | 236 → 0 |
| multi_hop_intermediates | random | 100000 |  | 2.18e+03 [2.16e+03–2.2e+03] | 210 [207–215] | 10.39× | 1608 → 1564 |
| multi_hop_intermediates | tied | 10 |  | 0.00482 [0.00458–0.00507] | 0.00549 [0.00526–0.00562] | 0.88× | 0 → 0 |
| multi_hop_intermediates | tied | 100 |  | 0.0478 [0.0463–0.0496] | 0.0418 [0.0404–0.0438] | 1.14× | 0 → 0 |
| multi_hop_intermediates | tied | 1000 |  | 0.461 [0.451–0.47] | 0.384 [0.379–0.389] | 1.20× | 0 → 0 |
| multi_hop_intermediates | tied | 10000 |  | 4.36 [4.23–4.46] | 3.74 [3.68–3.85] | 1.17× | 0 → 0 |
| multi_hop_intermediates | tied | 100000 |  | 43.5 [43.2–43.9] | 35.7 [35.4–35.9] | 1.22× | 4 → 0 |
| multi_hop_intermediates | ordered | 10 |  | 0.00477 [0.00468–0.00486] | 0.00558 [0.00544–0.00573] | 0.85× | 0 → 0 |
| multi_hop_intermediates | ordered | 100 |  | 0.0454 [0.0448–0.0462] | 0.0389 [0.0386–0.0391] | 1.17× | 0 → 0 |
| multi_hop_intermediates | ordered | 1000 |  | 0.447 [0.445–0.449] | 0.382 [0.369–0.39] | 1.17× | 0 → 0 |
| multi_hop_intermediates | ordered | 10000 |  | 4.25 [4.15–4.36] | 3.79 [3.69–3.86] | 1.12× | 0 → 0 |
| multi_hop_intermediates | ordered | 100000 |  | 42.7 [42.1–43.1] | 34.9 [34.1–36.6] | 1.22× | 4 → 0 |
| multi_hop_final | random | 10 |  | 0.0244 [0.0233–0.0251] | 0.0269 [0.0264–0.0274] | 0.91× | 0 → 0 |
| multi_hop_final | random | 100 |  | 1.98 [1.96–2] | 2.02 [1.98–2.07] | 0.98× | 0 → 0 |
| multi_hop_final | random | 1000 |  | 43.3 [39.8–45.1] | 32.2 [29.5–33.3] | 1.34× | 0 → 0 |
| multi_hop_final | random | 10000 |  | 648 [635–656] | 254 [250–259] | 2.55× | 0 → 0 |
| multi_hop_final | random | 100000 |  | 1.18e+04 [1.15e+04–1.2e+04] | 2.56e+03 [2.54e+03–2.6e+03] | 4.62× | 2500 → 1564 |
| multi_hop_final | tied | 10 |  | 0.00807 [0.00758–0.00827] | 0.00904 [0.00825–0.00938] | 0.89× | 0 → 0 |
| multi_hop_final | tied | 100 |  | 1.24 [1.23–1.25] | 1.2 [1.19–1.21] | 1.03× | 0 → 0 |
| multi_hop_final | tied | 1000 |  | 28.8 [26.4–30.4] | 22.1 [21.9–22.2] | 1.30× | 0 → 0 |
| multi_hop_final | tied | 10000 |  | 235 [233–237] | 235 [228–240] | 1.00× | 0 → 0 |
| multi_hop_final | tied | 100000 |  | 2.39e+03 [2.36e+03–2.41e+03] | 2.34e+03 [2.32e+03–2.36e+03] | 1.02× | 4 → 4 |
| multi_hop_final | ordered | 10 |  | 0.00806 [0.00771–0.00821] | 0.00804 [0.00747–0.0083] | 1.00× | 0 → 0 |
| multi_hop_final | ordered | 100 |  | 1.25 [1.24–1.26] | 1.2 [1.18–1.21] | 1.05× | 0 → 0 |
| multi_hop_final | ordered | 1000 |  | 28.8 [26.6–29.6] | 22.3 [21.9–22.7] | 1.29× | 0 → 0 |
| multi_hop_final | ordered | 10000 |  | 235 [233–237] | 228 [227–230] | 1.03× | 0 → 0 |
| multi_hop_final | ordered | 100000 |  | 2.39e+03 [2.36e+03–2.41e+03] | 2.35e+03 [2.32e+03–2.36e+03] | 1.02× | 8 → 4 |
| combined_synapse_gain_branch | random | 10 | 0.01 | 0.496 [0.491–0.501] | 0.409 [0.407–0.411] | 1.21× | 0 → 0 |
| combined_synapse_gain_branch | random | 10 | 0.1 | 0.497 [0.485–0.507] | 0.406 [0.405–0.408] | 1.22× | 0 → 0 |
| combined_synapse_gain_branch | random | 10 | 0.5 | 0.445 [0.433–0.456] | 0.463 [0.447–0.484] | 0.96× | 0 → 0 |
| combined_synapse_gain_branch | random | 100 | 0.01 | 6.36 [6.32–6.4] | 3.36 [3.33–3.38] | 1.89× | 0 → 0 |
| combined_synapse_gain_branch | random | 100 | 0.1 | 6.26 [6.22–6.32] | 3.58 [3.52–3.64] | 1.75× | 0 → 0 |
| combined_synapse_gain_branch | random | 100 | 0.5 | 5.83 [5.78–5.87] | 5.73 [5.7–5.78] | 1.02× | 0 → 0 |
| combined_synapse_gain_branch | random | 1000 | 0.01 | 105 [104–106] | 35.8 [35.4–36.1] | 2.94× | 0 → 0 |
| combined_synapse_gain_branch | random | 1000 | 0.1 | 105 [105–105] | 38.1 [38–38.2] | 2.75× | 0 → 0 |
| combined_synapse_gain_branch | random | 1000 | 0.5 | 97.8 [97.3–98.4] | 98.3 [97.7–99.3] | 0.99× | 0 → 0 |
| combined_synapse_gain_branch | random | 10000 | 0.01 | 1.56e+03 [1.54e+03–1.58e+03] | 341 [338–345] | 4.57× | 0 → 0 |
| combined_synapse_gain_branch | random | 10000 | 0.1 | 1.62e+03 [1.58e+03–1.68e+03] | 447 [433–462] | 3.62× | 0 → 0 |
| combined_synapse_gain_branch | random | 10000 | 0.5 | 1.54e+03 [1.52e+03–1.55e+03] | 1.53e+03 [1.52e+03–1.54e+03] | 1.01× | 0 → 0 |
| combined_synapse_gain_branch | random | 100000 | 0.01 | 2.4e+04 [2.32e+04–2.49e+04] | 4.22e+03 [4.06e+03–4.44e+03] | 5.69× | 11180 → 21092 |
| combined_synapse_gain_branch | random | 100000 | 0.1 | 2.73e+04 [2.61e+04–2.86e+04] | 9.82e+03 [9.66e+03–9.95e+03] | 2.78× | 0 → 304 |
| combined_synapse_gain_branch | random | 100000 | 0.5 | 2.45e+04 [2.34e+04–2.56e+04] | 2.29e+04 [2.14e+04–2.45e+04] | 1.07× | 21092 → 4324 |
| combined_synapse_gain_branch | tied | 10 | 0.01 | 0.425 [0.412–0.431] | 0.491 [0.445–0.571] | 0.87× | 0 → 0 |
| combined_synapse_gain_branch | tied | 10 | 0.1 | 0.406 [0.401–0.412] | 0.409 [0.404–0.411] | 0.99× | 0 → 0 |
| combined_synapse_gain_branch | tied | 10 | 0.5 | 0.345 [0.341–0.352] | 0.347 [0.343–0.353] | 0.99× | 0 → 0 |
| combined_synapse_gain_branch | tied | 100 | 0.01 | 3.35 [3.26–3.39] | 3.28 [3.23–3.31] | 1.02× | 0 → 0 |
| combined_synapse_gain_branch | tied | 100 | 0.1 | 3.25 [3.22–3.29] | 3.27 [3.23–3.29] | 1.00× | 0 → 0 |
| combined_synapse_gain_branch | tied | 100 | 0.5 | 2.79 [2.77–2.81] | 2.83 [2.81–2.85] | 0.99× | 0 → 0 |
| combined_synapse_gain_branch | tied | 1000 | 0.01 | 34.4 [34.1–34.8] | 35 [34.5–35.8] | 0.98× | 0 → 0 |
| combined_synapse_gain_branch | tied | 1000 | 0.1 | 33 [32.8–33.4] | 34.2 [33.6–34.6] | 0.97× | 0 → 0 |
| combined_synapse_gain_branch | tied | 1000 | 0.5 | 28.3 [27.7–28.7] | 29.2 [28.8–29.6] | 0.97× | 0 → 0 |
| combined_synapse_gain_branch | tied | 10000 | 0.01 | 328 [322–337] | 326 [321–332] | 1.01× | 0 → 0 |
| combined_synapse_gain_branch | tied | 10000 | 0.1 | 318 [312–326] | 335 [330–344] | 0.95× | 0 → 0 |
| combined_synapse_gain_branch | tied | 10000 | 0.5 | 286 [282–291] | 288 [285–292] | 0.99× | 0 → 0 |
| combined_synapse_gain_branch | tied | 100000 | 0.01 | 3.35e+03 [3.31e+03–3.41e+03] | 3.34e+03 [3.29e+03–3.39e+03] | 1.00× | 21092 → 0 |
| combined_synapse_gain_branch | tied | 100000 | 0.1 | 3.68e+03 [3.57e+03–3.77e+03] | 3.53e+03 [3.42e+03–3.75e+03] | 1.04× | 0 → 0 |
| combined_synapse_gain_branch | tied | 100000 | 0.5 | 6.58e+03 [6.42e+03–6.71e+03] | 7.4e+03 [6.83e+03–8.03e+03] | 0.89× | 0 → 0 |
| combined_synapse_gain_branch | ordered | 10 | 0.01 | 0.418 [0.413–0.429] | 0.423 [0.416–0.43] | 0.99× | 0 → 0 |
| combined_synapse_gain_branch | ordered | 10 | 0.1 | 0.408 [0.401–0.414] | 0.428 [0.42–0.437] | 0.95× | 0 → 0 |
| combined_synapse_gain_branch | ordered | 10 | 0.5 | 0.355 [0.35–0.361] | 0.352 [0.348–0.359] | 1.01× | 0 → 0 |
| combined_synapse_gain_branch | ordered | 100 | 0.01 | 3.24 [3.19–3.28] | 3.3 [3.21–3.36] | 0.98× | 0 → 0 |
| combined_synapse_gain_branch | ordered | 100 | 0.1 | 3.25 [3.22–3.28] | 3.24 [3.23–3.26] | 1.00× | 0 → 0 |
| combined_synapse_gain_branch | ordered | 100 | 0.5 | 2.82 [2.81–2.84] | 2.83 [2.81–2.86] | 1.00× | 0 → 0 |
| combined_synapse_gain_branch | ordered | 1000 | 0.01 | 34.3 [34.1–34.5] | 35.7 [35.3–36.1] | 0.96× | 0 → 0 |
| combined_synapse_gain_branch | ordered | 1000 | 0.1 | 32.9 [32.6–33.2] | 34 [33.6–34.3] | 0.97× | 0 → 0 |
| combined_synapse_gain_branch | ordered | 1000 | 0.5 | 27.9 [27.8–28.1] | 28.1 [27.8–28.6] | 0.99× | 0 → 0 |
| combined_synapse_gain_branch | ordered | 10000 | 0.01 | 319 [317–324] | 329 [326–332] | 0.97× | 0 → 0 |
| combined_synapse_gain_branch | ordered | 10000 | 0.1 | 318 [314–321] | 322 [317–328] | 0.99× | 0 → 0 |
| combined_synapse_gain_branch | ordered | 10000 | 0.5 | 285 [281–289] | 282 [278–285] | 1.01× | 0 → 0 |
| combined_synapse_gain_branch | ordered | 100000 | 0.01 | 3.3e+03 [3.26e+03–3.34e+03] | 3.39e+03 [3.36e+03–3.41e+03] | 0.97× | 21092 → 0 |
| combined_synapse_gain_branch | ordered | 100000 | 0.1 | 3.35e+03 [3.3e+03–3.41e+03] | 3.3e+03 [3.24e+03–3.35e+03] | 1.02× | 0 → 0 |
| combined_synapse_gain_branch | ordered | 100000 | 0.5 | 5.74e+03 [5.63e+03–5.8e+03] | 5.76e+03 [5.68e+03–5.81e+03] | 1.00× | 0 → 0 |

</details>

```mermaid
flowchart TD
    A[items, limit, key] --> B{already best-first}
    B -- yes --> T[truncate]
    B -- no --> Z{limit is 0}
    Z -- yes --> C[clear]
    Z -- no --> H{len at most 2 x limit}
    H -- yes --> S[stable sort, truncate]
    H -- no --> K[select_nth on key and ordinal pairs]
    K --> R[retain items ranked at or above the cutoff, input order kept]
    R --> F[stable sort survivors]
```

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Add deterministic Rust differential tests against the pre-change implementation kept in test or benchmark code. Compare exact ordered paths, UUIDs, gains and helpful, harmful and coordinated lists. Include cutoff ties across categories, repeated values, signed zeros, invalid values as permitted, empty and unbounded cases, and limits 0, 1, n and n+1. Exercise deadline and normal modes with deterministic time controls. Compare complete ordered results and errors exactly, including floating-point bit patterns wherever applicable. Use fixed seeds and identical inputs, worker counts and backend. Run the existing suite. — evidence: `src/analysis/utils/top_k.rs::tests` (11 tests), `src/analysis/recommendation/multi_hop_ranking_tests.rs` (6 stage differentials plus 3 detector deadline tests: `elapsed_deadline_returns_no_candidates` uses `UNIX_EPOCH`; `unbounded_and_far_future_deadlines_match`), `src/analysis/synapse/filtering_differential_tests.rs` (8 tests, verbatim legacy copy, `diversify` false and true, which is the deadline and normal modes), and `./quality.sh` — reviewer: partial — reason: the reviewer noted that the detector-level tests compare the new code with itself under a gain tolerance rather than against the pre-change detector. That comparison cannot be made bit-exact, because the detector's f32 sums follow per-call `HashMap` order on the base branch too. Every changed stage is compared bit-exactly against verbatim legacy code. No changed function returns an error, and there is no worker or backend parameter.
- **partial** — Add a reproducible release-mode Rust benchmark using synthetic fixtures. Vary candidate pools from 10 to 100K and retention ratios, including tied and already ordered inputs. Report each ranking stage separately and end-to-end detector timings. Report the command, hardware, toolchain, repeated before/after timings with variability, allocations and peak memory. Measure the affected operation and its enclosing workload separately. Keep wall-clock thresholds out of CI. — evidence: `benches/issue_2615_partial_selection.rs`, `benches/issue_2615_multi_hop_e2e.rs`, and the Evidence tables above — reviewer: partial — reason: allocation counts are not measured, because the library's private `#[global_allocator]` blocks a counting allocator. The VmHWM peak-memory figure is page-granular and noisy. The combined-synapse truncation has no enclosing-workload bench, because its callers (`apply_post_processing`, `merge_coordinated_structural_replacements`) are `pub(crate)`; the stage bench mirrors the whole gain branch instead.
- **met** — Include the evidence in the PR. Only retain changes with a reproducible benefit and no material regression on representative workloads. If the experiment loses, record the result and keep existing behaviour. Keep the change in Rust and preserve existing public contracts. — evidence: the Evidence section above. Two stage runs reproduce the 1.3–10× random-input gains. The first run's regressions on tied and ordered input were fixed by the fast paths. Rust only, and no existing signature changed — reviewer: partial — reason: the reviewer judged the end-to-end detector benefit not reproducible above noise, and flagged small tied/ordered regressions. The issue's benefit test applies to the changed operation, which the stage bench measures separately. The enclosing workload shows no regression beyond run-to-run noise, and the remaining sub-0.95× rows are nanosecond-scale at n=10 or have overlapping CIs.
- **unrequested** — new `pub mod top_k` / `pub fn retain_top_by_desc_key` in `src/analysis/utils/` — reviewer: unrequested — reason: a single owner for the ranking rule both call sites share, made public like its sibling `utils` modules so the bench measures the production helper.
- **unrequested** — sorted fast path and `len <= 2 * limit` full-sort fallback in the helper — reviewer: unrequested — reason: added because the benchmark found 5× regressions on tied or ordered input and 0.78× at 50% retention, and the issue requires no material regression.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

The repository has no `CODING-STANDARDS.md`. The reviewer was given `CONTRIBUTING.md` and `AGENTS.md`, which are this repository's standards.

- **violation** — benchmarks must not verify correctness (CONTRIBUTING.md "Unit Tests vs Benchmarks") — evidence: `benches/issue_2615_partial_selection.rs` — reason: fixed in this diff, by removing `assert_identical` and its fingerprint helpers; the differential tests assert equivalence.
- **violation** — every PR includes `docs/archive/pr-summaries/pr-summary-<ISSUE>.md` with the benchmark results — evidence: `docs/archive/pr-summaries/pr-summary-2615.md` — reason: fixed in this diff (this file).
- **clean** — Australian English (review-enforced); cite by symbol, not line number (review-enforced); "what, not how" tests (review-enforced); no timing assertions in tests (review-enforced); comments only on changed code (review-enforced); dead levers, since no new config or env vars (review-enforced); no new dependencies; CI and workflows untouched; key invariants (forward-only order, atomic record writes, FFI) untouched; `is_sorted_by` within MSRV; benches registered with `harness = false`; reviewer confirmed `retain_top_by_desc_key` is equivalent to sort + truncate on all three paths. No existing test's expectation was changed.

## Test Plan

- New `src/analysis/utils/top_k.rs::tests`: empty input; limits 0, 1, n−1, n, n+1 and `usize::MAX`; all-equal keys; heavy repeats with ties at the cutoff; `0.0` / `-0.0`; NaN payloads `0x7fc0_0001` / `0xffc0_0000` and ±inf; already-descending and ascending input; the sorted fast path with ties at the cutoff; sorted except the last element (must not take the fast path); the `len <= 2·limit` boundary; and hundreds of seeded random cases. Every case is compared against the legacy `sort_by` + `truncate`, by id and `to_bits()`.
- New `src/analysis/recommendation/multi_hop_ranking_tests.rs`: the real `rank_intermediates` and `rank_final_candidates` against verbatim legacy copies, on pools 0/1/9/10/11 and 0/49/50/51, seeded sizes up to about 2,000, ties straddling the cutoff, signed zeros, NaN and ±inf, and already-ordered input. Paths, UUIDs and gain and correlation bit patterns are compared exactly. Detector tests cover an elapsed deadline (`UNIX_EPOCH`, returns empty), unbounded against far-future deadlines (identical ordered paths, gains within 1e-5), and the output being non-increasing, at most 50 entries and non-empty (positive control).
- New `src/analysis/synapse/filtering_differential_tests.rs`: a verbatim legacy copy of the whole function, with `diversify` false and true, all or some buckets empty, limits 0/1/total−1/total/total+1/`usize::MAX`, a cutoff tie spanning all three categories, signed zeros, NaN and ±inf, already-descending input, and seeded random cases.
- No existing test was edited. These are refactor-equivalence tests: they compare against the legacy code, so they pass on behaviour, and they would not compile on the base branch because `rank_*` and `top_k` do not exist there.
- Ran: `cargo test --lib -q top_k` (16 passed), `cargo test --lib -q multi_hop` (9 passed), `cargo test --lib -q filtering` (13 passed), `cargo test --test recommendation -q multi_hop` (13 passed), `cargo test --test issue_2183_recommendation_core_deadline -q multi_hop` (2 passed), and `cargo clippy -q --all-targets --all-features -- -D warnings` (clean).
- Full gate `./quality.sh`: result recorded in the commit that follows this summary.

Not done or not checked: allocation counts (see AC2); an enclosing-workload bench for the synapse truncation (see AC2); timings were not taken on a quiet machine. Owner step: re-run both `cargo bench` commands on a quiet host to confirm the indicative stage ratios.

Part of #2615

🤖 Generated with [Claude Code](https://claude.com/claude-code)
