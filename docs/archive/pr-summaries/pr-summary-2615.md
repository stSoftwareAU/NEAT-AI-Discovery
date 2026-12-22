## Summary

Replaces full `sort_by` + `truncate` with partial top-k selection in three ranking steps: the multi-hop intermediates per target and the final multi-hop candidate cap (`src/analysis/recommendation/multi_hop.rs`), and the gain-ranked branch of `truncate_combined_synapse_candidate_sets` (`src/analysis/synapse/filtering.rs`). All three reuse the shared helper from #2614, `src/analysis/utils/top_k.rs::select_top_k_by`, instead of adding a second one. Results are identical to before, including ties: the helper breaks equal keys on original position, which is what the old stable sort did, so equal gains across helpful, harmful and coordinated candidates keep their input order. The deadline interleaving branch is unchanged. The helper gains one fast path: input that is already in order (or all tied) is truncated without selection, because the stage benchmark showed selection 2 to 5 times slower than the sort's own sorted-run path there. Closes #2615.

## Spec

### Intent and Rationale

- The multi-hop detector keeps 10 intermediates per target and 50 candidates overall, and the combined synapse cap keeps a fraction of a pool that can reach 100K. Sorting the whole list to keep the head wastes work; selection followed by sorting the kept prefix gives the same ordered result.
- One owner (`select_top_k_by`) now serves fan-in, focus, multi-hop and synapse filtering, so the "stable sort then truncate" rule lives in one place (family-wide DRY). PR #2620 had added a second helper (`retain_top_by_desc_key`); it was closed with conflicts and this change replaces it.

### Essential Design Decisions

- Comparators are the existing keys, unchanged: `|b.1|` against `|a.1|` with `total_cmp` for intermediates, `estimated_improvement` descending with `total_cmp` for final candidates, and the existing `score` descending with `total_cmp` for synapse candidates. Non-finite final candidates are still removed before ranking, as before.
- Ties: `select_top_k_by` orders by (key, original position), a total order, so the kept and ordered prefix equals stable `sort_by` + `truncate`. For the synapse branch, original position is the position in the combined vector (helpful, then harmful, then coordinated), which is how the old stable sort broke ties across categories.
- In-order fast path in `select_top_k_by`: `is_sorted_by` stops at the first out-of-order pair, so unordered input pays almost nothing. Ordered and tied input then costs one scan and a truncate. In production, `post_processing` ranks each synapse bucket before they are combined, so bucket-sorted pools are the normal case for the synapse branch.
- `benches/support/peak_rss.rs` holds the peak-RSS helper shared by both new benches, so it is not copied into each.

### Undiscoverable Facts

- The crate installs a private `#[global_allocator]` (`src/lib.rs`), so a bench that links it cannot install a counting allocator. Allocation counts are therefore not reported; peak memory is measured as the process resident-set high-water mark (`VmHWM`) above `VmRSS` just before one untimed call, after resetting the mark through `/proc/self/clear_refs`.
- The shared container that ran these benchmarks has heavy, variable background load. Two sequential runs of the same detector binary differed by up to +90 %, so the before/after detector numbers below come from two prebuilt binaries run alternately, six times each, and are compared pair by pair.

## Evidence

Backend-only Rust change. No UI.

Environment: x86_64, Intel(R) Xeon(R) Processor @ 2.80GHz, 4 logical CPUs, rustc 1.99.0 (b940084d7 2026-09-28), release (`bench`) profile, shared container. Nothing is asserted on timings; they are indicative.

### Ranking stages (affected operation)

Command: `cargo bench --bench issue_2615_partial_selection -- --noplot`, run three times. Each run measures the pre-change code (`legacy`, kept in the bench) and the new code (`new`, the production helper) in the same process, one after the other for each id. Cells are the median of the three runs' criterion medians, with the lowest and highest of those three in brackets. The ratio is new / legacy; below 1 is faster.

- `multi_hop_intermediates`: keep the top 10 by `|weight|` out of n.
- `multi_hop_final`: keep the top 50 candidates out of n.
- `combined_synapse_gain_branch`: keep `ratio × n` of n combined candidates. `random` is shuffled; `bucket_sorted` sorts each category first, as production does; `tied` has equal gains everywhere; `ordered` is already sorted best first.

| stage | input | legacy | new | ratio |
|---|---|---|---|---|
| multi_hop_intermediates | random/10 | 40 ns [39 ns, 45 ns] | 42 ns [41 ns, 46 ns] | 1.05 |
| multi_hop_intermediates | random/100 | 1.40 µs [1.37 µs, 1.44 µs] | 532 ns [529 ns, 637 ns] | 0.38 |
| multi_hop_intermediates | random/1000 | 18.03 µs [17.78 µs, 19.60 µs] | 3.57 µs [3.48 µs, 3.64 µs] | 0.20 |
| multi_hop_intermediates | random/10000 | 366.70 µs [344.18 µs, 378.96 µs] | 29.08 µs [28.24 µs, 31.05 µs] | 0.08 |
| multi_hop_intermediates | random/100000 | 5.90 ms [5.69 ms, 7.75 ms] | 423.39 µs [401.12 µs, 497.08 µs] | 0.07 |
| multi_hop_intermediates | tied/10 | 12 ns [12 ns, 12 ns] | 13 ns [12 ns, 14 ns] | 1.09 |
| multi_hop_intermediates | tied/100 | 112 ns [111 ns, 114 ns] | 96 ns [89 ns, 97 ns] | 0.86 |
| multi_hop_intermediates | tied/1000 | 1.05 µs [1.01 µs, 1.52 µs] | 986 ns [949 ns, 1.08 µs] | 0.94 |
| multi_hop_intermediates | tied/10000 | 11.17 µs [10.75 µs, 13.74 µs] | 9.15 µs [8.94 µs, 10.97 µs] | 0.82 |
| multi_hop_intermediates | tied/100000 | 112.42 µs [101.87 µs, 163.98 µs] | 97.73 µs [89.69 µs, 106.24 µs] | 0.87 |
| multi_hop_intermediates | ordered/10 | 11 ns [11 ns, 12 ns] | 13 ns [13 ns, 13 ns] | 1.11 |
| multi_hop_intermediates | ordered/100 | 109 ns [108 ns, 116 ns] | 100 ns [93 ns, 107 ns] | 0.92 |
| multi_hop_intermediates | ordered/1000 | 1.03 µs [991 ns, 1.65 µs] | 934 ns [913 ns, 1.05 µs] | 0.91 |
| multi_hop_intermediates | ordered/10000 | 10.50 µs [9.38 µs, 12.02 µs] | 9.45 µs [9.23 µs, 10.27 µs] | 0.90 |
| multi_hop_intermediates | ordered/100000 | 104.06 µs [103.62 µs, 110.28 µs] | 95.83 µs [91.00 µs, 97.44 µs] | 0.92 |
| multi_hop_final | random/10 | 34 ns [32 ns, 37 ns] | 36 ns [35 ns, 39 ns] | 1.07 |
| multi_hop_final | random/100 | 5.19 µs [4.77 µs, 5.78 µs] | 6.19 µs [4.68 µs, 7.87 µs] | 1.19 |
| multi_hop_final | random/1000 | 124.99 µs [81.27 µs, 154.25 µs] | 76.23 µs [67.02 µs, 93.64 µs] | 0.61 |
| multi_hop_final | random/10000 | 1.94 ms [1.18 ms, 2.16 ms] | 1.56 ms [1.15 ms, 1.75 ms] | 0.80 |
| multi_hop_final | random/100000 | 32.21 ms [24.73 ms, 36.77 ms] | 22.77 ms [18.78 ms, 28.47 ms] | 0.71 |
| multi_hop_final | tied/10 | 18 ns [16 ns, 20 ns] | 21 ns [17 ns, 30 ns] | 1.16 |
| multi_hop_final | tied/100 | 3.43 µs [3.30 µs, 3.97 µs] | 3.65 µs [3.29 µs, 5.11 µs] | 1.06 |
| multi_hop_final | tied/1000 | 64.04 µs [61.57 µs, 111.12 µs] | 91.20 µs [63.50 µs, 105.76 µs] | 1.42 |
| multi_hop_final | tied/10000 | 743.71 µs [658.16 µs, 748.59 µs] | 658.95 µs [648.22 µs, 873.91 µs] | 0.89 |
| multi_hop_final | tied/100000 | 7.97 ms [7.53 ms, 10.64 ms] | 8.67 ms [7.76 ms, 10.58 ms] | 1.09 |
| multi_hop_final | ordered/10 | 19 ns [15 ns, 26 ns] | 17 ns [17 ns, 35 ns] | 0.89 |
| multi_hop_final | ordered/100 | 3.25 µs [3.22 µs, 3.83 µs] | 3.31 µs [3.19 µs, 3.83 µs] | 1.02 |
| multi_hop_final | ordered/1000 | 61.16 µs [60.43 µs, 86.27 µs] | 63.56 µs [62.50 µs, 100.12 µs] | 1.04 |
| multi_hop_final | ordered/10000 | 781.40 µs [655.25 µs, 836.02 µs] | 776.39 µs [659.62 µs, 798.90 µs] | 0.99 |
| multi_hop_final | ordered/100000 | 8.01 ms [7.77 ms, 8.73 ms] | 7.87 ms [7.43 ms, 8.10 ms] | 0.98 |
| combined_synapse_gain_branch | random/ratio=0.01/10 | 1.36 µs [1.16 µs, 1.51 µs] | 1.20 µs [1.10 µs, 1.21 µs] | 0.88 |
| combined_synapse_gain_branch | random/ratio=0.1/10 | 1.23 µs [1.22 µs, 1.48 µs] | 1.72 µs [1.08 µs, 1.88 µs] | 1.40 |
| combined_synapse_gain_branch | random/ratio=0.5/10 | 1.09 µs [1.07 µs, 1.18 µs] | 1.07 µs [1.06 µs, 1.60 µs] | 0.99 |
| combined_synapse_gain_branch | random/ratio=0.01/100 | 14.16 µs [12.30 µs, 16.46 µs] | 8.07 µs [8.01 µs, 8.09 µs] | 0.57 |
| combined_synapse_gain_branch | random/ratio=0.1/100 | 12.63 µs [12.12 µs, 13.10 µs] | 8.89 µs [8.41 µs, 10.10 µs] | 0.70 |
| combined_synapse_gain_branch | random/ratio=0.5/100 | 11.82 µs [11.76 µs, 12.88 µs] | 12.45 µs [11.57 µs, 18.74 µs] | 1.05 |
| combined_synapse_gain_branch | random/ratio=0.01/1000 | 216.37 µs [212.20 µs, 222.14 µs] | 84.22 µs [80.93 µs, 85.26 µs] | 0.39 |
| combined_synapse_gain_branch | random/ratio=0.1/1000 | 205.74 µs [205.67 µs, 246.37 µs] | 87.14 µs [85.28 µs, 106.92 µs] | 0.42 |
| combined_synapse_gain_branch | random/ratio=0.5/1000 | 187.78 µs [185.61 µs, 190.75 µs] | 193.85 µs [187.32 µs, 245.09 µs] | 1.03 |
| combined_synapse_gain_branch | random/ratio=0.01/10000 | 3.62 ms [3.38 ms, 4.09 ms] | 952.69 µs [942.98 µs, 1.17 ms] | 0.26 |
| combined_synapse_gain_branch | random/ratio=0.1/10000 | 3.79 ms [3.64 ms, 4.08 ms] | 1.03 ms [1.02 ms, 1.18 ms] | 0.27 |
| combined_synapse_gain_branch | random/ratio=0.5/10000 | 3.23 ms [3.05 ms, 3.63 ms] | 3.48 ms [3.17 ms, 4.49 ms] | 1.08 |
| combined_synapse_gain_branch | random/ratio=0.01/100000 | 88.05 ms [76.62 ms, 90.71 ms] | 18.59 ms [15.29 ms, 18.76 ms] | 0.21 |
| combined_synapse_gain_branch | random/ratio=0.1/100000 | 88.24 ms [69.25 ms, 103.69 ms] | 18.34 ms [16.22 ms, 26.77 ms] | 0.21 |
| combined_synapse_gain_branch | random/ratio=0.5/100000 | 66.89 ms [61.65 ms, 72.23 ms] | 66.92 ms [58.33 ms, 68.57 ms] | 1.00 |
| combined_synapse_gain_branch | bucket_sorted/ratio=0.01/10 | 1.15 µs [1.11 µs, 1.25 µs] | 1.11 µs [1.07 µs, 1.50 µs] | 0.97 |
| combined_synapse_gain_branch | bucket_sorted/ratio=0.1/10 | 1.12 µs [1.11 µs, 1.80 µs] | 1.11 µs [1.08 µs, 1.26 µs] | 0.99 |
| combined_synapse_gain_branch | bucket_sorted/ratio=0.5/10 | 997 ns [997 ns, 1.05 µs] | 1.02 µs [1.00 µs, 1.06 µs] | 1.02 |
| combined_synapse_gain_branch | bucket_sorted/ratio=0.01/100 | 10.69 µs [10.50 µs, 10.81 µs] | 8.11 µs [7.99 µs, 12.86 µs] | 0.76 |
| combined_synapse_gain_branch | bucket_sorted/ratio=0.1/100 | 10.62 µs [9.92 µs, 12.58 µs] | 8.83 µs [8.27 µs, 12.57 µs] | 0.83 |
| combined_synapse_gain_branch | bucket_sorted/ratio=0.5/100 | 9.48 µs [9.22 µs, 9.57 µs] | 9.40 µs [8.78 µs, 9.41 µs] | 0.99 |
| combined_synapse_gain_branch | bucket_sorted/ratio=0.01/1000 | 99.52 µs [97.97 µs, 104.51 µs] | 91.98 µs [89.17 µs, 94.86 µs] | 0.92 |
| combined_synapse_gain_branch | bucket_sorted/ratio=0.1/1000 | 98.97 µs [95.47 µs, 99.66 µs] | 91.64 µs [83.10 µs, 102.70 µs] | 0.93 |
| combined_synapse_gain_branch | bucket_sorted/ratio=0.5/1000 | 81.61 µs [81.38 µs, 83.63 µs] | 82.65 µs [82.21 µs, 82.96 µs] | 1.01 |
| combined_synapse_gain_branch | bucket_sorted/ratio=0.01/10000 | 1.26 ms [1.22 ms, 1.51 ms] | 945.42 µs [937.78 µs, 975.85 µs] | 0.75 |
| combined_synapse_gain_branch | bucket_sorted/ratio=0.1/10000 | 1.19 ms [1.17 ms, 1.29 ms] | 986.01 µs [922.97 µs, 1.10 ms] | 0.83 |
| combined_synapse_gain_branch | bucket_sorted/ratio=0.5/10000 | 1.19 ms [1.13 ms, 1.29 ms] | 1.16 ms [1.05 ms, 1.53 ms] | 0.97 |
| combined_synapse_gain_branch | bucket_sorted/ratio=0.01/100000 | 34.37 ms [23.51 ms, 35.56 ms] | 15.80 ms [13.70 ms, 25.68 ms] | 0.46 |
| combined_synapse_gain_branch | bucket_sorted/ratio=0.1/100000 | 29.96 ms [20.91 ms, 34.73 ms] | 17.65 ms [14.63 ms, 25.12 ms] | 0.59 |
| combined_synapse_gain_branch | bucket_sorted/ratio=0.5/100000 | 27.37 ms [19.68 ms, 34.95 ms] | 27.10 ms [18.01 ms, 35.46 ms] | 0.99 |
| combined_synapse_gain_branch | tied/ratio=0.01/10 | 1.06 µs [1.02 µs, 1.18 µs] | 1.04 µs [1.01 µs, 1.43 µs] | 0.98 |
| combined_synapse_gain_branch | tied/ratio=0.1/10 | 1.01 µs [1.01 µs, 1.05 µs] | 1.03 µs [1.01 µs, 1.05 µs] | 1.02 |
| combined_synapse_gain_branch | tied/ratio=0.5/10 | 916 ns [870 ns, 1.36 µs] | 923 ns [877 ns, 1.19 µs] | 1.01 |
| combined_synapse_gain_branch | tied/ratio=0.01/100 | 7.86 µs [7.72 µs, 10.58 µs] | 8.03 µs [7.89 µs, 9.80 µs] | 1.02 |
| combined_synapse_gain_branch | tied/ratio=0.1/100 | 8.35 µs [7.99 µs, 8.84 µs] | 8.06 µs [8.00 µs, 8.25 µs] | 0.97 |
| combined_synapse_gain_branch | tied/ratio=0.5/100 | 7.00 µs [6.81 µs, 9.81 µs] | 7.20 µs [7.17 µs, 9.59 µs] | 1.03 |
| combined_synapse_gain_branch | tied/ratio=0.01/1000 | 79.29 µs [77.83 µs, 105.14 µs] | 79.00 µs [78.44 µs, 99.52 µs] | 1.00 |
| combined_synapse_gain_branch | tied/ratio=0.1/1000 | 75.20 µs [74.86 µs, 106.44 µs] | 80.69 µs [74.73 µs, 94.92 µs] | 1.07 |
| combined_synapse_gain_branch | tied/ratio=0.5/1000 | 65.89 µs [64.70 µs, 73.86 µs] | 66.86 µs [65.90 µs, 69.36 µs] | 1.01 |
| combined_synapse_gain_branch | tied/ratio=0.01/10000 | 866.41 µs [865.76 µs, 1.05 ms] | 883.14 µs [875.23 µs, 1.03 ms] | 1.02 |
| combined_synapse_gain_branch | tied/ratio=0.1/10000 | 872.19 µs [854.66 µs, 1.46 ms] | 1.18 ms [877.88 µs, 1.93 ms] | 1.35 |
| combined_synapse_gain_branch | tied/ratio=0.5/10000 | 849.99 µs [836.22 µs, 1.27 ms] | 827.07 µs [798.47 µs, 992.05 µs] | 0.97 |
| combined_synapse_gain_branch | tied/ratio=0.01/100000 | 21.86 ms [12.68 ms, 25.22 ms] | 12.94 ms [12.76 ms, 22.52 ms] | 0.59 |
| combined_synapse_gain_branch | tied/ratio=0.1/100000 | 22.05 ms [12.80 ms, 22.12 ms] | 14.78 ms [12.54 ms, 19.32 ms] | 0.67 |
| combined_synapse_gain_branch | tied/ratio=0.5/100000 | 22.17 ms [14.16 ms, 22.98 ms] | 22.93 ms [15.73 ms, 27.52 ms] | 1.03 |
| combined_synapse_gain_branch | ordered/ratio=0.01/10 | 1.02 µs [1.00 µs, 1.56 µs] | 1.01 µs [992 ns, 1.19 µs] | 0.99 |
| combined_synapse_gain_branch | ordered/ratio=0.1/10 | 1.07 µs [1.02 µs, 1.44 µs] | 1.08 µs [1.00 µs, 1.17 µs] | 1.02 |
| combined_synapse_gain_branch | ordered/ratio=0.5/10 | 925 ns [910 ns, 1.08 µs] | 906 ns [903 ns, 1.21 µs] | 0.98 |
| combined_synapse_gain_branch | ordered/ratio=0.01/100 | 8.23 µs [7.75 µs, 16.98 µs] | 8.29 µs [7.95 µs, 12.27 µs] | 1.01 |
| combined_synapse_gain_branch | ordered/ratio=0.1/100 | 8.86 µs [8.76 µs, 11.95 µs] | 10.07 µs [8.28 µs, 10.77 µs] | 1.14 |
| combined_synapse_gain_branch | ordered/ratio=0.5/100 | 7.53 µs [7.34 µs, 7.61 µs] | 7.20 µs [7.12 µs, 7.57 µs] | 0.96 |
| combined_synapse_gain_branch | ordered/ratio=0.01/1000 | 88.66 µs [84.10 µs, 92.62 µs] | 79.97 µs [76.91 µs, 83.00 µs] | 0.90 |
| combined_synapse_gain_branch | ordered/ratio=0.1/1000 | 76.14 µs [76.04 µs, 93.47 µs] | 78.65 µs [75.70 µs, 85.53 µs] | 1.03 |
| combined_synapse_gain_branch | ordered/ratio=0.5/1000 | 68.20 µs [64.50 µs, 82.36 µs] | 68.78 µs [67.83 µs, 68.99 µs] | 1.01 |
| combined_synapse_gain_branch | ordered/ratio=0.01/10000 | 1.00 ms [885.68 µs, 1.06 ms] | 891.47 µs [885.64 µs, 1.06 ms] | 0.89 |
| combined_synapse_gain_branch | ordered/ratio=0.1/10000 | 962.33 µs [937.89 µs, 1.35 ms] | 860.89 µs [834.48 µs, 867.61 µs] | 0.89 |
| combined_synapse_gain_branch | ordered/ratio=0.5/10000 | 927.19 µs [833.50 µs, 1.26 ms] | 865.15 µs [855.31 µs, 914.44 µs] | 0.93 |
| combined_synapse_gain_branch | ordered/ratio=0.01/100000 | 20.91 ms [12.25 ms, 25.86 ms] | 15.48 ms [14.75 ms, 23.95 ms] | 0.74 |
| combined_synapse_gain_branch | ordered/ratio=0.1/100000 | 21.13 ms [12.49 ms, 23.58 ms] | 16.49 ms [15.63 ms, 22.51 ms] | 0.78 |
| combined_synapse_gain_branch | ordered/ratio=0.5/100000 | 22.91 ms [15.45 ms, 27.45 ms] | 20.01 ms [15.19 ms, 25.95 ms] | 0.87 |

Reading: on random input, selection is 2.5 to 14 times faster for intermediates from n = 100, 1.2 to 1.6 times faster for the final cap from n = 1,000, and 1.4 to 4.8 times faster for the synapse branch at retention ratios 0.01 and 0.1 from n = 100. At ratio 0.5 the work is a full sort either way and stays within noise. Ordered and tied input run at parity or better from n = 100 because of the in-order fast path; before that path existed, three runs measured ordered intermediates at n = 100,000 at 127 µs (legacy) against 383 µs (new), and the ordered final cap at 4.94 ms against 9.98 ms. Small pools (n = 10) differ by a few nanoseconds, within run-to-run spread. The two cells above 1.3 (`multi_hop_final tied/1000` 1.42, `combined tied/ratio=0.1/10000` 1.35) have new-side ranges that overlap the legacy ranges ([63.5, 105.8] µs against [61.6, 111.1] µs, and [0.88, 1.93] ms against [0.85, 1.46] ms), so they are noise rather than a stable regression.

### Peak memory (affected operation)

Printed by the same bench as `PEAK` lines, one untimed call each. Below n = 100,000 neither side raises the high-water mark (0 KiB), because the allocator reuses freed memory. At n = 100,000:

| stage | input | legacy | new |
|---|---|---|---|
| multi_hop_intermediates | random | 1,904 KiB | 780 KiB |
| multi_hop_final | random | 2,736 KiB | 780 KiB |
| combined_synapse_gain_branch | all shapes | about 21 MB | about 21 MB |

The combined branch is dominated by the combined candidate vector itself (about 21 MB at 100K), which both versions build, so its peak does not separate them. One combined random cell (ratio 0.01: 11,284 KiB legacy, 21,092 KiB new) and its neighbour (ratio 0.5: 21,200 KiB legacy, 0 KiB new) swap with allocator reuse between ids rather than with the code.

### End-to-end detector (enclosing workload)

Command: `cargo bench --bench issue_2615_multi_hop_e2e -- --warm-up-time 2 --measurement-time 6 --noplot`. The bench calls only public API, so it builds on both trees. Two binaries were built once: head, and the same tree with the Develop `multi_hop.rs` and `filtering.rs` swapped in (pre-change). They then ran alternately, head then pre-change, six times. Every run returned 50 candidates at every size (the cap is reached).

| synthetic creature (inputs × hidden × outputs) | head median of 6 | pre-change median of 6 | pre-change / head, per pair | median ratio |
|---|---|---|---|---|
| 8 × 8 × 2 | 550.1 µs | 568.5 µs | 1.046, 1.045, 0.840, 1.019, 1.056, 0.757 | 1.03 |
| 32 × 32 × 4 | 5.073 ms | 5.403 ms | 1.026, 1.041, 1.014, 1.170, 1.107, 1.097 | 1.07 |
| 96 × 96 × 8 | 41.24 ms | 42.06 ms | 1.007, 1.039, 1.015, 0.590, 1.043, 1.481 | 1.03 |

Head was faster in 15 of 18 pairs. In each of the three pairs that went the other way, the head run was 23 to 71 % above the other five head runs at that size, which is load on the machine rather than the code. The detector spends most of its time evaluating paths, not ranking, so the end-to-end gain is small: about 3 to 7 %. There is no regression at any size.

Peak memory above the pre-call level, one untimed call, runs 1 and 6: head 84–116 / 28 / 696 KiB against pre-change 152 / 36–44 / 740 KiB (8 × 8 × 2 / 32 × 32 × 4 / 96 × 96 × 8).

Owner step: repeat the stage and detector benches on a quiet machine to confirm the indicative gains.

```mermaid
flowchart LR
    A[items] --> B{k is 0}
    B -- yes --> Z[empty]
    B -- no --> C{already in order}
    C -- yes --> D[truncate k]
    C -- no --> E{len at most 2k}
    E -- yes --> F[stable sort, truncate k]
    E -- no --> G[select by key then position, sort kept]
    D --> H[top k, stable-sort order]
    F --> H
    G --> H
```

## Acceptance Criteria

- **met** — Deterministic Rust differential tests against the pre-change implementation kept in test code: `src/analysis/implementation_tests/issue_2615_multi_hop_ranking_test.rs` keeps verbatim copies of the Develop intermediate and final ranking and compares exact ordered paths, UUIDs and gains as bit patterns, at sizes 0, 1, 9, 10, 11, 20, 21, 40, 200 (intermediates) and 0, 49, 50, 51, 100, 101, 500 (final), with repeated values, signed zeros, NaN and ±inf, and fixed-seed sweeps. It also runs the whole detector with an elapsed deadline (empty result), with no deadline against a far-future deadline (identical paths), and checks the output is capped, non-empty and non-increasing. `src/analysis/implementation_tests/issue_2615_filtering_differential_test.rs` keeps the Develop `truncate_combined_synapse_candidate_sets` verbatim and compares helpful, harmful and coordinated lists exactly in both normal and deadline (diversify) modes, at limits 0, 1, n − 1, n, n + 1 and unbounded, with ties across categories, signed zeros, NaN payloads and 300 seeded cases. `large_tied_pool_takes_partial_path_and_matches_legacy` (120 tied candidates, limits 1 to 61) makes sure the partial path, not the small-list path, is the one compared.
- **met** — Reproducible release-mode benchmark on synthetic fixtures: `benches/issue_2615_partial_selection.rs` (pools 10 to 100K, retention ratios 0.01, 0.1 and 0.5, random, bucket-sorted, tied and ordered keys, each stage separately) and `benches/issue_2615_multi_hop_e2e.rs` (end-to-end detector). Command, hardware, toolchain, repeated before/after timings with spread, and peak memory are above. Allocation counts are not reported, for the reason under Undiscoverable Facts. No timing threshold is in CI.
- **met** — Evidence in the PR: this file. The change has a measured benefit on random and bucket-sorted pools, parity on ordered and tied pools, and no regression end to end. It is Rust only, and no public signature changes.

## Test Plan

- `cargo test -q --lib -- ranking_tests differential_tests top_k` passed. A mutation check (tie-break reversed in the helper) made 9 of the ranking and differential tests fail, so they detect a tie-order mistake; the mutation was reverted.
- Added `ordered_and_tied_input_above_twice_k_matches_stable_sort` in `src/analysis/utils/top_k.rs` for the in-order fast path.
- `cargo test -q --test issue_2614_partial_selection` passed (the #2614 differential tests share the helper).
- `docs/BENCHMARKS.md` lists both new suites, and the suite counts are 53.
- The two test files live in `src/analysis/implementation_tests/` and are declared from `multi_hop.rs` and `filtering.rs` behind `#[cfg(test)] #[path = …]`, because they test private items. Keeping them outside `src/analysis/{synapse,scoring,recommendation,shared}/` leaves the chunk 8b audit ledger (`docs/audits/security-sweep-chunk-08b-synapse-scoring-recommendation.md`), which covers production files, unchanged; its ledger tests pass.
- `cargo fmt --check` clean. `cargo clippy -q --all-targets --all-features -- -D warnings` clean. `RUSTDOCFLAGS="-D warnings" cargo doc -q --no-deps` clean.
- `cargo test -q --no-fail-fast --lib --tests --all-features -- --test-threads=2`: 329 test binaries passed. Two failed, `issue_2055_runlib_cargo_home_path` and `issue_2072_canonical_runlib`, both with `rm: command not found` from the shell cleanup step inside the test's restricted `PATH`. They exercise `runlib.sh`, which this change does not touch, so this is the container, not the diff; CI is the check for them.
- `./quality.sh` could not run to the end here because `shellcheck` is not installed in this container. Its remaining steps (cargo install pinning, PR summary location, fuzz lockfile, clippy, check, tests, docs) were run one by one as above.
