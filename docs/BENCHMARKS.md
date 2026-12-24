# 📊 Benchmark Regression Tracking

This document describes the benchmark comparison workflow for detecting
performance regressions using Criterion.

## 🔍 Overview

The project includes 58 Criterion benchmark suites in `benches/`. The
`benchmark_compare.sh` script automates baseline saving and regression
detection by leveraging Criterion's built-in comparison features.

Baselines are machine-specific — each developer or CI runner saves their own
baseline locally in `target/criterion/`.

## 🧪 Optimisation outcomes

This section records the durable outcomes of past optimisation investigations —
including **negative results** — so the same fruitless approaches are not
re-attempted. Nothing in the code fails when a negative result is lost; the
effort is simply re-spent. These findings were folded here from the PR-summary
archive (Issue #1682).

### 🧭 SIMD / vectorisation of the hot numerical loops

- **Auto-vectorisation first (policy, #1006).** Rely on compiler
  auto-vectorisation before reaching for explicit SIMD (`std::arch`, `wide`, or
  nightly `std::simd`). Explicit SIMD stays out of the codebase unless
  auto-vectorisation is measured insufficient — it adds `unsafe`, extra crates,
  and portability cost. Baselines for the six hot loops
  (`benches/simd_hot_paths.rs`) show the target-simulation (`tanh`) paths are
  ~3–4× slower than the value-domain paths because of the `f32::tanh()` call per
  sample.

- **Negative result — Struct-of-Arrays layout and compiler hints do not help
  (#1009).** An Apple Silicon / NEON assembly audit showed the hot improvement
  functions (`compute_synapse_improvement_and_count`,
  `compute_relu_improvement_and_count`, `compute_activation_improvement_and_count`,
  `compute_source_variance_confidence`, `compute_error_variance`) are blocked
  from auto-vectorisation by **`is_finite()` branches and function-pointer calls**
  — an *algorithmic* blocker, not data layout. `ErrorDistribution::from_errors`,
  which is branch-free over `&[f32]`, already gets full NEON vectorisation.
  Converting to a Struct-of-Arrays layout gave at best 1–3 % at production scale
  and the `.iter().map().collect()` extraction cost usually made it *slower*.
  `#[inline(always)]` (redundant under `lto = "fat"` + `codegen-units = 1`),
  `target-cpu=native`, and `#[target_feature]` were all assessed **not
  applicable** (NEON is baseline on AArch64; the branch-heavy loops would not
  vectorise on x86-64 AVX2 either). **No code changes were warranted** — the
  current AoS layout is the right choice. Do not re-attempt SoA or compiler-hint
  tweaks on these loops without first removing the branch/function-pointer
  blockers.

- **Branch elimination helps only the value-domain paths (caveat, #1075).**
  Eliminating branches from the no-target ("value-domain") paths gave a real
  **30–34 % throughput improvement**. On `tanh`-dominated paths the same change
  was **within noise** (±1–6 %) because `f32::tanh()` per sample dominates the
  loop cost. Optimise the `tanh` paths by attacking the transcendental cost, not
  the surrounding branches.

### ⚙️ Release-profile link-time optimisation (#741)

The release profile pins `lto = "fat"` and `codegen-units = 1`
(`Cargo.toml`, `[profile.release]`). Measured against the full `analyze_all()`
pipeline (`cargo bench --bench parallel_discovery`):

| Scenario (creature size) | Baseline | With LTO | Change |
|--------------------------|----------|----------|--------|
| 5h_100r (small)          | 166.11 ms | 72.87 ms | **−56 %** |
| 20h_200r (medium)        | 113.12 ms | 88.19 ms | **−22 %** |
| 50h_200r (large)         | 295.56 ms | 272.13 ms | **−8 %** |

Smaller creatures gain most because CPU-bound analysis dominates; larger
creatures are more GPU-bound, so the CPU optimisation has less headroom.
**Trade-off:** full release compile time rose from ~12 s to ~3 m 07 s
(~1 m 11 s incremental). Debug builds are unaffected. Keep both settings unless a
future measurement shows the compile-time cost outweighs the runtime win.

## 🚀 Quick Start

**Prerequisite — a quiet host.** Collect benchmark timings on an
otherwise idle machine, on an exclusive runner. Do not run quality gates or
parallel worker jobs on that host while collecting timings. Another job
competing for CPU, GPU or memory bandwidth skews the timings, so a baseline
taken on an idle host compared against a run taken under load can report a
false regression.

**Prerequisite — `bc`.** Comparison mode (`./benchmark_compare.sh`) needs `bc`
and exits 1 before running any suite if it is missing. `--save-baseline` and
`--list` do not need it.

```bash
# 1. Save a baseline (run all benchmarks and record timings)
./benchmark_compare.sh --save-baseline

# 2. Make code changes ...

# 3. Compare against the baseline
./benchmark_compare.sh
```

## ⌨️ Commands

| Command | Description |
|---------|-------------|
| `./benchmark_compare.sh --save-baseline` | Run all benchmarks and save as baseline |
| `./benchmark_compare.sh` | Compare current results against saved baseline |
| `./benchmark_compare.sh --threshold 10` | Set regression threshold to 10% (default: 5%) |
| `./benchmark_compare.sh --bench synapse_counts` | Compare a single benchmark suite |
| `./benchmark_compare.sh --list` | List all available benchmark suites |
| `./benchmark_compare.sh --help` | Show usage information |

## 🌍 Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `BENCHMARK_THRESHOLD` | `5` | Regression threshold percentage — a non-negative number such as `5` or `2.5` |
| `BENCHMARK_BASELINE` | `saved` | Baseline name for Criterion |

## 🧪 Benchmark Suites

The following suites are defined in `Cargo.toml`:

| Suite | Focus |
|-------|-------|
| `analysis_pipeline_clones` | Clone reduction in analysis detection/recommendation pipeline |
| `async_pipeline` | CPU/GPU overlap pipeline throughput |
| `batched_activation` | Batched vs sequential activation evaluation |
| `bfs_allocation` | Visited-set allocation strategies in BFS |
| `cache_eviction` | Cache eviction patterns under memory pressure (Issue #1040) |
| `cache_locality` | Cache access patterns |
| `candidate_pipeline_clones` | Clone reduction in candidate pipeline operations |
| `clone_reduction` | Clone elimination in hot paths |
| `cpu_pre_reject` | CPU pre-reject screen before the helpful GPU submit (Issue #1544) |
| `error_collection` | Lock-free vs mutex-based error collection |
| `fanin_polarity_squash_lookup` | Fan-in polarity conflict conversion, squash lookup cost as candidates grow (Issue #2350) |
| `ffi_marshalling` | FFI JSON marshalling overhead across the FFI boundary (Issue #1040) |
| `gpu_buffer_transfers` | GPU buffer transfer overhead |
| `gpu_helpful_chunk_reuse` | GPU buffer reuse across helpful-batch chunks (Issue #1369) |
| `gpu_shader_workgroup` | GPU shader workgroup optimisation |
| `impact_cache_contention` | Impact computation over a shared cache on wide, deep and diamond-mesh networks (Issue #835) |
| `impact_uuid_cloning` | UUID string cloning in focus/impact hot loops |
| `input_uuid_precompute` | Input-neuron UUID construction on the recording hot path (Issue #1368) |
| `issue_2379_synapse_rescans` | Observation-utilisation and dominant-input detection, synapse rescan cost as creature size grows (Issue #2379) |
| `issue_2614_allocations` | Allocation count, bytes and peak heap of partial top-k selection vs the pre-change full sort, with its own counting allocator and no timings (Issue #2614) |
| `issue_2614_enclosing` | Fan-in detection and layer computation plus hierarchical focus selection, production only, with peak RSS per workload, for before/after runs across a source swap (Issue #2614) |
| `issue_2614_partial_selection` | Partial top-k selection vs the pre-change full sort for fan-in input ranking, the fan-in candidate cap and focus selection (Issue #2614) |
| `issue_2615_multi_hop_e2e` | End-to-end `detect_multi_hop_candidates` timing and peak RSS on synthetic creatures; public API only, so it also runs on the pre-change tree (Issue #2615) |
| `issue_2615_partial_selection` | Partial top-k selection vs full sort + truncate for the multi-hop and combined synapse ranking stages, pools 10 to 100K, random, tied and ordered keys (Issue #2615) |
| `issue_2616_redundant_path_selection` | Redundant-path fan-in selection (pre-change full-sort copy vs the scan stopped by an elapsed deadline before any pair) and pair evaluation, separated (Issue #2616) |
| `issue_2616_redundant_path_enclosing` | Whole redundant-path scan as fan-in grows; base-compatible API for before/after baselines (Issue #2616) |
| `issue_2616_redundant_path_memory` | Peak live heap bytes above baseline (crate tracking allocator, sampled) for the pre-change selection, the head selection and the whole scan; plain-text table, no Criterion timing. Also reports allocator call counts via glibc mtrace when run with `LD_PRELOAD=libc_malloc_debug.so.0 MALLOC_TRACE=/tmp/issue_2616_mtrace.log` (Issue #2616) |
| `issue_2630_module_ranking` | Replayed verified wins and gain per hour of the module-ranking arms on identical histories, candidates, verdicts and budgets, with ranking cost per run; plain-text table, no Criterion timing (Issue #2630) |
| `issue_2631_evidence_fusion` | Verified wins and gain per hour of evidence fusion against the TANH fan-in on identical recorded rows, pairs and budgets, checked on fresh rows, with conversion cost per run and two negative controls; plain-text table, no Criterion timing (Issue #2631) |
| `memory_streaming` | Memory streaming performance |
| `module_tiering_dispatch` | Creature-scale module tiering during discovery dispatch (Issue #1547) |
| `neuron_interning` | Neuron UUID interning |
| `neuron_squash_pruning` | Squash-aware hidden-target `ACTIVATION_SPECS` pruning (Issue #1545) |
| `parallel_discovery` | Parallel discovery throughput |
| `parquet_loading_comparison` | Parquet loading strategy comparison across cache tiers (Issue #1040) |
| `pipeline_utilisation` | Analysis pipeline wall-clock utilisation across `analyze_all()` (Issue #1001) |
| `quality_skip_dispatch` | Quality-based module skipping during dispatch merge (Issue #1074) |
| `queue_submission_copies` | GPU queue submission copy overhead |
| `record_arc_sharing` | Arc-shared `DiscoverRecord` across detection modules (Issue #1543) |
| `removal_scoring` | Loss-aware removal scoring per existing synapse at several sample counts (Issue #2596) |
| `sample_locality` | Sample data locality |
| `sentinel_cluster_partition` | Sentinel-cluster partition cost growth, N vs 4N (Issue #2355) |
| `simd_hot_paths` | SIMD baseline micro-benchmarks for hot numerical loops (Issue #1006) |
| `source_budget` | Per-target source budget (top-K) vs unlimited enumeration (Issue #1542) |
| `squash_normalisation` | Pre-normalised squash string lookup |
| `synapse_counts` | Synapse count pre-computation |
| `synapse_lookup` | Zero-allocation synapse existence and weight lookups |
| `synapse_preparation` | String cloning cost in synapse preparation |
| `tiered_loading` | Tiered cache loading strategies |
| `topology_cache` | Pre-computed topology cache vs repeated map building |
| `topology_scan` | Topology detector long-path and starved-neuron scan cost (Issue #2369) |
| `topology_traversal` | Backtracking vs HashSet clone in topology traversal |
| `upsert_candidate` | Candidate upsert operations |
| `uuid_arc_preparation` | UUID string cloning reduction in analysis preparation (Issue #1036) |
| `uuid_hashing` | Deterministic UUID generation for candidates |
| `vectorisation_audit` | Compiler auto-vectorisation audit of AoS iteration (Issue #1009) |
| `weight_coherence_cache` | Weight coherence detection with topology cache |
| `zero_copy_buffer` | Zero-copy vs traditional GPU buffer sharing (Issue #228) |

**Note:** Most benchmarks require a GPU. Suites that cannot initialise a GPU
are automatically skipped: they exit 0 and record no `change:` line. Any other
non-zero `cargo bench` exit is a failure, not a skip (see Detecting Regressions
below).

## 🔄 Workflow

### 🏁 Initial Setup

Save a baseline on your machine before making performance-sensitive changes:

```bash
./benchmark_compare.sh --save-baseline
```

This runs all 53 benchmark suites and stores results in `target/criterion/`.
If any suite fails, the script names it, finishes the remaining suites, exits 1
and does not announce the baseline as saved.
Suites that exit successfully without recording timings are counted as skipped;
if all are skipped, the script reports that no baseline was recorded.

> **Baselines do not survive `./scripts/runlib.sh`.** That script removes the
> checkout's `target/` after a successful install (Issue #2072), so copy any
> baseline you need to keep out of `target/criterion/` first, or re-run the
> benchmark after installing.

### 🔎 Detecting Regressions

After making changes, compare against the baseline:

```bash
./benchmark_compare.sh
```

The script reports:
- **Regressions** — benchmarks that slowed by more than the threshold
- **Improvements** — benchmarks that sped up by more than the threshold
- **Within threshold** — benchmarks with changes within the acceptable range
- **Failed suites** — suites whose `cargo bench` run exited non-zero (compile
  error, panic, missing `cargo`, missing baseline). The captured output is
  printed to stderr.

A suite skipped because no GPU is available is not a failure and is not listed
under Failed suites.

The exit code is **1** if any regression is detected or any suite fails, even
when no regression was found and even when every suite failed. It is **0**
otherwise. If every suite was skipped, nothing was compared: the script exits 0
and prints `No comparisons were recorded; no regression verdict.` instead of
`No regressions detected.`, so the zero exit is not a verdict.

Comparison continues through every suite after detecting a regression or a
suite failure. The final summary reports the totals and each regression before
the script exits 1, so later results remain available for diagnosis.

### 🔄 Updating the Baseline

After intentional performance changes (e.g., trading speed for correctness),
update the baseline:

```bash
./benchmark_compare.sh --save-baseline
```

### 📈 Interpreting Results

Criterion reports the **median** change with confidence intervals. A result
like `[-2.3% -1.2% +0.1%]` means:

- The lower bound estimate is 2.3% faster
- The point estimate is 1.2% faster
- The upper bound estimate is 0.1% slower

The comparison script uses the **point estimate** (middle value) to determine
whether the threshold has been exceeded.

### 🎯 Single Suite Comparison

To focus on a specific benchmark:

```bash
./benchmark_compare.sh --bench synapse_counts
```

### 🛠️ Running Individual Benchmarks Manually

You can also run Criterion benchmarks directly:

```bash
# Run a single benchmark
cargo bench --bench synapse_counts

# Run with baseline comparison
cargo bench --bench synapse_counts -- --baseline saved

# Save a new baseline
cargo bench --bench synapse_counts -- --save-baseline saved
```

## 🔗 CI Integration

### Benchmark CI Script

The `scripts/benchmark-ci.sh` script provides CI-friendly benchmark verification
with two modes:

```bash
# Verify all benchmarks compile (fast, no GPU needed, default mode)
./scripts/benchmark-ci.sh --compile-only

# Compare against a saved baseline (requires GPU and baseline)
./scripts/benchmark-ci.sh --compare --threshold 10

# List all discovered benchmark suites
./scripts/benchmark-ci.sh --list
```

| Command | Description |
|---------|-------------|
| `./scripts/benchmark-ci.sh` | Verify benchmarks compile (default) |
| `./scripts/benchmark-ci.sh --compile-only` | Explicitly compile-only mode |
| `./scripts/benchmark-ci.sh --compare` | Compare against saved baseline |
| `./scripts/benchmark-ci.sh --threshold N` | Set regression threshold (default: 10%) |
| `./scripts/benchmark-ci.sh --list` | List discovered benchmark suites |
| `./scripts/benchmark-ci.sh --help` | Show usage information |

### CI Workflow

The recommended CI integration has two tiers:

**Tier 1 — Compilation check (every PR):**
Runs `cargo bench --no-run` for every benchmark target to verify benchmarks
compile. This catches compilation regressions without requiring a GPU or
spending time on actual benchmark execution. Runs on standard GitHub Actions
runners.

**Tier 2 — Regression detection (self-hosted runners):**
For environments with consistent hardware, GPU availability and an otherwise
idle host, the comparison mode runs full benchmarks against a saved baseline and
fails if any benchmark regresses by more than the configured threshold or any
suite's benchmark run fails. The runner must be exclusive while timings are
collected: no other job may run on it at the same time. Timing comparison is
on-demand work run on that exclusive host. Tier 1 compile-only stays on ordinary
PR runners. `scripts/benchmark-ci.sh --compare` passes the `benchmark_compare.sh`
exit status through unchanged, including on the first run that saves the
baseline.

### Regression Threshold

The default regression threshold is **10%**. This means a benchmark must slow
down by more than 10% compared to the baseline to be flagged as a regression.

The threshold can be configured via:
- Command-line flag: `--threshold N`
- Environment variable: `BENCHMARK_THRESHOLD=N`

Both paths are validated by `scripts/benchmark_threshold.sh` before the value is
used: `N` must be a non-negative number such as `10` or `2.5`. Anything else —
`abc`, a negative value, or a `bc` expression such as `10^9` that would quietly
put every regression under threshold — is rejected with a non-zero exit before
any comparison runs (Issue #1918).

A 10% default was chosen to balance sensitivity against noise from CI
environment variability. For self-hosted runners with stable hardware and an
otherwise idle host, consider lowering this to 5%.

### Disk Space

Benchmark compilation requires release builds which consume significant disk
space. The CI script compiles benchmarks individually (per-suite) to limit
peak disk usage. The `target/criterion/` directory stores baseline data and
should be cached between runs for comparison mode.

### GPU Benchmarks

Most benchmarks require a GPU. On GitHub Actions runners (no GPU), the
compile-only mode verifies the code compiles correctly. Benchmarks that
cannot initialise a GPU are automatically skipped in comparison mode, and the
skip is not a failure.

**Note:** Benchmarks produce machine-specific results. Meaningful regression
detection requires a self-hosted runner with consistent hardware that is otherwise
idle while timings are collected. The scripts
treat a GPU-less environment as a skip (exit 0, no `change:` line recorded).
Any other non-zero `cargo bench` exit is reported as a failed suite, and the
script exits 1.
