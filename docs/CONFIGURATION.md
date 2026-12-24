# ⚙️ Configuration Reference

This is the **single, authoritative** reference for every runtime environment
variable that tunes `neat_ai_discovery`. The code-side origin is
[`src/config/`](../src/config/).

> **Single source of truth.** Do not copy this table into `README.md`,
> `AGENTS.md`, or anywhere else. Both of those documents link here. When you add
> or change an environment variable, update **this file only** — see
> [CONTRIBUTING.md](../CONTRIBUTING.md).

All discovery variables use the `NEAT_AI_DISCOVERY_` prefix. Boolean toggles
accept `1`/`true`/`yes` to enable, and any other value leaves them off, unless
the row says otherwise. This general rule covers
`NEAT_AI_DISCOVERY_VERBOSE`, `NEAT_AI_DISCOVERY_GPU_TIMING`,
`NEAT_AI_DISCOVERY_QUIET_GPU`, `NEAT_AI_DISCOVERY_NEURON_TARGETS_OUTPUT_ONLY`,
`NEAT_AI_DISCOVERY_TIMING` and `NEAT_AI_DISCOVERY_GPU_METRICS`: only
`1`/`true`/`yes` enable them (trimmed and case-insensitive); any other value,
including `0`, `false`, `no`, `on` or empty, leaves them off. Before
Issue #2467, any set value enabled them. The toggles that default on,
`NEAT_AI_DISCOVERY_CPU_PRE_REJECT` and `NEAT_AI_DISCOVERY_HIDDEN_SQUASH_PRUNE`,
stay on for any value other than `0`/`false`/`no`. Unset means the documented
default applies.

For numeric variables, an **unparsable** value is treated as unset, so the
default applies. An **out-of-range** value either falls back to the default or
is clamped, depending on the variable. Each row says which, and the row is
authoritative for its variable.

**Guard opt-outs log a `WARN`** (Issue #2468). When an explicitly set value
switches a guard off (for example `0`, or `false`/`no` on a toggle that defaults
on), or an unparsable value leaves a guard off or uncapped, the reader logs one
`tracing::warn!` at the read site. The event names the variable, the raw value
and the guard it disables. Each distinct value is logged once per process, not
on every read. An unset variable logs nothing. The rows below keep their own
rules for everything else.

**Surrounding whitespace is always tolerated** on numeric variables
(Issue #2006) — `" 5 "` and `"5\n"` tune the knob exactly as `"5"` does, so a
value carried in from a shell heredoc or a YAML `env:` block is not silently
dropped.
Most numeric readers go through the one
[`config::helpers::parse_env`](../src/config/helpers.rs) rule: missing → unset,
whitespace trimmed, unparsable → unset. The hand-rolled readers in
[`src/config/user_facing.rs`](../src/config/user_facing.rs) also trim and parse;
their fallback and range rules are those in the row.

## Library & logging

| Variable | Default | Description |
|----------|---------|-------------|
| `NEAT_AI_DISCOVERY_LIB_PATH` | host-defined | Host-loader variable: this library never reads it (no reader in `src/`). The host application's loader reads it to locate the compiled library; see [README.md](../README.md) and [GPU_GUIDE.md](GPU_GUIDE.md). |
| `RUST_LOG` | `warn` | Structured log filter for `tracing` (e.g. `neat_ai_discovery=info`). An invalid filter silently falls back to `warn`. A subscriber the host installed before the library initialises wins, and this library does not apply `RUST_LOG`. |
| `NEAT_AI_DISCOVERY_VERBOSE` | off | Enable verbose logging. |

## GPU

| Variable | Default | Description |
|----------|---------|-------------|
| `NEAT_AI_DISCOVERY_GPU` | auto | GPU policy, read once per process. Unset, empty, `auto` or `on` (trimmed, case-insensitive) allow the GPU. `off` performs no native GPU probing or analysis (`check_gpu_available` reports `gpuAvailable: false` / `gpu_permanent`, `analyze_parallel` fails with `gpu_permanent`). Any other value fails closed: the GPU is refused with `errorKind: "data_validation"` naming the accepted values (auto, on, off). See [FFI_API.md](FFI_API.md#gpu-lifecycle-contract-issue-2588). |
| `NEAT_AI_DISCOVERY_GPU_BATCH_SIZE` | auto | Override GPU batch size (64–4096). |
| `NEAT_AI_DISCOVERY_GPU_TIMING` | off | Enable GPU kernel profiling. |
| `NEAT_AI_DISCOVERY_QUIET_GPU` | off | Suppress Mesa/libEGL debug output. |
| `NEAT_AI_DISCOVERY_GPU_STALL_WINDOW_SECS` | 30 | How long a submitter tolerates **no GPU-thread progress** before declaring the device wedged (Issue #1933). The GPU thread publishes a liveness heartbeat at every observable step (request dequeued, sub-batch submitted, buffer map completed, device poll returning idle, request completed); a submitter waits in a bounded loop and gives up within this window instead of burning the full 60–300s batch timeout. A slow-but-advancing GPU keeps resetting the window and is never flagged. `0` disables the guard, leaving the absolute batch timeout as the only bound; a positive value is clamped to `1–600` (so a value above 600 becomes 600); an unparsable value falls back to the default 30. Raise it on a genuinely slow machine. |
| `NEAT_AI_DISCOVERY_GPU_RETRY_LIMIT` | 3 | Maximum consecutive device-lost recovery attempts on the GPU work queue before the pass fails. Accepted range `0–10`; invalid or above-10 values log a warning naming the variable and fall back to the default; `0` disables device-lost recovery and logs a warning saying so (Issue #2364). |
| `NEAT_AI_DISCOVERY_ZERO_COPY` | auto-detect | Force-enable (`1`/`true`) or force-disable (`0`/`false`) zero-copy GPU buffers, overriding hardware auto-detection. Unset lets the library decide from the adapter. |

## Streaming & Parquet

> **Reach (Issue #1987).** The first four rows below are **defined and parsed,
> but not consumed by `analyze_parallel`** — they configure the tiered/streaming
> caches, which are constructed only by tests and benches (see
> [CACHE_TUNING.md § Appendix](CACHE_TUNING.md#appendix--tiered-cache-test-and-bench-only)).
> To tune the production analysis cache use `max_analysis_memory_mb`,
> `NEAT_AI_DISCOVERY_FOCUS_RANKING_MEMORY_MARGIN_MB` or
> `NEAT_AI_DISCOVERY_MAX_PARQUET_DECODE_MB` instead.

| Variable | Default | Description |
|----------|---------|-------------|
| `NEAT_AI_DISCOVERY_MAX_CACHED_BLOCKS` | adaptive | Max blocks in the streaming Parquet cache. Defined, parsed, **not consumed by `analyze_parallel`**: the only in-tree `StreamingRecordCache::new` call site passes `None`, and `LruRecordCache` — its other reader — is never constructed in production. |
| `NEAT_AI_DISCOVERY_PREFETCH_DEPTH` | 2 | Streaming prefetch depth. Defined, parsed, **not consumed by `analyze_parallel`**: read only by `get_streaming_config_from_env`, which has no caller. |
| `NEAT_AI_DISCOVERY_PRELOAD_ALL` | off | Disable streaming and use full Parquet preload. Defined, parsed, **not consumed by `analyze_parallel`**: it feeds `is_streaming_enabled()`, which no production code calls. It does **not** force the production cache to pre-load, in either direction. |
| `NEAT_AI_DISCOVERY_BLOCK_SIZE` | 10000 | Streaming block size in records, clamped to `10–100000`. Defined, parsed, **not consumed by `analyze_parallel`**: only `StreamingRecordCache` reads it. |
| `NEAT_AI_DISCOVERY_SESSION_TTL_SECS` | 3600 | Streaming session TTL for orphan cleanup, in seconds. Clamped to `60–86400`; an unparsable value falls back to `3600`. |

## Focus selection & ranking

| Variable | Default | Description |
|----------|---------|-------------|
| `NEAT_AI_DISCOVERY_NEURON_TARGETS_OUTPUT_ONLY` | off | Force output-only focus targets. |
| `NEAT_AI_DISCOVERY_SOURCE_INPUT_INDEX_BIAS` | off | Bias toward newer input indices. |
| `NEAT_AI_DISCOVERY_FOCUS_UNUSED_OBSERVATIONS` | off | Prioritise unused input neurons. |
| `NEAT_AI_DISCOVERY_FOCUS_EXCLUDE_CONSTANT_NEURONS` | off | Exclude functionally-constant hidden neurons (zero activation variance) from focus-slot eligibility so they stop wasting slots on candidates that can never succeed; they remain available to the constant-neuron removal path. Slot-waste is surfaced as `focus_ineligible_constant` (Issue #1624). |
| `NEAT_AI_DISCOVERY_FOCUS_IMPACT_GATE` | off | Gate out neurons whose structural impact magnitude is below `NEAT_AI_DISCOVERY_FOCUS_IMPACT_GATE_THRESHOLD` from focus-slot eligibility. Complements the constant filter above by catching *non-constant* near-zero-impact neurons (~31.6% of neurons had `\|impact\| < 1e-6` in production, Issue #1631) that no change can move. Gated count is surfaced as `focus_ineligible_low_impact` (Issue #1635). |
| `NEAT_AI_DISCOVERY_FOCUS_IMPACT_GATE_THRESHOLD` | 1e-6 | Impact-magnitude gate: neurons with `\|impact\| <` this value are gated out when the gate above is enabled (retain-on-equal at the boundary). Positive finite values only; invalid or non-positive values fall back to the default (Issue #1635). |
| `NEAT_AI_DISCOVERY_CONSTANT_SOURCE_EFFECT_THRESHOLD` | dynamic | Constant-source folding threshold. Unset, empty or invalid: dynamic (`1e-7` scaled by source variance). Any finite value `> 0` (including `1e-7`) is used as-is and disables the variance scaling (Issue #2472). `0` disables constant-source folding. |
| `NEAT_AI_DISCOVERY_FOCUS_RANKING_MEMORY_BUDGET_MB` | unset | Cap focus-ranking eager pre-load size in MB. When set and projected size (file × 3) exceeds the budget, lazy mode is used with a structured `WARN` log (Issue #1172). |
| `NEAT_AI_DISCOVERY_MAX_PARQUET_DECODE_MB` | half of total RAM | Decode ceiling for a Parquet read. Readers compare selected-column footer estimates with the ceiling before constructing Arrow batches, for the whole eager selection or each row group in filtering, folding and streaming readers, then keep cumulative per-record charging as a second check. The analysis phase's own memory budget takes precedence; this variable bounds paths without a caller budget (visualisation snapshot export, focus gradients, streaming readers and activation summaries) and also caps the exporter's dense neuron × observation grid. Footer estimates include the decoded `neuron_uuid` strings, taken from the footer's size statistic or from an encoding-aware batch bound when that statistic is absent (Issue #2507). A footer which misstates its own statistics is outside this protection. Unset / invalid / `0` falls back to half of total system RAM (Issue #1869). |
| `NEAT_AI_DISCOVERY_FOCUS_RANKING_MEMORY_MARGIN_MB` | 1024 | Safety margin (MB) reserved from OS-available memory when deciding eager-vs-lazy focus-ranking pre-load. `0` reserves no margin; unset / invalid values fall back to the default. |
| `NEAT_AI_DISCOVERY_FOCUS_RANKING_BUDGET_MS` | 120000 (eager); scaled for lazy | Wall-clock budget for focus ranking; a run that exceeds it aborts with a structured `Timeout` error so the caller falls back to local ranking. When **unset**, the default is scaled by loading mode and projected dataset size — eager keeps the flat 120 s, while a *lazy* pass earns `4 × 120 s + 20 ms per projected MB` so a legitimate lazy fallback finishes instead of aborting into degraded recorded-error aggregation (Issue #3172). An explicit value **wins verbatim** and is never scaled; `0` disables the bound; other values clamp to `[1000, 3600000]` (Issue #1375). |
| `NEAT_AI_DISCOVERY_FOCUS_RANKING_PERF_CLIFF_MS` | 60000 | Perf-cliff threshold for a *lazy* focus-ranking pass; a lazy pass at or above this emits one explicit perf-cliff `WARN` naming the neuron count and projected dataset size. Preload never trips it. `0` disables the warning (Issue #1377). |
| `NEAT_AI_DISCOVERY_FOCUS_RECONSTRUCTION_MISMATCH` | off | Fold each neuron's mean reconstruction-activation delta into its focus score as an additive term. Opt-in (`1`/`true`/`yes`) so the throughput shift can be validated on a reference snapshot first (Issue #1634). |
| `NEAT_AI_DISCOVERY_FOCUS_RECONSTRUCTION_MISMATCH_WEIGHT` | 0.1 | Additive weight applied to the mean reconstruction delta when the signal above is enabled. Non-negative finite values only (`0.0` disables the contribution); invalid or negative values fall back to the default (Issue #1634). |

## Detection thresholds

| Variable | Default | Description |
|----------|---------|-------------|
| `NEAT_AI_DISCOVERY_NOISE_SIGNAL_THRESHOLD` | 2.0 | Noise-to-signal ratio threshold for the noise-signal detection module. Only finite positive values are accepted; unset, unparsable, non-finite, zero and negative values use the module default (#2438). |
| `NEAT_AI_DISCOVERY_DOMINANCE_THRESHOLD` | 2.0 | Input-dominance threshold for input-sensitivity detection. Only finite positive values are accepted; unset, unparsable, non-finite, zero and negative values use the module default (#2438). |
| `NEAT_AI_DISCOVERY_GRADIENT_THRESHOLD` | 10.0 | Gradient threshold for input-sensitivity detection. Only finite positive values are accepted; unset, unparsable, non-finite, zero and negative values use the module default (#2438). |

## Analysis budget & deadlines

| Variable | Default | Description |
|----------|---------|-------------|
| `NEAT_AI_DISCOVERY_MAX_WALL_CLOCK_MINUTES` | 20 | Overall wall-clock cap for discovery time in minutes. The environment value is clamped to 1–120. An FFI-supplied `max_discovery_wall_clock_minutes` takes precedence over it and is clamped to the same 1–120 range, with a warning when clamping changes it (Issue #2460). |
| `NEAT_AI_DISCOVERY_ANALYSIS_RESERVE_MS` | 60000 | Guaranteed minimum window (ms) reserved for synapse/neuron analysis so focus selection + Parquet loading cannot starve it (Issue #1408). Parquet loading is curtailed at `deadline − reserve`; if less than 1s would remain, `analyze_all` fails fast with an actionable error instead of analysing 0/N targets. `0` disables the reserve; other values clamp to `[1, 3600000]`. |
| `NEAT_AI_DISCOVERY_ANALYSIS_RESERVE_FRACTION` | 0.5 | Fraction of the remaining discovery window the reserve may claim (Issue #1408). Effective reserve = `min(ANALYSIS_RESERVE_MS, remaining × fraction)`, so tight budgets are split rather than starving loading. Finite values above `0` are honoured up to `0.9`; values above `0.9` clamp to `0.9`. Non-finite, zero, negative or unparsable values fall back to `0.5`. |
| `NEAT_AI_DISCOVERY_WATCHDOG_STALL_SECS` | off | Abort if no progress for N seconds. Positive values are capped at 86400 seconds (24 hours); larger values clamp to the cap and log a `WARN` with the variable, supplied value and cap (#2405, `MAX_WATCHDOG_STALL_SECS`). `0` and unset leave the watchdog off. An unparsable value also leaves it off, and logs a `WARN` naming the variable and value (#2468). |
| `NEAT_AI_DISCOVERY_WATCHDOG_ABORT_DELAY_SECS` | 2 | Delay between the diagnostic dump and abort, in seconds. Accepted range `0..=60`: a value above 60 is clamped to 60 with a `WARN` naming the variable, the value given and the cap (#2404, `MAX_WATCHDOG_ABORT_DELAY_SECS`); an unparsable value falls back to `2`; `0` aborts immediately after the dump. |

## Candidate generation & pruning

| Variable | Default | Description |
|----------|---------|-------------|
| `NEAT_AI_DISCOVERY_MAX_ADD_NEURON_PER_TARGET` | 3 | Max add-neuron candidates per target within a single batch (range 1–32) (Issue #1140). |
| `NEAT_AI_DISCOVERY_MAX_COORDINATED_PER_TARGET` | 3 | Max coordinated-structural candidates per final-operation target neuron within a single batch (range 1–32). Mirrors the per-target add-neuron cap; applied after the post-discount expected-gain floor and before any cross-target diversity reordering (Issue #1271). |
| `NEAT_AI_DISCOVERY_MIN_DISTINCT_TARGETS_PER_BATCH` | 3 | Minimum distinct target neurons in an emitted add-neuron batch when the candidate pool supports it. The top of the rank-sorted list is reordered to cover this many distinct targets before the per-target cap is applied (range 1–32) (Issue #1193). |
| `NEAT_AI_DISCOVERY_NEURON_RANKING_BANDS` | 10 | Number of reliability bands add-neuron candidates are ranked into (Issue #1924). Candidates are ordered by their improved-sample share (`improvedCount / totalCount`) bucketed into this many bands, with `expectedCreatureScoreGain` breaking ties **within** a band only — the cached corpus measured that estimate at r = −0.61 against success, so it can no longer lift a candidate past a more reliable one. This is the gain-versus-reliability knob: `1` collapses the order back to gain-descending (the pre-#1924 behaviour), larger values hand more of the ordering to reliability. Clamped to `[1, 1000]`. |
| `NEAT_AI_DISCOVERY_MAX_ACTIVATION_CONFIGS_PER_TARGET` | 0 (disabled) | Cap on (orientation × scale) activation configs scanned per (source, target) pair for hidden add-neuron evaluation, after squash-family filtering (Issue #1545). A positive value keeps the `N` configs whose scale is closest to `1.0` and drops numerically-unstable extreme scales first. |
| `NEAT_AI_DISCOVERY_MAX_SOURCES_PER_TARGET` | unlimited | Cap the number of priority-ordered source neurons evaluated (sample-build + GPU) per focus target (Issue #1542). `0`/unset/invalid = unlimited (back-compat). |
| `NEAT_AI_DISCOVERY_MIN_EXPECTED_GAIN` | `1e-5` | Minimum **pre-calibration** predicted creature error reduction for emitted add-neuron / add-synapse candidates. Predictions below this screen are dominated by floating-point round-off in the downstream evaluator. The filters compare post-calibration gains, so the screen is converted into that scale by the per-type calibration constant first — the effective floors are `3e-8` (add-neuron) and `3e-9` (add-synapse), never below the `1e-9` noise backstop. Clamped to `[0.0, 1e-2]`; `0.0` disables the floor (Issues #1191, #1778). |
| `NEAT_AI_DISCOVERY_MIN_BYPASS_WEIGHT_FOR_COLLAPSE` | 0.01 | Minimum absolute bypass-synapse weight required to emit a 1-in/1-out hidden-neuron collapse candidate. Bypass weights below this floor mean the chain `a→h→b` contributed nothing meaningful through `h`, so the 4-op coordinated collapse is rejected. Clamped to `[0.0, 0.1]` (Issue #1270). `0` disables the floor. Negative, non-finite or unparsable values fall back to `0.01`. |
| `NEAT_AI_DISCOVERY_CPU_PRE_REJECT` | on | CPU pre-reject screen that runs before the helpful GPU submit (Issue #1544); set `0`/`false`/`no` to disable. Drops helpful add-synapse candidates with no least-squares signal without changing which candidates survive. |
| `NEAT_AI_DISCOVERY_HIDDEN_SQUASH_PRUNE` | on | Squash-aware hidden-target activation scan pruning (Issue #1545); set `0`/`false`/`no` to always scan the full cross-product. A drought escalates the scan back to the full set so pruning can never permanently starve a plateaued creature. |
| `NEAT_AI_DISCOVERY_MODULE_TIERING_HIDDEN_THRESHOLD` | 1000 | Hidden-neuron count above which **expensive**-tier discovery modules are skipped at dispatch on non-escalation passes (Issue #1547). Suppressed during drought / novelty-escalation passes so the full set re-enables. `0` disables it entirely. |
| `NEAT_AI_DISCOVERY_MH_TEMPERATURE` | off | Metropolis-Hastings temperature for probabilistic acceptance. Accepted range `0.01–5.0` (inclusive), read once per process. A value outside the range, or one that is non-finite or unparsable, leaves the feature off (deterministic acceptance) and logs at debug level. An empty or whitespace-only value is treated as unset: the feature stays off and nothing is logged. |
| `NEAT_AI_DISCOVERY_MODULE_RANKING` | drawn per run | How module history ranks the capped coordinated-structural shortlist (Issue #2630). `mean` or `off` keeps the current ranking; `thompson` blends in one Beta sample per module. Unset or blank draws one of the two, evenly, from the run seed. Any other value is an **error** and fails the analysis. Needs `moduleOutcomeTracker` history; without it every run keeps the current ranking. See [Module-History Ranking](DISCOVERY_TYPES.md#module-history-ranking). |
| `NEAT_AI_DISCOVERY_MODULE_RANKING_MIXING` | drawn per run | Share of the ranking weight taken from the sample, `0` to `1` (Issue #2630). `0` is exactly the current ranking. Unset or blank draws `0.25`, `0.5` or `1`, evenly, from the run seed. Any other value is an **error** and fails the analysis. Recorded as not applicable when the run uses `mean`. |
| `NEAT_AI_DISCOVERY_FAN_IN_MODE` | drawn per run | How a detected fan-in pair becomes a candidate (Issue #2631). `fan-in` or `off` keeps the current TANH candidate; `evidence-fusion` also fits an approximate evidence-fusion neuron and returns that one where it does better on held-out rows. Unset or blank draws one of the two, evenly, from the run seed. Any other value is an **error** and fails the analysis. Needs at least two `input` neurons in `creature.neurons`; without them every run keeps the current fan-in. See [Evidence Fusion](DISCOVERY_TYPES.md#evidence-fusion). |
| `NEAT_AI_DISCOVERY_FAN_IN_EVIDENCE_SCALE` | drawn per run | Where the largest recorded input lands before `atanh`, `0.1` to `0.95` (Issue #2631). Larger values bend more and are harder to approximate. Unset or blank draws `0.5`, `0.75` or `0.9`, evenly, from the run seed. Any other value is an **error** and fails the analysis. Recorded as not applicable when the run uses `fan-in`. |
| `NEAT_AI_DISCOVERY_FAN_IN_REDUNDANCY` | drawn per run | Largest correlation between two sources' evidence that may still be fused, `0` to `1` (Issue #2631). `0` fuses nothing with any measured correlation. Unset or blank draws `0.3`, `0.5` or `0.8`, evenly, from the run seed. Any other value is an **error** and fails the analysis. Recorded as not applicable when the run uses `fan-in`. |
| `NEAT_AI_DISCOVERY_BATCH_SUCCESSFUL` | off | Re-enable the disabled batch-successful module (Issue #1059). |
| `NEAT_AI_DISCOVERY_REMOVE_LOW_IMPACT_NOISE_FLOOR` | unset | **Absolute** override for the minimum `net_improvement` a remove-low-impact candidate must clear to reach the FFI response. Applied verbatim, ignoring `costOfGrowth`, and takes precedence over the `_UNITS` form below. Non-negative finite values only; `0.0` disables the floor (test path); invalid values fall back to the denominated default. Sensible band `1e-8`–`1e-3` at the production `costOfGrowth` (Issues #1142, #1814). |
| `NEAT_AI_DISCOVERY_REMOVE_LOW_IMPACT_NOISE_FLOOR_UNITS` | `1.0` | The remove-low-impact noise floor **in units of `costOfGrowth`** — the screened quantity (`boostedSavings − contribution`) is linear in `costOfGrowth`, so the floor is too (Issue #1814). Effective floor is `units × costOfGrowth`, clamped below by the `1e-9` gain-floor noise backstop. Guidance, not validation: the code accepts any finite value of 0 or more. Values below `0.664` let the #1142 numerical-noise class through, and values at or above `1.5` stop a zero-contribution orphan from being pruned. `0.0` disables the floor; negative, non-finite or unparsable values fall back to `1.0`. |
| `NEAT_AI_DISCOVERY_COORDINATED_NOISE_FLOOR_MULTIPLIER` | 1.0 | **Test-only escape hatch.** Multiplier applied to every per-op-count coordinated-structural noise floor; production callers leave it unset. Finite `> 0.0` values only, clamped to `[1e-3, 100.0]`; invalid values fall back to `1.0` (Issue #1142). |

## Drought & novelty escalation

| Variable | Default | Description |
|----------|---------|-------------|
| `NEAT_AI_DISCOVERY_DROUGHT_LOG_THRESHOLD` | 5 | Consecutive trailing empty discovery passes at which the drought diagnostic warn log fires and the `droughtDiagnostic` payload populates on `synapseMetadata` / `neuronMetadata`. Must be `>= 1` (Issue #1202). |
| `NEAT_AI_DISCOVERY_DROUGHT_RESET_AFTER_EPOCHS` | 50 | Operator escape hatch: force a one-shot reset of active target cooldowns after this many consecutive empty discovery passes (Issue #1205). The cooldown tracker is the reset's only clearable input — the candidate-cache half went with `CandidateOutcomeCache` (Issue #1792). Armed by default (Issue #1422); set to `0` to disable. |
| `NEAT_AI_DISCOVERY_DROUGHT_ALARM_EPOCHS` | 100 | Epochs since the creature last accepted a candidate at which a single, durable creature-level drought alarm fires (Issue #1424). Emits a `tracing::warn!` line and a `creatureDroughtAlarm` field carrying the creature uuid, epochs-since-last-acceptance, and an environmental-vs-search-exhaustion classification. Fires once; set to `0` to disable. |
| `NEAT_AI_DISCOVERY_NOVELTY_SUPPRESSION_RATIO` | 0.8 | Fraction of the considered candidate pool that must be cache-suppressed before novelty/diversification escalation engages on a plateaued creature (Issue #1423). Honoured in `(0.0, 1.0]`. |
| `NEAT_AI_DISCOVERY_NOVELTY_GAIN_RELAXATION` | 0.5 | Multiplier applied to the coordinated-structural expected-gain floor when novelty escalation engages, loosening it so structurally-novel candidates survive. Honoured in `(0.0, 1.0]`; never raises the floor above the base constant (Issue #1423). |
| `NEAT_AI_DISCOVERY_REMOVE_NEURON_DROUGHT_FACTOR` | 0.1 | Multiplier applied to a single-op `RemoveNeuron` coordinated candidate's `expectedCreatureScoreGain` while the creature is in a **search-exhaustion** drought (Issue #1448). Engages only when the trailing-failure streak reaches the drought threshold **and** the drought classifies as `search_exhaustion`. Clamped to `[0.001, 1.0]`; `1.0` disables it. |
| `NEAT_AI_DISCOVERY_RISKY_SQUASH_PRIOR` | 0.25 | Cold-start calibration prior multiplier for non-invertible / periodic target activations (SINE, COSINE, GAUSSIAN, SQUARE, ABSOLUTE). Applied while the per-(`change_type`, `target_squash`) bucket has fewer than three failure samples. Clamped to `[0.001, 1.0]` (Issue #1192). |
| `NEAT_AI_DISCOVERY_LOW_SUCCESS_RATE_THRESHOLD` | 0.2 | Rolling success-rate threshold below which the creature enters **Conservative** discovery mode (Issue #1132). Honoured in `(0.0, 1.0]`; invalid values fall back to the default. |
| `NEAT_AI_DISCOVERY_CONSERVATIVE_MODE_MAX_EPOCHS` | 20 | Maximum consecutive failed passes Conservative mode persists before it is abandoned and Normal mode resumes. Must be `>= 1`; invalid values fall back to the default. |
| `NEAT_AI_DISCOVERY_CONSERVATIVE_GAIN_MULTIPLIER` | 10.0 | Multiplier applied to the coordinated-structural expected-gain floor (`COORDINATED_MIN_EXPECTED_GAIN`) while Conservative mode is active. Values `< 1.0` are clamped up to `1.0`; the floor never relaxes below the base constant. |
| `NEAT_AI_DISCOVERY_TARGET_COOLDOWN_FAILURES` | 3 | Consecutive per-target failures before a target neuron enters cooldown. Must be `>= 1`; invalid values fall back to the default (Issue #1273). |
| `NEAT_AI_DISCOVERY_TARGET_COOLDOWN_EPOCHS` | 10 | Cooldown duration in epochs for a skipped target neuron. Must be `>= 1`; invalid values fall back to the default. |
| `NEAT_AI_DISCOVERY_BATCH_TARGET_FAILURE_LIMIT` | 1 | Within-batch failures on a single target before subsequent same-target candidates in that batch are short-circuited. Must be `>= 1`; invalid values fall back to the default. |
| `NEAT_AI_DISCOVERY_COOLDOWN_CONSERVATIVE_DIVISOR` | 2 | Divisor that shrinks the target-cooldown epoch window while in Conservative mode so failing targets re-enter focus sooner. Clamped to `[1, 64]`. |
| `NEAT_AI_DISCOVERY_COOLDOWN_EXTENDED_DROUGHT_DIVISOR` | 4 | Divisor applied to the target-cooldown window during an extended drought (last-ditch escape hatch; effective cooldown floored at 2 epochs). Clamped to `[1, 64]`. |

## Memory & recording gates

| Variable | Default | Description |
|----------|---------|-------------|
| `NEAT_AI_DISCOVERY_MIN_AVAILABLE_MEMORY_GB` | 0.5 macOS / 1.0 Linux | Minimum available memory (GB) below which discovery is gated off (Issue #1420). Lower it (e.g. `0.1`) so a small-but-capable ~8GB host can proceed; `0` disables the available-memory gate. Invalid / out-of-range (`0.0–64.0`) values fall back to the platform default. The 4GB total-memory minimum is unaffected. |
| `NEAT_AI_DISCOVERY_INSUFFICIENT_RECORDING_FRACTION` | 1.0 | Fraction of selected focus neurons that must have **zero** Parquet rows before the fail-fast insufficient-recording gate skips synapse/neuron analysis (Issue #1444). The gate detects this with a cheap record-count scan *before* GPU work and surfaces `insufficient_recording` as the dominant rejection reason. Honoured in `(0.0, 1.0]`; `0` disables the gate. |

## Observability & diagnostics

| Variable | Default | Description |
|----------|---------|-------------|
| `NEAT_AI_DISCOVERY_TIMING` | off | Phase timing, emitted as `tracing` debug events (message `phase timing`). Hidden under the default `RUST_LOG=warn`; set `RUST_LOG=neat_ai_discovery=debug` to see it. |
| `NEAT_AI_DISCOVERY_PROFILE` | off | Emit a structured profile as a `tracing` info event (message `profile data`). The only recognised value is `json` (case-insensitive); anything else disables profiling. Hidden under the default `RUST_LOG=warn`; set `RUST_LOG=neat_ai_discovery=info` to see it. |
| `NEAT_AI_DISCOVERY_GPU_METRICS` | off | GPU metrics, emitted as a `tracing` info event (message `GPU metrics`). Hidden under the default `RUST_LOG=warn`; set `RUST_LOG=neat_ai_discovery=info` to see it. |
| `NEAT_AI_DISCOVERY_CALIBRATION_MISS_THRESHOLD` | 10.0 | `actual/expected` ratio above which prediction-vs-actual calibration mismatches are logged via `tracing::warn!`. Must be finite and `> 1.0`; invalid values fall back to the default so the log channel cannot be silenced by a malformed value. |
| `NEAT_AI_DISCOVERY_STRICT_CANDIDATE_RECONCILIATION` | on for debug builds, off for release builds | Trip a `debug_assert!` when a discovery pass cannot account for every considered candidate (Issue #1802), so a newly-added silent drop path fails CI. Set to `0` to force warn-only. The `unaccounted_drop` rejection-breakdown entry and the `tracing::warn!` naming the surface and delta are emitted regardless, so a mismatch is never silent. See [docs/analysis/candidate-reconciliation-1802.md](analysis/candidate-reconciliation-1802.md). |
| `NEAT_AI_DISCOVERY_SAMPLE_PROGRAM` | `sample` on macOS, none elsewhere | Path override for the `sample` binary used for thread-dump diagnostics. Off macOS no sampler is attempted unless this names one (Issue #1934). Diagnostics/tooling only — not a discovery-tuning knob. |

## Set internally by the library

The library writes these variables into its own process environment during GPU
initialisation on Linux. They are not operator tuning knobs. Each one is written
only when it is unset, so a value the host environment already sets wins.

- `EGL_LOG_LEVEL`: set to `fatal` when `NEAT_AI_DISCOVERY_QUIET_GPU` is on.
- `MESA_GLSL_CACHE_DISABLE`: set to `true` when `NEAT_AI_DISCOVERY_QUIET_GPU` is on.
- `MESA_DEBUG`: set to `silent` when `NEAT_AI_DISCOVERY_QUIET_GPU` is on.
- `XDG_RUNTIME_DIR`: when unset, set to a per-user directory,
  `neat-ai-discovery-runtime-<uid>`, under the temp directory. The directory is
  created with mode `0700`. This happens whether or not `NEAT_AI_DISCOVERY_QUIET_GPU`
  is on. An existing path that is not a real directory (a symlink or a file), is
  not owned by this user, or carries group or other permission bits is refused;
  the library then logs a warning and leaves `XDG_RUNTIME_DIR` unset. The XDG_RUNTIME_DIR section of
  [GPU_GUIDE.md](GPU_GUIDE.md) covers the same behaviour.

The three Mesa variables are written only on Linux. The writes happen only while
the process is single-threaded at GPU initialisation. Otherwise they are skipped
with a warning, so a multi-threaded host should set these variables in its own
environment before the process starts.

## Related guides

- [README.md — Troubleshooting](../README.md#troubleshooting)
- [docs/GPU_GUIDE.md](GPU_GUIDE.md) — GPU performance tuning and debugging
- [docs/DROUGHT_PLAYBOOK.md](DROUGHT_PLAYBOOK.md) — diagnosing "no successful candidates" droughts
- [docs/FOCUS_SELECTION.md](FOCUS_SELECTION.md) — focus-selection design and env knobs
- [docs/analysis/candidate-reconciliation-1802.md](analysis/candidate-reconciliation-1802.md) — the fail-loud candidate-reconciliation invariant
