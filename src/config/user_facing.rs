//! User-facing configuration accessors.
//!
//! These functions expose runtime settings that users control via environment
//! variables — GPU tuning, streaming, focus ranking, watchdog, etc.

use std::sync::OnceLock;
use std::time::Duration;

use super::helpers::{
    env_trimmed, parse_bool_env, parse_env, parse_optional_bool_env, warn_guard_disabled,
    warn_guard_invalid,
};

// =============================================================================
// Core user-facing accessors
// =============================================================================

/// Check if verbose logging is enabled (cached).
///
/// Set `NEAT_AI_DISCOVERY_VERBOSE=1` (or `true`/`yes`) to enable. Any other
/// value, including `0`, `false` and `no`, leaves it off (Issue #2467).
pub fn verbose() -> bool {
    static VAL: OnceLock<bool> = OnceLock::new();
    *VAL.get_or_init(|| parse_bool_env("NEAT_AI_DISCOVERY_VERBOSE"))
}

/// Check if GPU kernel timing collection is enabled (cached).
///
/// Set `NEAT_AI_DISCOVERY_GPU_TIMING=1` (or `true`/`yes`) to enable. Any other
/// value, including `0`, `false` and `no`, leaves it off (Issue #2467). Adds ~5%
/// overhead.
pub fn gpu_timing() -> bool {
    static VAL: OnceLock<bool> = OnceLock::new();
    *VAL.get_or_init(|| parse_bool_env("NEAT_AI_DISCOVERY_GPU_TIMING"))
}

/// Parsed `NEAT_AI_DISCOVERY_GPU` switch (Issue #2588).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuMode {
    /// Unset, empty or `auto`: probe and use the GPU when present.
    Auto,
    /// `on`: same admission behaviour as `Auto` (explicit opt-in).
    On,
    /// `off`: refuse every native GPU initialisation.
    Off,
    /// Unrecognised value (original, trimmed): fails closed, GPU refused.
    Invalid(String),
}

/// Parse a raw `NEAT_AI_DISCOVERY_GPU` value (Issue #2588).
///
/// Pure function for testability. Unrecognised values fail closed.
pub fn parse_gpu_mode(raw: Option<&str>) -> GpuMode {
    let Some(raw) = raw else {
        return GpuMode::Auto;
    };
    let trimmed = raw.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "" | "auto" => GpuMode::Auto,
        "on" => GpuMode::On,
        "off" => GpuMode::Off,
        _ => GpuMode::Invalid(trimmed.to_string()),
    }
}

/// The GPU mode from `NEAT_AI_DISCOVERY_GPU` (cached, Issue #2588).
pub fn gpu_mode() -> &'static GpuMode {
    static VAL: OnceLock<GpuMode> = OnceLock::new();
    VAL.get_or_init(|| parse_gpu_mode(std::env::var("NEAT_AI_DISCOVERY_GPU").ok().as_deref()))
}

/// Get the GPU batch size override (cached).
///
/// Set `NEAT_AI_DISCOVERY_GPU_BATCH_SIZE` to a value in 64–4096.
/// Returns `None` if unset or out of range.
pub fn gpu_batch_size_override() -> Option<usize> {
    static VAL: OnceLock<Option<usize>> = OnceLock::new();
    *VAL.get_or_init(|| {
        parse_env::<usize>("NEAT_AI_DISCOVERY_GPU_BATCH_SIZE")
            .filter(|size| (64..=4096).contains(size))
    })
}

/// Maximum accepted value for `NEAT_AI_DISCOVERY_GPU_RETRY_LIMIT` (Issue #2364).
const MAX_GPU_RETRY_LIMIT: u32 = 10;

/// Resolve the GPU retry limit for device-lost recovery from a raw env value
/// (Issue #2364).
///
/// Pure function for testability (no environment access).
///
/// - `None` (variable unset): returns
///   [`DEFAULT_GPU_RETRY_LIMIT`](crate::analysis::gpu::queue::recovery::DEFAULT_GPU_RETRY_LIMIT)
///   with no log — the unset case is normal operation, not misconfiguration.
/// - Unparsable (including empty): emits one `WARN` naming the variable and
///   the raw value, and returns the default.
/// - Above `MAX_GPU_RETRY_LIMIT`: emits one `WARN` naming the variable, the
///   requested value and the maximum, and returns the default.
/// - `0`: emits one `WARN` noting that device-lost recovery is disabled, and
///   returns `0` (the operator's explicit choice is honoured, just surfaced).
/// - `1..=10`: returned as-is, no log.
#[must_use]
pub fn resolve_gpu_retry_limit(raw: Option<&str>) -> u32 {
    use crate::analysis::gpu::queue::recovery::{DEFAULT_GPU_RETRY_LIMIT, GPU_RETRY_LIMIT_ENV};

    let Some(s) = raw else {
        return DEFAULT_GPU_RETRY_LIMIT;
    };

    match s.trim().parse::<u32>() {
        Ok(0) => {
            tracing::warn!(
                env = GPU_RETRY_LIMIT_ENV,
                "{GPU_RETRY_LIMIT_ENV}=0: device-lost recovery is disabled, so the first \
                 device-lost error fails the GPU pass"
            );
            0
        }
        Ok(n) if n > MAX_GPU_RETRY_LIMIT => {
            tracing::warn!(
                env = GPU_RETRY_LIMIT_ENV,
                value = n,
                max = MAX_GPU_RETRY_LIMIT,
                default = DEFAULT_GPU_RETRY_LIMIT,
                "{GPU_RETRY_LIMIT_ENV}={n} is above the maximum of {MAX_GPU_RETRY_LIMIT}; using \
                 the default of {DEFAULT_GPU_RETRY_LIMIT}"
            );
            DEFAULT_GPU_RETRY_LIMIT
        }
        Ok(n) => n,
        Err(_) => {
            tracing::warn!(
                env = GPU_RETRY_LIMIT_ENV,
                value = ?s,
                default = DEFAULT_GPU_RETRY_LIMIT,
                "{GPU_RETRY_LIMIT_ENV}={s:?} is not a valid unsigned integer; using the default \
                 of {DEFAULT_GPU_RETRY_LIMIT}"
            );
            DEFAULT_GPU_RETRY_LIMIT
        }
    }
}

/// Get the GPU retry limit for device-lost recovery (cached).
///
/// Set `NEAT_AI_DISCOVERY_GPU_RETRY_LIMIT` to a value 0–10. Default: 3. An
/// unparsable value or a value above 10 logs a `WARN` naming the variable and
/// falls back to the default; `0` logs a `WARN` noting that device-lost
/// recovery is disabled (Issue #2364). The value is read once per process.
pub fn gpu_retry_limit() -> u32 {
    use crate::analysis::gpu::queue::recovery::GPU_RETRY_LIMIT_ENV;

    static VAL: OnceLock<u32> = OnceLock::new();
    *VAL.get_or_init(|| {
        resolve_gpu_retry_limit(
            std::env::var_os(GPU_RETRY_LIMIT_ENV)
                .map(|v| v.to_string_lossy().into_owned())
                .as_deref(),
        )
    })
}

/// Get the GPU-thread no-progress stall window (Issue #1933).
///
/// Set `NEAT_AI_DISCOVERY_GPU_STALL_WINDOW_SECS` to the number of seconds a
/// submitter tolerates with no GPU-thread progress before declaring the device
/// wedged. Default: 30. Values are clamped to 1–600; `0` disables the guard,
/// leaving the absolute batch timeout as the only bound, and logs a `WARN`
/// naming the variable and value (once per distinct value per process, Issue
/// #2468). Unparsable values fall back to the default.
pub fn gpu_stall_window() -> Duration {
    use crate::analysis::gpu::heartbeat::{
        DEFAULT_GPU_STALL_WINDOW_SECS, GPU_STALL_WINDOW_ENV, MAX_GPU_STALL_WINDOW_SECS,
        MIN_GPU_STALL_WINDOW_SECS,
    };

    let secs =
        parse_env::<u64>(GPU_STALL_WINDOW_ENV).map_or(DEFAULT_GPU_STALL_WINDOW_SECS, |secs| {
            if secs == 0 {
                warn_guard_disabled(
                    GPU_STALL_WINDOW_ENV,
                    &env_trimmed(GPU_STALL_WINDOW_ENV),
                    "the GPU stall detector",
                );
                0
            } else {
                secs.clamp(MIN_GPU_STALL_WINDOW_SECS, MAX_GPU_STALL_WINDOW_SECS)
            }
        });

    Duration::from_secs(secs)
}

/// Environment variable controlling the watchdog stall timeout.
const WATCHDOG_STALL_ENV: &str = "NEAT_AI_DISCOVERY_WATCHDOG_STALL_SECS";

/// Maximum accepted watchdog stall timeout, in seconds (24 hours).
///
/// Keeping the millisecond threshold within `u64` prevents truncation in
/// `watchdog_loop` (Issue #2405).
pub const MAX_WATCHDOG_STALL_SECS: u64 = 86_400;

/// Get the watchdog stall timeout.
///
/// Set `NEAT_AI_DISCOVERY_WATCHDOG_STALL_SECS` to a positive number to enable.
/// Values above `MAX_WATCHDOG_STALL_SECS` (24 hours) are clamped and log a
/// `WARN` naming the variable, supplied value and cap. Returns `None` when
/// disabled (unset or `0`). A non-empty value that does not parse also returns
/// `None`, and logs a `WARN` naming the variable and the value, because the
/// watchdog stays disabled (Issue #2468; once per distinct value per process).
pub fn watchdog_stall_timeout() -> Option<Duration> {
    let secs = match parse_env::<u64>(WATCHDOG_STALL_ENV) {
        Some(secs) => secs,
        None => {
            let raw = env_trimmed(WATCHDOG_STALL_ENV);
            if !raw.is_empty() {
                warn_guard_invalid(WATCHDOG_STALL_ENV, &raw, "the watchdog stays disabled");
            }
            0
        }
    };

    if secs == 0 {
        None
    } else {
        if secs > MAX_WATCHDOG_STALL_SECS {
            tracing::warn!(
                env = WATCHDOG_STALL_ENV,
                value = secs,
                max = MAX_WATCHDOG_STALL_SECS,
                "{WATCHDOG_STALL_ENV}={secs} is above the maximum of \
                 {MAX_WATCHDOG_STALL_SECS} seconds; clamping to \
                 {MAX_WATCHDOG_STALL_SECS}"
            );
        }

        Some(Duration::from_secs(secs.min(MAX_WATCHDOG_STALL_SECS)))
    }
}

/// Environment variable controlling the watchdog abort delay.
const WATCHDOG_ABORT_DELAY_ENV: &str = "NEAT_AI_DISCOVERY_WATCHDOG_ABORT_DELAY_SECS";

/// Default watchdog abort delay, in seconds.
const DEFAULT_WATCHDOG_ABORT_DELAY_SECS: u64 = 2;

/// Maximum accepted value, in seconds, for
/// `NEAT_AI_DISCOVERY_WATCHDOG_ABORT_DELAY_SECS` (Issue #2404).
///
/// The watchdog sleeps for this long between the diagnostic dump and the abort,
/// so an unbounded value would turn the abort into an indefinite hang. Larger
/// values are clamped to this cap.
pub const MAX_WATCHDOG_ABORT_DELAY_SECS: u64 = 60;

/// Get the watchdog abort delay.
///
/// Set `NEAT_AI_DISCOVERY_WATCHDOG_ABORT_DELAY_SECS` to control delay between
/// thread dump and process abort. Default: 2 seconds. Accepted range:
/// `0..=MAX_WATCHDOG_ABORT_DELAY_SECS` (60). `0` aborts immediately after the
/// dump. A value above the cap is clamped to it and logs a `WARN` naming the
/// variable, the value given and the cap (#2404). An unparsable value falls back
/// to 2 seconds.
pub fn watchdog_abort_delay() -> Duration {
    let secs =
        parse_env::<u64>(WATCHDOG_ABORT_DELAY_ENV).unwrap_or(DEFAULT_WATCHDOG_ABORT_DELAY_SECS);

    if secs > MAX_WATCHDOG_ABORT_DELAY_SECS {
        tracing::warn!(
            env = WATCHDOG_ABORT_DELAY_ENV,
            value = secs,
            max = MAX_WATCHDOG_ABORT_DELAY_SECS,
            "{WATCHDOG_ABORT_DELAY_ENV}={secs} is above the maximum of \
             {MAX_WATCHDOG_ABORT_DELAY_SECS} seconds; clamping to \
             {MAX_WATCHDOG_ABORT_DELAY_SECS}"
        );
        return Duration::from_secs(MAX_WATCHDOG_ABORT_DELAY_SECS);
    }

    Duration::from_secs(secs)
}

/// Get maximum streaming cache blocks.
///
/// Set `NEAT_AI_DISCOVERY_MAX_CACHED_BLOCKS` to override adaptive sizing.
/// Returns `None` for adaptive behaviour based on available RAM.
pub fn max_cached_blocks() -> Option<usize> {
    parse_env("NEAT_AI_DISCOVERY_MAX_CACHED_BLOCKS")
}

/// Get streaming prefetch depth.
///
/// Set `NEAT_AI_DISCOVERY_PREFETCH_DEPTH` to control how many blocks ahead
/// to prefetch. Default: 2.
pub fn prefetch_depth() -> usize {
    parse_env("NEAT_AI_DISCOVERY_PREFETCH_DEPTH").unwrap_or(2)
}

/// Check if streaming mode is disabled (full preload requested).
///
/// Set `NEAT_AI_DISCOVERY_PRELOAD_ALL=1` to disable streaming.
pub fn preload_all() -> bool {
    parse_bool_env("NEAT_AI_DISCOVERY_PRELOAD_ALL")
}

/// Default records per streaming block.
pub const DEFAULT_BLOCK_SIZE: usize = 10_000;

/// Minimum records per streaming block.
pub const MIN_BLOCK_SIZE: usize = 10;

/// Maximum records per streaming block.
pub const MAX_BLOCK_SIZE: usize = 100_000;

/// Get the streaming block size.
///
/// Set `NEAT_AI_DISCOVERY_BLOCK_SIZE` to override. Default: 10000.
/// Clamped to 10–100000.
pub fn block_size() -> usize {
    parse_env("NEAT_AI_DISCOVERY_BLOCK_SIZE")
        .unwrap_or(DEFAULT_BLOCK_SIZE)
        .clamp(MIN_BLOCK_SIZE, MAX_BLOCK_SIZE)
}

/// Check if neuron targets should be restricted to output neurons only.
///
/// Set `NEAT_AI_DISCOVERY_NEURON_TARGETS_OUTPUT_ONLY=1` (or `true`/`yes`) to
/// enable. Any other value, including `0`, `false` and `no`, leaves it off
/// (Issue #2467).
pub fn neuron_targets_output_only() -> bool {
    parse_bool_env("NEAT_AI_DISCOVERY_NEURON_TARGETS_OUTPUT_ONLY")
}

/// Check if discovery should focus on unused observations.
///
/// Set `NEAT_AI_DISCOVERY_FOCUS_UNUSED_OBSERVATIONS=1` to enable.
/// Truthy values: `"1"`, `"true"`, `"yes"` (case-insensitive).
pub fn focus_unused_observations() -> bool {
    parse_bool_env("NEAT_AI_DISCOVERY_FOCUS_UNUSED_OBSERVATIONS")
}

/// Whether functionally-constant hidden neurons are excluded from focus-slot
/// eligibility (Issue #1624).
///
/// A hidden neuron whose recorded activation variance is at or below the
/// constant-variance threshold never varies its output, so no structural change
/// feeding it can move the network — every focus slot it occupies is wasted and
/// can never yield a successful add-synapse / add-neuron candidate. When this is
/// enabled such neurons are dropped from the ranked focus list (they remain
/// fully available to the constant-neuron *removal* path). Opt-in so the
/// throughput recovery can be validated on a reference snapshot before it
/// becomes the default.
///
/// Set `NEAT_AI_DISCOVERY_FOCUS_EXCLUDE_CONSTANT_NEURONS=1` to enable.
/// Truthy values: `"1"`, `"true"`, `"yes"` (case-insensitive).
pub fn focus_exclude_constant_neurons() -> bool {
    parse_bool_env("NEAT_AI_DISCOVERY_FOCUS_EXCLUDE_CONSTANT_NEURONS")
}

/// Default additive weight for the reconstruction-mismatch focus signal
/// (Issue #1634).
///
/// The signal adds `weight × meanActivationDelta` to a neuron's focus score, so
/// neurons whose recorded activation cannot be reconstructed from their inputs
/// (a squash/bias/structural gap) rise in the focus budget. A conservative
/// starting value; tune via the weight env var and validate on a reference
/// snapshot per Issue #1631.
pub const DEFAULT_FOCUS_RECONSTRUCTION_MISMATCH_WEIGHT: f32 = 0.1;

/// Whether the reconstruction-mismatch focus signal is enabled (Issue #1634).
///
/// When enabled, focus ranking reconstructs each selectable neuron's activation
/// from its inbound synapses (`bias + Σ from_activation × weight`, squashed) and
/// folds the mean absolute activation delta into the neuron's focus score as an
/// additive term. Poorly-reconstructed neurons — precisely where a
/// squash/bias/structural change is most likely to help — thereby rise in the
/// focus budget.
///
/// Opt-in so the throughput shift can be validated on a reference snapshot
/// before it becomes the default. Set
/// `NEAT_AI_DISCOVERY_FOCUS_RECONSTRUCTION_MISMATCH=1` to enable. Truthy values:
/// `"1"`, `"true"`, `"yes"` (case-insensitive).
pub fn focus_reconstruction_mismatch_enabled() -> bool {
    parse_bool_env("NEAT_AI_DISCOVERY_FOCUS_RECONSTRUCTION_MISMATCH")
}

/// Resolve the reconstruction-mismatch focus weight from a raw env value
/// (Issue #1634).
///
/// Pure function for testability (no environment access). Returns `default`
/// when `raw` is `None`, empty, non-numeric, non-finite, or negative (a
/// negative weight would *penalise* mismatched neurons, inverting the signal).
/// Zero is accepted and disables the additive contribution while leaving the
/// pass enabled.
#[must_use]
pub fn resolve_focus_reconstruction_mismatch_weight(raw: Option<&str>, default: f32) -> f32 {
    raw.and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(default)
}

/// Additive weight applied to a neuron's mean reconstruction activation delta
/// when the reconstruction-mismatch focus signal is enabled (Issue #1634).
///
/// Set `NEAT_AI_DISCOVERY_FOCUS_RECONSTRUCTION_MISMATCH_WEIGHT` to a
/// non-negative finite value to override
/// [`DEFAULT_FOCUS_RECONSTRUCTION_MISMATCH_WEIGHT`]. Invalid or negative values
/// fall back to the default.
pub fn focus_reconstruction_mismatch_weight() -> f32 {
    resolve_focus_reconstruction_mismatch_weight(
        std::env::var("NEAT_AI_DISCOVERY_FOCUS_RECONSTRUCTION_MISMATCH_WEIGHT")
            .ok()
            .as_deref(),
        DEFAULT_FOCUS_RECONSTRUCTION_MISMATCH_WEIGHT,
    )
}

/// Default impact-magnitude gate for focus-slot eligibility (Issue #1635).
///
/// Neurons whose structural impact magnitude is strictly below this value cannot
/// meaningfully move the output, so — like the constant-neuron filter (#1624) —
/// every focus slot they occupy is wasted. Derived from production snapshot
/// mining (Issue #1631): ~31.6% of neurons had `|impact| < 1e-6`.
pub const DEFAULT_FOCUS_IMPACT_GATE_THRESHOLD: f32 = 1e-6;

/// Whether the impact-magnitude focus gate is enabled (Issue #1635).
///
/// When enabled, focus ranking drops neurons whose structural impact magnitude
/// is below [`focus_impact_gate_threshold`] from the ranked focus list. This
/// complements the constant-neuron filter (#1624): a neuron can vary across
/// samples (so it is not constant) yet still have a near-zero downstream impact,
/// which the constant filter leaves in the focus pool. Gated neurons remain
/// fully available to the constant-neuron *removal* path.
///
/// Opt-in so the throughput shift can be validated on a reference snapshot
/// before it becomes the default. Set `NEAT_AI_DISCOVERY_FOCUS_IMPACT_GATE=1` to
/// enable. Truthy values: `"1"`, `"true"`, `"yes"` (case-insensitive).
pub fn focus_impact_gate_enabled() -> bool {
    parse_bool_env("NEAT_AI_DISCOVERY_FOCUS_IMPACT_GATE")
}

/// Resolve the impact-magnitude gate threshold from a raw env value
/// (Issue #1635).
///
/// Pure function for testability (no environment access). Returns `default`
/// when `raw` is `None`, empty, non-numeric, non-finite, or non-positive. A
/// zero or negative gate is rejected because it would gate nothing (every
/// `|impact| >= 0`), silently disabling the feature while it appears enabled.
#[must_use]
pub fn resolve_focus_impact_gate_threshold(raw: Option<&str>, default: f32) -> f32 {
    raw.and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(default)
}

/// The impact-magnitude gate threshold applied when the focus gate is enabled
/// (Issue #1635).
///
/// Set `NEAT_AI_DISCOVERY_FOCUS_IMPACT_GATE_THRESHOLD` to a positive finite
/// value to override [`DEFAULT_FOCUS_IMPACT_GATE_THRESHOLD`]. Invalid,
/// non-positive, or non-finite values fall back to the default.
pub fn focus_impact_gate_threshold() -> f32 {
    resolve_focus_impact_gate_threshold(
        std::env::var("NEAT_AI_DISCOVERY_FOCUS_IMPACT_GATE_THRESHOLD")
            .ok()
            .as_deref(),
        DEFAULT_FOCUS_IMPACT_GATE_THRESHOLD,
    )
}

/// Whether the CPU pre-reject screen runs before the helpful GPU submit
/// (Issue #1544).
///
/// The screen drops helpful add-synapse candidates that provably cannot yield a
/// usable outgoing weight, avoiding a wasted GPU round-trip for candidates the
/// downstream result loop would reject anyway. Enabled by default; set
/// `NEAT_AI_DISCOVERY_CPU_PRE_REJECT=0` (or `false`/`no`) to disable it (e.g.
/// for A/B benchmarking). Unset or unrecognised values keep it enabled. The
/// falsy opt-out logs a `WARN` (once per distinct value per process, Issue #2468).
pub fn cpu_pre_reject_enabled() -> bool {
    const ENV: &str = "NEAT_AI_DISCOVERY_CPU_PRE_REJECT";
    let enabled = parse_optional_bool_env(ENV).unwrap_or(true);
    if !enabled {
        warn_guard_disabled(ENV, &env_trimmed(ENV), "the CPU pre-reject screen");
    }
    enabled
}

/// Whether squash-aware hidden-target activation scan pruning is enabled
/// (Issue #1545).
///
/// When enabled (the default), hidden add-neuron targets scan only the core /
/// history-widened squash set instead of the full `ACTIVATION_SPECS`
/// cross-product, unless the search is escalated (drought / novelty) which
/// restores the full set. Set `NEAT_AI_DISCOVERY_HIDDEN_SQUASH_PRUNE=0` (or
/// `false`/`no`) to disable pruning and always scan the full set — e.g. for A/B
/// benchmarking. Unset or unrecognised values keep pruning enabled. The falsy
/// opt-out logs a `WARN` (once per distinct value per process, Issue #2468).
pub fn hidden_squash_prune_enabled() -> bool {
    const ENV: &str = "NEAT_AI_DISCOVERY_HIDDEN_SQUASH_PRUNE";
    let enabled = parse_optional_bool_env(ENV).unwrap_or(true);
    if !enabled {
        warn_guard_disabled(ENV, &env_trimmed(ENV), "hidden squash-set pruning");
    }
    enabled
}

/// Maximum (orientation × scale) activation configs scanned per (source, target)
/// pair for hidden add-neuron evaluation, after squash-family filtering
/// (Issue #1545).
///
/// `0` (the default) disables the cap — every scale/orientation of the pruned
/// squash set is scanned. A positive value keeps the `N` configs whose scale is
/// closest to `1.0` (the historically productive band) and drops the numerically
/// unstable extreme scales first. Set via
/// `NEAT_AI_DISCOVERY_MAX_ACTIVATION_CONFIGS_PER_TARGET`. Unparsable values fall
/// back to `0` (uncapped). An explicit `0` or an unparsable value logs a `WARN`
/// (once per distinct value per process, Issue #2468).
pub fn max_activation_configs_per_target() -> usize {
    const ENV: &str = "NEAT_AI_DISCOVERY_MAX_ACTIVATION_CONFIGS_PER_TARGET";
    match parse_env::<usize>(ENV) {
        Some(0) => {
            warn_guard_disabled(ENV, &env_trimmed(ENV), "the activation-config cap");
            0
        }
        Some(cap) => cap,
        None => {
            let raw = env_trimmed(ENV);
            if !raw.is_empty() {
                warn_guard_invalid(ENV, &raw, "the activation-config cap is disabled");
            }
            0
        }
    }
}

/// Maximum valid source input index bias.
pub const MAX_SOURCE_INPUT_INDEX_BIAS: f64 = 10.0;

/// Get the source input index bias strength.
///
/// Set `NEAT_AI_DISCOVERY_SOURCE_INPUT_INDEX_BIAS` to a positive finite number
/// up to 10.0. Returns `None` when disabled (unset, empty, out of range, or
/// invalid).
pub fn source_input_index_bias() -> Option<f64> {
    let raw = std::env::var("NEAT_AI_DISCOVERY_SOURCE_INPUT_INDEX_BIAS").ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.parse::<f64>() {
        Ok(v) if v.is_finite() && v > 0.0 && v <= MAX_SOURCE_INPUT_INDEX_BIAS => Some(v),
        _ => {
            tracing::debug!(
                raw_value = trimmed,
                "Ignoring invalid NEAT_AI_DISCOVERY_SOURCE_INPUT_INDEX_BIAS \
                 (expected a finite number in 0.0–{MAX_SOURCE_INPUT_INDEX_BIAS})"
            );
            None
        }
    }
}

/// Maximum number of source neurons evaluated per focus target (Issue #1542).
///
/// For each focus target, synapse and neuron analysis enumerate every eligible
/// upstream source, then sample-build and GPU-evaluate them. On sparse deep
/// creatures (thousands of inputs × several focus targets) this is the dominant
/// wall-clock multiplier.
///
/// Set `NEAT_AI_DISCOVERY_MAX_SOURCES_PER_TARGET` to a positive integer to cap
/// the number of sources that proceed to sample building and GPU evaluation for
/// each target. Sources are already ordered by priority (unused-input bias,
/// input-index bias, hidden interleaving) via `order_eligible_sources`, so the
/// cap deterministically keeps the highest-priority sources and drops the
/// low-priority tail.
///
/// Returns `None` when unset, empty, `0`, or unparsable — preserving the
/// pre-#1542 unlimited behaviour for back-compat. An explicit `0` or an
/// unparsable value logs a `WARN` naming the variable and value (once per
/// distinct value per process, Issue #2468); an empty value is silent.
///
/// Not cached: read per call so `#[serial]` tests and A/B benchmark runs can
/// toggle the budget within a single process (matches `source_input_index_bias`).
pub fn max_sources_per_target() -> Option<usize> {
    const ENV: &str = "NEAT_AI_DISCOVERY_MAX_SOURCES_PER_TARGET";
    let raw = std::env::var(ENV).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.parse::<usize>() {
        Ok(0) => {
            warn_guard_disabled(ENV, trimmed, "the per-target source cap");
            None
        }
        Ok(v) => Some(v),
        Err(_) => {
            warn_guard_invalid(ENV, trimmed, "the per-target source cap is disabled");
            None
        }
    }
}

/// Get the zero-copy buffer override.
///
/// Set `NEAT_AI_DISCOVERY_ZERO_COPY`:
/// - `"1"` / `"true"`: Force-enable
/// - `"0"` / `"false"`: Force-disable
/// - Unset: Auto-detect based on hardware
pub fn zero_copy_override() -> Option<bool> {
    parse_optional_bool_env("NEAT_AI_DISCOVERY_ZERO_COPY")
}

/// Check if Mesa/libEGL warning suppression is requested (Linux only).
///
/// Set `NEAT_AI_DISCOVERY_QUIET_GPU=1` (or `true`/`yes`) to enable. Any other
/// value, including `0`, `false` and `no`, leaves it off (Issue #2467).
pub fn quiet_gpu() -> bool {
    parse_bool_env("NEAT_AI_DISCOVERY_QUIET_GPU")
}

/// Default constant source effect threshold.
pub const DEFAULT_CONSTANT_SOURCE_EFFECT_THRESHOLD: f32 = 1e-7;

/// Get the constant source effect threshold from environment.
///
/// Set `NEAT_AI_DISCOVERY_CONSTANT_SOURCE_EFFECT_THRESHOLD`:
/// - Unset / empty: returns `Some(DEFAULT_CONSTANT_SOURCE_EFFECT_THRESHOLD)`
/// - `0`: returns `None` (folding disabled, logs a `WARN`, Issue #2468)
/// - Positive finite number: returns `Some(value)`
/// - Invalid: returns the default and logs a `WARN` (Issue #2468)
pub fn constant_source_effect_threshold() -> Option<f32> {
    const ENV: &str = "NEAT_AI_DISCOVERY_CONSTANT_SOURCE_EFFECT_THRESHOLD";
    let raw = std::env::var(ENV).ok();
    let Some(raw) = raw else {
        return Some(DEFAULT_CONSTANT_SOURCE_EFFECT_THRESHOLD);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Some(DEFAULT_CONSTANT_SOURCE_EFFECT_THRESHOLD);
    }
    match trimmed.parse::<f32>() {
        Ok(v) if v.is_finite() && v == 0.0 => {
            warn_guard_disabled(ENV, trimmed, "constant-source folding");
            None
        }
        Ok(v) if v.is_finite() && v > 0.0 => Some(v),
        _ => {
            warn_guard_invalid(
                ENV,
                trimmed,
                "constant-source folding uses its default threshold",
            );
            Some(DEFAULT_CONSTANT_SOURCE_EFFECT_THRESHOLD)
        }
    }
}

/// Get the constant source threshold considering both env var override and dynamic calculation.
///
/// If the environment variable is explicitly set, it takes precedence.
/// Otherwise, uses the dynamic threshold based on `source_std_dev_avg`.
///
/// An explicit `0` logs a `WARN` (folding disabled) and an invalid value logs a
/// `WARN` before falling through to the dynamic threshold (Issue #2468).
pub fn constant_source_threshold_with_dynamic(source_std_dev_avg: Option<f32>) -> Option<f32> {
    const ENV: &str = "NEAT_AI_DISCOVERY_CONSTANT_SOURCE_EFFECT_THRESHOLD";
    // Check for explicit env var override first
    let raw = std::env::var(ENV).ok();

    if let Some(raw) = raw {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            match trimmed.parse::<f32>() {
                Ok(v) if v.is_finite() && v == 0.0 => {
                    warn_guard_disabled(ENV, trimmed, "constant-source folding");
                    return None;
                }
                Ok(v) if v.is_finite() && v > 0.0 => return Some(v),
                _ => {
                    warn_guard_invalid(
                        ENV,
                        trimmed,
                        "constant-source folding uses the dynamic threshold",
                    );
                }
            }
        }
    }

    // No explicit override — use dynamic threshold if variance data is available
    match source_std_dev_avg {
        Some(avg) if avg.is_finite() && avg > 0.0 => {
            let scaling_factor = (avg / 0.05).max(1.0);
            let dynamic = DEFAULT_CONSTANT_SOURCE_EFFECT_THRESHOLD * scaling_factor;
            Some(if dynamic.is_finite() {
                dynamic
            } else {
                DEFAULT_CONSTANT_SOURCE_EFFECT_THRESHOLD
            })
        }
        _ => Some(DEFAULT_CONSTANT_SOURCE_EFFECT_THRESHOLD),
    }
}

/// Check if streaming mode is enabled (vs full preload).
///
/// Returns `false` if `NEAT_AI_DISCOVERY_PRELOAD_ALL=1` is set.
pub fn streaming_enabled() -> bool {
    !preload_all()
}

/// Minimum valid Metropolis-Hastings temperature.
pub const MIN_MH_TEMPERATURE: f32 = 0.01;

/// Maximum valid Metropolis-Hastings temperature.
pub const MAX_MH_TEMPERATURE: f32 = 5.0;

/// Get the Metropolis-Hastings temperature for probabilistic acceptance (Issue #1018).
///
/// Set `NEAT_AI_DISCOVERY_MH_TEMPERATURE` to a value in 0.01–5.0 to enable
/// probabilistic acceptance of marginal synapse candidates. When unset,
/// deterministic threshold-based acceptance is used (existing behaviour).
///
/// Returns `None` when disabled (unset, empty, out of range, or invalid).
pub fn mh_temperature() -> Option<f32> {
    static VAL: OnceLock<Option<f32>> = OnceLock::new();
    *VAL.get_or_init(|| {
        let raw = std::env::var("NEAT_AI_DISCOVERY_MH_TEMPERATURE").ok()?;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        match trimmed.parse::<f32>() {
            Ok(v) if v.is_finite() && (MIN_MH_TEMPERATURE..=MAX_MH_TEMPERATURE).contains(&v) => {
                Some(v)
            }
            _ => {
                tracing::debug!(
                    raw_value = trimmed,
                    "Ignoring invalid NEAT_AI_DISCOVERY_MH_TEMPERATURE \
                     (expected a finite number in {MIN_MH_TEMPERATURE}–{MAX_MH_TEMPERATURE})"
                );
                None
            }
        }
    })
}

/// Check if the batch-successful discovery module is enabled (Issue #1059).
///
/// Disabled by default — zero production successes across all creatures in the
/// production discovery cache. Set `NEAT_AI_DISCOVERY_BATCH_SUCCESSFUL=1` to
/// re-enable for experimentation.
pub fn batch_successful_enabled() -> bool {
    parse_bool_env("NEAT_AI_DISCOVERY_BATCH_SUCCESSFUL")
}

/// Get the focus ranking memory budget in megabytes (Issue #1172).
///
/// Set `NEAT_AI_DISCOVERY_FOCUS_RANKING_MEMORY_BUDGET_MB` to cap the eager
/// pre-load size used by [`crate::focus::rank_focus_neurons`] and
/// [`crate::focus::rank_focus_neurons_with_history`]. When set, the projected
/// in-memory size of the parquet file is compared against this budget and
/// lazy mode is selected when the projection exceeds it, with a structured
/// `WARN` log. When unset, the auto-detect path compares the projection against
/// OS-available memory minus `NEAT_AI_DISCOVERY_FOCUS_RANKING_MEMORY_MARGIN_MB`
/// (see [`focus_ranking_memory_margin_mb`]).
///
/// Returns `None` when the variable is unset, empty, non-numeric, or zero.
pub fn focus_ranking_memory_budget_mb() -> Option<u64> {
    let raw = std::env::var("NEAT_AI_DISCOVERY_FOCUS_RANKING_MEMORY_BUDGET_MB").ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.parse::<u64>() {
        Ok(0) => {
            tracing::debug!(
                raw_value = trimmed,
                "Ignoring NEAT_AI_DISCOVERY_FOCUS_RANKING_MEMORY_BUDGET_MB=0 (must be > 0)"
            );
            None
        }
        Ok(v) => Some(v),
        Err(_) => {
            tracing::debug!(
                raw_value = trimmed,
                "Ignoring invalid NEAT_AI_DISCOVERY_FOCUS_RANKING_MEMORY_BUDGET_MB \
                 (expected a positive integer in megabytes)"
            );
            None
        }
    }
}

/// Get the hard ceiling, in megabytes, on the records decoded from a single
/// parquet file (Issue #1869).
///
/// Set `NEAT_AI_DISCOVERY_MAX_PARQUET_DECODE_MB` to bound every parquet decode
/// on paths that carry no explicit caller budget (the visualisation snapshot
/// export, focus gradients). The reader charges each materialised record
/// against the ceiling inside its batch loop and aborts with a typed
/// memory-exhaustion error once it is reached, rather than discovering the
/// overrun after the allocation.
///
/// Returns `None` when the variable is unset, empty, non-numeric, or zero — the
/// caller then falls back to half of total system RAM.
pub fn max_parquet_decode_mb() -> Option<u64> {
    let raw = std::env::var("NEAT_AI_DISCOVERY_MAX_PARQUET_DECODE_MB").ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.parse::<u64>() {
        Ok(0) => {
            tracing::debug!(
                raw_value = trimmed,
                "Ignoring NEAT_AI_DISCOVERY_MAX_PARQUET_DECODE_MB=0 (must be > 0)"
            );
            None
        }
        Ok(v) => Some(v),
        Err(_) => {
            tracing::debug!(
                raw_value = trimmed,
                "Ignoring invalid NEAT_AI_DISCOVERY_MAX_PARQUET_DECODE_MB \
                 (expected a positive integer in megabytes)"
            );
            None
        }
    }
}

/// Default safety margin (in megabytes) reserved from OS-available memory
/// before the focus ranker pre-loads a parquet file (Issue #1376).
pub const DEFAULT_FOCUS_RANKING_MEMORY_MARGIN_MB: u64 = 1024;

/// Get the focus ranking memory safety margin in megabytes (Issue #1376).
///
/// When no explicit `NEAT_AI_DISCOVERY_FOCUS_RANKING_MEMORY_BUDGET_MB` is set,
/// the eager-vs-lazy decision is based on **real OS-available memory** minus
/// this margin. The margin reserves headroom for GPU buffers, the system, and
/// allocator slack so a pre-load that *just* fits does not push the host into
/// swap.
///
/// Override with `NEAT_AI_DISCOVERY_FOCUS_RANKING_MEMORY_MARGIN_MB`. Falls back
/// to [`DEFAULT_FOCUS_RANKING_MEMORY_MARGIN_MB`] when the variable is unset,
/// empty, or non-numeric. A value of `0` is honoured (no margin reserved).
pub fn focus_ranking_memory_margin_mb() -> u64 {
    let Ok(raw) = std::env::var("NEAT_AI_DISCOVERY_FOCUS_RANKING_MEMORY_MARGIN_MB") else {
        return DEFAULT_FOCUS_RANKING_MEMORY_MARGIN_MB;
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return DEFAULT_FOCUS_RANKING_MEMORY_MARGIN_MB;
    }
    match trimmed.parse::<u64>() {
        Ok(v) => v,
        Err(_) => {
            tracing::debug!(
                raw_value = trimmed,
                "Ignoring invalid NEAT_AI_DISCOVERY_FOCUS_RANKING_MEMORY_MARGIN_MB \
                 (expected a non-negative integer in megabytes)"
            );
            DEFAULT_FOCUS_RANKING_MEMORY_MARGIN_MB
        }
    }
}

/// Default wall-clock budget (in milliseconds) for a single focus-ranking run
/// (Issue #1375). Two minutes mirrors the per-chunk Rust FFI analysis budget.
/// A pathological focus-ranking run that exceeds this aborts gracefully so the
/// TypeScript caller can fall back to its instant local ranking path instead of
/// blowing the whole discovery wall-clock budget.
pub const DEFAULT_FOCUS_RANKING_BUDGET_MS: u64 = 120_000;

/// Lower bound (in milliseconds) for the focus-ranking wall-clock budget
/// (Issue #1385). A positive override below this is clamped up so a
/// misconfigured tiny value (e.g. `5`) cannot silently abort every run after a
/// few milliseconds and degrade every creature to the fallback path. `0`
/// remains the explicit opt-out and bypasses the clamp.
pub const FOCUS_RANKING_BUDGET_MIN_MS: u64 = 1_000;

/// Upper bound (in milliseconds) for the focus-ranking wall-clock budget
/// (Issue #1385). A positive override above this is clamped down so a huge
/// value (e.g. `999999999`) cannot effectively restore the unbounded
/// behaviour Issue #1375 set out to prevent. One hour mirrors the discovery
/// wall-clock budget.
pub const FOCUS_RANKING_BUDGET_MAX_MS: u64 = 3_600_000;

/// Grace period (in milliseconds) added on top of the focus-ranking budget
/// before an in-flight pass is forced to abort (Issue #1375). Mirrors the
/// per-chunk FFI "grace 1s" allowance so a check that lands mid-operation does
/// not abort a run that was about to finish anyway.
pub const FOCUS_RANKING_BUDGET_GRACE_MS: u64 = 1_000;

/// Get the focus-ranking wall-clock budget in milliseconds (Issue #1375).
///
/// Focus ranking previously had **no** wall-clock bound: in the #1373 incident
/// it ran for 1h 11m and contributed to the whole discovery task overrunning
/// its 3h budget and being killed. This budget gives focus ranking the same
/// safety net the per-chunk FFI analysis already enforces.
///
/// Override with `NEAT_AI_DISCOVERY_FOCUS_RANKING_BUDGET_MS`:
/// - Unset / empty / non-numeric: returns [`DEFAULT_FOCUS_RANKING_BUDGET_MS`].
/// - `0`: disables the budget (returns `None`, fully unbounded — opt-out).
/// - Any positive integer: clamped to
///   `[FOCUS_RANKING_BUDGET_MIN_MS, FOCUS_RANKING_BUDGET_MAX_MS]` (Issue #1385).
///
/// Returns `None` only when the budget is explicitly disabled with `0`.
///
/// ## Relationship to the shared discovery deadline (Issue #1407)
///
/// This budget is no longer an *independent* window. When the caller supplies
/// the shared absolute discovery deadline (`analysisDeadlineMs`) to
/// `rank_focus_neurons`, focus selection aborts at whichever is **sooner**: the
/// shared deadline or this wall-clock budget. The budget therefore acts purely
/// as a safety net that caps a pathological ranking run; it cannot extend focus
/// selection past the shared discovery deadline that the synapse/neuron
/// analysis phase also bills against. When no shared deadline is supplied, the
/// budget behaves exactly as before.
///
/// This accessor returns the **unscaled** budget (the default, or an explicit
/// override). For a run whose loading mode + dataset size are known, prefer
/// [`effective_focus_ranking_budget_ms`] (Issue #3172), which scales the default
/// for the slower lazy-loading path.
pub fn focus_ranking_budget_ms() -> Option<u64> {
    match focus_ranking_budget_override() {
        FocusBudgetOverride::Explicit(v) => Some(v),
        FocusBudgetOverride::Disabled => None,
        FocusBudgetOverride::Default => Some(DEFAULT_FOCUS_RANKING_BUDGET_MS),
    }
}

/// Parsed outcome of the `NEAT_AI_DISCOVERY_FOCUS_RANKING_BUDGET_MS` override
/// (Issue #3172).
///
/// Distinguishing an **explicit** operator value from the fall-through default
/// lets [`effective_focus_ranking_budget_ms`] scale only the default while
/// honouring an explicit override verbatim.
enum FocusBudgetOverride {
    /// Explicit positive value, already clamped to the supported range.
    Explicit(u64),
    /// Explicit `0` — the budget is disabled (fully unbounded opt-out).
    Disabled,
    /// Unset / empty / invalid — use the (scalable) default budget.
    Default,
}

/// Parse the `NEAT_AI_DISCOVERY_FOCUS_RANKING_BUDGET_MS` override once, shared by
/// [`focus_ranking_budget_ms`] and [`effective_focus_ranking_budget_ms`].
fn focus_ranking_budget_override() -> FocusBudgetOverride {
    let Ok(raw) = std::env::var("NEAT_AI_DISCOVERY_FOCUS_RANKING_BUDGET_MS") else {
        return FocusBudgetOverride::Default;
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return FocusBudgetOverride::Default;
    }
    match trimmed.parse::<u64>() {
        Ok(0) => {
            warn_guard_disabled(
                "NEAT_AI_DISCOVERY_FOCUS_RANKING_BUDGET_MS",
                trimmed,
                "the focus-ranking time budget",
            );
            FocusBudgetOverride::Disabled
        }
        Ok(v) => {
            let clamped = v.clamp(FOCUS_RANKING_BUDGET_MIN_MS, FOCUS_RANKING_BUDGET_MAX_MS);
            if clamped != v {
                tracing::debug!(
                    requested_ms = v,
                    clamped_ms = clamped,
                    min_ms = FOCUS_RANKING_BUDGET_MIN_MS,
                    max_ms = FOCUS_RANKING_BUDGET_MAX_MS,
                    "Clamped NEAT_AI_DISCOVERY_FOCUS_RANKING_BUDGET_MS to the \
                     supported range"
                );
            }
            FocusBudgetOverride::Explicit(clamped)
        }
        Err(_) => {
            tracing::debug!(
                raw_value = trimmed,
                "Ignoring invalid NEAT_AI_DISCOVERY_FOCUS_RANKING_BUDGET_MS \
                 (expected a non-negative integer in milliseconds)"
            );
            FocusBudgetOverride::Default
        }
    }
}

/// Multiplier applied to the **default** focus-ranking wall-clock budget when a
/// run falls back to lazy-loading mode (Issue #3172).
///
/// Lazy mode is chosen only when the host cannot pre-load the dataset, and it is
/// materially slower by design (records are decoded on demand). The fixed
/// default budget that comfortably covers a fast eager run is therefore
/// near-guaranteed to abort a large lazy run into degraded recorded-error
/// aggregation. A lazy run gets `multiplier ×` the base default before the
/// per-megabyte term is added.
pub const FOCUS_RANKING_LAZY_BUDGET_MULTIPLIER: u64 = 4;

/// Extra wall-clock budget (in milliseconds) granted per projected megabyte of
/// the pre-load dataset when scaling a lazy run's budget (Issue #3172).
///
/// A larger dataset takes proportionally longer to scan on the lazy path, so the
/// budget grows with the projected in-memory size. The #3170 incident projected
/// ~14 297 MB and aborted at the fixed 120 s; this per-MB term plus the lazy
/// multiplier lifts such a run well clear of the fixed net (clamped to
/// [`FOCUS_RANKING_BUDGET_MAX_MS`]).
pub const FOCUS_RANKING_BUDGET_MS_PER_PROJECTED_MB: u64 = 20;

/// Scale the **default** focus-ranking wall-clock budget for a resolved run
/// (Issue #3172).
///
/// - **Eager** (`is_lazy == false`): returns [`DEFAULT_FOCUS_RANKING_BUDGET_MS`]
///   unchanged — the fast path keeps its current budget with no regression.
/// - **Lazy** (`is_lazy == true`): returns `default × lazy_multiplier +
///   projected_mb × per_mb`, clamped to
///   `[FOCUS_RANKING_BUDGET_MIN_MS, FOCUS_RANKING_BUDGET_MAX_MS]`, so a
///   legitimate lazy fallback on a large dataset has enough wall-clock to finish
///   instead of aborting into recorded-error aggregation. The scaling constants
///   are [`FOCUS_RANKING_LAZY_BUDGET_MULTIPLIER`] and
///   [`FOCUS_RANKING_BUDGET_MS_PER_PROJECTED_MB`].
///
/// Pure and saturating so it is trivially unit-testable and cannot overflow.
#[must_use]
pub fn scale_default_focus_ranking_budget_ms(is_lazy: bool, projected_mb: u64) -> u64 {
    if !is_lazy {
        return DEFAULT_FOCUS_RANKING_BUDGET_MS;
    }
    let scaled = DEFAULT_FOCUS_RANKING_BUDGET_MS
        .saturating_mul(FOCUS_RANKING_LAZY_BUDGET_MULTIPLIER)
        .saturating_add(projected_mb.saturating_mul(FOCUS_RANKING_BUDGET_MS_PER_PROJECTED_MB));
    scaled.clamp(FOCUS_RANKING_BUDGET_MIN_MS, FOCUS_RANKING_BUDGET_MAX_MS)
}

/// Effective focus-ranking wall-clock budget for a resolved run, scaled to the
/// chosen loading mode + dataset size (Issue #3172).
///
/// Combines the override precedence of [`focus_ranking_budget_ms`] with
/// mode/dataset scaling:
/// - An explicit `NEAT_AI_DISCOVERY_FOCUS_RANKING_BUDGET_MS` override **wins**
///   verbatim (clamped) and is never scaled — the operator's value is
///   authoritative.
/// - `0` disables the budget (returns `None`, fully unbounded opt-out) and logs
///   a `WARN` (once per distinct value per process, Issue #2468).
/// - Otherwise the default budget is scaled for `is_lazy` + `projected_mb` via
///   [`scale_default_focus_ranking_budget_ms`].
///
/// Returns `None` only when the budget is explicitly disabled with `0`.
#[must_use]
pub fn effective_focus_ranking_budget_ms(is_lazy: bool, projected_mb: u64) -> Option<u64> {
    match focus_ranking_budget_override() {
        FocusBudgetOverride::Explicit(v) => Some(v),
        FocusBudgetOverride::Disabled => None,
        FocusBudgetOverride::Default => {
            Some(scale_default_focus_ranking_budget_ms(is_lazy, projected_mb))
        }
    }
}

// ============================================================================
// Reserved analysis budget (Issue #1408)
// ============================================================================

/// Default reserved minimum analysis window: 60 seconds.
///
/// Guarantees synapse/neuron analysis at least this slice of the shared
/// discovery deadline so focus selection and parquet loading cannot starve it
/// (Issue #1408). Matches the 60s "only N seconds remaining" warning threshold
/// already emitted by the analysis logger.
pub const DEFAULT_ANALYSIS_RESERVE_MS: u64 = 60_000;

/// Maximum reserved analysis window: 1 hour (matches the maximum timeout).
pub const ANALYSIS_RESERVE_MAX_MS: u64 = 3_600_000;

/// Default fraction of the remaining discovery window reserved for analysis.
///
/// The effective reserve is `min(reserve_ms, remaining * fraction)`, so this
/// caps the reserve on small budgets and stops it starving focus/parquet to
/// zero. A balanced 0.5 splits a tight window evenly between loading and
/// analysis.
pub const DEFAULT_ANALYSIS_RESERVE_FRACTION: f64 = 0.5;

/// Maximum reserve fraction. Capped below 1.0 so loading always keeps a slice.
pub const ANALYSIS_RESERVE_FRACTION_MAX: f64 = 0.9;

/// Reserved minimum analysis window in milliseconds (Issue #1408).
///
/// Override with `NEAT_AI_DISCOVERY_ANALYSIS_RESERVE_MS`:
/// - Unset / empty / non-numeric: returns [`DEFAULT_ANALYSIS_RESERVE_MS`].
/// - `0`: disables the reserve (opt-out — restores pre-#1408 behaviour where
///   focus/parquet may consume the whole window). Logs a `WARN` (once per
///   distinct value per process, Issue #2468).
/// - Any positive integer: clamped to `[1, ANALYSIS_RESERVE_MAX_MS]` ms.
pub fn analysis_reserve_ms() -> u64 {
    let Ok(raw) = std::env::var("NEAT_AI_DISCOVERY_ANALYSIS_RESERVE_MS") else {
        return DEFAULT_ANALYSIS_RESERVE_MS;
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return DEFAULT_ANALYSIS_RESERVE_MS;
    }
    match trimmed.parse::<u64>() {
        Ok(0) => {
            warn_guard_disabled(
                "NEAT_AI_DISCOVERY_ANALYSIS_RESERVE_MS",
                trimmed,
                "the analysis wall-clock reserve",
            );
            0
        }
        Ok(v) => v.clamp(1, ANALYSIS_RESERVE_MAX_MS),
        Err(_) => {
            tracing::debug!(
                raw_value = trimmed,
                "Ignoring invalid NEAT_AI_DISCOVERY_ANALYSIS_RESERVE_MS \
                 (expected a non-negative integer in milliseconds)"
            );
            DEFAULT_ANALYSIS_RESERVE_MS
        }
    }
}

/// Fraction of the remaining discovery window reserved for analysis (Issue #1408).
///
/// Override with `NEAT_AI_DISCOVERY_ANALYSIS_RESERVE_FRACTION`:
/// - Unset / empty / non-numeric / non-finite / zero / negative: returns
///   [`DEFAULT_ANALYSIS_RESERVE_FRACTION`].
/// - Any finite value above zero: capped at `ANALYSIS_RESERVE_FRACTION_MAX`
///   (0.9), so values in `(0.0, 0.9]` are honoured and larger values clamp to
///   0.9 rather than falling back.
pub fn analysis_reserve_fraction() -> f64 {
    let Ok(raw) = std::env::var("NEAT_AI_DISCOVERY_ANALYSIS_RESERVE_FRACTION") else {
        return DEFAULT_ANALYSIS_RESERVE_FRACTION;
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return DEFAULT_ANALYSIS_RESERVE_FRACTION;
    }
    match trimmed.parse::<f64>() {
        Ok(v) if v.is_finite() && v > 0.0 => v.min(ANALYSIS_RESERVE_FRACTION_MAX),
        _ => {
            tracing::debug!(
                raw_value = trimmed,
                "Ignoring invalid NEAT_AI_DISCOVERY_ANALYSIS_RESERVE_FRACTION \
                 (expected a finite number in 0.0–{ANALYSIS_RESERVE_FRACTION_MAX})"
            );
            DEFAULT_ANALYSIS_RESERVE_FRACTION
        }
    }
}

/// Default fraction of selected focus neurons that must have zero Parquet rows
/// before the fail-fast insufficient-recording gate skips analysis (Issue #1444).
///
/// `1.0` (the default) means the gate only fires when **every** selected focus
/// neuron has zero recorded rows — the unambiguous "record phase produced no
/// usable data for any target" case. Lower it (e.g. `0.5`) to fail fast when at
/// least that fraction of focus neurons are missing.
pub const DEFAULT_INSUFFICIENT_RECORDING_FRACTION: f64 = 1.0;

/// Fraction of selected focus neurons with zero Parquet rows above which the
/// fail-fast insufficient-recording gate skips synapse/neuron analysis
/// (Issue #1444).
///
/// When the record phase times out, many focus neurons can have zero Parquet
/// rows, so the GPU analysis is guaranteed to return nothing yet still consumes
/// the full analysis budget. This gate detects that scenario cheaply (an
/// in-memory record-count scan) and skips the wasted work, surfacing
/// `insufficient_recording` as the dominant rejection reason instead.
///
/// Override with `NEAT_AI_DISCOVERY_INSUFFICIENT_RECORDING_FRACTION`:
/// - Unset / empty / non-finite / out of range: returns
///   `Some(`[`DEFAULT_INSUFFICIENT_RECORDING_FRACTION`]`)`.
/// - `0`: disables the gate (opt-out — analysis always runs) and logs a `WARN`
///   (once per distinct value per process, Issue #2468).
/// - Any finite value in `(0.0, 1.0]`: that fraction.
#[must_use]
pub fn insufficient_recording_fraction() -> Option<f64> {
    resolve_insufficient_recording_fraction(
        std::env::var("NEAT_AI_DISCOVERY_INSUFFICIENT_RECORDING_FRACTION")
            .ok()
            .as_deref(),
    )
}

/// Resolve the insufficient-recording zero-row fraction from a raw env value
/// (Issue #1444).
///
/// Pure function for testability (no environment access). Returns:
/// - `None` when `raw` parses to `0` — the explicit operator opt-out, which
///   logs a `WARN` (Issue #2468).
/// - `Some(v)` for any finite value in `(0.0, 1.0]`.
/// - `Some(`[`DEFAULT_INSUFFICIENT_RECORDING_FRACTION`]`)` when `raw` is `None`,
///   empty, non-finite, or out of range.
#[must_use]
pub fn resolve_insufficient_recording_fraction(raw: Option<&str>) -> Option<f64> {
    const ENV: &str = "NEAT_AI_DISCOVERY_INSUFFICIENT_RECORDING_FRACTION";
    let Some(value) = raw else {
        return Some(DEFAULT_INSUFFICIENT_RECORDING_FRACTION);
    };
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Some(DEFAULT_INSUFFICIENT_RECORDING_FRACTION);
    }
    match trimmed.parse::<f64>() {
        // A valid in-range fraction is honoured.
        Ok(v) if v.is_finite() && v > 0.0 && v <= 1.0 => Some(v),
        // Exactly `0` is the explicit opt-out (disable the gate).
        Ok(v) if v.is_finite() && v == 0.0 => {
            warn_guard_disabled(ENV, trimmed, "the insufficient-recording fail-fast gate");
            None
        }
        _ => Some(DEFAULT_INSUFFICIENT_RECORDING_FRACTION),
    }
}

/// Default perf-cliff threshold (in milliseconds) for a lazy focus-ranking
/// pass (Issue #1377). When a *lazy* pass runs longer than this, a single,
/// clearly-labelled perf-cliff `WARN` is emitted naming the neuron count and
/// projected dataset size, so the #1373-style "lazy ranking ran for over an
/// hour" cliff is one log line instead of a forensic exercise. 60 seconds is
/// well below the #1375 wall-clock budget (120s) so the warning fires before
/// the budget aborts the run.
pub const DEFAULT_FOCUS_RANKING_PERF_CLIFF_MS: u64 = 60_000;

/// Get the lazy focus-ranking perf-cliff threshold in milliseconds (Issue #1377).
///
/// A lazy ranking pass exceeding this threshold emits one explicit perf-cliff
/// `WARN`. The fast preload path never trips it.
///
/// Override with `NEAT_AI_DISCOVERY_FOCUS_RANKING_PERF_CLIFF_MS`:
/// - Unset / empty / non-numeric: returns [`DEFAULT_FOCUS_RANKING_PERF_CLIFF_MS`].
/// - `0`: disables the perf-cliff warning (opt-out).
/// - Any positive integer: that many milliseconds.
pub fn focus_ranking_perf_cliff_ms() -> u64 {
    let Ok(raw) = std::env::var("NEAT_AI_DISCOVERY_FOCUS_RANKING_PERF_CLIFF_MS") else {
        return DEFAULT_FOCUS_RANKING_PERF_CLIFF_MS;
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return DEFAULT_FOCUS_RANKING_PERF_CLIFF_MS;
    }
    match trimmed.parse::<u64>() {
        Ok(v) => v,
        Err(_) => {
            tracing::debug!(
                raw_value = trimmed,
                "Ignoring invalid NEAT_AI_DISCOVERY_FOCUS_RANKING_PERF_CLIFF_MS \
                 (expected a non-negative integer in milliseconds)"
            );
            DEFAULT_FOCUS_RANKING_PERF_CLIFF_MS
        }
    }
}

/// Default streaming session TTL in seconds (1 hour).
pub const DEFAULT_SESSION_TTL_SECS: u64 = 3600;

/// Minimum streaming session TTL in seconds (60 seconds).
pub const MIN_SESSION_TTL_SECS: u64 = 60;

/// Maximum streaming session TTL in seconds (24 hours).
pub const MAX_SESSION_TTL_SECS: u64 = 86400;

/// Get the streaming session TTL (time-to-live) in seconds.
///
/// Set `NEAT_AI_DISCOVERY_SESSION_TTL_SECS` to control how long orphaned
/// streaming sessions are kept before automatic cleanup. Sessions older than
/// this threshold are removed at the start of each new `start_discovery_session()`
/// call.
///
/// Default: 3600 (1 hour). Clamped to 60–86400.
pub fn session_ttl_secs() -> u64 {
    parse_env::<u64>("NEAT_AI_DISCOVERY_SESSION_TTL_SECS")
        .unwrap_or(DEFAULT_SESSION_TTL_SECS)
        .clamp(MIN_SESSION_TTL_SECS, MAX_SESSION_TTL_SECS)
}

/// Default maximum wall-clock minutes for total discovery time (Issue #1098).
pub const DEFAULT_MAX_WALL_CLOCK_MINUTES: u64 = 20;

/// Minimum valid wall-clock cap in minutes.
pub const MIN_WALL_CLOCK_MINUTES: u64 = 1;

/// Maximum valid wall-clock cap in minutes.
pub const MAX_WALL_CLOCK_MINUTES: u64 = 120;

/// Get the maximum wall-clock cap for total discovery time in minutes (Issue #1098).
///
/// Set `NEAT_AI_DISCOVERY_MAX_WALL_CLOCK_MINUTES` to control the overall
/// wall-clock cap for discovery (recording + analysis combined). This prevents
/// total discovery from exceeding the configured limit regardless of how
/// recording and analysis budgets are split.
///
/// Default: 20 minutes. Clamped to 1–120. An FFI-supplied
/// `max_discovery_wall_clock_minutes` takes precedence over this value but is
/// clamped to the same 1–120 range by [`effective_wall_clock_minutes`]
/// (Issue #2460).
pub fn max_wall_clock_minutes() -> u64 {
    parse_env::<u64>("NEAT_AI_DISCOVERY_MAX_WALL_CLOCK_MINUTES")
        .unwrap_or(DEFAULT_MAX_WALL_CLOCK_MINUTES)
        .clamp(MIN_WALL_CLOCK_MINUTES, MAX_WALL_CLOCK_MINUTES)
}

/// Resolve the effective wall-clock cap in minutes (Issue #2460).
///
/// `None` (no FFI value supplied) falls back to [`max_wall_clock_minutes`].
/// `Some(m)` is clamped to [`MIN_WALL_CLOCK_MINUTES`]–[`MAX_WALL_CLOCK_MINUTES`]
/// so an out-of-range FFI value cannot overflow the minutes-to-seconds
/// conversion downstream. When clamping changes the value, one `WARN` names the
/// value given and the clamped cap.
pub fn effective_wall_clock_minutes(requested: Option<u64>) -> u64 {
    let Some(minutes) = requested else {
        return max_wall_clock_minutes();
    };
    let clamped = minutes.clamp(MIN_WALL_CLOCK_MINUTES, MAX_WALL_CLOCK_MINUTES);
    if clamped != minutes {
        tracing::warn!(
            requested_minutes = minutes,
            clamped_minutes = clamped,
            min_minutes = MIN_WALL_CLOCK_MINUTES,
            max_minutes = MAX_WALL_CLOCK_MINUTES,
            "maxDiscoveryWallClockMinutes {minutes} is outside {MIN_WALL_CLOCK_MINUTES}–{MAX_WALL_CLOCK_MINUTES}; clamping to {clamped}"
        );
    }
    clamped
}

/// Get the macOS `sample` program path for thread dumps.
///
/// Set `NEAT_AI_DISCOVERY_SAMPLE_PROGRAM` to override.
/// Default: `"sample"`.
pub fn sample_program() -> String {
    sample_program_override().unwrap_or_else(|| "sample".to_string())
}

/// The explicit `NEAT_AI_DISCOVERY_SAMPLE_PROGRAM` override, if any.
///
/// Off macOS there is no `sample` binary, so the thread dump only attempts an
/// external sampler when one has been named explicitly (Issue #1934).
pub fn sample_program_override() -> Option<String> {
    std::env::var("NEAT_AI_DISCOVERY_SAMPLE_PROGRAM")
        .ok()
        .filter(|v| !v.trim().is_empty())
}

// =============================================================================
// Issue #1132 — creature-level discovery strategy adaptation
// =============================================================================

/// Rolling success-rate threshold below which conservative mode engages
/// (Issue #1132).
///
/// Set `NEAT_AI_DISCOVERY_LOW_SUCCESS_RATE_THRESHOLD` to override. Values
/// outside (0.0, 1.0] are ignored and the default is used.
///
/// Default:
/// [`crate::analysis::discovery_mode::DEFAULT_LOW_SUCCESS_RATE_THRESHOLD`]
/// (0.2).
pub fn low_success_rate_threshold() -> f32 {
    parse_env::<f32>("NEAT_AI_DISCOVERY_LOW_SUCCESS_RATE_THRESHOLD")
        .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0)
        .unwrap_or(crate::analysis::discovery_mode::DEFAULT_LOW_SUCCESS_RATE_THRESHOLD)
}

/// Maximum number of consecutive failed passes before conservative mode is
/// abandoned as ineffective (Issue #1132).
///
/// Set `NEAT_AI_DISCOVERY_CONSERVATIVE_MODE_MAX_EPOCHS` to override.
///
/// Default:
/// [`crate::analysis::discovery_mode::DEFAULT_CONSERVATIVE_MODE_MAX_EPOCHS`]
/// (20).
pub fn conservative_mode_max_epochs() -> u32 {
    parse_env::<u32>("NEAT_AI_DISCOVERY_CONSERVATIVE_MODE_MAX_EPOCHS")
        .filter(|v| *v >= 1)
        .unwrap_or(crate::analysis::discovery_mode::DEFAULT_CONSERVATIVE_MODE_MAX_EPOCHS)
}

/// Multiplier applied to `COORDINATED_MIN_EXPECTED_GAIN` when conservative
/// mode is active (Issue #1132).
///
/// Set `NEAT_AI_DISCOVERY_CONSERVATIVE_GAIN_MULTIPLIER` to override. Values
/// below `1.0` are clamped to `1.0` so the floor is never relaxed below the
/// base constant.
///
/// Default:
/// [`crate::analysis::discovery_mode::DEFAULT_CONSERVATIVE_GAIN_MULTIPLIER`]
/// (10.0).
pub fn conservative_gain_multiplier() -> f32 {
    let raw = parse_env::<f32>("NEAT_AI_DISCOVERY_CONSERVATIVE_GAIN_MULTIPLIER")
        .filter(|v| v.is_finite())
        .unwrap_or(crate::analysis::discovery_mode::DEFAULT_CONSERVATIVE_GAIN_MULTIPLIER);
    raw.max(1.0)
}

/// Default consecutive-trailing-failure threshold above which the drought
/// diagnostic warn log fires (Issue #1202).
pub const DEFAULT_DROUGHT_LOG_THRESHOLD: u32 = 5;

/// Consecutive trailing failure count at which the drought diagnostic
/// `tracing::warn!` event is emitted and `droughtDiagnostic` populated on the
/// FFI metadata (Issue #1202).
///
/// Set `NEAT_AI_DISCOVERY_DROUGHT_LOG_THRESHOLD` to a positive integer to
/// override. Values that fail to parse, are zero, or are otherwise invalid
/// fall back to [`DEFAULT_DROUGHT_LOG_THRESHOLD`] (5).
pub fn drought_log_threshold() -> u32 {
    parse_env::<u32>("NEAT_AI_DISCOVERY_DROUGHT_LOG_THRESHOLD")
        .filter(|v| *v >= 1)
        .unwrap_or(DEFAULT_DROUGHT_LOG_THRESHOLD)
}

/// Resolve the creature-level drought-alarm threshold from a raw env value
/// (Issue #1424).
///
/// Pure function for testability (no environment access). Returns:
/// - `None` when `raw` parses to `0` — the explicit operator opt-out, which logs
///   a `WARN` (Issue #2468).
/// - `Some(n)` for any other positive integer.
/// - `Some(default)` when `raw` is `None`, empty, or unparsable.
#[must_use]
pub fn resolve_drought_alarm_epochs(raw: Option<&str>, default: u32) -> Option<u32> {
    const ENV: &str = "NEAT_AI_DISCOVERY_DROUGHT_ALARM_EPOCHS";
    match raw {
        Some(value) => match value.trim().parse::<u32>() {
            Ok(0) => {
                warn_guard_disabled(ENV, value.trim(), "the creature drought alarm");
                None
            }
            Ok(n) => Some(n),
            Err(_) => Some(default),
        },
        None => Some(default),
    }
}

/// Epochs-since-last-acceptance at which the creature-level drought alarm fires
/// (Issue #1424).
///
/// Set `NEAT_AI_DISCOVERY_DROUGHT_ALARM_EPOCHS` to a positive integer to
/// override the default
/// ([`crate::analysis::creature_drought_alarm::DEFAULT_DROUGHT_ALARM_EPOCHS`],
/// 100). Set it to `0` to disable the alarm entirely; that logs a `WARN` (once
/// per distinct value per process, Issue #2468). Unparsable values fall back to
/// the default.
#[must_use]
pub fn drought_alarm_epochs() -> Option<u32> {
    resolve_drought_alarm_epochs(
        std::env::var("NEAT_AI_DISCOVERY_DROUGHT_ALARM_EPOCHS")
            .ok()
            .as_deref(),
        crate::analysis::creature_drought_alarm::DEFAULT_DROUGHT_ALARM_EPOCHS,
    )
}

// =============================================================================
// Issue #1448 — remove-neuron deprioritisation during a search-exhaustion drought
// =============================================================================

/// Resolve the remove-neuron drought deprioritisation factor from a raw env
/// value (Issue #1448).
///
/// Pure function for testability (no environment access). Returns `default`
/// when `raw` is `None`, empty, non-numeric, or non-finite. Any finite value is
/// clamped to
/// `[MIN_REMOVE_NEURON_DROUGHT_FACTOR, NEUTRAL_DEPRIORITISATION_FACTOR]`
/// (= `[0.001, 1.0]`); `1.0` disables the deprioritisation.
#[must_use]
pub fn resolve_remove_neuron_drought_factor(raw: Option<&str>, default: f32) -> f32 {
    use crate::analysis::remove_neuron_drought::{
        MIN_REMOVE_NEURON_DROUGHT_FACTOR, NEUTRAL_DEPRIORITISATION_FACTOR,
    };
    raw.and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(default)
        .clamp(
            MIN_REMOVE_NEURON_DROUGHT_FACTOR,
            NEUTRAL_DEPRIORITISATION_FACTOR,
        )
}

/// Multiplier applied to a single-op remove-neuron candidate's expected gain
/// while the creature is in a search-exhaustion drought (Issue #1448).
///
/// Set `NEAT_AI_DISCOVERY_REMOVE_NEURON_DROUGHT_FACTOR` to a value in
/// `[0.001, 1.0]` to override the default
/// ([`crate::analysis::remove_neuron_drought::DEFAULT_REMOVE_NEURON_DROUGHT_FACTOR`],
/// 0.1). Set it to `1.0` to disable the deprioritisation entirely.
/// Empty, unparsable and non-finite values fall back to the default. A finite
/// value outside `[0.001, 1.0]` is clamped into that range, so the factor can
/// never zero a prediction or inflate it.
#[must_use]
pub fn remove_neuron_drought_factor() -> f32 {
    resolve_remove_neuron_drought_factor(
        std::env::var("NEAT_AI_DISCOVERY_REMOVE_NEURON_DROUGHT_FACTOR")
            .ok()
            .as_deref(),
        crate::analysis::remove_neuron_drought::DEFAULT_REMOVE_NEURON_DROUGHT_FACTOR,
    )
}

// =============================================================================
// Issue #1423 — novelty / diversification escalation for plateaued creatures
// =============================================================================

/// Fraction of the considered candidate pool that must be cache-suppressed
/// before novelty escalation engages (Issue #1423).
///
/// Set `NEAT_AI_DISCOVERY_NOVELTY_SUPPRESSION_RATIO` to a value in `(0.0, 1.0]`
/// to override. Out-of-range or unparsable values fall back to
/// [`crate::analysis::novelty_escalation::DEFAULT_SUPPRESSION_RATIO_THRESHOLD`]
/// (0.8).
pub fn novelty_suppression_ratio() -> f64 {
    parse_env::<f64>("NEAT_AI_DISCOVERY_NOVELTY_SUPPRESSION_RATIO")
        .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0)
        .unwrap_or(crate::analysis::novelty_escalation::DEFAULT_SUPPRESSION_RATIO_THRESHOLD)
}

/// Multiplier applied to the coordinated-structural expected-gain floor when
/// novelty escalation engages (Issue #1423).
///
/// Set `NEAT_AI_DISCOVERY_NOVELTY_GAIN_RELAXATION` to a value in `(0.0, 1.0]`
/// to override. Values below or equal to `0.0`, above `1.0`, or unparsable
/// fall back to
/// [`crate::analysis::novelty_escalation::DEFAULT_GAIN_FLOOR_RELAXATION`] (0.5).
/// The relaxation only ever loosens the floor; it never raises it above the
/// base constant.
pub fn novelty_gain_relaxation() -> f32 {
    parse_env::<f32>("NEAT_AI_DISCOVERY_NOVELTY_GAIN_RELAXATION")
        .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0)
        .unwrap_or(crate::analysis::novelty_escalation::DEFAULT_GAIN_FLOOR_RELAXATION)
}

// =============================================================================
// Issue #1420 — configurable available-memory floor for the discovery gate
// =============================================================================

/// Maximum sane override (GB) for the available-memory discovery floor.
///
/// Guards against typos (e.g. passing megabytes where gigabytes are expected).
/// Values above this are treated as invalid and the default is used.
pub const MAX_MIN_AVAILABLE_MEMORY_GB: f64 = 64.0;

/// Resolve the available-memory floor (in GB) from a raw env value.
///
/// Pure function for testability (no environment access). Returns `default_gb`
/// when `raw` is `None`, empty, non-numeric, or out of the accepted range.
/// Accepts any finite value in `[0.0, MAX_MIN_AVAILABLE_MEMORY_GB]`; `0.0`
/// effectively disables the available-memory gate for a small-but-capable host.
#[must_use]
pub fn resolve_min_available_memory_gb(raw: Option<&str>, default_gb: f64) -> f64 {
    const ENV: &str = "NEAT_AI_DISCOVERY_MIN_AVAILABLE_MEMORY_GB";
    let Some(raw) = raw else {
        return default_gb;
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return default_gb;
    }
    match trimmed.parse::<f64>() {
        Ok(v) if v.is_finite() && (0.0..=MAX_MIN_AVAILABLE_MEMORY_GB).contains(&v) => {
            if v == 0.0 {
                warn_guard_disabled(ENV, trimmed, "the available-memory gate");
            }
            v
        }
        _ => {
            tracing::debug!(
                raw_value = trimmed,
                "Ignoring invalid NEAT_AI_DISCOVERY_MIN_AVAILABLE_MEMORY_GB \
                 (expected a finite number in 0.0–{MAX_MIN_AVAILABLE_MEMORY_GB})"
            );
            default_gb
        }
    }
}

/// Get the minimum available-memory floor (in GB) for the discovery gate
/// (Issue #1420).
///
/// On an ~8GB host the discovery runtime itself can hold most of the RAM by the
/// time analysis starts, so the platform default floor
/// ([`crate::analysis::utils::memory::DEFAULT_MIN_AVAILABLE_MEMORY_GB`]: 0.5GB
/// macOS / 1GB Linux) gates discovery off almost every pass. Operators can
/// raise or lower the floor at runtime via
/// `NEAT_AI_DISCOVERY_MIN_AVAILABLE_MEMORY_GB` without recompiling. A value of
/// `0` effectively disables the available-memory gate and logs a `WARN` (once
/// per distinct value per process, Issue #2468).
///
/// Falls back to the platform default when unset, empty, non-numeric, or out of
/// the accepted range (`0.0–64.0`).
#[must_use]
pub fn min_available_memory_gb() -> f64 {
    resolve_min_available_memory_gb(
        std::env::var("NEAT_AI_DISCOVERY_MIN_AVAILABLE_MEMORY_GB")
            .ok()
            .as_deref(),
        crate::analysis::utils::memory::DEFAULT_MIN_AVAILABLE_MEMORY_GB,
    )
}

/// Default consecutive-empty-pass count after which the operator escape hatch
/// fires when `NEAT_AI_DISCOVERY_DROUGHT_RESET_AFTER_EPOCHS` is unset
/// (Issue #1422).
///
/// Chosen as `2.5 ×` the conservative-mode cap
/// ([`crate::analysis::discovery_mode::DEFAULT_CONSERVATIVE_MODE_MAX_EPOCHS`],
/// 20) so the gentler adaptive levers — conservative-gain multiplier
/// (#1132) and the adaptive target cooldown (#1204) — have ample time to
/// recover before the heavier one-shot reset fires. Previously the
/// escape hatch was opt-in and stayed disarmed in production through the
/// weeks-long drought it was built for (Issue #1205, #1418); arming it by
/// default closes that gap.
pub const DEFAULT_DROUGHT_RESET_AFTER_EPOCHS: u32 = 50;

/// Operator escape hatch — force a one-shot reset of the target cooldown
/// tracker after this many consecutive empty discovery passes (Issue #1205).
///
/// **Armed by default** (Issue #1422): when
/// `NEAT_AI_DISCOVERY_DROUGHT_RESET_AFTER_EPOCHS` is unset or invalid the lever
/// returns [`DEFAULT_DROUGHT_RESET_AFTER_EPOCHS`] (50) so the escape hatch
/// fires without any operator action. Set the env var to a positive integer to
/// override the threshold, or to `0` to deliberately disable the lever
/// (returns `None`), which logs a `WARN` (once per distinct value per process,
/// Issue #2468).
///
/// The reset clears all `TargetFailureTracker` entries currently in cooldown
/// (below-threshold tracking is preserved). The reset fires at most once per
/// consecutive failure streak; a successful pass re-arms the lever.
///
/// Issue #1792: this used to also promise clearing of failed
/// `CandidateOutcomeCache` outcomes, but that cache was never constructed
/// outside tests so the clearing step never ran. The cache has been deleted and
/// the promise withdrawn.
pub fn drought_reset_after_epochs() -> Option<u32> {
    match std::env::var("NEAT_AI_DISCOVERY_DROUGHT_RESET_AFTER_EPOCHS") {
        // Explicit, parseable override: `0` disables the lever, any positive
        // integer sets the threshold.
        Ok(raw) => match raw.trim().parse::<u32>() {
            Ok(0) => {
                warn_guard_disabled(
                    "NEAT_AI_DISCOVERY_DROUGHT_RESET_AFTER_EPOCHS",
                    raw.trim(),
                    "the drought-reset escape hatch",
                );
                None
            }
            Ok(n) => Some(n),
            // Unparsable value — fall back to the armed default rather than
            // silently disabling the escape hatch.
            Err(_) => Some(DEFAULT_DROUGHT_RESET_AFTER_EPOCHS),
        },
        // Unset — armed by default.
        Err(_) => Some(DEFAULT_DROUGHT_RESET_AFTER_EPOCHS),
    }
}
