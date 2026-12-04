//! GPU Analyzer core module — `GpuAnalyzer` struct, `GpuEvaluator` trait,
//! initialisation, and shared helper functions.
//!
//! Per-evaluation pipeline builders and batch methods are in sibling modules
//! (Issue #520): `helpful_evaluation`, `harmful_evaluation`, `relu_evaluation`,
//! `activation_evaluation`.

#![allow(clippy::cast_precision_loss)] // Intentional numeric casts for GPU/neural network computation (Issue #873)
use anyhow::Result;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use crate::analysis::gpu::admission::{self, DriverStage, GpuAdmissionRefusal, GpuInitPermit};
use crate::analysis::gpu::breaker::{GpuCircuitBreaker, global_gpu_breaker};
use crate::analysis::gpu::device::{
    BoundedProbe, GpuAvailabilityResult, GpuPerformanceTier, create_wgpu_instance_safely,
    detect_gpu_tier, detect_unified_memory, get_adapter_info_internal, no_gpu_result,
    poll_device_until_idle, probe_timeout_result, run_gpu_probe_with_timeout, tripped_probe_result,
};

use crate::analysis::gpu::shaders::GPU_INIT_TIMEOUT_SECS;

use crate::analysis::samples::{HelpfulSample, ReluStats};

use crate::analysis::utils::{
    DEFAULT_GPU_BATCH_SIZE, HIGH_PERF_GPU_BATCH_SIZE, LOW_MEMORY_GPU_BATCH_SIZE, MemoryTier,
    check_system_memory_requirements, detect_memory_tier, get_memory_info, setup_gpu_environment,
};

/// Maximum allocation size (256 MB) for a single GPU batch operation.
/// Caps batch size dynamically to avoid excessive Metal command buffer pressure.
pub const GPU_MAX_BATCH_ALLOC_BYTES: usize = 256 * 1024 * 1024;

/// Central GPU orchestrator for analysis operations.
///
/// `GpuAnalyzer` owns the wgpu device and queue, creates and caches compute pipelines,
/// and implements batch evaluation for all analysis types. It can be used directly or
/// via `GpuWorkQueue` wrapper for concurrent access.
///
/// Pipeline creation is expensive (~100ms per device), so pipelines are built once
/// during construction and reused for all subsequent evaluations.
pub struct GpuAnalyzer {
    pub(super) device: Option<wgpu::Device>,
    pub(super) queue: Option<wgpu::Queue>,
    pub(super) helpful_layout: Option<wgpu::BindGroupLayout>,
    pub(super) helpful_pipeline: Option<wgpu::ComputePipeline>,
    pub(super) harmful_layout: Option<wgpu::BindGroupLayout>,
    pub(super) harmful_pipeline: Option<wgpu::ComputePipeline>,
    pub(super) relu_layout: Option<wgpu::BindGroupLayout>,
    pub(super) relu_pipeline: Option<wgpu::ComputePipeline>,
    pub(super) activation_layout: Option<wgpu::BindGroupLayout>,
    pub(super) activation_pipeline: Option<wgpu::ComputePipeline>,
    /// Reduction pipeline for `HelpfulContribution` aggregation (Issue #218)
    pub(super) helpful_reduce_layout: Option<wgpu::BindGroupLayout>,
    pub(super) helpful_reduce_pipeline: Option<wgpu::ComputePipeline>,
    /// Reduction pipeline for `HarmfulContribution` aggregation (Issue #218)
    pub(super) harmful_reduce_layout: Option<wgpu::BindGroupLayout>,
    pub(super) harmful_reduce_pipeline: Option<wgpu::ComputePipeline>,
    /// Reduction pipeline for `ActivationOutput` aggregation (Issue #567)
    pub(super) activation_reduce_layout: Option<wgpu::BindGroupLayout>,
    pub(super) activation_reduce_pipeline: Option<wgpu::ComputePipeline>,
    /// Optimised GPU batch size based on detected hardware.
    /// Higher values improve GPU utilisation on high-performance hardware.
    pub(super) batch_size: usize,
    /// Set by the device-lost callback registered in [`GpuAnalyzer::new`]
    /// (Issue #2363). wgpu 30 reports a lost device through this callback rather
    /// than a stable error string, so recovery reads this flag as well as the
    /// error text.
    pub(super) device_lost: Arc<AtomicBool>,
}

/// Trait for GPU-based evaluation operations.
///
/// This allows helper functions to work with either a direct `GpuAnalyzer`
/// or a shared `GpuWorkQueue` without code duplication.
pub trait GpuEvaluator {
    /// Evaluate `ReLU` activation for neuron candidates.
    /// Returns (`positive_stats`, `negative_stats`, `baseline_error_sq`).
    fn evaluate_relu(
        &self,
        samples: &[HelpfulSample],
        threshold: f32,
    ) -> Result<(ReluStats, ReluStats, f32)>;

    /// Evaluate general activation function for neuron candidates.
    /// Returns (`sum_activation_sq`, `sum_error_activation`, `total_baseline_error_sq`, `improved_count`).
    fn evaluate_activation(
        &self,
        samples: &[HelpfulSample],
        activation_type: u32,
        orientation: f32,
        scale: f32,
    ) -> Result<(f32, f32, f32, u32)>;

    /// Batch-evaluate multiple activation functions in a single GPU call (Issue #201).
    /// Returns Vec of (`sum_activation_sq`, `sum_error_activation`, `total_baseline_error_sq`, `improved_count`).
    fn evaluate_activations_batched(
        &self,
        samples: &[HelpfulSample],
        activation_configs: &[(u32, f32, f32)],
    ) -> Result<Vec<(f32, f32, f32, u32)>>;
}

/// Implementation for direct `GpuAnalyzer` access.
impl GpuEvaluator for GpuAnalyzer {
    fn evaluate_relu(
        &self,
        samples: &[HelpfulSample],
        threshold: f32,
    ) -> Result<(ReluStats, ReluStats, f32)> {
        self.evaluate_relu_gpu(samples, threshold)
    }

    fn evaluate_activation(
        &self,
        samples: &[HelpfulSample],
        activation_type: u32,
        orientation: f32,
        scale: f32,
    ) -> Result<(f32, f32, f32, u32)> {
        self.evaluate_activation_gpu(samples, activation_type, orientation, scale)
    }

    fn evaluate_activations_batched(
        &self,
        samples: &[HelpfulSample],
        activation_configs: &[(u32, f32, f32)],
    ) -> Result<Vec<(f32, f32, f32, u32)>> {
        self.evaluate_activations_batched_gpu(samples, activation_configs)
    }
}

/// Check minimum system requirements. Returns `Some(result)` if NOT met, `None` if OK.
/// On macOS, memory failure is an error; on Linux, graceful disable (Issue #326).
fn check_minimum_system_requirements() -> Option<GpuAvailabilityResult> {
    let (available, total) = get_memory_info();

    // Use the utility function from the memory module
    if let Some(reason) = check_system_memory_requirements(available, total) {
        let available_gb = available as f64 / (1024.0 * 1024.0 * 1024.0);
        let total_gb = total as f64 / (1024.0 * 1024.0 * 1024.0);
        tracing::warn!(
            available_gb = format_args!("{available_gb:.2}"),
            total_gb = format_args!("{total_gb:.1}"),
            "Memory check failed — discovery disabled"
        );

        // On macOS, memory failure should be treated as an error because:
        // 1. macOS always has working GPU (Metal)
        // 2. macOS can quickly reclaim cached memory
        // 3. We want callers to know this is a memory issue, not "no GPU"
        // Issue #326: Prevent misleading "no usable GPU" messages on Mac.
        #[cfg(target_os = "macos")]
        let is_error = true;
        #[cfg(not(target_os = "macos"))]
        let is_error = false; // Graceful disable on Linux (may not have GPU)

        return Some(GpuAvailabilityResult {
            available: false,
            reason: Some(reason),
            is_error,
            device_type: None,
        });
    }

    // Requirements met
    None
}

/// The wgpu probe sequence run inside the bounded thread: instance creation,
/// `request_adapter`, then `request_device`. Pulled out of
/// `check_gpu_availability` so it can be spawned onto a dedicated thread —
/// wgpu's instance and adapter are created and consumed entirely within the
/// closure (Issue #2332).
fn check_gpu_availability_probe(permit: &GpuInitPermit) -> GpuAvailabilityResult {
    // Use safe instance creation to avoid panics from EGL/GL backend probing on Linux
    let Some(instance) = create_wgpu_instance_safely(permit) else {
        // A refusal after admission is recorded in the permit's slot, which the
        // caller reads so the refusal stays typed and uncached (Issue #2588).
        return no_gpu_result("wgpu instance creation failed (GPU backend unavailable)");
    };
    let adapter = match permit.run_driver_step(DriverStage::Adapter, || {
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
    }) {
        Ok(result) => result,
        Err(refusal) => return no_gpu_result(&refusal.to_string()),
    };

    let adapter = match adapter {
        Ok(adapter) => adapter,
        Err(_) => return no_gpu_result("No GPU adapter found"),
    };

    let device_type: crate::analysis::shared::GpuDeviceType = adapter.get_info().device_type.into();

    let device_result = match permit.run_driver_step(DriverStage::Device, || {
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("NEAT-AI Discovery GPU probe device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))
    }) {
        Ok(result) => result,
        Err(refusal) => return no_gpu_result(&refusal.to_string()),
    };

    match device_result {
        Ok(_) => GpuAvailabilityResult {
            available: true,
            reason: None,
            is_error: false,
            device_type: Some(device_type),
        },
        Err(e) => no_gpu_result(&format!("GPU device creation failed: {e}")),
    }
}

/// Bounded form of `check_gpu_availability`, testable without real GPU
/// hardware (Issue #2332).
///
/// Runs `probe` on a dedicated thread with a `timeout` deadline; on timeout,
/// `breaker` is tripped with `GpuTripReason::InitTimeout` and the stuck
/// thread is leaked rather than joined, mirroring `GpuWorkQueue::new`. A probe
/// that panics fails the check without tripping the breaker — a panic is not
/// evidence the GPU itself is wedged.
pub(crate) fn check_gpu_availability_with(
    timeout: Duration,
    breaker: &GpuCircuitBreaker,
    probe: impl FnOnce() -> GpuAvailabilityResult + Send + 'static,
) -> GpuAvailabilityResult {
    match run_gpu_probe_with_timeout(timeout, breaker, probe) {
        BoundedProbe::Completed(result) => result,
        BoundedProbe::TimedOut => probe_timeout_result(),
        BoundedProbe::Failed => no_gpu_result("GPU capability probe thread failed"),
        BoundedProbe::Tripped => tripped_probe_result(breaker),
    }
}

/// Adjust batch size based on both GPU tier and memory availability.
fn get_adjusted_batch_size(gpu_tier: GpuPerformanceTier) -> usize {
    // Check for explicit override first
    if let Some(size) = get_batch_size_override() {
        return size;
    }

    let base_size = match gpu_tier {
        GpuPerformanceTier::High => HIGH_PERF_GPU_BATCH_SIZE,
        GpuPerformanceTier::Standard | GpuPerformanceTier::Unknown => DEFAULT_GPU_BATCH_SIZE,
    };

    // Reduce batch size if memory is constrained
    // Standard memory tier should also reduce batch size to prevent Metal command buffer exhaustion
    match detect_memory_tier() {
        MemoryTier::Low => LOW_MEMORY_GPU_BATCH_SIZE.min(base_size),
        MemoryTier::Standard => DEFAULT_GPU_BATCH_SIZE.min(base_size), // Use 512 max, not 1024
        MemoryTier::High => base_size,
    }
}

/// Get cached batch size override from environment variable.
///
/// Delegates to [`crate::config::gpu_batch_size_override()`].
fn get_batch_size_override() -> Option<usize> {
    crate::config::gpu_batch_size_override()
}

/// Get optimised GPU batch size based on detected GPU tier (without memory adjustment).
/// Used by tests. Production code uses `get_adjusted_batch_size()` which also considers memory.
#[cfg(test)]
pub fn get_batch_size_for_tier(tier: GpuPerformanceTier) -> usize {
    // Check for explicit override first (cached)
    if let Some(size) = get_batch_size_override() {
        return size;
    }

    match tier {
        GpuPerformanceTier::High => HIGH_PERF_GPU_BATCH_SIZE,
        GpuPerformanceTier::Standard | GpuPerformanceTier::Unknown => DEFAULT_GPU_BATCH_SIZE,
    }
}

/// Log GPU adapter info once per process for diagnostic purposes.
/// This helps users understand what hardware is being used and the selected batch size.
fn log_gpu_info_once(
    adapter_info: &wgpu::AdapterInfo,
    tier: GpuPerformanceTier,
    batch_size: usize,
) {
    use std::sync::OnceLock;
    static LOGGED: OnceLock<bool> = OnceLock::new();

    LOGGED.get_or_init(|| {
        // Always log GPU info to help diagnose performance issues
        let tier_str = match tier {
            GpuPerformanceTier::High => "high-performance",
            GpuPerformanceTier::Standard => "standard",
            GpuPerformanceTier::Unknown => "unknown",
        };

        let device_type = match adapter_info.device_type {
            wgpu::DeviceType::DiscreteGpu => "discrete",
            wgpu::DeviceType::IntegratedGpu => "integrated",
            wgpu::DeviceType::VirtualGpu => "virtual",
            wgpu::DeviceType::Cpu => "CPU",
            wgpu::DeviceType::Other => "other",
        };

        tracing::info!(
            gpu_name = %adapter_info.name,
            device_type = device_type,
            backend = %format!("{:?}", adapter_info.backend).to_lowercase(),
            tier = tier_str,
            batch_size = batch_size,
            "GPU device initialised"
        );

        if adapter_info.device_type == wgpu::DeviceType::Cpu {
            tracing::warn!(
                gpu_name = %adapter_info.name,
                "Only a software (CPU) wgpu adapter is available — discovery runs on a CPU rasteriser and is far slower than a real GPU; check checkGpuAvailable's softwareAdapter field (Issue #2318)"
            );
        }

        // Provide tuning hints at debug level
        tracing::debug!(
            "GPU tuning: set NEAT_AI_DISCOVERY_GPU_BATCH_SIZE=N to override (64-4096) — \
             higher values improve GPU utilisation on powerful hardware"
        );

        true
    });
}

/// Shared by `gpu_availability_admitted` (Issue #2588).
static GPU_AVAILABLE: OnceLock<bool> = OnceLock::new();
static GPU_AVAILABLE_SERIAL: Mutex<()> = Mutex::new(());

impl GpuAnalyzer {
    /// Cached probe for whether a usable GPU device is available.
    ///
    /// A refused admission (GPU off, torn-down lifecycle) reads as `false`.
    pub fn gpu_is_available() -> bool {
        Self::gpu_availability_admitted().unwrap_or(false)
    }

    /// Like [`Self::gpu_is_available`], but surfaces the admission refusal
    /// (Issue #2588).
    ///
    /// Admission is always requested first, even when the answer is cached, so
    /// GPU-off and lifecycle teardown are honoured deterministically. A
    /// refusal is never cached.
    pub fn gpu_availability_admitted() -> Result<bool, GpuAdmissionRefusal> {
        let permit = admission::admit("gpu_is_available")?;
        // Substitute the physical GPU only, after the real admission check.
        #[cfg(test)]
        if admission::uses_fake_gpu() {
            return Ok(true);
        }
        // Test-only: probe the real driver-start path whatever is cached.
        #[cfg(test)]
        if admission::bypasses_availability_cache() {
            let slot = permit.refusal_slot();
            let available = Self::check_gpu_availability_with_permit(permit).available;
            return slot.take().map_or(Ok(available), Err);
        }
        if let Some(cached) = GPU_AVAILABLE.get() {
            return Ok(*cached);
        }
        // A driver start refused after admission is returned typed and is never
        // cached as "GPU unavailable" (Issue #2588).
        admission::cache_unless_refused(&GPU_AVAILABLE, &GPU_AVAILABLE_SERIAL, permit, |permit| {
            Self::check_gpu_availability_with_permit(permit).available
        })
    }

    /// Fail-fast availability guard for the per-module analyses (Issue #2588).
    ///
    /// Unlike [`Self::gpu_is_available`] this keeps a refused admission typed:
    /// a lifecycle torn down after the caller's initial check surfaces as
    /// `DiscoveryError::GpuLifecycleClosed` (`gpu_lifecycle_closed`), not as a
    /// permanent `GpuUnavailable` on a healthy GPU.
    pub fn require_available() -> anyhow::Result<()> {
        match Self::gpu_availability_admitted() {
            Err(refusal) => Err(refusal.into_discovery_error().into()),
            Ok(false) => Err(crate::ffi_types::DiscoveryError::GpuUnavailable {
                reason: "No compatible GPU adapter found on this system".to_string(),
            }
            .into()),
            Ok(true) => Ok(()),
        }
    }

    /// Check GPU availability with detailed diagnostics and error classification.
    ///
    /// The probe itself is bounded by `GPU_INIT_TIMEOUT_SECS` against the
    /// process-wide breaker (Issue #2332) — see `check_gpu_availability_with`.
    /// A refused admission is reported as unavailable (Issue #2588).
    pub fn check_gpu_availability() -> GpuAvailabilityResult {
        match Self::check_gpu_availability_admitted() {
            Ok(result) => result,
            Err(refusal) => GpuAvailabilityResult {
                available: false,
                reason: Some(refusal.to_string()),
                is_error: !matches!(refusal, GpuAdmissionRefusal::GpuOff),
                device_type: None,
            },
        }
    }

    /// Admission-gated form of [`Self::check_gpu_availability`] (Issue #2588).
    pub fn check_gpu_availability_admitted() -> Result<GpuAvailabilityResult, GpuAdmissionRefusal> {
        let permit = admission::admit("check_gpu_availability")?;
        let slot = permit.refusal_slot();
        let result = Self::check_gpu_availability_with_permit(permit);
        // A driver start refused after admission stays typed, not "no GPU".
        slot.take().map_or(Ok(result), Err)
    }

    fn check_gpu_availability_with_permit(permit: GpuInitPermit) -> GpuAvailabilityResult {
        // Check minimum system requirements FIRST before any GPU operations.
        // This prevents hangs on very old/constrained machines by disabling discovery early.
        if let Some(result) = check_minimum_system_requirements() {
            return result;
        }

        // Suppress Mesa/libEGL warnings if requested and set XDG_RUNTIME_DIR
        // (required by wgpu on Linux/Wayland). The writes only happen while the
        // process is observably single-threaded; otherwise they are skipped and
        // logged rather than racing a concurrent getenv (Issue #1873).
        setup_gpu_environment();

        // The permit moves into the probe thread (Issue #2588).
        check_gpu_availability_with(
            Duration::from_secs(GPU_INIT_TIMEOUT_SECS),
            global_gpu_breaker(),
            move || check_gpu_availability_probe(&permit),
        )
    }

    /// Check if the GPU supports unified memory (Apple Silicon / integrated GPU).
    ///
    /// A refused admission returns `false` without caching (Issue #2588).
    pub fn supports_unified_memory() -> bool {
        #[cfg(test)]
        if admission::uses_fake_gpu() {
            return false;
        }
        static UNIFIED_MEMORY: OnceLock<bool> = OnceLock::new();

        if let Some(cached) = UNIFIED_MEMORY.get() {
            return *cached;
        }
        static SERIAL: Mutex<()> = Mutex::new(());
        let Ok(permit) = admission::admit("supports_unified_memory") else {
            return false;
        };
        // A refused driver start reads as `false` and is not cached.
        admission::cache_unless_refused(&UNIFIED_MEMORY, &SERIAL, permit, |permit| {
            let Some(info) = get_adapter_info_internal(permit) else {
                return false;
            };
            detect_unified_memory(&info)
        })
        .unwrap_or(false)
    }

    /// Get GPU adapter info, or `None` if no GPU is available.
    ///
    /// A refused admission returns `None` without caching (Issue #2588).
    pub fn get_adapter_info() -> Option<crate::analysis::shared::GpuAdapterInfo> {
        #[cfg(test)]
        if admission::uses_fake_gpu() {
            return None;
        }
        static ADAPTER_INFO: OnceLock<Option<crate::analysis::shared::GpuAdapterInfo>> =
            OnceLock::new();

        if let Some(cached) = ADAPTER_INFO.get() {
            return cached.clone();
        }
        static SERIAL: Mutex<()> = Mutex::new(());
        let permit = admission::admit("get_adapter_info").ok()?;
        // A refused driver start reads as `None` and is not cached.
        admission::cache_unless_refused(&ADAPTER_INFO, &SERIAL, permit, |permit| {
            let raw_info = get_adapter_info_internal(permit)?;
            let has_unified_memory = detect_unified_memory(&raw_info);
            let config = crate::analysis::shared::ZeroCopyBufferConfig::from_env();
            let zero_copy_enabled = config.enabled_with_hardware(has_unified_memory);

            Some(crate::analysis::shared::GpuAdapterInfo {
                name: raw_info.name,
                device_type: raw_info.device_type.into(),
                has_unified_memory,
                zero_copy_enabled,
            })
        })
        .ok()
        .flatten()
    }

    /// Check if this `GpuAnalyzer` has a valid GPU device (always `true` after `new()`).
    pub fn has_gpu(&self) -> bool {
        self.device.is_some()
    }

    /// Create a new `GpuAnalyzer` with all pipelines initialised (~100ms; reuse the instance).
    pub fn new() -> Result<Self> {
        // Issue #2588: admission gate before any native GPU work. The permit
        // lives until the end of this function, covering device creation.
        let permit = admission::admit("GpuAnalyzer::new")
            .map_err(|r| anyhow::Error::from(r.into_discovery_error()))?;

        // Suppress Mesa/libEGL warnings if requested and set XDG_RUNTIME_DIR
        // (required by wgpu on Linux/Wayland). The writes only happen while the
        // process is observably single-threaded; otherwise they are skipped and
        // logged rather than racing a concurrent getenv (Issue #1873).
        setup_gpu_environment();

        // Use safe instance creation to avoid panics from EGL/GL backend probing on Linux
        let instance = create_wgpu_instance_safely(&permit).ok_or_else(|| {
            match permit.refusal_slot().take() {
                Some(refusal) => anyhow::Error::from(refusal.into_discovery_error()),
                None => anyhow::anyhow!(
                    "wgpu instance creation failed (GPU backend unavailable). \
                     Discovery requires GPU acceleration."
                ),
            }
        })?;
        let adapter = permit
            .run_driver_step(DriverStage::Adapter, || {
                pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                    apply_limit_buckets: false,
                }))
            })
            .map_err(|r| anyhow::Error::from(r.into_discovery_error()))?;

        let adapter = match adapter {
            Ok(adapter) => adapter,
            Err(_) => {
                // GPU is required - return an error instead of a CPU-only analyzer.
                // TypeScript calls check_gpu_available() before discovery, but the GPU
                // could become unavailable due to race conditions or resource exhaustion.
                anyhow::bail!(
                    "GPU adapter not available. Discovery requires GPU acceleration. \
                     This may indicate a transient GPU resource issue - consider retrying."
                );
            }
        };

        // Detect GPU tier and system resources for auto-tuning
        let adapter_info = adapter.get_info();
        let gpu_tier = detect_gpu_tier(&adapter_info);
        // Batch size is adjusted based on BOTH GPU tier AND available memory
        let batch_size = get_adjusted_batch_size(gpu_tier);

        // Log GPU info once per process (helps diagnose performance issues)
        log_gpu_info_once(&adapter_info, gpu_tier, batch_size);

        let device_result = permit
            .run_driver_step(DriverStage::Device, || {
                pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                    label: Some("NEAT-AI Discovery GPU device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                    ..Default::default()
                }))
            })
            .map_err(|r| anyhow::Error::from(r.into_discovery_error()))?;
        let (device, queue) = match device_result {
            Ok(result) => result,
            Err(e) => {
                // GPU is required - return an error instead of a CPU-only analyzer.
                // TypeScript calls check_gpu_available() before discovery, but the GPU
                // could become unavailable due to race conditions or resource exhaustion.
                anyhow::bail!(
                    "GPU device creation failed: {e}. Discovery requires GPU acceleration. \
                     This may indicate a transient GPU resource issue - consider retrying."
                );
            }
        };

        // Issue #2363: record a lost device as a flag. The callback fires for every
        // loss reason; wgpu 30 defines only `Unknown` and `Destroyed` today.
        let device_lost = Arc::new(AtomicBool::new(false));
        let device_lost_flag = Arc::clone(&device_lost);
        device.set_device_lost_callback(move |reason, message| {
            device_lost_flag.store(true, Ordering::SeqCst);
            tracing::warn!(
                reason = ?reason,
                message = %message,
                "GPU device lost (Issue #2363); flagging for recovery"
            );
        });

        let (helpful_layout, helpful_pipeline) =
            Self::build_helpful_pipeline(&device, "helpful-synapse-pipeline");
        let (harmful_layout, harmful_pipeline) =
            Self::build_harmful_pipeline(&device, "harmful-synapse-pipeline");
        let (relu_layout, relu_pipeline) = Self::build_relu_pipeline(&device, "relu-pipeline");
        let (activation_layout, activation_pipeline) =
            Self::build_activation_pipeline(&device, "activation-pipeline");
        // Issue #218: Build reduction pipelines for GPU-side aggregation
        let (helpful_reduce_layout, helpful_reduce_pipeline) =
            Self::build_helpful_reduce_pipeline(&device, "helpful-reduce-pipeline");
        let (harmful_reduce_layout, harmful_reduce_pipeline) =
            Self::build_harmful_reduce_pipeline(&device, "harmful-reduce-pipeline");
        // Issue #567: Build activation reduction pipeline
        let (activation_reduce_layout, activation_reduce_pipeline) =
            Self::build_activation_reduce_pipeline(&device, "activation-reduce-pipeline");

        // CRITICAL: Warm up the GPU by polling to ensure all pipeline creation work is complete.
        //
        // We intentionally avoid `Maintain::Wait` here because it can block forever if the
        // GPU driver wedges on a specific machine. If this doesn't settle quickly, treat it
        // as a GPU initialisation failure and return an error so callers can restart/skip.
        poll_device_until_idle(
            &device,
            Duration::from_secs(GPU_INIT_TIMEOUT_SECS),
            "GPU warm-up after pipeline creation",
        )?;

        Ok(Self {
            device: Some(device),
            queue: Some(queue),
            helpful_layout: Some(helpful_layout),
            helpful_pipeline: Some(helpful_pipeline),
            harmful_layout: Some(harmful_layout),
            harmful_pipeline: Some(harmful_pipeline),
            relu_layout: Some(relu_layout),
            relu_pipeline: Some(relu_pipeline),
            activation_layout: Some(activation_layout),
            activation_pipeline: Some(activation_pipeline),
            helpful_reduce_layout: Some(helpful_reduce_layout),
            helpful_reduce_pipeline: Some(helpful_reduce_pipeline),
            harmful_reduce_layout: Some(harmful_reduce_layout),
            harmful_reduce_pipeline: Some(harmful_reduce_pipeline),
            activation_reduce_layout: Some(activation_reduce_layout),
            activation_reduce_pipeline: Some(activation_reduce_pipeline),
            batch_size,
            device_lost,
        })
    }

    /// Create a new `GpuAnalyzer` with all pipelines initialised, overriding
    /// the auto-detected batch size (Issue #1083).
    ///
    /// Used by the GPU recovery loop to re-initialise with a reduced batch size
    /// after memory exhaustion.
    pub fn new_with_batch_size(batch_size_override: usize) -> Result<Self> {
        let mut analyzer = Self::new()?;
        analyzer.batch_size = batch_size_override;
        Ok(analyzer)
    }

    /// Return the current effective batch size.
    pub fn batch_size(&self) -> usize {
        self.batch_size
    }
}

#[cfg(test)]
#[path = "issue_2332_probe_timeout_test.rs"]
mod issue_2332_probe_timeout_test;

#[cfg(test)]
mod tests {
    use super::*;

    // Tautological constant-pin tests removed (Issue #1469):
    // `test_workgroup_size_constant`, `test_min_neuron_sample_count` and
    // `test_gpu_max_batch_alloc_bytes` only re-asserted each constant's own
    // literal — they could never catch a bug, only flag a deliberate retune.
    // The WORKGROUP_SIZE invariants (power-of-two, within hardware limits) are
    // already guarded at compile time in `shaders.rs`; the batch-size tiering
    // behaviour is covered by `test_batch_size_for_tier` below.

    #[test]
    fn test_batch_size_for_tier() {
        let high = get_batch_size_for_tier(GpuPerformanceTier::High);
        let standard = get_batch_size_for_tier(GpuPerformanceTier::Standard);
        let unknown = get_batch_size_for_tier(GpuPerformanceTier::Unknown);

        assert!(high >= standard);
        assert_eq!(standard, unknown);
    }
}
