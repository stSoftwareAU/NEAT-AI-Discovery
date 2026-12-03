//! GPU device management module
//!
//! This module contains GPU device initialisation, detection, and buffer management
//! code extracted from the monolithic implementation.rs file (Issue #272).
//!
//! ## Contents
//!
//! - `GpuPerformanceTier` - GPU performance classification for auto-tuning
//! - `GpuAvailabilityResult` - Result of GPU availability check with diagnostics
//! - Device detection functions (`detect_unified_memory`, `detect_gpu_tier`)
//! - Safe wgpu instance creation (`create_wgpu_instance_safely`)
//! - Buffer mapping helpers (`poll_device_until_idle`, `wait_for_buffer_map`, etc.)
//!
//! ## Dependencies
//!
//! **Incoming dependencies (modules that use device):**
//! - GPU work queue (device access)
//! - GPU pipelines (device for pipeline creation)
//! - Memory utilities (GPU memory detection)
//!
//! **Outgoing dependencies (device needs these):**
//! - wgpu crate
//! - Memory utilities (tier detection)
//! - Constants (timeouts)

use anyhow::{Result, anyhow};
use std::thread;
use std::time::Duration;

use crate::analysis::gpu::admission::{DriverStage, GpuInitPermit};
use crate::analysis::gpu::breaker::{GpuCircuitBreaker, GpuTripReason};
use crate::analysis::gpu::heartbeat::{beat_buffer_mapped, beat_device_idle};
use crate::analysis::utils::setup_gpu_environment;

// =============================================================================
// Constants
// =============================================================================

/// Maximum timeout for GPU queue operations (in seconds).
/// Imported from deadline module.
pub use crate::analysis::utils::GPU_QUEUE_TIMEOUT_MAX_SECS;

/// Buffer map timeout is always 5 seconds shorter than queue timeout to avoid race conditions.
/// If both timeouts are the same, the queue might timeout before the GPU thread
/// has a chance to return its own timeout error, leaving the thread stuck.
pub const GPU_BUFFER_MAP_TIMEOUT_MARGIN_SECS: u64 = 5;

/// Default buffer map timeout for internal GPU operations (in seconds).
/// This is used inside the GPU thread where we don't have access to the external deadline.
/// Set to max queue timeout minus margin for safety.
pub const GPU_BUFFER_MAP_TIMEOUT_SECS: u64 =
    GPU_QUEUE_TIMEOUT_MAX_SECS - GPU_BUFFER_MAP_TIMEOUT_MARGIN_SECS;

/// Timeout for GPU thread initialisation (in seconds), re-exported from
/// `shaders.rs` — the single source of truth (Issue #2311).
pub use super::shaders::GPU_INIT_TIMEOUT_SECS;

// =============================================================================
// GPU Performance Tier
// =============================================================================

/// Detected GPU performance tier for auto-tuning.
///
/// This classification is used to select appropriate batch sizes and optimisation
/// strategies based on the detected GPU hardware.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuPerformanceTier {
    /// High-performance GPU (M4, M3 Pro/Max, M2 Pro/Max, dedicated GPUs)
    High,
    /// Standard GPU (M1, M2, M3 base, integrated GPUs)
    Standard,
    /// Unknown/fallback
    Unknown,
}

// =============================================================================
// GPU Availability Result
// =============================================================================

/// Result of GPU availability check with detailed diagnostics.
///
/// This struct provides information about whether a GPU is available for use,
/// along with a human-readable reason and error status.
#[derive(Debug, Clone)]
pub struct GpuAvailabilityResult {
    /// Whether a GPU is available for use.
    pub available: bool,
    /// Human-readable reason for the availability status.
    pub reason: Option<String>,
    /// Whether this is an error condition: true on macOS when the GPU is
    /// unavailable, and true for every platform when the capability probe
    /// itself times out (Issue #2332) — a hung driver is a fault, not a
    /// graceful "no GPU here" outcome.
    pub is_error: bool,
    /// Adapter classification when a device was created; `None` when no GPU
    /// is available (Issue #2318).
    pub device_type: Option<crate::analysis::shared::GpuDeviceType>,
}

// =============================================================================
// GPU Detection Functions
// =============================================================================

/// Detect if the GPU has unified memory architecture.
///
/// Unified memory means CPU and GPU share the same physical memory,
/// enabling zero-copy buffer sharing.
///
/// Returns `true` for:
/// - Apple Silicon (M1/M2/M3/M4) - always unified memory
/// - Integrated GPUs on some Vulkan devices (may support unified memory)
///
/// Returns `false` for:
/// - Discrete GPUs (separate VRAM)
pub fn detect_unified_memory(adapter_info: &wgpu::AdapterInfo) -> bool {
    let name = adapter_info.name.to_lowercase();

    // Apple Silicon always has unified memory
    if name.contains("apple") {
        return true;
    }

    // Integrated GPUs may have unified memory (e.g., Intel, AMD APUs)
    // However, wgpu doesn't expose whether the memory is actually unified,
    // so we're conservative and only claim unified for Apple Silicon.
    //
    // Note: Some integrated GPUs on Linux with Vulkan might support unified memory,
    // but the wgpu API doesn't expose this information reliably.
    // We could enable this in the future with more testing.
    false
}

/// Detect GPU performance tier from adapter info.
///
/// Returns `High` for M4, Pro/Max variants, and discrete GPUs.
/// Returns `Standard` for base M-series and integrated GPUs.
/// Returns `Unknown` otherwise.
pub fn detect_gpu_tier(adapter_info: &wgpu::AdapterInfo) -> GpuPerformanceTier {
    let name = adapter_info.name.to_lowercase();

    // M4 series - highest performance
    if name.contains("m4") {
        return GpuPerformanceTier::High;
    }

    // Pro/Max/Ultra variants of any M-series - high performance
    if (name.contains("m1") || name.contains("m2") || name.contains("m3"))
        && (name.contains("pro") || name.contains("max") || name.contains("ultra"))
    {
        return GpuPerformanceTier::High;
    }

    // Base M-series - standard performance
    if name.contains("m1") || name.contains("m2") || name.contains("m3") {
        return GpuPerformanceTier::Standard;
    }

    // Dedicated GPUs are typically high performance
    if adapter_info.device_type == wgpu::DeviceType::DiscreteGpu {
        return GpuPerformanceTier::High;
    }

    // Integrated GPUs - standard
    if adapter_info.device_type == wgpu::DeviceType::IntegratedGpu {
        return GpuPerformanceTier::Standard;
    }

    GpuPerformanceTier::Unknown
}

// =============================================================================
// Safe wgpu Instance Creation
// =============================================================================

/// Safely create a wgpu Instance, avoiding panics from backend probing.
///
/// On Linux with old hardware or missing GPU drivers, wgpu's EGL/OpenGL backend
/// can panic during initialisation (e.g., "`BadDisplay`" errors). This function:
///
/// - On Linux: Disables the GL backend entirely, using only Vulkan to avoid EGL panics
/// - On macOS: Uses Metal (the default and only backend on macOS)
/// - On all platforms: Wraps instance creation in `catch_unwind` as a safety net
///
/// Returns `None` if instance creation fails or panics, allowing callers to handle
/// the failure gracefully (e.g., treating missing GPU as discovery-disabled on Linux).
///
/// Callers must hold a [`GpuInitPermit`] from `admission::admit` (Issue #2588),
/// which makes the native admission gate compile-time mandatory. The permit is
/// only a reservation: the closure check is repeated here, immediately before
/// `wgpu::Instance::new`, so a lifecycle closed after admission refuses the
/// start. That refusal also returns `None`; the caller reads the typed reason
/// from `permit.refusal_slot()`.
pub fn create_wgpu_instance_safely(permit: &GpuInitPermit) -> Option<wgpu::Instance> {
    use std::panic;

    // On Linux, avoid GL/GLES backend which can panic on EGL initialisation
    // when /dev/dri devices are missing or inaccessible.
    #[cfg(target_os = "linux")]
    let backends = wgpu::Backends::VULKAN;

    // On macOS, Metal is the only backend and should always work
    #[cfg(target_os = "macos")]
    let backends = wgpu::Backends::METAL;

    // On other platforms, use all available backends
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    let backends = wgpu::Backends::all();

    // Wrap in catch_unwind to handle any remaining panics from backend probing
    let result = permit
        .run_driver_step(DriverStage::Instance, || {
            panic::catch_unwind(panic::AssertUnwindSafe(|| {
                wgpu::Instance::new(wgpu::InstanceDescriptor {
                    backends,
                    ..wgpu::InstanceDescriptor::new_without_display_handle()
                })
            }))
        })
        .ok()?;

    match result {
        Ok(instance) => Some(instance),
        Err(panic_info) => {
            // Log the panic but don't propagate it
            let panic_msg = if let Some(s) = panic_info.downcast_ref::<&str>() {
                s.to_string()
            } else if let Some(s) = panic_info.downcast_ref::<String>() {
                s.clone()
            } else {
                "Unknown panic during wgpu instance creation".to_string()
            };

            #[cfg(target_os = "linux")]
            {
                // On Linux, this is expected on headless servers without GPU
                tracing::debug!(
                    panic_message = %panic_msg,
                    "wgpu instance creation failed — discovery will be disabled on this machine"
                );
            }

            #[cfg(target_os = "macos")]
            {
                // On macOS, this is unexpected - Metal should always be available
                tracing::error!(
                    panic_message = %panic_msg,
                    "wgpu instance creation failed on macOS — this indicates a system configuration issue"
                );
            }

            #[cfg(not(any(target_os = "linux", target_os = "macos")))]
            {
                tracing::warn!(
                    panic_message = %panic_msg,
                    "wgpu instance creation failed — discovery will be disabled on this machine"
                );
            }

            None
        }
    }
}

// =============================================================================
// Buffer Management Functions
// =============================================================================

/// The GPU waits whose timeout is reported by [`wait_timeout_error`]
/// (Issue #2365).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GpuWaitKind {
    /// `poll_device_until_idle`.
    DevicePoll,
    /// `wait_for_buffer_map`.
    BufferMap,
    /// `wait_for_buffer_maps_batch`.
    BatchBufferMap,
}

impl GpuWaitKind {
    /// Every wait kind, so a test can build each production message.
    #[cfg(test)]
    pub(crate) const ALL: [Self; 3] = [Self::DevicePoll, Self::BufferMap, Self::BatchBufferMap];

    fn description(self) -> &'static str {
        match self {
            Self::DevicePoll => "device poll",
            Self::BufferMap => "buffer mapping",
            Self::BatchBufferMap => "batch buffer mapping",
        }
    }
}

/// Build the error a GPU wait returns when it times out (Issue #2365).
///
/// All three waits in this module report their timeout through this one
/// function, so the text that `is_wait_timeout_error` (in
/// `queue/recovery.rs`) matches has a single source, and the matcher tests
/// build their errors here rather than typing the message in by hand.
pub(crate) fn wait_timeout_error(
    kind: GpuWaitKind,
    timeout: Duration,
    label: Option<&str>,
) -> anyhow::Error {
    let what = kind.description();
    let secs = timeout.as_secs_f64();
    match label {
        Some(label) => anyhow!(
            "GPU {what} timed out after {secs:.1}s ({label}). The GPU driver may be unresponsive."
        ),
        None => {
            anyhow!("GPU {what} timed out after {secs:.1}s. The GPU driver may be unresponsive.")
        }
    }
}

/// Poll the GPU device until it has no work in flight, or a timeout is reached.
///
/// This intentionally avoids `Maintain::Wait` because that can block forever on
/// some machines if the GPU driver wedges. Instead, we poll in a loop and bail
/// out with an error so unattended workers can recover (or watchdog can abort).
pub fn poll_device_until_idle(device: &wgpu::Device, timeout: Duration, label: &str) -> Result<()> {
    use std::time::Instant;
    let start = Instant::now();
    loop {
        match device.poll(wgpu::PollType::Poll) {
            Ok(status) if status.is_queue_empty() => {
                // Issue #1933: only a drained queue is progress — beating inside
                // the poll loop would let a wedged driver fake liveness.
                beat_device_idle();
                return Ok(());
            }
            Ok(_) => {} // Queue not empty yet; keep polling.
            Err(e) => return Err(anyhow!("GPU device poll error ({label}): {e}")),
        }
        if start.elapsed() > timeout {
            return Err(wait_timeout_error(
                GpuWaitKind::DevicePoll,
                timeout,
                Some(label),
            ));
        }
        // Short sleep to avoid busy-waiting.
        thread::sleep(Duration::from_millis(10));
    }
}

/// Build the `map_async` completion callback that forwards the mapping result
/// to the waiter's channel.
///
/// Issue #2313: infallible by design. When a wait times out or fails, the
/// receivers drop before the staging buffers, and wgpu then fires each pending
/// callback inline with `MapAborted`. A panic here would unwind inside wgpu's
/// buffer drop — a second panic that aborts the host process.
pub fn map_result_forwarder(
    sender: std::sync::mpsc::Sender<Result<(), wgpu::BufferAsyncError>>,
) -> impl FnOnce(Result<(), wgpu::BufferAsyncError>) + Send + 'static {
    move |result| {
        // A dropped receiver means the waiter has already returned.
        let _ = sender.send(result);
    }
}

/// Wait for a GPU buffer mapping to complete.
///
/// We avoid `Maintain::Wait` because that can block forever on some machines if
/// the GPU driver is wedged. Instead, we poll in a loop until the callback fires
/// or the timeout is reached.
pub fn wait_for_buffer_map(
    device: &wgpu::Device,
    receiver: &std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    timeout_secs: u64,
) -> Result<()> {
    use std::time::Instant;

    let timeout = Duration::from_secs(timeout_secs);
    let start = Instant::now();
    loop {
        match receiver.try_recv() {
            Ok(Ok(())) => {
                // Issue #1933: a completed mapping is real GPU progress.
                beat_buffer_mapped();
                return Ok(());
            }
            Ok(Err(err)) => return Err(anyhow!("Buffer mapping failed: {err}")),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                return Err(anyhow!("GPU callback channel disconnected"));
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                // Not ready yet; keep polling.
            }
        }

        let queue_empty = matches!(
            device.poll(wgpu::PollType::Poll),
            Ok(status) if status.is_queue_empty()
        );
        if queue_empty && start.elapsed() > Duration::from_millis(250) {
            // If the queue is empty but the callback hasn't fired, something is off.
            // Keep trying until timeout, but this is a strong signal of driver trouble.
        }

        if start.elapsed() > timeout {
            return Err(wait_timeout_error(GpuWaitKind::BufferMap, timeout, None));
        }
        thread::sleep(Duration::from_millis(10));
    }
}

/// Wait for multiple GPU buffer mappings to complete.
///
/// This is an optimisation that calls `map_async` on ALL staging buffers first,
/// then performs a single `device.poll(Wait)` to wait for all buffers simultaneously.
/// This reduces GPU-CPU round trips compared to sequential mapping.
pub fn wait_for_buffer_maps_batch(
    device: &wgpu::Device,
    receivers: &[std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>],
    timeout_secs: u64,
) -> Result<()> {
    if receivers.is_empty() {
        return Ok(());
    }

    use std::time::Instant;

    let timeout = Duration::from_secs(timeout_secs);
    let start = Instant::now();
    let mut done: Vec<Option<Result<(), wgpu::BufferAsyncError>>> = vec![None; receivers.len()];

    loop {
        // Drain as many completion callbacks as possible.
        for (i, receiver) in receivers.iter().enumerate() {
            if done[i].is_some() {
                continue;
            }
            match receiver.try_recv() {
                Ok(result) => {
                    // Issue #1933: each completed mapping is a progress step.
                    beat_buffer_mapped();
                    done[i] = Some(result);
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    return Err(anyhow!("Buffer {i} callback channel disconnected"));
                }
            }
        }

        if done.iter().all(std::option::Option::is_some) {
            // Validate all results.
            for (i, result) in done.into_iter().enumerate() {
                match result.expect("checked is_some") {
                    Ok(()) => {}
                    Err(err) => return Err(anyhow!("Buffer {i} mapping failed: {err}")),
                }
            }
            return Ok(());
        }

        let _ = device.poll(wgpu::PollType::Poll);

        if start.elapsed() > timeout {
            return Err(wait_timeout_error(
                GpuWaitKind::BatchBufferMap,
                timeout,
                None,
            ));
        }
        thread::sleep(Duration::from_millis(10));
    }
}

// =============================================================================
// Bounded GPU Probe (Issue #2332)
// =============================================================================

/// Outcome of a bounded GPU probe (Issue #2332).
///
/// `GpuAnalyzer::new()` already bounds device creation via
/// `GpuWorkQueue::new` (spawned thread + `recv_timeout`); the capability
/// probes (`check_gpu_availability`, `get_adapter_info_internal`) had no such
/// bound and could wedge every `OnceLock::get_or_init` caller behind a hung
/// driver.
#[derive(Debug)]
pub(crate) enum BoundedProbe<T> {
    /// The probe ran to completion within the timeout.
    Completed(T),
    /// The probe did not finish in time; the thread running it is leaked.
    TimedOut,
    /// The probe thread panicked (or failed to spawn) before it could reply.
    Failed,
    /// The breaker was already tripped; no thread was spawned (Issue #2332
    /// follow-up — a tripped breaker must stop new probe threads, not just
    /// future ones started after this call).
    Tripped,
}

/// Run `probe` on a dedicated thread, bounded by `timeout`.
///
/// Honours the breaker's documented contract (`GpuCircuitBreaker::check`):
/// called at the head of every path that would otherwise spawn a GPU thread
/// or start a long wait. If `breaker` is already tripped, returns
/// [`BoundedProbe::Tripped`] without spawning — otherwise a hung driver turns
/// every later capability check into another leaked thread and another full
/// `timeout` wait (Issue #2332 follow-up).
///
/// On timeout, trips `breaker` with [`GpuTripReason::InitTimeout`] and leaks
/// the stuck thread rather than joining it — mirroring `GpuWorkQueue::new` in
/// `queue/scheduling.rs`, which never joins a thread that did not answer in
/// time. The thread is left to the process to reclaim at exit.
pub(crate) fn run_gpu_probe_with_timeout<T: Send + 'static>(
    timeout: Duration,
    breaker: &GpuCircuitBreaker,
    probe: impl FnOnce() -> T + Send + 'static,
) -> BoundedProbe<T> {
    if breaker.is_tripped() {
        tracing::debug!(
            "GPU capability probe skipped — breaker already tripped, refusing to spawn"
        );
        return BoundedProbe::Tripped;
    }

    let (tx, rx) = crossbeam_channel::bounded(1);

    let spawn_result = thread::Builder::new()
        .name("gpu-capability-probe".into())
        .spawn(move || {
            let result = probe();
            // A dropped receiver means the waiter already timed out and
            // moved on; nothing left to do.
            if tx.send(result).is_err() {
                tracing::trace!("GPU capability probe: receiver dropped before result was sent");
            }
        });

    let Ok(handle) = spawn_result else {
        tracing::warn!("GPU capability probe thread failed to spawn");
        return BoundedProbe::Failed;
    };

    match rx.recv_timeout(timeout) {
        Ok(value) => BoundedProbe::Completed(value),
        Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
            breaker.trip(GpuTripReason::InitTimeout);
            tracing::warn!(
                timeout_secs = timeout.as_secs(),
                "GPU capability probe timed out — breaker tripped, probe thread leaked"
            );
            // Leaked like scheduling.rs: cleaned up at process exit, never joined.
            drop(handle);
            BoundedProbe::TimedOut
        }
        Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
            // The probe thread panicked before sending a result; do not trip
            // the breaker — a panic is not evidence the GPU itself is wedged.
            BoundedProbe::Failed
        }
    }
}

/// The result `check_gpu_availability` returns when its bounded probe times
/// out. Treated as an error on every platform (Issue #2332): a hung driver,
/// unlike a genuinely absent GPU, is not a graceful "disabled" outcome.
pub(crate) fn probe_timeout_result() -> GpuAvailabilityResult {
    GpuAvailabilityResult {
        available: false,
        reason: Some(format!(
            "GPU capability probe timed out after {GPU_INIT_TIMEOUT_SECS}s"
        )),
        is_error: true,
        device_type: None,
    }
}

/// The result `check_gpu_availability` returns when the breaker is already
/// tripped: the probe is refused outright rather than spawning another
/// thread into a driver already known to be hung (Issue #2332 follow-up).
/// Treated as an error, matching `probe_timeout_result` — a wedged GPU is not
/// a graceful "disabled" outcome.
pub(crate) fn tripped_probe_result(breaker: &GpuCircuitBreaker) -> GpuAvailabilityResult {
    let reason = breaker
        .trip_reason()
        .map_or("unknown", GpuTripReason::as_str);
    GpuAvailabilityResult {
        available: false,
        reason: Some(format!(
            "GPU circuit breaker already tripped ({reason}) — refusing to probe again"
        )),
        is_error: true,
        device_type: None,
    }
}

// =============================================================================
// Internal Helpers for GPU Availability
// =============================================================================

/// Create a result for when GPU is not available.
/// On macOS this is an error; on Linux it gracefully disables discovery.
pub fn no_gpu_result(reason: &str) -> GpuAvailabilityResult {
    #[cfg(target_os = "macos")]
    {
        // On macOS, Metal should always be available - missing GPU is an error
        GpuAvailabilityResult {
            available: false,
            reason: Some(format!(
                "{reason}. On macOS, GPU (Metal) should always be available. \
                 This may indicate a system configuration issue."
            )),
            is_error: true,
            device_type: None,
        }
    }

    #[cfg(target_os = "linux")]
    {
        // On Linux, GPU may not be available on headless servers - gracefully disable
        GpuAvailabilityResult {
            available: false,
            reason: Some(format!(
                "{reason}. Discovery disabled on this machine. \
                 This is normal for headless Linux servers without GPU hardware or \
                 without proper permissions to access /dev/dri devices."
            )),
            is_error: false,
            device_type: None,
        }
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        // For other platforms, treat as non-error (graceful disable)
        GpuAvailabilityResult {
            available: false,
            reason: Some(format!("{reason}. Discovery disabled on this platform.")),
            is_error: false,
            device_type: None,
        }
    }
}

/// Get raw wgpu adapter info.
///
/// This is an internal helper used by `GpuAnalyzer::supports_unified_memory`
/// and `GpuAnalyzer::get_adapter_info` (both cached behind an `OnceLock`).
/// Instance creation, `request_adapter` and `get_info()` run on a dedicated
/// thread bounded by `GPU_INIT_TIMEOUT_SECS`, so a hung driver cannot wedge
/// every caller forever (Issue #2332); on timeout or probe failure this
/// returns `None`, matching the existing "no GPU" contract. Environment setup
/// stays on the caller thread, before the bounded thread is spawned (Issue
/// #1873).
///
/// The `permit` moves into the probe thread, so it is released only when the
/// probe really finishes, even if this call timed out (Issue #2588).
pub fn get_adapter_info_internal(permit: GpuInitPermit) -> Option<wgpu::AdapterInfo> {
    // Suppress Mesa/libEGL warnings and set XDG_RUNTIME_DIR, but only while
    // the process is observably single-threaded; otherwise the writes are
    // skipped and logged rather than racing a concurrent getenv (Issue
    // #1873). This must run before the probe thread is spawned below, since
    // spawning it would itself make the process multi-threaded.
    setup_gpu_environment();

    let breaker = crate::analysis::gpu::breaker::global_gpu_breaker();
    let probe = run_gpu_probe_with_timeout(
        Duration::from_secs(GPU_INIT_TIMEOUT_SECS),
        breaker,
        move || {
            let instance = create_wgpu_instance_safely(&permit)?;
            let adapter = permit
                .run_driver_step(DriverStage::Adapter, || {
                    pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                        power_preference: wgpu::PowerPreference::HighPerformance,
                        compatible_surface: None,
                        force_fallback_adapter: false,
                        apply_limit_buckets: false,
                    }))
                })
                .ok()?
                .ok()?;

            Some(adapter.get_info())
        },
    );

    match probe {
        BoundedProbe::Completed(value) => value,
        BoundedProbe::TimedOut | BoundedProbe::Failed | BoundedProbe::Tripped => None,
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper to construct `wgpu::AdapterInfo` for tests.
    /// Fills in sensible defaults for fields not relevant to the test.
    fn test_adapter_info(
        name: &str,
        device_type: wgpu::DeviceType,
        backend: wgpu::Backend,
    ) -> wgpu::AdapterInfo {
        wgpu::AdapterInfo {
            name: name.to_string(),
            vendor: 0,
            device: 0,
            device_type,
            device_pci_bus_id: String::new(),
            driver: String::new(),
            driver_info: String::new(),
            backend,
            subgroup_min_size: 0,
            subgroup_max_size: 0,
            transient_saves_memory: Some(false),
            limit_bucket: None,
        }
    }

    #[test]
    fn test_gpu_performance_tier_variants() {
        // Ensure all variants are accessible
        assert_eq!(GpuPerformanceTier::High, GpuPerformanceTier::High);
        assert_eq!(GpuPerformanceTier::Standard, GpuPerformanceTier::Standard);
        assert_eq!(GpuPerformanceTier::Unknown, GpuPerformanceTier::Unknown);
        assert_ne!(GpuPerformanceTier::High, GpuPerformanceTier::Standard);
    }

    #[test]
    fn test_gpu_availability_result_construction() {
        let result = GpuAvailabilityResult {
            available: true,
            reason: None,
            is_error: false,
            device_type: None,
        };
        assert!(result.available);
        assert!(result.reason.is_none());
        assert!(!result.is_error);

        let result_unavailable = GpuAvailabilityResult {
            available: false,
            reason: Some("No GPU found".to_string()),
            is_error: true,
            device_type: None,
        };
        assert!(!result_unavailable.available);
        assert_eq!(result_unavailable.reason.as_deref(), Some("No GPU found"));
        assert!(result_unavailable.is_error);
    }

    #[test]
    fn test_detect_unified_memory_apple() {
        // Test Apple Silicon detection
        let apple_info = test_adapter_info(
            "Apple M1",
            wgpu::DeviceType::IntegratedGpu,
            wgpu::Backend::Metal,
        );
        assert!(detect_unified_memory(&apple_info));

        let apple_m4_info = test_adapter_info(
            "Apple M4 Pro",
            wgpu::DeviceType::IntegratedGpu,
            wgpu::Backend::Metal,
        );
        assert!(detect_unified_memory(&apple_m4_info));
    }

    #[test]
    fn test_detect_unified_memory_non_apple() {
        // Test non-Apple GPU detection (should return false)
        let nvidia_info = test_adapter_info(
            "NVIDIA GeForce RTX 4090",
            wgpu::DeviceType::DiscreteGpu,
            wgpu::Backend::Vulkan,
        );
        assert!(!detect_unified_memory(&nvidia_info));

        let intel_info = test_adapter_info(
            "Intel UHD Graphics 630",
            wgpu::DeviceType::IntegratedGpu,
            wgpu::Backend::Vulkan,
        );
        // Conservative: non-Apple integrated GPUs return false
        assert!(!detect_unified_memory(&intel_info));
    }

    #[test]
    fn test_detect_gpu_tier_m4() {
        let info = test_adapter_info(
            "Apple M4",
            wgpu::DeviceType::IntegratedGpu,
            wgpu::Backend::Metal,
        );
        assert_eq!(detect_gpu_tier(&info), GpuPerformanceTier::High);
    }

    #[test]
    fn test_detect_gpu_tier_m3_pro() {
        let info = test_adapter_info(
            "Apple M3 Pro",
            wgpu::DeviceType::IntegratedGpu,
            wgpu::Backend::Metal,
        );
        assert_eq!(detect_gpu_tier(&info), GpuPerformanceTier::High);
    }

    #[test]
    fn test_detect_gpu_tier_m1_base() {
        let info = test_adapter_info(
            "Apple M1",
            wgpu::DeviceType::IntegratedGpu,
            wgpu::Backend::Metal,
        );
        assert_eq!(detect_gpu_tier(&info), GpuPerformanceTier::Standard);
    }

    #[test]
    fn test_detect_gpu_tier_discrete() {
        let info = test_adapter_info(
            "NVIDIA GeForce RTX 4090",
            wgpu::DeviceType::DiscreteGpu,
            wgpu::Backend::Vulkan,
        );
        assert_eq!(detect_gpu_tier(&info), GpuPerformanceTier::High);
    }

    #[test]
    fn test_detect_gpu_tier_integrated() {
        let info = test_adapter_info(
            "Intel UHD Graphics",
            wgpu::DeviceType::IntegratedGpu,
            wgpu::Backend::Vulkan,
        );
        assert_eq!(detect_gpu_tier(&info), GpuPerformanceTier::Standard);
    }

    #[test]
    fn test_detect_gpu_tier_unknown() {
        let info = test_adapter_info("Unknown GPU", wgpu::DeviceType::Other, wgpu::Backend::Noop);
        assert_eq!(detect_gpu_tier(&info), GpuPerformanceTier::Unknown);
    }

    #[test]
    fn test_no_gpu_result_has_reason() {
        let result = no_gpu_result("Test reason");
        assert!(!result.available);
        assert!(result.reason.is_some());
        assert!(result.reason.as_ref().unwrap().contains("Test reason"));
    }

    #[test]
    fn test_buffer_timeout_constants() {
        // Verify timeout constants are sensible using const assertions
        const _: () = assert!(GPU_BUFFER_MAP_TIMEOUT_MARGIN_SECS > 0);
        const _: () = assert!(GPU_BUFFER_MAP_TIMEOUT_SECS > 0);
        const _: () = assert!(GPU_INIT_TIMEOUT_SECS > 0);
        const _: () = assert!(GPU_BUFFER_MAP_TIMEOUT_SECS < GPU_QUEUE_TIMEOUT_MAX_SECS);
    }

    #[test]
    fn test_wait_for_buffer_maps_batch_empty() {
        // Test that empty receivers list returns Ok immediately
        // We need a mock device for this test, but we can't create one without GPU
        // This test documents the expected behaviour
        let receivers: Vec<std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>> =
            Vec::new();
        // The function should handle empty receivers gracefully
        // We can't actually call it without a device, but the behaviour is documented
        assert!(receivers.is_empty());
    }
}
