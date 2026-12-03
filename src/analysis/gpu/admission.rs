//! Native GPU admission gate (Issue #2588).
//!
//! Every path that creates a wgpu instance, adapter or device must hold a
//! [`GpuInitPermit`] from [`admit`]. A permit is refused when
//! `NEAT_AI_DISCOVERY_GPU` is `off` (or unrecognised), or when the caller's GPU
//! lifecycle has been torn down. A driver abort cannot be caught, so the only
//! safe option is to never start initialisation after teardown begins.
//!
//! The teardown flag and the in-flight counter share one mutex. New permits
//! are refused after closure.
//!
//! A permit is only a reservation. Each driver step runs inside
//! [`GpuInitPermit::run_driver_step`], which registers the entire operation
//! under the same short mutex as closure. New registrations are refused
//! after closure is requested. Closure is confirmed only when no registered
//! step remains active. An in-process driver operation cannot be aborted.
//!
//! Contract: a host opens one lifecycle per worker, passes it as
//! `gpuLifecycleId` to `analyze_parallel`, and tears it down before
//! terminating the worker. Callers that never open a lifecycle are unscoped
//! and keep the legacy behaviour.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use crate::config::GpuMode;
use crate::ffi_types::DiscoveryError;

/// Upper bound on how long teardown waits for admitted initialisations.
pub const MAX_GPU_TEARDOWN_WAIT_MS: u32 = 60_000;

/// Why a GPU admission was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuAdmissionRefusal {
    /// `NEAT_AI_DISCOVERY_GPU=off`.
    GpuOff,
    /// `NEAT_AI_DISCOVERY_GPU` holds an unrecognised value (fail closed).
    InvalidMode {
        /// The offending value.
        value: String,
    },
    /// The lifecycle was torn down, or never existed.
    LifecycleClosed {
        /// The lifecycle id that was refused.
        lifecycle_id: u64,
    },
}

impl fmt::Display for GpuAdmissionRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GpuOff => write!(f, "GPU disabled by NEAT_AI_DISCOVERY_GPU=off"),
            Self::InvalidMode { value } => write!(
                f,
                "unrecognised NEAT_AI_DISCOVERY_GPU value \"{value}\" (expected auto, on or off) — GPU refused (fail closed)"
            ),
            Self::LifecycleClosed { lifecycle_id } => write!(
                f,
                "GPU lifecycle {lifecycle_id} is torn down or unknown — GPU initialisation refused"
            ),
        }
    }
}

impl std::error::Error for GpuAdmissionRefusal {}

impl GpuAdmissionRefusal {
    /// Convert into the typed domain error used at the FFI boundary.
    pub fn into_discovery_error(self) -> DiscoveryError {
        let reason = self.to_string();
        match self {
            Self::GpuOff => DiscoveryError::GpuUnavailable { reason },
            Self::InvalidMode { .. } => DiscoveryError::InvalidInput { detail: reason },
            Self::LifecycleClosed { lifecycle_id } => {
                DiscoveryError::GpuLifecycleClosed { lifecycle_id }
            }
        }
    }
}

/// A native driver step that must be admitted by
/// [`GpuInitPermit::run_driver_step`] immediately before it runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriverStage {
    /// `wgpu::Instance::new`.
    Instance,
    /// `Instance::request_adapter`.
    Adapter,
    /// `Adapter::request_device`.
    Device,
}

impl DriverStage {
    /// Stable name used in logs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Instance => "instance",
            Self::Adapter => "adapter",
            Self::Device => "device",
        }
    }
}

#[derive(Debug, Default)]
struct LifecycleState {
    torn_down: bool,
    in_flight: usize,
    admitted: u64,
    driver_initialisations: u64,
    active_driver_steps: usize,
    refused: u64,
}

#[cfg(test)]
type ParkGate = Mutex<
    Option<(
        crossbeam_channel::Sender<()>,
        crossbeam_channel::Receiver<()>,
    )>,
>;

/// One host-owned GPU lifecycle (typically one per worker).
pub struct LifecycleEntry {
    id: u64,
    process_executable: Option<std::path::PathBuf>,
    state: Mutex<LifecycleState>,
    // Analysis state is independent of the short admission/closure lock.
    pub(crate) target_tracker:
        Mutex<Option<crate::analysis::target_failure_tracker::TargetFailureTracker>>,
    drained: Condvar,
    #[cfg(test)]
    park: ParkGate,
    #[cfg(test)]
    fake_gpu: std::sync::atomic::AtomicBool,
    #[cfg(test)]
    after_queue: ParkGate,
    #[cfg(test)]
    before_driver_start: ParkGate,
    #[cfg(test)]
    bypass_availability_cache: std::sync::atomic::AtomicBool,
}

impl fmt::Debug for LifecycleEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LifecycleEntry")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

impl LifecycleEntry {
    fn new(id: u64, process_executable: Option<std::path::PathBuf>) -> Self {
        Self {
            id,
            process_executable,
            state: Mutex::new(LifecycleState::default()),
            target_tracker: Mutex::new(None),
            drained: Condvar::new(),
            #[cfg(test)]
            park: Mutex::new(None),
            #[cfg(test)]
            fake_gpu: std::sync::atomic::AtomicBool::new(false),
            #[cfg(test)]
            after_queue: Mutex::new(None),
            #[cfg(test)]
            before_driver_start: Mutex::new(None),
            #[cfg(test)]
            bypass_availability_cache: std::sync::atomic::AtomicBool::new(false),
        }
    }

    fn lock(&self) -> MutexGuard<'_, LifecycleState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Executable for a process-owned lifecycle; legacy callers have none.
    pub(crate) fn process_executable(&self) -> Option<&std::path::Path> {
        self.process_executable.as_deref()
    }

    /// Register a child before authorising it to dispatch GPU work.
    pub(crate) fn register_process<T>(
        &self,
        register: impl FnOnce() -> T,
    ) -> Result<T, GpuAdmissionRefusal> {
        let state = self.lock();
        if state.torn_down {
            return Err(GpuAdmissionRefusal::LifecycleClosed {
                lifecycle_id: self.id,
            });
        }
        Ok(register())
    }

    /// The lifecycle id.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Admissions granted so far (test accessor).
    #[cfg(test)]
    pub(crate) fn admitted_initialisations(&self) -> u64 {
        self.lock().admitted
    }

    /// Native driver steps actually started under this lifecycle. Test accessor.
    #[cfg(test)]
    pub(crate) fn driver_initialisations(&self) -> u64 {
        self.lock().driver_initialisations
    }

    /// Admissions refused after teardown (test accessor).
    #[cfg(test)]
    pub(crate) fn refused_admissions(&self) -> u64 {
        self.lock().refused
    }

    /// Permits currently held (test accessor).
    #[cfg(test)]
    pub(crate) fn in_flight_initialisations(&self) -> usize {
        self.lock().in_flight
    }

    /// Park the next admission on this entry until released (tests only).
    ///
    /// Returns `(parked_signal, release)`.
    #[cfg(test)]
    pub(crate) fn park_next_admission(
        &self,
    ) -> (
        crossbeam_channel::Receiver<()>,
        crossbeam_channel::Sender<()>,
    ) {
        let (parked_tx, parked_rx) = crossbeam_channel::bounded(1);
        let (release_tx, release_rx) = crossbeam_channel::bounded(1);
        *self.park.lock().unwrap_or_else(PoisonError::into_inner) = Some((parked_tx, release_rx));
        (parked_rx, release_tx)
    }

    /// Substitute only the external GPU boundary for this lifecycle and park
    /// after the real queue constructor returns, before analysis dispatch.
    #[cfg(test)]
    pub(crate) fn park_after_queue_with_fake_gpu(
        &self,
    ) -> (
        crossbeam_channel::Receiver<()>,
        crossbeam_channel::Sender<()>,
    ) {
        self.fake_gpu.store(true, Ordering::Release);
        let (parked_tx, parked_rx) = crossbeam_channel::bounded(1);
        let (release_tx, release_rx) = crossbeam_channel::bounded(1);
        *self
            .after_queue
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some((parked_tx, release_rx));
        (parked_rx, release_tx)
    }

    /// Park the next native driver start of this lifecycle (after its permit
    /// is granted, before the closure check) until released (tests only), and
    /// make the availability probe bypass the process-wide cache so the real
    /// driver-start path is reached whatever other tests have cached.
    #[cfg(test)]
    pub(crate) fn park_next_driver_start_uncached(
        &self,
    ) -> (
        crossbeam_channel::Receiver<()>,
        crossbeam_channel::Sender<()>,
    ) {
        self.bypass_availability_cache
            .store(true, Ordering::Release);
        let (parked_tx, parked_rx) = crossbeam_channel::bounded(1);
        let (release_tx, release_rx) = crossbeam_channel::bounded(1);
        *self
            .before_driver_start
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some((parked_tx, release_rx));
        (parked_rx, release_tx)
    }

    #[cfg(test)]
    fn honour_before_driver_start_gate(&self) {
        let gate = self
            .before_driver_start
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some((parked, release)) = gate {
            let _ = parked.send(());
            release
                .recv_timeout(Duration::from_secs(30))
                .expect("test must release the parked driver start");
        }
    }

    #[cfg(test)]
    pub(crate) fn honour_after_queue_gate(&self) {
        let gate = self
            .after_queue
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some((parked, release)) = gate {
            parked.send(()).expect("test is waiting for queue creation");
            release
                .recv_timeout(Duration::from_secs(30))
                .expect("test must release analysis dispatch");
        }
    }

    #[cfg(test)]
    fn honour_park_gate(&self) {
        let gate = self
            .park
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some((parked, release)) = gate {
            let _ = parked.send(());
            let _ = release.recv();
        }
    }
}

static REGISTRY: OnceLock<Mutex<HashMap<u64, Arc<LifecycleEntry>>>> = OnceLock::new();
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn registry() -> MutexGuard<'static, HashMap<u64, Arc<LifecycleEntry>>> {
    REGISTRY
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

/// Register a new lifecycle and return its id (never 0, never reused).
pub fn open_lifecycle() -> u64 {
    open_lifecycle_with_process(None)
}

/// Open a lifecycle that exclusively dispatches GPU work to an owned process.
pub(crate) fn open_lifecycle_with_process(executable: Option<std::path::PathBuf>) -> u64 {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    registry().insert(id, Arc::new(LifecycleEntry::new(id, executable)));
    id
}

/// Look up an open lifecycle; unknown or torn-down ids are refused.
pub fn resolve_lifecycle(id: u64) -> Result<Arc<LifecycleEntry>, GpuAdmissionRefusal> {
    let entries = registry();
    let entry = entries
        .get(&id)
        .ok_or(GpuAdmissionRefusal::LifecycleClosed { lifecycle_id: id })?;
    if entry.lock().torn_down {
        return Err(GpuAdmissionRefusal::LifecycleClosed { lifecycle_id: id });
    }
    Ok(Arc::clone(entry))
}

/// Request closure without waiting for outstanding native work.
/// Returns true only if no driver step is active, confirming closure.
/// False means closure is pending, although new steps are refused.
/// The entry remains available for the subsequent bounded drain.
pub fn close_lifecycle(id: u64) -> Result<bool, GpuAdmissionRefusal> {
    let entries = registry();
    let entry = entries
        .get(&id)
        .ok_or(GpuAdmissionRefusal::LifecycleClosed { lifecycle_id: id })?;
    let mut state = entry.lock();
    state.torn_down = true;
    let confirmed = state.active_driver_steps == 0 && state.in_flight == 0;
    drop(state);
    if entry.process_executable().is_some() {
        crate::gpu_process::stop_lifecycle(id);
        Ok(confirmed)
    } else {
        Ok(entry.lock().active_driver_steps == 0)
    }
}

/// Outcome of [`teardown_lifecycle`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TeardownReport {
    /// The lifecycle that was torn down.
    pub lifecycle_id: u64,
    /// Whether every admitted initialisation finished within the wait.
    pub drained: bool,
    /// Initialisations still running when teardown returned.
    pub in_flight_initialisations: usize,
    /// Admissions granted over the lifecycle's life.
    pub admitted_initialisations: u64,
    /// Native driver steps (instance, adapter, device) started over the lifecycle's life.
    pub driver_initialisations: u64,
    /// Admissions refused after teardown began.
    pub refused_admissions: u64,
}

/// Tear a lifecycle down: refuse every later admission, then wait (bounded by
/// `min(timeout_ms, MAX_GPU_TEARDOWN_WAIT_MS)`) for admitted ones to finish.
pub fn teardown_lifecycle(id: u64, timeout_ms: u32) -> Result<TeardownReport, GpuAdmissionRefusal> {
    let entry = {
        let mut entries = registry();
        let entry = entries
            .remove(&id)
            .ok_or(GpuAdmissionRefusal::LifecycleClosed { lifecycle_id: id })?;
        entry.lock().torn_down = true;
        entry
    };

    if entry.process_executable().is_some() {
        crate::gpu_process::stop_lifecycle(id);
    }

    let wait = Duration::from_millis(u64::from(timeout_ms.min(MAX_GPU_TEARDOWN_WAIT_MS)));
    let deadline = Instant::now() + wait;

    // Closure is already visible to every holder of the lifecycle entry.
    let mut state = entry.lock();
    while state.in_flight > 0 {
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        state = entry
            .drained
            .wait_timeout(state, deadline - now)
            .unwrap_or_else(PoisonError::into_inner)
            .0;
    }

    let report = TeardownReport {
        lifecycle_id: id,
        drained: state.in_flight == 0,
        in_flight_initialisations: state.in_flight,
        admitted_initialisations: state.admitted,
        driver_initialisations: state.driver_initialisations,
        refused_admissions: state.refused,
    };
    drop(state);

    if report.drained {
        tracing::info!(
            lifecycle_id = report.lifecycle_id,
            admitted = report.admitted_initialisations,
            driver_initialisations = report.driver_initialisations,
            refused = report.refused_admissions,
            "GPU lifecycle torn down (Issue #2588)"
        );
    } else {
        tracing::warn!(
            lifecycle_id = report.lifecycle_id,
            in_flight = report.in_flight_initialisations,
            admitted = report.admitted_initialisations,
            driver_initialisations = report.driver_initialisations,
            refused = report.refused_admissions,
            "GPU lifecycle torn down with initialisations still in flight (Issue #2588)"
        );
    }
    Ok(report)
}

/// Compute-once cache for a driver-derived answer that never caches a
/// lifecycle refusal.
///
/// A probe whose driver start was refused after admission reports "no GPU", but
/// that says nothing about the machine, so it is returned as an error and the
/// process-wide `cell` stays empty for the next, unrefused caller. Concurrent
/// callers are serialised by `serial`, as `OnceLock::get_or_init` would.
pub(crate) fn cache_unless_refused<T: Clone>(
    cell: &OnceLock<T>,
    serial: &Mutex<()>,
    permit: GpuInitPermit,
    compute: impl FnOnce(GpuInitPermit) -> T,
) -> Result<T, GpuAdmissionRefusal> {
    let _serial = serial.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(cached) = cell.get() {
        return Ok(cached.clone());
    }
    let slot = permit.refusal_slot();
    let value = compute(permit);
    if let Some(refusal) = slot.take() {
        return Err(refusal);
    }
    Ok(cell.get_or_init(|| value).clone())
}

thread_local! {
    static CURRENT: RefCell<Option<Arc<LifecycleEntry>>> = const { RefCell::new(None) };
}

/// The lifecycle bound to the current thread, if any.
pub fn current_lifecycle() -> Option<Arc<LifecycleEntry>> {
    CURRENT.with(|c| c.borrow().clone())
}

/// A test-only, per-lifecycle substitute for the external GPU driver.
#[cfg(test)]
pub(crate) fn uses_fake_gpu() -> bool {
    current_lifecycle().is_some_and(|entry| entry.fake_gpu.load(Ordering::Acquire))
}

/// Test-only: the current lifecycle asks the availability probe to bypass the
/// process-wide cache.
#[cfg(test)]
pub(crate) fn bypasses_availability_cache() -> bool {
    current_lifecycle().is_some_and(|entry| entry.bypass_availability_cache.load(Ordering::Acquire))
}

/// Restores the previous thread-scoped lifecycle on drop.
#[must_use = "the scope ends when the guard is dropped"]
pub struct LifecycleScopeGuard {
    previous: Option<Arc<LifecycleEntry>>,
}

/// Bind `entry` to the current thread until the guard drops.
pub fn enter_lifecycle(entry: Option<Arc<LifecycleEntry>>) -> LifecycleScopeGuard {
    let previous = CURRENT.with(|c| c.replace(entry));
    LifecycleScopeGuard { previous }
}

impl Drop for LifecycleScopeGuard {
    fn drop(&mut self) {
        let previous = self.previous.take();
        CURRENT.with(|c| *c.borrow_mut() = previous);
    }
}

/// Where a refusal raised at a driver start is recorded for the permit's
/// owner, so a caller that only sees "no GPU" can still tell a lifecycle
/// refusal from a real failure and decline to cache it.
#[derive(Debug, Clone, Default)]
pub struct RefusalSlot(Arc<Mutex<Option<GpuAdmissionRefusal>>>);

impl RefusalSlot {
    fn record(&self, refusal: GpuAdmissionRefusal) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = Some(refusal);
    }

    /// Take the recorded refusal, if any.
    pub fn take(&self) -> Option<GpuAdmissionRefusal> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).take()
    }
}

/// Proof of admission; hold it until native initialisation has finished.
///
/// It reserves the right to *attempt* initialisation. Each native driver step
/// must still call [`Self::run_driver_step`] immediately before it runs.
#[derive(Debug)]
pub struct GpuInitPermit {
    lifecycle: Option<Arc<LifecycleEntry>>,
    refusal: RefusalSlot,
}

impl GpuInitPermit {
    /// Handle to the refusal recorded by [`Self::run_driver_step`]; clone it
    /// before the permit moves into a probe thread.
    pub fn refusal_slot(&self) -> RefusalSlot {
        self.refusal.clone()
    }

    /// Register and execute an entire driver step (Issue #2588).
    ///
    /// The guard covers dispatch and the foreign operation, even on unwind.
    /// Closure never waits on this operation and never reports confirmed
    /// closure while the guard exists.
    pub(crate) fn run_driver_step<T>(
        &self,
        stage: DriverStage,
        operation: impl FnOnce() -> T,
    ) -> Result<T, GpuAdmissionRefusal> {
        let Some(entry) = &self.lifecycle else {
            return Ok(operation());
        };
        #[cfg(test)]
        entry.honour_before_driver_start_gate();

        let mut state = entry.lock();
        if state.torn_down {
            state.refused += 1;
            let lifecycle_id = entry.id;
            drop(state);
            tracing::warn!(
                lifecycle_id,
                stage = stage.as_str(),
                "GPU driver start refused: lifecycle closed after admission (Issue #2588)"
            );
            let refusal = GpuAdmissionRefusal::LifecycleClosed { lifecycle_id };
            self.refusal.record(refusal.clone());
            return Err(refusal);
        }
        state.driver_initialisations += 1;
        state.active_driver_steps += 1;
        drop(state);

        let _active = ActiveDriverStep(entry);
        Ok(operation())
    }
}

/// Covers the whole operation, including scheduling before the driver call.
struct ActiveDriverStep<'a>(&'a LifecycleEntry);

impl Drop for ActiveDriverStep<'_> {
    fn drop(&mut self) {
        let mut state = self.0.lock();
        state.active_driver_steps -= 1;
        self.0.drained.notify_all();
    }
}

impl Drop for GpuInitPermit {
    fn drop(&mut self) {
        if let Some(entry) = &self.lifecycle {
            let mut state = entry.lock();
            state.in_flight = state.in_flight.saturating_sub(1);
            entry.drained.notify_all();
        }
    }
}

/// Request admission for native GPU initialisation at `site`, judged against
/// the current thread's lifecycle and the `NEAT_AI_DISCOVERY_GPU` mode.
pub fn admit(site: &'static str) -> Result<GpuInitPermit, GpuAdmissionRefusal> {
    admit_with(crate::config::gpu_mode(), current_lifecycle(), site)
}

pub(crate) fn admit_with(
    mode: &GpuMode,
    lifecycle: Option<Arc<LifecycleEntry>>,
    site: &'static str,
) -> Result<GpuInitPermit, GpuAdmissionRefusal> {
    match mode {
        GpuMode::Off => {
            tracing::debug!(site, "GPU admission refused: NEAT_AI_DISCOVERY_GPU=off");
            return Err(GpuAdmissionRefusal::GpuOff);
        }
        GpuMode::Invalid(value) => {
            tracing::warn!(site, value = %value, "GPU admission refused: invalid NEAT_AI_DISCOVERY_GPU");
            return Err(GpuAdmissionRefusal::InvalidMode {
                value: value.clone(),
            });
        }
        GpuMode::Auto | GpuMode::On => {}
    }

    let Some(entry) = lifecycle else {
        return Ok(GpuInitPermit {
            lifecycle: None,
            refusal: RefusalSlot::default(),
        });
    };

    #[cfg(test)]
    entry.honour_park_gate();

    let mut state = entry.lock();
    if state.torn_down {
        state.refused += 1;
        let lifecycle_id = entry.id;
        drop(state);
        tracing::warn!(
            lifecycle_id,
            site,
            "GPU admission refused: lifecycle torn down (Issue #2588)"
        );
        return Err(GpuAdmissionRefusal::LifecycleClosed { lifecycle_id });
    }
    state.in_flight += 1;
    state.admitted += 1;
    drop(state);
    Ok(GpuInitPermit {
        lifecycle: Some(entry),
        refusal: RefusalSlot::default(),
    })
}

#[cfg(test)]
#[path = "admission_tests.rs"]
mod admission_tests;
