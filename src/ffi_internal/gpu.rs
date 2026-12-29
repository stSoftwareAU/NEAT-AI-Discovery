//! Rust-native counterparts of the capability probes exposed over FFI:
//! `check_gpu_available` (`src/ffi/gpu.rs`) and `get_library_version`
//! (`src/ffi/utilities.rs`) call into the `*_internal` functions here rather
//! than inlining the logic, so the probe verdicts are reachable from Rust
//! integration tests without crossing the C boundary.
//!
//! **Contract** — these two take no caller input, and both always answer in
//! JSON rather than with a Rust `Err`. An unusable GPU is a *verdict inside*
//! the payload, not a transport failure: a hard probe error is
//! `success: false`, while a GPU-less host is `success: true` with
//! `gpuAvailable: false` and a classified `error_kind` (Issue #1419). The
//! C-boundary concerns — `catch_unwind` panic containment and `CString`
//! conversion — stay one layer up in `src/ffi/`.

use anyhow::Result;

use crate::analysis;
use crate::analysis::gpu::GpuAvailabilityResult;
use crate::ffi_types::*;

/// Probes whether a compatible GPU is available.
///
/// Returns JSON output for easy integration with TypeScript/DenoJS.
pub fn check_gpu_available_internal() -> Result<String> {
    let output = match analysis::GpuAnalyzer::check_gpu_availability_admitted() {
        Ok(result) => build_check_gpu_output(result),
        Err(refusal) => refusal_check_gpu_output(refusal),
    };
    Ok(serde_json::to_string(&output)?)
}

/// Probes GPU availability under a GPU lifecycle (Issue #2588).
///
/// A torn-down or unknown `lifecycle_id` is refused with `success: false` and
/// `errorKind: "gpu_lifecycle_closed"` before any native GPU work starts.
pub fn check_gpu_available_in_lifecycle_internal(lifecycle_id: u64) -> Result<String> {
    match analysis::gpu::admission::resolve_lifecycle(lifecycle_id) {
        Ok(entry) => {
            if entry.process_executable().is_some() {
                return match crate::gpu_process::run(&entry, "probe", "") {
                    Ok(json) => Ok(json),
                    Err(error) => {
                        let (message, kind, retryable) = error_fields_from_anyhow(&error);
                        Ok(serde_json::to_string(&CheckGpuOutput {
                            success: false,
                            gpu_available: false,
                            reason: None,
                            error: Some(message),
                            error_kind: kind,
                            retryable,
                            device_type: None,
                            software_adapter: None,
                        })?)
                    }
                };
            }
            let _scope = analysis::gpu::admission::enter_lifecycle(Some(entry));
            check_gpu_available_internal()
        }
        Err(refusal) => Ok(serde_json::to_string(&refusal_check_gpu_output(refusal))?),
    }
}

/// Opens a GPU lifecycle and returns its id (never 0) (Issue #2588).
pub fn open_gpu_lifecycle_internal() -> u64 {
    analysis::gpu::admission::open_lifecycle()
}

/// Opens a GPU lifecycle that runs its work in a process of its own
/// (Issue #2588), and returns its id (never 0).
///
/// `executable` is the absolute path to the installed `neat_ai_discovery`
/// program of the same version. Any other path is refused here, before a
/// request depends on it.
pub fn open_gpu_process_lifecycle_internal(
    executable: &std::path::Path,
) -> Result<u64, DiscoveryError> {
    if !executable.is_absolute() || !executable.is_file() {
        return Err(DiscoveryError::InvalidInput {
            detail: format!(
                "the GPU worker must be the absolute path to the installed \
                 neat_ai_discovery program, and {} is not a file at one",
                executable.display()
            ),
        });
    }
    Ok(analysis::gpu::admission::open_lifecycle_with_process(Some(
        executable.to_path_buf(),
    )))
}

/// Tears down a GPU lifecycle (Issue #2588).
///
/// Refuses every later GPU initialisation for that lifecycle, then waits at
/// most `min(timeout_ms, 60000)` ms for admitted initialisations to finish.
/// An unknown or already torn-down id yields `success: false` with
/// `errorKind: "gpu_lifecycle_closed"`.
pub fn teardown_gpu_lifecycle_internal(lifecycle_id: u64, timeout_ms: u32) -> Result<String> {
    let output = match analysis::gpu::admission::teardown_lifecycle(lifecycle_id, timeout_ms) {
        Ok(report) => TeardownGpuLifecycleOutput {
            success: true,
            lifecycle_id: report.lifecycle_id,
            drained: Some(report.drained),
            in_flight_initialisations: Some(report.in_flight_initialisations),
            admitted_initialisations: Some(report.admitted_initialisations),
            driver_initialisations: Some(report.driver_initialisations),
            refused_admissions: Some(report.refused_admissions),
            error: None,
            error_kind: None,
            retryable: None,
        },
        Err(refusal) => {
            let typed = refusal.into_discovery_error();
            let kind = typed.error_kind();
            TeardownGpuLifecycleOutput {
                success: false,
                lifecycle_id,
                drained: None,
                in_flight_initialisations: None,
                admitted_initialisations: None,
                driver_initialisations: None,
                refused_admissions: None,
                error: Some(typed.to_string()),
                error_kind: Some(kind),
                retryable: Some(false),
            }
        }
    };
    Ok(serde_json::to_string(&output)?)
}

/// Build the capability verdict for a refused GPU admission (Issue #2588).
fn refusal_check_gpu_output(
    refusal: analysis::gpu::admission::GpuAdmissionRefusal,
) -> CheckGpuOutput {
    use analysis::gpu::admission::GpuAdmissionRefusal;
    if matches!(refusal, GpuAdmissionRefusal::GpuOff) {
        // Operator choice: a permanent skip, not a probe failure.
        return CheckGpuOutput {
            success: true,
            gpu_available: false,
            reason: Some(refusal.to_string()),
            error: None,
            error_kind: Some(DiscoveryErrorKind::GpuPermanent),
            retryable: Some(false),
            device_type: None,
            software_adapter: None,
        };
    }
    let typed = refusal.into_discovery_error();
    CheckGpuOutput {
        success: false,
        gpu_available: false,
        reason: None,
        error: Some(typed.to_string()),
        error_kind: Some(typed.error_kind()),
        retryable: Some(false),
        device_type: None,
        software_adapter: None,
    }
}

/// Build the FFI capability verdict from a GPU availability probe result.
///
/// Issue #1419: a GPU-less host must receive a *distinct, structured*
/// verdict it can branch on **before** starting a discovery pass. The crate
/// hard-requires a GPU for synapse/neuron analysis, so without this verdict a
/// GPU-less host runs every pass to a guaranteed `0 candidates` result that is
/// indistinguishable from genuine search exhaustion.
///
/// The mapping covers three cases:
/// - **Hard error** (`is_error`, e.g. macOS where Metal should always work):
///   `success = false` with a `GpuUnavailable` error and `gpu_permanent` kind.
/// - **GPU-less host** (probe succeeded, no usable GPU — common on headless
///   Linux): `success = true`, `gpuAvailable = false`, with the unavailability
///   reason *classified* into a structured `error_kind`/`retryable` pair so the
///   caller can tell a permanent "discovery-unsupported-on-host" skip from a
///   transient error worth retrying.
/// - **GPU available**: `success = true`, `gpuAvailable = true`, no error
///   classification, and the detected `device_type`/`software_adapter`
///   classification so callers can flag a software (CPU) rasteriser
///   (Issue #2318).
pub(crate) fn build_check_gpu_output(result: GpuAvailabilityResult) -> CheckGpuOutput {
    if result.is_error {
        // On macOS, missing GPU is an error (Metal should always work).
        let typed = DiscoveryError::GpuUnavailable {
            reason: "GPU required but not available".to_string(),
        };
        let kind = typed.error_kind();
        CheckGpuOutput {
            success: false,
            gpu_available: false,
            reason: result.reason,
            error: Some(typed.to_string()),
            error_kind: Some(kind),
            retryable: Some(kind.is_retryable()),
            device_type: None,
            software_adapter: None,
        }
    } else if !result.available {
        // GPU-less host (common on headless Linux servers). The probe itself
        // succeeded, but discovery is unsupported here. Classify the reason so
        // the caller can branch on a permanent skip vs a transient retry
        // instead of running a guaranteed 0-candidate pass (Issue #1419).
        let kind = classify_gpu_unavailable_reason(result.reason.as_deref());
        CheckGpuOutput {
            success: true,
            gpu_available: false,
            reason: result.reason,
            error: None,
            error_kind: Some(kind),
            retryable: Some(kind.is_retryable()),
            device_type: None,
            software_adapter: None,
        }
    } else {
        let (error_kind, retryable) = no_error_fields();
        CheckGpuOutput {
            success: true,
            gpu_available: true,
            reason: result.reason,
            error: None,
            error_kind,
            retryable,
            device_type: result.device_type,
            software_adapter: result
                .device_type
                .map(analysis::shared::GpuDeviceType::is_software),
        }
    }
}

/// Classify *why* a GPU is unavailable into a structured [`DiscoveryErrorKind`].
///
/// Defaults to [`DiscoveryErrorKind::GpuPermanent`] when the reason does not
/// match a more specific transient (device lost) or memory pattern — a host
/// with no usable GPU is unsupported, not worth retrying.
fn classify_gpu_unavailable_reason(reason: Option<&str>) -> DiscoveryErrorKind {
    match reason {
        Some(text) => match classify_error(text) {
            DiscoveryErrorKind::Unknown => DiscoveryErrorKind::GpuPermanent,
            kind => kind,
        },
        None => DiscoveryErrorKind::GpuPermanent,
    }
}

/// Returns the library version string as JSON.
///
/// Returns JSON output for easy integration with TypeScript/DenoJS.
pub fn get_library_version_internal() -> Result<String> {
    let (error_kind, retryable) = no_error_fields();
    let output = GetVersionOutput {
        success: true,
        version: crate::LIB_VERSION.to_string(),
        schema_version: SCHEMA_VERSION.to_string(),
        error: None,
        error_kind,
        retryable,
    };
    Ok(serde_json::to_string(&output)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A GPU-less host (graceful disable, no hard error) must yield a distinct
    /// structured verdict — `gpuAvailable = false` with a non-retryable
    /// `gpu_permanent` classification — never a silent "available" answer that
    /// would let the caller run a guaranteed 0-candidate pass (Issue #1419).
    #[test]
    fn gpu_less_host_yields_distinct_permanent_verdict() {
        let result = GpuAvailabilityResult {
            available: false,
            reason: Some("No GPU adapter found. Discovery disabled on this machine.".to_string()),
            is_error: false,
            device_type: None,
        };

        let output = build_check_gpu_output(result);

        assert!(
            output.success,
            "probe itself succeeded — only the GPU is missing"
        );
        assert!(!output.gpu_available, "no usable GPU on this host");
        assert_eq!(
            output.error_kind,
            Some(DiscoveryErrorKind::GpuPermanent),
            "a GPU-less host is a permanent, non-retryable verdict"
        );
        assert_eq!(output.retryable, Some(false));
        assert!(
            output.reason.is_some(),
            "the verdict must carry a human-readable reason"
        );
    }

    /// A transient GPU failure (device lost / creation failure) must classify
    /// as retryable so the caller retries rather than skipping the host.
    #[test]
    fn transient_gpu_failure_is_retryable() {
        let result = GpuAvailabilityResult {
            available: false,
            reason: Some("GPU device creation failed: device was lost".to_string()),
            is_error: false,
            device_type: None,
        };

        let output = build_check_gpu_output(result);

        assert!(!output.gpu_available);
        assert_eq!(output.error_kind, Some(DiscoveryErrorKind::GpuTransient));
        assert_eq!(output.retryable, Some(true));
    }

    /// A hard error (e.g. macOS where Metal should always work) keeps the
    /// `success = false` error verdict with a permanent classification.
    #[test]
    fn hard_error_reports_unsuccessful_permanent_verdict() {
        let result = GpuAvailabilityResult {
            available: false,
            reason: Some("Metal should always be available".to_string()),
            is_error: true,
            device_type: None,
        };

        let output = build_check_gpu_output(result);

        assert!(!output.success);
        assert!(!output.gpu_available);
        assert_eq!(output.error_kind, Some(DiscoveryErrorKind::GpuPermanent));
        assert_eq!(output.retryable, Some(false));
        assert!(
            output.error.is_some(),
            "hard error must carry an error message"
        );
    }

    /// When a usable GPU is present, the verdict is a clean success with no
    /// error classification.
    #[test]
    fn available_gpu_yields_clean_success() {
        let result = GpuAvailabilityResult {
            available: true,
            reason: None,
            is_error: false,
            device_type: Some(analysis::shared::GpuDeviceType::Discrete),
        };

        let output = build_check_gpu_output(result);

        assert!(output.success);
        assert!(output.gpu_available);
        assert!(output.error_kind.is_none());
        assert!(output.retryable.is_none());
        assert!(output.error.is_none());
        assert_eq!(output.software_adapter, Some(false));
    }

    /// A missing reason still produces a permanent (non-retryable) verdict so
    /// the caller never treats an unexplained no-GPU host as retryable.
    #[test]
    fn missing_reason_defaults_to_permanent() {
        let result = GpuAvailabilityResult {
            available: false,
            reason: None,
            is_error: false,
            device_type: None,
        };

        let output = build_check_gpu_output(result);

        assert_eq!(output.error_kind, Some(DiscoveryErrorKind::GpuPermanent));
        assert_eq!(output.retryable, Some(false));
    }

    /// A software (CPU) adapter classification must survive into the FFI
    /// verdict as `deviceType: "software"` / `softwareAdapter: true`, and a
    /// real GPU classifies as `softwareAdapter: false` (Issue #2318).
    #[test]
    fn software_adapter_verdict_is_classified() {
        let software_result = GpuAvailabilityResult {
            available: true,
            reason: None,
            is_error: false,
            device_type: Some(analysis::shared::GpuDeviceType::Software),
        };

        let output = build_check_gpu_output(software_result);

        assert_eq!(output.software_adapter, Some(true));
        assert_eq!(
            output.device_type,
            Some(analysis::shared::GpuDeviceType::Software)
        );
        let value = serde_json::to_value(&output).unwrap();
        assert_eq!(value["softwareAdapter"], serde_json::json!(true));
        assert_eq!(value["deviceType"], serde_json::json!("software"));

        let discrete_result = GpuAvailabilityResult {
            available: true,
            reason: None,
            is_error: false,
            device_type: Some(analysis::shared::GpuDeviceType::Discrete),
        };

        let discrete_output = build_check_gpu_output(discrete_result);
        assert_eq!(discrete_output.software_adapter, Some(false));
    }
}
