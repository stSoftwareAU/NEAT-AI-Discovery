//! GPU lifecycle FFI entry points (Issue #2588).
//!
//! Contract: open one lifecycle per worker with `open_gpu_lifecycle`, pass the
//! id as `gpuLifecycleId` in the `analyze_parallel` input, and call
//! `teardown_gpu_lifecycle` before terminating the worker. Teardown refuses
//! every later GPU initialisation for that lifecycle only, and waits at most
//! `min(timeoutMs, 60000)` ms for already admitted initialisations to finish.

use super::helpers::{ffi_error_literal, panic_to_ffi_json, to_ffi_json};
use crate::ffi_types::*;
use crate::log_version_once;

/// Opens a GPU lifecycle and returns its id (never 0; 0 means failure).
///
/// Pass the id as `gpuLifecycleId` to `analyze_parallel`, and call
/// `teardown_gpu_lifecycle` before terminating the worker.
#[unsafe(no_mangle)]
pub extern "C" fn open_gpu_lifecycle() -> u64 {
    std::panic::catch_unwind(|| {
        log_version_once();
        crate::open_gpu_lifecycle_internal()
    })
    .unwrap_or(0)
}

/// Close admission synchronously, without waiting for outstanding permits.
/// Once it returns, no driver step (instance, adapter, device) begins for the
/// lifecycle, even under a permit granted before closure.
/// Returns 1 on success or 0 for an unknown/consumed lifecycle or panic.
/// Call `teardown_gpu_lifecycle` afterwards to consume the entry and drain.
#[unsafe(no_mangle)]
pub extern "C" fn close_gpu_lifecycle(lifecycle_id: u64) -> u8 {
    std::panic::catch_unwind(|| {
        u8::from(crate::analysis::gpu::admission::close_lifecycle(lifecycle_id).is_ok())
    })
    .unwrap_or(0)
}

/// Tears down a GPU lifecycle and returns a JSON report.
///
/// New permits for this lifecycle are refused, and teardown waits at most
/// `min(timeout_ms, 60000)` ms for admitted permits to be released.
/// The result must be freed with `free_discovery_result`.
#[unsafe(no_mangle)]
pub extern "C" fn teardown_gpu_lifecycle(
    lifecycle_id: u64,
    timeout_ms: u32,
) -> *mut std::ffi::c_char {
    use std::ffi::CString;
    use std::panic;

    panic::catch_unwind(panic::AssertUnwindSafe(|| {
        log_version_once();

        let json_result = match crate::teardown_gpu_lifecycle_internal(lifecycle_id, timeout_ms) {
            Ok(json) => json,
            Err(e) => {
                let (err_msg, error_kind, retryable) = error_fields_from_anyhow(&e);
                let output = TeardownGpuLifecycleOutput {
                    success: false,
                    lifecycle_id,
                    drained: None,
                    in_flight_initialisations: None,
                    admitted_initialisations: None,
                    driver_initialisations: None,
                    refused_admissions: None,
                    error: Some(err_msg),
                    error_kind,
                    retryable,
                };
                return to_ffi_json(&output);
            }
        };

        match CString::new(json_result) {
            Ok(c_string) => c_string.into_raw(),
            Err(_) => {
                ffi_error_literal(r#"{"success":false,"error":"Failed to create output string"}"#)
            }
        }
    }))
    .unwrap_or_else(panic_to_ffi_json)
}

/// Probes GPU availability under a lifecycle.
///
/// A torn-down or unknown lifecycle is refused before any native GPU work
/// starts. The result must be freed with `free_discovery_result`.
#[unsafe(no_mangle)]
pub extern "C" fn check_gpu_available_in_lifecycle(lifecycle_id: u64) -> *mut std::ffi::c_char {
    use std::ffi::CString;
    use std::panic;

    panic::catch_unwind(panic::AssertUnwindSafe(|| {
        log_version_once();

        let json_result = match crate::check_gpu_available_in_lifecycle_internal(lifecycle_id) {
            Ok(json) => json,
            Err(e) => {
                let (err_msg, error_kind, retryable) = error_fields_from_anyhow(&e);
                let output = CheckGpuOutput {
                    success: false,
                    gpu_available: false,
                    reason: None,
                    error: Some(err_msg),
                    error_kind,
                    retryable,
                    device_type: None,
                    software_adapter: None,
                };
                return to_ffi_json(&output);
            }
        };

        match CString::new(json_result) {
            Ok(c_string) => c_string.into_raw(),
            Err(_) => ffi_error_literal(
                r#"{"success":false,"gpuAvailable":false,"error":"Failed to create output string"}"#,
            ),
        }
    }))
    .unwrap_or_else(panic_to_ffi_json)
}

#[cfg(test)]
#[path = "lifecycle_tests.rs"]
mod lifecycle_tests;
