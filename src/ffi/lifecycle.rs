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

/// Open a process-owned lifecycle using the absolute path to the matching
/// installed Discovery executable. Returns zero on invalid input or failure.
///
/// # Safety
/// The path must be a valid NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn open_gpu_process_lifecycle(
    executable: *const std::ffi::c_char,
) -> u64 {
    std::panic::catch_unwind(|| {
        if executable.is_null() {
            return 0;
        }
        // SAFETY: caller supplies the valid NUL-terminated path described above.
        let Ok(path) = unsafe { std::ffi::CStr::from_ptr(executable) }.to_str() else {
            return 0;
        };
        let path = std::path::PathBuf::from(path);
        if !path.is_absolute() || !path.is_file() {
            return 0;
        }
        crate::analysis::gpu::admission::open_lifecycle_with_process(Some(path))
    })
    .unwrap_or(0)
}

/// Close admission synchronously, without waiting for outstanding permits.
/// New driver steps are refused immediately. Returns 1 for confirmed closure
/// (no registered driver step remains), 2 for pending closure (a step may
/// still enter or be executing the driver), or 0 for an unknown/consumed
/// lifecycle or panic. Only 1 confirms physical closure.
/// Call `teardown_gpu_lifecycle` afterwards to consume the entry and drain.
#[unsafe(no_mangle)]
pub extern "C" fn close_gpu_lifecycle(lifecycle_id: u64) -> u8 {
    std::panic::catch_unwind(|| {
        match crate::analysis::gpu::admission::close_lifecycle(lifecycle_id) {
            Ok(true) => 1,
            Ok(false) => 2,
            Err(_) => 0,
        }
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
