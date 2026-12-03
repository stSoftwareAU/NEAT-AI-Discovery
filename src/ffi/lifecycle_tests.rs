//! FFI-boundary regression tests for GPU lifecycles (Issue #2588).

use super::*;
use crate::analysis::gpu::admission::resolve_lifecycle;
use std::ffi::{CStr, CString};

fn take_json(ptr: *mut std::ffi::c_char) -> serde_json::Value {
    assert!(!ptr.is_null());
    // SAFETY: the pointer came from an FFI function in this crate and is
    // freed exactly once below.
    let text = unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned();
    // SAFETY: same pointer, freed exactly once.
    unsafe { crate::ffi::free_discovery_result(ptr) };
    serde_json::from_str(&text).expect("FFI output is JSON")
}

fn input_for(id: u64) -> CString {
    // The parquet path need not exist: GPU admission precedes parquet I/O.
    let json = serde_json::json!({
        "parquetFile": "/nonexistent/issue_2588.parquet",
        "creature": {
            "neurons": [{"uuid": "output-0", "type": "output", "squash": "IDENTITY", "bias": 0.0}],
            "synapses": [{"from_uuid": "input-0", "to_uuid": "output-0", "weight": 0.4}],
            "input": 1,
            "output": 1
        },
        "focusNeurons": ["output-0"],
        "gpuLifecycleId": id
    });
    CString::new(json.to_string()).unwrap()
}

fn run_analyze(id: u64) -> serde_json::Value {
    let input = input_for(id);
    // SAFETY: `input` is a valid NUL-terminated string for the call.
    take_json(unsafe { crate::ffi::analyze_parallel(input.as_ptr()) })
}

#[test]
fn teardown_during_parked_analyze_parallel_refuses_driver_initialisation() {
    let id = open_gpu_lifecycle();
    assert_ne!(id, 0);
    let entry = resolve_lifecycle(id).unwrap();
    let (parked, release) = entry.park_next_admission();

    let worker = std::thread::spawn(move || run_analyze(id));
    parked.recv().expect("analysis reached GPU admission");

    let report = take_json(teardown_gpu_lifecycle(id, 1000));
    assert_eq!(report["success"], true, "{report}");
    assert_eq!(report["drained"], true, "{report}");
    release.send(()).unwrap();

    let out = worker.join().unwrap();
    assert_eq!(out["success"], false, "{out}");
    assert_eq!(out["errorKind"], "gpu_lifecycle_closed", "{out}");
    assert_eq!(entry.driver_initialisations(), 0);
}

#[test]
fn analyze_parallel_without_teardown_is_admitted() {
    let id = open_gpu_lifecycle();
    let entry = resolve_lifecycle(id).unwrap();
    let out = run_analyze(id);
    assert_ne!(out["errorKind"], "gpu_lifecycle_closed", "{out}");
    assert!(entry.admitted_initialisations() >= 1);
    let report = take_json(teardown_gpu_lifecycle(id, 1000));
    assert_eq!(report["success"], true, "{report}");
}

#[test]
fn torn_down_and_unknown_lifecycles_are_refused() {
    let id = open_gpu_lifecycle();
    let first = take_json(teardown_gpu_lifecycle(id, 0));
    assert_eq!(first["success"], true, "{first}");

    let out = run_analyze(id);
    assert_eq!(out["success"], false);
    assert_eq!(out["errorKind"], "gpu_lifecycle_closed", "{out}");

    let check = take_json(check_gpu_available_in_lifecycle(id));
    assert_eq!(check["success"], false, "{check}");
    assert_eq!(check["errorKind"], "gpu_lifecycle_closed", "{check}");

    let again = take_json(teardown_gpu_lifecycle(id, 0));
    assert_eq!(again["success"], false, "{again}");
    assert_eq!(again["errorKind"], "gpu_lifecycle_closed", "{again}");

    let unknown = take_json(teardown_gpu_lifecycle(u64::MAX, 0));
    assert_eq!(unknown["success"], false);
    assert_eq!(unknown["errorKind"], "gpu_lifecycle_closed");
}
