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

/// The review's regression: park *after* admission but *before* the driver
/// start, close, let the bounded drain time out with `drained: false`, release,
/// then expect a typed refusal and no new driver initialisation.
#[test]
fn closure_after_admission_before_driver_start_refuses_the_start() {
    use std::time::Duration;

    let id = open_gpu_lifecycle();
    let entry = resolve_lifecycle(id).unwrap();
    let (parked, release) = entry.park_next_driver_start_uncached();

    let worker = std::thread::spawn(move || run_analyze(id));
    parked
        .recv_timeout(Duration::from_secs(30))
        .expect("analysis was admitted and reached the driver-start boundary");
    assert_eq!(entry.admitted_initialisations(), 1);
    assert_eq!(entry.driver_initialisations(), 0);

    assert_eq!(close_gpu_lifecycle(id), 1);
    let report = take_json(teardown_gpu_lifecycle(id, 20));
    assert_eq!(report["success"], true, "{report}");
    assert_eq!(report["drained"], false, "{report}");
    assert_eq!(report["inFlightInitialisations"], 1, "{report}");
    assert_eq!(report["driverInitialisations"], 0, "{report}");
    release.send(()).unwrap();

    let out = worker.join().unwrap();
    assert_eq!(out["success"], false, "{out}");
    assert_eq!(out["errorKind"], "gpu_lifecycle_closed", "{out}");
    assert!(
        out.get("environmentallyDisabled")
            .is_none_or(serde_json::Value::is_null),
        "{out}"
    );
    assert_eq!(
        entry.driver_initialisations(),
        0,
        "no driver start after closure"
    );
    assert_eq!(entry.refused_admissions(), 1);
    assert_eq!(
        entry.in_flight_initialisations(),
        0,
        "probe permit released"
    );
}

#[test]
fn synchronous_close_refuses_ffi_calls_before_drain_is_dispatched() {
    use crate::analysis::gpu::admission::{admit, enter_lifecycle};

    let id = open_gpu_lifecycle();
    let entry = resolve_lifecycle(id).unwrap();
    let scope = enter_lifecycle(Some(entry.clone()));
    let permit = admit("test synchronous closure").unwrap();
    drop(scope);

    assert_eq!(close_gpu_lifecycle(id), 1);
    assert_eq!(close_gpu_lifecycle(id), 1);
    let out = run_analyze(id);
    assert_eq!(out["errorKind"], "gpu_lifecycle_closed", "{out}");
    let check = take_json(check_gpu_available_in_lifecycle(id));
    assert_eq!(check["errorKind"], "gpu_lifecycle_closed", "{check}");

    let report = take_json(teardown_gpu_lifecycle(id, 0));
    assert_eq!(report["success"], true, "{report}");
    assert_eq!(report["drained"], false, "{report}");
    assert_eq!(report["inFlightInitialisations"], 1, "{report}");
    drop(permit);
    assert_eq!(entry.in_flight_initialisations(), 0);
    assert_eq!(close_gpu_lifecycle(id), 0);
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

// Use real Parquet so the cache loader and queue/dispatch are not bypassed.
fn late_teardown_at_module_checks(include_synapse: bool, include_neuron: bool) {
    use crate::parquet_format::write_records_to_parquet;
    use crate::types::DiscoverRecord;
    use std::time::Duration;

    let directory = tempfile::tempdir().expect("temporary fixture directory");
    let parquet = directory.path().join("records.parquet");
    let mut records = Vec::new();
    for index in 0_u16..32 {
        let value = f32::from(index) / 32.0;
        let index = u32::from(index);
        records.push(DiscoverRecord::new(
            index,
            "input-0".to_string(),
            Some(value),
            value,
            vec![0.0],
        ));
        records.push(DiscoverRecord::new(
            index,
            "output-0".to_string(),
            Some(value * 0.4),
            value * 0.4,
            vec![0.1],
        ));
    }
    write_records_to_parquet(parquet.to_str().unwrap(), &records).expect("write fixture");

    let id = open_gpu_lifecycle();
    let entry = resolve_lifecycle(id).unwrap();
    let (parked, release) = entry.park_after_queue_with_fake_gpu();
    let mut json: serde_json::Value =
        serde_json::from_str(input_for(id).to_str().unwrap()).unwrap();
    json["parquetFile"] = serde_json::json!(parquet.to_str().unwrap());
    json["includeSynapseAnalysis"] = serde_json::json!(include_synapse);
    json["includeNeuronAnalysis"] = serde_json::json!(include_neuron);
    let input = CString::new(json.to_string()).unwrap();
    let worker = std::thread::spawn(move || {
        // SAFETY: input is a valid NUL-terminated string for this call.
        take_json(unsafe { crate::ffi::analyze_parallel(input.as_ptr()) })
    });

    parked
        .recv_timeout(Duration::from_secs(30))
        .expect("analysis must pass initial availability, load Parquet and create the queue");
    let report = take_json(teardown_gpu_lifecycle(id, 1000));
    assert_eq!(report["success"], true, "{report}");
    assert_eq!(report["drained"], true, "{report}");
    assert!(entry.admitted_initialisations() >= 2, "{report}");
    release.send(()).unwrap();

    let out = worker.join().unwrap();
    assert_eq!(out["success"], false, "{out}");
    assert_eq!(out["errorKind"], "gpu_lifecycle_closed", "{out}");
    assert!(
        out.get("environmentallyDisabled")
            .is_none_or(serde_json::Value::is_null),
        "{out}"
    );
    assert_eq!(entry.driver_initialisations(), 0);
    assert!(entry.refused_admissions() >= u64::from(include_synapse) + u64::from(include_neuron));
}

#[test]
fn late_teardown_synapse_ffi_is_lifecycle_closed() {
    late_teardown_at_module_checks(true, false);
}

#[test]
fn late_teardown_neuron_ffi_is_lifecycle_closed() {
    late_teardown_at_module_checks(false, true);
}

#[test]
fn late_teardown_parallel_ffi_is_lifecycle_closed() {
    late_teardown_at_module_checks(true, true);
}

/// Park after the final admission, inside the registered operation. Closure
/// must report pending rather than falsely certify the driver cannot run.
#[test]
fn close_reports_pending_during_registered_driver_step() {
    use crate::analysis::gpu::admission::{DriverStage, admit, enter_lifecycle};
    use std::time::Duration;

    let id = open_gpu_lifecycle();
    let entry = resolve_lifecycle(id).unwrap();
    let (parked_tx, parked_rx) = crossbeam_channel::bounded(1);
    let (release_tx, release_rx) = crossbeam_channel::bounded(1);
    let scope_entry = entry.clone();
    let worker = std::thread::spawn(move || {
        let _scope = enter_lifecycle(Some(scope_entry));
        let permit = admit("test registered driver step").unwrap();
        permit
            .run_driver_step(DriverStage::Instance, || {
                parked_tx.send(()).unwrap();
                release_rx.recv_timeout(Duration::from_secs(10)).unwrap();
            })
            .unwrap();
        assert!(permit.run_driver_step(DriverStage::Adapter, || ()).is_err());
    });

    parked_rx.recv_timeout(Duration::from_secs(10)).unwrap();
    assert_eq!(close_gpu_lifecycle(id), 2);
    let report = take_json(teardown_gpu_lifecycle(id, 20));
    assert_eq!(report["drained"], false, "{report}");
    assert_eq!(report["inFlightInitialisations"], 1, "{report}");
    release_tx.send(()).unwrap();
    worker.join().unwrap();
    assert_eq!(entry.driver_initialisations(), 1);
    assert_eq!(entry.in_flight_initialisations(), 0);
}
