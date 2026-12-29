//! Exercises the actual GPU subprocess entry point without requiring a GPU.
//! The parent observes the native response rather than a mocked transport.

use std::io::Write;
use std::process::{Command, Output, Stdio};

fn invoke(version: &str, operation: &str, input: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_neat_ai_discovery"))
        .args(["gpu-worker", version, operation])
        .env("NEAT_AI_DISCOVERY_GPU", "off")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start Discovery GPU worker");
    let mut pipe = child.stdin.take().expect("request pipe");
    if version == env!("CARGO_PKG_VERSION") {
        pipe.write_all(&(input.len() as u64).to_le_bytes())
            .expect("write request length");
        pipe.write_all(input.as_bytes()).expect("write request");
    }
    let result = child.wait_with_output().expect("collect worker response");
    drop(pipe);
    result
}

fn response(output: Output) -> serde_json::Value {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("stdout is exactly one native JSON response")
}

#[test]
fn subprocess_preserves_gpu_off_probe_and_analysis_contract() {
    let version = env!("CARGO_PKG_VERSION");
    let probe = response(invoke(version, "probe", ""));
    assert_eq!(probe["success"], true);
    assert_eq!(probe["gpuAvailable"], false);
    assert_eq!(probe["errorKind"], "gpu_permanent");

    let input = serde_json::json!({
        "parquetFile": "/nonexistent/issue_2588.parquet",
        "creature": {
            "neurons": [{"uuid": "output-0", "type": "output", "squash": "IDENTITY", "bias": 0.0}],
            "synapses": [{"from_uuid": "input-0", "to_uuid": "output-0", "weight": 0.4}],
            "input": 1,
            "output": 1
        },
        "focusNeurons": ["output-0"]
    });
    let analysis = response(invoke(version, "analyze", &input.to_string()));
    assert_eq!(analysis["success"], false);
    assert_eq!(analysis["errorKind"], "gpu_permanent");
    assert!(
        analysis["error"]
            .as_str()
            .unwrap()
            .contains("NEAT_AI_DISCOVERY_GPU=off")
    );
}

#[test]
fn subprocess_refuses_mismatched_supervisor_version_before_dispatch() {
    let result = invoke("incompatible-version", "probe", "");
    assert!(!result.status.success());
    assert!(result.stdout.is_empty());
    assert!(
        String::from_utf8_lossy(&result.stderr).contains("version does not match its supervisor")
    );
}

#[test]
fn subprocess_returns_native_validation_error_for_malformed_analysis() {
    let result = response(invoke(env!("CARGO_PKG_VERSION"), "analyze", "{"));
    assert_eq!(result["success"], false);
    assert_eq!(result["errorKind"], "data_validation");
}

#[test]
fn subprocess_eof_without_explicit_request_never_dispatches_probe() {
    let output = Command::new(env!("CARGO_BIN_EXE_neat_ai_discovery"))
        .args(["gpu-worker", env!("CARGO_PKG_VERSION"), "probe"])
        .env("NEAT_AI_DISCOVERY_GPU", "off")
        .stdin(Stdio::null())
        .output()
        .expect("start unauthorised worker");
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
}

#[cfg(unix)]
mod supervisor_tests {
    use neat_ai_discovery::ffi::{
        analyze_parallel, cancel_analysis_memory_pressure, check_gpu_available_in_lifecycle,
        close_gpu_lifecycle, free_discovery_result, is_analysis_active, open_gpu_process_lifecycle,
        teardown_gpu_lifecycle,
    };
    use std::ffi::{CStr, CString};
    use std::os::unix::fs::PermissionsExt;
    use std::path::Path;
    use std::time::{Duration, Instant};

    fn take_json(ptr: *mut std::ffi::c_char) -> serde_json::Value {
        assert!(!ptr.is_null());
        // SAFETY: this pointer is a result returned by the native FFI.
        let bytes = unsafe { CStr::from_ptr(ptr) }.to_bytes().to_vec();
        // SAFETY: the returned result is freed exactly once.
        unsafe { free_discovery_result(ptr) };
        serde_json::from_slice(&bytes).unwrap()
    }

    fn fixture(temp: &Path, name: &str) -> (std::path::PathBuf, u64) {
        let executable = temp.join(name);
        // Consume the complete request header before announcing the gate.
        // For a probe that header is the entire request. The external dd
        // exits before the gate is announced; no descendant holds the pipes.
        // EOF would let the shell reach the simulated driver boundary if the
        // supervisor failed to kill it before dropping its control pipe.
        std::fs::write(
            &executable,
            "#!/bin/sh\ndd bs=8 count=1 of=/dev/null 2>/dev/null || exit 1\nprintf parked > \"$0.parked\"\nIFS= read -r unused\nprintf late > \"$0.late\"\n",
        )
        .unwrap();
        std::fs::set_permissions(&executable, std::fs::Permissions::from_mode(0o700)).unwrap();
        let executable_path = CString::new(executable.to_str().unwrap()).unwrap();
        // SAFETY: the executable path is a live NUL-terminated UTF-8 string.
        let id = unsafe { open_gpu_process_lifecycle(executable_path.as_ptr()) };
        assert_ne!(id, 0);
        (executable, id)
    }

    fn wait_parked(executable: &Path) {
        let marker = executable.with_extension("parked");
        let deadline = Instant::now() + Duration::from_secs(10);
        while !marker.exists() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            marker.exists(),
            "owned child received its request and parked"
        );
    }

    /// A child parked after request authorisation must be killed and reaped,
    /// even though the old in-process driver gate could not stop such work.
    /// Closing one worker must not kill another.
    #[test]
    #[serial_test::serial]
    fn closing_process_lifecycle_kills_stalled_child_and_refuses_later_dispatch() {
        let temp = tempfile::tempdir().unwrap();
        let (first_executable, first_id) = fixture(temp.path(), "first");
        let (second_executable, second_id) = fixture(temp.path(), "second");
        let first =
            std::thread::spawn(move || take_json(check_gpu_available_in_lifecycle(first_id)));
        let second =
            std::thread::spawn(move || take_json(check_gpu_available_in_lifecycle(second_id)));
        wait_parked(&first_executable);
        wait_parked(&second_executable);

        assert_eq!(close_gpu_lifecycle(first_id), 2);
        let report = take_json(teardown_gpu_lifecycle(first_id, 5000));
        assert_eq!(report["drained"], true, "{report}");
        assert_eq!(report["driverInitialisations"], 0, "{report}");
        assert_eq!(first.join().unwrap()["errorKind"], "gpu_lifecycle_closed");
        assert!(!first_executable.with_extension("late").exists());
        assert!(
            !second.is_finished(),
            "closing one lifecycle must not cancel another"
        );
        assert_eq!(
            take_json(check_gpu_available_in_lifecycle(first_id))["errorKind"],
            "gpu_lifecycle_closed"
        );

        assert_eq!(close_gpu_lifecycle(second_id), 2);
        let report = take_json(teardown_gpu_lifecycle(second_id, 5000));
        assert_eq!(report["drained"], true, "{report}");
        assert_eq!(second.join().unwrap()["errorKind"], "gpu_lifecycle_closed");
        assert!(!second_executable.with_extension("late").exists());
    }

    #[test]
    #[serial_test::serial]
    fn memory_pressure_cancels_and_reaps_owned_analysis() {
        let temp = tempfile::tempdir().unwrap();
        let (executable, id) = fixture(temp.path(), "analysis");
        let input = serde_json::json!({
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
        let worker = std::thread::spawn(move || {
            let input = CString::new(input.to_string()).unwrap();
            // SAFETY: input is a live NUL-terminated JSON string.
            take_json(unsafe { analyze_parallel(input.as_ptr()) })
        });
        wait_parked(&executable);
        assert_ne!(is_analysis_active(), 0);
        cancel_analysis_memory_pressure();
        let result = worker.join().unwrap();
        assert_eq!(result["success"], true, "{result}");
        assert_eq!(result["cancelled"], true, "{result}");
        assert_eq!(result["memoryPressureCancelled"], true, "{result}");
        assert_eq!(is_analysis_active(), 0);
        assert!(!executable.with_extension("late").exists());
        assert_eq!(close_gpu_lifecycle(id), 1);
        let report = take_json(teardown_gpu_lifecycle(id, 5000));
        assert_eq!(report["drained"], true, "{report}");
        neat_ai_discovery::ffi::reset_cancellation();
    }
}

/// A real version-matched helper must work through the production FFI route.
/// Re-enter this test in a fresh process to set the operator mode without
/// mutating the environment of the parallel test runner.
#[test]
fn process_lifecycle_routes_real_gpu_off_helper() {
    use neat_ai_discovery::ffi::{
        check_gpu_available_in_lifecycle, close_gpu_lifecycle, free_discovery_result,
        open_gpu_process_lifecycle, teardown_gpu_lifecycle,
    };
    use std::ffi::{CStr, CString};

    const CHILD: &str = "DISCOVERY_TEST_PROCESS_LIFECYCLE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let result = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "process_lifecycle_routes_real_gpu_off_helper",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("NEAT_AI_DISCOVERY_GPU", "off")
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        return;
    }

    fn take_json(ptr: *mut std::ffi::c_char) -> serde_json::Value {
        assert!(!ptr.is_null());
        // SAFETY: ptr is a live FFI result, freed exactly once below.
        let bytes = unsafe { CStr::from_ptr(ptr) }.to_bytes().to_vec();
        // SAFETY: ptr was allocated by the same library.
        unsafe { free_discovery_result(ptr) };
        serde_json::from_slice(&bytes).unwrap()
    }
    let executable = CString::new(env!("CARGO_BIN_EXE_neat_ai_discovery")).unwrap();
    // SAFETY: the executable string is valid and lives across the call.
    let id = unsafe { open_gpu_process_lifecycle(executable.as_ptr()) };
    assert_ne!(id, 0);
    let probe = take_json(check_gpu_available_in_lifecycle(id));
    assert_eq!(probe["success"], true, "{probe}");
    assert_eq!(probe["gpuAvailable"], false, "{probe}");
    assert_eq!(probe["errorKind"], "gpu_permanent", "{probe}");
    // The real supervised analysis protocol must unwrap its private tracker
    // envelope and preserve the public GPU-off response on repeated passes.
    for _ in 0..2 {
        let input = CString::new(serde_json::json!({
            "parquetFile": "/nonexistent/issue_2588.parquet",
            "creature": {
                "neurons": [{"uuid": "output-0", "type": "output", "squash": "IDENTITY", "bias": 0.0}],
                "synapses": [{"from_uuid": "input-0", "to_uuid": "output-0", "weight": 0.4}],
                "input": 1, "output": 1
            },
            "focusNeurons": ["output-0"],
            "gpuLifecycleId": id
        }).to_string()).unwrap();
        // SAFETY: input is valid NUL-terminated JSON.
        let result = take_json(unsafe { neat_ai_discovery::ffi::analyze_parallel(input.as_ptr()) });
        assert_eq!(result["success"], false, "{result}");
        assert_eq!(result["errorKind"], "gpu_permanent", "{result}");
    }
    assert_eq!(close_gpu_lifecycle(id), 1);
    let report = take_json(teardown_gpu_lifecycle(id, 5000));
    assert_eq!(report["drained"], true, "{report}");
    assert_eq!(report["driverInitialisations"], 0, "{report}");
    assert_eq!(report["admittedInitialisations"], 3, "{report}");
}

/// The real supervised executable must import and export cooldown history even
/// on GPU-less CI. An invalid analysis is not an evaluated pass and must
/// leave the prior state intact. GPU-on transitions are exercised by the
/// production-shaped suppression wiring regression.
#[test]
fn supervised_worker_round_trips_existing_cooldown_without_gpu() {
    use neat_ai_discovery::analysis::target_failure_tracker::TargetFailureTracker;

    let mut tracker = TargetFailureTracker::with_thresholds(2, 3);
    tracker.advance_epoch();
    tracker.record_failure_now("repeated-target");
    tracker.advance_epoch();
    tracker.record_failure_now("repeated-target");
    assert!(tracker.is_in_cooldown_now("repeated-target"));

    for _ in 0..2 {
        let mut child = Command::new(env!("CARGO_BIN_EXE_neat_ai_discovery"))
            .args([
                "gpu-worker-supervised",
                env!("CARGO_PKG_VERSION"),
                "analyze",
            ])
            .env("NEAT_AI_DISCOVERY_GPU", "off")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("start supervised worker");
        let frame = serde_json::to_string(&("{", &tracker)).unwrap();
        let mut pipe = child.stdin.take().unwrap();
        pipe.write_all(&(frame.len() as u64).to_le_bytes()).unwrap();
        pipe.write_all(frame.as_bytes()).unwrap();
        let output = child.wait_with_output().unwrap();
        drop(pipe);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let (json, updated): (String, TargetFailureTracker) =
            serde_json::from_slice(&output.stdout).unwrap();
        let result: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(result["errorKind"], "data_validation");
        assert_eq!(updated.current_epoch(), 2);
        assert!(updated.is_in_cooldown_now("repeated-target"));
        tracker = updated;
    }

    for _ in 0..3 {
        tracker.advance_epoch();
    }
    assert!(!tracker.is_in_cooldown_now("repeated-target"));
}

/// A program that links this crate starts its worker through the same call, so
/// the version that it answers to is this crate's and not the program's own.
#[test]
fn a_worker_started_by_another_program_holds_to_this_crates_version() {
    let refusal = |args: &[&str]| {
        let args: Vec<String> = args.iter().map(ToString::to_string).collect();
        neat_ai_discovery::gpu_worker::run(args.into_iter())
            .unwrap_err()
            .to_string()
    };
    let version = env!("CARGO_PKG_VERSION");

    assert!(refusal(&["gpu-worker", "0.0.0", "probe"]).contains("version does not match"));
    assert!(refusal(&["gpu-worker", version, "train"]).contains("probe or analyze"));
    assert!(refusal(&["gpu-worker", version]).contains("probe or analyze"));
    assert!(refusal(&["train"]).contains("expected gpu-worker"));
}
