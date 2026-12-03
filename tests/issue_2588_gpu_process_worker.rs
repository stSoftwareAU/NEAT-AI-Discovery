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

/// Exercise the real parent-side FFI process lifecycle without a physical GPU.
/// The external fixture parks before dispatch and never performs GPU work.
#[cfg(unix)]
#[test]
#[serial_test::serial]
fn closing_process_lifecycle_kills_stalled_child_and_refuses_later_dispatch() {
    use neat_ai_discovery::ffi::{
        check_gpu_available_in_lifecycle, close_gpu_lifecycle, free_discovery_result,
        open_gpu_process_lifecycle, teardown_gpu_lifecycle,
    };
    use std::ffi::{CStr, CString};
    use std::os::unix::fs::PermissionsExt;
    use std::time::{Duration, Instant};

    fn take_json(ptr: *mut std::ffi::c_char) -> serde_json::Value {
        assert!(!ptr.is_null());
        // SAFETY: this pointer is a result returned by the native FFI.
        let bytes = unsafe { CStr::from_ptr(ptr) }.to_bytes().to_vec();
        // SAFETY: the returned result is freed exactly once.
        unsafe { free_discovery_result(ptr) };
        serde_json::from_slice(&bytes).unwrap()
    }

    let temp = tempfile::tempdir().unwrap();
    let executable = temp.path().join("neat_ai_discovery");
    // All commands are shell builtins. The child has no descendants that
    // could inherit its pipes and keep the parent blocked after it dies.
    std::fs::write(
        &executable,
        "#!/bin/sh\nprintf parked > \"$0.parked\"\nIFS= read -r unused\n",
    )
    .unwrap();
    std::fs::set_permissions(&executable, std::fs::Permissions::from_mode(0o700)).unwrap();
    let executable_path = CString::new(executable.to_str().unwrap()).unwrap();
    // SAFETY: the executable path is a live NUL-terminated UTF-8 string.
    let id = unsafe { open_gpu_process_lifecycle(executable_path.as_ptr()) };
    assert_ne!(id, 0);

    let worker = std::thread::spawn(move || take_json(check_gpu_available_in_lifecycle(id)));
    let marker = executable.with_extension("parked");
    let deadline = Instant::now() + Duration::from_secs(10);
    while !marker.exists() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(marker.exists(), "the owned child reached its parked boundary");

    let status = close_gpu_lifecycle(id);
    assert_eq!(status, 2, "the child is still registered until reaped");
    let report = take_json(teardown_gpu_lifecycle(id, 5000));
    assert_eq!(report["drained"], true, "{report}");
    assert_eq!(report["driverInitialisations"], 0, "{report}");
    assert_eq!(worker.join().unwrap()["errorKind"], "gpu_lifecycle_closed");
    assert_eq!(
        take_json(check_gpu_available_in_lifecycle(id))["errorKind"],
        "gpu_lifecycle_closed"
    );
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
            .args(["--exact", "process_lifecycle_routes_real_gpu_off_helper", "--nocapture"])
            .env(CHILD, "1")
            .env("NEAT_AI_DISCOVERY_GPU", "off")
            .output()
            .unwrap();
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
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
    assert_eq!(close_gpu_lifecycle(id), 1);
    let report = take_json(teardown_gpu_lifecycle(id, 5000));
    assert_eq!(report["drained"], true, "{report}");
    assert_eq!(report["driverInitialisations"], 0, "{report}");
    assert_eq!(report["admittedInitialisations"], 1, "{report}");
}
