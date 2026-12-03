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
        String::from_utf8_lossy(&result.stderr)
            .contains("version does not match its supervisor")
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
