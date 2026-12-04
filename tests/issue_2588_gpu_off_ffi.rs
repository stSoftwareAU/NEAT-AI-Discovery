//! `NEAT_AI_DISCOVERY_GPU=off` is honoured at every FFI entry point (Issue #2588).
//!
//! One test per binary: the mode is cached on first read, so the variable is
//! set before any library call.

use neat_ai_discovery::{
    analyze_parallel_internal, check_gpu_available_in_lifecycle_internal,
    check_gpu_available_internal, open_gpu_lifecycle_internal, teardown_gpu_lifecycle_internal,
};

fn parse(json: &str) -> serde_json::Value {
    serde_json::from_str(json).expect("output is JSON")
}

#[test]
fn gpu_off_is_honoured_across_ffi_surface() {
    // SAFETY: the only test in this binary, and it runs before any library
    // call, so no other thread reads the environment concurrently.
    unsafe { std::env::set_var("NEAT_AI_DISCOVERY_GPU", "off") };

    let id = open_gpu_lifecycle_internal();

    let scoped = parse(&check_gpu_available_in_lifecycle_internal(id).unwrap());
    assert_eq!(scoped["success"], true, "{scoped}");
    assert_eq!(scoped["gpuAvailable"], false);
    assert!(
        scoped["reason"]
            .as_str()
            .unwrap()
            .contains("NEAT_AI_DISCOVERY_GPU=off")
    );

    let unscoped = parse(&check_gpu_available_internal().unwrap());
    assert_eq!(unscoped["success"], true, "{unscoped}");
    assert_eq!(unscoped["gpuAvailable"], false);
    assert!(
        unscoped["reason"]
            .as_str()
            .unwrap()
            .contains("NEAT_AI_DISCOVERY_GPU=off")
    );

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
    })
    .to_string();
    let analysis = parse(&analyze_parallel_internal(&input).unwrap());
    assert_eq!(analysis["success"], false, "{analysis}");
    assert!(
        analysis["error"]
            .as_str()
            .unwrap()
            .contains("NEAT_AI_DISCOVERY_GPU=off")
    );
    assert_eq!(analysis["errorKind"], "gpu_permanent");

    let report = parse(&teardown_gpu_lifecycle_internal(id, 0).unwrap());
    assert_eq!(report["success"], true, "{report}");
    assert_eq!(report["driverInitialisations"], 0);
    assert_eq!(report["admittedInitialisations"], 0);
}
