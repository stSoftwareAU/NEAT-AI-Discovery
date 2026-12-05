//! Integration tests for Issue #576: Benchmark regression tracking with Criterion comparison.
//!
//! These tests verify that the `benchmark_compare.sh` script behaves correctly
//! by running it and checking its outputs — not by inspecting file existence.
//! Converted to behavioural tests as part of Issue #813 audit.

use std::path::Path;
use std::process::Command;

#[test]
fn benchmark_compare_script_has_valid_syntax() {
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("benchmark_compare.sh");

    // Verify it passes bash syntax check (behavioural: does bash accept this script?)
    let output = Command::new("bash")
        .arg("-n")
        .arg(&script)
        .output()
        .expect("Failed to run bash syntax check");
    assert!(
        output.status.success(),
        "benchmark_compare.sh has syntax errors: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn benchmark_compare_list_discovers_suites() {
    let project_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let output = Command::new("bash")
        .arg("benchmark_compare.sh")
        .arg("--list")
        .current_dir(project_dir)
        .output()
        .expect("Failed to run benchmark_compare.sh --list");

    assert!(
        output.status.success(),
        "benchmark_compare.sh --list should succeed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8_lossy(&output.stdout);

    // Verify key benchmark suites are discovered (spot-check, not exhaustive)
    assert!(
        stdout.contains("synapse_counts"),
        "benchmark_compare.sh --list should include 'synapse_counts'"
    );
    assert!(
        stdout.contains("neuron_interning"),
        "benchmark_compare.sh --list should include 'neuron_interning'"
    );
}

#[test]
fn benchmark_compare_help_shows_usage() {
    let project_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let output = Command::new("bash")
        .arg("benchmark_compare.sh")
        .arg("--help")
        .current_dir(project_dir)
        .output()
        .expect("Failed to run benchmark_compare.sh --help");

    assert!(
        output.status.success(),
        "benchmark_compare.sh --help should succeed"
    );

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("--save-baseline"),
        "Help should document --save-baseline"
    );
    assert!(
        stdout.contains("--threshold"),
        "Help should document --threshold"
    );
}

#[test]
fn benchmark_compare_rejects_unknown_bench() {
    let project_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let output = Command::new("bash")
        .arg("benchmark_compare.sh")
        .arg("--bench")
        .arg("nonexistent_benchmark")
        .current_dir(project_dir)
        .output()
        .expect("Failed to run benchmark_compare.sh");

    assert!(
        !output.status.success(),
        "Should fail for unknown benchmark suite"
    );

    let stderr_stdout = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        stderr_stdout.contains("Unknown benchmark") || stderr_stdout.contains("nonexistent"),
        "Should report the unknown benchmark name"
    );
}

/// Missing-baseline path (Issue #576), run inside a hermetic sandbox.
///
/// Since Issue #2572 the script exits early when `bc` is absent, so running it
/// against the host would make this test depend on whether `bc` is installed
/// and on whether `target/criterion` exists (which would trigger a real
/// `cargo bench`). The sandbox holds copies of the script, its helper and the
/// real `Cargo.toml`, has no `target/criterion`, and puts a stub `bc` first on
/// `PATH` solely to satisfy `command -v bc`. The stub must never be invoked.
#[cfg(unix)]
#[test]
fn benchmark_compare_without_baseline_reports_error() {
    use std::os::unix::fs::PermissionsExt;
    use std::process::Stdio;

    let project_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let sandbox = tempfile::tempdir().expect("Failed to create sandbox tempdir");
    let work = sandbox.path().join("work");
    let bin = sandbox.path().join("bin");
    std::fs::create_dir_all(work.join("scripts")).expect("Failed to create work/scripts");
    std::fs::create_dir_all(&bin).expect("Failed to create bin");

    std::fs::copy(
        project_dir.join("benchmark_compare.sh"),
        work.join("benchmark_compare.sh"),
    )
    .expect("Failed to copy benchmark_compare.sh");
    std::fs::copy(
        project_dir.join("scripts/benchmark_threshold.sh"),
        work.join("scripts/benchmark_threshold.sh"),
    )
    .expect("Failed to copy scripts/benchmark_threshold.sh");
    std::fs::copy(project_dir.join("Cargo.toml"), work.join("Cargo.toml"))
        .expect("Failed to copy Cargo.toml");

    std::fs::copy(
        project_dir.join("scripts/cargo-build-cleanup.sh"),
        work.join("scripts/cargo-build-cleanup.sh"),
    )
    .expect("copy Cargo cleanup helper");

    let stub_bc = bin.join("bc");
    std::fs::write(
        &stub_bc,
        "#!/bin/sh\necho 'stub bc must not be reached' >&2\nexit 1\n",
    )
    .expect("Failed to write stub bc");
    std::fs::set_permissions(&stub_bc, std::fs::Permissions::from_mode(0o755))
        .expect("Failed to make stub bc executable");

    let host_path = std::env::var_os("PATH").unwrap_or_default();
    let mut path_entries = vec![bin];
    path_entries.extend(std::env::split_paths(&host_path));
    let path = std::env::join_paths(path_entries).expect("Failed to build PATH");

    let output = Command::new("/bin/bash")
        .arg("benchmark_compare.sh")
        .arg("--bench")
        .arg("synapse_counts")
        .current_dir(&work)
        .env("CARGO_TARGET_DIR", work.join("target"))
        .env_remove("NEAT_CARGO_CLEANUP_ROOT")
        .env("PATH", path)
        .env("HOME", &work)
        .stdin(Stdio::null())
        .output()
        .expect("Failed to run benchmark_compare.sh");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let combined = format!("{stdout}{stderr}");

    assert!(
        !output.status.success(),
        "Issue #576: a missing baseline must make the script fail (sandboxed so the result \
         is host-independent), got:\n{combined}"
    );
    assert!(
        !combined.contains("bc is not installed"),
        "Issue #576: the stub bc should have passed the bc gate (Issue #2572 made a missing \
         bc fatal earlier in the script, hence the sandbox), got:\n{combined}"
    );
    assert!(
        !stderr.contains("stub bc must not be reached"),
        "Issue #576: bc must not be invoked before the baseline check, got:\n{combined}"
    );
    assert!(
        stdout.contains("No baseline found"),
        "Issue #576: script should report the missing baseline on stdout (sandbox has no \
         target/criterion), got:\n{combined}"
    );
    assert!(
        stdout.contains("--save-baseline"),
        "Issue #576: script should advise using --save-baseline, got:\n{combined}"
    );
}
