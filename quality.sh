#!/bin/bash
set -euo pipefail

# Source cargo environment if available (needed for non-login shells)
if [ -f "$HOME/.cargo/env" ]; then
    # shellcheck disable=SC1091
    source "$HOME/.cargo/env"
fi

# The outer owner keeps Cargo scratch alive through the entire command, even
# when this script installs its own EXIT trap for reports or temporary data.
CLEANUP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/." && pwd -P)"
if [[ "${NEAT_CARGO_CLEANUP_ROOT:-}" != "$CLEANUP_ROOT" && "${1:-}" != --help && "${1:-}" != -h ]]; then
  exec bash "$CLEANUP_ROOT/scripts/cargo-build-cleanup.sh" "$CLEANUP_ROOT" -- bash "${BASH_SOURCE[0]}" "$@"
fi

export RUSTFLAGS="-D warnings"

python3 scripts/test_cargo_cleanup.py


# Issue #2555: a passing gate stays quiet. The cargo steps run with `-q`, so
# Compiling and Running chatter is dropped, and each stage keeps its one-line
# echo header. Failures are not silenced: a failing step still prints the test
# name and assertion message, plus a backtrace when RUST_BACKTRACE is set.
echo "🔍 Pre-deployment Quality Check"
echo "================================"

# Committed `bash -n` gate, shared with CI (Issue #1755)
echo "📝 Checking bash script syntax..."
./quality/bash_syntax.sh .

# Committed ShellCheck gate, shared with CI (Issue #1898)
echo "🐚 Running shellcheck on bash scripts..."
./quality/shellcheck.sh .

# Committed `cargo install` pinning gate (Issue #1912, enforcing Issue #1223).
echo "📌 Checking cargo install pinning..."
./quality/cargo_install_pinning.sh .

# Bot jobs push with the push App's token only (Issue #2677).
echo "🔑 Checking bot push credentials..."
python3 scripts/test-check-push-credentials.py
python3 scripts/check-push-credentials.py

# PR summaries must stay in their canonical archive dir (Issue #1613).
echo "📄 Checking PR summary layout..."
./scripts/check-pr-summary-location.sh

# fuzz/Cargo.lock must record the crate's current version, or `cargo fuzz run
# --locked` refuses to run after a version bump (Issue #2506). `sync` only
# restamps the crate's own version line and re-resolves nothing, so it does not
# breach the Issue #1865 rule below: no dependency is upgraded here.
echo "🧷 Syncing and checking fuzz/Cargo.lock..."
./quality/fuzz_lockfile.sh sync
./quality/fuzz_lockfile.sh check

# Dependency bumps deliberately do NOT happen here (Issue #1865). This gate is
# the documented pre-commit step, so upgrading here pulled crates published
# minutes earlier — bypassing the `VIBE_BUMP_QUARANTINE_HOURS` gate in
# ./bump-deps.sh, and executing a freshly-poisoned crate's build.rs on the
# contributor's machine. A quality gate verifies the tree; it must not mutate its dependency graph. Bump with
# `./bump-deps.sh` (quarantine-gated).

# Licence and dependency audit
echo "📜 Running licence and dependency audit..."
cargo deny check

# Use workspace for faster builds
echo "🏗️ Building (debug) for quick feedback..."
cargo build -q

echo "🪄 Auto-formatting code..."
cargo fmt --all

echo "🔧 Running linter..."
# Lint rules are configured in Cargo.toml [lints.clippy] — do not add -D/-W flags here (Issue #876)
cargo clippy -q --all-targets --all-features -- -D warnings

echo "✅ Running type checks..."
cargo check -q --all-targets --all-features

echo "🧪 Running tests..."
# Tests that mutate shared global state (env vars, deadline overrides, watchdog) are marked
# with #[serial] from the serial_test crate and will not run concurrently with each other.
# Note: Exclude benchmarks (--benches) since criterion benchmarks use custom harness and fail with --test-threads
cargo test -q --lib --tests --all-features -- --test-threads=2

echo "📖 Building documentation..."
RUSTDOCFLAGS="-D warnings" cargo doc -q --no-deps

echo "🏗️ Building release library..."
cargo build -q --release --lib

echo "✅ All quality checks passed!"

