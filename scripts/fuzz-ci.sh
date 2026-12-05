#!/bin/bash
set -euo pipefail

# The outer owner keeps Cargo scratch alive through the entire command, even
# when this script installs its own EXIT trap for reports or temporary data.
CLEANUP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
if [[ "${NEAT_CARGO_CLEANUP_ROOT:-}" != "$CLEANUP_ROOT" && "${1:-}" != --help && "${1:-}" != -h ]]; then
  exec bash "$CLEANUP_ROOT/scripts/cargo-build-cleanup.sh" "$CLEANUP_ROOT" -- bash "${BASH_SOURCE[0]}" "$@"
fi

# Fuzzing CI script — runs all fuzz targets for a configurable duration.
#
# Usage:
#   ./scripts/fuzz-ci.sh [max_total_time_per_target]
#
# Default: 30 seconds per target (60 seconds total).
# Requires: nightly Rust toolchain and cargo-fuzz.
#
# This script is intended to be called from CI (e.g., a GitHub Actions fuzzing
# job) or locally to exercise the fuzz targets before merge.

MAX_TIME="${1:-30}"

echo "🔍 Fuzzing CI — ${MAX_TIME}s per target"
echo "========================================="

# Ensure nightly toolchain is available.
#
# The channel deliberately floats rather than pinning `nightly-YYYY-MM-DD`
# (Issue #1912): cargo-fuzz builds the targets with `-Z sanitizer`, and a dated
# nightly goes stale against the sanitiser and `libfuzzer-sys` support the fuzz
# targets need. The toolchain comes from rustup's signed channel, not crates.io,
# so it carries no third-party `build.rs` — the risk the tool pin below closes.
if ! rustup run nightly rustc --version >/dev/null 2>&1; then
    echo "Installing nightly toolchain..."
    rustup install nightly
fi

# Ensure cargo-fuzz is installed.
#
# Pinned with both `--locked` and `--version` (Issue #1223; this call site was
# missed until Issue #1912). Without `--version` whatever is latest on crates.io
# at run time is fetched; without `--locked` cargo re-resolves the full
# transitive graph, so a freshly poisoned dependency would execute its
# `build.rs` on this runner. Bump the pin deliberately — `quality/cargo_install_pinning.sh`
# enforces that both flags stay present.
if ! cargo +nightly fuzz --version >/dev/null 2>&1; then
    echo "Installing cargo-fuzz 0.13.2..."
    cargo +nightly install --locked --version 0.13.2 cargo-fuzz
fi

# Restamp fuzz/Cargo.lock's path-package version, then confirm `--locked` accepts
# it (Issue #2506). CI's `version-increment` job bumps Cargo.toml and only the
# root Cargo.lock, so without this the first `fuzz run --locked` after an
# automatic bump fails with "lock file needs to be updated".
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
"${REPO_ROOT}/quality/fuzz_lockfile.sh" sync
"${REPO_ROOT}/quality/fuzz_lockfile.sh" check

FUZZ_TARGETS=(
    "fuzz_ffi_deserialisation"
    "fuzz_ffi_entry_points"
    "fuzz_parquet_footer_stats"
    "fuzz_parquet_predecode_budget"
)

FAILED=0

for target in "${FUZZ_TARGETS[@]}"; do
    echo ""
    echo "▶ Running fuzz target: ${target} (max ${MAX_TIME}s)"
    echo "---------------------------------------------------"
    # `--locked` keeps the run on the committed `fuzz/Cargo.lock` resolution the
    # README promises; without it cargo re-resolves the graph and the run is no
    # longer reproducible (Issue #1992).
    if [ "${target}" = "fuzz_parquet_footer_stats" ]; then
        fuzz_args=("-max_total_time=${MAX_TIME}" "-max_len=65536")
        # libFuzzer writes discoveries to the first corpus, keeping seeds unchanged.
        mkdir -p "fuzz/corpus/${target}"
        fuzz_corpus="fuzz/corpus/${target}"
    else
        fuzz_args=("-max_total_time=${MAX_TIME}")
        fuzz_corpus=""
    fi
    fuzz_status=0
    if [ -n "${fuzz_corpus}" ]; then
        if ! cargo +nightly fuzz run --locked "${target}" "${fuzz_corpus}" fuzz/seeds/parquet_footer_stats -- "${fuzz_args[@]}"; then
            fuzz_status=1
        fi
    elif ! cargo +nightly fuzz run --locked "${target}" -- "${fuzz_args[@]}"; then
        fuzz_status=1
    fi
    if [ "${fuzz_status}" -eq 0 ]; then
        echo "✅ ${target} completed without crashes"
    else
        echo "❌ ${target} failed"
        FAILED=1
    fi
done

echo ""
if [ "${FAILED}" -eq 0 ]; then
    echo "✅ All fuzz targets passed"
else
    echo "❌ Some fuzz targets failed"
    exit 1
fi
