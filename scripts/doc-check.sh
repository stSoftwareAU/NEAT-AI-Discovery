#!/bin/bash
set -euo pipefail

# The outer owner keeps Cargo scratch alive through the entire command, even
# when this script installs its own EXIT trap for reports or temporary data.
CLEANUP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
if [[ "${NEAT_CARGO_CLEANUP_ROOT:-}" != "$CLEANUP_ROOT" && "${1:-}" != --help && "${1:-}" != -h ]]; then
  exec bash "$CLEANUP_ROOT/scripts/cargo-build-cleanup.sh" "$CLEANUP_ROOT" -- bash "${BASH_SOURCE[0]}" "$@"
fi

# Documentation build check — verifies that cargo doc builds without warnings.
#
# Usage:
#   ./scripts/doc-check.sh
#
# This treats all documentation warnings as errors, catching broken doc links,
# malformed doc comments, and missing documentation for public items.

echo "📖 Building documentation (warnings as errors)..."
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features

# Security sweep ledger integrity (Issue #2088): the index must parse, and prose
# records and index entries must match both ways — a record with no index entry
# is invisible to the next automated sweep. ./quality.sh runs the same test.
echo "🔐 Checking security sweep ledger..."
cargo test --test issue_2088_sweep_ledger_contract

echo "✅ Documentation build passed — no warnings"
