#!/bin/bash
# Benchmark Regression Tracking with Criterion Comparison
#
# Compares current benchmark results against a saved baseline using
# Criterion's built-in comparison features.
#
# Quiet host required: run the baseline and every comparison on an otherwise
# idle machine, on an exclusive runner. Do not run quality gates or parallel
# worker jobs on that host while collecting timings. Another job competing for
# CPU, GPU or memory bandwidth skews the timings, and a baseline taken idle
# compared against a run taken under load can report a regression that is only
# contention.
#
# Usage:
#   ./benchmark_compare.sh                          # Compare all benchmarks against baseline
#   ./benchmark_compare.sh --save-baseline          # Save current results as baseline
#   ./benchmark_compare.sh --threshold 10           # Set regression threshold to 10%
#   ./benchmark_compare.sh --bench synapse_counts   # Compare a single benchmark suite
#   ./benchmark_compare.sh --list                   # List available benchmark suites
#   ./benchmark_compare.sh --help                   # Show this help
#
# Environment variables:
#   BENCHMARK_THRESHOLD  Regression threshold percentage (default: 5). Must be a
#                        non-negative number such as 5 or 2.5 — anything else
#                        (including a bc expression like 10^9) is rejected.
#   BENCHMARK_BASELINE   Baseline name (default: "saved")
#
# The baseline is stored in target/criterion/ and is machine-specific.
# Each developer/CI runner must save their own baseline.
#
# A benchmark suite that exits non-zero (compile error, panic, missing cargo or
# baseline) fails this script with exit 1 (Issue #2554). Suites exit 0 when no
# GPU is available, so a non-zero exit is never a GPU skip. With --save-baseline
# a failed suite leaves the baseline incomplete and nothing is reported as saved.
# In comparison mode a failed suite means no regression verdict can be given. A
# suite that exits 0 but records no comparison (no GPU) is reported as skipped
# and does not fail the run. Regression results do not stop later suites: the
# final summary reports all comparisons and failures before the script exits 1.
#
# Comparison mode needs `bc`. Without it the script exits 1 before running any
# suite (Issue #2572), because a missing `bc` would otherwise count every
# comparison as within threshold. `--save-baseline` and `--list` do not need it.
#
# Workflow:
#   1. Save a baseline:    ./benchmark_compare.sh --save-baseline
#   2. Make code changes
#   3. Compare:            ./benchmark_compare.sh
#   4. After intentional performance changes: re-save the baseline

set -euo pipefail

# The outer owner keeps Cargo scratch alive through the entire command, even
# when this script installs its own EXIT trap for reports or temporary data.
CLEANUP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/." && pwd -P)"
if [[ "${NEAT_CARGO_CLEANUP_ROOT:-}" != "$CLEANUP_ROOT" && "${1:-}" != --help && "${1:-}" != -h ]]; then
  exec bash "$CLEANUP_ROOT/scripts/cargo-build-cleanup.sh" "$CLEANUP_ROOT" -- bash "${BASH_SOURCE[0]}" "$@"
fi

export CRITERION_HOME="${CRITERION_HOME:-$CLEANUP_ROOT/target/criterion}"

# ── Shared helpers ────────────────────────────────────────────────────

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
THRESHOLD_LIB="$SCRIPT_DIR/scripts/benchmark_threshold.sh"
if [[ ! -r "$THRESHOLD_LIB" ]]; then
    echo "Error: required helper not found: $THRESHOLD_LIB" >&2
    exit 1
fi
# shellcheck source=scripts/benchmark_threshold.sh
# shellcheck disable=SC1091
source "$THRESHOLD_LIB"

# ── Configuration ─────────────────────────────────────────────────────

THRESHOLD="${BENCHMARK_THRESHOLD:-5}"
BASELINE_NAME="${BENCHMARK_BASELINE:-saved}"
SAVE_BASELINE=false
SINGLE_BENCH=""
LIST_ONLY=false

# ── Argument parsing ──────────────────────────────────────────────────

print_usage() {
    # Extract usage from header comments (POSIX-compatible sed)
    sed -n '2,/^$/p' "$0" | sed 's/^# //' | sed 's/^#$//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --save-baseline)
            SAVE_BASELINE=true
            shift
            ;;
        --threshold)
            if [[ $# -lt 2 ]]; then
                echo "Error: --threshold requires a value" >&2
                exit 1
            fi
            THRESHOLD="$2"
            shift 2
            ;;
        --bench)
            SINGLE_BENCH="$2"
            shift 2
            ;;
        --list)
            LIST_ONLY=true
            shift
            ;;
        --help|-h)
            print_usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            print_usage
            exit 1
            ;;
    esac
done

# ── Validate threshold ────────────────────────────────────────────────

# Runs after argument parsing so `--help` still works, and before any
# comparison so a bogus value can never reach `bc` (Issue #1918).
benchmark_threshold::require_valid "$THRESHOLD"

# ── Discover benchmark suites from Cargo.toml ────────────────────────

discover_benchmarks() {
    local benchmarks=()
    local in_bench_block=false
    while IFS= read -r line; do
        if [[ "$line" =~ ^\[\[bench\]\] ]]; then
            in_bench_block=true
        elif [[ "$in_bench_block" == true ]] && [[ "$line" =~ ^name[[:space:]]*=[[:space:]]*\"([^\"]+)\" ]]; then
            benchmarks+=("${BASH_REMATCH[1]}")
            in_bench_block=false
        elif [[ "$line" =~ ^\[ ]]; then
            in_bench_block=false
        fi
    done < Cargo.toml
    if [[ ${#benchmarks[@]} -gt 0 ]]; then
        printf '%s\n' "${benchmarks[@]}"
    fi
}

BENCHMARKS=()
while IFS= read -r line; do
    BENCHMARKS+=("$line")
done < <(discover_benchmarks)

if [[ "$LIST_ONLY" == true ]]; then
    echo "Available benchmark suites (${#BENCHMARKS[@]}):"
    for bench in "${BENCHMARKS[@]}"; do
        echo "  - $bench"
    done
    exit 0
fi

# Filter to single benchmark if requested
if [[ -n "$SINGLE_BENCH" ]]; then
    found=false
    for bench in "${BENCHMARKS[@]}"; do
        if [[ "$bench" == "$SINGLE_BENCH" ]]; then
            found=true
            break
        fi
    done
    if [[ "$found" != true ]]; then
        echo "Error: Unknown benchmark '$SINGLE_BENCH'"
        echo "Available benchmarks: ${BENCHMARKS[*]}"
        exit 1
    fi
    BENCHMARKS=("$SINGLE_BENCH")
fi

# ── Save baseline mode ───────────────────────────────────────────────

if [[ "$SAVE_BASELINE" == true ]]; then
    echo "Saving benchmark baseline as '$BASELINE_NAME'"
    echo "========================================="
    echo ""
    echo "This will run all ${#BENCHMARKS[@]} benchmark suites and save results."
    echo "Benchmarks that require a GPU will be skipped if no GPU is available."
    echo ""

    SAVED=0
    SKIPPED=0
    FAILED_SUITES=()
    SAVE_OUTPUT=$(mktemp "${TMPDIR:-/tmp}/benchmark-save.XXXXXX")
    trap 'rm -f "$SAVE_OUTPUT"' EXIT
    for bench in "${BENCHMARKS[@]}"; do
        echo "Running: $bench"
        # Keep diagnostics streamed while checking for a Criterion timing.
        if cargo bench --bench "$bench" -- --save-baseline "$BASELINE_NAME" 2>&1 | tee "$SAVE_OUTPUT"; then
            if grep -q 'time:[[:space:]]*\[' "$SAVE_OUTPUT"; then
                SAVED=$((SAVED + 1))
            else
                echo "  Skipped (no baseline recorded — e.g. no GPU available)"
                SKIPPED=$((SKIPPED + 1))
            fi
        else
            echo "  Error: $bench failed — baseline NOT saved for this suite" >&2
            FAILED_SUITES+=("$bench")
        fi
        echo ""
    done

    if [[ ${#FAILED_SUITES[@]} -gt 0 ]]; then
        echo "Error: ${#FAILED_SUITES[@]} of ${#BENCHMARKS[@]} benchmark suites failed; baseline '$BASELINE_NAME' is incomplete:" >&2
        for bench in "${FAILED_SUITES[@]}"; do
            echo "  - $bench" >&2
        done
        exit 1
    fi

    echo "Skipped suites: $SKIPPED"
    if [[ $SAVED -eq 0 ]]; then
        echo "No baseline was recorded."
        exit 0
    fi
    echo "Baseline '$BASELINE_NAME' saved for $SAVED suites to target/criterion/"
    echo ""
    echo "To compare against this baseline after making changes:"
    echo "  ./benchmark_compare.sh"
    exit 0
fi

# ── Comparison mode ──────────────────────────────────────────────────

# Every verdict below is a `bc` comparison inside an `if`/`elif`, where a missing
# `bc` does not trip `set -e` and would count every comparison as within
# threshold. Fail loud up front instead (Issue #2572).
if ! command -v bc > /dev/null 2>&1; then
    echo "Error: bc is not installed — benchmark_compare.sh needs it to compare changes against the threshold, so no regression verdict can be given" >&2
    exit 1
fi

echo "Benchmark Regression Comparison"
echo "==============================="
echo "Baseline:  $BASELINE_NAME"
echo "Threshold: ${THRESHOLD}%"
echo "Suites:    ${#BENCHMARKS[@]}"
echo ""

# Check baseline exists
CRITERION_DIR="$CRITERION_HOME"
if [[ ! -d "$CRITERION_DIR" ]]; then
    echo "Error: No baseline found at $CRITERION_DIR/"
    echo ""
    echo "Save a baseline first:"
    echo "  ./benchmark_compare.sh --save-baseline"
    exit 1
fi

# Group 3 of CHANGE_RE is the point estimate (CHANGE_NUM holds two groups).
# One signed percentage, e.g. `+1.2345%`, `-0.5%` or `−0.5000%` (U+2212).
CHANGE_NUM='(\+|-|−)?[0-9]+(\.[0-9]+)?'
CHANGE_RE="change:[[:space:]]*\\[[[:space:]]*${CHANGE_NUM}%[[:space:]]+(${CHANGE_NUM})%[[:space:]]+${CHANGE_NUM}%[[:space:]]*\\]"

# Track overall results
TOTAL_BENCHMARKS=0
REGRESSIONS=0
IMPROVEMENTS=0
UNCHANGED=0
SKIPPED=0
FAILED=0
FAILED_NAMES=()
REGRESSION_DETAILS=""

# Run each benchmark suite and compare against baseline
for bench in "${BENCHMARKS[@]}"; do
    echo "Comparing: $bench"

    # Run benchmark with baseline comparison, capturing output. A non-zero exit
    # is a genuine failure: suites exit 0 when no GPU is available (Issue #2554).
    OUTPUT=$(cargo bench --bench "$bench" -- --baseline "$BASELINE_NAME" 2>&1) || {
        printf '%s\n' "$OUTPUT" >&2
        echo "  Error: $bench failed" >&2
        FAILED=$((FAILED + 1))
        FAILED_NAMES+=("$bench")
        echo ""
        continue
    }

    comparisons_before=$TOTAL_BENCHMARKS

    # Parse Criterion output for performance changes
    # Criterion outputs lines like:
    #   <benchmark_name>  time:   [1.2345 µs 1.2500 µs 1.2678 µs]
    #                     change: [-2.3456% -1.2345% +0.1234%] (p = 0.12 < 0.05)
    #                     Performance has regressed.
    # The change line is `change: [lower point upper]`. The point estimate
    # (middle value) is compared against the threshold, not the upper bound
    # (Issue #2584). See docs/BENCHMARKS.md "Interpreting Results".
    # Criterion 0.8 signs negative values with U+2212 (not ASCII '-') and omits
    # the fractional part at 10000% or more, so both are accepted.
    bench_name=""
    previous_nonblank=""
    while IFS= read -r line; do
        if [[ "$line" =~ ^(.*[^[:space:]])[[:space:]]+time:[[:space:]]*\[ ]]; then
            bench_name="${BASH_REMATCH[1]}"
        elif [[ "$line" =~ ^[[:space:]]*time:[[:space:]]*\[ ]]; then
            # Criterion puts IDs longer than 23 characters on the preceding line.
            bench_name="$previous_nonblank"
        fi
        if [[ "$line" =~ change:[[:space:]]*\[ ]]; then
            if [[ ! "$line" =~ $CHANGE_RE ]]; then
                echo "Error: unparsable Criterion change line in suite '$bench': $line" >&2
                exit 1
            fi
            # Criterion prints negative values with U+2212; normalise to ASCII '-'.
            change="${BASH_REMATCH[3]//−/-}"
            TOTAL_BENCHMARKS=$((TOTAL_BENCHMARKS + 1))

            # Remove leading + for comparison
            change_num="${change#+}"

            # A malformed measurement would make `bc` error and leave `(( ))`
            # with an empty operand, so fail loud rather than miscompare.
            if ! benchmark_threshold::is_measurement "$change_num"; then
                echo "Error: unparsable benchmark change value '$change_num' in suite '$bench'" >&2
                exit 1
            fi

            # Check if it's a regression (positive change means slower)
            if (( $(echo "$change_num > $THRESHOLD" | bc -l) )); then
                REGRESSIONS=$((REGRESSIONS + 1))
                REGRESSION_DETAILS="${REGRESSION_DETAILS}  REGRESSION: ${bench_name:-$bench} changed by ${change}% (threshold: ${THRESHOLD}%)\n"
                echo "  REGRESSION: ${bench_name:-$bench} (${change}%)"
            elif (( $(echo "$change_num < -$THRESHOLD" | bc -l) )); then
                IMPROVEMENTS=$((IMPROVEMENTS + 1))
                echo "  Improved (${change}%)"
            else
                UNCHANGED=$((UNCHANGED + 1))
            fi
            bench_name=""
        fi
        if [[ "$line" =~ [^[:space:]] ]]; then
            previous_nonblank="$line"
        fi
    done <<< "$OUTPUT"

    # A suite that exited 0 but recorded no comparison (no GPU) is a documented skip.
    if [[ $TOTAL_BENCHMARKS -eq $comparisons_before ]]; then
        echo "  Skipped (no comparison recorded — e.g. no GPU available)"
        SKIPPED=$((SKIPPED + 1))
    fi

    echo ""
done

# ── Summary ──────────────────────────────────────────────────────────

echo "==============================="
echo "Summary"
echo "==============================="
echo "Total comparisons: $TOTAL_BENCHMARKS"
echo "Regressions:       $REGRESSIONS (exceeding ${THRESHOLD}% threshold)"
echo "Improvements:      $IMPROVEMENTS"
echo "Within threshold:  $UNCHANGED"
echo "Skipped suites:    $SKIPPED"
echo "Failed suites:     $FAILED"
echo ""

if [[ $REGRESSIONS -gt 0 ]]; then
    echo "REGRESSIONS DETECTED:"
    echo -e "$REGRESSION_DETAILS"
    echo ""
    echo "If these regressions are intentional, update the baseline:"
    echo "  ./benchmark_compare.sh --save-baseline"
fi

if [[ $FAILED -gt 0 ]]; then
    echo "Failed suites:" >&2
    for bench in "${FAILED_NAMES[@]}"; do
        echo "  - $bench" >&2
    done
    echo "Error: $FAILED benchmark suite(s) failed — no regression verdict can be given" >&2
fi

if [[ $REGRESSIONS -gt 0 ]] || [[ $FAILED -gt 0 ]]; then
    exit 1
fi

if [[ $TOTAL_BENCHMARKS -eq 0 ]]; then
    if [[ $SKIPPED -eq ${#BENCHMARKS[@]} ]]; then
        echo "Warning: All benchmark suites were skipped."
        echo "Ensure a GPU is available and baseline is saved."
    fi
    echo "No comparisons were recorded; no regression verdict."
    exit 0
fi

echo "No regressions detected."
exit 0
