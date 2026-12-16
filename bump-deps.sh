#!/bin/bash
set -euo pipefail

# bump-deps.sh — refresh dependencies on every PR (Issue #1156).
#
# Supply-chain quarantine policy:
#   * Internal deps under stSoftwareAU/* (e.g. NEAT-AI itself) advance to the
#     current release / Develop HEAD immediately, with no quarantine window.
#   * External deps (crates.io, GitHub Actions, etc.) bump to the latest
#     version published BEFORE the quarantine window — VIBE_BUMP_QUARANTINE_HOURS
#     hours ago (default 24h). This dodges fast-flagged supply-chain attacks.
#   * The window is enforced against the RESOLVED graph, not just the manifest
#     requirement strings: after `cargo update` the lockfile is diffed against
#     its pre-bump state and every in-quarantine change — transitive included —
#     is held back (Issue #1865). The lockfile is rolled back to its pre-bump
#     state and each out-of-window change re-applied one package at a time;
#     a change that drags in an in-quarantine package (e.g. one lockstep
#     wasm-bindgen / js-sys release) is deferred to a later run, not pinned
#     with `--precise`, which lockstep `=` requirements defeat (Issue #2202).
#     The run fails loud only if the bumped manifests cannot resolve at all
#     without an in-quarantine package. The same refresh and gate then run on
#     fuzz/Cargo.lock, which the root `cargo update` never touches (Issue
#     #2545); the run ends by confirming it with `quality/fuzz_lockfile.sh check`.
#   * The manifest gate covers EVERY tracked Cargo.toml (root and `fuzz/`) and
#     EVERY dependency table Cargo recognises — `[dependencies]`,
#     `[dev-dependencies]`, `[build-dependencies]`, their `[target.<spec>.*]`
#     forms and their `[<table>.<name>]` sub-tables (Issue #1908). A
#     build-dependency runs at compile time with the developer's privileges, so
#     an un-gated `[build-dependencies]` bump was the highest-value hole.
#   * This script — not ./quality.sh — is the only path that bumps dependencies.
#     The pre-commit quality gate verifies the tree and never mutates it.
#
# Audit gate: after bumping, `cargo deny check` must pass; any new advisory
# fails the run. The Vibe Coder worker reverts the bump on non-zero exit. A
# missing cargo-deny is a hard failure (exit 9), not a skip — the gate is the
# only reader of deny.toml, so skipping it silently passed the licence, ban and
# dependency-source policy (Issue #1870).
#
# Lockfile integrity: after Cargo.toml mutations we run `cargo update` and
# then `cargo check --locked` to ensure the lockfile matches the registry.
# fuzz/Cargo.lock gets the same `cargo update` refresh and quarantine gate
# (Issue #2545), and the run ends with `quality/fuzz_lockfile.sh check`, which
# runs `cargo metadata --locked` on the fuzz workspace.
#
# Usage:
#   ./bump-deps.sh                  # bump deps, run audit gate
#   ./bump-deps.sh --dry-run        # report planned bumps; do not modify files
#   ./bump-deps.sh --no-network     # skip crates.io lookups (offline mode)
#   ./bump-deps.sh --print-config   # print effective configuration and exit
#   ./bump-deps.sh --list-internal-deps
#                                   # list any stSoftwareAU/* deps and exit
#   ./bump-deps.sh --help           # show this help
#
# Environment:
#   VIBE_BUMP_QUARANTINE_HOURS  external-dep quarantine window (default 24)
#
# Exit codes:
#   0   clean (or no-op)
#   9   cargo-deny is not installed — the audit gate cannot run
#   non-zero  bump rejected (audit failed, lockfile mismatch, invalid input)

# ── Helper functions (sourceable for tests) ───────────────────────────

# bump_deps::is_quarantine_expired NOW_EPOCH PUBLISHED_EPOCH THRESHOLD_HOURS
# Returns 0 (success) when (NOW_EPOCH - PUBLISHED_EPOCH) >= THRESHOLD_HOURS
# hours, else 1. Both timestamps are epoch *seconds*: flooring each side to
# whole hours first discarded up to 59m59s from the published side and
# credited the same to now, so a 24h window could expire after 23h00m01s of
# real elapsed time (Issue #1909).
bump_deps::is_quarantine_expired() {
    local now="$1"
    local published="$2"
    local threshold_hours="$3"
    local elapsed=$(( now - published ))
    if (( elapsed >= threshold_hours * 3600 )); then
        return 0
    fi
    return 1
}

# bump_deps::list_internal_deps MANIFEST
# Print stSoftwareAU/* git deps from the given Cargo.toml on stdout, one per
# line. Empty output (and exit 0) means none found.
bump_deps::list_internal_deps() {
    local manifest="$1"
    if [[ ! -f "$manifest" ]]; then
        return 0
    fi
    # Look for git = "https://github.com/stSoftwareAU/...".
    grep -E 'git[[:space:]]*=[[:space:]]*"[^"]*stSoftwareAU/' "$manifest" || true
}

# bump_deps::validate_hours VALUE
# Exit 0 when VALUE is a non-negative decimal integer; exit 1 otherwise.
bump_deps::validate_hours() {
    local value="$1"
    if [[ "$value" =~ ^[0-9]+$ ]]; then
        return 0
    fi
    return 1
}

# bump_deps::extract_dep_versions MANIFEST
# Print `name<TAB>version` for every dependency requirement declared in
# MANIFEST, across every dependency table Cargo recognises (Issue #1908):
#
#   [dependencies]  [dev-dependencies]  [build-dependencies]
#   [target.<spec>.dependencies]  (and the dev-/build- variants)
#   [<table>.<name>] sub-tables, e.g. [build-dependencies.cc]
#
# Handles the inline forms
#     foo = "1.2.3"
#     foo = { version = "1.2.3", … }
# and the sub-table form
#     [dependencies.foo]
#     version = "1.2.3"
#
# Used to diff before/after states across a `cargo upgrade` run so we can
# revert any bump that lands inside the quarantine window (Issue #1234).
# Only `[dependencies]` and `[dev-dependencies]` were parsed before, so a
# `[build-dependencies]` bump — code that runs at compile time — was never
# age-checked (Issue #1908).
bump_deps::extract_dep_versions() {
    local manifest="$1"
    if [[ ! -f "$manifest" ]]; then
        return 0
    fi
    awk '
        # A table header switches state: inline dependency table, named
        # dependency sub-table, or neither.
        /^[[:space:]]*\[/ {
            in_deps = 0
            sub_name = ""
            hdr = $0
            sub(/[[:space:]]*#.*/, "", hdr)
            sub(/^[[:space:]]*\[[[:space:]]*/, "", hdr)
            sub(/[[:space:]]*\][[:space:]]*$/, "", hdr)
            if (hdr ~ /^(dependencies|dev-dependencies|build-dependencies)(\.|$)/ || hdr ~ /^target\./) {
                if (hdr ~ /(^|\.)(dependencies|dev-dependencies|build-dependencies)$/) {
                    in_deps = 1
                } else if (match(hdr, /(^|\.)(dependencies|dev-dependencies|build-dependencies)\./)) {
                    candidate = substr(hdr, RSTART + RLENGTH)
                    gsub(/"/, "", candidate)
                    # A single key only — anything else is a deeper table.
                    if (candidate ~ /^[A-Za-z0-9_-]+$/) {
                        sub_name = candidate
                    }
                }
            }
            next
        }
        in_deps && /^[[:space:]]*[A-Za-z0-9_.-]+[[:space:]]*=/ {
            # Strip trailing comment.
            line = $0
            sub(/[[:space:]]*#.*/, "", line)
            # Capture name (before =).
            name = line
            sub(/[[:space:]]*=.*/, "", name)
            gsub(/^[[:space:]]+|[[:space:]]+$/, "", name)
            # Capture the first quoted string after "version" if present,
            # otherwise the first quoted string after =.
            rest = line
            sub(/^[^=]*=[[:space:]]*/, "", rest)
            version = ""
            if (match(rest, /version[[:space:]]*=[[:space:]]*"[^"]+"/)) {
                seg = substr(rest, RSTART, RLENGTH)
                match(seg, /"[^"]+"/)
                version = substr(seg, RSTART + 1, RLENGTH - 2)
            } else if (match(rest, /"[^"]+"/)) {
                version = substr(rest, RSTART + 1, RLENGTH - 2)
            }
            if (version != "") {
                printf "%s\t%s\n", name, version
            }
            next
        }
        sub_name != "" && /^[[:space:]]*version[[:space:]]*=/ {
            line = $0
            sub(/[[:space:]]*#.*/, "", line)
            if (match(line, /"[^"]+"/)) {
                printf "%s\t%s\n", sub_name, substr(line, RSTART + 1, RLENGTH - 2)
                # Only the first version key in the sub-table counts.
                sub_name = ""
            }
            next
        }
    ' "$manifest"
}

# bump_deps::list_manifests ROOT
# Print the absolute path of every tracked Cargo.toml under ROOT, one per
# line, sorted. `git ls-files` is preferred so untracked scratch manifests
# and vendored copies under target/ stay out; a non-git tree falls back to
# `find`. The gate hardcoded the root manifest before, so `fuzz/Cargo.toml`
# was never age-checked (Issue #1908). A root that cannot be entered returns 1;
# a readable root with no manifests returns 0 and prints nothing (Issue #1974).
bump_deps::list_manifests() {
    local root="$1"
    local found="" rel
    if command -v git >/dev/null 2>&1 && git -C "$root" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
        found="$(git -C "$root" ls-files -- 'Cargo.toml' '*/Cargo.toml' 2>/dev/null || true)"
    fi
    if [[ -z "$found" ]]; then
        # A failed `cd` aborts loudly: collapsing an unreadable root to "no
        # manifests" left the quarantine gate age-checking nothing while still
        # reporting success (Issue #1974). Only a find/sed hiccup is tolerated.
        if ! found="$(
            cd "$root" || exit 3
            find . -name Cargo.toml -not -path './target/*' 2>/dev/null | sed 's|^\./||' || true
        )"; then
            echo "ERROR: cannot enter $root to enumerate Cargo.toml manifests" >&2
            return 1
        fi
    fi
    if [[ -z "$found" ]]; then
        return 0
    fi
    while IFS= read -r rel; do
        [[ -z "$rel" ]] && continue
        printf '%s/%s\n' "$root" "$rel"
    done < <(printf '%s\n' "$found" | LC_ALL=C sort)
}

# bump_deps::snapshot_key MANIFEST ROOT
# Print a filesystem-safe key naming MANIFEST's before/after snapshot files
# (`fuzz/Cargo.toml` → `fuzz_Cargo.toml`).
bump_deps::snapshot_key() {
    local rel="${1#"$2"/}"
    printf '%s' "${rel//\//_}"
}

# bump_deps::compute_changed_deps BEFORE AFTER
# Given two `name<TAB>version` listings (BEFORE and AFTER, both file
# paths), print `name<TAB>old<TAB>new` for every dep whose version
# differs between the two files. Skips entries that disappear or appear
# (those are not version bumps).
bump_deps::compute_changed_deps() {
    local before="$1"
    local after="$2"
    awk -F '\t' '
        NR == FNR { old[$1] = $2; next }
        ($1 in old) && (old[$1] != $2) { printf "%s\t%s\t%s\n", $1, old[$1], $2 }
    ' "$before" "$after"
}

# bump_deps::extract_lock_versions LOCKFILE
# Print `name<TAB>version` for external [[package]] entries in LOCKFILE — direct
# and transitive alike. The manifest gate only sees top-level requirement
# strings, so this is the only view that covers the resolved graph an
# attacker actually pivots through (Issue #1865).
bump_deps::extract_lock_versions() {
    local lockfile="$1"
    if [[ ! -f "$lockfile" ]]; then
        return 0
    fi
    awk '
        function emit() {
            # Only source-proven first-party GitHub repositories bypass the
            # external publication-age gate. Similar hosts/owners do not.
            if (name != "" && version != "" &&
                pkg_source !~ /^git[+]https:\/\/github[.]com\/stSoftwareAU\/[A-Za-z0-9_.-]+([?][^#]*)?#[A-Fa-f0-9]+$/) {
                printf "%s\t%s\n", name, version
            }
            name = ""; version = ""; pkg_source = ""
        }
        /^\[\[package\]\]/ { emit(); in_pkg = 1; next }
        /^\[/ { emit(); in_pkg = 0; next }
        in_pkg && /^(name|version|source)[[:space:]]*=/ {
            if (match($0, /"[^"]+"/)) {
                value = substr($0, RSTART + 1, RLENGTH - 2)
                if ($0 ~ /^name[[:space:]]*=/) name = value
                else if ($0 ~ /^version[[:space:]]*=/) version = value
                else pkg_source = value
            }
        }
        END { emit() }
    ' "$lockfile"
}

# bump_deps::compute_new_deps BEFORE AFTER
# Given two `name<TAB>version` listings, print `name<TAB>version` for every
# package present in AFTER but absent from BEFORE. A newly-pulled transitive
# package cannot be "reverted" to an earlier version, so it is age-checked
# separately (Issue #1865).
bump_deps::compute_new_deps() {
    local before="$1"
    local after="$2"
    awk -F '\t' '
        NR == FNR { old[$1] = $2; next }
        !($1 in old) { printf "%s\t%s\n", $1, $2 }
    ' "$before" "$after"
}

# bump_deps::plan_lock_quarantine BEFORE AFTER NOW_EPOCH WINDOW_HOURS
# Age-check every lockfile change between the BEFORE and AFTER listings
# (both `name<TAB>version` files) and print one verdict line per package
# that must not be accepted:
#
#   revert<TAB>name<TAB>old<TAB>new<TAB>age    pin back to the old version
#   block<TAB>name<TAB>-<TAB>new<TAB>age       new package, cannot pin back
#
# `age` is either "<N>h" or "unknown". Packages published outside the
# window produce no output. Unknown publish times fail closed: a version we
# cannot date is never confirmed safe, so it is treated as in-quarantine.
bump_deps::plan_lock_quarantine() {
    local before="$1"
    local after="$2"
    local now_epoch="$3"
    local window="$4"
    local name old new pub_epoch

    while IFS=$'\t' read -r name old new; do
        [[ -z "$name" ]] && continue
        pub_epoch="$(bump_deps::fetch_publish_epoch "$name" "$new" || true)"
        if [[ -z "$pub_epoch" ]]; then
            printf 'revert\t%s\t%s\t%s\tunknown\n' "$name" "$old" "$new"
            continue
        fi
        if ! bump_deps::is_quarantine_expired "$now_epoch" "$pub_epoch" "$window"; then
            printf 'revert\t%s\t%s\t%s\t%sh\n' "$name" "$old" "$new" "$(( (now_epoch - pub_epoch) / 3600 ))"
        fi
    done < <(bump_deps::compute_changed_deps "$before" "$after")

    while IFS=$'\t' read -r name new; do
        [[ -z "$name" ]] && continue
        pub_epoch="$(bump_deps::fetch_publish_epoch "$name" "$new" || true)"
        if [[ -z "$pub_epoch" ]]; then
            printf 'block\t%s\t-\t%s\tunknown\n' "$name" "$new"
            continue
        fi
        if ! bump_deps::is_quarantine_expired "$now_epoch" "$pub_epoch" "$window"; then
            printf 'block\t%s\t-\t%s\t%sh\n' "$name" "$new" "$(( (now_epoch - pub_epoch) / 3600 ))"
        fi
    done < <(bump_deps::compute_new_deps "$before" "$after")
}

# bump_deps::fetch_publish_epoch NAME VERSION
# Query crates.io for the publish time of NAME@VERSION. Print the epoch
# seconds on stdout on success; print nothing and return non-zero on
# failure. The result is cached per-invocation in $BUMP_DEPS_CACHE_DIR
# (if exported) to keep retries cheap.
bump_deps::fetch_publish_epoch() {
    local name="$1"
    local version="$2"
    local url="https://crates.io/api/v1/crates/${name}/${version}"
    # Test seam: when BUMP_DEPS_TEST_FIXTURE is set, read the canned
    # response from $BUMP_DEPS_TEST_FIXTURE/<name>-<version>.json
    # instead of hitting the network. Keeps unit tests hermetic.
    local body
    if [[ -n "${BUMP_DEPS_TEST_FIXTURE:-}" ]]; then
        local fixture="$BUMP_DEPS_TEST_FIXTURE/${name}-${version}.json"
        if [[ ! -f "$fixture" ]]; then
            return 1
        fi
        body="$(cat "$fixture")"
    else
        if ! command -v curl >/dev/null 2>&1; then
            return 1
        fi
        # User-Agent is mandatory for crates.io; identify the tool.
        body="$(curl --silent --fail \
            --max-time 15 \
            -H 'User-Agent: bump-deps.sh (stSoftwareAU/NEAT-AI-Discovery; Issue #1234)' \
            "$url" 2>/dev/null || true)"
    fi
    if [[ -z "$body" ]]; then
        return 1
    fi
    # Extract `"created_at":"2025-01-15T03:45:12.345678+00:00"` without
    # depending on jq.
    local iso
    # Use POSIX BRE only — `\+` is not portable across GNU and BSD sed.
    iso="$(printf '%s' "$body" \
        | sed -n 's/.*"version"[[:space:]]*:[[:space:]]*{[^}]*"created_at"[[:space:]]*:[[:space:]]*"\([^"][^"]*\)".*/\1/p' \
        | head -n 1)"
    if [[ -z "$iso" ]]; then
        # Fall back to the first created_at anywhere in the body.
        iso="$(printf '%s' "$body" \
            | sed -n 's/.*"created_at"[[:space:]]*:[[:space:]]*"\([^"][^"]*\)".*/\1/p' \
            | head -n 1)"
    fi
    if [[ -z "$iso" ]]; then
        return 1
    fi
    # Drop sub-second + zone-offset suffix for portability; keep "YYYY-MM-DDTHH:MM:SS".
    local trimmed
    trimmed="$(printf '%s' "$iso" | sed -E 's/(\.[0-9]+)?([+-][0-9:]+|Z)?$//')"
    local epoch=""
    # GNU date: -d ISO works directly. BSD/macOS date: needs explicit format.
    if epoch="$(date -u -d "$trimmed" +%s 2>/dev/null)"; then
        :
    elif epoch="$(date -u -j -f "%Y-%m-%dT%H:%M:%S" "$trimmed" +%s 2>/dev/null)"; then
        :
    else
        return 1
    fi
    printf '%s' "$epoch"
}

# bump_deps::revert_dep_line MANIFEST NAME OLD_VERSION
# Restore the version string of NAME in MANIFEST to OLD_VERSION. Rewrites
# the first inline declaration of NAME in any dependency table, or the
# first `version = …` key inside a matching `[<table>.NAME]` sub-table
# (Issue #1908).
bump_deps::revert_dep_line() {
    local manifest="$1"
    local name="$2"
    local old="$3"
    local tmp
    tmp="$(mktemp)"
    # Match either `name = "X.Y.Z"` or `name = { … version = "X.Y.Z" … }`
    # and rewrite only the first quoted version string on that line.
    awk -v target="$name" -v new_v="$old" '
        BEGIN { done = 0; in_sub = 0 }
        /^[[:space:]]*\[/ {
            in_sub = 0
            hdr = $0
            sub(/[[:space:]]*#.*/, "", hdr)
            sub(/^[[:space:]]*\[[[:space:]]*/, "", hdr)
            sub(/[[:space:]]*\][[:space:]]*$/, "", hdr)
            if (match(hdr, /(^|\.)(dependencies|dev-dependencies|build-dependencies)\./)) {
                candidate = substr(hdr, RSTART + RLENGTH)
                gsub(/"/, "", candidate)
                if (candidate == target) {
                    in_sub = 1
                }
            }
            print
            next
        }
        {
            if (!done) {
                # Anchor at column 0; allow optional whitespace before =.
                pattern = "^[[:space:]]*" target "[[:space:]]*="
                if ($0 ~ pattern || (in_sub && $0 ~ /^[[:space:]]*version[[:space:]]*=/)) {
                    # Prefer rewriting `version = "…"` if present.
                    if (match($0, /version[[:space:]]*=[[:space:]]*"[^"]+"/)) {
                        seg = substr($0, RSTART, RLENGTH)
                        new_seg = seg
                        sub(/"[^"]+"/, "\"" new_v "\"", new_seg)
                        $0 = substr($0, 1, RSTART - 1) new_seg substr($0, RSTART + RLENGTH)
                    } else if (match($0, /"[^"]+"/)) {
                        seg = substr($0, RSTART, RLENGTH)
                        new_seg = "\"" new_v "\""
                        $0 = substr($0, 1, RSTART - 1) new_seg substr($0, RSTART + RLENGTH)
                    }
                    done = 1
                }
            }
            print
        }
    ' "$manifest" > "$tmp"
    mv "$tmp" "$manifest"
}

# bump_deps::apply_manifest_quarantine MANIFEST BEFORE AFTER NOW_EPOCH WINDOW
# Age-check every requirement change in MANIFEST between the BEFORE and
# AFTER listings (both `name<TAB>version` files), revert the bumps that land
# inside the window, and print one verdict line per changed dependency:
#
#   keep<TAB>name<TAB>old<TAB>new<TAB>age      published outside the window
#   revert<TAB>name<TAB>old<TAB>new<TAB>age    reverted to the old version
#
# `age` is either "<N>h" or "unknown". An unknown publish time fails closed:
# a version we cannot date is never confirmed safe. A revert that does not
# actually rewrite the manifest returns 1 — a gate that cannot enforce the
# window must fail loud, not report a clean run (Issue #1908).
bump_deps::apply_manifest_quarantine() {
    local manifest="$1"
    local before="$2"
    local after="$3"
    local now_epoch="$4"
    local window="$5"
    local name old new pub_epoch age survivor

    while IFS=$'\t' read -r name old new; do
        [[ -z "$name" ]] && continue
        pub_epoch="$(bump_deps::fetch_publish_epoch "$name" "$new" || true)"
        if [[ -n "$pub_epoch" ]]; then
            if bump_deps::is_quarantine_expired "$now_epoch" "$pub_epoch" "$window"; then
                printf 'keep\t%s\t%s\t%s\t%sh\n' "$name" "$old" "$new" "$(( (now_epoch - pub_epoch) / 3600 ))"
                continue
            fi
            age="$(( (now_epoch - pub_epoch) / 3600 ))h"
        else
            age="unknown"
        fi
        bump_deps::revert_dep_line "$manifest" "$name" "$old"
        # Positively confirm the rewrite landed: a silent no-op would leave
        # the in-quarantine version in the tree and still look clean.
        survivor="$(bump_deps::extract_dep_versions "$manifest" \
            | awk -F '\t' -v n="$name" -v v="$new" '$1 == n && $2 == v')"
        if [[ -n "$survivor" ]]; then
            echo "ERROR: could not revert $name to $old in $manifest — refusing to accept an in-quarantine dependency" >&2
            return 1
        fi
        printf 'revert\t%s\t%s\t%s\t%s\n' "$name" "$old" "$new" "$age"
    done < <(bump_deps::compute_changed_deps "$before" "$after")
}

# bump_deps::current_epoch
# Print current epoch seconds. Exists so tests can stub via the
# BUMP_DEPS_NOW_EPOCH override.
bump_deps::current_epoch() {
    if [[ -n "${BUMP_DEPS_NOW_EPOCH:-}" ]]; then
        printf '%s' "$BUMP_DEPS_NOW_EPOCH"
    else
        date -u +%s
    fi
}

# bump_deps::require_cargo_deny
# Return 0 when cargo-deny is on PATH; otherwise print an error and return 1.
# The audit gate is the only check that reads deny.toml, so a missing tool must
# fail the run — skipping it silently passed the licence, ban and
# dependency-source policy on any host without cargo-deny (Issue #1870).
bump_deps::require_cargo_deny() {
    if command -v cargo-deny >/dev/null 2>&1; then
        return 0
    fi
    echo "ERROR: cargo-deny not installed — the audit gate cannot run and must not be skipped" >&2
    echo "       Install it: cargo install --locked cargo-deny" >&2
    return 1
}

# bump_deps::describe_deny_failure LOG_PATH
# Print why `cargo deny check` rejected the tree, read from its log.
#
# The gate used to report the first `<name> vX.Y.Z` token in the log as "the
# offending crate", but cargo-deny prints an inclusion graph and yanked /
# duplicate warnings *before* the failing diagnostic, so that token was almost
# always an innocent bystander: a stale `ignore` in deny.toml was reported as
# "offending crate: getrandom v0.2.17", sending three consecutive triage
# attempts after a crate that had nothing to do with the failure (Issue #2054).
#
# Report what cargo-deny actually said instead — which checks failed, the
# diagnostic headlines, and the file location each one points at. When the log
# carries nothing recognisable, say so rather than naming a crate at random.
bump_deps::describe_deny_failure() {
    local log="${1:-}"
    if [[ -z "$log" || ! -r "$log" ]]; then
        echo "cargo deny check rejected the tree; its log could not be read"
        return 0
    fi

    local failed diagnostics locations
    # Summary line, e.g. `advisories FAILED, bans ok, licenses ok, sources ok`.
    failed="$(grep -oE '(advisories|bans|licenses|sources) FAILED' "$log" \
        | sed 's/ FAILED$//' | sort -u | tr '\n' ',' | sed 's/,$//')" || failed=""
    # Diagnostic headlines, e.g. `error[advisory-not-detected]: <summary>`.
    diagnostics="$(grep -E '^error(\[[^]]*\])?:' "$log" | sort -u | head -5)" || diagnostics=""
    # The `path:line:col` cargo-deny prints directly beneath each *error*
    # diagnostic. Anchoring on the error keeps a `warning[yanked]` location out
    # of the report — it is not why the gate failed.
    locations="$(grep -A2 -E '^error(\[[^]]*\])?:' "$log" | grep -F '┌─' \
        | sed -E 's/.*┌─[[:space:]]*//' | sort -u | head -5)" || locations=""

    if [[ -n "$failed" ]]; then
        echo "failing checks: $failed"
    fi
    if [[ -n "$diagnostics" ]]; then
        printf '%s\n' "$diagnostics"
    fi
    if [[ -n "$locations" ]]; then
        while IFS= read -r LOCATION_LINE; do
            [[ -z "$LOCATION_LINE" ]] && continue
            echo "at: $LOCATION_LINE"
        done <<< "$locations"
    fi
    if [[ -z "$failed" && -z "$diagnostics" ]]; then
        echo "cargo deny check rejected the tree; see its output above"
    fi
    return 0
}

# bump_deps::list_lock_removals BEFORE AFTER
# Print `name<TAB>old<TAB>new` for every name@old pair in BEFORE that AFTER no
# longer carries. `new` lists AFTER's versions of that name absent from BEFORE
# (comma-separated), or `-` when the package was dropped. The diff is by
# (name, version) pair, so a crate locked at several versions is not confused.
bump_deps::list_lock_removals() {
    { cat -- "$1"; echo '@@'; cat -- "$2"; echo '@@'; cat -- "$1"; } | awk -F '\t' '
        $0 == "@@" { part++; next }
        part == 0 { before[$1 "\t" $2] = 1; next }
        part == 1 {
            after[$1 "\t" $2] = 1
            if (!(($1 "\t" $2) in before)) {
                # Build the value first: awk creates added[$1] before the RHS runs.
                joined = ($1 in added) ? added[$1] "," $2 : $2
                added[$1] = joined
            }
            next
        }
        !(($1 "\t" $2) in after) {
            printf "%s\t%s\t%s\n", $1, $2, (($1 in added) ? added[$1] : "-")
        }
    '
}

# bump_deps::describe_lock_plan PLAN
# Render plan_lock_quarantine output as `name@version(age) …` for messages.
bump_deps::describe_lock_plan() {
    printf '%s\n' "$1" | awk -F '\t' 'NF >= 5 { printf "%s%s@%s(%s)", sep, $2, $4, $5; sep = " " }'
}

# bump_deps::reapply_safe_lock_changes MANIFEST PRISTINE_LOCK BEFORE NOW_EPOCH WINDOW_HOURS
# Enforce the quarantine window on the lockfile beside MANIFEST after a
# `cargo update` (Issue #2202). BEFORE is the `name<TAB>version` listing of
# PRISTINE_LOCK, the lockfile as it stood before the refresh.
#
# Pinning one package back with `cargo update --precise` cannot work for
# crates released in lockstep with exact `=` requirements (wasm-bindgen,
# js-sys, web-sys, wasm-bindgen-futures): the pin conflicts with a partner
# that still requires the new version, so the gate failed on every run. This
# restores PRISTINE_LOCK and re-applies each out-of-window change one package
# at a time with `cargo update -p name@old`, rolling a step back whenever it
# fails or drags an in-quarantine package in. Packages a lone step cannot move
# (exact-pinned lockstep partners) are then re-applied together in one step.
# Prints one line per package:
#
#   pinned<TAB>name<TAB>old<TAB>new<TAB>age      in-window version held back
#   skipped<TAB>name<TAB>-<TAB>new<TAB>age       in-window new package left out
#   kept<TAB>name<TAB>old<TAB>new                safe change re-applied
#   rejected<TAB>name<TAB>old<TAB>new<TAB>why    safe change that cannot land
#
# Prints nothing and leaves the lockfile untouched when nothing is in the
# window. Returns non-zero when the bumped manifests cannot resolve at all
# without an in-quarantine package — that bump is never accepted silently.
bump_deps::reapply_safe_lock_changes() {
    local work status=0
    work="$(mktemp -d)" || return 1
    bump_deps::reapply_safe_lock_changes_in "$work" "$@" || status=$?
    rm -rf -- "$work"
    return "$status"
}

# Worker for reapply_safe_lock_changes; WORK is its scratch directory. Every
# step checks its own status — errexit does not apply under `||` or `$(…)`.
bump_deps::reapply_safe_lock_changes_in() {
    local work="$1"
    local manifest="$2"
    local pristine="$3"
    local before="$4"
    local now_epoch="$5"
    local window="$6"
    local lockfile plan verdict name old new age reason

    lockfile="$(dirname -- "$manifest")/Cargo.lock"
    bump_deps::extract_lock_versions "$lockfile" > "$work/after" || return 1
    plan="$(bump_deps::plan_lock_quarantine "$before" "$work/after" "$now_epoch" "$window")" || return 1
    if [[ -z "$plan" ]]; then
        return 0
    fi

    while IFS=$'\t' read -r verdict name old new age; do
        case "$verdict" in
            revert) printf 'pinned\t%s\t%s\t%s\t%s\n' "$name" "$old" "$new" "$age" ;;
            block) printf 'skipped\t%s\t-\t%s\t%s\n' "$name" "$new" "$age" ;;
            *)
                echo "ERROR: unexpected lockfile quarantine verdict '$verdict' for '$name'" >&2
                return 1
                ;;
        esac
    done <<< "$plan"
    printf '%s\n' "$plan" | cut -f2 | sort -u > "$work/quarantined" || return 1
    bump_deps::list_lock_removals "$before" "$work/after" > "$work/removals" || return 1

    # Roll back to the pre-refresh lockfile, then resolve only what the bumped
    # manifests strictly require.
    if [[ -s "$pristine" ]]; then
        cp -- "$pristine" "$lockfile" || return 1
    else
        rm -f -- "$lockfile" || return 1
    fi
    if ! cargo update --workspace --manifest-path "$manifest" > "$work/cargo.log" 2>&1; then
        echo "ERROR: cargo update --workspace failed on the restored lockfile:" >&2
        tail -20 "$work/cargo.log" >&2
        return 1
    fi
    bump_deps::extract_lock_versions "$lockfile" > "$work/current" || return 1
    plan="$(bump_deps::plan_lock_quarantine "$before" "$work/current" "$now_epoch" "$window")" || return 1
    if [[ -n "$plan" ]]; then
        echo "ERROR: the bumped manifests cannot resolve without an in-quarantine package: $(bump_deps::describe_lock_plan "$plan")" >&2
        return 1
    fi

    while IFS=$'\t' read -r name old new; do
        [[ -z "$name" || "$new" == "-" ]] && continue
        grep -qxF -- "$name" "$work/quarantined" && continue
        # Already moved by a lockstep partner re-applied earlier.
        grep -qxF -- "$name"$'\t'"$old" "$work/current" || continue

        cp -- "$lockfile" "$work/step.lock" || return 1
        if ! cargo update --manifest-path "$manifest" -p "$name@$old" > "$work/cargo.log" 2>&1; then
            cp -- "$work/step.lock" "$lockfile" || return 1
            reason="$(grep -m1 '^error' "$work/cargo.log" | sed -E 's/^error(\[[^]]*\])?:[[:space:]]*//' || true)"
            printf 'rejected\t%s\t%s\t%s\tcargo update failed: %s\n' "$name" "$old" "$new" "${reason:-no error message}"
            continue
        fi
        bump_deps::extract_lock_versions "$lockfile" > "$work/next" || return 1
        # Age-check only this step's delta: every earlier step is already clean.
        plan="$(bump_deps::plan_lock_quarantine "$work/current" "$work/next" "$now_epoch" "$window")" || return 1
        if [[ -n "$plan" ]]; then
            cp -- "$work/step.lock" "$lockfile" || return 1
            printf 'rejected\t%s\t%s\t%s\tdrags in-quarantine %s\n' "$name" "$old" "$new" "$(bump_deps::describe_lock_plan "$plan")"
            continue
        fi
        mv -- "$work/next" "$work/current" || return 1
        # A lockstep crate whose exact-pinned partners stay locked does not
        # move on its own: cargo exits 0 without changing it.
        if grep -qxF -- "$name"$'\t'"$old" "$work/current"; then
            printf '%s\t%s\t%s\n' "$name" "$old" "$new" >> "$work/stuck"
            continue
        fi
        printf 'kept\t%s\t%s\t%s\n' "$name" "$old" "$new"
    done < "$work/removals"

    [[ -s "$work/stuck" ]] || return 0
    bump_deps::reapply_stuck_lock_changes "$work" "$manifest" "$lockfile" "$now_epoch" "$window"
}

# Re-apply every package the one-at-a-time pass could not move ($WORK/stuck)
# in a single `cargo update -p a@x -p b@y …`, so lockstep partners move
# together. A package still at its old version afterwards is held by a locked
# partner (typically an in-quarantine one) and is reported rejected.
# SIMPLE-ON-PURPOSE: one all-or-nothing step for every stuck family — upgrade when a clean family is regularly deferred because an unrelated stuck family drags an in-quarantine package in.
bump_deps::reapply_stuck_lock_changes() {
    local work="$1"
    local manifest="$2"
    local lockfile="$3"
    local now_epoch="$4"
    local window="$5"
    local name old new plan reason why=""
    local -a specs=()

    while IFS=$'\t' read -r name old new; do
        specs+=(-p "$name@$old")
    done < "$work/stuck"

    cp -- "$lockfile" "$work/step.lock" || return 1
    if ! cargo update --manifest-path "$manifest" "${specs[@]}" > "$work/cargo.log" 2>&1; then
        cp -- "$work/step.lock" "$lockfile" || return 1
        reason="$(grep -m1 '^error' "$work/cargo.log" | sed -E 's/^error(\[[^]]*\])?:[[:space:]]*//' || true)"
        why="lockstep cargo update failed: ${reason:-no error message}"
    else
        bump_deps::extract_lock_versions "$lockfile" > "$work/next" || return 1
        plan="$(bump_deps::plan_lock_quarantine "$work/current" "$work/next" "$now_epoch" "$window")" || return 1
        if [[ -n "$plan" ]]; then
            cp -- "$work/step.lock" "$lockfile" || return 1
            why="lockstep update drags in-quarantine $(bump_deps::describe_lock_plan "$plan")"
        else
            mv -- "$work/next" "$work/current" || return 1
        fi
    fi

    while IFS=$'\t' read -r name old new; do
        if [[ -n "$why" ]]; then
            printf 'rejected\t%s\t%s\t%s\t%s\n' "$name" "$old" "$new" "$why"
        elif grep -qxF -- "$name"$'\t'"$old" "$work/current"; then
            printf 'rejected\t%s\t%s\t%s\theld by a locked lockstep partner\n' "$name" "$old" "$new"
        else
            printf 'kept\t%s\t%s\t%s\n' "$name" "$old" "$new"
        fi
    done < "$work/stuck"
}

# bump_deps::gate_lock_refresh LABEL MANIFEST PRISTINE BEFORE NOW_EPOCH WINDOW_HOURS
# Apply the lockfile quarantine gate (Issues #1865, #2202) to the lockfile beside
# MANIFEST after `cargo update` has refreshed it, then re-diff that lockfile
# against BEFORE and fail if an in-quarantine package survived the rollback.
# PRISTINE and BEFORE are the lockfile and its `name<TAB>version` listing as
# they stood before the refresh. LABEL names the lockfile in messages:
# `Cargo.lock` for the root, `fuzz/Cargo.lock` for the fuzz workspace (Issue
# #2545).
#
# Prints the per-package verdicts, then an OK line, and returns 1 on any
# failure. Counts accumulate in the script-level LOCK_REVERTED, LOCK_REJECTED
# and QUARANTINED_DEPS, so call this directly, never inside `$(…)`.
bump_deps::gate_lock_refresh() {
    local label="$1"
    local manifest="$2"
    local pristine="$3"
    local before="$4"
    local now_epoch="$5"
    local window="$6"
    local lockfile reapply verdict pkg_name pkg_old pkg_new pkg_detail
    local after recheck held=0 deferred=0

    : "${LOCK_REVERTED:=0}"
    : "${LOCK_REJECTED:=0}"
    : "${QUARANTINED_DEPS:=}"
    lockfile="$(dirname -- "$manifest")/Cargo.lock"

    if ! reapply="$(bump_deps::reapply_safe_lock_changes "$manifest" "$pristine" "$before" "$now_epoch" "$window")"; then
        echo "ERROR: could not hold the lockfile outside the ${window}h quarantine window ($label) — refusing to accept an in-quarantine dependency" >&2
        echo "       Re-run ./bump-deps.sh once the window has elapsed." >&2
        return 1
    fi
    if [[ -n "$reapply" ]]; then
        while IFS=$'\t' read -r verdict pkg_name pkg_old pkg_new pkg_detail; do
            [[ -z "$verdict" ]] && continue
            case "$verdict" in
                pinned)
                    echo "   🚧 $pkg_name $pkg_old → $pkg_new (publish age $pkg_detail < ${window}h) — held back"
                    LOCK_REVERTED=$(( LOCK_REVERTED + 1 ))
                    held=$(( held + 1 ))
                    QUARANTINED_DEPS="${QUARANTINED_DEPS} ${pkg_name}@${pkg_new}(${pkg_detail},lock)"
                    ;;
                skipped)
                    echo "   ⛔ $pkg_name@$pkg_new is a NEW package published $pkg_detail ago — left out"
                    LOCK_REVERTED=$(( LOCK_REVERTED + 1 ))
                    held=$(( held + 1 ))
                    QUARANTINED_DEPS="${QUARANTINED_DEPS} ${pkg_name}@${pkg_new}(${pkg_detail},lock)"
                    ;;
                kept)
                    echo "   ✅ $pkg_name $pkg_old → $pkg_new re-applied"
                    ;;
                rejected)
                    echo "   ↩️  $pkg_name $pkg_old → $pkg_new deferred — $pkg_detail"
                    LOCK_REJECTED=$(( LOCK_REJECTED + 1 ))
                    deferred=$(( deferred + 1 ))
                    ;;
                *)
                    echo "ERROR: unrecognised quarantine verdict '$verdict' for $pkg_name" >&2
                    return 1
                    ;;
            esac
        done <<< "$reapply"
    fi

    # Confirm success positively: re-diff after the rollback and fail loud if any
    # in-quarantine package survived (absence of an error is not a pass).
    after="$(mktemp)" || return 1
    if ! bump_deps::extract_lock_versions "$lockfile" > "$after"; then
        rm -f -- "$after"
        return 1
    fi
    if ! recheck="$(bump_deps::plan_lock_quarantine "$before" "$after" "$now_epoch" "$window")"; then
        rm -f -- "$after"
        return 1
    fi
    rm -f -- "$after"
    if [[ -n "$recheck" ]]; then
        echo "ERROR: lockfile still contains in-quarantine packages after the rollback ($label):" >&2
        echo "$recheck" >&2
        return 1
    fi
    if [[ "$label" == "Cargo.lock" ]]; then
        echo "   lockfile quarantine gate OK (held back=$held, deferred=$deferred)"
    else
        echo "   $label quarantine gate OK (held back=$held, deferred=$deferred)"
    fi
    return 0
}

# bump_deps::refresh_fuzz_lock ROOT NOW_EPOCH WINDOW_HOURS
# Refresh and age-check fuzz/Cargo.lock (Issue #2545). The fuzz crate is its own
# workspace, so the root `cargo update` never touches its lockfile. After
# `cargo upgrade --compatible` raises a root requirement, fuzz/Cargo.lock goes
# stale and `cargo metadata --locked` fails. This restamps the crate's own
# version line, re-resolves the fuzz workspace, applies the same quarantine gate
# as the root lockfile, and confirms the result with
# quality/fuzz_lockfile.sh check. Returns 0 when there is no fuzz workspace.
bump_deps::refresh_fuzz_lock() {
    local root="$1"
    local now_epoch="$2"
    local window="$3"
    local work status=0
    work="$(mktemp -d)" || return 1
    bump_deps::refresh_fuzz_lock_in "$work" "$root" "$now_epoch" "$window" || status=$?
    rm -rf -- "$work"
    return "$status"
}

# Worker for refresh_fuzz_lock; WORK is its scratch directory. Every step
# checks its own status — errexit does not apply under `||` or `if`.
bump_deps::refresh_fuzz_lock_in() {
    local work="$1"
    local root="$2"
    local now_epoch="$3"
    local window="$4"
    local fuzz_manifest="$root/fuzz/Cargo.toml"
    local fuzz_lock="$root/fuzz/Cargo.lock"
    local script="$root/quality/fuzz_lockfile.sh"

    if [[ ! -f "$fuzz_manifest" || ! -f "$fuzz_lock" ]]; then
        return 0
    fi
    if [[ ! -f "$script" || ! -x "$script" ]]; then
        echo "ERROR: $script is missing or not executable — cannot refresh fuzz/Cargo.lock" >&2
        return 1
    fi
    # Restamp the crate's own version line first, so that line is not reported
    # as a changed package by the age check below.
    if ! "$script" sync "$root"; then
        echo "ERROR: could not restamp fuzz/Cargo.lock before the refresh (quality/fuzz_lockfile.sh sync failed)" >&2
        return 1
    fi
    cp -- "$fuzz_lock" "$work/pristine" || return 1
    bump_deps::extract_lock_versions "$fuzz_lock" > "$work/before" || return 1

    if ! cargo update --manifest-path "$fuzz_manifest" > "$work/cargo.log" 2>&1; then
        echo "ERROR: cargo update failed for $fuzz_manifest:" >&2
        tail -20 "$work/cargo.log" >&2
        return 1
    fi
    if ! bump_deps::gate_lock_refresh "fuzz/Cargo.lock" "$fuzz_manifest" "$work/pristine" "$work/before" "$now_epoch" "$window"; then
        return 1
    fi
    if ! "$script" check "$root"; then
        echo "ERROR: fuzz/Cargo.lock does not resolve under --locked after the refresh (quality/fuzz_lockfile.sh check failed)" >&2
        return 1
    fi
    return 0
}

# Advance immutable family release tags through the shared canonical helper.
# The caller snapshots locks first and applies the existing external quarantine
# and audit gates afterwards; no external dependency bypass is introduced.
bump_deps::refresh_family_pins() {
    (cd "$1" && ./scripts/family-pins.sh)
}

# When sourced by the test suite we stop before parsing arguments / running.
if [[ "${BUMP_DEPS_SOURCE_ONLY:-0}" == "1" ]]; then
    # shellcheck disable=SC2317  # `exit 0` is the fallback when not sourced.
    return 0 2>/dev/null || exit 0
fi

# ── Source cargo environment for non-login shells ─────────────────────

if [[ -f "$HOME/.cargo/env" ]]; then
    # shellcheck disable=SC1091
    source "$HOME/.cargo/env"
fi

# ── Configuration ─────────────────────────────────────────────────────

QUARANTINE_HOURS_RAW="${VIBE_BUMP_QUARANTINE_HOURS:-24}"
DRY_RUN=0
NO_NETWORK=0
ACTION="bump"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$SCRIPT_DIR"
CARGO_MANIFEST="$PROJECT_ROOT/Cargo.toml"

# ── Argument parsing ──────────────────────────────────────────────────

print_usage() {
    cat <<'USAGE'
Usage: ./bump-deps.sh [OPTIONS]

Refresh dependencies with audit-gated bumps. Designed to run before
quality.sh in the Vibe Coder worker.

Options:
  --dry-run               Report planned bumps without modifying files.
  --no-network            Skip crates.io lookups (offline; quarantine treated
                          as "do not bump" for affected deps). The lockfile
                          refresh is skipped too — a re-resolve cannot be
                          age-checked without the registry (Issue #1865).
  --print-config          Print effective configuration and exit.
  --list-internal-deps    List stSoftwareAU/* internal deps and exit.
  -h, --help              Show this help and exit.

Environment:
  VIBE_BUMP_QUARANTINE_HOURS  External-dep quarantine window in hours
                              (default 24). New external versions younger
                              than this window are skipped.

Exit codes:
  0  clean (or no-op)
  8  bump rejected — the lockfile could not be held outside the quarantine
     window (the bumped manifests need an in-quarantine package, or the
     rollback failed). In-window lockfile changes are otherwise held back
     and the run continues (Issue #2202).
  9  cargo-deny is not installed — the audit gate cannot run and is never
     skipped (install: cargo install --locked cargo-deny).
  *  bump rejected — audit failure, lockfile drift, or bad input.
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            print_usage
            exit 0
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --no-network)
            NO_NETWORK=1
            shift
            ;;
        --print-config)
            ACTION="print-config"
            shift
            ;;
        --list-internal-deps)
            ACTION="list-internal-deps"
            shift
            ;;
        *)
            echo "Unknown option: $1" >&2
            print_usage >&2
            exit 2
            ;;
    esac
done

# Validate quarantine hours (after parsing so --help still works).
if ! bump_deps::validate_hours "$QUARANTINE_HOURS_RAW"; then
    echo "ERROR: VIBE_BUMP_QUARANTINE_HOURS must be a non-negative integer (got: $QUARANTINE_HOURS_RAW)" >&2
    exit 2
fi
QUARANTINE_HOURS="$QUARANTINE_HOURS_RAW"

# ── Action: --print-config ────────────────────────────────────────────

if [[ "$ACTION" == "print-config" ]]; then
    echo "bump-deps configuration"
    echo "  quarantine_hours = $QUARANTINE_HOURS"
    echo "  dry_run          = $DRY_RUN"
    echo "  no_network       = $NO_NETWORK"
    echo "  project_root     = $PROJECT_ROOT"
    if [[ -f "$CARGO_MANIFEST" ]]; then
        echo "  Cargo.toml       = present"
    else
        echo "  Cargo.toml       = absent"
    fi
    # Every tracked manifest is age-checked, not just the root one (Issue #1908).
    echo "  gated_manifests  ="
    while IFS= read -r MANIFEST_PATH; do
        [[ -z "$MANIFEST_PATH" ]] && continue
        echo "    - ${MANIFEST_PATH#"$PROJECT_ROOT"/}"
    done <<< "$(bump_deps::list_manifests "$PROJECT_ROOT")"
    exit 0
fi

# ── Action: --list-internal-deps ──────────────────────────────────────

if [[ "$ACTION" == "list-internal-deps" ]]; then
    INTERNAL_DEPS="$(bump_deps::list_internal_deps "$CARGO_MANIFEST")"
    if [[ -z "$INTERNAL_DEPS" ]]; then
        echo "0 internal deps (no stSoftwareAU/* git dependencies in $CARGO_MANIFEST)"
        exit 0
    fi
    echo "Internal deps (stSoftwareAU/*):"
    echo "$INTERNAL_DEPS"
    exit 0
fi

# ── Action: bump (default) ────────────────────────────────────────────

echo "🔄 bump-deps.sh — refresh dependencies"
echo "   quarantine_hours = $QUARANTINE_HOURS"
echo "   dry_run          = $DRY_RUN"
echo "   no_network       = $NO_NETWORK"
# Offline is a mode of the whole run, so it is reported before any
# tool-availability branch. The notice used to sit inside the cargo-upgrade
# branch, so a host without cargo-edit never logged that the run was offline
# (Issue #1994).
if [[ "$NO_NETWORK" -eq 1 ]]; then
    echo "   --no-network set: offline run — skipping network lookups; all new versions are treated as inside quarantine."
fi
echo ""

# ── Temp files ────────────────────────────────────────────────────────
# Every temp path is allocated with mktemp (Issue #1910). Fixed, predictable
# log names under the shared temp directory collided between concurrent runs
# on a build host — two of them are read back to decide what to report, so a
# stale or foreign file yielded a wrong verdict — and a pre-created symlink at
# a predictable name captured this script's redirects. A single EXIT trap
# removes them all, on the success and the failure path alike.
LOCK_BEFORE="$(mktemp)"
LOCK_PRISTINE="$(mktemp)"
UPGRADE_LOG="$(mktemp)"
CHECK_LOG="$(mktemp)"
DENY_LOG="$(mktemp)"
SNAPSHOT_DIR="$(mktemp -d)"

# shellcheck disable=SC2317,SC2329  # invoked indirectly by the EXIT/INT/TERM
# trap. SC2317 is the pre-0.10 spelling of the same "unreachable" note.
bump_deps::cleanup_temp_files() {
    rm -rf -- \
        "$LOCK_BEFORE" "$LOCK_PRISTINE" "$UPGRADE_LOG" "$CHECK_LOG" "$DENY_LOG" \
        "$SNAPSHOT_DIR"
}
trap bump_deps::cleanup_temp_files EXIT INT TERM

# Snapshot the resolved graph BEFORE any mutation so phase 3 can age-check
# every lockfile change — including transitive packages the manifest gate
# never sees (Issue #1865).
CARGO_LOCK="$PROJECT_ROOT/Cargo.lock"
bump_deps::extract_lock_versions "$CARGO_LOCK" > "$LOCK_BEFORE"
# Keep the pre-bump lockfile itself: phase 3a rolls back to it (Issue #2202).
if [[ -f "$CARGO_LOCK" ]]; then
    cp -- "$CARGO_LOCK" "$LOCK_PRISTINE"
fi

# Phase 1: internal deps.
INTERNAL_DEPS="$(bump_deps::list_internal_deps "$CARGO_MANIFEST")"
INTERNAL_COUNT=0
if [[ -n "$INTERNAL_DEPS" ]]; then
    INTERNAL_COUNT=$(printf "%s\n" "$INTERNAL_DEPS" | wc -l | tr -d ' ')
    echo "📦 Internal deps detected: $INTERNAL_COUNT (advance immediately, no quarantine)"
    echo "$INTERNAL_DEPS"
    if [[ "$DRY_RUN" -eq 0 && "$NO_NETWORK" -eq 0 ]]; then
        bump_deps::refresh_family_pins "$PROJECT_ROOT"
    fi
else
    echo "📦 Internal deps: none (no stSoftwareAU/* git deps in Cargo.toml)"
fi
echo ""

# Phase 2: external Cargo deps.
EXTERNAL_BUMPED=0
EXTERNAL_REVERTED=0
EXTERNAL_PLAN=""
QUARANTINED_DEPS=""
GATED_MANIFESTS=""
if [[ -f "$CARGO_MANIFEST" ]]; then
    if ! command -v cargo >/dev/null 2>&1; then
        echo "ERROR: cargo not found on PATH" >&2
        exit 3
    fi
    # Age-check every tracked manifest, not just the root one (Issue #1908).
    GATED_MANIFESTS="$(bump_deps::list_manifests "$PROJECT_ROOT")"
    if [[ -z "$GATED_MANIFESTS" ]]; then
        echo "ERROR: no tracked Cargo.toml found under $PROJECT_ROOT — the quarantine gate cannot run" >&2
        exit 2
    fi
    echo "🗂️  Manifests under the quarantine gate:"
    while IFS= read -r MANIFEST_PATH; do
        [[ -z "$MANIFEST_PATH" ]] && continue
        echo "   - ${MANIFEST_PATH#"$PROJECT_ROOT"/}"
    done <<< "$GATED_MANIFESTS"
    if ! command -v cargo-upgrade >/dev/null 2>&1; then
        echo "⚠️  cargo-edit not installed — external bumps skipped (install: cargo install cargo-edit)"
    else
        echo "🔍 External Cargo deps — checking for upgrades…"
        if [[ "$NO_NETWORK" -eq 1 ]]; then
            echo "   (offline: upgrade discovery skipped)"
            EXTERNAL_PLAN="(skipped: --no-network)"
        else
            # Use cargo upgrade --dry-run to discover candidates.
            UPGRADE_OUT="$(cargo upgrade --dry-run --incompatible 2>&1 || true)"
            if echo "$UPGRADE_OUT" | grep -qE '\->'; then
                EXTERNAL_PLAN="$(echo "$UPGRADE_OUT" | grep -E '\->' || true)"
            fi
            if [[ "$DRY_RUN" -eq 0 ]]; then
                # Snapshot EVERY tracked manifest — root and fuzz/ alike — so
                # we can identify which deps the upgrade actually changed
                # (Issues #1234, #1908).
                while IFS= read -r MANIFEST_PATH; do
                    [[ -z "$MANIFEST_PATH" ]] && continue
                    bump_deps::extract_dep_versions "$MANIFEST_PATH" \
                        > "$SNAPSHOT_DIR/$(bump_deps::snapshot_key "$MANIFEST_PATH" "$PROJECT_ROOT").before"
                done <<< "$GATED_MANIFESTS"

                # Apply compatible upgrades only (incompatible upgrades are
                # higher-risk and require a human review; raise a manual PR
                # for those — the weekly upgrade-dependencies.yml workflow
                # was removed in Issue #1282).
                if cargo upgrade --compatible 2>&1 | tee "$UPGRADE_LOG"; then
                    # Quarantine gate (Issue #1234): for each newly-bumped
                    # version, query crates.io for its publish time and
                    # revert any bump that is younger than the configured
                    # window. Every dependency table of every tracked
                    # manifest is checked (Issue #1908).
                    NOW_EPOCH="$(bump_deps::current_epoch)"
                    echo "🛡️  Quarantine gate (window=${QUARANTINE_HOURS}h): checking publish times…"
                    while IFS= read -r MANIFEST_PATH; do
                        [[ -z "$MANIFEST_PATH" ]] && continue
                        MANIFEST_KEY="$(bump_deps::snapshot_key "$MANIFEST_PATH" "$PROJECT_ROOT")"
                        MANIFEST_REL="${MANIFEST_PATH#"$PROJECT_ROOT"/}"
                        bump_deps::extract_dep_versions "$MANIFEST_PATH" \
                            > "$SNAPSHOT_DIR/$MANIFEST_KEY.after"
                        if ! VERDICTS="$(bump_deps::apply_manifest_quarantine \
                            "$MANIFEST_PATH" \
                            "$SNAPSHOT_DIR/$MANIFEST_KEY.before" \
                            "$SNAPSHOT_DIR/$MANIFEST_KEY.after" \
                            "$NOW_EPOCH" "$QUARANTINE_HOURS")"; then
                            echo "ERROR: quarantine gate could not enforce the window on $MANIFEST_REL" >&2
                            exit 8
                        fi
                        [[ -z "$VERDICTS" ]] && continue
                        while IFS=$'\t' read -r VERDICT DEP_NAME DEP_OLD DEP_NEW DEP_AGE; do
                            [[ -z "$VERDICT" ]] && continue
                            case "$VERDICT" in
                                keep)
                                    echo "   ✅ $MANIFEST_REL: $DEP_NAME $DEP_OLD → $DEP_NEW (publish age $DEP_AGE ≥ ${QUARANTINE_HOURS}h, kept)"
                                    ;;
                                revert)
                                    if [[ "$DEP_AGE" == "unknown" ]]; then
                                        echo "   ⚠️  $MANIFEST_REL: $DEP_NAME@$DEP_NEW — publish time unknown; reverted to $DEP_OLD"
                                    else
                                        echo "   🚧 $MANIFEST_REL: $DEP_NAME $DEP_OLD → $DEP_NEW (publish age $DEP_AGE < ${QUARANTINE_HOURS}h, reverted)"
                                    fi
                                    EXTERNAL_REVERTED=$(( EXTERNAL_REVERTED + 1 ))
                                    QUARANTINED_DEPS="${QUARANTINED_DEPS} ${DEP_NAME}@${DEP_NEW}(${DEP_AGE})"
                                    ;;
                                *)
                                    echo "ERROR: unrecognised quarantine verdict '$VERDICT' for $DEP_NAME in $MANIFEST_REL" >&2
                                    exit 8
                                    ;;
                            esac
                        done <<< "$VERDICTS"
                    done <<< "$GATED_MANIFESTS"
                    while IFS= read -r MANIFEST_PATH; do
                        [[ -z "$MANIFEST_PATH" ]] && continue
                        if ! git diff --quiet -- "$MANIFEST_PATH" 2>/dev/null; then
                            EXTERNAL_BUMPED=1
                        fi
                    done <<< "$GATED_MANIFESTS"
                else
                    echo "ERROR: cargo upgrade failed" >&2
                    exit 4
                fi
            else
                echo "   (dry-run: no Cargo.toml changes will be applied)"
            fi
        fi
    fi
else
    echo "📦 External Cargo deps: skipped (no Cargo.toml at $CARGO_MANIFEST)"
fi
echo ""

# Phase 3: lockfile refresh — Cargo.lock (3a/3b) and fuzz/Cargo.lock (3b2,
# Issue #2545), each with the same quarantine gate.
LOCK_REVERTED=0
LOCK_REJECTED=0
if [[ "$DRY_RUN" -eq 0 && "$NO_NETWORK" -eq 1 ]]; then
    echo "🔒 Lockfile refresh skipped (--no-network) — a re-resolve cannot be age-checked offline."
    echo ""
elif [[ "$DRY_RUN" -eq 0 && -f "$CARGO_MANIFEST" ]]; then
    echo "🔒 Refreshing Cargo.lock…"
    if ! cargo update 2>&1 | tail -20; then
        echo "ERROR: cargo update failed" >&2
        exit 5
    fi
    echo ""

    # Phase 3a: quarantine gate over the RESOLVED graph (Issue #1865).
    # `cargo update` re-resolves transitive dependencies that the manifest
    # gate in phase 2 never inspects — the exact surface recent registry
    # compromises pivoted through. Diff the lockfile against the pre-bump
    # snapshot and hold every in-quarantine change back. A per-package
    # `--precise` pin cannot undo lockstep releases pinned to each other with
    # `=` requirements (Issue #2202), so roll back to the pre-bump lockfile
    # and re-apply only the out-of-window changes that resolve cleanly. The
    # gate lives in bump_deps::gate_lock_refresh, which phase 3b2 also runs
    # against fuzz/Cargo.lock (Issue #2545).
    echo "🛡️  Lockfile quarantine gate (window=${QUARANTINE_HOURS}h)…"
    LOCK_NOW_EPOCH="$(bump_deps::current_epoch)"
    bump_deps::gate_lock_refresh "Cargo.lock" "$CARGO_MANIFEST" "$LOCK_PRISTINE" "$LOCK_BEFORE" "$LOCK_NOW_EPOCH" "$QUARANTINE_HOURS" || exit 8
    echo ""

    # Phase 3b: lockfile integrity — registry hashes must match.
    echo "🔐 Verifying lockfile integrity (cargo check --locked)…"
    if ! cargo check --locked --quiet >"$CHECK_LOG" 2>&1; then
        echo "ERROR: lockfile integrity check failed — registry hashes do not match Cargo.lock" >&2
        tail -40 "$CHECK_LOG" >&2 || true
        exit 6
    fi
    echo "   lockfile OK"
    echo ""

    # Phase 3b2: the same refresh and quarantine gate for fuzz/Cargo.lock
    # (Issue #2545). The fuzz crate is its own workspace, so the root
    # `cargo update` never refreshes it. The run ends with
    # `quality/fuzz_lockfile.sh check`, so a lockfile that still does not
    # resolve fails the bump loudly. A --no-network run skips this branch and
    # still gets phase 3c's `sync`.
    if [[ -f "$PROJECT_ROOT/fuzz/Cargo.toml" && -f "$PROJECT_ROOT/fuzz/Cargo.lock" ]]; then
        echo "🧪 Refreshing fuzz/Cargo.lock…"
        bump_deps::refresh_fuzz_lock "$PROJECT_ROOT" "$LOCK_NOW_EPOCH" "$QUARANTINE_HOURS" \
            || { echo "ERROR: fuzz/Cargo.lock refresh failed — see the messages above" >&2; exit 8; }
        echo ""
    fi
fi

# Phase 3c: keep fuzz/Cargo.lock's path entry in step with Cargo.toml (Issue
# #2506). `sync` restamps only the crate's own version line and re-resolves
# nothing, so it needs no network and runs even under --no-network. A missing
# script or a failed sync is fatal: skipping it silently leaves
# `cargo fuzz run --locked` broken.
if [[ "$DRY_RUN" -eq 0 && -f "$PROJECT_ROOT/fuzz/Cargo.lock" ]]; then
    if [[ ! -f "$PROJECT_ROOT/quality/fuzz_lockfile.sh" || ! -x "$PROJECT_ROOT/quality/fuzz_lockfile.sh" ]]; then
        echo "ERROR: $PROJECT_ROOT/quality/fuzz_lockfile.sh is missing or not executable — cannot restamp fuzz/Cargo.lock" >&2
        exit 1
    fi
    if ! "$PROJECT_ROOT/quality/fuzz_lockfile.sh" sync "$PROJECT_ROOT"; then
        echo "ERROR: could not restamp fuzz/Cargo.lock (quality/fuzz_lockfile.sh sync failed)" >&2
        exit 1
    fi
    echo ""
fi

# Phase 4: audit gate.
AUDIT_RUN=0
if [[ "$DRY_RUN" -eq 0 ]]; then
    if ! bump_deps::require_cargo_deny; then
        exit 9
    fi
    echo "📜 Running audit gate (cargo deny check)…"
    if ! cargo deny check 2>&1 | tee "$DENY_LOG"; then
        echo "ERROR: audit gate failed — cargo deny check rejected the tree" >&2
        while IFS= read -r DENY_REASON_LINE; do
            [[ -z "$DENY_REASON_LINE" ]] && continue
            echo "       $DENY_REASON_LINE" >&2
        done < <(bump_deps::describe_deny_failure "$DENY_LOG")
        exit 7
    fi
    AUDIT_RUN=1
    echo ""
fi

# Phase 5: summary. Temp files are removed by the EXIT trap.
if [[ "$EXTERNAL_BUMPED" -eq 1 || "$INTERNAL_COUNT" -gt 0 ]]; then
    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "✅ bump-deps: would bump (internal=$INTERNAL_COUNT external=$EXTERNAL_BUMPED, dry-run)"
    else
        echo "✅ bump-deps: bumped (internal=$INTERNAL_COUNT external=$EXTERNAL_BUMPED, quarantined=$EXTERNAL_REVERTED, lock_pinned_back=$LOCK_REVERTED, audit_run=$AUDIT_RUN)"
    fi
else
    if [[ "$DRY_RUN" -eq 1 ]]; then
        if [[ -n "$EXTERNAL_PLAN" ]]; then
            echo "✅ bump-deps: plan ready (no bumps applied — dry-run)"
        else
            echo "✅ bump-deps: no bumps (dry-run)"
        fi
    else
        echo "✅ bump-deps: no bumps (quarantined=$EXTERNAL_REVERTED, lock_pinned_back=$LOCK_REVERTED, audit_run=$AUDIT_RUN)"
    fi
fi
if [[ -n "$QUARANTINED_DEPS" ]]; then
    echo "   quarantined:$QUARANTINED_DEPS"
fi
exit 0
