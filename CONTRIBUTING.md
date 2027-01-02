# 🤝 Contributing to NEAT-AI-Discovery

Thank you for your interest in contributing to NEAT-AI-Discovery! This guide
covers everything you need to get started.

> **For AI agents**: Machine-readable coding conventions and invariants live in
> [AGENTS.md](AGENTS.md). This file is the human-readable contributor guide.

---

## 🚀 Getting Started

### 📋 Prerequisites

**User-installable (bootstrapped by `scripts/runlib.sh` when `rustc` is absent,
from a digest-pinned `rustup-init`):**
- Rust (latest stable version)
- Cargo

**System packages (must be installed by an administrator):**
- **jq** — required for build scripts
- **Build tools (gcc/cc)** — required on Linux:
  - **Ubuntu/Debian**: `sudo apt-get install -y build-essential`
  - **RHEL/CentOS/Amazon Linux**: `sudo yum groupinstall -y "Development Tools" && sudo yum install -y gcc`
  - **Fedora**: `sudo dnf groupinstall -y "Development Tools" && sudo dnf install -y gcc`
- **macOS**: Xcode Command Line Tools (`xcode-select --install`)

**Contributors (used by `./quality.sh`):**
- **PyYAML** — required by the bot push credential check:
  `python3 -m pip install pyyaml`

**GPU requirement**: This library requires a GPU (Metal on macOS, Vulkan on
Linux). There is no CPU fallback. GPU-dependent tests are skipped automatically
on machines without a GPU.

### 🔨 Building

```bash
./scripts/runlib.sh
```

`scripts/runlib.sh` is a **byte-identical copy** of the canonical helper that
lives at `scripts/runlib.sh` on
[NEAT-AI-core](https://github.com/stSoftwareAU/NEAT-AI-core) `Develop`
(core #680). Do not edit it here — change it in NEAT-AI-core and let the
`family-sync` job in
[`.github/workflows/family-sync.yml`](.github/workflows/family-sync.yml)
re-copy it outward. That job fetches core's copy on every pull request and fails
outright when core's copy cannot be fetched. It runs code nobody here has
reviewed yet, so it is given no secret: the `commit` job beside it holds the
[push App's key](#bot-push-credential) and commits the patch onto the PR branch.

The script bootstraps Rust and Cargo if `rustc` is missing (no sudo required),
builds the library in release mode, installs it to `~/.cargo/lib/` with version
tracking, and signs it on macOS for FFI compatibility. Two properties matter
day to day:

- **It runs no `cargo` command when the install is already current.** With
  `~/.cargo/lib/libneat_ai_discovery.*` present and
  `~/.cargo/lib/.neat_ai_discovery.version` matching the crate version, it
  prints `[neat_ai_discovery] already installed v<x>` and exits. A missing
  `target/` is not a rebuild trigger. There is no force flag — delete the
  version stamp to force a rebuild.
- **It removes the checkout's `target/` after a successful install**, naming the
  path and the bytes freed. A build directory outside the checkout (a shared
  `CARGO_TARGET_DIR`) is kept, and that is reported rather than passed over.

The toolchain is resolved from `$CARGO_HOME/bin` when `CARGO_HOME` is set,
falling back to `~/.cargo/bin`, so a non-default toolchain root needs no extra
configuration (Issue #2055); the library is installed under that same root.

#### Build profiles (Issue #2017)

Cargo profiles live in the root [`Cargo.toml`](Cargo.toml) and follow the
fleet rule (fast stable-Rust dev builds; maximally optimised release artefacts):

| Profile | Goal | Settings |
|---------|------|----------|
| `dev` (`cargo build`) | Compile as fast as possible | `debug = "line-tables-only"` (panic file:line kept; full DWARF dropped). Default `opt-level = 0` and incremental stay. |
| `release` (`cargo build --release` / `./scripts/runlib.sh`) | Most optimised artefact | `opt-level = 3`, `lto = "fat"`, `codegen-units = 1`. Compile time is irrelevant. |

Stable Rust only — no nightly, no `-Zthreads`, no Cranelift.
`-C target-cpu=native` is **not** set: this crate ships a `cdylib`/`rlib`
consumed via Deno FFI on other hosts, not a same-host binary.

Nothing is ever piped from the network into a shell. `scripts/runlib.sh`
bootstraps a missing toolchain from a `rustup-init` pinned inside the canonical
script itself, and executes it **only** when its SHA-256 matches that pin; a
mismatch, a failed download, an unpinned host target, or a missing SHA-256 tool
aborts non-zero without executing the downloaded file. That pin lives in
NEAT-AI-core and is bumped there (Issues #1911, #2072).

`./scripts/install-rustup.sh` remains the standalone bootstrap with the same
guarantee, verifying the pinned `rustup-init` for the host target against the
digests committed in `scripts/rustup-init.sha256`. To bump it, change
`RUSTUP_VERSION` in `scripts/install-rustup.sh` and replace every digest in
`scripts/rustup-init.sha256` with the corresponding `rustup-init.sha256`
published by the Rust project for the new version — the two files must move
together.

### 🧪 Running Tests

```bash
# Run all tests (unit + integration)
cargo test --lib --tests --all-features -- --test-threads=2

# Run specific test file
cargo test --test <test_name>

# Run tests matching a pattern
cargo test test_hidden_neuron

# Run benchmarks
cargo bench --bench <bench_name>
```

Tests that mutate shared global state (environment variables, deadline overrides,
watchdog) are marked with `#[serial]` from the `serial_test` crate and will not
run concurrently with each other. All other tests run in parallel (`--test-threads=2`).

### 🔌 Cargo Features

Test scaffolding must not ship in the release `cdylib`/`rlib`. Such modules live
behind **off-by-default** cargo features, so `cargo build --release --lib` never
compiles them (Issue #1877):

| Feature | Gates | Consumer |
|---------|-------|----------|
| `regression-harness` | `src/analysis/production_discovery_regression.rs` | `tests/production_discovery_regression.rs` |
| `regression-harness` | `src/analysis/neuron_target_load_harness.rs` | `tests/issue_2352_neuron_target_load_failure_surfaced.rs` |

Always run tests with `--all-features` (as `./quality.sh` and CI do) — a plain
`cargo test` **skips** targets that declare `required-features`. To run a gated
suite on its own, name the feature:

```bash
cargo test --features regression-harness --test production_discovery_regression
```

---

## 💻 Development Workflow

### 🔴🟢🔵 Test-Driven Development (TDD)

We follow strict TDD:

1. **Write a failing test** that defines the expected behaviour.
2. **Implement the feature** to make the test pass.
3. **Refactor** if needed while keeping tests green.

### ✅ Quality Gate

**Always run `./quality.sh` before committing.** CI treats warnings as errors,
so do not skip this step. `./quality.sh` performs these checks in order:

1. `./quality/bash_syntax.sh` — `bash -n` syntax gate over every `.sh` file
   (Issue #1755); the same committed script CI runs on pull requests
2. `./quality/shellcheck.sh` — ShellCheck lint over every `.sh` file
   (Issue #1898); the same committed script CI runs on pull requests
   (hard-fails if `shellcheck` is not installed)
3. `./quality/cargo_install_pinning.sh` — every `cargo install` call site must
   pass both `--locked` and `--version` (Issue #1912, enforcing Issue #1223)
4. `python3 scripts/test-check-push-credentials.py` and
   `python3 scripts/check-push-credentials.py` — bot jobs push with the
   [push App's token](#bot-push-credential) only (Issue #2677); CI's
   `validation` job runs the same check
5. `./scripts/check-pr-summary-location.sh` — PR summaries must stay in
   `docs/archive/pr-summaries/` (Issue #1613)
6. `./quality/fuzz_lockfile.sh sync` — restamp the crate version in `fuzz/Cargo.lock` without re-resolving dependencies (Issue #2506)
7. `./quality/fuzz_lockfile.sh check` — verify the lockfile with `cargo metadata --locked`
8. `cargo deny check` (licence and dependency audit)
9. `cargo build -q` (debug, quick feedback)
10. `cargo fmt --all` (auto-formatting)
11. `cargo clippy -q --all-targets --all-features -- -D warnings`
12. `cargo check -q --all-targets --all-features`
13. `cargo test -q --lib --tests --all-features -- --test-threads=2`
14. `RUSTDOCFLAGS="-D warnings" cargo doc -q --no-deps` (documentation build)
15. `cargo build -q --release --lib`

Each stage prints its one-line header and the cargo steps run quiet (`-q`), so
a passing run stays short (Issue #2555). A failing step keeps its full output:
the failing test name, the assertion message and, when `RUST_BACKTRACE` is set,
the backtrace. The GitHub Actions workflows that run these commands
(`ci.yml`, `cargo-quality.yml`, `security.yml`, `markdown-lint.yml`)
suppress successful progress in the same way
(Issue #2555), preserving the existing tool pins and install safeguards.
The coverage workflow sets `CARGO_TERM_QUIET=true` so Cargo build progress is
also quiet, while the coverage report and test failure diagnostics remain
available.

If any step fails, fix the issue and re-run. Do **not** commit code that fails
`./quality.sh`.

**The gate never upgrades dependencies** (Issue #1865). It used to run
`cargo upgrade --incompatible` + `cargo update`, which pulled crates published
minutes earlier and bypassed the 24h quarantine window. Bump dependencies with
`./bump-deps.sh` — it age-checks every change to the resolved `Cargo.lock` and
`fuzz/Cargo.lock`, transitive packages included (Issue #2545), plus every dependency table of every tracked
manifest (`[build-dependencies]`, `[target.<spec>.*]` and `fuzz/Cargo.toml`
included, Issue #1908). Dependabot raises crate PRs only for security
advisories; it also moves the GitHub Actions and codespell pins
(`.github/dependabot.yml`). `./bump-deps.sh` requires `cargo-deny`: its audit
gate exits 9 rather than skipping when the tool is missing, so the bump can never
pass unaudited (Issue #1870). When the gate rejects a tree it exits 7 and reports what cargo-deny actually said — the check
that failed, its diagnostic, and the `file:line` it blamed — rather than naming
the first crate in the inclusion graph (Issue #2054).

**GPU tests are skipped in CI** (no GPU available). For full coverage, run
`./quality.sh` locally before pushing.

#### CI Pipeline

GitHub Actions runs the checker on every pull request into `Develop` **and**
into `milestone/*` feature branches (`.github/workflows/ci.yml`, Issue #1651), so
the gate runs on milestone sub-issue PRs too, not just the rollup into `Develop`:

- `auto-format` — applies `rustfmt` and commits fixes
- `version-increment` — auto-bumps the patch version on every PR when changes
  exist (pushes with the [push App's short-lived token](#bot-push-credential),
  so the push re-triggers workflows). It
  refreshes only this crate's own `Cargo.lock` entry (`cargo update
  --workspace`) and fails loud if any dependency resolution moves — dependency
  bumps go through `./bump-deps.sh`, which enforces the quarantine
  window (Issue #1878). It also restamps this crate's version in
  `fuzz/Cargo.lock` via `quality/fuzz_lockfile.sh sync` (Issue #2573), and the
  lockfile diff is guarded: the job fails if `fuzz/Cargo.lock` changes beyond
  the path package's `version` line
- `quality` — fmt check, Clippy and library build (`cargo build -q --lib`).
  It runs **neither** `cargo check` nor a doc build: no workflow builds the
  docs (see [`docs/ci-doc-build-step.md`](docs/ci-doc-build-step.md)), so run
  `./scripts/doc-check.sh` — or the full `./quality.sh` — locally. The test
  suite runs once per PR, in the `Coverage` check below (Issue #2652)
- `spell-check` — runs codespell on the codebase. codespell is installed with
  `pip install --quiet --user --require-hashes -r
  .github/requirements/codespell-requirements.txt`, so the version and the
  SHA-256 of every artefact are pinned; Dependabot moves the pin after
  a seven-day wait (Issue #1913)
- `validation` — checks required files, `Cargo.toml`, and documentation (its
  `Check documentation` step asserts `README.md` is not a stub and warns when
  `src/lib.rs` carries no `///` comments — it does **not** build the docs). It
  also checks the bot push credentials (Issue #2677)
- `security` — runs the security audit workflow: `cargo audit` (RustSec
  advisories), `cargo deny check` (the `deny.toml` licence, ban and
  dependency-source policy, enforced in CI since Issue #1870), and
  `dependency-review`
- `shellcheck` (separate workflow `.github/workflows/shellcheck.yml`) — runs the
  committed `quality/bash_syntax.sh` (`bash -n`) gate, then the committed
  `quality/shellcheck.sh` lint gate (Issues #1755, #1898). The ShellCheck binary
  is installed straight from upstream `koalaman/shellcheck` releases by
  SHA-pinned `taiki-e/install-action` — no third-party wrapper action. The job
  always runs, so its check name always reports, but it skips the `bash -n`
  gate, the ShellCheck install and the lint unless `quality/lint_scope.sh
  shellcheck` finds a PR change to a `*.sh` file, `.shellcheckrc`, the workflow
  or the script itself. If the diff cannot be read, the gates run (Issue #2560)
- `Coverage` (separate workflow `.github/workflows/cargo-quality.yml`) — runs
  the full test suite and uploads Codecov coverage. It is the only CI run of
  the suite, so a test failure shows here (Issue #2652). Its command is
  `cargo llvm-cov --all-features --lcov --output-path lcov.info -- --test-threads=2`,
  which selects the same tests as the local command. It carries no fmt or
  Clippy step: those live in `ci.yml/quality` and running them twice doubled CI
  time for an identical result (Issue #1636)
- `MSRV` (separate workflow `.github/workflows/msrv.yml`) — checks every
  target with the toolchain Cargo.toml declares as `rust-version` (1.95), so
  code needing a newer rustc fails on the PR rather than on fleet hosts. The
  declared `rust-version` is also what `scripts/runlib.sh`'s toolchain gate
  reads to upgrade a host, so raise it whenever new code needs a newer
  compiler (Issue #2395). `tests/issue_2395_msrv_declared.rs` pins the
  workflow's toolchain to it
- `Markdown Lint` (separate workflow `.github/workflows/markdown-lint.yml`) —
  `markdownlint-cli2` over every `**/*.md`, configured by
  `.markdownlint-cli2.jsonc`. The job always runs, so its check name always
  reports, but it skips the Node setup and the lint unless `quality/lint_scope.sh
  markdown` finds a PR change to a Markdown file (excluding `docs/archive/` and
  `CHANGELOG.md`, mirroring the markdownlint ignores), to
  `.markdownlint-cli2.jsonc`, to the workflow or to the script itself. If the
  diff cannot be read, the lint runs (Issue #2560)
- `Semgrep` (separate workflow `.github/workflows/semgrep.yml`) — SAST scan over
  the whole tree by NEAT-AI-core's shared action, pinned to a core commit SHA.
  The one Semgrep version the family runs lives there (NEAT-AI-core#1106), and
  Dependabot moves the pin. A workflow that declares a container image of its own
  must pin it as `<tag>@sha256:<digest>`: the digest makes it immutable, and the
  tag is the version an updater resolves a bump from (Issue #2035). Enforced by
  `tests/issue_2035_container_image_tag_pin.rs`
- `Gitleaks` (separate workflow `.github/workflows/gitleaks.yml`) — secret-scans
  the PR diff
- `actionlint` (separate workflow `.github/workflows/actionlint.yml`) — lints
  every workflow file under `.github/workflows/`, so a bad expression or an
  unsupported runner label fails on the PR rather than after merge (Issue #1292).
  The job always runs, so its check name always reports, but it skips the lint
  unless `quality/lint_scope.sh actionlint` finds a PR change to a workflow or
  action YAML file, to the actionlint config, to the workflow or to the script
  itself. If the diff cannot be read, the lint runs (Issue #2560)
- `Family Sync` (separate workflow `.github/workflows/family-sync.yml`) — keeps
  `scripts/runlib.sh` byte-identical to NEAT-AI-core `Develop`, committing the
  refreshed copy onto the PR branch when it differs and failing the job when
  core's copy cannot be fetched (Issue #2072). Skipped on fork pull requests,
  which carry no push credential
- `CodeQL` (separate workflow `.github/workflows/codeql.yml`) — CodeQL
  advanced setup for `actions` and `rust`, on pull requests and pushes to
  `Develop` plus a weekly schedule. `.github/codeql/codeql-config.yml` excludes
  the three rules that misfire on neural-network code
  (stSoftwareAU/VibeCoder#2716); every other query stays on

Every one of these separate workflows triggers on `pull_request` against both
`"*"` and `milestone/*` — the `*` glob does not cross `/`, so milestone
sub-issue PRs need the explicit second pattern or the gate skips them.

Every job that needs Rust installs it with the committed
`./scripts/install-rust-toolchain.sh [TOOLCHAIN] [COMPONENT...]`, which drives
the runner's preinstalled `rustup` and retries transient failures. It replaced
`dtolnay/rust-toolchain`, whose tarball was fetched from `codeload.github.com`
during the runner's *Prepare all required actions* phase — a fetch with a fixed
100 s timeout and a 3-attempt retry policy that a workflow cannot tune, so a
codeload stall failed the job before any repository code ran (Issue #1891).

That script is invoked from exactly one place: the
`.github/actions/setup-rust` composite action, which every bootstrap call site
references as `uses: ./.github/actions/setup-rust` (with
`components: rustfmt, clippy` where the job formats or lints). Change the
bootstrap sequence there once rather than in five jobs (Issue #2036). The
checkout stays in each job — GitHub loads a local action from the runner's
workspace, so the repository must already be checked out before the action file
exists — and the jobs' checkouts differ in `ref`, `fetch-depth` and `token`
anyway.

**Do NOT modify `.github/workflows/ci.yml` without explicit approval.**

#### Bot Push Credential

Three bot jobs push to a pull request's branch: `version-increment` and
`auto-format` in `.github/workflows/ci.yml`, and `commit` in
`.github/workflows/family-sync.yml`. Each pushes through NEAT-AI-core's
`bot-push` action, which is given only the push App's client id and private key
(the Actions secrets `ACTIONS_PUSH_APP_CLIENT_ID` and
`ACTIONS_PUSH_APP_PRIVATE_KEY`) and `allow-github-token: "false"`
(Issue #2677).

For each push, `bot-push` mints a GitHub App token limited to this repository and
`contents: write`. GitHub expires it within the hour, so there is no token to
renew. A push made with it starts the pull request's checks, which a
`GITHUB_TOKEN` push would not.

There is no second credential. If the App's secrets are missing and there is a
change to push, or GitHub refuses the token, the job fails and nothing is
pushed. Missing secrets show as the `bot-push` error titled "No push
credential". A job with nothing to push passes without them. The one exception
is a run Dependabot started, where GitHub withholds the secrets: `bot-push`
leaves the change out with a warning. If the branch has been deleted by the time
of the push, the job passes with a notice.

`scripts/check-push-credentials.py` (tested by
`scripts/test-check-push-credentials.py`) runs in `./quality.sh` and in the
`validation` job of `ci.yml`. It fails if:

- a workflow, or a composite action under `.github/actions/`, reads
  `ACTIONS_PUSH`, or passes on secrets it does not name
- a `bot-push` step is not given the two App secrets, has a fallback credential,
  an `if:` or `continue-on-error`, or sits in a job that sets
  `continue-on-error` or names an `environment:`
- one of the three jobs above has no `bot-push` step
- a job's permissions do not list their scopes (`write-all`, `read-all` or the
  repository's default), a pushing job is granted any write scope, or any job
  `contents: write`
- `ci.yml` or `family-sync.yml` is missing, or stops running on the pull request
  events it needs
- no step of `ci.yml` runs exactly the test script and then the check under
  `set -euo pipefail`, and nothing else, or that step has an `if:` or
  `continue-on-error`, or its job sets `continue-on-error`
- there is no workflow to check, or a workflow or action file cannot be read

It does not inspect a job's own `if:` or `needs:`, or a trigger's `branches:` and
`paths:` filters.

**One-off set-up (administrator).** Use a GitHub App with **Contents: read and
write** and no other write permission, installed only on the repositories whose
bot jobs use it. Store its client id and private key as the two Actions secrets
above, so that this repository can read them. To list the secret names, without
their values:

```bash
repo=stSoftwareAU/NEAT-AI-Discovery
gh api "repos/$repo/actions/secrets" --jq '.secrets[].name'
gh api "repos/$repo/actions/organization-secrets" --jq '.secrets[].name'
```

**Until that is done**, `Auto-increment Versions` and `Auto-format Code` are
required checks, so a pull request that needs either push cannot merge. Include
the changes in your own push: bump the version in `Cargo.toml`, run
`cargo update --workspace` and `./quality/fuzz_lockfile.sh sync`, and commit the
`cargo fmt --all` output. The jobs then have nothing to push and pass. The
family-sync `commit` job is not a required check.

---

## 🎨 Code Style

### Language

**Use Australian English** throughout all code, comments, and documentation:
colour, behaviour, organisation, favour, metre, centre, analyse, minimise,
optimise, serialise, initialise, utilise, recognise, emphasise, prioritise,
licence (noun), defence, modelling, travelling, programme (except "program" in
computing contexts).

### Principles

- **KISS** — Favour simplicity; avoid unnecessary complexity.
- **DRY** — Avoid duplication; maintain a single source of truth.
- **Boy Scout Rule** — Leave the code cleaner than you found it.
- **Prefer smaller files** — Favour many smaller, focused source files over large
  monolithic ones (Single Responsibility Principle). Target individual source
  files under ~1,500 lines; consider splitting at ~2,000 lines.
- **Separate concerns** — GPU infrastructure, business logic, and types belong in
  separate files.

### Rust Best Practices

- Follow standard Rust idioms (`Result`, `Option`, pattern matching).
- Use `anyhow` for error handling in application code.
- Prefer Rust standard library features over external crates when possible.
- All dependencies must be Apache-2.0 compatible (see the `[licenses]` allow-list
  in [`deny.toml`](deny.toml), enforced by `cargo deny check`).

### Cite Code by Symbol, Never by Line Number (Issue #1942)

When documentation points at a call site, cite it as `<file>.rs::<function>` —
never `<file>.rs:<line>`. Line numbers rot on the next refactor, silently, and a
whole catalogue of them rotted at once in `docs/COST_FUNCTION_NOTES.md`. A symbol
survives the refactor, and a test can verify the symbol still exists; nothing can
verify a stale line number. This applies to every doc, comment, and PR summary in
the repository, not just the catalogue where the rot was found.

### Avoid Over-engineering

- Only make changes that are directly requested or clearly necessary.
- Do not add features, refactor code, or make "improvements" beyond what was
  asked.
- Do not add error handling for scenarios that cannot happen.
- Do not create helpers or abstractions for one-time operations.
- Do not add docstrings, comments, or type annotations to code you did not
  change.

---

## 🧪 Testing Guidelines

**The quality of tests is what makes a good system.** (For the TDD loop itself,
see the Test-Driven Development steps under Development Workflow above.)

### Test Outcomes, Not Implementation ("What" vs "How")

Tests verify **what** the system does, not **how** it does it. The same test
should pass regardless of whether we use GPU, CPU, or TPU internally.

**"What" tests (GOOD)** — test observable outcomes:
- Call a function with test data, assert on the result.
- Verify the system produces correct candidates, detects patterns, returns the
  expected JSON structure, etc.
- Will still pass if we switch quick sort to bubble sort, HashMap to BTreeMap, or
  GPU to CPU.

**"How" tests (BAD)** — test implementation details:
- Assert that a specific internal function is called.
- Check that a particular data structure is used internally.
- Verify iteration order, internal cache state, or call counts for non-observable
  behaviour.
- Break on any refactor even when behaviour is unchanged.

**Benchmarks disguised as tests (BAD)** — measure performance in unit tests:
- Loop N times and assert on elapsed time.
- Compare durations between two code paths.
- Use `Instant::now()` / `.elapsed()` to validate speed.
- These always produce unreliable results because tests run in parallel with
  other system activity.

### Unit Tests vs Benchmarks

| Concern | Unit Tests | Benchmarks |
|---------|-----------|------------|
| **Purpose** | Verify correctness | Measure performance |
| **Location** | `tests/` (integration) or `src/` with `#[cfg(test)]` | `benches/` |
| **Run with** | `cargo test` | `cargo bench --bench <name>` |
| **Asserts on** | Results, structure, correctness | Timing, throughput |
| **Must not** | Use `Instant`/`elapsed` for pass/fail | Verify correctness |

Put timing assertions in `benches/`, not `tests/`. **Never reduce iteration
counts to make "performance tests" faster in unit tests** — write a proper
benchmark instead.

### Test Organisation

- **Prefer the `tests/` directory** (integration tests) over inline unit tests.
- Only place tests under `src/` when the behaviour cannot be exercised cleanly
  via the public API.
- Do not make APIs public just for testing.
- Group related tests by concern (e.g. all weight tests in one file).

Tests that mutate shared global state (environment variables, deadline
overrides, watchdog) are marked with `#[serial]` from the `serial_test` crate.
GPU-dependent tests include `skip_without_gpu!()` and are skipped automatically
on machines without a GPU.

**A process-wide singleton needs an injectable value seam — `#[serial]` alone is
not enough (Issues #1929, #1930).** `#[serial]` orders tests; it does not undo
what one of them latched. The GPU circuit breaker is a one-way latch, so the
first test to trip the global instance refused GPU work for every test that ran
afterwards and cascaded into 12 unrelated failures. Serialising them changed
nothing, because the damage outlives the test that caused it.

So write the singleton as a **value** and let production hold the global:

- Production calls `global_gpu_breaker()` — one instance, so a trip anywhere
  stops GPU work everywhere.
- Tests construct their own `GpuCircuitBreaker` and point the subject at it, so
  a tripped state cannot escape the test that created it.
- The `RequestEvaluator` / `EvaluatorFactory` seam (#1929) is the same pattern:
  it is what lets the queue tests assert the analyser is *never* called, on CI
  machines with no GPU.

Reach for `#[serial]` for state a test can genuinely restore (an environment
variable it sets and unsets). For anything latched, one-way, or expensive to
reset, inject the value instead.

### Guard Wiring at the Shipped Entry Point (Issues #1795, #1806, #1815)

**A unit test that builds its own subject cannot detect a missing production
caller.** This is the root diagnosis of the whole #1780 bug class: every
suppression store had thorough unit tests that constructed the store directly,
so `TargetFailureTracker` stayed green with zero production writers, the
whole #1767 removal-triage suite pinned a `focus::` helper that nothing in `src/`
called, and two independently green units shipped with the composition between
them broken (#1815).

A unit test proves a component *can* work. It says nothing about whether the
shipped path *reaches* it. So:

- **Drive the shipped entry point** — the FFI function
  (`rank_focus_neurons`, `analyze_parallel`, …) or the real pass entry point
  (`analyze_all`), not a `pub(crate)` helper. This is the **#1806 convention**:
  when a guard needs a crate-private helper, reach it *through* the FFI entry
  point rather than widening the crate export or moving the suite in-tree.
- **Assert on the FFI response shape** — the serialised keys
  (`removalCandidates`, `rejectionBreakdown`, the stable reason keys), not an
  intermediate vector. An intermediate-vector refactor must not be able to keep
  the guard green while the candidate is dropped downstream.
- **Never make an API public just to test it** (see Test Organisation above) —
  driving the shipped path is what replaces the test-only export.
- **Guard the composition, not only the units.** When two units each pass, add
  the end-to-end case that asserts what happens when they are composed.

### An Assertion That Holds Either Way Is Not Coverage (Issue #1799)

A test whose assertion is true whether or not the path under test fires proves
nothing. Two quality-skip tests passed vacuously for exactly this reason: their
fixtures targeted a single neuron, the per-target coordinated cap (Issue #1271)
silently shrank the candidate set below the threshold under test, and quality
skipping never fired — while `total <= N` and "stats are recorded" both stayed
green.

**Pin a positive precondition** so the test fails loudly when the path stops
firing:

- Assert the path was actually reached — e.g. `considered > 0`, a non-empty
  candidate list, or a counter that only the path under test increments.
- Assert on the **reason key**, not just a count, so a renamed or mis-keyed
  reason is caught.
- Assert the fixture still satisfies its own preconditions (≥ N hidden neurons,
  non-empty candidate set) so the suite cannot pass on a hollowed-out fixture.
- Watch for caps and floors that can silently shrink a fixture below the
  threshold it was built to cross.

---

## ⚙️ Environment Variables — One Source of Truth

Every `NEAT_AI_DISCOVERY_*` environment variable is documented in **exactly one
place**: [docs/CONFIGURATION.md](docs/CONFIGURATION.md). `README.md` and
`AGENTS.md` only link to it. When you add, rename, or change the default of a
variable, update `docs/CONFIGURATION.md` — do **not** re-copy the table into any
other file. Duplicated tables drift apart (Issue #1611); a single reference
cannot.

---

## 📬 Pull Request Process

### 📝 PR Summary File

Every PR must include a summary file at `docs/archive/pr-summaries/pr-summary-<ISSUE>.md`
containing the following sections.

1. **Summary** — brief description of what was changed and why
2. **Evidence** — screenshots for UI changes, benchmark results for performance
   changes, or test references for bug fixes
3. **Test Plan** — list of tests added or modified

### 👥 Code Owners & Branch Protection

High-blast-radius paths are owned by the admin maintainers
(`@Green-Beret @nleck @stservice`) in
[`.github/CODEOWNERS`](.github/CODEOWNERS): the CI workflows (which hold the
push App's private key and `CODECOV_TOKEN`; the Semgrep scan runs with no app
token), the dependency manifests (`Cargo.toml` / `Cargo.lock`), and the security policy.
The same block also owns the scripts that *enforce* a supply-chain control —
`bump-deps.sh` (the quarantine gate), `quality.sh` (the audit gate),
`scripts/check-push-credentials.py` (the bot push credential check), and the
toolchain bootstraps `scripts/runlib.sh` and `scripts/fuzz-ci.sh` — because
editing the enforcement is equivalent to editing the declaration (Issue #1914).
The block's inclusion criterion is "files that enforce or bypass a supply-chain
control". A pull request touching any of these requires maintainer review.
Individual
maintainers are named (rather than a team) because no org team holds direct
write access to this repo, so a team owner would not enforce; switch to a team
reference once one is granted write access.

`CODEOWNERS` only takes effect once branch protection enforces it. A repository
admin must enable the following on the default branch (`Develop`):

- **Require a pull request before merging** — with **Require review from Code
  Owners**.
- **Block direct pushes and force-pushes** to the protected branch.
- **Require linear history** (no merge commits).
- Confirm the required status checks (the `quality.sh` gate) are green before
  merge.

As defence-in-depth, consider **Require signed commits**. An admin can apply
these settings via **Settings → Branches → Branch protection rules**, or with
the GitHub CLI (`gh api -X PUT repos/stSoftwareAU/NEAT-AI-Discovery/branches/Develop/protection ...`).
These are repository-level settings that cannot be committed as files.

### 💬 Commit Messages

- Reference the issue number (e.g., `Add CONTRIBUTING.md (#372)`)
- Keep the first line concise (under 72 characters)
- Use the imperative mood ("Add feature" not "Added feature")

### 🔢 Version Management

CI auto-increments the `Cargo.toml` patch version on **every pull request**
(unless the PR's version is already ahead of `origin/Develop`), not only when
`src/` changes — so in the normal PR workflow you do not need to bump it yourself. If you commit
**directly** (outside the PR workflow, where CI does not run), you must manually
increment the patch version. A PR version that is **strictly behind**
`origin/Develop` fails CI rather than being treated as “already bumped”
(Issue #2015) — never resolve a merge conflict by taking the older Develop
token. The authoritative version-bump policy lives in the README
[Distributed Build & Versioning](README.md#-distributed-build--versioning)
section. Call `get_library_version()` to confirm what a worker has loaded.

### 🚀 Deployment Checklist

1. Run `./quality.sh` in this repository
2. If changes affect NEAT-AI integration, also run `./quality.sh` in the
   NEAT-AI repository
3. Verify all tests pass before committing

---

## 🏗️ Project Structure

The crate produces both a `cdylib` (for FFI via Deno) and an `rlib` (for Rust
integration). Rather than maintain a hand-written mirror of the tree — which
drifts as files move (Issue #1683) — browse the source directly:

- **`src/`** — the library source. Key areas: `src/ffi/` (FFI entry points),
  `src/ffi_types/` (JSON request/response structs), `src/analysis/` (the core
  analysis engine, including `detection/`, `recommendation/`, and `scoring/`),
  `src/focus/` (focus-neuron selection), and `src/parquet_format/` (Parquet I/O).
- **The module column of [docs/DISCOVERY_TYPES.md](docs/DISCOVERY_TYPES.md)** —
  the authoritative map from each discovery type to its source module.
- **`tests/`** — integration tests, **`benches/`** — Criterion benchmarks,
  **`examples/`** — standalone examples, **`scripts/`** — build/install helpers
  (`runlib.sh`), **`docs/`** — supplementary documentation.

See `Cargo.toml` for the full dependency list.

---

## 📚 Further Reading

See the [Additional Documentation](README.md#additional-documentation) table in
README.md for a comprehensive index of all project documentation.
