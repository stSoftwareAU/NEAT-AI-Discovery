## Summary

Makes native GPU initialisation safe against caller teardown in two layers, adds a per-worker lifecycle FFI contract, and adds the `NEAT_AI_DISCOVERY_GPU` switch.

1. **Process-owned lifecycle (the hard guarantee).** `open_gpu_process_lifecycle(executable)` opens a lifecycle whose probes and analyses run in an owned, version-checked `neat_ai_discovery gpu-worker-supervised` child (`src/gpu_process.rs`, `src/bin/neat_ai_discovery.rs`). The evolution process never enters a GPU driver on that path. Closure revokes registration, kills every child the lifecycle owns, and reports drained only after each child has exited and been reaped, so a wedged driver cannot outlive teardown. The supervisor carries the target-failure tracker (epoch and drought-reset tombstone) to the next child in the same lifecycle, so repeated-failure cooldown survives process isolation. The state is worker-local and is discarded with its lifecycle.
2. **In-process admission gate (legacy and Rust-native callers).** Every wgpu instance, adapter and device creation path holds a `GpuInitPermit` from `src/analysis/gpu/admission.rs`. A permit is only a reservation: each native driver step (`wgpu::Instance::new`, `request_adapter`, `request_device`) runs inside `GpuInitPermit::run_driver_step`, which re-checks closure and registers the whole operation under the same short state mutex that closure takes. A step is therefore either registered before closure or refused after it, with typed `gpu_lifecycle_closed`. An earlier permit never authorises a later start. The mutex is never held across the foreign call, so a step already registered cannot be aborted in-process: `close_gpu_lifecycle` returns 2 (pending) while one is registered, and `teardown_gpu_lifecycle` reports `drained: false` if it outlives the bounded wait. The per-module synapse and neuron availability checks use the refusal-preserving `GpuAnalyzer::require_available`, so a teardown after `analyze_all` passed its first check still reports `gpu_lifecycle_closed`, not `gpu_permanent`.

`close_gpu_lifecycle(id)` is the prompt synchronous closure (short state work only). `teardown_gpu_lifecycle(id, timeoutMs)` is the bounded drain. Closes #2588.

The consumer-side immutable revision pin and integration regression belong to stSoftwareAU/NEAT-AI#4204, which is open and tracks them. This PR does not claim the end-to-end gap closed. The refusal is exercised here at this library's own `extern "C"` `analyze_parallel` boundary, and the Deno FFI path is exercised once NEAT-AI#4204 pins this revision.

## Spec

### Intent and Rationale

- `catch_unwind` cannot catch a driver SIGABRT, and a JavaScript latch cannot see a native call that is already in flight. The only safe point to refuse work is the native admission check just before the driver is touched.
- A lifecycle id per worker keeps teardown local. Tearing down one worker never disables other workers or later evolutions in the same process. A process-global flag would do both.

### Essential Design Decisions

- In-process, the closure flag, the in-flight permit count, the registered-step count and the driver-start counter share one mutex. Admission, every `run_driver_step` registration and closure all take it. Because the mutex is released before the foreign call, an in-process design cannot physically abort a step that was registered before closure, and a thread may even be suspended between registration and entering the driver. The in-process guarantee is therefore a logical admission barrier: no step is registered after closure, and a registered one stays visible (pending closure, outstanding permit) until it returns. This PR does not present that as an unload barrier. The hard stop is the process-owned lifecycle above: a killable child whose exit is confirmed. `drained: true` on the in-process path is an initialisation drain only. It does not prove outstanding native FFI calls or GPU threads have exited, so it is not permission to unload the library. `docs/FFI_API.md` gives a shutdown sequence (stop new calls, tear down, wait for outstanding native calls, free results, only then unload; keep the library loaded if activity stays unjoined), and `docs/GPU_GUIDE.md` no longer calls the teardown a safe unload. The drain wait is capped at `min(timeoutMs, 60000)` ms.
- The supervised protocol is versioned. The child is invoked as `gpu-worker-supervised <CARGO_PKG_VERSION> <probe|analyze>` and refuses a mismatched version before dispatching anything. A missing or incompatible executable fails the operation with no fallback to local GPU work. A request is sent as a length-prefixed stdin frame only after the child is registered with the lifecycle. For `analyze` the frame is `(request, tracker)` and the reply is `(response, tracker)`. The host stores the returned tracker only from a completed response, so a cancelled or failed child cannot overwrite the last good state. Passes in one lifecycle are serialised by a per-lifecycle lock that closure never takes; other lifecycles run and close independently. Memory-pressure and caller cancellation kill the owned children and return the existing cancellation flags; allocator telemetry includes active child samples. `src/ffi/lifecycle.rs` takes the host-selected absolute executable path as trusted input.
- Each analysis carries its lifecycle in a thread-local scope. That scope is passed on explicitly to the GPU queue thread (`GpuWorkQueue::new`) and to both `rayon::join` branches in `dispatch_analyses`. Probe permits move into the bounded probe thread, so a probe that times out still counts as in flight until it really finishes.
- Scope of the cooldown state: the legacy process-global tracker is shared by every in-process caller. The process-lifecycle tracker is per lifecycle and dies with it, so a caller that wants cross-pass cooldown must reuse one lifecycle (documented in `docs/FFI_API.md`).
- A call with no `gpuLifecycleId` is unscoped and keeps the earlier behaviour, except that `NEAT_AI_DISCOVERY_GPU=off` applies to it. Ids are never reused, and an unknown or already torn-down id is refused (fail closed). `NEAT_AI_DISCOVERY_GPU` is read once per process, trimmed and case-insensitive: unset, `auto` or `on` allows the GPU; `off` refuses all GPU work (`gpu_permanent`); any other value is refused as `data_validation`. A refusal, including one raised at a driver start after admission, is returned typed and is never cached in the availability, unified-memory or adapter-info `OnceLock`s (`admission::cache_unless_refused`; the probe's refusal travels back through the permit's `RefusalSlot`).
- Assumption: the "coordinate … in NEAT-AI #4204" line is work in the consumer repository, which this repo's manifests do not declare, so this run pushes nothing there. NEAT-AI#4204 already tracks it, and `docs/FFI_API.md` gives the consumer migration steps.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@f265853c7a38 — since 2026-12-03T00:50:42Z (issue opened) — 0 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: **actionable**.
- stSoftwareAU/NEAT-AI#4204 and #4200 were both open on 2026-12-03 (`gh issue view`).
- This container has no Vulkan driver (`vkCreateInstance: Found no drivers!`). The positive-control tests reach the driver-initialisation step (the counter goes up) but never touch a real GPU.

## Evidence

Backend and FFI change only, with no UI.

```mermaid
sequenceDiagram
    participant W as NEAT-AI worker
    participant F as analyze_parallel (native)
    participant G as Admission gate
    participant C as Owned GPU child
    W->>G: open_gpu_process_lifecycle(path) returns id
    W->>F: nonblocking analyze_parallel(gpuLifecycleId=id)
    F->>C: spawn, register, send (request, tracker) frame
    W->>G: close_gpu_lifecycle(id) synchronously
    G->>C: kill and reap owned child
    C-->>F: no response
    F-->>W: cancelled, or gpu_lifecycle_closed for later calls
    W->>G: teardown_gpu_lifecycle(id, boundedMs)
    G-->>W: drained=true once the child is reaped
```

- New FFI entry points in `src/ffi/lifecycle.rs`: `open_gpu_process_lifecycle(executable)`, `open_gpu_lifecycle()`, `close_gpu_lifecycle(id)` (synchronous closure, 1 closed, 2 pending, 0 unknown), `teardown_gpu_lifecycle(id, timeoutMs)` (bounded drain) and `check_gpu_available_in_lifecycle(id)`. The diff also adds the `gpuLifecycleId` input on `analyze_parallel` and the `gpu_lifecycle_closed` error kind.
- Creation paths audited: `wgpu::Instance::new` appears once in `src/`, inside `create_wgpu_instance_safely`, which runs it through `run_driver_step(Instance)`. The adapter and device requests in the probe, `get_adapter_info_internal` and `GpuAnalyzer::new` each run through `run_driver_step(Adapter|Device)`. Its three callers are gated:
  - `check_gpu_availability` and its cached probe;
  - `get_adapter_info` and `supports_unified_memory` (through `get_adapter_info_internal`);
  - `GpuAnalyzer::new` on the GPU queue thread, including device-lost recovery.
- Documentation: `docs/FFI_API.md` covers the contract, compatibility and consumer migration; `docs/CONFIGURATION.md` has the `NEAT_AI_DISCOVERY_GPU` row; `README.md` and `docs/GPU_GUIDE.md` point to both. `docs/audits/security-sweep-chunk-9-gpu-wgsl.md` registers the two new `src/analysis/gpu/` files.

## Test Plan

New tests in `src/analysis/gpu/admission_tests.rs` (16):

- Mode parsing: `parse_gpu_mode_recognised_values`, `parse_gpu_mode_unrecognised_fails_closed`.
- GPU-off refusal with allowed controls: `gpu_off_and_invalid_are_refused_without_counting`, `unscoped_admission_is_allowed` (asserts the permit is bound to no lifecycle and that `off` still refuses an unscoped call), `refusal_maps_to_typed_errors`.
- Core regression: `teardown_while_admission_parked_refuses_driver_initialisation` parks the call before the boundary, tears down, releases it, and asserts `GpuLifecycleClosed` with 0 driver initialisations.
- Positive control: `open_lifecycle_reaches_driver_initialisation` (1 driver initialisation).
- Bounded teardown: `teardown_is_bounded_and_later_admissions_are_refused`, `teardown_waits_for_a_permit_released_later`.
- Late teardown: `per_module_availability_check_after_teardown_is_lifecycle_closed_not_permanent` passes a first admitted `require_available` check, tears down, and asserts the second check is `GpuLifecycleClosed` (not `GpuUnavailable`), and that the error still classifies as `gpu_lifecycle_closed` after the orchestration phase contexts. This is a unit-level test of the guard both per-module checks call: this container has no GPU, so an FFI-level run cannot pass the initial availability check and reach the later one.
- Driver-start boundary: `earlier_permit_does_not_authorise_a_start_after_closure` (a permit held across closure is refused at every stage, nothing counted, the permit stays outstanding), `unscoped_permit_always_starts` (an unscoped permit runs the admitted operation exactly once and returns its value), and `refused_driver_start_is_not_cached` (a refusal is returned typed and leaves the cache cell empty).
- Independent concurrent callers: `concurrent_lifecycles_are_independent`. Subsequent lifecycle: `later_lifecycles_are_unaffected_by_earlier_teardown`. Scope restore: `enter_lifecycle_restores_previous_scope`.

Tests at the FFI boundary in `src/ffi/lifecycle_tests.rs` (9): `teardown_during_parked_analyze_parallel_refuses_driver_initialisation` drives the real `extern "C"` `analyze_parallel`, parks it before admission, tears down, and asserts `errorKind: "gpu_lifecycle_closed"` with 0 driver initialisations. `closure_after_admission_before_driver_start_refuses_the_start` parks the real `analyze_parallel` probe after admission but before the driver start (and bypasses the process-wide availability cache so earlier tests cannot hide the path), calls `close_gpu_lifecycle`, lets `teardown_gpu_lifecycle(id, 20)` time out with `drained: false` and one in-flight permit, releases, and asserts `errorKind: "gpu_lifecycle_closed"`, 0 driver initialisations, one refused admission and the permit released. `synchronous_close_refuses_ffi_calls_before_drain_is_dispatched` covers synchronous closure with an outstanding permit, and three `late_teardown_*_ffi_is_lifecycle_closed` tests cover a teardown landing at the per-module checks. `close_reports_pending_during_registered_driver_step` parks inside a registered driver step and asserts `close_gpu_lifecycle` returns 2 and the bounded teardown reports `drained: false` with one in-flight permit, then that the released step completes and a later stage is refused. The others are `analyze_parallel_without_teardown_is_admitted` (positive control) and `torn_down_and_unknown_lifecycles_are_refused`. The positive-control counts now assert `>= 1` driver steps, because the counter covers instance, adapter and device steps, not only the instance.

New test in `tests/issue_2588_gpu_off_ffi.rs`: `gpu_off_is_honoured_across_ffi_surface` sets `NEAT_AI_DISCOVERY_GPU=off` in its own binary. It asserts that both `check_gpu_available` variants report the switch, that `analyze_parallel` returns `gpu_permanent`, and that teardown reports 0 admitted and 0 driver initialisations.

Edited existing test (accepts the two new admission files in the device-ledger inventory, still requiring settled audit outcomes): `tests/issue_2113_chunk_09c_device_sweep.rs::no_device_files_swept_row_is_still_pending`. It rejected any device-table row outside the #2242 and #2249 lists, which conflicted with `tests/issue_2249_chunk9_ledger_complete.rs`, which requires a row for every file under `src/analysis/gpu/`. The edit adds a `POST_SWEEP_ADDED_FILES` list for the two #2588 files, whose rows must open with `audited, no finding` or `audited, test-only`. No assertion was removed: unknown paths are still rejected and the #2242/#2249 checks are unchanged.

TDD note: these tests were not run red against the base branch, because the base has no lifecycle API and they do not compile there.

Process-lifecycle tests in `tests/issue_2588_gpu_process_worker.rs` (8):

- The real `neat_ai_discovery` supervised executable: `subprocess_preserves_gpu_off_probe_and_analysis_contract`, `subprocess_refuses_mismatched_supervisor_version_before_dispatch`, `subprocess_returns_native_validation_error_for_malformed_analysis` and `subprocess_eof_without_explicit_request_never_dispatches_probe`.
- Through the FFI with a parked fixture executable: `closing_process_lifecycle_kills_stalled_child_and_refuses_later_dispatch` (the stalled child is killed and reaped, a second lifecycle is unaffected, later dispatch is refused) and `memory_pressure_cancels_and_reaps_owned_analysis`. `process_lifecycle_routes_real_gpu_off_helper` runs the real helper through the production route.
- Cooldown state transfer: `supervised_worker_round_trips_existing_cooldown_without_gpu` drives the real supervised executable twice with a tracker already in cooldown. It asserts the returned tracker keeps the target in cooldown with the epoch advancing, an invalid analysis leaves the prior state intact, and the cooldown expires after enough further epochs. `tests/suppression_wiring_regression_1795.rs::process_lifecycle_preserves_cooldown_across_passes` repeats this through the public FFI route (on a host with no GPU it uses the same rejected-only recording as the in-process regression above it).

Edited test infrastructure: `tests/issue_2532_shell_script_coverage.rs` now runs the copied `benchmark-ci.sh` fixture through `bash` instead of executing it directly. A parallel test could fork while the copy's write descriptor was still open and produce a transient `ETXTBSY`. No assertion was changed.

Results on the final head (run locally in this container, which has no GPU):

- `cargo fmt --all -- --check` and `cargo clippy --all-targets -- -D warnings`: clean.
- `cargo test --lib -- admission lifecycle`: 30 passed, 0 failed.
- `tests/issue_2588_gpu_process_worker.rs`, `tests/issue_2588_gpu_off_ffi.rs`, `tests/suppression_wiring_regression_1795.rs`, `tests/issue_2113_chunk_09c_device_sweep.rs`, `tests/issue_2249_chunk9_ledger_complete.rs` and `tests/issue_2532_shell_script_coverage.rs`: all pass, 0 failed.
- `markdownlint-cli2` on `docs/FFI_API.md` and this summary: run by the babysitter after this change.
- The full CI test command (`cargo test -q --lib --tests --bins --all-features --no-fail-fast -- --test-threads=2`) and `./quality.sh` were not re-run on this head. CI runs them on the pushed head.

## Not done or not checked

- `./quality.sh` and the full test suite were not re-run locally on this head; see Results.
- The consumer-side pin and Deno FFI integration regression are not done here. They belong to stSoftwareAU/NEAT-AI#4204, which must call `open_gpu_process_lifecycle` to get the hard guarantee.
- No GPU run was possible: this container has no Vulkan driver, so GPU-on transitions inside the child are not exercised here. The cooldown transfer is tested through the real supervised executable and the FFI route without a GPU.
- The in-process lifecycle (`open_gpu_lifecycle`) remains a logical admission barrier only. It cannot abort a driver step registered before closure and does not claim an unload barrier.
- No independent Spec or Standards reviewer was run, because the issue has no acceptance-criteria heading.
- The inventory sentence "29 Rust files and 7 WGSL shaders" in `docs/audits/security-sweep-chunk-9-gpu-wgsl.md` was already stale before this PR and is left as is.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
