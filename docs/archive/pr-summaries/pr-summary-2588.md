## Summary

Adds a native GPU admission gate at the driver-initialisation boundary, a per-worker GPU lifecycle FFI contract, and the `NEAT_AI_DISCOVERY_GPU` switch. Every wgpu instance, adapter and device creation path now has to hold a `GpuInitPermit` from `src/analysis/gpu/admission.rs`. `create_wgpu_instance_safely` takes the permit as a parameter, so the compiler rejects any creation path that skips admission. A permit is a reservation only: immediately before each native driver step (instance, adapter and device creation) the holder calls `GpuInitPermit::begin_driver_start`, which re-checks closure under the lifecycle mutex. A lifecycle closed after admission but before the driver step therefore refuses that step with `gpu_lifecycle_closed`, and no new driver initialisation happens, even when the bounded drain timed out with `drained: false`. A synchronous `close_gpu_lifecycle(id)` closes admission without waiting, separate from the bounded `teardown_gpu_lifecycle` drain. The per-module synapse and neuron availability checks use the same refusal-preserving guard (`GpuAnalyzer::require_available`), so a teardown that lands after `analyze_all` passed its initial check still reports `gpu_lifecycle_closed`, not `gpu_permanent`. Closes #2588.

The consumer-side immutable revision pin and integration regression belong to stSoftwareAU/NEAT-AI#4204, which is open and tracks them. This PR does not claim the end-to-end gap closed. The refusal is exercised here at this library's own `extern "C"` `analyze_parallel` boundary, and the Deno FFI path is exercised once NEAT-AI#4204 pins this revision.

## Spec

### Intent and Rationale

- `catch_unwind` cannot catch a driver SIGABRT, and a JavaScript latch cannot see a native call that is already in flight. The only safe point to refuse work is the native admission check just before the driver is touched.
- A lifecycle id per worker keeps teardown local. Tearing down one worker never disables other workers or later evolutions in the same process. A process-global flag would do both.

### Essential Design Decisions

- The closure flag, the in-flight permit count and the driver-start counter share one mutex. Admission and every driver start take it, so a start is either ordered before closure (and counted) or refused after it: an earlier permit never authorises a later start (`begin_driver_start`, called before `wgpu::Instance::new`, `request_adapter` and `request_device` on every creation path). The mutex is released before the foreign call, so a driver call that began before closure cannot be aborted in-process. It stays an outstanding permit until it returns. That is why this PR does not claim an unload barrier, and a consumer that needs a killable wedged driver must isolate GPU work in a separate process (documented in `docs/FFI_API.md`, not implemented here). `close_gpu_lifecycle` is the prompt synchronous closure (short state work only, never waits for a driver); `teardown_gpu_lifecycle` is the bounded drain. The drain wait is capped at `min(timeoutMs, 60000)` ms, and `drained: false` reports a permit that was still held when the wait ended. `drained: true` is an initialisation drain only: it does not prove outstanding native FFI calls or GPU threads have exited, so it is not permission to unload the library. `docs/FFI_API.md` gives a shutdown sequence (stop new calls, tear down, wait for outstanding native calls, free results, only then unload; keep the library loaded if activity stays unjoined), and `docs/GPU_GUIDE.md` no longer calls the teardown a safe unload.
- Each analysis carries its lifecycle in a thread-local scope. That scope is passed on explicitly to the GPU queue thread (`GpuWorkQueue::new`) and to both `rayon::join` branches in `dispatch_analyses`. Probe permits move into the bounded probe thread, so a probe that times out still counts as in flight until it really finishes.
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
    W->>G: open_gpu_lifecycle() returns id
    W->>F: nonblocking analyze_parallel(gpuLifecycleId=id)
    W->>G: close_gpu_lifecycle(id) synchronously
    W->>G: teardown_gpu_lifecycle(id, boundedMs)
    G-->>W: drained=false if a permit is still held
    F->>G: begin_driver_start() before wgpu instance creation
    G-->>F: refused (gpu_lifecycle_closed), no driver initialisation
    F-->>W: success=false, errorKind=gpu_lifecycle_closed
```

- New FFI entry points in `src/ffi/lifecycle.rs`: `open_gpu_lifecycle()`, `close_gpu_lifecycle(id)` (synchronous closure), `teardown_gpu_lifecycle(id, timeoutMs)` (bounded drain) and `check_gpu_available_in_lifecycle(id)`. The diff also adds the `gpuLifecycleId` input on `analyze_parallel` and the `gpu_lifecycle_closed` error kind.
- Creation paths audited: `wgpu::Instance::new` appears once in `src/`, inside `create_wgpu_instance_safely`, which calls `begin_driver_start(Instance)` first. The adapter and device requests in the probe, `get_adapter_info_internal` and `GpuAnalyzer::new` each call `begin_driver_start(Adapter|Device)` first. Its three callers are gated:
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
- Driver-start boundary: `earlier_permit_does_not_authorise_a_start_after_closure` (a permit held across closure is refused at every stage, nothing counted, the permit stays outstanding), `unscoped_permit_always_starts`, and `refused_driver_start_is_not_cached` (a refusal is returned typed and leaves the cache cell empty).
- Independent concurrent callers: `concurrent_lifecycles_are_independent`. Subsequent lifecycle: `later_lifecycles_are_unaffected_by_earlier_teardown`. Scope restore: `enter_lifecycle_restores_previous_scope`.

Tests at the FFI boundary in `src/ffi/lifecycle_tests.rs` (8): `teardown_during_parked_analyze_parallel_refuses_driver_initialisation` drives the real `extern "C"` `analyze_parallel`, parks it before admission, tears down, and asserts `errorKind: "gpu_lifecycle_closed"` with 0 driver initialisations. `closure_after_admission_before_driver_start_refuses_the_start` is the review's regression: it parks the real `analyze_parallel` probe after admission but before the driver start (and bypasses the process-wide availability cache so earlier tests cannot hide the path), calls `close_gpu_lifecycle`, lets `teardown_gpu_lifecycle(id, 20)` time out with `drained: false` and one in-flight permit, releases, and asserts `errorKind: "gpu_lifecycle_closed"`, 0 driver initialisations, one refused admission and the permit released. `synchronous_close_refuses_ffi_calls_before_drain_is_dispatched` covers synchronous closure with an outstanding permit, and three `late_teardown_*_ffi_is_lifecycle_closed` tests cover a teardown landing at the per-module checks. The others are `analyze_parallel_without_teardown_is_admitted` (positive control) and `torn_down_and_unknown_lifecycles_are_refused`. The positive-control counts now assert `>= 1` driver steps, because the counter covers instance, adapter and device steps, not only the instance.

New test in `tests/issue_2588_gpu_off_ffi.rs`: `gpu_off_is_honoured_across_ffi_surface` sets `NEAT_AI_DISCOVERY_GPU=off` in its own binary. It asserts that both `check_gpu_available` variants report the switch, that `analyze_parallel` returns `gpu_permanent`, and that teardown reports 0 admitted and 0 driver initialisations.

Edited existing test (accepts the two new admission files in the device-ledger inventory, still requiring settled audit outcomes): `tests/issue_2113_chunk_09c_device_sweep.rs::no_device_files_swept_row_is_still_pending`. It rejected any device-table row outside the #2242 and #2249 lists, which conflicted with `tests/issue_2249_chunk9_ledger_complete.rs`, which requires a row for every file under `src/analysis/gpu/`. The edit adds a `POST_SWEEP_ADDED_FILES` list for the two #2588 files, whose rows must open with `audited, no finding` or `audited, test-only`. No assertion was removed: unknown paths are still rejected and the #2242/#2249 checks are unchanged.

TDD note: these tests were not run red against the base branch, because the base has no lifecycle API and they do not compile there.

Results on the final head:

- `cargo fmt --all` and `cargo clippy --all-targets -- -D warnings`: clean.
- `cargo test -q --lib --tests --bins --all-features --no-fail-fast -- --test-threads=2` (the CI "Run tests" command): all 327 test binaries pass with 0 failures, including the sweep-ledger checks in `tests/issue_2113_chunk_09c_device_sweep.rs`. An earlier CI failure there came from moving the `GpuUnavailable` construction into `GpuAnalyzer::require_available`. The CPU-fallback cross-check table in `docs/audits/security-sweep-chunk-9-gpu-wgsl.md` now cites `gpu_is_available`, `gpu_availability_admitted` and `require_available` at their current lines.
- `markdownlint-cli2` on `docs/FFI_API.md` and this summary: 0 issues.
- `./quality.sh` was not re-run on this head.

## Not done or not checked

- `./quality.sh` was not re-run on this head; only the formatter, clippy and the full CI test command above were.
- The consumer-side pin and Deno FFI integration regression are not done here. They belong to stSoftwareAU/NEAT-AI#4204.
- No independent Spec or Standards reviewer was run, because the issue has no acceptance-criteria heading.
- The inventory sentence "29 Rust files and 7 WGSL shaders" in `docs/audits/security-sweep-chunk-9-gpu-wgsl.md` was already stale before this PR and is left as is.
- CI has not yet run on the final head.
- The in-process design cannot abort a driver call that began before closure; it guarantees only that no step begins after closure and keeps the started one visible as an outstanding permit. Killable-process isolation is documented as the option for a hard guarantee and is not implemented here.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
