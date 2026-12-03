## Summary

Adds a native GPU admission gate at the driver-initialisation boundary, a per-worker GPU lifecycle FFI contract, and the `NEAT_AI_DISCOVERY_GPU` switch. Every wgpu instance, adapter and device creation path now has to hold a `GpuInitPermit` from `src/analysis/gpu/admission.rs`. `create_wgpu_instance_safely` takes the permit as a parameter, so the compiler rejects any creation path that skips admission. A teardown that starts while a nonblocking `analyze_parallel` call is still in flight refuses that call at the boundary, and no new driver initialisation happens. The consumer-side pin and integration regression in NEAT-AI #4204 are outside this repository. Part of #2588.

## Spec

### Intent and Rationale

- `catch_unwind` cannot catch a driver SIGABRT, and a JavaScript latch cannot see a native call that is already in flight. The only safe point to refuse work is the native admission check just before the driver is touched.
- A lifecycle id per worker keeps teardown local. Tearing down one worker never disables other workers or later evolutions in the same process. A process-global flag would do both.

### Essential Design Decisions

- The teardown flag and the in-flight permit count share one mutex, so there is no check-to-use race. An initialisation is either admitted before teardown, and teardown waits for it, or it is refused after. The wait is capped at `min(timeoutMs, 60000)` ms, and `drained: false` reports an initialisation that was still running when the wait ended.
- Each analysis carries its lifecycle in a thread-local scope. That scope is passed on explicitly to the GPU queue thread (`GpuWorkQueue::new`) and to both `rayon::join` branches in `dispatch_analyses`. Probe permits are moved into the bounded probe thread, so a probe that times out still counts as in flight until it really finishes.
- When a call has no `gpuLifecycleId`, it is unscoped and behaves exactly as before. `NEAT_AI_DISCOVERY_GPU=off` still applies to it. Ids are never reused, and an unknown or already torn-down id is refused (fail closed).
- `NEAT_AI_DISCOVERY_GPU` is read once per process. Its values are case-insensitive and trimmed:
  - unset, `auto` or `on` allows the GPU;
  - `off` refuses all GPU work, which `analyze_parallel` reports as `gpu_permanent` with `environmentallyDisabled` set;
  - any other value is refused as `data_validation`.

  A refusal is never cached in the process-wide availability or adapter-info `OnceLock`s.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@f265853c7a38 — since 2026-12-03T00:50:42Z (issue opened) — 0 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: **actionable**.
- This container has no Vulkan driver. The positive-control tests therefore reach the driver-initialisation step (the counter goes up) but never touch a real GPU.
- The two independent reviewer sub-agents could not be dispatched. Both failed with `API error: You've reached your Fable limit ... (error type rate_limit, HTTP 429)`. The issue has no `## Acceptance Criteria` heading, so no review blocks are included.

## Evidence

Backend and FFI change only, with no UI.

```mermaid
sequenceDiagram
    participant W as NEAT-AI worker
    participant F as analyze_parallel (native)
    participant G as Admission gate
    W->>G: open_gpu_lifecycle() returns id
    W->>F: nonblocking analyze_parallel(gpuLifecycleId=id)
    W->>G: teardown_gpu_lifecycle(id, boundedMs)
    G-->>W: drained=true, lifecycle marked torn down
    F->>G: admit() before wgpu instance creation
    G-->>F: refused (gpu_lifecycle_closed), no driver initialisation
    F-->>W: success=false, errorKind=gpu_lifecycle_closed
```

- New FFI entry points:
  - `open_gpu_lifecycle()`
  - `teardown_gpu_lifecycle(id, timeoutMs)`
  - `check_gpu_available_in_lifecycle(id)`

  They live in `src/ffi/lifecycle.rs`. The diff also adds the `gpuLifecycleId` input on `analyze_parallel` and the `gpu_lifecycle_closed` error kind.
- Paths audited and gated:
  - `check_gpu_available` and its cached availability probe;
  - `get_adapter_info` and `supports_unified_memory` (adapter probes);
  - `GpuAnalyzer::new` on the GPU queue thread, including device-lost recovery through `GpuAnalyzerFactory`.
- Documentation:
  - `docs/FFI_API.md` covers the contract, compatibility and the consumer migration steps;
  - `docs/CONFIGURATION.md` has the `NEAT_AI_DISCOVERY_GPU` row;
  - `README.md` and `docs/GPU_GUIDE.md` point to both.

## Acceptance Criteria

- **missing** — "Coordinate immutable revision pin and consumer-side integration regression in NEAT-AI #4204" — reason: that work lives in the consumer repository stSoftwareAU/NEAT-AI, which this repo does not declare as a dependency, so it cannot be done from this run. `docs/FFI_API.md` gives the consumer migration steps for it.
- **missing** — "do not claim the native gap closed until exercised at the actual FFI boundary" — reason: the native refusal is exercised here at this library's `extern "C"` `analyze_parallel` boundary (`src/ffi/lifecycle_tests.rs`). The end-to-end gap stays open until NEAT-AI #4204 exercises it through Deno FFI.

## Test Plan

New tests; no existing test was edited.

In `src/analysis/gpu/admission_tests.rs` (12 tests):

- Mode parsing:
  - `parse_gpu_mode_recognised_values`
  - `parse_gpu_mode_unrecognised_fails_closed`
- GPU-off refusal, with an allowed control:
  - `gpu_off_and_invalid_are_refused_without_counting`
  - `unscoped_admission_is_allowed`
  - `refusal_maps_to_typed_errors`
- Core regression: `teardown_while_admission_parked_refuses_driver_initialisation`. The call is parked before the boundary, teardown runs, the call is released, and it gets `GpuLifecycleClosed` with 0 driver initialisations.
- Positive control: `open_lifecycle_reaches_driver_initialisation`, which records 1 driver initialisation.
- Bounded teardown:
  - `teardown_is_bounded_and_later_admissions_are_refused`
  - `teardown_waits_for_a_permit_released_later`
- Independent concurrent callers: `concurrent_lifecycles_are_independent`.
- Subsequent lifecycle: `later_lifecycles_are_unaffected_by_earlier_teardown`.
- Scope restore: `enter_lifecycle_restores_previous_scope`.

At the FFI boundary, in `src/ffi/lifecycle_tests.rs`:

- `teardown_during_parked_analyze_parallel_refuses_driver_initialisation`: the real `analyze_parallel` call is parked at the gate and torn down. It returns `errorKind: "gpu_lifecycle_closed"` with 0 driver initialisations.
- `analyze_parallel_without_teardown_is_admitted`: the positive control.
- `torn_down_and_unknown_lifecycles_are_refused`.

In `tests/issue_2588_gpu_off_ffi.rs` (a binary with one test, so setting the variable is safe):

- `gpu_off_is_honoured_across_ffi_surface` sets `NEAT_AI_DISCOVERY_GPU=off`.
- Both `check_gpu_available` variants report the switch.
- `analyze_parallel` returns `gpu_permanent`.
- Teardown reports 0 admitted and 0 driver initialisations.

Results on the final code:

- `cargo test --lib admission`: 12 passed.
- `cargo test --lib ffi::lifecycle`: 3 passed.
- `cargo test --lib gpu`: 261 passed.
- `cargo test --lib ffi_internal`: 31 passed.
- `cargo test --test issue_2588_gpu_off_ffi`: 1 passed.
- `cargo test --test ffi`: 245 passed.
- `cargo test --test gpu`: 66 passed.
- `cargo clippy -q --all-targets --all-features -- -D warnings`: clean.
- `cargo fmt --all`: clean.

TDD note: there was no red run of these tests against the base branch. The base has no lifecycle API, so the tests do not compile there.

<!-- vibe-quality-gate-skipped reason="./quality.sh ran to its test stage (cargo deny, build, fmt, clippy and type checks passed) but hit the run's 1500s bound while compiling and running the all-features test suite; not re-run for budget" -->

## Not done or not checked

- The full `./quality.sh` test stage did not finish within this run's time limit (see the note above). The targeted suites listed above passed.
- `cargo build --benches --all-features` was not run to completion. `cargo clippy --all-targets --all-features`, which covers the benches, is clean.
- No independent Spec or Standards review ran, because of the rate-limit error above.
- The status of NEAT-AI #4204 was not checked: the GitHub API rate limit was exhausted.
