# 🔌 FFI API Reference

This document contains the detailed FFI API reference, JSON interface specifications,
and streaming recording API for NEAT-AI-Discovery. For a high-level overview, see
[README.md](../README.md).

---

## 📦 Exported Symbols

The library exposes a Deno FFI-friendly symbol set. The authoritative list of exported
symbols lives under `src/ffi/` (`mod.rs`, `analysis.rs`, `gpu.rs`, `recording.rs`,
`utilities.rs`) as `#[unsafe(no_mangle)] pub extern "C"` functions.

The most commonly used entry points are:

- **GPU probe**: `check_gpu_available()` (returns JSON)
- **GPU lifecycle** (Issue #2588): `open_gpu_lifecycle`, `check_gpu_available_in_lifecycle`, `close_gpu_lifecycle`, `teardown_gpu_lifecycle` — see [GPU lifecycle contract](#gpu-lifecycle-contract-issue-2588)
- **Version probe**: `get_library_version()` (returns JSON)
- **Recording**:
  - Streaming: `start_discovery_session`, `append_discovery_records`, `finish_discovery_session`, `cancel_discovery_session`
  - Single-call: `record_discovery` (avoid for large runs; prefer streaming to prevent JS/V8 string limits)
- **Analysis**: `rank_focus_neurons`, `analyze_parallel`, `cancel_analysis`, `cancel_analysis_memory_pressure`, `reset_cancellation`, `is_analysis_active`
- **Utilities**: `merge_discovery_parquet`, `read_discovery_records_ffi`, `export_visualisation_snapshot`
- **Calibration**: `get_calibration_summary` (returns JSON)
- **Lifecycle / cleanup**: `cleanup_discovery_lib` (call before process exit), `cleanup_discovery_dir`, `clean_orphaned_discovery_dirs`
- **Memory usage**: `discovery_memory_usage_bytes()` (returns `u64`)
- **Memory management**: `free_discovery_result`

---

## 🔗 `merge_discovery_parquet` — Non-destructive Merge (Issue #1900)

The merge is atomic and validating: nothing touches `output_file` until every
input has been read successfully.

- Inputs are read into a uniquely named sibling temporary file, created with
  exclusive creation so an existing file or symlink is left alone. The file is
  renamed onto `output_file` only after the merged writer closes cleanly.
- Every input's schema is validated against the discovery schema before any of
  its batches are appended; a foreign schema fails the merge.
- Listing `output_file` among `input_files` is rejected with an error rather
  than truncating an input.
- An input that resolves to the reserved `{output_file}.tmp` path is also
  rejected before writing, preserving recordings retained at that path.
- On any failure only the temporary file created by this merge call is
  removed, and an existing `output_file` keeps its original bytes; the FFI
  response reports `success: false`.

```mermaid
flowchart TD
    A[merge_discovery_parquet] --> B{input aliases output or reserved output.tmp?}
    B -- yes --> E[Error: destination untouched]
    B -- no --> C[Create unique sibling with create_new]
    C -- collision --> C
    C -- created --> D[Write inputs and validate each schema]
    D -- any failure --> F[Remove only this call's temp] --> E
    D -- all inputs read --> G[Rename temp to output_file]
```

---

## 🛡️ Discovery Parquet Schema Validation (Issue #1901)

Every read path (`read_discovery_records_ffi`, the analysis loaders, and each
`merge_discovery_parquet` input) validates the file's Arrow schema before a
single row is decoded. Per column, the validator checks the **name**, the
**`DataType`**, and **nullability** against the writer's schema:

| Column | Type | Nullable |
|--------|------|----------|
| `obs_index` | `UInt32` | no |
| `neuron_uuid` | `Utf8` | no |
| `value` | `Float32` | **yes** — nulls decode to `None` |
| `activation` | `Float32` | no |
| `errors` | `List<Float32>` (non-null elements) | no |

A file declaring any non-null column as nullable is rejected outright: Arrow's
`value()` returns the physical buffer contents for a null slot, so a null
`neuron_uuid` would decode as `""` (forming a bogus neuron group) and a null
`activation` as `0.0` (indistinguishable from a genuine zero in MSE/MAE
scoring). A discovery Parquet with null activations is not partially usable, so
the whole file fails loudly rather than silently substituting defaults.

---

## 🧠 Rust-side Memory Usage (Issue #1027)

The Rust library allocates memory outside V8's heap, making it invisible to
Deno-side memory monitors. Use `discovery_memory_usage_bytes()` to query the
current Rust allocator usage and combine it with `Deno.memoryUsage().heapUsed`
for accurate total-process memory monitoring.

- **Symbol**: `discovery_memory_usage_bytes`
- **Input**: no arguments
- **Output**: `u64` — current Rust heap allocation in bytes
- **Overhead**: reads a single atomic counter; suitable for polling every 5–30 seconds
- **Panic safety**: catches panics and returns `0` on failure

### Example (Deno FFI)

```typescript
const lib = Deno.dlopen("libneat_ai_discovery.dylib", {
  discovery_memory_usage_bytes: { parameters: [], result: "u64" },
});

const rustBytes = lib.symbols.discovery_memory_usage_bytes();
const v8Bytes = Deno.memoryUsage().heapUsed;
const totalBytes = rustBytes + BigInt(v8Bytes);
```

---

## ⚡ Analysis Parameters (Issue #1028, #1029, #1020)

The `analyze_parallel` input accepts additional parameters to control resource
usage and candidate selection behaviour:

### GPU Lifecycle Scope (`gpuLifecycleId`, Issue #2588)

- **Field**: `gpuLifecycleId` (optional `u64`) — an id from `open_gpu_lifecycle()`.
  Absent means legacy, unscoped behaviour. Present scopes every GPU initialisation
  the call reaches to that lifecycle. See the
  [GPU lifecycle contract](#gpu-lifecycle-contract-issue-2588).

### Memory Budget (`maxAnalysisMemoryMb`)

Limits the Rust-side memory consumption during the analysis phase. When the
allocated memory exceeds the budget, analysis returns early with
`memoryBudgetExceeded: true` in the output. For guidance on how this
interacts with cache tier selection, see
[CACHE_TUNING.md](CACHE_TUNING.md).

- **Field**: `maxAnalysisMemoryMb` (optional `u64`)
- **Default**: no limit
- **Checkpoints**: before GPU work submission and after parquet loading
- **Output field**: `memoryBudgetExceeded` (`bool`) — `true` if analysis
  aborted due to exceeding the budget

### Analysis Deadline (`analysisDeadlineMs`)

Sets a wall-clock deadline for the analysis phase. Detection modules abort
early when the deadline is reached, returning whatever candidates have been
found so far. Coverage improves over repeated runs.

- **Field**: `analysisDeadlineMs` (optional `u64`)
- **Default**: no deadline
- **Behaviour**: deadline is passed to the record cache and detection dispatch

#### Shared across focus selection (Issue #1407)

Focus selection (`rank_focus_neurons`) runs as a **separate** FFI call before
`analyze_parallel`. To stop the two phases opening independent time windows,
`rank_focus_neurons` now also accepts `analysisDeadlineMs` — pass the **same
absolute** discovery deadline (ms-since-epoch) to both calls. Focus selection
then bills against that one deadline and aborts at whichever is sooner: the
shared deadline or the `NEAT_AI_DISCOVERY_FOCUS_RANKING_BUDGET_MS` wall-clock
budget.

Because the deadline is absolute, time consumed by focus selection (plus its
parquet load) naturally shrinks the window left for synapse/neuron analysis —
the later phase sees the remaining budget, not a fresh full window. When
`analysisDeadlineMs` is omitted from the focus call, the legacy budget-only
behaviour applies (backwards compatible).

```mermaid
sequenceDiagram
    participant Host as NEAT-AI (caller)
    participant Focus as rank_focus_neurons
    participant Analysis as analyze_parallel
    Note over Host: compute ONE absolute deadline D (ms-since-epoch)
    Host->>Focus: analysisDeadlineMs = D
    Note over Focus: abort at min(D, focus budget)
    Focus-->>Host: ranked focus neurons
    Host->>Analysis: analysisDeadlineMs = D
    Note over Analysis: remaining window = D − now (already reduced by focus)
    Analysis-->>Host: candidates
```

### Wall-Clock Cap (`maxDiscoveryWallClockMinutes`) — Issue #1098

Caps the total elapsed time from discovery start (recording + analysis),
regardless of how recording and analysis budgets are split. The analysis
deadline is clamped to `min(analysis_deadline, discovery_start + wall_clock_cap)`.

- **Field**: `maxDiscoveryWallClockMinutes` (optional `u64`, minutes)
- **Default**: when the field is omitted, the cap comes from
  `NEAT_AI_DISCOVERY_MAX_WALL_CLOCK_MINUTES` (clamped to 1–120, default 20
  minutes). There is no "no cap" case. A value supplied in the FFI request is
  clamped to 1–120, and a warning is logged when clamping changes it (Issue #2460).
- **Behaviour**: when set, `refreshAnalysisTimeout()` (TypeScript side) and
  the Rust analysis engine both respect the overall wall-clock limit,
  preventing total discovery time from exceeding the configured cap

### Temperature (`temperature`)

Controls the exploration-exploitation balance during candidate selection.
Higher temperatures encourage exploration of more diverse candidates; lower
temperatures focus on the highest-scoring candidates.

- **Field**: `temperature` (`f32`)
- **Default**: `1.0` (neutral — no effect on thresholds)
- **Range**: `0.01` to `5.0`
- **Cooling**: callers can implement cooling schedules (linear or exponential)
  by decreasing this value across generations
- **Finitude (Issue #2136)**: the field carries
  `#[serde(deserialize_with = "deserialise_temperature")]` on all four analysis
  request structs (`AnalyzeParallelInput`, `AnalyzeSynapsesInput`,
  `AnalyzeNeuronsInput`, `AnalyzeAllInput`), so a JSON number that is finite as
  an `f64` but overflows the `f32` it is stored in (`1e39`, magnitude above
  ~3.4e38) is rejected with a parse error rather than narrowed silently to
  `Infinity`. `1e400` was already refused by `serde_json`'s own number parser.
  Of those four structs only `AnalyzeParallelInput` is deserialised from a
  shipped FFI payload (`analyze_parallel`); the other three are constructed in
  Rust, so their guard is consistency cover rather than a live boundary — see
  the Validated FFI Surface table below. Values outside the valid range are
  **not** rejected — they are clamped to `[0.01, 5.0]` by the scaling functions
  as before.

When `NEAT_AI_DISCOVERY_MH_TEMPERATURE` is also set, Metropolis-Hastings
probabilistic acceptance is applied to synapse candidates, allowing
occasionally weaker candidates through to maintain search diversity.

### Phase Gating (`includeSynapseAnalysis` / `includeNeuronAnalysis`, Issue #1937)

`analyze_parallel` runs two independent analysis phases — synapse discovery and
neuron discovery. Each phase can be switched off so a caller can run
neuron-only or synapse-only discovery (for example, to spend the full time
budget on one phase, or to skip a phase that is not relevant to the current
generation).

- **Field**: `includeSynapseAnalysis` (optional `bool`)
- **Field**: `includeNeuronAnalysis` (optional `bool`)
- **Default**: `true` for both — when the field is absent the corresponding
  phase runs, preserving existing behaviour.
- **Behaviour when `false`**: the corresponding phase is skipped entirely (no
  GPU work is submitted for it) and **its output fields are omitted from the
  response JSON** rather than emitted as empty values.

When `includeSynapseAnalysis` is `false`, the following fields are absent from
the output:

- `helpfulSynapses`
- `harmfulSynapses`
- `synapseDiagnostics`
- `synapseGpuUsed`
- `synapseMetadata`
- `synapseWeightUpdates`
- `coordinatedStructuralCandidates`
- `candidateClusters`

When `includeNeuronAnalysis` is `false`, the following fields are absent:

- `helpfulNeurons`
- `neuronDiagnostics`
- `neuronGpuUsed`
- `neuronMetadata`

When **both** are `false`, both phases are skipped and the call returns early
with `success: true` and none of the phase-specific fields above. Callers must
therefore treat a missing field as "phase not run", not as "phase ran and found
nothing" — the absence of, say, `helpfulSynapses` means synapse analysis was
disabled, whereas an empty `helpfulSynapses: []` means it ran and produced no
candidates.

### Experiment Record (Issue #2630)

- **Field**: `experiments` (optional object, output only)
- **Content**: one entry per discovery experiment, currently `moduleRanking` and
  `evidenceFusion` (Issue #2631). Each holds the settings the run used and where each came from, the seed, the
  inputs, the budget, the status and what the experiment did.

The field is present on every successful analysis, including a control run and a
run with no candidates or a passed deadline. It is absent when the call fails;
the record is then logged. A caller that does not know the field can ignore it.

A returned coordinated candidate whose run took part carries the run and
candidate IDs at the end of its `comment`, after ` | `. With both experiments
there is one such note for each. The text before the notes is unchanged, so
existing module prefixes still parse. See
[Module-History Ranking](DISCOVERY_TYPES.md#module-history-ranking) and
[Evidence Fusion](DISCOVERY_TYPES.md#evidence-fusion).

### Cancellation Signal (Issue #1047)

Allows the host process to request graceful shutdown of in-flight analysis
(e.g. when SIGTERM arrives due to `max-task-hours exceeded`).

- **Symbol**: `cancel_analysis` — sets a global `AtomicBool` flag
  - **Input**: no arguments
  - **Output**: no return value
  - **Thread safety**: safe to call from any thread at any time
- **Symbol**: `cancel_analysis_memory_pressure` — cancel due to CRITICAL memory
  pressure (Issue #1099)
  - **Input**: no arguments
  - **Output**: no return value
  - **Behaviour**: sets **both** the general cancellation flag and a
    memory-pressure-specific flag, so the pipeline can report the specific
    reason (`environmentalGates.memoryPressureCancelled: true`) and the host can
    take additional recovery actions (e.g. clearing WASM caches, evicting
    discovery buffers). Call this instead of `cancel_analysis` when the memory
    monitor detects CRITICAL pressure (e.g. ≥85% heap usage).
  - **Thread safety**: safe to call from any thread at any time
- **Symbol**: `reset_cancellation` — clears the flag before a new analysis run
  - Called automatically at the start of `analyze_all`, but can also be
    called explicitly by the host
- **Behaviour**: the analysis pipeline checks the flag at every
  `deadline_passed()` call site and at parquet batch boundaries. When
  cancelled, the pipeline returns a partial result with
  `cancelled: true` instead of an error.
- **Output field**: `cancelled` (`bool`) — `true` when the host requested
  shutdown via `cancel_analysis()`; results are partial but valid.
  The `error_kind` is `"cancelled"` (not retryable).
- **Panic safety** (Issue #2089): all three symbols are wrapped in
  `panic::catch_unwind`, so no unwind can cross the C boundary and terminate the
  host process.

### Analysis Lifecycle Guard (Issue #1048)

Prevents the host from deleting the parquet temp directory while analysis is
still reading from it.

- **Symbol**: `is_analysis_active` — returns `1` if any analysis invocation is
  in-flight, `0` otherwise
  - **Input**: no arguments
  - **Output**: `i32` (`1` = active, `0` = idle)
  - **Thread safety**: safe to call from any thread at any time
  - **Panic safety** (Issue #2089): wrapped in `panic::catch_unwind`, and the
    guard answers `1` ("active") rather than `0` if it ever fires — the
    fail-safe answer is the one that makes the host wait instead of deleting a
    temp directory an in-flight analysis is still reading.
- **Recommended shutdown sequence**:
  1. Call `cancel_analysis()` when SIGTERM arrives
  2. Wait for `analyze_parallel` / `rank_focus_neurons` FFI call to return
  3. Optionally poll `is_analysis_active()` until it returns `0`
  4. Delete the `.discovery/<uuid>/` temp directory
- **Rust-side guard**: the `RecordCache`, `LruRecordCache`, and
  `CompressedLruRecordCache` hold an open file handle to the parquet file.
  On Unix, this keeps the inode alive even if the path is unlinked, so
  in-flight reads succeed even under a race condition.

---

## 📈 Calibration Summary (Issue #605)

Query the per-module prediction-calibration summary accumulated in a
`DiscoveryHistory`. Controllers use it to inspect how well each module's
predicted gains have matched observed outcomes.

Non-finite Rust-side observations are skipped with a warning. The reported
mean absolute error and bias stay finite by saturating values that exceed the
`f64` range. Calibration uses finite ratios only and reports the neutral factor
`1.0` when no usable ratios remain; otherwise the factor is clamped to
`[0.1, 10.0]`.

- **Symbol**: `get_calibration_summary`
- **Input**: JSON string carrying the serialised discovery history:

  ```json
  {
    "discoveryHistory": "<serialised DiscoveryHistory JSON string>"
  }
  ```

- **Output**: JSON string:

  ```json
  {
    "success": true,
    "calibrationSummary": [
      {
        "moduleName": "saturation",
        "candidateType": "addSynapse",
        "sampleCount": 10,
        "meanAbsoluteError": 0.02,
        "bias": 0.01,
        "calibrationFactor": 0.95
      }
    ]
  }
  ```

- **Errors**: on failure, `success` is `false`, `calibrationSummary` is empty,
  and `error` / `errorKind` / `retryable` describe the failure. A history whose
  per-neuron entry violates `successes <= attempts` is rejected here rather than
  mis-scored later, with an error naming the offending neuron UUID and both
  counts (Issue #1906).
- **Memory**: the returned pointer **must** be freed with `free_discovery_result`.

---

## 🧹 Library Lifecycle & Directory Cleanup

### Library Shutdown (`cleanup_discovery_lib`, Issue #994)

Shut down the background threads (deadlock-detector and signal-handler) spawned
by the library. **The host must call this before process exit** — without it,
those threads may keep the host process alive after all FFI work has finished.

- **Symbol**: `cleanup_discovery_lib`
- **Input**: no arguments
- **Output**: no return value
- **Idempotent**: safe to call multiple times and from any thread.

### Library Stays Loaded on Linux (Issue #2662)

On Linux the library is linked with `-z nodelete` (from `build.rs`), so
`Deno.dlopen`'s close, including the one when the worker that opened it ends,
leaves the code mapped until the process exits and Rust's thread-exit clean-up
never runs unmapped code. A later open in the same process reuses the same
mapping and its global state, so a rebuilt library is picked up only by a new
process. Other platforms are linked without the flag, and the ordering in the
[GPU lifecycle contract](#gpu-lifecycle-contract-issue-2588) still applies
everywhere.

### Discovery Directory Cleanup (`cleanup_discovery_dir`, Issue #1100)

Atomically remove a single discovery temp directory tree in one recursive call,
so the lock file is never absent while the directory still exists.

- **Symbol**: `cleanup_discovery_dir`
- **Input**: JSON string:

  ```json
  { "tempDir": "/path/to/.discovery/abc123" }
  ```

- **Output**: JSON string. When another actor already removed the directory,
  `alreadyGone` is `true` with `success: true` (no error):

  ```json
  { "success": true, "alreadyGone": false }
  ```

- **Path validation** (Issue #1866): `tempDir` is recursively deleted, so it is
  accepted only when it is positively identifiable as a discovery directory —
  a path component contains `.discovery`, **or** the directory contains
  `discovery.lock`, `.discovery.lock` or `discovery_data.parquet`. Paths containing `..`,
  symlinked directories, and non-directories are refused. A rejected path
  yields `{"success": false, "errorKind": "data_validation", "retryable": false}` and nothing is
  removed. The check runs before any existence probe, so a non-existent path
  outside a discovery root is also refused rather than reported as
  `alreadyGone`. Every accepted removal logs its resolved canonical path at
  `info!` level as an audit trail.
- **Memory**: the returned pointer **must** be freed with `free_discovery_result`.

### Orphaned Directory Sweep (`clean_orphaned_discovery_dirs`, Issue #1100)

Scan a base directory for orphaned discovery directories (subdirectories with
neither a `discovery.lock` nor a `.discovery.lock` file) and remove them. `NotFound` races are suppressed because
the async cleanup actor may have removed a directory between the orphan check and
the removal call.

- **Symbol**: `clean_orphaned_discovery_dirs`
- **Input**: JSON string:

  ```json
  { "baseDir": "/path/to/.discovery" }
  ```

- **Output**: JSON string:

  ```json
  { "success": true, "removed": 2, "alreadyGone": 0, "claimed": 0, "removalErrors": [] }
  ```

- **Claim re-check** (Issue #1903): the orphan decision and the removal are two
  separate calls, so a session can claim a directory in between and lose its
  in-flight data. The lock file is therefore re-read immediately before the
  removal syscall, and the directory is left in place when it is present. Such a
  directory is counted under `claimed` — neither `removed` nor an entry in
  `removalErrors`. `claimed` also counts directories modified after the scan
  started (the age floor), so a session starting mid-sweep is never a candidate.
  The lock probe uses `symlink_metadata` and fails closed: only a `NotFound`
  error means "no lock", so a dangling-symlink `discovery.lock` or a permissions
  error leaves the directory in place.
- **Lock-file names** (Issue #2256): both spellings mark a directory as in use —
  `discovery.lock` and `.discovery.lock` (leading dot), the name NEAT-AI's
  `src/discovery/DiscoveryCleanup.ts` writes. The orphan check, the claim
  re-check and the `cleanup_discovery_dir` contents check all honour either
  name, so a live NEAT-AI session is never swept.
- **Memory**: the returned pointer **must** be freed with `free_discovery_result`.

---

## 🖥️ Checking for a Usable GPU

Discovery **requires a GPU** — there is no CPU fallback. On machines without a
suitable GPU, controllers must disable discovery entirely.

- **Symbol**: `check_gpu_available`
- **Input**: no arguments
- **Output**: JSON string:

  ```json
  {
    "success": true,
    "gpuAvailable": true,
    "deviceType": "discrete",
    "softwareAdapter": false
  }
  ```

  `reason` is `skip_serializing_if = "Option::is_none"`, so on the success
  path the key is **absent** — never `null`. `deviceType` and `softwareAdapter`
  are likewise present only when `gpuAvailable` is `true` — both keys are
  absent (not `null`) when it is `false`.

  When GPU is unavailable (Issue #1419):

  ```json
  {
    "success": true,
    "gpuAvailable": false,
    "reason": "No GPU adapter found. Discovery disabled on this machine...",
    "errorKind": "gpu_permanent",
    "retryable": false
  }
  ```

- When `"gpuAvailable"` is `false`, controllers should treat discovery as disabled.
  Discovery hard-requires a GPU — running a pass on a GPU-less host produces a
  guaranteed `0 candidates` result that is indistinguishable from genuine search
  exhaustion, so controllers must branch on this verdict **before** scheduling a
  pass. There is no CPU fallback; do not advertise one.
- When `"gpuAvailable"` is `true`, controllers may safely schedule discovery jobs.
- **Capability verdict (Issue #1419)**: when `"gpuAvailable"` is `false`, the
  response also carries a structured `errorKind`/`retryable` pair so controllers
  can distinguish a permanent skip from a transient retry without scraping the
  `reason` text:
  - `"errorKind": "gpu_permanent"`, `"retryable": false` — no usable GPU on this
    host. Skip discovery cleanly with a logged reason; do not retry.
  - `"errorKind": "gpu_transient"`, `"retryable": true` — a transient GPU failure
    (device lost, creation failure). Retrying may succeed.
  - `"errorKind": "memory_exhausted"`, `"retryable": true` — minimum system
    memory was not met; retry after freeing resources.
- **Probe timeout (Issue #2332)**: the adapter/device request is bounded by
  `GPU_INIT_TIMEOUT_SECS` (30s). A driver that never answers yields
  `"success": false`, `"gpuAvailable": false`, `"errorKind": "gpu_permanent"`,
  `"retryable": false` with `reason` "GPU capability probe timed out after
  30s", and trips the process-wide GPU breaker, so later analysis calls fail
  fast instead of hanging. Treat it like any other permanent skip.
- **Software adapter (Issue #2318)**: a CPU rasteriser such as Mesa
  lavapipe/llvmpipe still passes the capability gate and reports
  `"gpuAvailable": true`, but with `"softwareAdapter": true` and
  `"deviceType": "software"`. Discovery on it runs far slower than on a real
  GPU, so controllers that require actual GPU hardware should gate on
  `softwareAdapter` rather than assuming `gpuAvailable: true` means a discrete
  or integrated GPU was found. The same `deviceType` classification also
  appears as `gpuInfo.deviceType` on analysis responses.

### 🌏 Platform-specific GPU behaviour

- **macOS**: GPU (Metal) should always be available. If `gpuAvailable` is `false`,
  this is treated as an error (`success: false`).
- **Linux**: GPU may not be available on headless servers without GPU hardware
  or without proper permissions to access `/dev/dri` devices. If `gpuAvailable`
  is `false`, this is **not** an error (`success: true`) — discovery is simply
  disabled on that machine.

  **Note:** On Linux, the library only probes the Vulkan backend (not OpenGL/EGL)
  to avoid panics from EGL initialisation errors on systems without proper GPU
  drivers.

### 🧯 Wedged GPU — `"errorKind": "gpu_wedged"` (Issue #1932)

A GPU that is **present but no longer answering** is reported with its own kind
so the host stops treating it as a deadline problem:

```json
{
  "success": false,
  "schemaVersion": "2",
  "error": "GPU wedged: GPU helpful batch evaluation timed out after 300s (abandoned GPU threads: 1). The GPU will not answer for the remainder of this process — retrying or extending the deadline cannot recover it; restart the worker externally.",
  "errorKind": "gpu_wedged",
  "retryable": false
}
```

- **`retryable` is always `false`.** Unlike `"timeout"` — which means "retryable
  with a longer deadline" — a wedged GPU answers nothing for the rest of the
  process. Extending the analysis deadline or issuing a fresh analysis only
  burns another 60–300 s per attempt.
- **Host action**: stop scheduling discovery for this process and let the
  supervisor restart the worker. The library never self-recovers — the
  process-wide circuit breaker (Issue #1930) is one-way by design.
- **Sources**: every GPU circuit-breaker trip site — a batch submission that the
  GPU never answered, a work queue that never accepted the request, a GPU
  initialisation that never completed, and every call suppressed afterwards by
  the tripped breaker.
- **`abandoned GPU threads: N`** in the message is the process-wide count of GPU
  threads that would not exit and were leaked. With the breaker in place it must
  never exceed 1 per process.

Kinds this does **not** change:

| `errorKind` | `retryable` | Meaning |
|-------------|-------------|---------|
| `gpu_permanent` | `false` | No usable GPU on this host — skip discovery entirely |
| `gpu_transient` | `true` | Device lost / driver reset — a fresh attempt may succeed |
| `gpu_wedged` | `false` | Device present but wedged for this process — restart the worker |
| `gpu_lifecycle_closed` | `false` | The caller's GPU lifecycle was torn down (or is unknown) — expected at teardown, open a new lifecycle for a later evolution |
| `timeout` | `true` | A genuine deadline overrun — a longer deadline may succeed |

```mermaid
flowchart TD
    F[GPU failure] --> K{errorKind}
    K -- gpu_transient --> R[Retry the pass]
    K -- timeout --> D[Extend the deadline and retry]
    K -- gpu_permanent --> S[Skip discovery on this host]
    K -- gpu_wedged --> X[Stop this process's discovery<br/>restart the worker externally]
    K -- gpu_lifecycle_closed --> L[Expected at teardown, stop this lifecycle<br/>open a new one for the next evolution]
```

---

## 🔒 GPU lifecycle contract (Issue #2588)

Native GPU initialisation (wgpu instance, adapter, device) must never start
after the caller has torn its worker down. A caller scopes GPU work to a
*lifecycle* and tears it down before terminating the worker or closing the
library.

Every wgpu creation path (the `check_gpu_available` probe, the cached
availability probe, adapter-info probes, `GpuAnalyzer::new` on the GPU queue
thread including device-lost recovery) first obtains a permit from
`src/analysis/gpu/admission.rs` (`admit`). `create_wgpu_instance_safely` takes
the permit as a parameter, so the compiler enforces this.

A permit is only a **reservation**. Each native driver step
(`wgpu::Instance::new`, `request_adapter`, `request_device`) executes inside
`GpuInitPermit::run_driver_step`. The gate rechecks closure and registers
the entire operation under the same short state mutex as closure. Its guard
remains active until the foreign operation returns or unwinds. A refusal
is typed and never cached as GPU unavailability.

Closure refuses all subsequent registrations. It is confirmed only when no
registered driver step remains. A thread could be suspended after registration
but before entering the driver; a pending closure must not be mistaken for
a physical barrier. The state mutex is never held across a potentially wedged
driver call. If a hard stop is required even when the bounded drain times out,
the GPU work must be isolated in a killable process and that process's exit
confirmed. In-process closure cannot provide that guarantee.

### Entry points

- `open_gpu_process_lifecycle(executable: const char*) -> u64` — opens a
  process-owned lifecycle using an absolute path to the matching installed
  `neat_ai_discovery` executable. The host is trusted to select its installed
  executable. Each probe or analysis runs in an owned, version-checked child.
  The supervisor registers the child before sending a complete request frame,
  closes admission synchronously, signals termination of every owned child,
  and reports drain only after the child has exited and been reaped.
  The evolution process never enters a GPU driver on this path. A missing
  or incompatible executable fails the operation without falling back to
  local GPU work. Memory-pressure cancellation stops the children and returns
  the existing cancellation flags. Native allocator telemetry includes active
  child samples. The supervisor carries the target-failure tracker (including
  its epoch and drought-reset tombstone) between completed analysis passes in
  the same lifecycle. Passes in one lifecycle are serialised independently of
  the admission lock; another lifecycle can run or close independently. A
  cancelled or failed child cannot overwrite the last returned tracker. Unlike
  the legacy process-global tracker, this state is worker-local and discarded
  when its lifecycle ends; callers needing cross-pass cooldown must reuse the
  same lifecycle. A program that links this crate can ship its own worker, whose
  `main` calls `gpu_worker::run` and so always matches the linked version. The
  following legacy API remains available for Rust-native
  and existing in-process callers, but does not provide process isolation.
- `open_gpu_lifecycle() -> u64` — returns a fresh lifecycle id (never 0, never
  reused). `0` means the call itself failed. Open one per worker (or per
  evolution run).
- `check_gpu_available_in_lifecycle(lifecycle_id: u64) -> char*` — the
  `check_gpu_available` probe scoped to a lifecycle. Same JSON shape.
- `close_gpu_lifecycle(lifecycle_id: u64) -> u8` — synchronously closes
  admission under the short state lock used to grant permits. Returns 1
  for confirmed closure, 2 if a driver step is still registered (pending
  closure), or 0 for an unknown or consumed id. Does not wait for a driver or
  permit. Call this before dispatching the drain.
- `teardown_gpu_lifecycle(lifecycle_id: u64, timeout_ms: u32) -> char*` — closes
  admission if not already closed, consumes the registry entry, and waits at
  most `min(timeoutMs, 60000)` ms for admitted permits to be released. An
  outstanding permit can outlive that timeout. New driver steps cannot be
  registered after closure, but an already registered step may still enter
  or be executing the driver. The drain does not abort it and is not an
  unload barrier.
- `analyze_parallel` accepts optional `"gpuLifecycleId": <u64>`. Every GPU
  initialisation the call reaches, on any thread (FFI thread, rayon branches,
  GPU queue thread, recovery), is admitted against that lifecycle. An unknown or
  already torn-down id is refused immediately.

Free every returned `char*` with `free_discovery_result`.

Teardown result:

```json
{"success":true,"lifecycleId":7,"drained":true,"inFlightInitialisations":0,"admittedInitialisations":2,"driverInitialisations":1,"refusedAdmissions":0}
```

`driverInitialisations` counts native driver steps (instance, adapter and
device creation) that began under the lifecycle; `refusedAdmissions` counts
both refused permits and refused driver starts.

`drained: true` is an **initialisation drain only**: no `GpuInitPermit` is held,
so no *new* native driver initialisation can start for that lifecycle. It does
**not** prove that outstanding native FFI calls or GPU worker/probe threads have
exited (a permit is released before the GPU queue begins processing, and an
already-admitted `analyze_parallel` keeps running after teardown), so it is
**not** permission to unload the library. `drained: false` means an admitted
permit was still held when the wait expired. If a step had not yet registered,
it is refused when it resumes. An already registered step can remain active
after the timeout, including before actual entry into the foreign function. An unknown or
already torn-down id returns:

```json
{"success":false,"lifecycleId":7,"error":"...","errorKind":"gpu_lifecycle_closed","retryable":false}
```

### Refusal after teardown

An in-flight call that reaches the admission gate after teardown returns
`success: false`, `errorKind: "gpu_lifecycle_closed"`, `retryable: false` and
performs no new driver initialisation. Only that lifecycle is affected: other
workers' lifecycles, and any lifecycle opened later, are admitted normally (there
is no process-global disable).

```mermaid
sequenceDiagram
    participant W as Worker
    participant N as Native analyze_parallel
    participant G as Admission gate
    participant D as GPU driver
    W->>N: open_gpu_lifecycle returns id 7
    W->>N: dispatch nonblocking analyze_parallel with gpuLifecycleId 7
    W->>G: close_gpu_lifecycle(7) synchronously
    G-->>W: closed
    W->>G: teardown_gpu_lifecycle(7, boundedMs) starts
    N->>G: admit(lifecycle 7)
    G-->>N: refused, gpu_lifecycle_closed
    Note over N,D: an earlier permit parked before the driver step is refused at run_driver_step
    Note over N,D: no driver initialisation
    G-->>W: drained true
```

### Environment switch

`NEAT_AI_DISCOVERY_GPU=off` makes the library perform no native GPU probing or
analysis at all. See [CONFIGURATION.md](CONFIGURATION.md#gpu). In that mode
`check_gpu_available` returns `success: true`, `gpuAvailable: false`, a `reason`
containing `NEAT_AI_DISCOVERY_GPU=off`, `errorKind: "gpu_permanent"`,
`retryable: false`; `analyze_parallel` returns `success: false`,
`errorKind: "gpu_permanent"` with `environmentallyDisabled` set. An unrecognised
value fails closed with `errorKind: "data_validation"`.

### Compatibility

All existing entry points and JSON shapes are unchanged and `gpuLifecycleId` is
optional. Without it, calls are unscoped and never refused by teardown. Existing
callers behave exactly as before unless `NEAT_AI_DISCOVERY_GPU` is set to
something other than `auto` or `on`.

### Consumer migration (NEAT-AI, stSoftwareAU/NEAT-AI#4204)

1. On worker start call `open_gpu_process_lifecycle(executable)` with the installed, version-matched executable and keep the id. Do not use the legacy in-process lifecycle for the evolution worker.
2. Pass `gpuLifecycleId` in every `analyze_parallel` input and use
   `check_gpu_available_in_lifecycle(id)` instead of `check_gpu_available()`.
3. To shut down, in order:
   1. Stop issuing new native calls and close the worker's own admission, so
      nothing new reaches the library.
   2. Call `close_gpu_lifecycle(id)` synchronously and check its return value
      before dispatching `teardown_gpu_lifecycle(id, boundedMs)` asynchronously.
      Call `cancel_analysis()` if desired. Treat `gpu_lifecycle_closed` from
      late in-flight calls (including one that passed an earlier availability
      check) as an expected teardown outcome.
   3. Wait for every outstanding native FFI call (`analyze_parallel`,
      `check_gpu_available_in_lifecycle`, ...) to return, and optionally poll
      `is_analysis_active()` until it returns `0` (see
      [Analysis Lifecycle Guard](#analysis-lifecycle-guard-issue-1048)).
   4. Free every returned `char*` with `free_discovery_result` **while the
      library is still loaded**.
   5. Only then terminate the worker or close the dylib. `drained: true` alone
      is not sufficient. If native calls or GPU threads are still unjoined after
      a bounded timeout, keep the library loaded rather than unloading it.
4. Open a new lifecycle for the next evolution.
5. Set `NEAT_AI_DISCOVERY_GPU=off` to run with no native GPU probing at all.

The consumer must pin an immutable revision of this library and add its own
integration regression at its FFI boundary (tracked in
stSoftwareAU/NEAT-AI#4204). The native gap is only closed end-to-end once that
lands.

---

## 🦀 Calling from Rust

NEAT-AI's own Rust crate links this crate and does not go through the C ABI or
JSON (stSoftwareAU/NEAT-AI#4471). Each call has a twin that takes and gives the
types themselves:

| JSON call | Rust call | Request | Answer |
|-----------|-----------|---------|--------|
| `record_discovery` | `record_discovery_typed` | `RecordDiscoveryInput` | `RecordDiscoveryOutput` |
| `merge_discovery_parquet` | `merge_discovery_parquet_typed` | `MergeParquetInput` | `MergeParquetOutput` |
| `read_discovery_records_ffi` | `read_discovery_records_typed` | `ReadDiscoveryInput` | `ReadDiscoveryOutput` |
| `rank_focus_neurons` | `rank_focus_neurons_typed` | `RankFocusNeuronsInput` | `RankFocusNeuronsOutput` |
| `analyze_parallel` | `analyze_parallel_typed` | `AnalyzeParallelInput` | `AnalyzeParallelOutput` |

The JSON call parses its request, runs its twin and writes the answer, so both
give the same answer. A failure is an answer too, with `success: false` and the
same `error`, `error_kind` and `retryable`.

Parsing refuses some requests, such as one with a numeric neuron id. A request
built in Rust is never parsed, so each twin makes those checks itself, along
with the ones under Validated FFI Surface (`src/ffi_types/admission.rs`).

`open_gpu_process_lifecycle_internal` is the twin of
`open_gpu_process_lifecycle`. It says what is wrong with a path that it refuses,
where the C call can only give `0`. An analysis in such a lifecycle still
reaches its worker process as JSON, because it leaves this process.

---

## 📋 JSON Interface

### Input Format (record_discovery)

```json
{
  "creature": {
    "neurons": [
      {
        "uuid": "hidden-1",
        "type": "hidden",
        "squash": "TANH",
        "bias": 0.0
      }
    ],
    "synapses": [
      {
        "from_uuid": "input-0",
        "to_uuid": "hidden-1",
        "weight": 0.5
      }
    ],
    "input": 20,
    "output": 2
  },
  "training_data": [
    {"input": [0.1, 0.2, "..."], "output": [0.5, 0.3]},
    "..."
  ],
  "temp_dir": ".discovery/abc123_456789",
  "binary_file_path": "/path/to/binary.bin",
  "record_indices": [0, 5, 10, "..."],
  "timeout_seconds": 300
}
```

### Output Format

All discovery responses include a `schemaVersion` field (Issue #952) so callers can
reject stale cached payloads instead of guessing compatibility.

Success:
```json
{
  "success": true,
  "schemaVersion": "2",
  "tempDir": ".discovery/abc123_456789",
  "file": "discovery_data.parquet"
}
```

`record_discovery_data` writes to a sibling `discovery_data.parquet.tmp`,
finalises and closes the Parquet writer, then renames the completed file to
`discovery_data.parquet`. A processing, finalisation, or publication error
removes the temporary file and leaves any previously published recording in
place.

The temporary file is created exclusively (Issue #2547). If
`discovery_data.parquet.tmp` already exists in `tempDir` (a retained recording,
an open streaming session, a symlink, or a crash orphan), the call fails with an
error naming it and leaves it untouched. Clean the directory first, for example
with `cleanup_discovery_dir`. Only a temporary file this call created is removed
on failure.

Error:
```json
{
  "success": false,
  "schemaVersion": "2",
  "error": "Error message here",
  "errorKind": "data_validation",
  "retryable": false
}
```

For failures represented by `anyhow::Error`, `error` contains the full
context-and-cause chain, so the outer operation and underlying diagnostic are
both available to the host. Classification first uses a typed `DiscoveryError`
when one exists in the chain; otherwise it classifies the full chain text.
`errorKind` and `retryable` therefore reflect the underlying cause even when
analysis, recording, GPU, or utility code adds context.

### Drought Diagnostic Metadata (Issue #1202)

When the rolling discovery outcome log shows a sustained run of empty passes
the analysis response carries a `droughtDiagnostic` payload on both
`synapseMetadata` and `neuronMetadata`. The diagnostic consolidates every
suppression layer (candidate cache, per-target cooldown, rejection breakdown)
into a single structured object so operators can root-cause "no successful
candidates for a while" without re-running analysis under elevated logging.

**Trigger:** the payload is populated when
`consecutive_trailing_failures >= NEAT_AI_DISCOVERY_DROUGHT_LOG_THRESHOLD`
(default `5`). When the threshold is not crossed the field is omitted from the
JSON entirely.

A single `tracing::warn!` event with the same fields is emitted at most once
per `analyze_all` invocation when the diagnostic fires.

```json
{
  "synapseMetadata": {
    "droughtDiagnostic": {
      "consecutiveFailures": 6,
      "rollingSuccessRate": 0.0,
      "discoveryMode": "conservative",
      "targetCooldownActiveCount": 3,
      "targetCooldownSkipped": 5,
      "dominantRejectionReason": "no_eligible_sources",
      "dominantRejectionCount": 17,
      "totalCandidatesConsidered": 124,
      "totalCandidatesRejected": 124
    }
  },
  "neuronMetadata": {
    "droughtDiagnostic": { "...": "same shape and values" }
  }
}
```

| Field | Description |
|-------|-------------|
| `consecutiveFailures` | Trailing-failure streak from the caller-supplied `discoveryOutcomeLog`. |
| `rollingSuccessRate` | Rolling success rate over the most recent window (0.0–1.0). |
| `discoveryMode` | `"normal"` or `"conservative"` (Issue #1132). |
| `targetCooldownActiveCount` | Targets currently in cooldown via the per-target failure tracker (Issue #1130). |
| `targetCooldownSkipped` | Targets dropped by the cooldown filter on the most recent run (best-effort, `0` when not tracked). |
| `dominantRejectionReason` | Stable name of the rejection reason with the highest count (or `null` when nothing was rejected). |
| `dominantRejectionCount` | Count for `dominantRejectionReason`. |
| `totalCandidatesConsidered` | `totalCandidatesRejected + candidatesReturned`. |
| `totalCandidatesRejected` | Sum across the rejection breakdown. |

The nine fields above are the **complete** `droughtDiagnostic` schema — no
other key is ever emitted. In particular, the recent-failure aggregates
(`FailureAggregates` in `src/analysis/recent_failure_window.rs`) are computed
by an internal module that is not yet wired into any response, so no
dominant-failure module / target / operation-count field reaches the wire
(Issue #1937).

### Failure-Cache Handshake (Issue #1447)

Rust proposes candidates; NEAT-AI (`CandidateFiltering.ts`) then **drops every
candidate whose identity matches the per-creature failure cache before Phase-1
evaluation**. When a plateaued creature re-proposes only cache-suppressed
edits, every built candidate is filtered out and the operator sees
`Built 0 candidates` — the drought persists even though Rust returned a full
batch. To close this cross-stack gap, every analysis response carries two
always-present fields on both `synapseMetadata` and `neuronMetadata`:

```json
{
  "synapseMetadata": {
    "failureCacheSuppressedCount": 2,
    "noveltyEscalationActive": true,
    "rejectionBreakdown": { "duplicate_of_failure_cache": 2 }
  },
  "neuronMetadata": {
    "failureCacheSuppressedCount": 0,
    "noveltyEscalationActive": true
  }
}
```

| Field | Description |
|-------|-------------|
| `failureCacheSuppressedCount` | Number of **returned** candidates on this surface whose identity (`changeType` + target neuron + squash) matches a `failureCache` entry — i.e. how many NEAT-AI will drop. Always present (`0` when none). |
| `noveltyEscalationActive` | Creature-level flag: `true` when the creature is plateaued (`rollingSuccessRate < NEAT_AI_DISCOVERY_LOW_SUCCESS_RATE_THRESHOLD`) **and** the failure cache suppresses at least `NEAT_AI_DISCOVERY_NOVELTY_SUPPRESSION_RATIO` (default `0.8`) of the returned candidates. Identical on both surfaces. |

The suppressed count is also wired into `rejectionBreakdown` under the stable
reason `duplicate_of_failure_cache`, so duplicate suppression is no longer
invisible in the Rust-side rejection stats.

**Classifier ordering (Issue #1800).** The pass total
(`synapse + neuron` suppressed) is folded into the breakdown the starvation
classifier reads **before** it classifies, not only into the surfaced wire maps
afterwards. Suppression is the evidence of starvation, so a classifier blind to
it could never recommend bypassing the very filter causing the drought: any
pass with at least `4` gate-side rejections read as `ProposalRichOverRejected`
and the handshake stayed disabled however much suppression was occurring. The
per-surface `rejectionBreakdown` maps and `failureCacheSuppressedCount` are
unchanged; the count is folded into the classifier input exactly once.

```mermaid
flowchart LR
    S["synapse rejectionBreakdown"] --> C["combined breakdown"]
    N["neuron rejectionBreakdown"] --> C
    P["pass rejectionBreakdown\n(#1781)"] --> C
    F["failure-cache suppressed\nsyn + neu (#1447)"] --> C
    C --> SIG["signals_from_breakdown"]
    SIG --> CL["candidate_starvation::classify"]
    CL --> G["gate_escalation → noveltyEscalationActive"]
    S --> W1["synapseMetadata.rejectionBreakdown"]
    N --> W2["neuronMetadata.rejectionBreakdown"]
    F --> W1
    F --> W2
```

Because upstream evidence is what the fold contributes, `classify` treats
pre-gate drops outnumbering the proposals the generator provably formed as
starvation regardless of the formed-proposal floor. The converged production
profile of Issue #1737 (thousands of gate-side rejections, effectively no
upstream drops) stays `ProposalRichOverRejected`.

**Handshake contract.** When `noveltyEscalationActive` is `true`, the NEAT-AI
consumer should **skip its failure-cache filter for the top-K candidates** of
this pass (mirroring the Issue #1423 novelty-escalation intent) so at least one
candidate reaches Phase-1 evaluation instead of being suppressed as a known
failure. When `false`, the failure-cache filter applies as normal. Identity
matching uses the same tuple NEAT-AI keys on (`changeType`, `targetUuid`,
`targetSquash`), bounded by the entry's age — see below. The TypeScript-side
filter bypass is tracked as a separate NEAT-AI change.

#### Failure-Cache Entry Expiry (Issue #1781)

The cache is persisted by the host and re-supplied on every call, so without an
age Rust cannot tell a failure recorded moments ago from one recorded hundreds
of passes back. Each `failureCache` entry therefore accepts an optional
`ageEpochs` field (alias `epochsSinceRecorded`) — the entry's age in discovery
passes:

```json
{
  "failureCache": [
    {
      "changeType": "coordinated-structural",
      "expectedErrorReduction": 0.12,
      "actualErrorReduction": -0.004,
      "targetUuid": "neuron-17",
      "ageEpochs": 3
    }
  ]
}
```

Matching rules, in order:

| Entry age | Behaviour |
|-----------|-----------|
| `< 5` passes | Full matching, including wildcard reach: an unset `targetUuid` / `targetSquash` suppresses any candidate of that `changeType`. |
| `5` – `19` passes | Exact matching only. A coarse entry no longer stands in for every target of its change type; it still suppresses an equally target-agnostic candidate. |
| `≥ 20` passes | Expired — the entry suppresses nothing. |
| absent (`ageEpochs` omitted) | Never expires, but cannot demonstrate freshness, so it matches exactly and gets **no** wildcard reach. |

Before this, one target-agnostic `coordinated-structural` entry suppressed every
coordinated candidate for the lifetime of the creature. Hosts that do not send
`ageEpochs` should prune their own cache; Rust's suppressed count is now
deliberately narrower than an unbounded host-side filter would drop.

#### Fingerprint-Skip Escape Hatch (Issue #1781)

`previousNeuronFingerprints` (Issue #490) skips focus neurons whose structural
fingerprint is unchanged. During a drought the topology by definition does not
change, so the cache used to skip **every** focus neuron pass after pass —
returning no candidates, no rejection breakdown and no diagnostic, regardless of
freshly recorded data.

Two changes make that path safe:

- **Escape hatch** — once `discoveryOutcomeLog` shows 3 consecutive empty
  passes, `previousNeuronFingerprints` is ignored and the full focus set is
  re-analysed against the new recordings. A `tracing::warn!` names the bypass.
- **Visible drop** — the pass records one `fingerprint_unchanged` rejection per
  skipped neuron. The count reaches the operator through
  `zeroCandidateSummary.rejectionBreakdown` (there is no synapse / neuron
  metadata on a whole-pass skip) and feeds the starvation classifier.

##### Partial Skips Are Counted Too (Issue #1801)

Issue #1781 counted the drop only when **every** focus neuron was unchanged. The
far more common **partial** skip — the cache drops some focus neurons and the
pass proceeds with the rest — was silent, so those never-analysed neurons read as
gate rejections in the candidate-rate diagnosis.

Every `analyzeAll` return path now reports `fingerprint_unchanged` equal to
`fingerprintCacheHits`, whole-pass and partial alike. The paths are mutually
exclusive, so the same hits are never counted twice, and a pass with zero cache
hits records no entry at all. Because `fingerprint_unchanged` is an *upstream*
rejection reason, the starvation classifier attributes the skip to generation
(the neuron was never analysed), not to over-rejection at the gate.

#### Within-Batch Same-Target Short-Circuit (Issue #1796)

When a candidate targeting neuron T fails within a batch, every remaining
same-target candidate in that batch is short-circuited (Issue #1164). The limit
is `1` by default (`NEAT_AI_DISCOVERY_BATCH_TARGET_FAILURE_LIMIT`), so a single
failure suppresses all the rest — previously without incrementing any counter,
so the classifier could not see the drop.

Each surface now folds its aggregate skip count into `rejectionBreakdown` under
the stable reason `within_batch_target_short_circuit`:

```json
{
  "synapseMetadata": {
    "rejectionBreakdown": { "within_batch_target_short_circuit": 3 }
  }
}
```

```mermaid
flowchart LR
    C1["candidate 1 → target T"] --> E["GPU evaluation"]
    E -->|fails| F["record_failure(T)"]
    C2["candidates 2..N → target T"] --> S{"should_skip(T)?"}
    F -.-> S
    S -->|yes| K["record_skip()"]
    K --> B["rejectionBreakdown\nwithin_batch_target_short_circuit: N-1"]
    B --> CL["candidate_starvation::classify\n(upstream — never reached the gate)"]
```

The count is folded once per surface from that surface's own tracker, so it
always equals the `within_batch_skipped` value in the aggregate skip log and
cannot be double counted across the neuron and synapse surfaces. It is
classified as an **upstream** rejection: the suppressed candidates were never
evaluated, so none reached the accept gate.

#### Target-Cooldown Skips (Issue #1797)

A focus target that has failed on too many consecutive passes is dropped by the
per-target cooldown filter (Issue #1130) **before** any per-target analysis cost
is incurred — the whole target leaves the focus order, so none of its candidates
are generated or evaluated. The count was previously logged only, and the
drought diagnostic hard-coded `targetCooldownSkipped: 0`.

Each surface now folds its own `apply_target_cooldown` return value into
`rejectionBreakdown` under the stable reason `target_cooldown_skipped`, and the
drought diagnostic reports the real per-pass total (synapse + neuron):

```json
{
  "synapseMetadata": {
    "rejectionBreakdown": { "target_cooldown_skipped": 3 },
    "droughtDiagnostic": { "targetCooldownSkipped": 5 }
  }
}
```

```mermaid
flowchart LR
    F["focus targets"] --> CD{"in cooldown?"}
    CD -->|no| A["per-target analysis"]
    CD -->|yes| K["dropped — never analysed"]
    K --> B["rejectionBreakdown\ntarget_cooldown_skipped: K"]
    K --> D["droughtDiagnostic\ntargetCooldownSkipped: synapse + neuron"]
    B --> CL["candidate_starvation::classify\n(upstream — never reached the gate)"]
```

Each surface folds only its own count, so the two surfaces cannot double count,
and each breakdown value equals the `cooldown_skipped` value in that phase's
cooldown filter log. It is classified as an **upstream** rejection: the target
was never analysed, so no proposal could reach the accept gate. Cooldown
filtering behaviour itself is unchanged — this is observability only.

#### Evaluation Drop Sites (Issue #1798)

Three per-candidate drop sites inside the evaluation loops discarded candidates
without incrementing any counter, so the drops were invisible to the starvation
classifier:

| Surface | Condition | Stable reason |
|---------|-----------|---------------|
| neuron | sample building produced no samples for the source | `no_samples` |
| neuron | the source activation carries no variance (constant source) | `zero_source_variance` |
| synapse | the GPU work item had no samples | `no_samples` |

`zero_source_variance` is a **distinct** cause from `no_samples`: the source
exists and *was* sampled, it just carries no signal, so no weight fitted to it
is meaningful.

```json
{
  "neuronMetadata": {
    "rejectionBreakdown": { "no_samples": 3, "zero_source_variance": 2 }
  }
}
```

```mermaid
flowchart LR
    C["candidate → target T"] --> S{"samples empty?"}
    S -->|yes| N["no_samples++"]
    S -->|no| V{"source variance ≤ ε?"}
    V -->|yes| Z["zero_source_variance++"]
    V -->|no| E["GPU evaluation → accept gate"]
    N --> B["rejectionBreakdown\n(folded once per surface)"]
    Z --> B
    B --> CL["candidate_starvation::classify\n(upstream — never reached the gate)"]
```

Counts accumulate in per-batch integer counters and are folded into the
breakdown once per surface, so the per-candidate loop stays allocation-free and
the neuron and synapse surfaces cannot double count. Both reasons are
classified as **upstream** rejections: the candidate never reached the accept
gate. Drop behaviour itself is unchanged — this is observability only.

#### Quality-Based Module Skipping (Issue #1799)

Once a merge pass has accumulated enough high-quality candidates, quality-based
module skipping (Issue #1074) discards the remaining discovery modules' results
wholesale. The drop was previously invisible to the classifier: only
`modulesSkippedByQuality` was incremented, and the classifier reads the
`rejectionBreakdown` alone.

The skipped module's candidates are now counted under the stable reason
`module_skipped_quality_satisfied`. **The unit is candidates, not modules** —
the value is the sum of the skipped modules' `candidatesProduced`, so it stays
comparable with every other reason in `signals_from_breakdown`:

```json
{
  "synapseMetadata": {
    "rejectionBreakdown": { "module_skipped_quality_satisfied": 2 },
    "discoveryModuleStats": [{ "moduleName": "skipped", "candidatesProduced": 2 }]
  }
}
```

```mermaid
flowchart LR
    M["module results"] --> Q{"quality skip active?"}
    Q -->|no| MG["merge candidates"]
    Q -->|yes| K["discard candidatesProduced"]
    K --> B["rejectionBreakdown\nmodule_skipped_quality_satisfied: C"]
    B --> CL["candidate_starvation::classify\n(abundance — proof the pass is NOT starved)"]
```

Unlike the other silent drops, this one means the *opposite* of starvation: the
modules were skipped precisely because enough high-quality candidates already
existed. It is therefore classified as an **abundance** rejection, alongside
`budget_truncated` and `per_target_cap`, so a quality-skipping pass is never
classified `CandidateStarved` on the strength of these drops. Existing
`modulesSkippedByQuality` metadata, the per-module stats, and the skipping
behaviour itself are unchanged — this is observability only.

#### Candidate Reconciliation — the fail-loud invariant (Issue #1802)

Wiring each individual drop path into `rejectionBreakdown` did not stop the
**next** one being added silently. Each surface therefore keeps a per-pass ledger
and, where its breakdown is finalised, asserts that every candidate which entered
disposition has a recorded verdict:

```text
considered == accounted            (accounted = accepted + counted rejections)
```

A balanced pass emits nothing. On a mismatch the unaccounted residual is recorded
under the stable reason `unaccounted_drop`, so the loss is visible in the payload
even on a release build where assertions are compiled out:

```json
{
  "neuronMetadata": {
    "rejectionBreakdown": { "unaccounted_drop": 4 }
  }
}
```

```mermaid
flowchart LR
    F["batch formed\nconsidered += n"] --> D{"disposition recorded?"}
    D -->|"accept / counted rejection"| A["accounted += 1"]
    D -->|"bare `continue`"| X["no verdict"]
    A --> R{"considered == accounted?"}
    X --> R
    R -->|yes| OK["clean pass — no log, no entry"]
    R -->|no| W["warn! naming surface + delta"]
    W --> U["rejectionBreakdown\nunaccounted_drop: delta"]
```

Alongside the payload entry, a single `tracing::warn!` names the surface
(`neuron` / `synapse`) and the unaccounted delta, and a `debug_assert!` fires
under strict mode (on by default for debug builds — see
`NEAT_AI_DISCOVERY_STRICT_CANDIDATE_RECONCILIATION` in
[docs/CONFIGURATION.md](CONFIGURATION.md)). `unaccounted_drop` is classified as an
**upstream** rejection: a candidate with no recorded gate verdict cannot be
counted as evidence the gate over-rejected.

Wiring the ledger surfaced six further silent drops, now counted under
`below_improved_ratio`, `target_saturated`, `cpu_pre_reject_no_signal`,
`zero_improvement`, and the new stable reason `degenerate_weight_update` (a
weight-update candidate whose clamped delta collapsed to a no-op). Drop behaviour
is unchanged throughout — this is observability only. Full design notes:
[docs/analysis/candidate-reconciliation-1802.md](analysis/candidate-reconciliation-1802.md).

#### Module-Level Skips (Issue #1925)

Every drop above is per *candidate*. Four gates suppress a **whole discovery
module**, so no candidate is ever formed for them to count — and before this
change all four were log-only. A module that was never asked was
indistinguishable in the response from one that ran and found nothing, which is
exactly the question the #1920 cache study could not answer about the 57% of
production runs that cache nothing.

| Gate | Stable reason | Cause |
|------|---------------|-------|
| Module gate (Issue #1060) | `module_gated_low_success` | Historical Bayesian success rate below `MODULE_GATE_THRESHOLD` (0.005). |
| Deadline (Issue #1029) | `module_deadline_skipped` | The analysis deadline passed before the module's turn. |
| Panic guard (Issue #1087) | `module_panicked` | The detection closure panicked and was caught. |
| Creature-scale tiering (Issue #1547) | `module_tiered_out` | Expensive-tier module dropped on a creature above the hidden-neuron threshold. |

**The unit is modules, not candidates** — a module that never ran has no
candidate count to report — matching the existing per-target convention of
`target_cooldown_skipped` and `fingerprint_unchanged`. Each skipped module also
names its own reason in `discoveryModuleStats`:

```json
{
  "synapseMetadata": {
    "rejectionBreakdown": { "module_tiered_out": 7, "module_gated_low_success": 1 },
    "discoveryModuleStats": [
      { "moduleName": "multi-hop analysis", "candidatesProduced": 0, "skipped": "module_tiered_out" }
    ]
  }
}
```

```mermaid
flowchart LR
    S["49 discovery module specs"] --> T{"tiered out?<br/>(large creature)"}
    T -->|yes| K1["module_tiered_out++"]
    T -->|no| G{"gated by<br/>success rate?"}
    G -->|yes| K2["module_gated_low_success++"]
    G -->|no| D{"deadline passed?"}
    D -->|yes| K3["module_deadline_skipped++"]
    D -->|no| R["detect()"]
    R -->|panicked| K4["module_panicked++"]
    R -->|ran| C["candidates → gain gates"]
    K1 --> B["rejectionBreakdown<br/>+ discoveryModuleStats.skipped"]
    K2 --> B
    K3 --> B
    K4 --> B
    B --> CL["candidate_starvation::classify<br/>(upstream — never proposed)"]
```

All four are classified as **upstream** rejections: the module never proposed,
so its silence cannot be evidence that the accept gate over-rejected. Gating,
tiering, deadline and panic behaviour are all unchanged — this is observability
only.

`module_gated_low_success` is worth watching specifically: the gate is a
**ratchet**. A gated module generates nothing, so it earns no new ablation
attempts, so its success rate cannot recover and it stays gated for the life of
the tracker. That is the mechanism behind "their rates are unproven precisely
because they are never asked for" in Issue #1925 — this count is what makes it
measurable. See
[docs/analysis/module-skip-attribution-1925.md](analysis/module-skip-attribution-1925.md).

### Zero-Candidate Summary (Issue #1446)

When a discovery pass produces **no candidates of any kind** (no helpful or
harmful synapses, no helpful neurons, no synapse weight updates, and no
coordinated structural candidates), `analyze_parallel` attaches a single
`zeroCandidateSummary` object to the top-level response. It consolidates the
diagnostics already populated elsewhere (#1129 rejection breakdown, #1202
drought diagnostic, #1424 creature drought alarm) plus the #1421 environmental
gate flags so operators can root-cause "Built 0 candidates" without opening
`.discovery/` JSON sidecars or enabling verbose Rust logging.

**Trigger:** present only when the pass returned zero candidates. When the pass
produced at least one candidate the field is omitted from the JSON entirely. It
is attached for both genuinely-empty passes (true search exhaustion) and
environmentally-gated passes — `environmentalGates` tells the two apart.

For a genuinely-empty pass (not environmentally gated) a single
`tracing::warn!` event is emitted naming the dominant rejection reason and the
drought streak, so the outcome is visible in logs as well as in the response.

```json
{
  "zeroCandidateSummary": {
    "dominantRejectionReason": "no_target_records",
    "rejectionBreakdown": {
      "no_target_records": 4,
      "no_samples": 2
    },
    "droughtDiagnostic": { "...": "present only when in drought (Issue #1202)" },
    "creatureDroughtAlarm": { "...": "present only on the alarm-crossing pass (Issue #1424)" },
    "environmentalGates": {
      "memoryBudgetExceeded": false,
      "memoryPressureCancelled": false,
      "cancelled": false
    },
    "starvationClass": "candidateStarved",
    "generationSignals": {
      "accepted": 0,
      "gateSideRejections": 2,
      "upstreamRejections": 6,
      "abundanceRejections": 0,
      "reachingGate": 2,
      "proposalsFormed": 2
    }
  }
}
```

| Field | Description |
|-------|-------------|
| `dominantRejectionReason` | Stable name of the most-frequent rejection reason merged across synapse and neuron analysis. Omitted when no rejections were recorded (e.g. an environmentally-gated pass). |
| `rejectionBreakdown` | Merged synapse + neuron rejection counts keyed by stable reason name. Omitted when empty. |
| `droughtDiagnostic` | Same shape as `synapseMetadata.droughtDiagnostic` (Issue #1202). Present only while in drought. |
| `creatureDroughtAlarm` | Same shape as `synapseMetadata.creatureDroughtAlarm` (Issue #1424). Present only on the alarm-crossing pass. |
| `environmentalGates` | Host-environment gate flags for this pass (see below). |
| `environmentalGates.memoryBudgetExceeded` | `true` when the Rust-side memory budget (`maxAnalysisMemoryMb`) was exceeded. |
| `environmentalGates.memoryPressureCancelled` | `true` when analysis was cancelled under CRITICAL system memory pressure. |
| `environmentalGates.cancelled` | `true` when the host requested graceful cancellation via `cancel_analysis()`. |
| `environmentalGates.environmentallyDisabled` | `"memoryGated"`, `"memoryPressure"`, `"gpuUnavailable"`, or `"gpuWedged"` when the pass was gated before evaluating the creature (Issue #1421, #1931); omitted otherwise. A gated pass is **not** evidence of search exhaustion. `"gpuWedged"` means the GPU circuit breaker tripped mid-run and the GPU analyses were skipped — the host has a usable GPU that stopped responding, so the remedy is an external process restart, not a hardware or driver change. |
| `starvationClass` | Which failure mode the barren pass is in (Issue #1925): `"candidateStarved"` — few proposals were ever formed, so generation is the bottleneck; `"proposalRichOverRejected"` — proposals reached the accept gate and lost there; `"healthy"` — accepting normally (not reachable on a zero-candidate pass). Computed since Issue #1739 to gate novelty escalation; now reported rather than discarded. |
| `generationSignals` | The counts behind `starvationClass` (Issue #1925). Every recorded rejection falls into exactly one of the three buckets. |
| `generationSignals.accepted` | Candidates returned to the host — always `0` here by definition. |
| `generationSignals.gateSideRejections` | Candidates rejected *at* the expected-gain / acceptance gate. |
| `generationSignals.upstreamRejections` | Candidates — and, for module-level skips, whole modules — dropped *before* reaching the gate. |
| `generationSignals.abundanceRejections` | Candidates formed but capped or truncated as surplus. |
| `generationSignals.reachingGate` | `accepted + gateSideRejections`. |
| `generationSignals.proposalsFormed` | `reachingGate + abundanceRejections` — proposals the generator provably formed. A barren pass with `proposalsFormed: 0` was starved upstream; one with a large `proposalsFormed` was over-rejected at the gate. |

### Neuron Identity Contract (Issue #952)

All neuron and synapse identity fields in FFI JSON payloads must use **stable UUID
strings**. Purely numeric integer IDs (e.g. `"0"`, `"42"`, `"999999"`) are rejected
at the FFI boundary with a `data_validation` error.

Accepted formats:
- RFC 4122 UUIDs: `"550e8400-e29b-41d4-a716-446655440000"`
- Input neuron identifiers: `"input-0"`, `"input-1"`
- Descriptive identifiers: `"hidden-layer1-node0"`, `"output-main"`

Numeric integer IDs are an internal optimisation detail and must never cross the
FFI boundary.

---

## 🔄 Streaming Recording API (v0.2.8+)

> **For a step-by-step guide** with TypeScript code examples, error handling
> patterns, and best practices, see
> [STREAMING_GUIDE.md](STREAMING_GUIDE.md).

The streaming API solves the JavaScript "Invalid string length" error that occurs when
trying to serialise large datasets (6+ minutes of recording) into a single JSON string.
Instead of one monolithic `record_discovery` call, data is streamed incrementally.

**Why this matters**: JavaScript/V8 has a maximum string length (~2^28 chars). When
TypeScript accumulated 6+ minutes of discovery data and tried to JSON.stringify it all
at once for the FFI call, it hit this limit. The streaming API keeps each FFI call small.

### ⚙️ FFI Functions

The exported symbols and their session lifecycle (start → append → finish, or
cancel to abort):

| Symbol | Purpose | Validates `CreatureJson` |
|--------|---------|--------------------------|
| `start_discovery_session` | Start a new recording session; returns a `sessionId`. Fails, leaving the file untouched, if `<tempDir>/discovery_data.parquet.tmp` already exists (Issue #2515). | yes (Issue #1188) |
| `append_discovery_records` | Append a batch of observations to an open session; returns `recordsWritten`, or an error if the session was cancelled or TTL-swept (Issue #1876). | no — session captured at start |
| `finish_discovery_session` | Finalise and close the Parquet file; returns `tempDir`, `file`, `totalRecords`. | no |
| `cancel_discovery_session` | Cancel a session, cleaning up without finalising. | no |

The full request/response JSON shapes for each function, the workflow sequence
diagram, the batch-size estimation snippet (flush near 50 MB), and the
TypeScript error-handling patterns are documented once in the
[Streaming API Guide](STREAMING_GUIDE.md) — this section is the FFI-symbol
reference only.

### ✅ Benefits

- **No string length limits**: Each batch is small enough to serialise
- **Unlimited sample sizes**: Can record for hours without memory issues
- **Fail-safe**: If process crashes, already-written data is preserved in the Parquet file
- **Reduced memory pressure**: TypeScript can discard batches after flushing

---

## 🚨 Critical Requirements

### ⚛️ Atomic Record Writes

**For each discovery record, all data (observations, activations, errors) MUST come from the same training record.** This is essential because:
- The analysis phase matches records by index
- When evaluating synapse candidates, records must align
- If observations, activations, and errors don't line up, analysis will be incorrect

**Implementation Requirements:**
- **Atomic writes**: For each training record, activate creature, collect ALL neuron data, then write ALL neuron rows together
- **Parallelisation allowed**: Since training dataset is already randomised, we CAN process different training records in parallel
- **Per-record atomicity**: Each parallel task must process one complete training record
- **Cross-neuron alignment**: Records with the same `obs_index` across different neurons correspond to the same training record
- **No mixing**: Never mix data from different training records within a single discovery record write
- **Matching by obs_index**: TypeScript matches records across neurons by `obs_index` (not by array position)

### 🎚️ Cost-Agnostic Error Contract

The `errors` array on each recorded neuron row is the **per-neuron residual**
that NEAT-AI's cost function produced for that output neuron on that training
record. Discovery is **cost-agnostic by construction** — it consumes the
residuals and never inspects which cost function NEAT-AI is using. All seven
built-in NEAT-AI costs are supported:

- `MSE`, `MAE`, `MAPE`, `MSLE`, `HINGE`, `CROSS_ENTROPY`, `CATEGORICAL_ERROR`

A new NEAT-AI cost is compatible with discovery as long as it preserves these
invariants:

1. **One error slot per output neuron.** `errors.len()` equals the number of
   output neurons of the network for output records, and is otherwise empty.
2. **Finite errors mean "this observation contributed to the loss."** A
   non-finite (`NaN`/`±∞`) entry is treated as "skip this observation" by every
   consumer.
3. **Zero error means "perfect prediction at this sample."** Consumers that
   sum or square errors assume `0` carries no information.
4. **Magnitude is monotonically related to "how wrong" the network was.**
   Bigger `|error|` ⇒ worse prediction.
5. **`errors[i]` is well-defined for the i-th output neuron and only that
   neuron.** Cross-output indexing is not supported.

Per-cost caveats — these are well-understood and have callouts in the relevant
modules:

- `CATEGORICAL_ERROR` carries no sign information and quantises `errors[i]` to
  `{0, 1}`; SSE-based "expected improvement" values are valid for ranking but
  not for absolute loss reduction (Issue #1247 hardening; see `monotonicity.rs`
  for the explicit `is_quantised_zero_one` gate).
- `HINGE` is sparse at zero on correctly-margined samples — mean residual
  consumers under-report neuron error.
- `MAPE` and `MSLE` are non-linear residuals; the two `activation + error ≈
  target` sites are gated off when callers pass a
  `CostFunctionHint::NonLinearResidual` (Issue #1250).

See [COST_FUNCTION_NOTES.md](COST_FUNCTION_NOTES.md) for the per-consumer
audit, the per-cost validity matrix, and the checklist for adding a new cost
to NEAT-AI.

### ➡️ Forward-only Activation Order (no feedback)

Discovery assumes **forward-only** networks (no recurrent feedback). This is critical for both recording and for applying discovery candidates:

- **Evaluation order matters**: A neuron may only read activations from **earlier** neurons in the creature's evaluation order.
- **Synapse direction constraint**: For feed-forward creatures, synapses must point from an **earlier** neuron to a **later** neuron.
- **Discovered neurons must be inserted, not appended**: When applying an add-neuron candidate, the new neuron must be inserted at the correct index.
- **No "remembering" across samples**: Discovery explicitly does **not** support recurrent connections.

### 🚧 Creature Width Bounds (Issues #1867, #2078)

Every entry point that accepts a `creature` also bounds `creature.input` and
`creature.output`:

- The maximum accepted input-neuron count is **1,000,000**
  (`MAX_CREATURE_INPUT_NEURONS`), and the maximum accepted output-neuron count
  is **1,000,000** (`MAX_CREATURE_OUTPUT_NEURONS`, Issue #2078). Both bounds are
  inclusive.
- A larger count returns `success: false` with
  `errorKind: "data_validation"` before any recording or analysis work starts.
  The input count drives recording and analysis allocations, so its cap keeps
  those allocations bounded. The output count remains capped as a supported
  observation width.
- The bounds are absolute, **not** relative to `creature.neurons.length`: input
  neurons are implied by the count and are not listed in `creature.neurons`
  (the example payload above pairs `"input": 20` with a single listed neuron).
- The topology cache's input- and output-UUID sets grow from neurons actually
  listed in `creature.neurons`; declared observation widths do not size them.
  The output cap still rejects unsupported widths, including
  `"output": 18446744073709551615`, with `errorKind: "data_validation"`
  (Issue #2078).

### 🚧 Observation Width — `input >= 1`, `output >= 1` (Issue #2020)

`creature.input` and `creature.output` are the creature's observation width
and are **authoritative**: `neurons` lists only non-input neurons, so the
width cannot be re-derived from it. Both fields are required (no default) and
both must be at least one:

- `"input": 0` or `"output": 0` (or a missing field) returns `success: false`
  with `errorKind: "data_validation"` from **every** entry point that accepts a
  `creature` — `record_discovery`, `start_discovery_session`,
  `analyze_parallel`, `rank_focus_neurons`, `export_visualisation_snapshot` —
  before any work starts. The message mirrors the NEAT-AI reference:
  `Must have at least one input neurons was: 0` (or `... output ...`).
- The library never emits a creature without its width: any creature JSON it
  writes (for example the `creature` block of a visualisation snapshot) carries
  the caller's `input` / `output` unchanged, and serialising a creature whose
  width is below one is an error rather than a payload.
- There is no fallback and no derived default — a width-less creature is
  corrupt, and the unit of work stops.

### Validated FFI Surface

`validate_creature` (`src/ffi_types/creature_validation.rs`) is the
defence-in-depth gate every entry point that accepts a `CreatureJson` runs
(Issues #1184, #1188, #2046, #2078, #2133): it composes
`validate_forward_only_synapses`, then `validate_creature_input_bounds`, then
`validate_neuron_biases` (`src/ffi_types/forward_only_validation.rs`,
`src/ffi_types/creature_bounds.rs`, `src/ffi_types/neuron_bias.rs`) so the set
of gates and their order cannot drift (Issue #2046) — never call them by hand.
It runs after JSON deserialisation and before any business logic, and a failure
returns `success: false` with `errorKind: "data_validation"`. The input width
cap prevents caller-supplied counts from driving unbounded recording and
analysis allocations; the output cap enforces the supported observation width
(see Creature Width Bounds and Observation Width above).

#### Neuron Bias Finitude (Issue #2133)

Every `NeuronJson.bias` must be finite. Two layers enforce it, because the two
doors are different:

- **Deserialisation.** `bias` carries
  `#[serde(deserialize_with = "deserialise_neuron_bias")]`, so a JSON number
  that is finite as an `f64` but overflows the `f32` the field is stored in
  (`1e39`, magnitude above ~3.4e38) is rejected with a parse error rather than
  narrowed silently to `Infinity`. `1e400` was already refused by `serde_json`'s
  own number parser. A matching `serialize_with` guard refuses to *emit* a
  non-finite bias — `serde_json` would otherwise render it as `null`.
- **`validate_neuron_biases`.** JSON has no `NaN` literal, so NaN can only
  arrive on a `CreatureJson` constructed in Rust. The gate covers that path and
  names the offending neuron's `uuid`.

A non-finite bias corrupts the bias arithmetic in `dominated_branch_collapse`,
the `f64::from` fold in `remove_neuron_bias_fold`, and — worst — the
`bias.to_bits()` neuron fingerprint hash, where a payload-bearing NaN makes the
fingerprint itself unstable.

#### Cost of Growth Finitude (Issue #2137)

`RankFocusNeuronsInput.cost_of_growth` (`costOfGrowth`, optional `f32`) carries
`#[serde(deserialize_with = "deserialise_cost_of_growth")]`, so a
`rank_focus_neurons` payload whose cost is finite as an `f64` but overflows the
`f32` it is stored in (`1e39`, magnitude above ~3.4e38) is rejected with
`success: false` and `errorKind: "data_validation"` rather than narrowed
silently to `±∞`. The error names the field, states the finitude requirement and
cites the issue. `1e400` and the bare `Infinity`/`NaN` tokens were already
refused by `serde_json`'s own number parser.

An absent or explicitly `null` `costOfGrowth` still means "use the default"
(`DEFAULT_COST_OF_GROWTH = 1e-7`) — only a *present, non-finite* value is
refused. Finite but unusable values (`0.0`, negatives, and `1e-60`, which
underflows to `0.0` in `f32`) are not a boundary concern: they remain with the
downstream fallback in `focus::ranking::effective_cost_of_growth`, which
substitutes the default and logs a WARN (Issue #1807). That fallback also still
guards in-crate Rust callers, who can pass `Some(f32::NAN)` without crossing
this boundary.

`costOfGrowth` is a `rank_focus_neurons` tuning parameter rather than part of
`CreatureJson`, so it has no row in the table below.

#### Module Outcome Tracker (Issue #2170)

`AnalyzeParallelInput.module_outcome_tracker` (`moduleOutcomeTracker`) is the
caller's persisted history, handed back verbatim, so serde bypasses the
invariants `record()` and `record_soft_failures()` keep. `analyze_parallel`
runs `validate_module_outcome_tracker`
(`src/ffi_types/module_tracker_validation.rs`) straight after
`validate_creature`, before any analysis, and rejects the payload with
`success: false` and `errorKind: "data_validation"` when any module's
`ModuleStats` has:

- `successes` greater than `attempts`, or
- `softFailures` that is non-finite, negative, or above `u32::MAX` (4294967295).

The error names the offending field and at most 64 characters of the
caller-supplied module name (`MODULE_NAME_DETAIL_MAX_CHARS`, cut on a `char`
boundary), so no unbounded caller string is echoed. The tracker is rejected,
never silently repaired. An absent tracker is unaffected. `AnalyzeAllInput`
has no FFI entry point of its own and receives the tracker only through
`analyze_parallel`, so this gate covers it.

| FFI entry point | Accepts `CreatureJson` | Validates | Notes |
|-----------------|------------------------|-----------|-------|
| `record_discovery` | yes | yes | via `record_discovery_typed` |
| `start_discovery_session` | yes | yes | validated in the FFI handler before `streaming::start_session` (Issue #1188) |
| `append_discovery_records` | no | n/a | references session by ID; creature is captured at session start |
| `finish_discovery_session` | no | n/a | session ID only |
| `cancel_discovery_session` | no | n/a | session ID only |
| `analyze_parallel` | yes | yes | via `analyze_parallel_typed`; also runs `validate_module_outcome_tracker` on `moduleOutcomeTracker` (Issue #2170) |
| `rank_focus_neurons` | yes | yes | via `rank_focus_neurons_typed` |
| `export_visualisation_snapshot` | yes | yes | via `export_visualisation_snapshot_internal` (Issue #1188) |
| `merge_discovery_parquet` | no | n/a | parquet I/O only |
| `read_discovery_records_ffi` | no | n/a | parquet I/O only |
| `get_calibration_summary` | no | n/a | discovery-history JSON only |
| `cleanup_discovery_dir` | no | n/a | filesystem cleanup |
| `clean_orphaned_discovery_dirs` | no | n/a | filesystem cleanup |
| `discovery_memory_usage_bytes` | no | n/a | atomic counter read |
| `cleanup_discovery_lib` | no | n/a | shutdown hook |
| `get_library_version` | no | n/a | constant string |
| `check_gpu_available` | no | n/a | hardware probe |
| `cancel_analysis` / `cancel_analysis_memory_pressure` / `reset_cancellation` / `is_analysis_active` | no | n/a | cancellation flags |
| `free_discovery_result` | no | n/a | memory free |

There are intentionally **no validation-bypassing paths** for creature input.
Any new FFI entry point that accepts a `CreatureJson` must call
`validate_creature` before any business logic and update this table.

---

## 📁 File Format

### Single Parquet File

File location: `.discovery/{creature_uuid}_{random}/discovery_data.parquet`

Schema:
- `obs_index: u32` — Observation index (training record index) for ordering
- `neuron_uuid: string` — Neuron identifier
- `value: f32` — Neuron value (optional, can be null)
- `activation: f32` — Neuron activation
- `errors: list<f32>` — Array of error values

**Benefits:**
- Single file handle (eliminates small-file problems)
- Columnar format excellent for filtering by neuron during analysis
- Viewable with standard tools for debugging

### 🔍 Debugging Parquet Files

**Python:**
```python
import pandas as pd
df = pd.read_parquet('discovery_data.parquet')
print(df.head())
```

**DuckDB:**
```sql
SELECT * FROM 'discovery_data.parquet' LIMIT 10;
```

**Command-line:**
- `parquet-tools` (Java-based)
- `parquet-cli` (Rust-based)
