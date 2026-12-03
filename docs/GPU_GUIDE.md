# 🎮 GPU Guide

This document covers GPU performance tuning, troubleshooting, and debugging for
NEAT-AI-Discovery. For a high-level overview, see [README.md](../README.md).

---

## 🧱 GPU stack: wgpu 30 (migration complete)

The GPU backend targets **wgpu 30 / naga 30 / pollster 1.0** (`Cargo.toml`). The
29 → 30 migration is **complete** (Issue #1594); this note records the API
breakages so a future major bump — which `bump-deps.sh`'s
`cargo upgrade --incompatible` discovery step will surface again — is not
re-derived from scratch (it was independently rediscovered in ~ten PRs before
landing):

- **`Buffer::get_mapped_range()` now returns `Result<BufferView, MapRangeError>`.**
  All six read-back paths in `src/analysis/gpu/*` unwrap it with `.context(...)?`
  **before** `bytemuck::cast_slice`, so a map failure surfaces loudly rather than
  being masked (Issue #3234).
- **`RequestAdapterOptions` gained `apply_limit_buckets: bool`** — set `false`
  for a trusted native app (limit bucketing only matters for fingerprint
  resistance when exposing wgpu to untrusted web content).
- **`AdapterInfo` test helper** — `transient_saves_memory` became
  `Option<bool>` and a `limit_bucket: Option<AdapterLimitBucketInfo>` field was
  added.
- **Uncaptured errors and device loss (Issue #2363).** wgpu 30's default
  uncaptured-error handler panics on an error that no error scope captures, which
  would kill the GPU thread. Each evaluation the GPU work queue runs is now
  wrapped in `push_error_scope` for `Validation` (outermost), `OutOfMemory` and
  `Internal`. A buffer-creation out-of-memory does not lose the device: wgpu
  hands back an invalid buffer, and the evaluation's next use of it (for example
  `create_bind_group`) raises a validation error, so the validation scope is
  what stops that follow-on error from panicking. A popped error becomes a typed
  `Err` with one of three prefixes, each followed by a colon:
  "GPU out of memory: ...", "GPU internal error: ...", or
  "GPU device error: ..." (a validation or any other captured error). When
  several scopes captured an error, out-of-memory is reported in preference to
  internal, and internal in preference to validation. A genuine validation bug
  therefore surfaces as an `Err` too, rather than a panic. Device loss is also
  signalled by `Device::set_device_lost_callback`, which sets the flag
  exposed as `RequestEvaluator::device_lost()`, so an opaque `BufferAsyncError`
  map failure still reaches device-lost recovery. `is_device_lost_error()` and
  `is_memory_exhaustion_error()` also match wgpu-core's "Not enough memory left."

When the next major wgpu bump lands, migrate `src/analysis/gpu/*` in the same PR
(the #1613 dependency-bump flow) or revert the bump — never commit a
half-migrated GPU build.

---

## ⚡ GPU Performance Tuning

The library auto-detects GPU capabilities **and available system memory** to optimise
settings. On startup, it logs the detected configuration:

```
[NEAT-AI-Discovery] Memory: 12.3GB available / 24.0GB total | Tier: standard
[NEAT-AI-Discovery] GPU: Apple M4 (integrated metal) | Tier: high-performance | Batch size: 512
```

### 🤖 Automatic Adaptation

The library adapts to your machine's capabilities:

| System Memory | Memory Tier | Work Queue | Batch Size Adjustment |
|---------------|-------------|------------|----------------------|
| < 8GB available | Low | 4 | Reduced to 256 |
| 8-16GB available | Standard | 8 | Capped at 512 (v0.1.158) |
| > 16GB available | High | 16 | GPU tier default |

| GPU Type | GPU Tier | Default Batch Size |
|----------|----------|-------------------|
| M4, M4 Pro, M4 Max, M4 Ultra | High | 1024 (512 if standard memory, 256 if low) |
| M3 Pro, M3 Max, M2 Pro, M2 Max | High | 1024 (512 if standard memory, 256 if low) |
| M1, M2, M3 (base) | Standard | 512 (256 if low memory) |
| Discrete GPUs (NVIDIA, AMD) | High | 1024 (512 if standard memory, 256 if low) |
| Integrated GPUs (Intel, etc.) | Standard | 512 (256 if low memory) |

**Why memory matters**: GPU operations require staging buffers in system RAM.
On memory-constrained systems, smaller batches and fewer in-flight requests
prevent swap thrashing which can cause GPU driver hangs.

### 🔧 Manual Tuning

Override the batch size with an environment variable:

```bash
# For M4 Mac or high-end GPUs - larger batches for better utilisation
export NEAT_AI_DISCOVERY_GPU_BATCH_SIZE=1024

# For older machines or memory-constrained systems - smaller batches
export NEAT_AI_DISCOVERY_GPU_BATCH_SIZE=256

# Experimental: Very large batches for M4 Max/Ultra with lots of GPU memory
export NEAT_AI_DISCOVERY_GPU_BATCH_SIZE=2048
```

Valid range: 64 to 4096. Values outside this range are ignored.

### 📊 Understanding GPU Utilisation

Low GPU utilisation during analysis is typically caused by:

1. **CPU-bound sample building**: The library builds sample data on CPU before
   sending to GPU. This is intentional - it reduces GPU memory pressure and
   allows parallel processing. If your analysis is CPU-bound, you'll see bursts
   of GPU activity followed by idle periods.

2. **Small workloads**: If your creature has few neurons or samples, the GPU
   completes work faster than the CPU can prepare new batches.

3. **I/O bottlenecks**: Reading from Parquet files or slow storage can cause
   the GPU to wait for data.

### 🍎 Tuning for M4 Mac

M4 Macs have significantly more GPU cores than earlier Apple Silicon. The library
automatically detects M4 and uses larger batch sizes (1024 vs 512). For M4 Max
or Ultra, you may benefit from even larger batches:

```bash
# M4 Max/Ultra with 128GB+ RAM
export NEAT_AI_DISCOVERY_GPU_BATCH_SIZE=2048
```

### 🔄 Compatibility with Older Machines

All tuning options are backwards-compatible. Older machines will:
- Use smaller default batch sizes (512)
- Automatically fall back to safe values if specified batch size is too large
- Continue to work without any environment variables set

### 🔍 Verbose GPU Diagnostics

Enable verbose logging to see detailed GPU information:

```bash
export NEAT_AI_DISCOVERY_VERBOSE=1
```

This logs:
- GPU adapter name and type
- Detected performance tier
- Selected batch size
- Tuning hints

### ⏱️ GPU Kernel Profiling (Issue #195)

For performance diagnostics, the library can collect timing data for GPU operations.
This helps identify:
- Which shaders are slowest
- CPU vs GPU time breakdown
- Buffer transfer overhead

Enable GPU timing collection:

```bash
export NEAT_AI_DISCOVERY_GPU_TIMING=1
```

When enabled, the `synapseMetadata` (and `neuronMetadata`) in the JSON response
includes a `timing` object:

```json
{
  "synapseMetadata": {
    "candidatesFound": 150,
    "timing": {
      "totalAnalysisMs": 5678.5,
      "gpu": {
        "shaderExecutionMs": 2345.2,
        "bufferTransferMs": 1234.1,
        "shaderTimings": {
          "helpful": { "calls": 150, "totalMs": 234.5, "avgMs": 1.56 },
          "harmful": { "calls": 150, "totalMs": 189.2, "avgMs": 1.26 }
        }
      },
      "cpu": {
        "sampleBuildingMs": 1500.0,
        "resultProcessingMs": 599.2
      }
    }
  }
}
```

**Notes**:
- Timing collection adds approximately 5% overhead when enabled
- Disabled by default for production use
- Timing data is only present when the env var is set before analysis starts

---

## 🔧 Troubleshooting

### 📦 Library not found

Double-check the artefact path, file extension (e.g. `.dylib` on macOS, `.so` on Linux),
and `NEAT_AI_DISCOVERY_LIB_PATH`.

### 🔒 FFI permission errors

Ensure discovery workers launch with `--allow-ffi --allow-env --allow-read --allow-write`
and only point to trusted library locations.

### 📭 Empty Parquet output

Confirm the caller supplies the sampled discovery dataset and that each record bundles
observations, activations, and errors for the same training index.

### 🐧 XDG_RUNTIME_DIR warnings on Linux

The library sets `XDG_RUNTIME_DIR` to a temporary directory if it's not already set.
This is required by wgpu (WebGPU) on Linux systems using Wayland. On macOS, this
variable is not needed.

The fallback directory is per-user (`$TMPDIR/neat-ai-discovery-runtime-<uid>`) and is
created mode `0700`, whatever the process umask (Issue #1904). A path that already
exists is only reused when it is a real directory (not a symlink), owned by this
user, and carries no group or other permission bits — otherwise the library logs a
warning naming the reason and leaves `XDG_RUNTIME_DIR` **unset** rather than handing
wgpu a directory another local user controls. If you see that warning, remove the
offending path or export `XDG_RUNTIME_DIR` yourself.

The write only happens while the process is still **single-threaded** (Issue #1873):
mutating the environment while another thread may call `getenv` is undefined
behaviour, so the library checks `/proc/self/task` first and skips the write when
other threads are already live, logging a warning instead. Because GPU
initialisation is lazy, a multi-threaded host (Deno, a rayon pool) usually reaches
it *after* threads exist — so **set `XDG_RUNTIME_DIR` in the host environment before
starting the process** if you see Wayland/Mesa warnings:

```bash
export XDG_RUNTIME_DIR=/run/user/$(id -u)
```

The same applies to the Mesa variables written for `NEAT_AI_DISCOVERY_QUIET_GPU=1`
(`EGL_LOG_LEVEL`, `MESA_GLSL_CACHE_DISABLE`, `MESA_DEBUG`) — export them yourself
when the process is already multi-threaded at first GPU use.

### 🔐 EGL/DRI permission denied warnings on Linux

If you see warnings like `libEGL warning: failed to open /dev/dri/renderD128: Permission denied`
or similar for `/dev/dri/card0`, the user running the process needs access to the GPU device
nodes.

**Solutions (choose one):**
1. **Add user to the render/video groups** (recommended for dedicated GPU access):
   ```bash
   sudo usermod -a -G render $USER
   sudo usermod -a -G video $USER
   # Log out and back in for group changes to take effect
   ```
2. **Set device permissions** (temporary fix):
   ```bash
   sudo chmod 666 /dev/dri/renderD128 /dev/dri/card0
   ```
3. **Suppress warnings** (if wgpu finds an alternative backend and discovery
   still works): Set `NEAT_AI_DISCOVERY_QUIET_GPU=1` to suppress Mesa/libEGL
   debug output. This sets `EGL_LOG_LEVEL=fatal` and `MESA_DEBUG=silent`
   internally before GPU initialisation.

**Diagnosing GPU access:**
```bash
# Check which groups own the DRI devices
ls -la /dev/dri/
# Check your current groups
groups
# Test GPU availability directly
vulkaninfo --summary 2>/dev/null || echo "Vulkan not available"
```

If the warnings appear but discovery still proceeds successfully (you see
"Training ... with N binary file" after the warnings), wgpu has found an
alternative GPU backend and the warnings can be safely ignored.

### 💾 Out of memory errors (exit code 137)

Exit code 137 indicates the process was killed by the Linux OOM (Out of Memory) killer
(128 + SIGKILL). This commonly occurs when `--max-old-space-size` exceeds available
system RAM.

**For heterogeneous environments** (old Linux servers to new Mac M4 Pro):

```bash
# Detect available memory and set V8 heap appropriately
# Linux: use 50-75% of available RAM
AVAILABLE_MB=$(free -m | awk '/^Mem:/{print int($7 * 0.6)}')
# macOS: use 50-75% of available RAM
AVAILABLE_MB=$(vm_stat | awk '/Pages free/{free=$3} /Pages inactive/{inactive=$3} END{print int((free+inactive)*4096/1024/1024*0.6)}')

# Set a sensible default if detection fails (2GB works on most machines)
HEAP_SIZE=${AVAILABLE_MB:-2048}

deno run --v8-flags=--max-old-space-size=${HEAP_SIZE} ...
```

**Common scenarios:**
- **Large machines** (32GB+ RAM): Use `--max-old-space-size=8192` or higher
- **Medium machines** (8-16GB RAM): Use `--max-old-space-size=4096`
- **Small/old machines** (4GB or less): Use `--max-old-space-size=2048`

**Note:** The Rust library itself is memory-efficient and streams data from
Parquet files. The TypeScript/Deno controller typically consumes more memory.

### ⏰ Analysis timeout

The analysis phase has a default 10-minute timeout when `analysis_deadline_ms` is not
provided. If a timeout is explicitly provided but is less than 3 seconds or greater than
1 hour, it will be clamped to the 10-minute default with a warning message.

**Design goal (coverage over time)**: Production runs are expected to be
**deadline-constrained** and repeated. The system is designed so that **all discovery
work is covered over time**, even when a single run times out:
- **All focus neurons** will be covered over time because focus ordering is
  randomised when a deadline is configured.
- **All eligible source neurons** will be covered over time because source ordering
  is also randomised under deadlines.
- **Synapse vs neuron analysis**: When a deadline is configured and both analyses
  are enabled, the library **randomises which analysis runs first** each invocation.

**Important**: With a hard timeout, a single invocation will often return
**partial results** by design. Coverage is achieved via repeated invocations.

### ⚠️ GPU timeout errors

The library includes automatic timeout protection for GPU operations. If the GPU becomes
unresponsive, you'll see an error like:

```
GPU wedged: GPU helpful batch evaluation timed out after 150s (abandoned GPU threads: 0).
The GPU will not answer for the remainder of this process — retrying or extending the
deadline cannot recover it; restart the worker externally.
```

That failure crosses the FFI boundary as `"errorKind": "gpu_wedged"`,
`"retryable": false` (Issue #1932), so the host stops extending the analysis
deadline instead of reading the timeout wording as "retry with longer". See
[FFI_API.md § Wedged GPU](FFI_API.md#-wedged-gpu--errorkind-gpu_wedged-issue-1932).

**Adaptive timeout architecture** (v0.1.166):
- **Minimum GPU batch timeout**: 60 seconds
- **Maximum GPU batch timeout**: 5 minutes
- **Deadline-aware**: When analysis has a deadline, uses up to half remaining time
- **Non-blocking work submission**: `send_until_deadline()` polls `send_timeout()`
  against a shared deadline, re-checking the circuit breaker and GPU heartbeat
  between polls, so a full queue behind a silent GPU is caught within the
  stall window rather than sitting out the whole send timeout and then a
  second, fresh wait for the response (Issue #2339)
- **Shutdown timeout**: 12 seconds max (2s send + 10s exit wait)

**Per-request time budget** (Issue #1928): each work request carries the
submitter's timeout into the GPU thread as a `GpuTimeBudget`. Every inner wait
(buffer mapping, device polling) is capped by the budget remaining at that
moment, recomputed for each sub-batch, and the budget expires 5 seconds
(`GPU_BUFFER_MAP_TIMEOUT_MARGIN_SECS`) before the caller's timeout does. So the
worker always errors out first and returns that error through the response
channel, instead of the caller giving up on a GPU thread still inside the
driver. Every request the queue carries has a bounded budget: a request
submitted without a deadline gets the maximum batch timeout
(`calculate_gpu_batch_timeout(&None)` = `GPU_QUEUE_TIMEOUT_MAX_SECS`, 300s) and
so a 295s budget. Only `GpuTimeBudget::unbounded()`, which no `submit_*` path
builds (it is used by direct evaluator calls outside the queue), falls back to
the fixed `GPU_BUFFER_MAP_TIMEOUT_SECS` (295s) inner wait.

```mermaid
sequenceDiagram
    participant C as Caller (submitter)
    participant Q as GPU work queue
    participant W as GPU thread
    C->>Q: request + GpuTimeBudget (T − 5s)
    C->>C: recv_timeout(T)
    loop each sub-batch
        W->>W: budget.check() — abort if exhausted
        W->>W: wait_for_buffer_maps_batch(budget.remaining())
    end
    W-->>C: results, or a real error before T elapses
```

**Stale request skipping** (Issue #1929): a submitter that times out drops its
liveness guard, so the GPU thread can tell — before it starts work — that nobody
is left to receive the result. On dequeue the worker skips any request whose
caller has gone (dropped silently) or whose own `GpuTimeBudget` expired while it
queued (returned to the still-waiting caller as an error, rather than letting it
sit out its full timeout). The device-lost retry loop re-checks liveness and the
budget before every attempt, so an abandoned request never costs a `GpuAnalyzer`
re-initialisation or a back-off sleep. Skips are counted as `stale_skipped` in
`global_gpu_metrics()` and printed by `NEAT_AI_DISCOVERY_GPU_METRICS=1`; a
sustained rise alongside `GPU work queue full - send timed out` means the queue
is backing up with dead entries.

Liveness is deliberately `Arc`/`Weak`-based rather than a receiver count:
`crossbeam_channel::Sender` exposes no `receiver_count()` on the 0.5 line this
crate depends on, so there is no way to ask the channel whether anyone is still
listening. Instead the submitter holds a `CallerGuard` for exactly as long as it
waits and the queued request carries the paired weak `CallerLiveness` handle;
the guard dropping *is* the signal. Do not re-attempt the receiver-count
approach — it does not exist to attempt.

```mermaid
flowchart LR
    D[Dequeue request] --> S{Stale?}
    S -- caller gone --> X[Drop silently<br/>count stale_skipped]
    S -- budget expired --> E[Send error to caller<br/>count stale_skipped]
    S -- no --> G[Evaluate on GPU]
    G -- device lost --> R{Caller live and budget left?}
    R -- no --> A[Abandon recovery<br/>count stale_skipped]
    R -- yes --> T[Re-init + retry, up to the retry limit]
```

**Budget-capped wait timeouts** (Issue #2365): a map wait or poll that times out
because the request's budget ran out is answered as a budget error (`GPU time
budget exhausted during evaluation …`) and does not trigger device
re-initialisation. The crate's wait-timeout text ("… timed out after Xs. The GPU
driver may be unresponsive.") also matches the device-lost patterns, so without
this a healthy device would be re-initialised for a request with no time left.
Recovery also stops once the budget expires between attempts, and the caller
receives a budget error. Because every queue request carries a bounded budget
(55–295s, see the per-request budget paragraph above), and every map wait is
capped by what is left of it, a map-wait timeout on a queue request always
leaves under 1 s and is **always** answered as a budget error. It never
re-initialises the device, even when the device really is wedged, and the
answer arrives inside the caller's timeout, so the caller's
batch-submission-timeout breaker trip does not fire either. A map-wait wedge is
therefore caught only by the stall-window breaker
(`NEAT_AI_DISCOVERY_GPU_STALL_WINDOW_SECS`). With the window disabled (`0`), or
set longer than the request's budget, a wedged device is neither
re-initialised nor tripped: each later request waits out its whole budget and
gets a budget error. The recovery path is still taken by a genuine
device-lost error, and by any wait timeout that leaves 1 s or more of the
budget. On a queue request that is in practice the post-batch device poll in
the helpful and harmful paths, which is capped at 5 s
(`budget.capped(Duration::from_secs(5))`), so a poll stall on a request with
more than about 6 s left still re-initialises the device. A wait timeout on an
unbounded budget, used only outside the queue, also takes it.

**Process-wide circuit breaker** (Issue #1930): the library used to have no
memory that the GPU had already wedged. Each analysis called
`GpuWorkQueue::new()`, spawning a fresh GPU thread — and therefore a fresh
`wgpu` device, buffer pool and command buffers — against the same dead hardware,
then sat out another 60–300s batch timeout before failing. One reported run
abandoned three GPU threads and burned ~30 minutes that way.

The first sign that the GPU is wedged now trips a one-way, process-wide breaker:

| Trip condition | Site |
|----------------|------|
| A GPU thread did not exit within `GPU_SHUTDOWN_TIMEOUT_SECS` and was abandoned | `Drop for GpuWorkQueue` |
| A batch submission timed out — the queue never accepted it, or the GPU never answered | every `submit_*`/`evaluate_*` entry point |
| The GPU thread published no progress for `NEAT_AI_DISCOVERY_GPU_STALL_WINDOW_SECS` while a submitter waited | the bounded submitter wait (Issue #1933) |
| GPU initialisation timed out after `GPU_INIT_TIMEOUT_SECS` | `GpuWorkQueue::new()` |
| The GPU thread panicked — the payload is logged at `error` and every request still queued is answered at once with `Err("GPU thread panicked: <payload>")` instead of waiting out the stall window | the GPU thread's panic guard, `run_guarded_gpu_thread` (Issue #2361) |
| The GPU capability probe (adapter/device request) timed out after `GPU_INIT_TIMEOUT_SECS` — the stuck probe thread is leaked | `check_gpu_availability()` / `get_adapter_info_internal()` (Issue #2332) |

Once tripped, for the rest of the process: `GpuWorkQueue::new()` returns an error
instead of spawning another thread, and every submission returns that error
immediately instead of starting a new multi-minute wait. The error carries the
original trip reason and the abandoned-thread count. Every work-queue site
returns the typed `DiscoveryError::GpuWedged` (Issue #1932), so the host is told
`retryable: false` rather than being invited to extend the deadline; the
capability probe instead answers `check_gpu_available` with `success: false`
and `errorKind: "gpu_permanent"` (also `retryable: false`). The trip is logged **once**
at `warn`; every suppressed call afterwards logs at `debug` only, so a wedged GPU
cannot flood the log.

The breaker keys off those explicit sites, never off error-message matching:
`is_device_lost_error()` matches "driver may be unresponsive" but not the
batch-timeout wording "The GPU may be unresponsive", so string matching would
miss the very failure this exists to stop.

Recovery is deliberately out of scope — nothing self-restarts. The abandoned
thread count is published as `abandoned_threads` in `global_gpu_metrics()`
(printed by `NEAT_AI_DISCOVERY_GPU_METRICS=1`); with the breaker in place it must
never exceed 1 per process. Two or more `GPU thread did not exit` warnings in one
run, or any GPU submission after the breaker warn, means the breaker regressed.

**Fixture trap — never hold the exit-channel sender past the queue's own drop
(Issue #1930).** A test that builds a `GpuWorkQueue` by hand and keeps the
exit-channel **sender** alive makes `Drop` wait out the full
`GPU_SHUTDOWN_TIMEOUT_SECS` and then report a GPU thread that was never spawned
as abandoned. That costs 10s of dead wall clock per fixture (30s across the three
`with_deadline` fixtures alone) and — far worse — it fabricates exactly the
`abandoned_threads` signal described above, so the documented regression
indicator lies. Drop the sender immediately; `Drop` then takes the disconnected
path and both the false abandonment and the dead wall clock disappear.

```mermaid
stateDiagram-v2
    [*] --> Closed
    Closed --> Tripped: thread abandoned after shutdown timeout
    Closed --> Tripped: batch send/response timeout
    Closed --> Tripped: init timeout
    Closed --> Tripped: GPU thread panicked
    Closed --> Closed: GPU work proceeds normally
    Tripped --> Tripped: new()/submit_* return the breaker error at once (debug log)
    note right of Tripped
        One warn on entry, carrying the reason
        and the abandoned-thread count.
        Only a process restart clears it.
    end note
```

### GPU-thread liveness heartbeat (Issue #1933)

The batch timeout alone made the **first** detection cost up to five minutes of a
one-hour run budget, and the verdict was indistinguishable from "the GPU is slow
but progressing". The GPU thread now publishes a monotonically increasing
progress counter at every observable step, and a submitter waits in a bounded
loop that watches it:

| Step | Where it beats |
|------|----------------|
| Request dequeued | `run_work_loop` |
| Sub-batch submitted | helpful / harmful chunk loops |
| Buffer map completed | `wait_for_buffer_map` / `wait_for_buffer_maps_batch` |
| Device poll returned idle | `poll_device_until_idle` |
| Request completed | `run_work_loop` |

No progress for `NEAT_AI_DISCOVERY_GPU_STALL_WINDOW_SECS` (default 30, range
1–600, `0` disables) declares the GPU wedged in seconds rather than minutes. A
beat is published only when a step **completes**, never from inside a poll loop,
so a spinning driver cannot fake liveness; conversely, a long kernel that keeps
advancing the counter resets the window and is never flagged. The absolute batch
timeout remains as the backstop for a heartbeat that cannot be updated at all.

```mermaid
sequenceDiagram
    participant S as Submitter
    participant H as Heartbeat (AtomicU64)
    participant G as GPU thread
    S->>G: submit batch
    loop every poll interval (window / 10)
        S->>H: read ticks
        alt ticks advanced
            G-->>H: beat (dequeue / submit / map / idle)
            Note over S: still progressing — reset the stall clock
        else silent past the stall window
            Note over S: GPU wedged — trip the breaker, fail now
        end
    end
    G-->>S: results (normal path)
```

### What the analyses do once the breaker trips (Issue #1931)

Stopping GPU work is only half the answer — the analyses still have the rest of
the run's budget to spend. They **skip** the GPU work and exit normally with a
signalled partial result, mirroring the cancellation path, rather than
propagating the breaker error and discarding the CPU-side accounting:

| Entry point | Returns |
|-------------|---------|
| `analyze_all` | `Ok(AnalyzeAllResult { gpu_wedged: true, synapse: None, neuron: None, .. })` |
| `analyze_neurons_with_cache` | `Ok(AnalyzeNeuronsResult)` with no candidates and `metadata.gpu_wedged` |
| `analyze_synapses_with_cache` | `Ok(AnalyzeSynapsesResult)` with no candidates and `metadata.gpu_wedged` |

The CPU-side bookkeeping that does not depend on GPU results still runs, so the
run's accounting stays correct: neuron fingerprints, the fingerprint cache
hit/miss counts, the module outcome tracker, and the pass rejection breakdown —
which records one `gpu_wedged` count per focus neuron that was never evaluated.

There is **no CPU fallback** for these analyses (Issue #1419 removed that false
claim), so the result is genuinely empty. `AnalysisOutcome::from_result` maps a
wedged pass to `EnvironmentallyDisabled { reason: GpuWedged }` — surfaced over
FFI as `environmentalGates.environmentallyDisabled: "gpuWedged"` — so drought,
cooldown and starvation accounting exclude it instead of counting it as search
exhaustion. `GpuWedged` is distinct from `GpuUnavailable`: the host *has* a
usable GPU that stopped responding mid-run, and the remedy is an external
process restart rather than a hardware or driver change.

The skip is announced **once per run**, not once per analysis attempt:

```text
WARN GPU analyses skipped for the rest of this run because the GPU is wedged —
     there is no CPU fallback, so these results are genuinely empty rather than
     a zero-candidate success. An external process restart is required to use
     the GPU again.
```

Its absence while the breaker is tripping means the skip path regressed;
repeated identical warnings mean the once-per-run latch regressed.

### How the wedged-GPU defences are tested (Issue #1935)

The wedge itself only ever reproduced on one Apple M2 Ultra, so every defence
above is verified against a **fake GPU** instead: a test double implementing the
`RequestEvaluator` seam the GPU thread drives. The production work loop, the
production bounded wait and the production breaker all run unchanged — only the
device is fake — so the whole suite runs on CI machines with no GPU at all, in
about three seconds.

| Behaviour | What it models | What it proves |
|-----------|----------------|----------------|
| `Completes` | a healthy device | an abandoned request never reaches it (#1929) |
| `CompletesAfter` | a slow device that answers inside the window | the guard does not fire on slowness (#1933) |
| `BeatsThenCompletes` | a long evaluation that keeps publishing progress | progress resets the stall clock (#1933) |
| `BeatsWithoutCompleting` | progress forever, no answer | the absolute timeout is still the backstop (#1933) |
| `NeverAnswers` | the Issue #1926 wedge | the stall verdict trips the breaker (#1930, #1932, #1933) |
| `WedgesUntilBudgetExpires` | a wedged device with budgeted inner waits | the worker gives up before its caller (#1928) |
| `Panics` | a GPU-thread bug | the panic guard trips the breaker and fails queued requests promptly (#2361) |

```mermaid
flowchart LR
    C[Caller<br/>wait_for_gpu_response] -->|request| L[run_work_loop<br/>production]
    L -->|evaluate| F[FakeGpuEvaluator<br/>selectable behaviour]
    F -.->|beats or silence| H[(GpuHeartbeat)]
    H --> C
    C -->|verdict| B[(GpuCircuitBreaker<br/>isolated per test)]
    B --> A[analyze_all → Ok + gpu_wedged]
```

The tests live beside the code they guard —
`src/analysis/gpu/queue/fake_evaluator.rs` (the double),
`src/analysis/gpu/queue/wedge_tests.rs` (loop and wait behaviour),
`src/analysis/gpu/queue/worker_panic_test.rs` (the panic guard) and
`tests/issue_1935_wedged_gpu_harness.rs` (the sequence through the public API).
Two invariants keep them honest:

- **Nothing may hang.** Every blocking behaviour is bounded by a harness cap and
  a release flag, and every timing assertion carries an explicit upper bound, so
  a harness bug fails an assertion rather than wedging CI.
- **Nothing may leak a tripped breaker.** The in-crate tests own an isolated
  `GpuCircuitBreaker` and reset it; the integration binary resets the
  process-wide one on the way in and out, even on panic. A test that only passes
  with `--test-threads=1` is a regression signal, not an environment quirk.

**Causes and solutions:**
- **GPU driver hang**: Restart the process. If persistent, restart the machine.
- **GPU memory exhaustion**: Reduce `NEAT_AI_DISCOVERY_GPU_BATCH_SIZE` (try 256 or 128).
- **System memory pressure**: Close other applications or reduce workload.
- **Hardware issue**: Check system logs (`dmesg` on Linux, Console.app on macOS).

### 📉 Low GPU utilisation

See the [GPU Performance Tuning](#gpu-performance-tuning) section above.

### 🔒 Deadlock or stuck process

See the [Debugging Deadlocks](#debugging-deadlocks) section below.

---

## 🐛 Debugging Deadlocks

The library includes built-in debugging tools for diagnosing stuck processes and
deadlocks, similar to Java's `kill -3` thread dump.

### 🤖 Automatic Deadlock Detection

The library automatically detects deadlocks every 10 seconds using `parking_lot`'s
deadlock detection feature. When a deadlock is detected, the process panics with
full backtrace information for all involved threads.

### 📡 Thread Dump on Signal (kill -USR1)

Send `SIGUSR1` to dump thread information without terminating the process:

```bash
# Find the process ID
ps aux | grep deno

# Send SIGUSR1 - prints full thread dump without exiting
kill -USR1 <pid>
```

**On macOS**, this automatically runs the `sample` command and prints:
- Deadlock detection results (mutex contention)
- **Full thread backtraces** for ALL threads (filtered to show relevant frames)

**On Linux**, this prints:
- Deadlock detection results
- Instructions for using `gdb` to get full thread dumps
- Set `NEAT_AI_DISCOVERY_SAMPLE_PROGRAM` to name a sampler if you have one

#### The dump degrades, it never disappears (Issue #1934)

`sample` can itself hang on a wedged GPU driver — which is exactly when the dump
matters. The handler is bounded (killed after 5 s, plus a 500 ms grace) and
always prints an **in-process state block** that needs no external tool: PID,
elapsed run time, GPU circuit-breaker state, abandoned-thread count, the last
watchdog heartbeat, and every outstanding GPU request with how long its caller
has been waiting. On a wedged GPU that state is usually more actionable than a
backtrace.

The closing banner names what was actually captured, so an empty dump can never
be mistaken for a clean one:

```text
END THREAD DUMP - full dump                # sample completed, output read
END THREAD DUMP - partial dump             # sample was killed, partial output recovered
END THREAD DUMP - no backtraces captured   # state block only
```

```mermaid
flowchart LR
    S[kill -USR1] --> D[deadlock check]
    D --> C{external sampler}
    C -->|exit 0, output read| F["full dump"]
    C -->|killed, partial output| P["partial dump"]
    C -->|hung / failed / no output| N["no backtraces captured"]
    F --> B[in-process state block]
    P --> B
    N --> B
    B --> E[END THREAD DUMP - &lt;banner&gt;]
```

Grep field reports for `no backtraces captured` to find dumps where only the
state block survived.

**Raising the bound, or retrying the sampler, was evaluated and rejected.** The
5 s + 500 ms bound is exported as `neat_ai_discovery::debug::SAMPLE_TIMEOUT_SECS`
so tests can assert on it, and it stays where it is: the timeout only bounds how
long an *already stuck* process waits on an *already stuck* tool. Now that the
dump always carries the in-process state block, waiting longer buys no extra
information and costs the wedged process more of the time an operator is trying
to reclaim. Retrying the sampler multiplies the same cost for the same reason. Do
not re-attempt either.

#### The capture is private and transient (Issue #1905)

The sampler's output no longer lands at a predictable path in the shared temp
directory. Each dump creates its own directory with mode `0700`, hands the
sampler a file inside it, and removes the directory on every exit path —
including when the sampler is killed on timeout. Before reading the capture back
the handler refuses anything that is not a regular file owned by the current
user, so a planted symlink is reported rather than followed:

```text
[NEAT-AI-Discovery][debug] WARNING: refusing to read the capture at <path>: <path> is a symlink, not a regular file
```

The dump therefore no longer prints a path to `cat` afterwards — the filtered
call graph in the dump *is* the capture. To keep a copy on disk, run the sampler
yourself with [Manual Thread Inspection](#-manual-thread-inspection) below.

### 🐕 Hang Watchdog (unattended machines)

The library includes an optional stall watchdog that triggers a SIGUSR1 thread dump,
then aborts the process (so logs/crash reports are captured).

Enable it with:

```bash
# Abort if discovery makes no progress for 30 minutes (maximum: 24 hours)
export NEAT_AI_DISCOVERY_WATCHDOG_STALL_SECS=1800

# Optional: delay between SIGUSR1 dump and abort (default: 2 seconds, maximum 60)
export NEAT_AI_DISCOVERY_WATCHDOG_ABORT_DELAY_SECS=2
```

### 🔬 Manual Thread Inspection

**macOS (LLDB):**
```bash
lldb -p <pid> -o 'thread backtrace all' -o 'quit'

# Or use the sample tool — write into a fresh private directory, never a
# fixed /tmp path that could be pre-planted as a symlink (Issue #2266)
dir="$(mktemp -d)"
sudo sample <pid> 1 -file "$dir/sample.txt"
cat "$dir/sample.txt"
```

**Linux (GDB):**
```bash
gdb -p <pid> -ex 'thread apply all bt' -ex 'quit'
```

---

## 💾 Parquet File Memory Check

Before loading a parquet file, the library checks whether there's enough
available memory. Parquet files are compressed, so they typically expand to
2–4× their file size when loaded. The memory model behind this check — the
footer-derived projection, its ×3 compressed-size floor, and the budget /
available-memory bound it is compared against — is documented once in
[docs/CACHE_TUNING.md § Preload Decision Logic](CACHE_TUNING.md#preload-decision-logic).

To reduce parquet file size:
- Lower `discoverySampleRate` (e.g., from 0.05 to 0.02)
- Reduce `discoveryRecordTimeOutMinutes`
- Use fewer training data files

### 🔄 Streaming Parquet Loading (Issue #193)

`StreamingRecordCache` supports block-based parquet loading with LRU block
eviction and prefetch, but it is **not wired into `analyze_parallel`** — it is
constructed only by tests and benches (Issue #1987). What production runs is the
binary eager-pre-load-vs-lazy decision documented in
[docs/CACHE_TUNING.md § Preload Decision Logic](CACHE_TUNING.md#preload-decision-logic).

**Configuration:** the streaming knobs (`NEAT_AI_DISCOVERY_MAX_CACHED_BLOCKS`,
`NEAT_AI_DISCOVERY_PREFETCH_DEPTH`, `NEAT_AI_DISCOVERY_PRELOAD_ALL`,
`NEAT_AI_DISCOVERY_BLOCK_SIZE`) — with their defaults, valid ranges, and the
reach each actually has — live in the single authoritative reference,
[docs/CONFIGURATION.md § Streaming & Parquet](CONFIGURATION.md#streaming--parquet).
All four are parsed but never consumed by `analyze_parallel`; to tune the
production analysis cache use `max_analysis_memory_mb`,
`NEAT_AI_DISCOVERY_FOCUS_RANKING_MEMORY_MARGIN_MB` or
`NEAT_AI_DISCOVERY_MAX_PARQUET_DECODE_MB`.

### 🧠 Memory-Constrained Streaming (Issue #420)

#### 🌡️ Memory Pressure Detection

The library samples memory pressure at three analysis phase boundaries. The band
is computed, but only `Critical` changes behaviour — it cancels the in-flight
analysis so buffers are freed and partial results are returned (Issue #1099).
No band resizes a cache, changes eviction, or changes block size.

| Available/Total Ratio | Pressure Level | Behaviour |
|----------------------|----------------|-----------|
| > 30% | None | No action |
| 15-30% | Moderate | No action |
| 5-15% | High | No action |
| < 5% | Critical | Cancel in-flight analysis, return partial results |

#### 📏 Adaptive Block Sizing

**Not wired (Issue #1987).** `adaptive_block_size` is called only from tests; the
production block size is the fixed `DEFAULT_BLOCK_SIZE` of 10,000 records
(`src/config/user_facing.rs`), whatever the host's available memory, and it is
read only by the test/bench-only `StreamingRecordCache`. The scale the helper
implements is:

| Available Memory | Block Size |
|-----------------|------------|
| < 2GB | 1,000 records |
| 2-4GB | 2,500 records |
| 4-8GB | 5,000 records |
| 8-16GB | 10,000 records (default) |
| 16-32GB | 25,000 records |
| > 32GB | 50,000 records |

#### 🗜️ Compressed In-Memory Cache (LZ4)

**Not wired (Issue #1987).** `CompressedLruRecordCache` is constructed only by
tests and `benches/cache_eviction.rs`; nothing selects it, under memory pressure
or otherwise. Its properties, for anyone benchmarking it:

- Discovery records contain repetitive floating-point data that compresses well
- Typical compression ratios are 2-4x
- LZ4 decompression is fast (~4 GB/s on modern hardware)

## GPU lifecycle and opting out (Issue #2588)

Callers can scope native GPU initialisation to a per-worker lifecycle and request closure to refuse new driver-step registrations and drain outstanding work (this is an initialisation drain, not permission to unload: wait for outstanding native calls to return before unloading the library), or disable native GPU use entirely with `NEAT_AI_DISCOVERY_GPU=off`. See the [GPU lifecycle contract](FFI_API.md#gpu-lifecycle-contract-issue-2588) and [CONFIGURATION.md](CONFIGURATION.md#gpu).
