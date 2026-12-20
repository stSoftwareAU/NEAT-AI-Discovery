//! Issue #2614: enclosing-function benchmarks, pre-change versus head.
//!
//! Times `detect_fan_in_candidates` (one target, many qualifying inputs) and
//! `compute_network_layers` + `hierarchical_focus_selection` on synthetic
//! creatures. The pre-change implementations from `tests/issue_2614_support`
//! run side by side with the head implementations in one process, on the same
//! fixture and back to back, so no source swap is needed. Criterion ids are
//! `pre_change/..` and `head/..` and sit adjacent in the output.
//!
//! Memory is measured before the timings. The crate installs a private
//! `#[global_allocator]`, so a bench cannot install a counting allocator.
//! Instead the bench re-runs itself as a child process with glibc's `mtrace`
//! (via the preloaded `libc_malloc_debug.so.0`), which traces one warmed-up
//! call of each workload. The parent parses the trace and prints the
//! allocation count, bytes allocated and peak live heap per single call.
//! This needs glibc with `libc_malloc_debug.so.0` preloadable, and fails loudly
//! otherwise.
//!
//! Run with:
//! `cargo bench --bench issue_2614_enclosing -- --warm-up-time 1 --measurement-time 2 --noplot`

#![allow(clippy::cast_precision_loss)]
#![allow(clippy::cast_possible_truncation)]

#[path = "../tests/issue_2614_support/mod.rs"]
mod support;

use criterion::{BenchmarkId, Criterion, criterion_group};
use neat_ai_discovery::analysis::recommendation::fan_in::detect_fan_in_candidates;
use neat_ai_discovery::focus::{
    AllocationStrategy, compute_network_layers, hierarchical_focus_selection,
};
use neat_ai_discovery::types::DiscoverRecord;
use neat_ai_discovery::{CreatureJson, NeuronJson, SynapseJson};
use std::collections::HashMap;
use std::hint::black_box;
use std::process::Command;

use support::fan_in_pre_change::detect_fan_in_candidates as detect_fan_in_candidates_pre_change;
use support::reference_hierarchical_focus_selection;

const FAN_IN_SIZES: [usize; 6] = [8, 64, 256, 1024, 4096, 10_000];
const FOCUS_SIZES: [usize; 4] = [8, 100, 1000, 10_000];
const NARROW: usize = 10;
const CHILD_FLAG: &str = "--issue-2614-memory-child";

const SAMPLES: u32 = 40;

/// Deterministic value in `[-1, 1)` from an index pair (integer hash).
fn noise(a: u64, b: u64) -> f32 {
    let mut z = a
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(b.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    z = (z ^ (z >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 27;
    ((z >> 40) as f32 / (1u64 << 23) as f32) - 1.0
}

fn neuron(uuid: String, neuron_type: &str) -> NeuronJson {
    NeuronJson {
        uuid,
        neuron_type: neuron_type.to_string(),
        squash: "IDENTITY".to_string(),
        bias: 0.0,
    }
}

fn record(uuid: &str, obs_index: u32, activation: f32, error: f32) -> DiscoverRecord {
    DiscoverRecord {
        obs_index,
        neuron_uuid: uuid.to_string(),
        value: Some(activation),
        activation,
        errors: vec![error],
    }
}

/// One output target plus `n` inputs whose activations track the target error
/// with a per-input amount of noise, so most qualify with distinct strengths.
fn fan_in_fixture(n: usize) -> (CreatureJson, Vec<(String, Vec<DiscoverRecord>)>) {
    let errors: Vec<f32> = (0..SAMPLES).map(|j| noise(0, u64::from(j)) * 4.0).collect();
    let mut neurons: Vec<NeuronJson> = (0..n)
        .map(|i| neuron(format!("in-{i:05}"), "input"))
        .collect();
    neurons.push(neuron("out-0".to_string(), "output"));

    let mut records = vec![(
        "out-0".to_string(),
        (0..SAMPLES)
            .zip(&errors)
            .map(|(j, &e)| record("out-0", j, 0.5, e))
            .collect(),
    )];
    for i in 0..n {
        let uuid = format!("in-{i:05}");
        let spread = 0.2 + 3.0 * (i as f32 / n as f32);
        let recs = (0..SAMPLES)
            .zip(&errors)
            .map(|(j, &e)| {
                let a = e + spread * noise(i as u64 + 1, u64::from(j));
                record(&uuid, j, a, 0.0)
            })
            .collect();
        records.push((uuid, recs));
    }
    (
        CreatureJson {
            neurons,
            synapses: Vec::new(),
            input: n,
            output: 1,
        },
        records,
    )
}

fn bench_fan_in_detection(c: &mut Criterion) {
    let mut group = c.benchmark_group("fan_in_detection");
    for &n in &FAN_IN_SIZES {
        let (creature, records) = fan_in_fixture(n);
        group.bench_with_input(BenchmarkId::new("pre_change", n), &n, |b, _| {
            b.iter(|| {
                black_box(detect_fan_in_candidates_pre_change(
                    black_box(&creature),
                    black_box(&records),
                    &None,
                ))
            });
        });
        group.bench_with_input(BenchmarkId::new("head", n), &n, |b, _| {
            b.iter(|| {
                black_box(detect_fan_in_candidates(
                    black_box(&creature),
                    black_box(&records),
                    &None,
                ))
            });
        });
    }
    group.finish();
}

/// Inputs, `HIDDEN_LAYERS` layers of `n / HIDDEN_LAYERS` hidden neurons (each
/// fed by two earlier neurons) and two outputs, in forward-only order.
const HIDDEN_LAYERS: usize = 5;
const INPUTS: usize = 8;

fn layered_creature(n: usize) -> (CreatureJson, HashMap<String, f32>) {
    let per_layer = (n / HIDDEN_LAYERS).max(1);
    let mut neurons: Vec<NeuronJson> = (0..INPUTS)
        .map(|i| neuron(format!("in-{i}"), "input"))
        .collect();
    let mut synapses = Vec::new();
    let mut scores = HashMap::new();
    let mut previous: Vec<String> = neurons.iter().map(|x| x.uuid.clone()).collect();

    let edge = |from: &str, to: &str| SynapseJson {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight: 0.5,
        synapse_type: None,
    };

    for layer in 0..HIDDEN_LAYERS {
        let mut current = Vec::with_capacity(per_layer);
        for i in 0..per_layer {
            let uuid = format!("h-{layer}-{i:05}");
            for k in 0..2 {
                synapses.push(edge(&previous[(i * 2 + k) % previous.len()], &uuid));
            }
            scores.insert(uuid.clone(), (noise(layer as u64, i as u64) * 4.0).round());
            neurons.push(neuron(uuid.clone(), "hidden"));
            current.push(uuid);
        }
        previous = current;
    }
    for o in 0..2 {
        let uuid = format!("out-{o}");
        for k in 0..2 {
            synapses.push(edge(&previous[(o * 2 + k) % previous.len()], &uuid));
        }
        neurons.push(neuron(uuid, "output"));
    }

    (
        CreatureJson {
            neurons,
            synapses,
            input: INPUTS,
            output: 2,
        },
        scores,
    )
}

fn bench_focus_enclosing(c: &mut Criterion) {
    let mut group = c.benchmark_group("focus_enclosing");
    for &n in &FOCUS_SIZES {
        let (creature, scores) = layered_creature(n);
        for (label, max_focus) in [("narrow", NARROW), ("broad", n / 2)] {
            group.bench_function(format!("pre_change/{label}/{n}"), |b| {
                b.iter(|| {
                    let layers = compute_network_layers(black_box(&creature));
                    black_box(reference_hierarchical_focus_selection(
                        &creature,
                        &layers,
                        max_focus,
                        AllocationStrategy::Proportional,
                        black_box(&scores),
                    ))
                });
            });
            group.bench_function(format!("head/{label}/{n}"), |b| {
                b.iter(|| {
                    let layers = compute_network_layers(black_box(&creature));
                    black_box(hierarchical_focus_selection(
                        &creature,
                        &layers,
                        max_focus,
                        AllocationStrategy::Proportional,
                        black_box(&scores),
                    ))
                });
            });
        }
    }
    group.finish();
}

criterion_group!(benches, bench_fan_in_detection, bench_focus_enclosing);

// ---------------------------------------------------------------------------
// Memory measurement via glibc mtrace in a child process
// ---------------------------------------------------------------------------

unsafe extern "C" {
    fn mtrace();
    fn muntrace();
}

/// Runs the workload once on a prepared fixture and returns nothing, so the
/// result is dropped by the caller's scope.
fn run_focus(
    creature: &CreatureJson,
    scores: &HashMap<String, f32>,
    max_focus: usize,
    pre_change: bool,
) {
    let layers = compute_network_layers(black_box(creature));
    if pre_change {
        drop(black_box(reference_hierarchical_focus_selection(
            creature,
            &layers,
            max_focus,
            AllocationStrategy::Proportional,
            black_box(scores),
        )));
    } else {
        drop(black_box(hierarchical_focus_selection(
            creature,
            &layers,
            max_focus,
            AllocationStrategy::Proportional,
            black_box(scores),
        )));
    }
}

fn run_fan_in(
    creature: &CreatureJson,
    records: &[(String, Vec<DiscoverRecord>)],
    pre_change: bool,
) {
    if pre_change {
        drop(black_box(detect_fan_in_candidates_pre_change(
            black_box(creature),
            black_box(records),
            &None,
        )));
    } else {
        drop(black_box(detect_fan_in_candidates(
            black_box(creature),
            black_box(records),
            &None,
        )));
    }
}

/// Child mode: `<workload> <impl> <n>`. Warms up untraced, then traces one call.
fn run_memory_child(args: &[String]) {
    let [workload, implementation, n] = args else {
        panic!("{CHILD_FLAG} expects <workload> <impl> <n>, got {args:?}");
    };
    let pre_change = match implementation.as_str() {
        "pre_change" => true,
        "head" => false,
        other => panic!("unknown impl {other:?}, expected pre_change or head"),
    };
    let n: usize = n.parse().unwrap_or_else(|e| panic!("invalid n {n:?}: {e}"));

    // Each arm builds its fixture, warms up untraced, then traces one call.
    let traced = |work: &dyn Fn()| {
        work();
        // SAFETY: `mtrace` takes no arguments and is provided by glibc (or the
        // preloaded libc_malloc_debug.so.0). It is called from a single thread
        // before the traced call and paired with `muntrace` below.
        unsafe { mtrace() };
        work();
        // SAFETY: `muntrace` takes no arguments, and mtrace was enabled above.
        unsafe { muntrace() };
    };
    match workload.as_str() {
        "fan_in" => {
            let (creature, records) = fan_in_fixture(n);
            traced(&|| run_fan_in(&creature, &records, pre_change));
        }
        "focus_narrow" | "focus_broad" => {
            let max_focus = if workload == "focus_narrow" {
                NARROW
            } else {
                n / 2
            };
            let (creature, scores) = layered_creature(n);
            traced(&|| run_focus(&creature, &scores, max_focus, pre_change));
        }
        other => panic!("unknown workload {other:?}, expected fan_in, focus_narrow or focus_broad"),
    }
}

#[derive(Debug, Clone, Copy)]
struct MemoryStats {
    allocations: u64,
    bytes_allocated: u64,
    peak_live_bytes: u64,
}

fn parse_hex(token: Option<&str>, line: &str) -> u64 {
    let token = token.unwrap_or_else(|| panic!("missing field in mtrace line {line:?}"));
    u64::from_str_radix(token.trim_start_matches("0x"), 16)
        .unwrap_or_else(|e| panic!("bad hex {token:?} in mtrace line {line:?}: {e}"))
}

/// Parses an mtrace log. Event lines are `[@ caller] <op> <addr> [<size>]` with
/// op one of `+` alloc, `-` free, `<` realloc old, `>` realloc new. Lines
/// starting with `=` are markers.
fn parse_mtrace(trace: &str) -> MemoryStats {
    let mut sizes: HashMap<u64, u64> = HashMap::new();
    let (mut live, mut peak, mut allocations, mut bytes) = (0u64, 0u64, 0u64, 0u64);
    for line in trace.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('=') {
            continue;
        }
        let mut tokens = trimmed.split_whitespace();
        let op = tokens
            .by_ref()
            .find(|t| matches!(*t, "+" | "-" | "<" | ">"))
            .unwrap_or_else(|| panic!("unparseable mtrace line {line:?}"));
        let addr = parse_hex(tokens.next(), line);
        match op {
            "+" | ">" => {
                let size = parse_hex(tokens.next(), line);
                sizes.insert(addr, size);
                allocations += 1;
                bytes += size;
                live += size;
                peak = peak.max(live);
            }
            _ => {
                if let Some(size) = sizes.remove(&addr) {
                    live = live.saturating_sub(size);
                }
            }
        }
    }
    MemoryStats {
        allocations,
        bytes_allocated: bytes,
        peak_live_bytes: peak,
    }
}

fn measure_child(workload: &str, implementation: &str, n: usize) -> MemoryStats {
    let dir = tempfile::tempdir().expect("create temp dir for mtrace output");
    let trace_path = dir.path().join("mtrace.log");
    let exe = std::env::current_exe().expect("locate current executable");
    let output = Command::new(exe)
        .args([CHILD_FLAG, workload, implementation, &n.to_string()])
        .env("LD_PRELOAD", "libc_malloc_debug.so.0")
        .env("MALLOC_TRACE", &trace_path)
        .output()
        .expect("spawn mtrace child");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "mtrace child {workload} {implementation} {n} failed ({}): {stderr}",
        output.status
    );
    let trace = std::fs::read_to_string(&trace_path).unwrap_or_else(|e| {
        panic!("mtrace file {trace_path:?} missing ({e}); child stderr: {stderr}")
    });
    assert!(
        !trace.trim().is_empty(),
        "mtrace file is empty; child stderr: {stderr}"
    );
    let stats = parse_mtrace(&trace);
    assert!(
        stats.allocations > 0,
        "mtrace recorded no allocation events: mtrace was inactive. \
         libc_malloc_debug.so.0 must be preloadable (glibc). Child stderr: {stderr}"
    );
    stats
}

fn print_memory_report() {
    println!("Issue #2614 enclosing workloads: heap use of one call (glibc mtrace)");
    println!(
        "{:<13} {:>6} {:>6}  {:<10} {:>11} {:>15} {:>15}",
        "workload", "n", "limit", "impl", "allocations", "bytes allocated", "peak live bytes"
    );
    let mut cases: Vec<(&str, usize, String)> = Vec::new();
    for &n in &FAN_IN_SIZES {
        cases.push(("fan_in", n, "-".to_string()));
    }
    for &n in &FOCUS_SIZES {
        cases.push(("focus_narrow", n, NARROW.to_string()));
        cases.push(("focus_broad", n, (n / 2).to_string()));
    }
    for (workload, n, limit) in cases {
        for implementation in ["pre_change", "head"] {
            let s = measure_child(workload, implementation, n);
            println!(
                "{workload:<13} {n:>6} {limit:>6}  {implementation:<10} {:>11} {:>15} {:>15}",
                s.allocations, s.bytes_allocated, s.peak_live_bytes
            );
        }
    }
    println!();
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let Some(pos) = args.iter().position(|a| a == CHILD_FLAG) {
        run_memory_child(&args[pos + 1..]);
        return;
    }
    print_memory_report();
    benches();
    Criterion::default().configure_from_args().final_summary();
}
