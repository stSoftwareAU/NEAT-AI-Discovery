//! Issue #2615: end-to-end cost of `detect_multi_hop_candidates`, the workload
//! that encloses the partial-selection change.
//!
//! The fixtures use only public API that also exists before the change, so
//! this bench runs unchanged on the pre-change tree. To compare, run
//! `cargo bench --bench issue_2615_multi_hop_e2e` on each tree.
//!
//! Each size is `(inputs, hidden, outputs)`, with 100 observations per neuron.
//! A shared latent signal drives every neuron's activation and error, so many
//! intermediates clear the correlation threshold and the per-target and total
//! caps do real work.
//!
//! Run with `cargo bench --bench issue_2615_multi_hop_e2e`. The numbers are
//! indicative; no threshold is asserted.
//!
//! Allocation counts are not measured: the library's `#[global_allocator]`
//! (`src/lib.rs`) prevents a bench-local counting allocator, as explained in
//! `issue_2615_partial_selection.rs`. Peak memory is the resident-set
//! high-water mark (`VmHWM`) above the `VmRSS` read just before the untimed run,
//! read from procfs. It is page-granular, so small sizes may read 0. Non-Linux
//! hosts print `peak_extra_kib=unavailable`.

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)] // Observation indices are small, bounded numbers.

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use neat_ai_discovery::analysis::recommendation::multi_hop::detect_multi_hop_candidates;
use neat_ai_discovery::types::DiscoverRecord;
use neat_ai_discovery::{CreatureJson, NeuronJson, SynapseJson};
use std::hint::black_box;
use std::time::Duration;

const OBSERVATIONS: usize = 100;
const SIZES: [(usize, usize, usize); 3] = [(8, 8, 2), (32, 32, 4), (96, 96, 8)];

/// Tiny xorshift64 PRNG with fixed seeds, so no dependency is needed.
struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// Uniform in `[0, 1)`.
    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Uniform in `[-1, 1)`.
    fn signed_unit(&mut self) -> f32 {
        self.unit() * 2.0 - 1.0
    }
}

struct Fixture {
    creature: CreatureJson,
    records: Vec<(String, Vec<DiscoverRecord>)>,
}

/// Builds a sparse forward-only creature (inputs feed hidden neurons, hidden
/// neurons feed outputs) and its per-neuron records.
fn build_fixture(inputs: usize, hidden: usize, outputs: usize) -> Fixture {
    let seed = 0x2615 + (inputs * 1_000 + hidden * 10 + outputs) as u64;
    let mut rng = XorShift64::new(seed);

    // Every neuron tracks this signal, so intermediates correlate with the errors.
    let signal: Vec<f32> = (0..OBSERVATIONS).map(|_| rng.signed_unit()).collect();

    let mut specs: Vec<(String, &'static str, &'static str)> = Vec::new();
    for i in 0..inputs {
        specs.push((format!("input-{i}"), "input", "IDENTITY"));
    }
    for h in 0..hidden {
        specs.push((format!("hidden-{h}"), "hidden", "TANH"));
    }
    for o in 0..outputs {
        specs.push((format!("output-{o}"), "output", "IDENTITY"));
    }

    let neurons: Vec<NeuronJson> = specs
        .iter()
        .map(|(uuid, neuron_type, squash)| NeuronJson {
            uuid: uuid.clone(),
            neuron_type: neuron_type.to_string(),
            squash: squash.to_string(),
            bias: 0.0,
        })
        .collect();

    let mut synapses = Vec::new();
    for h in 0..hidden {
        for i in 0..inputs {
            if rng.unit() < 0.25 {
                synapses.push(SynapseJson {
                    from_uuid: format!("input-{i}"),
                    to_uuid: format!("hidden-{h}"),
                    weight: 0.5,
                    synapse_type: None,
                });
            }
        }
    }
    for o in 0..outputs {
        for h in 0..hidden {
            if rng.unit() < 0.25 {
                synapses.push(SynapseJson {
                    from_uuid: format!("hidden-{h}"),
                    to_uuid: format!("output-{o}"),
                    weight: 0.5,
                    synapse_type: None,
                });
            }
        }
    }

    let mut records = Vec::with_capacity(specs.len());
    for (uuid, neuron_type, _) in &specs {
        let is_input = *neuron_type == "input";
        let sign: f32 = if rng.unit() < 0.5 { -1.0 } else { 1.0 };
        let mut rows = Vec::with_capacity(OBSERVATIONS);
        for (obs, &sig) in signal.iter().enumerate() {
            let activation = sign * 0.8 * sig + 0.2 * rng.signed_unit();
            let error = 0.5 * sig + 0.1 * rng.signed_unit();
            rows.push(DiscoverRecord {
                obs_index: obs as u32,
                neuron_uuid: uuid.clone(),
                value: Some(activation),
                activation,
                // Inputs are never targets, so they carry no errors.
                errors: if is_input { Vec::new() } else { vec![error] },
            });
        }
        records.push((uuid.clone(), rows));
    }

    Fixture {
        creature: CreatureJson {
            neurons,
            synapses,
            input: inputs,
            output: outputs,
        },
        records,
    }
}

/// Resets the kernel's peak-RSS mark (`VmHWM`) to the current RSS. Linux only;
/// elsewhere the write fails and is ignored.
fn reset_peak_rss() {
    let _ = std::fs::write("/proc/self/clear_refs", "5");
}

/// Reads a `kB` field such as `VmRSS` or `VmHWM` from `/proc/self/status`.
/// `None` when procfs is unavailable.
fn read_status_kib(field: &str) -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status
        .lines()
        .find_map(|line| line.strip_prefix(field)?.strip_prefix(':'))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

/// Runs `routine` once and prints `PEAK <label> peak_extra_kib=<kib>`: the rise
/// in `VmHWM` above the `VmRSS` read just before the call. Prints `unavailable`
/// when procfs cannot be read, so the bench still completes.
fn peak_run<O>(label: &str, routine: impl FnOnce() -> O) -> O {
    reset_peak_rss();
    let rss_before = read_status_kib("VmRSS");
    let out = routine();
    let extra = match (read_status_kib("VmHWM"), rss_before) {
        (Some(hwm), Some(before)) => hwm.saturating_sub(before).to_string(),
        _ => "unavailable".to_string(),
    };
    println!("PEAK {label} peak_extra_kib={extra}");
    out
}

fn multi_hop_detector_e2e(c: &mut Criterion) {
    let mut group = c.benchmark_group("multi_hop_detector_e2e");
    group
        .sample_size(10)
        .measurement_time(Duration::from_millis(800))
        .warm_up_time(Duration::from_millis(200));

    for (inputs, hidden, outputs) in SIZES {
        let fixture = build_fixture(inputs, hidden, outputs);

        // Untimed run: the candidate count shows the caps are reached. The fixture
        // is borrowed and already resident, so nothing is cloned before the reset.
        let candidates = peak_run(
            &format!("stage=multi_hop_detector_e2e size={inputs}x{hidden}x{outputs}"),
            || detect_multi_hop_candidates(&fixture.creature, &fixture.records, &None),
        );
        println!(
            "CANDIDATES inputs={inputs} hidden={hidden} outputs={outputs} count={}",
            candidates.len()
        );

        let id = BenchmarkId::new(
            "detect_multi_hop_candidates",
            format!("{inputs}x{hidden}x{outputs}"),
        );
        group.bench_with_input(id, &fixture, |b, fixture| {
            b.iter(|| {
                black_box(detect_multi_hop_candidates(
                    black_box(&fixture.creature),
                    black_box(&fixture.records),
                    &None,
                ))
            });
        });
    }
    group.finish();
}

criterion_group!(benches, multi_hop_detector_e2e);
criterion_main!(benches);
