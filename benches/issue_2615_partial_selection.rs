//! Issue #2615: partial selection against the legacy full sort, at the three
//! ranking stages that now keep only the best `limit` items.
//!
//! The legacy path is `sort_by` followed by `truncate`. The new path is
//! `retain_top_by_desc_key`, which selects the survivors in O(n) and sorts only
//! those. Both run in this one binary, so the comparison is like for like.
//!
//! Stages:
//! - `multi_hop_intermediates`: `(name, correlation)` pairs ranked by
//!   `|correlation|`, limit 10 (`MAX_INTERMEDIATES_PER_TARGET`).
//! - `multi_hop_final`: `MultiHopCandidate`s ranked by `estimated_improvement`,
//!   limit 50 (`MAX_TOTAL_CANDIDATES`).
//! - `combined_synapse_gain_branch`: the gain-ranked branch of
//!   `truncate_combined_synapse_candidate_sets`, with helpful, harmful and
//!   coordinated candidates split 50/30/20 and 1%, 10% or 50% retained.
//!
//! Run with `cargo bench --bench issue_2615_partial_selection`.
//!
//! Before each case is timed, one untimed run checks that the legacy and new
//! outputs agree on every item's identity and key bits. The bench panics if
//! they differ. The timings are indicative only; no threshold is asserted.
//!
//! Allocation counts are not measured. The library installs its own
//! `#[global_allocator]` (`src/lib.rs`), and a binary may have only one, so a
//! bench-local counting allocator cannot link against this crate. Peak memory is
//! instead the resident-set high-water mark (`VmHWM`) above the `VmRSS` read just
//! before each untimed run, read from procfs. It is page-granular, so small pools
//! read 0. Non-Linux hosts print `peak_extra_kib=unavailable`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)] // Pool indices, PRNG bits and retention limits are small, bounded numbers.

use criterion::measurement::WallTime;
use criterion::{
    BatchSize, BenchmarkGroup, BenchmarkId, Criterion, criterion_group, criterion_main,
};
use neat_ai_discovery::analysis::recommendation::multi_hop::MultiHopCandidate;
use neat_ai_discovery::analysis::utils::top_k::retain_top_by_desc_key;
use neat_ai_discovery::{
    CandidateSynapseJson, CoordinatedStructuralCandidateJson, CoordinatedStructuralOpJson,
};
use std::hint::black_box;
use std::time::Duration;

const POOL_SIZES: [usize; 5] = [10, 100, 1_000, 10_000, 100_000];
const INTERMEDIATE_LIMIT: usize = 10;
const FINAL_LIMIT: usize = 50;
const GAIN_RATIOS: [f64; 3] = [0.01, 0.1, 0.5];

/// Pool shapes. `Ordered` is already best-first and strictly descending.
#[derive(Clone, Copy)]
enum Dist {
    Random,
    Tied,
    Ordered,
}

impl Dist {
    const ALL: [Dist; 3] = [Dist::Random, Dist::Tied, Dist::Ordered];

    fn label(self) -> &'static str {
        match self {
            Dist::Random => "random",
            Dist::Tied => "tied",
            Dist::Ordered => "ordered",
        }
    }
}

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

    fn below(&mut self, bound: usize) -> usize {
        (self.next_u64() % bound as u64) as usize
    }
}

/// Fixed per-case seed, so every run sees the same keys.
fn seed_for(n: usize, dist: Dist) -> u64 {
    0x2615_0000 + (n as u64) * 4 + dist as u64
}

/// The pre-change ranking: a full stable sort, then a truncate.
fn legacy_top_by_desc_key<T>(items: &mut Vec<T>, limit: usize, key: impl Fn(&T) -> f32) {
    items.sort_by(|a, b| key(b).total_cmp(&key(a)));
    items.truncate(limit);
}

/// Prints `CHECK` on success. Panics if the legacy and new outputs differ.
fn assert_identical<T: PartialEq + std::fmt::Debug>(case: &str, legacy: &T, new: &T) {
    assert!(
        legacy == new,
        "{case}: legacy and new outputs differ\nlegacy: {legacy:?}\nnew: {new:?}"
    );
    println!("CHECK {case} identical=true");
}

// ---- Stage 1: multi-hop intermediates -------------------------------------

/// `(name, correlation)` pairs as `detect_multi_hop_candidates` builds them.
/// The names borrow from `names`.
fn intermediate_pool(names: &[String], dist: Dist) -> Vec<(&str, f32)> {
    let n = names.len();
    let mut rng = XorShift64::new(seed_for(n, dist));
    names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let corr = match dist {
                Dist::Random => rng.signed_unit(),
                // Equal `|correlation|` throughout; the signs still differ.
                Dist::Tied => {
                    if i % 2 == 0 {
                        0.5
                    } else {
                        -0.5
                    }
                }
                Dist::Ordered => 1.0 - i as f32 / n as f32,
            };
            (name.as_str(), corr)
        })
        .collect()
}

fn intermediates_legacy(mut items: Vec<(&str, f32)>) -> Vec<(&str, f32)> {
    legacy_top_by_desc_key(&mut items, INTERMEDIATE_LIMIT, |&(_, corr)| corr.abs());
    items
}

fn intermediates_new(mut items: Vec<(&str, f32)>) -> Vec<(&str, f32)> {
    retain_top_by_desc_key(&mut items, INTERMEDIATE_LIMIT, |&(_, corr)| corr.abs());
    items
}

fn intermediate_fingerprint(items: &[(&str, f32)]) -> Vec<(String, u32)> {
    items
        .iter()
        .map(|&(name, corr)| (name.to_string(), corr.to_bits()))
        .collect()
}

fn bench_multi_hop_intermediates(c: &mut Criterion) {
    let mut group = c.benchmark_group("issue_2615_multi_hop_intermediates");
    configure(&mut group);
    for dist in Dist::ALL {
        for &n in &POOL_SIZES {
            let names: Vec<String> = (0..n).map(|i| format!("neuron-{i}")).collect();
            let input = intermediate_pool(&names, dist);
            let case = format!("stage=multi_hop_intermediates dist={} n={n}", dist.label());
            let legacy_in = input.clone();
            let legacy = intermediate_fingerprint(&peak_run(
                &format!(
                    "stage=multi_hop_intermediates impl=legacy dist={} n={n}",
                    dist.label()
                ),
                || intermediates_legacy(legacy_in),
            ));
            let new_in = input.clone();
            let new = intermediate_fingerprint(&peak_run(
                &format!(
                    "stage=multi_hop_intermediates impl=new dist={} n={n}",
                    dist.label()
                ),
                || intermediates_new(new_in),
            ));
            assert_identical(&case, &legacy, &new);
            time_case(
                &mut group,
                format!("legacy/{}", dist.label()),
                n,
                &input,
                intermediates_legacy,
            );
            time_case(
                &mut group,
                format!("new/{}", dist.label()),
                n,
                &input,
                intermediates_new,
            );
        }
    }
    group.finish();
}

// ---- Stage 2: multi-hop final candidates ----------------------------------

/// Candidates with 2- or 3-element `String` paths, as the multi-hop detector emits.
fn candidate_pool(dist: Dist, n: usize) -> Vec<MultiHopCandidate> {
    let mut rng = XorShift64::new(seed_for(n, dist));
    (0..n)
        .map(|i| {
            let hops = 2 + rng.below(2);
            let path: Vec<String> = (0..hops).map(|hop| format!("node-{i}-{hop}")).collect();
            let estimated_improvement = match dist {
                Dist::Random => rng.unit(),
                Dist::Tied => 0.25,
                Dist::Ordered => 1.0 - i as f32 / n as f32,
            };
            MultiHopCandidate {
                path,
                estimated_improvement,
                correlation_strength: 0.5,
            }
        })
        .collect()
}

fn final_legacy(mut items: Vec<MultiHopCandidate>) -> Vec<MultiHopCandidate> {
    legacy_top_by_desc_key(&mut items, FINAL_LIMIT, |c| c.estimated_improvement);
    items
}

fn final_new(mut items: Vec<MultiHopCandidate>) -> Vec<MultiHopCandidate> {
    retain_top_by_desc_key(&mut items, FINAL_LIMIT, |c| c.estimated_improvement);
    items
}

fn final_fingerprint(items: &[MultiHopCandidate]) -> Vec<(Vec<String>, u32)> {
    items
        .iter()
        .map(|c| (c.path.clone(), c.estimated_improvement.to_bits()))
        .collect()
}

fn bench_multi_hop_final(c: &mut Criterion) {
    let mut group = c.benchmark_group("issue_2615_multi_hop_final");
    configure(&mut group);
    for dist in Dist::ALL {
        for &n in &POOL_SIZES {
            let input = candidate_pool(dist, n);
            let case = format!("stage=multi_hop_final dist={} n={n}", dist.label());
            let legacy_in = input.clone();
            let legacy = final_fingerprint(&peak_run(
                &format!(
                    "stage=multi_hop_final impl=legacy dist={} n={n}",
                    dist.label()
                ),
                || final_legacy(legacy_in),
            ));
            let new_in = input.clone();
            let new = final_fingerprint(&peak_run(
                &format!("stage=multi_hop_final impl=new dist={} n={n}", dist.label()),
                || final_new(new_in),
            ));
            assert_identical(&case, &legacy, &new);
            time_case(
                &mut group,
                format!("legacy/{}", dist.label()),
                n,
                &input,
                final_legacy,
            );
            time_case(
                &mut group,
                format!("new/{}", dist.label()),
                n,
                &input,
                final_new,
            );
        }
    }
    group.finish();
}

// ---- Stage 3: combined synapse gain branch --------------------------------

/// Candidate pools in production order: helpful, harmful, coordinated (50/30/20).
#[derive(Clone)]
struct GainPools {
    helpful: Vec<CandidateSynapseJson>,
    harmful: Vec<CandidateSynapseJson>,
    coordinated: Vec<CoordinatedStructuralCandidateJson>,
}

type Split = (
    Vec<CandidateSynapseJson>,
    Vec<CandidateSynapseJson>,
    Vec<CoordinatedStructuralCandidateJson>,
);

/// Mirrors `removal_cap_tests::harmful` in `filtering.rs`.
fn synapse_candidate(from: String, gain: f32) -> CandidateSynapseJson {
    CandidateSynapseJson {
        from_neuron_uuid: from,
        to_neuron_uuid: "output-0".to_string(),
        from_neuron_index: None,
        to_neuron_index: None,
        weight: 1.0,
        target_neuron_impact: 1.0,
        expected_creature_error_reduction: gain,
        expected_creature_score_gain: gain,
        improved_count: 10,
        total_count: 20,
        improvement_magnitude_ratio: Some(0.5),
        target_neuron_stats: None,
        prediction_confidence: 0.5,
        expected_score_gain_confidence_interval: [0.0, 1.0],
        comment: None,
        variant_key: None,
    }
}

fn coordinated_candidate(i: usize, gain: f32) -> CoordinatedStructuralCandidateJson {
    CoordinatedStructuralCandidateJson {
        operations: vec![CoordinatedStructuralOpJson::AddSynapse {
            from_neuron_uuid: format!("coordinated-{i}"),
            to_neuron_uuid: "output-0".to_string(),
            weight: 0.1,
        }],
        expected_creature_score_gain: gain,
        comment: Some(format!("coordinated-{i}")),
        ..Default::default()
    }
}

fn gain_pools(dist: Dist, n: usize) -> GainPools {
    let mut rng = XorShift64::new(seed_for(n, dist));
    // Gains are drawn in production order, so `Ordered` is best-first across all three pools.
    let gains: Vec<f32> = (0..n)
        .map(|i| match dist {
            Dist::Random => rng.unit(),
            Dist::Tied => 0.5,
            Dist::Ordered => 1.0 - i as f32 / n as f32,
        })
        .collect();
    let helpful_n = n * 50 / 100;
    let harmful_n = n * 30 / 100;
    let (helpful_gains, rest) = gains.split_at(helpful_n);
    let (harmful_gains, coordinated_gains) = rest.split_at(harmful_n);
    GainPools {
        helpful: helpful_gains
            .iter()
            .enumerate()
            .map(|(i, &g)| synapse_candidate(format!("helpful-{i}"), g))
            .collect(),
        harmful: harmful_gains
            .iter()
            .enumerate()
            .map(|(i, &g)| synapse_candidate(format!("harmful-{i}"), g))
            .collect(),
        coordinated: coordinated_gains
            .iter()
            .enumerate()
            .map(|(i, &g)| coordinated_candidate(i, g))
            .collect(),
    }
}

/// The local tagged union that the production gain branch ranks over.
enum Any {
    Helpful(CandidateSynapseJson),
    Harmful(CandidateSynapseJson),
    Coordinated(CoordinatedStructuralCandidateJson),
}

fn any_score(item: &Any) -> f32 {
    match item {
        Any::Helpful(c) | Any::Harmful(c) => c.expected_creature_score_gain,
        Any::Coordinated(c) => c.expected_creature_score_gain,
    }
}

fn combine(pools: GainPools) -> Vec<Any> {
    let total = pools.helpful.len() + pools.harmful.len() + pools.coordinated.len();
    let mut combined = Vec::with_capacity(total);
    combined.extend(pools.helpful.into_iter().map(Any::Helpful));
    combined.extend(pools.harmful.into_iter().map(Any::Harmful));
    combined.extend(pools.coordinated.into_iter().map(Any::Coordinated));
    combined
}

fn split(combined: Vec<Any>) -> Split {
    let mut helpful = Vec::new();
    let mut harmful = Vec::new();
    let mut coordinated = Vec::new();
    for item in combined {
        match item {
            Any::Helpful(c) => helpful.push(c),
            Any::Harmful(c) => harmful.push(c),
            Any::Coordinated(c) => coordinated.push(c),
        }
    }
    (helpful, harmful, coordinated)
}

/// The pre-change gain branch: combine, full stable sort, truncate, split.
fn gain_legacy(pools: GainPools, limit: usize) -> Split {
    let mut combined = combine(pools);
    legacy_top_by_desc_key(&mut combined, limit, any_score);
    split(combined)
}

/// The post-change gain branch: combine, partial selection, split.
fn gain_new(pools: GainPools, limit: usize) -> Split {
    let mut combined = combine(pools);
    retain_top_by_desc_key(&mut combined, limit, any_score);
    split(combined)
}

fn split_fingerprint(out: &Split) -> [Vec<(String, u32)>; 3] {
    [
        out.0
            .iter()
            .map(|c| {
                (
                    c.from_neuron_uuid.clone(),
                    c.expected_creature_score_gain.to_bits(),
                )
            })
            .collect(),
        out.1
            .iter()
            .map(|c| {
                (
                    c.from_neuron_uuid.clone(),
                    c.expected_creature_score_gain.to_bits(),
                )
            })
            .collect(),
        out.2
            .iter()
            .map(|c| {
                (
                    c.comment.clone().unwrap_or_default(),
                    c.expected_creature_score_gain.to_bits(),
                )
            })
            .collect(),
    ]
}

fn bench_combined_gain_branch(c: &mut Criterion) {
    let mut group = c.benchmark_group("issue_2615_combined_synapse_gain_branch");
    configure(&mut group);
    for dist in Dist::ALL {
        for &n in &POOL_SIZES {
            let pools = gain_pools(dist, n);
            for ratio in GAIN_RATIOS {
                let limit = ((n as f64 * ratio) as usize).max(1);
                let case = format!(
                    "stage=combined_synapse_gain_branch dist={} n={n} ratio={ratio}",
                    dist.label()
                );
                let legacy_in = pools.clone();
                let legacy = split_fingerprint(&peak_run(
                    &format!(
                        "stage=combined_synapse_gain_branch impl=legacy dist={} n={n} ratio={ratio}",
                        dist.label()
                    ),
                    || gain_legacy(legacy_in, limit),
                ));
                let new_in = pools.clone();
                let new = split_fingerprint(&peak_run(
                    &format!(
                        "stage=combined_synapse_gain_branch impl=new dist={} n={n} ratio={ratio}",
                        dist.label()
                    ),
                    || gain_new(new_in, limit),
                ));
                assert_identical(&case, &legacy, &new);
                time_case(
                    &mut group,
                    format!("legacy/{}/ratio={ratio}", dist.label()),
                    n,
                    &pools,
                    move |p| gain_legacy(p, limit),
                );
                time_case(
                    &mut group,
                    format!("new/{}/ratio={ratio}", dist.label()),
                    n,
                    &pools,
                    move |p| gain_new(p, limit),
                );
            }
        }
    }
    group.finish();
}

// ---- Timing harness -------------------------------------------------------

fn configure(group: &mut BenchmarkGroup<'_, WallTime>) {
    group
        .sample_size(10)
        .measurement_time(Duration::from_millis(800))
        .warm_up_time(Duration::from_millis(200));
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

/// Times `routine` on a fresh clone of `input` per iteration. The clone is
/// set up outside the timed region.
fn time_case<I: Clone, O>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    label: String,
    n: usize,
    input: &I,
    routine: impl Fn(I) -> O,
) {
    group.bench_with_input(BenchmarkId::new(label, n), input, |b, input| {
        b.iter_batched(
            || input.clone(),
            |v| black_box(routine(v)),
            BatchSize::LargeInput,
        );
    });
}

criterion_group!(
    benches,
    bench_multi_hop_intermediates,
    bench_multi_hop_final,
    bench_combined_gain_branch
);
criterion_main!(benches);
