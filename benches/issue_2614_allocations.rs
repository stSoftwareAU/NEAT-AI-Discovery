//! Issue #2614: allocations and peak heap of partial selection versus full sort.
//!
//! The library crate installs its own `#[global_allocator]` (a private
//! `TrackingAlloc` in `src/lib.rs`), so any binary that links it cannot add a
//! counting allocator. This bench therefore never references
//! `neat_ai_discovery`: it compiles the production helper
//! `src/analysis/utils/top_k.rs` directly through `#[path]`, installs its own
//! counting allocator, and runs that helper against the pre-change
//! `sort_by` + `truncate` on the element types and comparators the three call
//! sites use (`rank_input_scores`, the fan-in candidate cap, and focus
//! selection). Element types mirror the production layouts field for field.
//!
//! For each case it prints, per single call: allocation count, total bytes
//! allocated, and peak live heap above the starting level. The input vector is
//! built before the counters reset, and both paths consume an identical copy.
//! The output is deterministic (fixed seeds, single thread), so there is no
//! timing and nothing to assert in CI.
//!
//! Run with:
//! `cargo bench --bench issue_2614_allocations`

#![allow(clippy::cast_precision_loss)]
#![allow(clippy::cast_possible_truncation)]

// The helper's own unit-test module is compiled here too, without its tests.
#[allow(unused_imports)]
#[path = "../src/analysis/utils/top_k.rs"]
mod top_k;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cmp::Ordering;
use std::collections::HashMap;
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use top_k::select_top_k_by;

// ---------------------------------------------------------------------------
// Counting allocator
// ---------------------------------------------------------------------------

struct Counting;

static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn grow(size: usize) {
    ALLOCS.fetch_add(1, Relaxed);
    BYTES.fetch_add(size, Relaxed);
    let live = LIVE.fetch_add(size, Relaxed) + size;
    PEAK.fetch_max(live, Relaxed);
}

// SAFETY: every request is forwarded unchanged to `System`; the counters only
// observe sizes and never alter the returned pointers.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: `layout` is forwarded unchanged to the System allocator.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            grow(layout.size());
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: `layout` is forwarded unchanged to the System allocator.
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            grow(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr`/`layout` are forwarded unchanged, per the caller's contract.
        unsafe { System.dealloc(ptr, layout) };
        LIVE.fetch_sub(layout.size(), Relaxed);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: `ptr`/`layout`/`new_size` are forwarded unchanged, per the caller's contract.
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            // A realloc counts as one allocation; only growth adds bytes.
            ALLOCS.fetch_add(1, Relaxed);
            let old_size = layout.size();
            if new_size >= old_size {
                BYTES.fetch_add(new_size - old_size, Relaxed);
                let live = LIVE.fetch_add(new_size - old_size, Relaxed) + new_size - old_size;
                PEAK.fetch_max(live, Relaxed);
            } else {
                LIVE.fetch_sub(old_size - new_size, Relaxed);
            }
        }
        new_ptr
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

#[derive(Clone, Copy)]
struct Stats {
    allocs: usize,
    bytes: usize,
    peak_above_start: usize,
}

/// Run `op` on `input` and return what it allocated, including the drop of its
/// result so both paths are charged for everything they create.
fn measure<T, R>(input: Vec<T>, op: impl FnOnce(Vec<T>) -> R) -> Stats {
    let start = LIVE.load(Relaxed);
    ALLOCS.store(0, Relaxed);
    BYTES.store(0, Relaxed);
    PEAK.store(start, Relaxed);
    let out = op(black_box(input));
    let stats = Stats {
        allocs: ALLOCS.load(Relaxed),
        bytes: BYTES.load(Relaxed),
        peak_above_start: PEAK.load(Relaxed).saturating_sub(start),
    };
    drop(black_box(out));
    stats
}

/// Measure the pre-change `sort_by` + `truncate` and `select_top_k_by` on the
/// same items, and check they return the same order.
fn compare<T: Clone + PartialEq>(
    items: &[T],
    k: usize,
    order: impl Fn(&T, &T) -> Ordering + Copy,
) -> (Stats, Stats) {
    let reference = measure(items.to_vec(), |mut v| {
        v.sort_by(order);
        v.truncate(k);
        v
    });
    let partial = measure(items.to_vec(), |v| select_top_k_by(v, k, order));

    let mut expected = items.to_vec();
    expected.sort_by(order);
    expected.truncate(k);
    assert!(
        select_top_k_by(items.to_vec(), k, order) == expected,
        "partial selection diverged from the reference"
    );
    (reference, partial)
}

// ---------------------------------------------------------------------------
// Fixtures (mirror the production element layouts)
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn signed_unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }
}

/// Mirrors `fan_in::FanInCandidate` field for field.
#[derive(Clone, PartialEq)]
struct Candidate {
    input_uuids: Vec<String>,
    target_uuid: String,
    input_weights: Vec<f32>,
    output_weight: f32,
    activation: String,
    estimated_improvement: f32,
    mean_input_error_correlation: f32,
    input_mutual_correlation: f32,
    sample_count: usize,
    reason: String,
}

/// Mirrors `focus::NeuronInfo`.
#[derive(PartialEq)]
struct NeuronInfo {
    uuid: String,
    neuron_type: String,
}

type RankItem<'a> = (&'a str, f32, HashMap<u32, f32>);

fn rank_order(a: &RankItem<'_>, b: &RankItem<'_>) -> Ordering {
    b.1.abs().total_cmp(&a.1.abs()).then_with(|| a.0.cmp(b.0))
}

fn cap_order(a: &Candidate, b: &Candidate) -> Ordering {
    b.estimated_improvement
        .total_cmp(&a.estimated_improvement)
        .then_with(|| a.target_uuid.cmp(&b.target_uuid))
        .then_with(|| a.input_uuids.cmp(&b.input_uuids))
}

fn focus_order(a: &(&NeuronInfo, f32), b: &(&NeuronInfo, f32)) -> Ordering {
    b.1.total_cmp(&a.1).then_with(|| a.0.uuid.cmp(&b.0.uuid))
}

const SIZES: [usize; 7] = [8, 16, 32, 100, 1000, 4096, 10_000];

fn limits(narrow: usize, n: usize) -> [(&'static str, usize); 2] {
    [("narrow", narrow), ("broad", (n / 2).max(1))]
}

fn row(workload: &str, n: usize, label: &str, k: usize, r: Stats, p: Stats) {
    println!(
        "{workload:<10} {n:>6} {label:<6} {k:>5} | {:>6} {:>10} {:>10} | {:>6} {:>10} {:>10}",
        r.allocs, r.bytes, r.peak_above_start, p.allocs, p.bytes, p.peak_above_start
    );
}

fn main() {
    // Criterion-style flags (`--bench`, filters) are accepted and ignored.
    println!("Issue #2614 allocation report: per single call, bytes");
    println!(
        "{:<10} {:>6} {:<6} {:>5} | {:>6} {:>10} {:>10} | {:>6} {:>10} {:>10}",
        "workload",
        "n",
        "limit",
        "k",
        "ref#",
        "ref bytes",
        "ref peak",
        "part#",
        "part bytes",
        "part peak"
    );

    for &n in &SIZES {
        let mut rng = Rng(0x2614 + n as u64);
        let uuids: Vec<String> = (0..n).map(|i| format!("in-{i:05}")).collect();
        let items: Vec<RankItem<'_>> = uuids
            .iter()
            .map(|u| {
                let payload: HashMap<u32, f32> = (0..4).map(|j| (j, rng.signed_unit())).collect();
                (u.as_str(), rng.signed_unit(), payload)
            })
            .collect();
        for (label, k) in limits(15, n) {
            let (r, p) = compare(&items, k, rank_order);
            row("rank", n, label, k, r, p);
        }
    }

    for &n in &SIZES {
        let mut rng = Rng(0x2615 + n as u64);
        let items: Vec<Candidate> = (0..n)
            .map(|i| Candidate {
                input_uuids: vec![format!("in-{:05}", i % 97), format!("in-{:05}", i % 89)],
                target_uuid: format!("out-{}", i % 7),
                input_weights: vec![rng.signed_unit(), rng.signed_unit()],
                output_weight: rng.signed_unit(),
                activation: "TANH".to_string(),
                estimated_improvement: (rng.signed_unit() * 16.0).round() / 16.0,
                mean_input_error_correlation: rng.signed_unit(),
                input_mutual_correlation: rng.signed_unit(),
                sample_count: 40,
                reason: format!("fan-in {i}"),
            })
            .collect();
        for (label, k) in limits(30, n) {
            let (r, p) = compare(&items, k, cap_order);
            row("cap", n, label, k, r, p);
        }
    }

    for &n in &SIZES {
        let mut rng = Rng(0x2616 + n as u64);
        let neurons: Vec<NeuronInfo> = (0..n)
            .map(|i| NeuronInfo {
                uuid: format!("h-{i:05}"),
                neuron_type: "hidden".to_string(),
            })
            .collect();
        let items: Vec<(&NeuronInfo, f32)> = neurons
            .iter()
            .map(|x| (x, (rng.signed_unit() * 4.0).round()))
            .collect();
        for (label, k) in limits(10, n) {
            let (r, p) = compare(&items, k, focus_order);
            row("focus", n, label, k, r, p);
        }
    }
}
