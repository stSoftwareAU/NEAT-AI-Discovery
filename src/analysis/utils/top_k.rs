//! Partial top-k selection that reproduces a stable descending sort (Issue #2615).

use std::cmp::Ordering;

/// Keep the `limit` items with the largest `key`, best first.
///
/// The result is exactly what `items.sort_by(|a, b| key(b).total_cmp(&key(a)))`
/// followed by `items.truncate(limit)` produces: keys are ordered by
/// `f32::total_cmp` (so `-0.0` ranks below `0.0` and NaNs have a fixed place),
/// and equal keys keep their input order. Three paths, chosen by the input:
/// - already best-first (including all-tied): a stable sort would leave the
///   items unchanged, so only truncate;
/// - at least half survive (`len <= 2 * limit`): a full stable sort, then truncate;
/// - otherwise an O(n) selection on `(key, input ordinal)` pairs, then an
///   O(k log k) stable sort of the survivors.
///
/// `key` must be pure (it is called more than once per item).
pub fn retain_top_by_desc_key<T>(items: &mut Vec<T>, limit: usize, key: impl Fn(&T) -> f32) {
    let desc = |a: &T, b: &T| key(b).total_cmp(&key(a));
    // Already best-first (including all-tied): a stable sort would leave it unchanged.
    if items.is_sorted_by(|a, b| desc(a, b) != Ordering::Greater) {
        items.truncate(limit);
        return;
    }
    if limit == 0 {
        items.clear();
        return;
    }
    // SIMPLE-ON-PURPOSE: at least half survive, so a full stable sort is cheaper than select + retain. Upgrade when a benchmark shows the select path winning at that retention.
    if items.len() <= limit.saturating_mul(2) {
        items.sort_by(desc);
        items.truncate(limit);
        return;
    }
    // Rank by key (descending), then by input ordinal: a strict total order.
    let rank = |a: &(f32, usize), b: &(f32, usize)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
    let mut keyed: Vec<(f32, usize)> = items
        .iter()
        .enumerate()
        .map(|(i, item)| (key(item), i))
        .collect();
    let (_, &mut cutoff, _) = keyed.select_nth_unstable_by(limit - 1, rank);
    drop(keyed);
    let mut ordinal = 0usize;
    items.retain(|item| {
        let keep = rank(&(key(item), ordinal), &cutoff) != Ordering::Greater;
        ordinal += 1;
        keep
    });
    // Survivors are still in input order, so a stable sort reproduces the full sort's prefix.
    items.sort_by(desc);
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)] // Test-only PRNG and fixture casts, bounded by construction (Issue #2615)
mod tests {
    use super::retain_top_by_desc_key;

    /// The pre-change behaviour: a full stable sort followed by a truncate.
    fn legacy<T: Clone>(items: &[T], limit: usize, key: impl Fn(&T) -> f32) -> Vec<T> {
        let mut out = items.to_vec();
        out.sort_by(|a, b| key(b).total_cmp(&key(a)));
        out.truncate(limit);
        out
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

        fn below(&mut self, bound: usize) -> usize {
            (self.next_u64() % bound as u64) as usize
        }
    }

    const NAN_A: f32 = f32::from_bits(0x7fc0_0001);
    const NAN_B: f32 = f32::from_bits(0xffc0_0000);

    /// Items are `(input ordinal, key)`, so every item is distinguishable.
    fn items_from_keys(keys: &[f32]) -> Vec<(u32, f32)> {
        keys.iter()
            .enumerate()
            .map(|(i, &k)| (i as u32, k))
            .collect()
    }

    /// Asserts the helper reproduces the legacy sort and truncate exactly: the same
    /// ids in the same order, with bit-identical keys.
    fn assert_matches_legacy(items: &[(u32, f32)], limit: usize) {
        let expected = legacy(items, limit, |&(_, k)| k);
        let mut actual = items.to_vec();
        retain_top_by_desc_key(&mut actual, limit, |&(_, k)| k);
        let bits = |v: &[(u32, f32)]| {
            v.iter()
                .map(|&(id, k)| (id, k.to_bits()))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            bits(&actual),
            bits(&expected),
            "limit {limit}, input {items:?}"
        );
    }

    fn assert_all_limits(items: &[(u32, f32)]) {
        let n = items.len();
        for limit in [0, 1, n.saturating_sub(1), n, n + 1, usize::MAX] {
            assert_matches_legacy(items, limit);
        }
    }

    #[test]
    fn empty_input_matches_legacy() {
        assert_all_limits(&[]);
    }

    #[test]
    fn mixed_keys_match_legacy_at_every_limit() {
        let items = items_from_keys(&[0.25, 3.0, -1.5, 3.0, 0.25, 7.0, -0.0, 0.0]);
        for limit in 0..=items.len() + 1 {
            assert_matches_legacy(&items, limit);
        }
        assert_matches_legacy(&items, usize::MAX);
    }

    #[test]
    fn all_equal_keys_keep_input_order() {
        assert_all_limits(&items_from_keys(&[2.0; 17]));
    }

    #[test]
    fn heavy_repeats_with_ties_at_the_cutoff() {
        let pool = [1.0, 2.0, 3.0];
        let mut rng = XorShift64::new(11);
        for _ in 0..40 {
            let keys: Vec<f32> = (0..30).map(|_| pool[rng.below(pool.len())]).collect();
            let items = items_from_keys(&keys);
            for limit in 0..=31 {
                assert_matches_legacy(&items, limit);
            }
        }
    }

    #[test]
    fn signed_zeros_rank_by_total_order() {
        let items = items_from_keys(&[0.0, -0.0, 0.0, -0.0, 1.0, -0.0, 0.0]);
        assert_all_limits(&items);
    }

    #[test]
    fn nan_payloads_and_infinities_match_legacy() {
        let items = items_from_keys(&[
            NAN_A,
            1.0,
            NAN_B,
            f32::INFINITY,
            NAN_A,
            f32::NEG_INFINITY,
            NAN_B,
            1.0,
            f32::INFINITY,
        ]);
        assert_all_limits(&items);
    }

    #[test]
    fn already_descending_and_ascending_inputs_match_legacy() {
        let desc: Vec<f32> = (0..25).rev().map(|i| i as f32).collect();
        let asc: Vec<f32> = (0..25).map(|i| i as f32).collect();
        assert_all_limits(&items_from_keys(&desc));
        assert_all_limits(&items_from_keys(&asc));
    }

    #[test]
    fn descending_with_ties_at_cutoff_matches_legacy() {
        // Already best-first, so the sorted fast path runs; ties straddle every cutoff.
        let items = items_from_keys(&[5.0, 5.0, 4.0, 4.0, 4.0, 3.0, 3.0, 2.0, 2.0, 2.0, 1.0, 1.0]);
        for limit in 0..=items.len() + 1 {
            assert_matches_legacy(&items, limit);
        }
        assert_matches_legacy(&items, usize::MAX);
    }

    #[test]
    fn sorted_except_last_element_matches_legacy() {
        // Descending except the final element, which outranks the rest: must not take the fast path.
        let mut keys: Vec<f32> = (1..=12).rev().map(|i| i as f32).collect();
        keys.push(12.5);
        let items = items_from_keys(&keys);
        for limit in 0..=items.len() + 1 {
            assert_matches_legacy(&items, limit);
        }
        assert_matches_legacy(&items, usize::MAX);

        let tied = items_from_keys(&[5.0, 4.0, 4.0, 3.0, 2.0, 1.0, 4.0]);
        for limit in 0..=tied.len() + 1 {
            assert_matches_legacy(&tied, limit);
        }
    }

    #[test]
    fn full_sort_path_boundary_matches_legacy() {
        // n = 10 unsorted with ties: limits 5 and 6 hit n <= 2 * limit (full sort),
        // limits 1 to 4 hit n > 2 * limit (select). Every limit is checked.
        let items = items_from_keys(&[0.5, 3.0, 3.0, -1.0, 2.0, 0.5, 7.0, 3.0, -0.0, 2.0]);
        for limit in 0..=items.len() + 1 {
            assert_matches_legacy(&items, limit);
        }
    }

    #[test]
    fn seeded_random_cases_match_legacy() {
        let specials = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            NAN_A,
            NAN_B,
            f32::INFINITY,
            f32::NEG_INFINITY,
            2.0,
        ];
        for seed in 1..=300u64 {
            let mut rng = XorShift64::new(seed);
            let n = rng.below(200);
            let mode = rng.below(3);
            let keys: Vec<f32> = (0..n)
                .map(|_| match mode {
                    0 => f32::from_bits(rng.next_u64() as u32),
                    1 => specials[rng.below(specials.len())],
                    _ => [1.0, 2.0, 3.0][rng.below(3)],
                })
                .collect();
            let items = items_from_keys(&keys);
            let limit = match rng.below(7) {
                0 => 0,
                1 => 1,
                2 => n / 2,
                3 => n.saturating_sub(1),
                4 => n,
                5 => n + 1,
                _ => usize::MAX,
            };
            assert_matches_legacy(&items, limit);
        }
    }
}
