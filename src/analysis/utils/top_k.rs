//! Partial top-k selection with stable-sort semantics (Issue #2614).

use std::cmp::Ordering;

/// Return the first `k` items of `items` stably sorted by `cmp`, without
/// sorting the tail.
///
/// Gives exactly the result of `items.sort_by(cmp); items.truncate(k)` for any
/// `cmp` that is a total order: items `cmp` calls equal keep their original
/// relative order, because the selection breaks such ties on original position.
/// Lists no longer than `2 * k` are stably sorted in full and truncated, longer
/// ones are partially selected.
#[must_use]
pub fn select_top_k_by<T, F>(mut items: Vec<T>, k: usize, mut cmp: F) -> Vec<T>
where
    F: FnMut(&T, &T) -> Ordering,
{
    // SIMPLE-ON-PURPOSE: a plain stable sort when the list is at most twice k — benches/issue_2614_partial_selection.rs measured partial selection slower there (n=16, k=15) — upgrade when a bench shows partial selection winning below 2k
    if items.len() <= k.saturating_mul(2) {
        items.sort_by(&mut cmp);
        items.truncate(k);
        return items;
    }
    if k == 0 {
        items.clear();
        return items;
    }
    // Already in order (including all-equal keys): the stable sort would leave the
    // list as it is, so truncating gives the same result. The scan stops at the
    // first out-of-order pair, so unordered input pays almost nothing for it, and
    // ordered or tied input skips the selection that benches/issue_2615_partial_selection.rs
    // measured 2 to 5 times slower than the sort's own sorted-run path (Issue #2615).
    if items.is_sorted_by(|a, b| cmp(a, b) != Ordering::Greater) {
        items.truncate(k);
        return items;
    }
    // Select over positions, not over the items: one `usize` per item is less
    // heap than the scratch a stable sort needs (benches/issue_2614_allocations.rs).
    let mut positions: Vec<usize> = (0..items.len()).collect();
    let mut by_key_then_position =
        |a: &usize, b: &usize| cmp(&items[*a], &items[*b]).then_with(|| a.cmp(b));
    positions.select_nth_unstable_by(k - 1, &mut by_key_then_position);
    positions.truncate(k);
    positions.sort_unstable_by(by_key_then_position);

    // Positions are distinct, so each `take` moves out a kept item exactly once.
    let mut slots: Vec<Option<T>> = items.into_iter().map(Some).collect();
    let mut kept = Vec::with_capacity(k);
    kept.extend(
        positions
            .into_iter()
            .filter_map(|position| slots[position].take()),
    );
    kept
}

#[cfg(test)]
mod tests {
    use super::select_top_k_by;

    #[test]
    fn keeps_earlier_item_among_equal_keys() {
        let items = vec![
            (1, 'a'),
            (0, 'b'),
            (1, 'c'),
            (0, 'd'),
            (2, 'e'),
            (2, 'f'),
            (1, 'g'),
        ];
        let got = select_top_k_by(items, 3, |a, b| a.0.cmp(&b.0));
        assert_eq!(got, vec![(0, 'b'), (0, 'd'), (1, 'a')]);
    }

    #[test]
    fn k_at_least_len_returns_all_stably_sorted() {
        let items = vec![(1, 'a'), (0, 'b'), (1, 'c')];
        let got = select_top_k_by(items, 5, |a, b| a.0.cmp(&b.0));
        assert_eq!(got, vec![(0, 'b'), (1, 'a'), (1, 'c')]);
    }

    #[test]
    fn k_zero_returns_empty() {
        let items = vec![(1, 'a'), (0, 'b')];
        let got = select_top_k_by(items, 0, |a, b| a.0.cmp(&b.0));
        assert!(got.is_empty());
    }

    #[test]
    fn ordered_and_tied_input_above_twice_k_matches_stable_sort() {
        // 9 items with k = 3 is above 2 * k, so these reach the in-order check.
        let ordered: Vec<(usize, usize)> = (0..9).map(|i| (i / 2, i)).collect();
        let tied: Vec<(usize, usize)> = (0..9).map(|i| (7, i)).collect();
        for items in [ordered, tied] {
            let mut expected = items.clone();
            expected.sort_by_key(|a| a.0);
            expected.truncate(3);
            assert_eq!(select_top_k_by(items, 3, |a, b| a.0.cmp(&b.0)), expected);
        }
    }
}
