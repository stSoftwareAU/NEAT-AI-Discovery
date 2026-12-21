## Summary

**Before:** since #2611, Discovery's squash maths comes from NEAT-AI-core
(`neat_compact_f32::squash::apply_squash`). Up to core `v0.46.15`, two of its arms turned a
non-finite pre-activation into an ordinary finite value. `SOFTSIGN(+inf)`, `SOFTSIGN(-inf)` and
`SOFTSIGN(NaN)` all gave `-0.98999995`, so `+inf` came out with the wrong sign, and `SQUARE(NaN)`
gave `1e6`. `src/analysis/activation/simulation.rs::has_sufficient_output_variance` drops bad
samples with `output.is_finite()`, so it counted these values as real outputs.

**After:** NEAT-AI-core#1045 fixed both arms in core: an infinite pre-activation saturates at the
arm's own bound with the input's sign, and NaN stays NaN. Discovery already pinned `v0.47.1`,
which contains that fix (`v0.47.1` is 5 commits ahead of and 0 behind #1045's merge commit `6ff03a5`,
checked with the GitHub compare API), so this PR did not need to bump the pin. CI's "Sync canonical
scripts and checked family dependencies" job then moved the pin to `v0.47.2` on this branch.
`v0.47.2` is 7 commits ahead of and 0 behind `6ff03a5`, and it changes no squash code since
`v0.47.1` (its 2 extra commits touch docs, scripts and lockfiles only). This PR adds Discovery tests that
pin the behaviour through Discovery's own call paths. No local formula is re-added and no
production code changes.

What the tests pin:

- `src/activations.rs::apply_scalar_squash` and `src/activations.rs::target_simulation_fn` give
  `SOFTSIGN(+inf) = +bound`, `SOFTSIGN(-inf) = -bound` (the same values as `±f32::MAX`),
  `SQUARE(±inf) = 1e6`, and NaN for `SOFTSIGN(NaN)` and `SQUARE(NaN)`.
- `has_sufficient_output_variance` drops a SOFTSIGN or SQUARE sample whose pre-activation is NaN.
  It keeps a sample whose pre-activation is `+inf` or `-inf`, at the bound of its sign. A saturated
  SOFTSIGN neuron is therefore no longer reported as varied because one sample overflowed to
  `+inf`.

Closes #2618.

## Evidence

Backend library change with no UI. New file
`tests/activation/issue_2618_non_finite_softsign_square.rs`, five tests. No expected value comes
from the squash under test. The SOFTSIGN bound is derived as the largest f32 whose f64 value is
below the JS `0.99` activation range. The SQUARE ceiling is the documented `1e6` clamp (#2151).

Red first: with `neat-compact-f32` pinned locally to `v0.46.15` (the core release just before
#1045), 4 of the 5 tests failed:

| Test | Result at `v0.46.15` |
| --- | --- |
| `softsign_saturates_an_infinite_pre_activation_by_its_sign` | `SOFTSIGN(+inf)` was `-0.98999995` |
| `softsign_and_square_keep_a_nan_pre_activation_as_nan` | `SOFTSIGN(NaN)` was `-0.98999995`, and with only SQUARE in the loop, `SQUARE(NaN)` was `1000000` |
| `overflowing_sample_does_not_make_a_saturated_softsign_neuron_look_varied` | the `+inf` sample made the neuron look varied |
| `nan_pre_activation_sample_is_dropped_and_infinite_ones_are_kept` | NaN samples were counted, for SOFTSIGN and, with only SQUARE in the loop, for SQUARE too |
| `square_saturates_an_infinite_pre_activation_at_its_ceiling` | passed: `SQUARE(±inf) = 1e6` was already right, kept as a guard |

All 5 pass at `v0.47.1` and at `v0.47.2`. The pin was restored after the red run.

Mutation check of the Discovery side, on `v0.47.1`. Each mutation of
`has_sufficient_output_variance` was applied alone and then reverted:

| Mutation | Test that went red |
| --- | --- |
| Also drop samples whose pre-activation is non-finite | `nan_pre_activation_sample_is_dropped_and_infinite_ones_are_kept` (the `±inf` samples must be kept) |
| Stop dropping non-finite outputs | `nan_pre_activation_sample_is_dropped_and_infinite_ones_are_kept` (NaN samples must not be counted) |

The `-inf` halves of `softsign_saturates_an_infinite_pre_activation_by_its_sign` and
`overflowing_sample_does_not_make_a_saturated_softsign_neuron_look_varied` passed at `v0.46.15`
too, because the old wrong value `-0.98999995` happens to be right for `-inf`. They guard the sign.

## Test Plan

- Added `tests/activation/issue_2618_non_finite_softsign_square.rs`, registered in
  `tests/activation/main.rs`:
  - `softsign_saturates_an_infinite_pre_activation_by_its_sign`
  - `softsign_and_square_keep_a_nan_pre_activation_as_nan`
  - `square_saturates_an_infinite_pre_activation_at_its_ceiling`
  - `overflowing_sample_does_not_make_a_saturated_softsign_neuron_look_varied`
  - `nan_pre_activation_sample_is_dropped_and_infinite_ones_are_kept`
- Version bumped 0.74.385 → 0.74.386, with `fuzz/Cargo.lock` synced.
- `cargo +1.99.0 fmt --all -- --check`, `clippy --all-targets --all-features -- -D warnings` and
  `check --all-targets --all-features`: clean.
- `cargo +1.99.0 test --lib --all-features`: 1896 passed. Every test target was then run alone with
  `--all-features` (the disk here could not hold all test binaries at once): 327 of 329 targets
  passed, including `--test activation` with 134 passed, also on `v0.47.2`. The other two,
  `issue_2055_runlib_cargo_home_path` and `issue_2072_canonical_runlib`, fail here with
  `rm: command not found` from this sandbox's `rm` wrapper inside the tests' stubbed `PATH`. This PR
  changes no shell script.
- `RUSTDOCFLAGS="-D warnings" cargo +1.99.0 doc --no-deps` and `build --release --lib`: clean.
- `./quality.sh` stops at `cargo deny check` in this environment because `cargo-deny` is not
  installed. Untouched Develop stops at the same step. The steps before it passed, and the cargo
  steps after it were run by hand as listed above. CI runs `cargo deny`.
