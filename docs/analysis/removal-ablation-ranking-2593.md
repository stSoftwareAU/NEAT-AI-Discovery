# Removal ablation ranking — Issue #2593 study (#2596)

> **Point-in-time study, as at 2026-12-11.**

**Date**: 2026-12-11
**Commit**: ff6c004 (base `Develop` at the start of the removal-scoring work)

This is the point-in-time study behind the removal-scoring sub-issues
(#2596 → #2597 → #2599). It measures, on the deterministic #2595 fixtures,
how three rankings compare with the actual ablation loss:

1. **vote** — the `src/shaders/harmful.wgsl` sign vote fraction
   `(harmful_count − helpful_count) / total_count`, which is what
   `process_harmful_batch_from_prepared` emitted at the time of the study.
   **Removed by #2598** — the shader, its pipelines, the queue request, the
   stats structs and the test-only mirror are deleted; this column is a
   historical record only.
2. **scorer** — `compute_synapse_improvement_and_count` called with the
   synapse weight negated (the loss-aware removal prediction #2597 moves the
   harmful path to);
3. **ablation** — the forward-pass reference from
   `tests/removal_fixtures/mod.rs`: the real f64 loss change of removing the
   synapse on the same inputs and targets (the "unchanged basis").

The fixtures are pinned by `tests/removal/issue_2595_fixture_ablation.rs`,
the three-way comparison by `tests/removal/issue_2596_removal_ranking_study.rs`
(the disagreement table below is asserted to equal the computed
disagreements, so it cannot go stale), and the bench by
`benches/removal_scoring.rs`.

## 1. Three-way comparison table

A positive number means the rule predicts removing the synapse lowers loss
(and so would emit a removal candidate); a non-positive number means it does
not. "Emits" is `> 0`.

| Fixture | synapse | vote fraction | scorer gain | ablation delta | vote | scorer | ablation |
|---|---|---|---|---|---|---|---|
| harmful_small_weight | input-0→output-0 | 0.000 | 0.00990 | +0.01 | ✗ | ✓ | ✓ |
| harmful_non_small_weight | input-0→output-0 | −1.000 | 0.800 | +4.00 | ✗ | ✓ | ✓ |
| helpful | input-0→output-0 | +1.000 | −3.000 | −7.50 | ✓ (bogus) | ✗ | ✗ |
| harmful_and_useful | hidden-H→output-0 | −1.000 | 0.846 | +2.75 | ✗ | ✓ | ✓ |
| harmful_and_useful | hidden-U→output-0 | +0.500 | −0.923 | −3.00 | ✓ (bogus) | ✗ | ✗ |
| harmful_and_useful | input-2→output-0 | +1.000 | −1.231 | −4.00 | ✓ (bogus) | ✗ | ✗ |
| overshoot | input-0→output-0 | −99/101 | 0.842 | +85/101 | ✗ | ✓ | ✓ |
| magnitude | input-0→output-0 | +95/99 | −124.4 | −182.91/99 | ✓ (bogus) | ✗ | ✗ |
| saturating_tanh | input-0→output-0 | 0.000 | 0.430 | +0.580 | ✗ | ✓ | ✓ |
| near_zero | input-0→output-0 | −1.000 | 0.000 | +1.01e-10 | ✗ | ✗ | ✓ |

**How many fixtures each ranking gets right** (agreement with the ablation
reference on the emitted set and order, asserted as literals by the
characterisation test):

- **vote: 0 / 10** — the sign vote misclassifies every fixture: it misses
  the five harmful synapses (it reads `same sign = harmful` under the
  shader's `actual − target` convention, while the records carry the
  `target − output` residual, see §2) and emits bogus removals for the four
  helpful-direction candidates (helpful, hidden-U, input-2, magnitude).
- **scorer: 9 / 10** — the negated-weight scorer agrees with the ablation
  reference everywhere except the near-zero fixture, where the ~1e-10
  ablation delta is below f32 record precision: the scorer reads f32 records
  and returns a zero gain while the f64 ablation reference sees a positive
  delta. That is a measured precision limit, not a sign error — the gain
  floor keeps such candidates out either way (§4).

## 2. Residual sign assumptions, recorded per path

| Path | Convention assumed | Consistent with records (`target − output`)? |
|---|---|---|
| `src/shaders/harmful.wgsl` | harmful when `sign(act × w) == sign(avg_error)` | ❌ assumes `actual − target`; under the recorded `target − output` residual it flags the helpful direction |
| `src/analysis/detection/opposing_synapse.rs` | positive `weight × activation`–error correlation = opposition | ❌ same inversion: flags helpful-direction synapses, misses harmful ones |
| `src/shaders/helpful.wgsl` (`required_sign`) | `required_sign = −sign(avg_error) × sign(activation)` — a weight is positive/helpful when `sign(w × act) == −sign(avg_error)` | ✅ consistent with `target − output` |
| `src/analysis/synapse/scoring/improvement.rs` | `new_error = baseline_error − contribution` | ✅ consistent with `target − output` (a contribution reduces the residual) |
| `src/analysis/synapse/structural_patterns.rs` (`adjusted_error`) | `adjusted_error = target.avg_error + b_syn.weight × h_act` | ✅ consistent: removing the existing contribution adds `w × act` back to the error |

The two GPU sign-vote paths read the residual with the opposite sign from
the recorded `target − output` contract. Recorded only — #2597 and #2599 act
on it.

## 3. Pinned opposing-synapse output

`detect_opposing_synapses` output per fixture. The rows were recorded under
the **old correlation rule** and **updated by #2599** to the shared-scorer
rule; both are shown because the old row is the bug #2599 fixes:

| Fixture | old rule (#2596 pin) | new rule (#2599 pin) |
|---|---|---|
| helpful | 1 bogus **remove** candidate (correlation 1.0, gain 0.075) | 0 — the scorer predicts no positive gain for either edit |
| harmful_small_weight | 0 | 1 **remove** candidate, gain 1/101 |
| harmful_non_small_weight | 0 | 1 **remove** candidate, gain 0.8 |
| harmful_and_useful_hidden_neurons | 0 | 0 (below the 20-sample screen) |
| overshoot | 0 | 1 **remove** candidate, gain 85/101 |
| magnitude | 0 | 0 — neither edit lowers loss |
| saturating_tanh | 0 | 1 **remove** candidate, gain ≈ 0.430 |
| near_zero | 0 | 0 (below the dormancy contribution screen) |

These rows are asserted by the pinning test; a change to the detector or a
fixture fails it until the rows (and this table) are updated deliberately.

## 4. Bench — scorer cost per existing synapse

`benches/removal_scoring.rs`, measured 2026-12-11 on an Apple Silicon host
(macOS 27, Darwin `arm64`), release build. Point estimates of the mean:

| Samples | value domain (IDENTITY target) | TANH activation domain |
|---|---|---|
| 100 | 237 ns | 4.31 µs |
| 1 000 | 2.89 µs | 36.2 µs |
| 10 000 | 23.9 µs | 355 µs |
| 100 000 | 377 µs | 4.41 ms |

The activation-domain path costs ~10–15× the value-domain path (a `tanh`
evaluation per sample per weight). The retired sign-vote mirror was the same
order of complexity as the value-domain row, so replacing the vote with the
scorer did not change the asymptotic per-synapse cost; #2598 then removed
the GPU plumbing entirely.
HEAD

## 4b. Confirmed-win report (Issue #2602, as at 2026-12-12)

Measured over the ten #2595 fixture edges (commit `HEAD` of the #2600–#2602
work, fixture set = the eight synapse fixtures):

| Metric | Count |
|---|---|
| removals considered | 10 |
| emitted by the harmful path | 5 |
| emitted removals the ablation reference confirms | 5 |
| error-improving wins | 5 (every emitted removal's whole gain is the measured loss reduction) |
| complexity-only wins | 0 (no saving-only removal exists on the synapse fixtures) |
| opposing-detector removal confirmations | 4 |
| scored samples | 306 |
| confirmed wins per scored sample | 5 / 306 ≈ 0.0163 |

The counts are asserted by `tests/removal/issue_2602_report.rs`; wall-clock is
the #2596 bench, not asserted here. No production success rate has been
measured for this category yet.
origin/Develop

## 5. Notes

- **Typed aggregation (MAXIMUM/MINIMUM/IF) is not covered**: no committed
  per-sample fixture replays it from recorded values; recorded as
  unsupported here and in the fixture module.
- The ablation reference evaluates in f64; every production path that reads
  records is f32. The near-zero row is the only fixture where that gap
  changes a decision, and it lands on the "emit nothing" side.
