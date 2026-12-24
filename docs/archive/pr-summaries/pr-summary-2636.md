## Summary

A fan-in candidate now removes the error it predicts. Closes #2636.

## Spec

### Intent and Rationale

- The detector fitted a line to the target's error and predicted that line's gain. It returned a TANH neuron with a fixed output weight of 0.1, which applied about a tenth of the correction.
- The gain ranks candidates against every other module's, so an overstated one costs a verification that something better could have used.

### Essential Design Decisions

- Regression still picks the direction of the input weights and screens pairs as before. `fit_tanh` then fits the neuron that is returned: it tries four spreads, gives each its least-squares output weight and keeps the best.
- The predicted gain is the squared error that this neuron removes, under the same 1.05 ratio, target impact and 0.01 scale as before.
- `fit_tanh` was the inner loop of the evidence-fusion fit. Both now call one copy.
- The spreads matter for large errors. A TANH that follows the line at its own size saturates once errors pass 1.

### Undiscoverable Facts

- The candidate has no bias, so it can remove slightly less than a fit with one when the error's mean is far from zero. The prediction accounts for that.
- `tests/issue_2614_support/fan_in_pre_change.rs` is a reference copy for the selection change of #2614. It calls the same `fit_tanh`, so it still checks selection alone.

## Evidence

Backend change, no UI. On Develop the new test predicts five times what the operations deliver.

`cargo bench --bench issue_2631_evidence_fusion`, share of fresh squared error the control's candidate removes:

| Scenario | Before | After |
|------|------|------|
| Rare certainty | 15.7% | 85.5% |
| Even evidence | 17.3% | 95.1% |
| Plain weighted sum | 17.4% | 98.5% |
| Repeated source | 12.3% | 62.8% |

Detection time (`issue_2614_enclosing`, 8 to 10,000 inputs) shows no clear change: repeats of the same code on this machine differ more than the two versions do.

## Test Plan

- Added `tests/recommendation/issue_2636_fan_in_predicted_gain.rs`. It runs the returned operations, for output and hidden targets with errors of 0.05, 1 and 20. The error they remove must match the predicted gain within 0.1%, and must be over 95% of the error present.
