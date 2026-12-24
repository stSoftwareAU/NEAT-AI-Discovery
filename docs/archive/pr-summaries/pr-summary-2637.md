## Summary

Sentinel gating and observation range now judge an input by the outputs' errors at the same observations, so they can propose candidates on recorded data. Closes #2637.

## Spec

### Intent and Rationale

- Both compared the input's own error variance at the sentinel with the rest. The recorder writes no errors for inputs, so both sides were 0 and the test never passed.
- The issue allows either the outputs' errors or those of the neurons the input feeds. This uses the outputs: they are few, and the creature is scored on them.

### Essential Design Decisions

- Samples are matched on `obs_index`. One counts only when every output that has recorded errors has one for that observation, and the 20-sample minimum counts matched samples.
- Variance is computed per output and then summed. Averaging the errors first would let opposite errors on two outputs cancel.
- The specs for sentinel gating and observation utilisation load the outputs' records as well as the inputs'. Without that the fix would never reach a real run.
- The STEP gate for a sentinel above the useful range was inverted: on at the sentinel and off for real data. This change makes that case reachable, so it is corrected here. The gate reads the source at weight -1, and the outgoing weights stay as they are because a STEP gate gives 0 or 1.

- A two-valued input, such as on/off, is rejected: its useful range is one value, so rounding noise in the two variances could decide. `coordinated_structural_mercury_noisy_digital_trusted_returns_remove_remove_add` caught this on a GPU machine. Bounded range already skips such inputs (Issue #2640).

### Undiscoverable Facts

- The accept rule is still "lower variance", with no margin for chance, so on recorded data it can accept a cluster whose output error variance is only slightly lower.

## Evidence

Backend change, no UI. Against the old detectors and specs, the test that records through `record_discovery_data` gets no candidate from either detector.

## Test Plan

- Added `tests/issue_2637_sentinel_output_errors.rs`. The first test records through the real `record_discovery_data`, checks that the input's `errors` are empty, and gets a candidate from each detector. The others cover matching on `obs_index`, unmatched samples, several outputs, missing errors, a two-valued input, and the gate on both sides of the useful range.
- Added `observation_utilisation_spec_threads_deadline_to_conversion`: the spec emits a candidate when only the output carries errors.
- Fixtures that put errors on an input, which the recorder never does, now put them on the output. No assertion was removed.
