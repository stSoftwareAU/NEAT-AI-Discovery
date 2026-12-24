## Summary

A production creature gives only its `input` count: `neurons` lists no input neurons. Every detector that filtered `creature.neurons` for type `input` therefore scanned an empty list and never emitted a candidate for an input. They now take their inputs from one shared list built from the count, and the record cache loads those inputs' records. Closes #2635.

## Spec

### Intent and Rationale

- The FFI contract (`docs/FFI_API.md`, Observation Width) makes `creature.input` authoritative, so the list of inputs belongs on `CreatureJson` rather than in each detector.
- `skip_connection.rs` already had a private copy of this from Issue #2523. It now uses the shared one.

### Essential Design Decisions

- `CreatureJson::input_uuids()` returns unlisted inputs first, in index order, then listed ones, so a creature that lists `input-0` still has it once.
- `RecordCache` adds unlisted inputs only for callers that ask for inputs (`load_records_for_all_neurons`, or neuron types that include `input`), and leaves out an input with no recorded samples.
- Production creatures can have thousands of inputs. Fan-in and multi-hop therefore check the deadline once per input, build activation maps only for the inputs they keep, and correlated error and hard sample cluster connect at most `MAX_NEW_NEURON_INPUTS` (15) inputs to one new neuron.

### Undiscoverable Facts

- Sentinel gating and observation range also compare the spread of the input record's own errors, which the recorder never writes. They now examine the right inputs but still emit nothing on recorded data. That is a separate, older fault with its own issue: #2637.

## Evidence

Backend change, no UI. With `unlisted_input_uuids()` forced to return nothing, all 15 tests in `tests/issue_2635_unlisted_inputs.rs` fail. With the fix they pass.

## Test Plan

- Added `tests/issue_2635_unlisted_inputs.rs`: one test per detector on a creature that lists no input neurons, with records loaded through `RecordCache`, plus the cache itself, the shared list, the 15-input cap and the first-input fallbacks.
- Added `src/analysis/recommendation/input_scan_deadline_tests.rs`: fan-in and multi-hop stop part-way through one target.
- Edited two fixtures (`input_sensitivity.rs`, `structural_specs_issue_2489_tests.rs`) that declare `input: 1` but named that input `input` or `in`; it is now `input-0`, as the contract names it. No assertion was changed.
