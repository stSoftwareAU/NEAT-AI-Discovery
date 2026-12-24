## Summary

Every new neuron a detector proposes now has a synapse in and a synapse out, so applying the candidate can change the output. Closes #2640. Closes #2642.

## Spec

### Intent and Rationale

- Bounded range proposed a gate that fed nothing. Input sensitivity proposed a dampening neuron, and bimodal detection a split neuron, with no synapses at all. Each still carried a positive gain and took a place from a candidate that works.
- Since #2635 the first two see the real inputs, so they came first in ordinary runs and failed two tests that need a GPU.

### Essential Design Decisions

- Bounded range and sentinel gating share `gate_operations`: source to gate, then gate to each neuron the source feeds, at the source's own weight. The source's own synapses stay, as they already did for sentinel gating.
- When the sentinel sits above the useful range, the bounded range gate reads the source inverted. A RELU gate would otherwise pass the sentinel and block the useful values.
- The dampening neuron goes in series: input to dampening at the existing weight, dampening to the steep neuron at 0.3, and the direct synapse removed.
- The bimodal split neuron reads the original's incoming synapses (at most the 15 strongest) and feeds each of its targets at half weight.
- A source or neuron with nothing to connect gives no candidate.

### Undiscoverable Facts

- With no `insertBeforeNeuronUuid` the controller places a new hidden neuron just before the first output, and a forward-only creature then refuses its synapse into an earlier hidden neuron. Both gates now name the earliest neuron they feed.
- A two-valued input, such as 0 or 1, looked like a sentinel plus one useful value. A gate centred on that value outputs zero for every sample, so the detector now needs the useful values to spread over more than 0.02.

## Evidence

Backend change, no UI. `epistatic_pair_candidate_has_expected_structure` and `coordinated_structural_mercury_noisy_digital_trusted_returns_remove_remove_add` fail on Develop on a machine with a GPU and pass here, on a software GPU. CI has no GPU and skips them.

## Test Plan

- Added `issue_2640_new_neuron_wiring_tests.rs` in `src/analysis/module_dispatch_specs/`. It applies each candidate the way a forward-only creature does, for every converter that can add a neuron and for every dispatched detector, and fails on a new neuron without an accepted synapse in and out.
- Added `tests/detection/issue_2640_new_neuron_wiring.rs`, which checks the exact operations.
- Tests whose fixtures left the source unconnected now connect it.
