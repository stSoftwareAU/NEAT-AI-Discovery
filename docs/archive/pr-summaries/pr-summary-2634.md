## Summary

Two analyses of the same data with the same `randomSeed` now return the same candidates, whatever the thread count. Closes #2634.

## Spec

### Intent and Rationale

- The module ranking replayed from its seed, but the candidates under it did not, so a sampled run could not be reproduced.
- Three things varied: the order hash maps were walked in, the thread that reached a cycle of neurons first, and the moment parallel targets shared what they had learned.

### Essential Design Decisions

- Detectors sum in record order and break ties by neuron. `TargetMap` keeps the order its records came in, so grouping by target no longer loses it.
- `compute_impact_with_cache` runs as one sequential pass. Inside a cycle a neuron's impact depends on where the walk entered, so a parallel fill had no single answer.
- Focus targets run in waves of `TARGETS_PER_WAVE` (16). Each target works from its own copy of the learned weights, and its searches are replayed in focus order after the wave. The saturation early exit is also decided between waves.
- A target whose own candidates are saturated still stops itself early.
- The wave size is a constant, not the thread count. Otherwise the candidates would change with the machine.

### Undiscoverable Facts

- A run whose deadline expires part way still stops at a point that depends on timing. That is what a deadline does, so it is unchanged.
- The old saturation check used `try_lock` on the shared candidates and read a failed lock as "nothing found", so a productive pass could be cut short. Deciding between waves removes this.

## Evidence

Backend change, no UI. All seven new tests fail on Develop and pass here.

The single impact pass is also faster than the parallel one (`impact_cache_contention`, 4 cores): wide 387 to 112 µs, deep 355 to 93 µs, mesh 2.05 to 0.78 ms.

## Test Plan

- Added `tests/issue_2634_repeatable_candidates.rs`. Four GPU tests repeat whole analyses on 1 and 4 threads: under a limit, with every candidate returned, with a deadline and neuron analysis, and with more targets than one wave. Three tests without a GPU cover map order, tied clusters and impacts in a cycle.
- `tests/issue_2630_module_ranking.rs` now compares candidates in exact order, which it could not do before.
- Added a unit test that `TargetMap` keeps record order.
- `test_dominant_inputs_identified` split its samples evenly, which puts the hard error exactly on the detector's threshold. It passed only on lucky rounding, so its hard region is now 40 of 100 samples.
