## Summary

The module boost and the ensemble weighting now look up history by the module that proposed a candidate, not by the text its comment starts with. Closes #2633.

## Spec

### Intent and Rationale

- History is kept under the dispatch module name. A comment such as `Bimodal neuron h-10: ...` does not start with that name, so the lookup returned the neutral boost of 1.0 and nothing was logged.
- Issue #2630 already recorded each candidate's proposer for its own ranking. That record is now the one lookup for the boost, the ensemble weighting and the ranking.

### Essential Design Decisions

- `CandidateProposers` (`src/analysis/module_weights.rs`) maps a candidate ID, which is a hash of its operations, to the module dispatch ran. No scoring step changes a candidate's operations, so the ID holds from the merge to the final order.
- When two modules propose identical operations, the higher gain names the proposer, because cross-module deduplication keeps that candidate.
- A candidate that no module proposed, such as a cross-detection synthesis, still goes by its comment.
- Comments are unchanged, including the list of names in an ensemble comment, because NEAT-AI parses the prefixes.

### Undiscoverable Facts

- None.

## Evidence

Backend change, no UI. The dispatch test runs the real bimodal module with history. With the lookup put back to the comment, it and the ensemble test fail.

## Test Plan

- Added `src/analysis/module_dispatch_specs/module_boost_issue_2633_tests.rs`: dispatch, merge and boost with history for `bimodal neuron detection`; two agreeing candidates weighed by their proposers; the tie rule for identical operations.
- Existing callers of the two public functions pass an empty `CandidateProposers`. In `module_ranking_tests.rs`, the test of a comment that names no module now checks the shared lookup.
