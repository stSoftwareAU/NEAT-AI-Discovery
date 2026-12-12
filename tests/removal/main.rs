//! Removal-scoring integration tests (Issues #2595, #2596, #2597, #2599).
//!
//! All tests in this binary run without a GPU, except the shader parity test,
//! which skips itself when no GPU is present.

#[path = "../common/mod.rs"]
mod common;

#[path = "../removal_fixtures/mod.rs"]
mod removal_fixtures;

mod issue_2595_fixture_ablation;
mod issue_2596_removal_ranking_study;
mod issue_2597_harmful_scorer;
mod issue_2599_opposing_gate;
mod issue_2602_report;
