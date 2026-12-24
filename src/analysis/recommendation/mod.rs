//! Recommendation modules — candidate recommendation engines.
//!
//! This subdirectory groups modules that proactively recommend mutation
//! candidates based on analysis of recorded discovery data.

pub mod activation_recommendation;
pub mod batch_successful;
pub mod epistatic;
pub mod fan_in;
pub mod gradient_discovery;
pub mod multi_hop;
pub mod output_bias_drift;
pub mod output_competition;
pub mod sample_weighted;

#[cfg(test)]
mod input_scan_deadline_tests;
