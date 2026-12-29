//! Rust-native counterpart of the recording entry point in
//! `src/ffi/recording.rs`: `record_discovery` calls into
//! `record_discovery_internal` here rather than inlining the logic, so the
//! recording path is reachable from Rust integration tests without crossing
//! the C boundary.
//!
//! **Contract** — JSON in, JSON out; `record_discovery_typed` holds the logic
//! and takes and returns the same types without the JSON. A caller-input failure (unparsable JSON,
//! a creature rejected by `validate_creature`, an unwritable temp directory)
//! is returned as a `success: false` payload carrying `error` and
//! `error_kind`, never as a Rust `Err` handed back to the caller; `Err` is
//! reserved for a failure to serialise the response itself. The C-boundary
//! concerns — null/invalid-UTF-8 pointer rejection, `catch_unwind` panic
//! containment and `CString` conversion — stay one layer up in `src/ffi/`.

use anyhow::Result;

use crate::ffi_types::*;
use crate::record;

/// Main entry point for recording discovery data
///
/// Takes JSON input and returns JSON output for easy integration with TypeScript/DenoJS
/// Always returns a JSON string, even on error (with success=false)
///
/// This is the internal Rust function. For FFI, use `record_discovery`; from
/// Rust, [`record_discovery_typed`] takes the same request without JSON.
pub fn record_discovery_internal(input_json: &str) -> Result<String> {
    let output = match super::parse_request(input_json) {
        Ok(input) => record_discovery_typed(input),
        Err(error) => RecordDiscoveryOutput::failure(&error.into()),
    };
    Ok(serde_json::to_string(&output)?)
}

/// Records discovery data for a caller in Rust, with no JSON on the way in or
/// out (stSoftwareAU/NEAT-AI#4471).
///
/// The request is held to the same rules as a JSON one. A failure is an answer
/// with `success: false`, exactly as over FFI.
#[must_use]
pub fn record_discovery_typed(mut input: RecordDiscoveryInput) -> RecordDiscoveryOutput {
    // Issue #1184: Reject corrupt creatures carrying recurrent or
    // unresolved synapses before they reach the recording pipeline.
    // Issue #1867: and reject an out-of-range input-neuron count, which
    // would otherwise drive an unbounded allocation inside the pipeline.
    let recorded = input
        .admit()
        .map_err(anyhow::Error::from)
        .and_then(|()| record::record_discovery_data(&input));
    match recorded {
        Ok(result) => {
            let (error_kind, retryable) = no_error_fields();
            RecordDiscoveryOutput {
                success: true,
                schema_version: SCHEMA_VERSION.to_string(),
                temp_dir: Some(result.temp_dir),
                file: Some(result.file),
                error: None,
                error_kind,
                retryable,
            }
        }
        Err(error) => RecordDiscoveryOutput::failure(&error),
    }
}
