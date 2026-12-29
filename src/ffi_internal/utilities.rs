//! Rust-native counterparts of the utility entry points in
//! `src/ffi/utilities.rs`: `merge_discovery_parquet`,
//! `read_discovery_records_ffi` and `export_visualisation_snapshot` call into
//! the `*_internal` functions here rather than inlining the logic, so the
//! Parquet and visualisation paths are reachable from Rust integration tests
//! without crossing the C boundary.
//!
//! **Contract** — JSON in, JSON out; the `*_typed` functions hold the logic and
//! take and return the same types without the JSON. A caller-input failure (unparsable JSON,
//! a missing or corrupt Parquet file, an unwritable output path) is returned
//! as a `success: false` payload carrying `error` and `error_kind`, never as a
//! Rust `Err` handed back to the caller; `Err` is reserved for a failure to
//! serialise the response itself. The C-boundary concerns —
//! null/invalid-UTF-8 pointer rejection, `catch_unwind` panic containment and
//! `CString` conversion — stay one layer up in `src/ffi/`.

use anyhow::Result;

use crate::ffi_types::*;
use crate::{export, parquet_format};

/// Merges multiple discovery Parquet recordings into one.
///
/// Takes JSON input and returns JSON output for easy integration with TypeScript/DenoJS.
/// From Rust, [`merge_discovery_parquet_typed`] takes the same request without JSON.
pub fn merge_discovery_parquet_internal(input_json: &str) -> Result<String> {
    let output = match super::parse_request(input_json) {
        Ok(input) => merge_discovery_parquet_typed(input),
        Err(error) => MergeParquetOutput::failure(&error.into()),
    };
    Ok(serde_json::to_string(&output)?)
}

/// Merges recordings for a caller in Rust, with no JSON on the way in or out
/// (stSoftwareAU/NEAT-AI#4471).
///
/// A failure is an answer with `success: false`, exactly as over FFI.
#[must_use]
pub fn merge_discovery_parquet_typed(input: MergeParquetInput) -> MergeParquetOutput {
    if input.input_files.is_empty() {
        let error = DiscoveryError::InvalidInput {
            detail: "No discovery parquet files provided for merge".to_string(),
        };
        return MergeParquetOutput::failure(&error.into());
    }

    match parquet_format::merge_parquet_files(&input.output_file, &input.input_files) {
        Ok(()) => {
            let (error_kind, retryable) = no_error_fields();
            MergeParquetOutput {
                success: true,
                output_file: Some(input.output_file),
                error: None,
                error_kind,
                retryable,
            }
        }
        Err(error) => MergeParquetOutput::failure(&error),
    }
}

/// Export a visualisation snapshot to JSON for debugging with NEAT-AI-Explore.
///
/// This is an optional debug tool that reads a Parquet recording and creature,
/// then writes a comprehensive JSON snapshot with recorded data, impacts, and
/// reconstruction checks.
pub fn export_visualisation_snapshot_internal(input_json: &str) -> Result<String> {
    let input: ExportVisualisationSnapshotInput = match serde_json::from_str(input_json) {
        Ok(value) => value,
        Err(e) => {
            let typed = DiscoveryError::InvalidInput {
                detail: format!("Failed to parse input JSON: {e}"),
            };
            let kind = typed.error_kind();
            let output = ExportVisualisationSnapshotOutput {
                success: false,
                out_file: None,
                stats: None,
                error: Some(typed.to_string()),
                error_kind: Some(kind),
                retryable: Some(kind.is_retryable()),
            };
            return Ok(serde_json::to_string(&output)?);
        }
    };

    // Issue #1188: Reject corrupt creatures carrying recurrent or
    // self-looping synapses before the snapshot exporter walks the
    // topology. The exporter computes impacts and reconstruction checks
    // that assume a forward-only ordering — a back-edge would silently
    // skew the snapshot output.
    // Issue #1867: the same gate bounds the creature's input-neuron count,
    // which sizes per-input allocations downstream.
    if let Err(typed) = validate_creature(&input.creature) {
        let kind = typed.error_kind();
        let output = ExportVisualisationSnapshotOutput {
            success: false,
            out_file: None,
            stats: None,
            error: Some(typed.to_string()),
            error_kind: Some(kind),
            retryable: Some(kind.is_retryable()),
        };
        return Ok(serde_json::to_string(&output)?);
    }

    let options = export::ExportOptions {
        include_per_synapse_series: input.include_per_synapse_series,
        include_reconstruction_checks: input.include_reconstruction_checks,
        max_obs: input.max_obs,
        top_k_worst_samples: input.top_k_worst_samples.unwrap_or(20),
    };

    match export::export_visualisation_snapshot(
        &input.parquet_file,
        &input.creature,
        &input.out_file,
        &options,
    ) {
        Ok(stats) => {
            let (error_kind, retryable) = no_error_fields();
            let output = ExportVisualisationSnapshotOutput {
                success: true,
                out_file: Some(input.out_file),
                stats: Some(ExportVisualisationStats {
                    obs_count: stats.obs_count,
                    neuron_count: stats.neuron_count,
                    synapse_count: stats.synapse_count,
                    output_count: stats.output_count,
                }),
                error: None,
                error_kind,
                retryable,
            };
            Ok(serde_json::to_string(&output)?)
        }
        Err(e) => {
            let (err_msg, error_kind, retryable) = error_fields_from_anyhow(&e);
            let output = ExportVisualisationSnapshotOutput {
                success: false,
                out_file: None,
                stats: None,
                error: Some(err_msg),
                error_kind,
                retryable,
            };
            Ok(serde_json::to_string(&output)?)
        }
    }
}

/// Read discovery records from Parquet file for a specific neuron
///
/// Takes JSON input and returns JSON output for easy integration with TypeScript/DenoJS.
/// From Rust, [`read_discovery_records_typed`] takes the same request without JSON.
pub fn read_discovery_records(input_json: &str) -> Result<String> {
    let output = match super::parse_request(input_json) {
        Ok(input) => read_discovery_records_typed(&input),
        Err(error) => ReadDiscoveryOutput::failure(&error.into()),
    };
    Ok(serde_json::to_string(&output)?)
}

/// Reads one neuron's records for a caller in Rust, with no JSON on the way in
/// or out (stSoftwareAU/NEAT-AI#4471).
///
/// A failure is an answer with `success: false`, exactly as over FFI.
#[must_use]
pub fn read_discovery_records_typed(input: &ReadDiscoveryInput) -> ReadDiscoveryOutput {
    let records = input.admit().map_err(anyhow::Error::from).and_then(|()| {
        parquet_format::read_records_from_parquet(&input.parquet_file, &input.neuron_uuid)
    });
    match records {
        Ok(records) => {
            let (error_kind, retryable) = no_error_fields();
            ReadDiscoveryOutput {
                success: true,
                records: Some(
                    records
                        .into_iter()
                        .map(|r| DiscoverRecordJson {
                            obs_index: r.obs_index,
                            neuron_uuid: r.neuron_uuid,
                            value: r.value,
                            activation: r.activation,
                            errors: r.errors,
                        })
                        .collect(),
                ),
                error: None,
                error_kind,
                retryable,
            }
        }
        Err(error) => ReadDiscoveryOutput::failure(&error),
    }
}
