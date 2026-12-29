//! Admission of requests that were built in Rust (stSoftwareAU/NEAT-AI#4471).
//!
//! A JSON request is checked while serde reads it: neuron identities, finite
//! numbers, observation widths and the spelling of a squash. A request built in
//! Rust never passes through serde, so the `*_typed` entry points apply the same
//! rules here, before the request reaches any business logic. Every rule and
//! message is the one that serde uses, so the two ways in cannot drift.
//!
//! A request that came from JSON passes this gate unchanged.

use super::{
    AnalyzeParallelInput, CreatureJson, DiscoveryError, NeuronData, RankFocusNeuronsInput,
    ReadDiscoveryInput, RecordDiscoveryInput, TrainingRecord, cost_of_growth_error,
    first_non_finite, neuron_uuid_error, non_finite_neuron_data_detail,
    non_finite_training_vector_detail, normalise_squash, synapse_uuid_error, synapse_weight_error,
    temperature_error, validate_creature, validate_module_outcome_tracker,
};

type Admission = Result<(), DiscoveryError>;

/// Turns the message of a broken rule, if there is one, into the typed error.
fn refuse(detail: Option<String>) -> Admission {
    detail.map_or(Ok(()), |detail| {
        Err(DiscoveryError::InvalidInput { detail })
    })
}

/// Checks a creature and spells its squashes as the analysis expects.
fn admit_creature(creature: &mut CreatureJson) -> Admission {
    for neuron in &mut creature.neurons {
        refuse(neuron_uuid_error(&neuron.uuid))?;
        if let Some(normalised) = normalise_squash(&neuron.squash) {
            neuron.squash = normalised;
        }
    }
    for synapse in &creature.synapses {
        refuse(synapse_uuid_error(&synapse.from_uuid))?;
        refuse(synapse_uuid_error(&synapse.to_uuid))?;
        refuse(synapse_weight_error(synapse.weight))?;
    }
    validate_creature(creature)
}

fn admit_neuron_data(data: &NeuronData) -> Admission {
    refuse(neuron_uuid_error(&data.neuron_uuid))?;
    let fields = [
        ("activation", std::slice::from_ref(&data.activation)),
        ("value", data.value.as_slice()),
        ("errors", data.errors.as_slice()),
    ];
    for (field, values) in fields {
        refuse(first_non_finite(values).map(|(_, raw)| non_finite_neuron_data_detail(field, raw)))?;
    }
    Ok(())
}

fn admit_training_record(record: &TrainingRecord) -> Admission {
    for (field, values) in [("input", &record.input), ("output", &record.output)] {
        refuse(
            first_non_finite(values)
                .map(|(index, raw)| non_finite_training_vector_detail(field, index, raw)),
        )?;
    }
    record
        .neuron_data
        .iter()
        .flatten()
        .try_for_each(admit_neuron_data)
}

impl RecordDiscoveryInput {
    /// Checks the creature, then every recorded number.
    pub(crate) fn admit(&mut self) -> Admission {
        admit_creature(&mut self.creature)?;
        self.training_data
            .iter()
            .try_for_each(admit_training_record)
    }
}

impl RankFocusNeuronsInput {
    /// Checks the creature and the cost of growth.
    pub(crate) fn admit(&mut self) -> Admission {
        admit_creature(&mut self.creature)?;
        refuse(self.cost_of_growth.and_then(cost_of_growth_error))
    }
}

impl AnalyzeParallelInput {
    /// Checks the creature, the temperature and the caller's saved module tracker.
    pub(crate) fn admit(&mut self) -> Admission {
        admit_creature(&mut self.creature)?;
        refuse(temperature_error(self.temperature))?;
        // Issue #2170: the caller's persisted tracker is untrusted too — reject
        // stats that break the `record()` invariants rather than gate on them.
        self.module_outcome_tracker
            .as_ref()
            .map_or(Ok(()), validate_module_outcome_tracker)
    }
}

impl ReadDiscoveryInput {
    /// Checks the identity of the neuron that the caller asks about.
    pub(crate) fn admit(&self) -> Admission {
        refuse(neuron_uuid_error(&self.neuron_uuid))
    }
}
