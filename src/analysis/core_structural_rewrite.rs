//! Field access for the dependency-free canonical f32 structural rewrites.
//! No JSON parser or creature conversion crosses this boundary.
use crate::ffi_types::{NeuronJson, SynapseJson};
use neat_compact_f32::{Neuron, Synapse};

impl Neuron for NeuronJson {
    fn uuid(&self) -> &str {
        &self.uuid
    }
    fn bias(&self) -> f32 {
        self.bias
    }
    fn set_bias(&mut self, value: f32) {
        self.bias = value;
    }
}
impl Synapse for SynapseJson {
    fn source_uuid(&self) -> &str {
        &self.from_uuid
    }
    fn target_uuid(&self) -> &str {
        &self.to_uuid
    }
    fn weight(&self) -> f32 {
        self.weight
    }
    fn set_weight(&mut self, value: f32) {
        self.weight = value;
    }
    fn plain(from_uuid: String, to_uuid: String, weight: f32) -> Self {
        Self {
            from_uuid,
            to_uuid,
            weight,
            synapse_type: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::ffi_types::NeuronJson;

    #[test]
    fn shared_rewrites_preserve_existing_neuron_json_midpoint_rounding() {
        // This decimal rounds to the f32 midpoint in f64, then ties to even.
        // Pulling in neat-core's float_roundtrip feature instead produces the
        // next f32 and silently changes an existing creature's input bias.
        let neuron: NeuronJson = serde_json::from_str(r#"{"uuid":"neuron-midpoint","type":"hidden","squash":"IDENTITY","bias":1.0000000596046448}"#).unwrap();
        assert_eq!(neuron.bias.to_bits(), 1.0_f32.to_bits());
    }
}
