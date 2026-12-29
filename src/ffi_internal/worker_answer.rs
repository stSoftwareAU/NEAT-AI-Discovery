//! Reads the answer of the GPU worker process.
//!
//! JSON has no way to write NaN or an infinity, so the worker writes `null` for
//! them. One such number in one candidate would make the whole answer
//! unreadable, although an analysis in this process hands it over like any
//! other. Here a `null` where a number belongs is NaN again, and it is for the
//! caller to leave out the candidate that has it.

use anyhow::{Context, Result};
use serde::de::value::{MapDeserializer, SeqDeserializer};
use serde::de::{DeserializeOwned, Deserializer, IntoDeserializer, Visitor};
use serde::forward_to_deserialize_any;
use serde_json::{Error, Value};

/// Reads `json`, which the worker process wrote.
pub(super) fn read<T: DeserializeOwned>(json: &str) -> Result<T> {
    serde_json::from_str(json)
        .and_then(|answer| T::deserialize(Answer(answer)))
        .context("the GPU worker's answer is not one that this version can read")
}

struct Answer(Value);

impl IntoDeserializer<'_, Error> for Answer {
    type Deserializer = Self;

    fn into_deserializer(self) -> Self {
        self
    }
}

impl<'de> Deserializer<'de> for Answer {
    type Error = Error;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        match self.0 {
            Value::Array(items) => {
                let mut items = SeqDeserializer::new(items.into_iter().map(Answer));
                let read = visitor.visit_seq(&mut items)?;
                items.end()?;
                Ok(read)
            }
            Value::Object(fields) => {
                let fields = fields
                    .into_iter()
                    .map(|(name, value)| (name, Answer(value)));
                let mut fields = MapDeserializer::new(fields);
                let read = visitor.visit_map(&mut fields)?;
                fields.end()?;
                Ok(read)
            }
            other => other.deserialize_any(visitor),
        }
    }

    fn deserialize_f32<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        self.deserialize_f64(visitor)
    }

    fn deserialize_f64<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        match self.0 {
            Value::Null => visitor.visit_f64(f64::NAN),
            other => other.deserialize_f64(visitor),
        }
    }

    fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        match self.0 {
            Value::Null => visitor.visit_none(),
            _ => visitor.visit_some(self),
        }
    }

    fn deserialize_newtype_struct<V: Visitor<'de>>(
        self,
        _: &'static str,
        visitor: V,
    ) -> Result<V::Value, Error> {
        visitor.visit_newtype_struct(self)
    }

    fn deserialize_enum<V: Visitor<'de>>(
        self,
        name: &'static str,
        variants: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Error> {
        self.0.deserialize_enum(name, variants, visitor)
    }

    forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 char str string bytes
        byte_buf unit unit_struct seq tuple tuple_struct map struct identifier
        ignored_any
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi_types::AnalyzeParallelOutput;

    fn answer(weight: &str) -> String {
        let synapse = |weight| {
            format!(
                r#"{{"fromNeuronUuid": "input-0", "toNeuronUuid": "output-0",
                    "weight": {weight}, "targetNeuronImpact": 1,
                    "expectedCreatureErrorReduction": 0.5,
                    "expectedCreatureScoreGain": 0.25, "improvedCount": 3,
                    "totalCount": 4, "predictionConfidence": 1,
                    "expectedScoreGainConfidenceInterval": [0.1, null]}}"#
            )
        };
        format!(
            r#"{{"success": true, "schemaVersion": "1", "error": null,
                "helpfulSynapses": [{}, {}]}}"#,
            synapse(weight),
            synapse("0.75")
        )
    }

    #[test]
    fn a_number_that_json_cannot_write_spoils_only_its_own_candidate() {
        let read: AnalyzeParallelOutput = read(&answer("null")).expect("an answer");
        let synapses = read.helpful_synapses.expect("synapses");
        let [spoilt, sound] = synapses.as_slice() else {
            panic!("two synapses, not {}", synapses.len());
        };
        assert!(spoilt.weight.is_nan());
        assert_eq!((sound.weight, sound.improved_count), (0.75, 3));
        assert!(sound.expected_score_gain_confidence_interval[1].is_nan());
        assert!(read.error.is_none());
    }

    #[test]
    fn an_answer_of_another_shape_is_refused() {
        for unread in ["", "[]", r#"{"success": null}"#, &answer(r#""heavy""#)] {
            let refused = read::<AnalyzeParallelOutput>(unread).expect_err(unread);
            assert!(refused.to_string().contains("GPU worker"), "{refused}");
        }
    }

    #[test]
    fn an_answer_written_here_reads_back_the_same() {
        let failure = AnalyzeParallelOutput::failure(&anyhow::anyhow!("no recording"));
        let written = serde_json::to_string(&failure).expect("JSON");
        let read: AnalyzeParallelOutput = read(&written).expect("an answer");
        assert_eq!(serde_json::to_string(&read).expect("JSON"), written);
    }
}
