//! A small recorded creature run through `analyze_parallel`, for tests that
//! need real candidates from the shipped entry point (Issues #2630 and #2634).

use neat_ai_discovery::analysis::GpuAnalyzer;
use neat_ai_discovery::analyze_parallel_internal;
use neat_ai_discovery::parquet_format::write_records_to_parquet;
use neat_ai_discovery::types::DiscoverRecord;
use serde_json::{Value, json};

const INPUTS: usize = 6;
pub const HIDDEN: usize = 12;
const OBSERVATIONS: u32 = 200;
/// The candidate limit, low enough that it cuts.
pub const LIMIT: usize = 12;

fn connected(input: usize, hidden: usize) -> bool {
    (input + hidden).is_multiple_of(2)
}

fn weight(hidden: usize) -> f32 {
    0.3 + 0.1 * hidden as f32
}

fn bias(hidden: usize) -> f32 {
    if hidden.is_multiple_of(4) { -3.0 } else { 0.1 }
}

fn is_relu(hidden: usize) -> bool {
    hidden.is_multiple_of(3)
}

fn neuron(uuid: String, kind: &str, squash: &str, bias: f32) -> Value {
    json!({"uuid": uuid, "type": kind, "squash": squash, "bias": bias})
}

fn synapse(from: String, to: String, weight: f32) -> Value {
    json!({"fromUUID": from, "toUUID": to, "weight": weight})
}

/// Hidden neurons that are redundant, dead, saturated or mismatched by turns,
/// each feeding every one of `outputs` outputs.
fn creature(outputs: usize) -> Value {
    let mut neurons: Vec<Value> = (0..INPUTS)
        .map(|i| neuron(format!("input-{i}"), "input", "IDENTITY", 0.0))
        .collect();
    let mut synapses = Vec::new();
    for h in 0..HIDDEN {
        let squash = if is_relu(h) { "ReLU" } else { "TANH" };
        neurons.push(neuron(format!("h-{h}"), "hidden", squash, bias(h)));
        for i in (0..INPUTS).filter(|i| connected(*i, h)) {
            synapses.push(synapse(format!("input-{i}"), format!("h-{h}"), weight(h)));
        }
        for o in 0..outputs {
            synapses.push(synapse(format!("h-{h}"), format!("output-{o}"), 0.2));
        }
    }
    for o in 0..outputs {
        neurons.push(neuron(format!("output-{o}"), "output", "IDENTITY", 0.0));
    }
    json!({"input": INPUTS, "output": outputs, "neurons": neurons, "synapses": synapses})
}

fn records(outputs: usize) -> Vec<DiscoverRecord> {
    let mut records = Vec::new();
    for obs in 0..OBSERVATIONS {
        let x: Vec<f32> = (0..INPUTS)
            .map(|i| (obs as f32 * 0.37 * (i as f32 + 1.0)).sin())
            .collect();
        for (i, value) in x.iter().enumerate() {
            let uuid = format!("input-{i}");
            records.push(DiscoverRecord::new(obs, uuid, None, *value, vec![]));
        }
        let mut output = 0.0;
        for h in 0..HIDDEN {
            let total = bias(h)
                + (0..INPUTS)
                    .filter(|i| connected(*i, h))
                    .map(|i| x[i] * weight(h))
                    .sum::<f32>();
            let activation = if is_relu(h) {
                total.max(0.0)
            } else {
                total.tanh()
            };
            output += 0.2 * activation;
            records.push(DiscoverRecord::new(
                obs,
                format!("h-{h}"),
                Some(total),
                activation,
                vec![0.1 * x[0] * x[1]],
            ));
        }
        for o in 0..outputs {
            records.push(DiscoverRecord::new(
                obs,
                format!("output-{o}"),
                Some(output),
                output,
                vec![0.4 * x[0] * x[1] + 0.2 * x[(2 + o) % INPUTS]],
            ));
        }
    }
    records
}

/// Verified history: one module well tested and poor, one barely tested.
fn history() -> Value {
    json!({"modules": {
        "bimodal neuron detection": {"attempts": 40, "successes": 3, "candidatesProduced": 80},
        "saturation detection": {"attempts": 3, "successes": 2, "candidatesProduced": 4},
        "oscillating neuron detection": {"attempts": 30, "successes": 15, "candidatesProduced": 60},
    }})
}

pub struct Fixture {
    outputs: usize,
    _dir: tempfile::TempDir,
    parquet: String,
}

impl Fixture {
    /// `None` on a host without a GPU, where no candidate is ever formed.
    pub fn new(test: &str, outputs: usize) -> Option<Self> {
        if !GpuAnalyzer::gpu_is_available() {
            eprintln!("Skipping {test}: no GPU available");
            return None;
        }
        let dir = tempfile::tempdir().expect("temp dir");
        let parquet = dir.path().join("records.parquet");
        let parquet = parquet.to_str().expect("UTF-8 path").to_string();
        write_records_to_parquet(&parquet, &records(outputs)).expect("write parquet");
        Some(Self {
            outputs,
            _dir: dir,
            parquet,
        })
    }

    /// Run the entry point, with `changes` laid over the default request.
    pub fn run(&self, changes: Value) -> Value {
        let focus: Vec<String> = (0..HIDDEN)
            .map(|h| format!("h-{h}"))
            .chain((0..self.outputs).map(|o| format!("output-{o}")))
            .collect();
        let mut request = json!({
            "parquetFile": self.parquet,
            "creature": creature(self.outputs),
            "focusNeurons": focus,
            "maxSynapseCandidates": LIMIT,
            "includeNeuronAnalysis": false,
            "randomSeed": 42,
            "moduleOutcomeTracker": history(),
        });
        for (key, value) in changes.as_object().expect("an object of changes") {
            request[key] = value.clone();
        }
        let response = analyze_parallel_internal(&request.to_string()).expect("a response");
        serde_json::from_str(&response).expect("response JSON")
    }

    pub fn analyse(&self, changes: Value) -> Value {
        let response = self.run(changes);
        assert_eq!(response["success"], true, "{response}");
        response
    }
}
