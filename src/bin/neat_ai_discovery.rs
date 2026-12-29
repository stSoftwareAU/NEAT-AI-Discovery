//! One-request GPU subprocess entry point (Issue #2588).

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    neat_ai_discovery::gpu_worker::run(args.into_iter())
}
