//! Entry point for the cohere-transcribe-rs server.

mod telemetry;

use cohere_transcribe_rs_core::VERSION;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    telemetry::init()?;
    tracing::info!(version = VERSION, "server started");
    Ok(())
}
