//! Dedicated OS-thread GPU actor serializing Metal 4 inference requests (`clade:DES-405`).

use std::thread;

use cohere_transcribe::{
    AlignResult, DualTranscribeResult, Language, TranscribeEngine, TranscribeOptions,
    TranscribeResult,
};
use serde::Serialize;
use tokio::sync::oneshot;

/// Engine health & hardware snapshot returned by `GET /health`.
#[derive(Debug, Clone, Serialize)]
pub struct HealthInfo {
    /// Service status (`"ok"`).
    pub status: String,
    /// Apple Silicon GPU device name.
    pub device: String,
    /// Loaded Hugging Face model ID or local path.
    pub model: String,
    /// Active quantization precision (`bf16`, `q8`, `q4`).
    pub precision: String,
    /// Resident GPU weight + cache memory in MiB.
    pub residency_mib: u64,
    /// Initial cold load latency in milliseconds.
    pub load_ms: f64,
    /// Embedded AOT `.metallib` size in KiB.
    pub aot_metallib_kb: usize,
}

enum ActorCmd {
    Health {
        reply: oneshot::Sender<HealthInfo>,
    },
    Transcribe {
        bytes: Vec<u8>,
        ext_hint: Option<String>,
        opts: TranscribeOptions,
        reply: oneshot::Sender<Result<TranscribeResult, String>>,
    },
    TranscribeDual {
        bytes: Vec<u8>,
        ext_hint: Option<String>,
        language: Language,
        timestamps: bool,
        reply: oneshot::Sender<Result<DualTranscribeResult, String>>,
    },
    Align {
        bytes: Vec<u8>,
        ext_hint: Option<String>,
        text: String,
        language: Language,
        reply: oneshot::Sender<Result<AlignResult, String>>,
    },
}

/// Cloneable async handle to the dedicated single-threaded Metal GPU [`TranscribeEngine`].
#[derive(Debug, Clone)]
pub struct EngineActor {
    tx: flume::Sender<ActorCmd>,
}

impl EngineActor {
    /// Spawns the dedicated OS thread owning `engine` and returns an async [`EngineActor`] handle.
    #[must_use]
    pub fn spawn(mut engine: TranscribeEngine) -> Self {
        let (tx, rx) = flume::bounded::<ActorCmd>(64);
        let _ = thread::Builder::new()
            .name("cohere-metal-gpu".to_owned())
            .spawn(move || {
                while let Ok(cmd) = rx.recv() {
                    match cmd {
                        ActorCmd::Health { reply } => {
                            let info = HealthInfo {
                                status: "ok".to_owned(),
                                device: engine.device_name(),
                                model: engine.model_id().to_owned(),
                                precision: engine.precision().as_str().to_owned(),
                                residency_mib: engine.residency_mib(),
                                load_ms: engine.load_ms(),
                                aot_metallib_kb: engine.aot_metallib_kb(),
                            };
                            let _ = reply.send(info);
                        }
                        ActorCmd::Transcribe {
                            bytes,
                            ext_hint,
                            opts,
                            reply,
                        } => {
                            let res = engine
                                .transcribe_bytes(&bytes, ext_hint.as_deref(), &opts)
                                .map_err(|e| e.to_string());
                            let _ = reply.send(res);
                        }
                        ActorCmd::TranscribeDual {
                            bytes,
                            ext_hint,
                            language,
                            timestamps,
                            reply,
                        } => {
                            let res = engine
                                .transcribe_dual_bytes(
                                    &bytes,
                                    ext_hint.as_deref(),
                                    language,
                                    timestamps,
                                )
                                .map_err(|e| e.to_string());
                            let _ = reply.send(res);
                        }
                        ActorCmd::Align {
                            bytes,
                            ext_hint,
                            text,
                            language,
                            reply,
                        } => {
                            let res = engine
                                .align_bytes(&bytes, ext_hint.as_deref(), &text, language)
                                .map_err(|e| e.to_string());
                            let _ = reply.send(res);
                        }
                    }
                }
            });
        Self { tx }
    }

    /// Queries engine health & GPU residency.
    ///
    /// # Errors
    /// Returns an error if the GPU worker thread has exited.
    pub async fn health(&self) -> Result<HealthInfo, String> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send_async(ActorCmd::Health { reply })
            .await
            .map_err(|_| "GPU actor disconnected".to_owned())?;
        rx.await.map_err(|_| "GPU actor dropped reply".to_owned())
    }

    /// Runs single-mode transcription on raw audio bytes.
    ///
    /// # Errors
    /// Returns an error if audio decoding or GPU inference fails.
    pub async fn transcribe(
        &self,
        bytes: Vec<u8>,
        ext_hint: Option<String>,
        opts: TranscribeOptions,
    ) -> Result<TranscribeResult, String> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send_async(ActorCmd::Transcribe {
                bytes,
                ext_hint,
                opts,
                reply,
            })
            .await
            .map_err(|_| "GPU actor disconnected".to_owned())?;
        rx.await.map_err(|_| "GPU actor dropped reply".to_owned())?
    }

    /// Runs single-encode dual-decode (`verbatim` + `clean` + CutDesk filler diff).
    ///
    /// # Errors
    /// Returns an error if audio decoding or GPU inference fails.
    pub async fn transcribe_dual(
        &self,
        bytes: Vec<u8>,
        ext_hint: Option<String>,
        language: Language,
        timestamps: bool,
    ) -> Result<DualTranscribeResult, String> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send_async(ActorCmd::TranscribeDual {
                bytes,
                ext_hint,
                language,
                timestamps,
                reply,
            })
            .await
            .map_err(|_| "GPU actor disconnected".to_owned())?;
        rx.await.map_err(|_| "GPU actor dropped reply".to_owned())?
    }

    /// Runs Decoder-free 10 ms forced alignment against reference text.
    ///
    /// # Errors
    /// Returns an error if audio decoding or GPU alignment fails.
    pub async fn align(
        &self,
        bytes: Vec<u8>,
        ext_hint: Option<String>,
        text: String,
        language: Language,
    ) -> Result<AlignResult, String> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send_async(ActorCmd::Align {
                bytes,
                ext_hint,
                text,
                language,
                reply,
            })
            .await
            .map_err(|_| "GPU actor disconnected".to_owned())?;
        rx.await.map_err(|_| "GPU actor dropped reply".to_owned())?
    }
}
