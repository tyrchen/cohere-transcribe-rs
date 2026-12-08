//! `cohere-transcribe` CLI — Zero-MLX native Apple Metal 4 speech-to-text, dual-track
//! verbatim/clean filler detection, 10 ms forced alignment, and embedded Waveform Studio.
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    clippy::disallowed_methods,
    clippy::disallowed_types
)]

use std::{path::PathBuf, str::FromStr};

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use cohere_transcribe::{
    EngineConfig, FULL_MODEL, Language, NANO_MODEL, Precision, TranscribeEngine, TranscribeOptions,
    TranscriptMode, format_srt, format_vtt, hub,
};
use cohere_transcribe_core::is_cjk_or_kana_script;
use cohere_transcribe_metal_runtime::MetalContext;
use cohere_transcribe_server::{ServerConfig, serve};

#[derive(Debug, Parser)]
#[command(
    name = "cohere-transcribe",
    version,
    about = "Zero-MLX native Apple Metal 4 ASR, dual verbatim/clean filler detector, and 10 ms \
             word aligner for Cohere Transcribe 2"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Args)]
struct ModelArgs {
    /// Model shorthand (`nano`, `full`), Hugging Face repo ID, or local directory path.
    #[arg(long, default_value = "nano", env = "COHERE_TRANSCRIBE_MODEL")]
    model: String,

    /// Weight precision (`bf16`, `q8`, `q4`).
    #[arg(long, default_value = "bf16", env = "COHERE_TRANSCRIBE_PRECISION")]
    precision: String,
}

impl ModelArgs {
    fn to_engine_config(&self) -> Result<EngineConfig> {
        let precision = Precision::from_str(&self.precision)?;
        Ok(EngineConfig::default()
            .with_model(&self.model)
            .with_precision(precision)
            .with_progress(true))
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum OutputFormat {
    Text,
    Json,
    Srt,
    Vtt,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum AlignOutputFormat {
    Table,
    Json,
    Srt,
    Vtt,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Transcribe an audio file (WAV/MP3/FLAC/OGG/M4A) with optional 10 ms word timestamps.
    Transcribe {
        /// Path to the audio file.
        audio: PathBuf,
        #[command(flatten)]
        model: ModelArgs,
        /// Spoken language (`auto`, `en`, `zh`, `ja`, `ko`, `de`, `fr`, `es`, `it`, `pt`, `nl`,
        /// `pl`, `vi`, `ar`, `el`).
        #[arg(long, default_value = "auto")]
        lang: String,
        /// Transcript mode (`verbatim` keeps fillers/disfluencies; `clean` removes them).
        #[arg(long, default_value = "verbatim")]
        mode: String,
        /// Output format (`text`, `json`, `srt`, `vtt`).
        #[arg(long, value_enum, default_value = "text")]
        format: OutputFormat,
        /// Disable 10 ms CTC + boundary word timestamps for maximum speed.
        #[arg(long)]
        no_timestamps: bool,
        /// Optional output file path (prints to stdout when omitted).
        #[arg(short, long)]
        output: Option<PathBuf>,
    },

    /// Single-encode dual-decode (`verbatim` + `clean`) with CutDesk-ready filler span timestamps.
    Dual {
        /// Path to the audio file.
        audio: PathBuf,
        #[command(flatten)]
        model: ModelArgs,
        /// Spoken language (`auto`, `en`, `zh`, ...).
        #[arg(long, default_value = "auto")]
        lang: String,
        /// Output format (`text` or `json`).
        #[arg(long, value_enum, default_value = "text")]
        format: OutputFormat,
        /// Optional output file path.
        #[arg(short, long)]
        output: Option<PathBuf>,
    },

    /// Decoder-free 10 ms forced alignment of a known reference script against audio.
    Align {
        /// Path to the audio file.
        audio: PathBuf,
        /// Reference script text to align.
        #[arg(long)]
        text: Option<String>,
        /// Path to a UTF-8 file containing the reference script.
        #[arg(long)]
        text_file: Option<PathBuf>,
        #[command(flatten)]
        model: ModelArgs,
        /// Spoken language (`auto`, `en`, `zh`, ...).
        #[arg(long, default_value = "auto")]
        lang: String,
        /// Output format (`table`, `json`, `srt`, `vtt`).
        #[arg(long, value_enum, default_value = "table")]
        format: AlignOutputFormat,
        /// Optional output file path.
        #[arg(short, long)]
        output: Option<PathBuf>,
    },

    /// Launch the local OpenAI-compatible HTTP server & embedded Waveform Studio.
    Serve {
        #[command(flatten)]
        model: ModelArgs,
        /// Bind host address.
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Bind TCP port.
        #[arg(long, default_value_t = 8788)]
        port: u16,
        /// Custom SQLite history database path.
        #[arg(long)]
        db: Option<PathBuf>,
        /// Automatically open the Studio URL in the default macOS browser.
        #[arg(long)]
        open: bool,
    },

    /// Benchmark encode/decode/dual/align latency across warm runs.
    Bench {
        /// Path to the audio file.
        audio: PathBuf,
        #[command(flatten)]
        model: ModelArgs,
        /// Spoken language (`auto`, `en`, `zh`, ...).
        #[arg(long, default_value = "auto")]
        lang: String,
        /// Number of warm benchmark iterations.
        #[arg(long, default_value_t = 3)]
        runs: usize,
    },

    /// Pre-download a Cohere Transcribe 2 model snapshot to the local Hugging Face cache.
    Download {
        /// Model shorthand (`nano`, `full`) or Hugging Face repo ID.
        #[arg(long, default_value = "nano")]
        model: String,
    },

    /// Inspect Apple Silicon GPU, Metal 4 NAX capability, AOT metallib, and cached models.
    Doctor,
}

fn write_output(output: Option<PathBuf>, content: &str) -> Result<()> {
    if let Some(path) = output {
        std::fs::write(&path, content)
            .with_context(|| format!("failed to write {}", path.display()))?;
    } else {
        println!("{content}");
    }
    Ok(())
}

async fn load_engine(args: &ModelArgs) -> Result<TranscribeEngine> {
    let cfg = args.to_engine_config()?;
    let engine = TranscribeEngine::from_pretrained(cfg).await?;
    Ok(engine)
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();
    match cli.command {
        Command::Transcribe {
            audio,
            model,
            lang,
            mode,
            format,
            no_timestamps,
            output,
        } => {
            let mut engine = load_engine(&model).await?;
            let mut opts = TranscribeOptions::default();
            opts.language = Language::from_str(&lang)?;
            opts.mode = TranscriptMode::from_str(&mode)?;
            opts.timestamps =
                !no_timestamps || matches!(format, OutputFormat::Srt | OutputFormat::Vtt);

            let res = engine.transcribe_file(&audio, &opts)?;
            let no_space = res.language.is_no_space()
                || (res.language == Language::Auto && is_cjk_or_kana_script(&res.text));

            let rendered = match format {
                OutputFormat::Text => res.text.clone(),
                OutputFormat::Json => serde_json::to_string_pretty(&res)?,
                OutputFormat::Srt => format_srt(&res.words, no_space),
                OutputFormat::Vtt => format_vtt(&res.words, no_space),
            };
            write_output(output, &rendered)?;
            eprintln!(
                "[cohere-transcribe] {:.2}s audio | {:.1}ms ({:.1}x realtime, {:.0} tok/s) | {} \
                 {} ({} MiB)",
                res.metrics.audio_duration_s,
                res.metrics.total_ms,
                res.metrics.realtime_factor,
                res.metrics.decode_tokens_per_sec,
                engine.device_name(),
                engine.precision(),
                engine.residency_mib(),
            );
        }

        Command::Dual {
            audio,
            model,
            lang,
            format,
            output,
        } => {
            let mut engine = load_engine(&model).await?;
            let language = Language::from_str(&lang)?;
            let res = engine.transcribe_dual_file(&audio, language, true)?;

            let rendered = match format {
                OutputFormat::Json => serde_json::to_string_pretty(&res)?,
                _ => {
                    let mut buf = String::new();
                    buf.push_str("VERBATIM:\n");
                    buf.push_str(&res.verbatim);
                    buf.push_str("\n\nCLEAN:\n");
                    buf.push_str(&res.clean);
                    buf.push_str("\n\nFILLERS:\n");
                    if res.fillers.is_empty() {
                        buf.push_str("  (none)\n");
                    } else {
                        let total_s: f64 =
                            res.fillers.iter().map(|f| (f.end - f.start).max(0.0)).sum();
                        for f in &res.fillers {
                            buf.push_str(&format!(
                                "  [{:.2}s – {:.2}s] {:?}\n",
                                f.start, f.end, f.text
                            ));
                        }
                        buf.push_str(&format!(
                            "  Total trimmable: {:.2}s across {} span(s)\n",
                            total_s,
                            res.fillers.len()
                        ));
                    }
                    buf
                }
            };
            write_output(output, &rendered)?;
            eprintln!(
                "[cohere-transcribe dual] {:.2}s audio | enc {:.1}ms + dec {:.1}ms + align \
                 {:.1}ms = {:.1}ms ({:.1}x realtime)",
                res.metrics.audio_duration_s,
                res.metrics.encoder_ms,
                res.metrics.decoder_ms,
                res.metrics.align_ms,
                res.metrics.total_ms,
                res.metrics.realtime_factor,
            );
        }

        Command::Align {
            audio,
            text,
            text_file,
            model,
            lang,
            format,
            output,
        } => {
            let ref_text = match (text, text_file) {
                (Some(t), _) => t,
                (None, Some(p)) => std::fs::read_to_string(&p)
                    .with_context(|| format!("failed reading {}", p.display()))?,
                (None, None) => anyhow::bail!("provide --text or --text-file for forced alignment"),
            };
            let mut engine = load_engine(&model).await?;
            let language = Language::from_str(&lang)?;
            let res = engine.align_file(&audio, &ref_text, language)?;
            let no_space = language.is_no_space()
                || (language == Language::Auto && is_cjk_or_kana_script(&ref_text));

            let rendered = match format {
                AlignOutputFormat::Json => serde_json::to_string_pretty(&res)?,
                AlignOutputFormat::Srt => format_srt(&res.words, no_space),
                AlignOutputFormat::Vtt => format_vtt(&res.words, no_space),
                AlignOutputFormat::Table => {
                    let mut buf = String::new();
                    for w in &res.words {
                        buf.push_str(&format!("{:6.2}s  {:6.2}s  {}\n", w.start, w.end, w.text));
                    }
                    buf
                }
            };
            write_output(output, &rendered)?;
            eprintln!(
                "[cohere-transcribe align] {} words | {:.2}s audio | enc {:.1}ms + align {:.1}ms \
                 = {:.1}ms ({:.1}x realtime)",
                res.words.len(),
                res.metrics.audio_duration_s,
                res.metrics.encoder_ms,
                res.metrics.align_ms,
                res.metrics.total_ms,
                res.metrics.realtime_factor,
            );
        }

        Command::Serve {
            model,
            host,
            port,
            db,
            open,
        } => {
            let engine = load_engine(&model).await?;
            let url = format!("http://{host}:{port}");
            eprintln!(
                "Cohere Transcribe Studio -> {url} ({} | {} | {} MiB | load {:.0}ms)",
                engine.device_name(),
                engine.precision(),
                engine.residency_mib(),
                engine.load_ms(),
            );
            if open {
                let _ = std::process::Command::new("open").arg(&url).spawn();
            }
            serve(
                engine,
                ServerConfig {
                    host,
                    port,
                    db_path: db,
                    max_upload_mib: 128,
                },
            )
            .await?;
        }

        Command::Bench {
            audio,
            model,
            lang,
            runs,
        } => {
            let mut engine = load_engine(&model).await?;
            let language = Language::from_str(&lang)?;
            let mut opts = TranscribeOptions::default();
            opts.language = language;
            opts.timestamps = true;

            // Warm-up run
            let _ = engine.transcribe_file(&audio, &opts)?;

            let mut enc_sum = 0.0;
            let mut dec_sum = 0.0;
            let mut align_sum = 0.0;
            let mut total_sum = 0.0;
            let mut tok_sum = 0.0;
            let mut dur = 0.0;
            let n = runs.max(1);
            for _ in 0..n {
                let r = engine.transcribe_file(&audio, &opts)?;
                enc_sum += r.metrics.encoder_ms;
                dec_sum += r.metrics.decoder_ms;
                align_sum += r.metrics.align_ms;
                total_sum += r.metrics.total_ms;
                tok_sum += r.metrics.decode_tokens_per_sec;
                dur = r.metrics.audio_duration_s;
            }
            let dual = engine.transcribe_dual_file(&audio, language, true)?;
            let avg_total = total_sum / n as f64;
            println!("Device:       {}", engine.device_name());
            println!(
                "Model:        {} ({})",
                engine.model_id(),
                engine.precision()
            );
            println!(
                "Residency:    {} MiB (cold load {:.1} ms)",
                engine.residency_mib(),
                engine.load_ms()
            );
            println!("Audio:        {:.2} s ({} warm runs)", dur, n);
            println!(
                "Transcribe:   enc {:.2} ms | dec {:.2} ms ({:.1} tok/s) | align {:.2} ms | total \
                 {:.2} ms ({:.1}x realtime)",
                enc_sum / n as f64,
                dec_sum / n as f64,
                tok_sum / n as f64,
                align_sum / n as f64,
                avg_total,
                dur / (avg_total / 1000.0)
            );
            println!(
                "Dual (V+C):   enc {:.2} ms | dec {:.2} ms | align {:.2} ms | total {:.2} ms \
                 ({:.1}x realtime, {} fillers)",
                dual.metrics.encoder_ms,
                dual.metrics.decoder_ms,
                dual.metrics.align_ms,
                dual.metrics.total_ms,
                dual.metrics.realtime_factor,
                dual.fillers.len(),
            );
        }

        Command::Download { model } => {
            let cfg = EngineConfig::default()
                .with_model(&model)
                .with_progress(true);
            let dir = hub::ensure_model(&cfg.model, true).await?;
            println!("Cached {} at {}", cfg.model, dir.display());
        }

        Command::Doctor => {
            let ctx = MetalContext::new()?;
            println!("GPU Device:       {}", ctx.device_name());
            println!(
                "Metal 4 NAX:      {}",
                if ctx.supports_nax() {
                    "enabled (Apple M5+)"
                } else {
                    "fallback (Metal 3.2)"
                }
            );
            println!("AOT Metallib:     {} KiB (embedded)", ctx.aot_metallib_kb());
            for (label, repo) in [("nano (456M)", NANO_MODEL), ("full (2B)  ", FULL_MODEL)] {
                match hub::find_local_snapshot(repo) {
                    Some(p) => println!("Model {label}: cached at {}", p.display()),
                    None => println!(
                        "Model {label}: not cached (run `cohere-transcribe download --model {}`)",
                        label.split_whitespace().next().unwrap_or("nano")
                    ),
                }
            }
        }
    }

    Ok(())
}
