# cohere-transcribe-rs

<p align="center">
  <strong>English</strong> | <a href="README.zh-CN.md">简体中文</a> ·
  <a href="https://tyrchen.github.io/cohere-transcribe-rs/">Project Page</a> ·
  <a href="https://crates.io/crates/cohere-transcribe">crates.io</a>
</p>

**Zero-MLX, zero-Python, zero-ffmpeg native Apple Metal 4 speech-to-text, dual-track `verbatim`/`clean` filler detection, and 10 ms word-level forced alignment engine in Rust** for the Apache-2.0 [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) model family.

[![Crates.io](https://img.shields.io/crates/v/cohere-transcribe.svg)](https://crates.io/crates/cohere-transcribe)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-Metal%204%20NAX-orange.svg)](#benchmarks)

## Highlights

- **100% Native Apple Metal 4 & Pure Rust**: Direct `objc2-metal` FFI with build-time AOT `.metallib` compilation (`176 KiB` embedded), Metal 4 NAX `mpp::tensor_ops::matmul2d` on Apple M5+, and seamless Metal 3.2 fallback on M1–M4. Zero Python, zero MLX, zero C++ runtime, zero `ffmpeg`.
- **Whole `cohere_asr_v2` Family**: Supports both `CohereLabs/cohere-transcribe-2.0-nano` (456M, `870 MB` BF16) and `CohereLabs/cohere-transcribe-2.0` (2B) with online GPU quantization (`bf16`, `q8`, `q4`).
- **Single-Encode Dual-Decode (Filler & Disfluency Detection)**: Runs the 24-layer FastConformer encoder and cross-attention K/V cache **once**, then decodes both `<|verbatim|>` and `<|clean|>` transcripts to compute exact 10 ms time spans of filler words (`um`, `uh`, `I mean`, false starts, stutters) for non-destructive audio/video editing.
- **Decoder-Free 10 ms Forced Alignment**: Runs the built-in Layer-8 CTC head + Layer-18 dilated word-boundary refinement head in FP32 without running the autoregressive decoder (`44×` realtime on Apple M5 Pro).
- **Drop-In OpenAI Whisper API & Embedded Waveform Studio**: Includes an Axum HTTP server (`POST /v1/audio/transcriptions` supporting `json`, `verbose_json`, `text`, `srt`, `vtt`, plus `/v1/transcribe/dual`, `/v1/align`, SQLite history) and an embedded React + Canvas Waveform & Verbatim/Clean Diff Studio.
- **14 Languages + Auto Detection**: `en`, `zh`, `ja`, `ko`, `de`, `fr`, `es`, `it`, `pt`, `nl`, `pl`, `vi`, `ar`, `el`, and `auto`.

## Workspace Crates

| Crate | Role |
|---|---|
| `cohere-transcribe-core` | Pure-Rust audio decoding (`symphonia`: WAV/MP3/FLAC/OGG/M4A), Lanczos-16 resampling, Slaney 128-bin Log-Mel, CTC Viterbi + word-boundary DP, `verbatim`/`clean` filler diffing, SRT/VTT formatters |
| `cohere-transcribe-metal-runtime` | AOT Metal 4 `.metallib` build pipeline, `MTLResidencySet`, static bump arena, parallel safetensors loader with BatchNorm folding & online GPU Q8/Q4 quantization, fused Conformer/Decoder/Alignment kernels |
| `cohere-transcribe` | High-level `TranscribeEngine` facade, Hugging Face Hub resumable downloader, model execution graph |
| `cohere-transcribe-server` | Dedicated-thread GPU actor, OpenAI-compatible Axum HTTP server, SQLite history store, embedded Waveform Studio |
| `cohere-transcribe-cli` | `cohere-transcribe` CLI (`transcribe`, `dual`, `align`, `serve`, `bench`, `download`, `doctor`) |

## Quick Start

### Install from Source (Apple Silicon macOS)

```bash
git clone https://github.com/tyrchen/cohere-transcribe-rs.git
cd cohere-transcribe-rs
make install
cohere-transcribe doctor
```

### CLI Usage

```bash
# Transcribe with 10 ms word timestamps (JSON / SRT / VTT / plain text)
cohere-transcribe transcribe speech.wav --lang auto --format srt -o speech.srt

# Single-encode dual verbatim/clean filler detection (with exact cut timestamps)
cohere-transcribe dual podcast.wav --lang en

# Decoder-free 10 ms forced alignment against a known script
cohere-transcribe align narration.wav --lang zh --text "在Mac上跑编码任务最怕刚离开工位终端就停在群。"

# Launch local OpenAI-compatible API server + embedded Waveform Studio
cohere-transcribe serve --model nano --precision bf16 --port 8788 --open

# Run warm multi-precision benchmark
cohere-transcribe bench speech.wav --precision bf16 --runs 3
```

### OpenAI Whisper API Drop-In

```bash
curl -s http://127.0.0.1:8788/v1/audio/transcriptions \
  -F "file=@speech.wav" \
  -F "language=en" \
  -F "response_format=verbose_json"
```

### Rust Library Usage

```rust
use cohere_transcribe::{EngineConfig, Language, Precision, TranscribeEngine, TranscribeOptions};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = EngineConfig::default()
        .with_model("nano")
        .with_precision(Precision::Bf16);
    let mut engine = TranscribeEngine::from_pretrained(cfg).await?;

    // Single-encode dual verbatim + clean + filler spans
    let dual = engine.transcribe_dual_file("podcast.wav", Language::En, true)?;
    println!("Verbatim: {}", dual.verbatim);
    println!("Clean:    {}", dual.clean);
    for filler in &dual.fillers {
        println!("Filler [{:.2}s - {:.2}s]: {}", filler.start, filler.end, filler.text);
    }

    // Standard transcription with 10 ms timestamps
    let mut opts = TranscribeOptions::default();
    opts.language = Language::Auto;
    let res = engine.transcribe_file("speech.wav", &opts)?;
    println!("{} ({:.1}x realtime)", res.text, res.metrics.realtime_factor);
    Ok(())
}
```

## Benchmarks (Apple M5 Pro, `cohere-transcribe-2.0-nano` 456M)

Measured on Apple M5 Pro (`Metal 4 NAX` enabled, `176 KiB` AOT `.metallib`):

| Workload | Precision | Residency | Cold Load | Total Latency | Speed |
|---|---|---|---|---|---|
| 5.0 s Chinese+English (`sample_5s_16k.wav`) | `bf16` | 1,047 MiB | 272 ms | **122.3 ms** (`enc 55.9 + dec 55.1 + align 2.7`) | **40.9× realtime** (527 tok/s) |
| 5.0 s Chinese+English (`sample_5s_16k.wav`) | `q8` | 655 MiB | 236 ms | **160.2 ms** | **31.2× realtime** (487 tok/s) |
| 5.0 s Chinese+English (`sample_5s_16k.wav`) | `q4` | 446 MiB | 254 ms | **148.4 ms** | **33.7× realtime** (628 tok/s) |
| 5.0 s Dual (`verbatim` + `clean` + align) | `bf16` | 1,047 MiB | 272 ms | **156.2 ms** (`enc 40.4 + dec 106.3`) | **32.0× realtime** |
| 5.0 s Decoder-free Forced Alignment (`align`) | `bf16` | 1,047 MiB | 272 ms | **113.3 ms** (`enc 98.1 + align 3.0`) | **44.1× realtime** |
| 10.0 s English Filler Audio Dual (`dual`) | `bf16` | 1,047 MiB | 272 ms | **754.0 ms** (5/5 fillers detected, 1.87 s trimmable) | **13.2× realtime** |
| 10.0 s 48 kHz Chinese Narration (`ten_sec.wav`) | `q4` | 446 MiB | 782 ms | **919.9 ms** | **10.9× realtime** |

### Golden Parity vs PyTorch FP32 CPU

- **Log-Mel Spectrogram**: `mean_abs = 5.28e-7`, `max_abs = 1.82e-4` (FP32 exact parity).
- **10 ms Word Timestamps**: `0.00 s` median and max error across all 15 comparable reference words on `sample_5s_16k.wav`, while also recovering CJK SentencePiece `<0x..>` byte-fallback characters (`编`, `码`) that Python `convert_tokens_to_string` drops.

## Sandboxed / Offline Metal Compilation

When embedding `cohere-transcribe-metal-runtime` inside sandboxed build environments (such as `sbe` or CI without `/usr/bin/xcrun`), you can bypass `xcrun` discovery by setting:

- `COHERE_TRANSCRIBE_METAL_BIN` — absolute path to the Xcode `metal` compiler binary
- `COHERE_TRANSCRIBE_METALLIB_BIN` — absolute path to the Xcode `metallib` linker binary

Clang module caches are automatically isolated inside `$OUT_DIR/metal-module-cache`.

## License

MIT + NO CLAUDE (`MITNC-1.0`) — see [LICENSE](LICENSE).
