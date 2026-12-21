# cohere-transcribe-rs

<p align="center">
  <a href="README.md">English</a> | <strong>简体中文</strong> ·
  <a href="https://tyrchen.github.io/cohere-transcribe-rs/zh/">项目主页</a> ·
  <a href="https://crates.io/crates/cohere-transcribe">crates.io</a>
</p>

**零 MLX、零 Python、零 ffmpeg 的原生 Apple Metal 4 语音转写、双轨逐字/精简口头禅检测与 10 ms 词级强制对齐 Rust 引擎**，完整支持 Apache-2.0 协议的 [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) 全系列模型。

[![Crates.io](https://img.shields.io/crates/v/cohere-transcribe.svg)](https://crates.io/crates/cohere-transcribe)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-Metal%204%20NAX-orange.svg)](#性能基准)

## 核心特性

- **纯 Rust + 原生 Apple Metal 4**：通过 `objc2-metal` 直接调用 Metal，编译期 AOT 打包 `176 KiB` `.metallib`；Apple M5+ 自动启用 Metal 4 NAX `mpp::tensor_ops::matmul2d` 矩阵加速，M1–M4 自动回退 Metal 3.2。无 Python、无 MLX、无 C++ 运行时、无 `ffmpeg` 外部依赖。
- **全系列 `cohere_asr_v2` 支持**：同时兼容 `CohereLabs/cohere-transcribe-2.0-nano`（456M，870 MB BF16）与 `CohereLabs/cohere-transcribe-2.0`（2B），支持原生 `bf16` 及加载期 GPU 在线量化 `q8` / `q4`。
- **单编码双解码（口头禅与卡顿精准定位）**：24 层 FastConformer 编码器与 Cross-Attention K/V 缓存仅运行**一次**，随后分别解码 `<|verbatim|>`（逐字含口头禅）与 `<|clean|>`（精简书面语），通过 LCS 词级 Diff 自动产出精确到 10 ms 的口头禅区间（如 `um`、`uh`、`I mean`、重复卡顿），直接服务无损音视频粗剪。
- **无解码器 10 ms 强制对齐**：内置第 8 层 CTC 头与第 18 层空洞卷积词边界细化头（全 FP32 计算），无需运行自回归解码器即可将已知文稿精准对齐到音频（Apple M5 Pro 实测 **44× 实时**）。
- **OpenAI Whisper API 兼容服务 + 内嵌 Waveform Studio**：内置 Axum HTTP 服务（`POST /v1/audio/transcriptions` 支持 `json`/`verbose_json`/`text`/`srt`/`vtt`，外加 `/v1/transcribe/dual`、`/v1/align`、SQLite 历史记录）与单二进制内嵌 React 波形对比 Studio。
- **14 种语言 + 自动检测**：支持中、英、日、韩、德、法、西、意、葡、荷、波、越、阿、希及 `auto`。

## Workspace Crate 结构

| Crate | 职责 |
|---|---|
| `cohere-transcribe-core` | 纯 Rust `symphonia` 音频解码（WAV/MP3/FLAC/OGG/M4A）、Lanczos-16 重采样、Slaney 128-bin Log-Mel、CTC Viterbi + 10 ms 词边界 DP、双轨口头禅 Diff、SRT/VTT 导出 |
| `cohere-transcribe-metal-runtime` | 编译期 AOT Metal 4 `.metallib` 管线、`MTLResidencySet`、静态内存池、并行 Safetensors 加载（含 BatchNorm 融合与在线 GPU Q8/Q4 量化）及 Conformer/Decoder/Alignment 融合核函数 |
| `cohere-transcribe` | 高层 `TranscribeEngine` 门面、Hugging Face 断点续传下载器与模型执行图 |
| `cohere-transcribe-server` | 独立线程 GPU Actor、OpenAI 兼容 Axum HTTP 服务、SQLite 历史库与内嵌 Waveform Studio |
| `cohere-transcribe-cli` | `cohere-transcribe` 命令行工具（`transcribe`、`dual`、`align`、`serve`、`bench`、`download`、`doctor`） |

## 快速开始

### 安装（Apple Silicon macOS）

```bash
# 从 crates.io 安装 CLI（含内嵌 Studio）
cargo install cohere-transcribe-cli

# 或从源码编译安装
git clone https://github.com/tyrchen/cohere-transcribe-rs.git
cd cohere-transcribe-rs
make install
cohere-transcribe doctor
```

### CLI 常用命令

```bash
# 语音转写并导出 10 ms 词级时间戳（支持 text / json / srt / vtt）
cohere-transcribe transcribe speech.wav --lang auto --format srt -o speech.srt

# 单编码双解码：自动输出 Verbatim、Clean 及精确可裁切口头禅区间
cohere-transcribe dual podcast.wav --lang en

# 无解码器 10 ms 强制对齐（已知文稿对齐音频）
cohere-transcribe align narration.wav --lang zh --text "在Mac上跑编码任务最怕刚离开工位终端就停在群。"

# 启动本地 OpenAI 兼容 API 服务与内嵌 Waveform Studio
cohere-transcribe serve --model nano --precision bf16 --port 8788 --open

# 运行多精度实机性能基准
cohere-transcribe bench speech.wav --precision bf16 --runs 3
```

### OpenAI Whisper API 无缝替换

```bash
curl -s http://127.0.0.1:8788/v1/audio/transcriptions \
  -F "file=@speech.wav" \
  -F "language=zh" \
  -F "response_format=verbose_json"
```

### Rust 库集成

```rust
use cohere_transcribe::{EngineConfig, Language, Precision, TranscribeEngine, TranscribeOptions};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = EngineConfig::default()
        .with_model("nano")
        .with_precision(Precision::Bf16);
    let mut engine = TranscribeEngine::from_pretrained(cfg).await?;

    // 单编码双解码 + 口头禅时间戳
    let dual = engine.transcribe_dual_file("podcast.wav", Language::En, true)?;
    println!("Verbatim: {}", dual.verbatim);
    println!("Clean:    {}", dual.clean);
    for filler in &dual.fillers {
        println!("口头禅 [{:.2}s - {:.2}s]: {}", filler.start, filler.end, filler.text);
    }

    // 标准转写（带 10 ms 词级时间戳）
    let mut opts = TranscribeOptions::default();
    opts.language = Language::Auto;
    let res = engine.transcribe_file("speech.wav", &opts)?;
    println!("{} ({:.1}x realtime)", res.text, res.metrics.realtime_factor);
    Ok(())
}
```

## 性能基准（Apple M5 Pro，`cohere-transcribe-2.0-nano` 456M）

实测环境：Apple M5 Pro（启用 Metal 4 NAX，内嵌 `176 KiB` AOT `.metallib`）：

| 任务场景 | 精度 | 常驻显存 | 冷加载 | 总耗时 | 实时倍率 / 吞吐 |
|---|---|---|---|---|---|
| 5.0 s 中英混排 (`sample_5s_16k.wav`) | `bf16` | 1,047 MiB | 272 ms | **122.3 ms** (`enc 55.9 + dec 55.1 + align 2.7`) | **40.9× 实时** (527 tok/s) |
| 5.0 s 中英混排 (`sample_5s_16k.wav`) | `q8` | 655 MiB | 236 ms | **160.2 ms** | **31.2× 实时** (487 tok/s) |
| 5.0 s 中英混排 (`sample_5s_16k.wav`) | `q4` | 446 MiB | 254 ms | **148.4 ms** | **33.7× 实时** (628 tok/s) |
| 5.0 s 单编码双解码 (`dual`: V+C+对齐) | `bf16` | 1,047 MiB | 272 ms | **156.2 ms** (`enc 40.4 + dec 106.3`) | **32.0× 实时** |
| 5.0 s 无解码器强制对齐 (`align`) | `bf16` | 1,047 MiB | 272 ms | **113.3 ms** (`enc 98.1 + align 3.0`) | **44.1× 实时** |
| 10.0 s 英文口头禅双轨检测 (`dual`) | `bf16` | 1,047 MiB | 272 ms | **754.0 ms**（5/5 口头禅命中，可裁切 1.87 s） | **13.2× 实时** |
| 10.0 s 48 kHz 中文旁白 (`ten_sec.wav`) | `q4` | 446 MiB | 782 ms | **919.9 ms** | **10.9× 实时** |

### 与 PyTorch FP32 CPU 黄金对齐精度

- **Log-Mel 频谱图**：`mean_abs = 5.28e-7`、`max_abs = 1.82e-4`（FP32 级精准一致）。
- **10 ms 词级时间戳**：全部 15 个可对照参考词的中位与最大误差均为 **0.00 s**，并额外修复了官方 Python `convert_tokens_to_string` 丢弃中文 `<0x..>` 字节回退字（“编”“码”）的问题。

## 沙箱与离线 Metal 编译

在禁用 `/usr/bin/xcrun` 的受限沙箱或 CI 中集成 `cohere-transcribe-metal-runtime` 时，可通过以下环境变量直接指定编译器路径：

- `COHERE_TRANSCRIBE_METAL_BIN` — Xcode `metal` 编译器绝对路径
- `COHERE_TRANSCRIBE_METALLIB_BIN` — Xcode `metallib` 链接器绝对路径

Clang 模块缓存已自动隔离在 `$OUT_DIR/metal-module-cache` 下。

## 许可证

MIT — 详见 [LICENSE](LICENSE)。
