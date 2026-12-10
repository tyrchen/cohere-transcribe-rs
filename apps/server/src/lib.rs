//! HTTP server (OpenAI `/v1/audio/transcriptions` compatible), CutDesk dual-track filler API,
//! 10 ms forced alignment endpoint, SQLite history, and embedded Waveform Studio (`clade:DES-405`).
#![forbid(unsafe_code)]

pub mod actor;
pub mod registry;
pub mod store;

use std::{net::SocketAddr, path::PathBuf, str::FromStr};

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, FromRequest as _, Multipart, Path as AxumPath, Query, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{delete, get, post},
};
use base64::Engine as _;
use cohere_transcribe::{
    Language, TranscribeEngine, TranscribeOptions, TranscriptMode, format_srt, format_vtt,
};
use serde::{Deserialize, Serialize};
use tower_http::{
    cors::{Any, CorsLayer},
    trace::TraceLayer,
};
use tracing::{info, warn};

use crate::{actor::EngineActor, registry::EndpointRegistryGuard, store::HistoryStore};

/// Embedded production Studio static assets (built from `apps/web` into `apps/server/assets`).
#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
mod studio_assets {
    use rust_embed::Embed;

    #[derive(Embed)]
    #[folder = "assets"]
    pub(super) struct Assets;
}

/// Configuration for running the HTTP server.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Listen host (default `127.0.0.1`).
    pub host: String,
    /// Listen port (default `8788`).
    pub port: u16,
    /// SQLite history database path (defaults to `~/.cache/cohere-transcribe/studio.db`).
    pub db_path: Option<PathBuf>,
    /// Maximum upload body size in MiB (default `128`).
    pub max_upload_mib: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_owned(),
            port: 8788,
            db_path: None,
            max_upload_mib: 128,
        }
    }
}

#[derive(Clone)]
struct AppState {
    actor: EngineActor,
    store: HistoryStore,
}

/// Builds the Axum [`Router`] for embedding or testing.
pub fn build_router(actor: EngineActor, store: HistoryStore, max_upload_mib: usize) -> Router {
    let state = AppState { actor, store };
    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    Router::new()
        .route("/health", get(handle_health))
        .route("/v1/models", get(handle_models))
        .route(
            "/v1/audio/transcriptions",
            post(handle_openai_transcriptions),
        )
        .route("/v1/transcribe", post(handle_transcribe))
        .route("/v1/transcribe/dual", post(handle_transcribe_dual))
        .route("/v1/align", post(handle_align))
        .route("/v1/history", get(handle_history_list))
        .route("/v1/history/{id}", get(handle_history_get))
        .route("/v1/history/{id}", delete(handle_history_delete))
        .fallback(serve_studio_asset)
        .layer(DefaultBodyLimit::max(max_upload_mib * 1024 * 1024))
        .layer(cors)
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

/// Starts the HTTP + embedded Waveform Studio server until Ctrl-C.
///
/// # Errors
/// Returns an error if the database cannot be opened or the TCP socket cannot be bound.
pub async fn serve(engine: TranscribeEngine, cfg: ServerConfig) -> anyhow::Result<()> {
    let db_path = cfg.db_path.unwrap_or_else(HistoryStore::default_path);
    let store = HistoryStore::open(&db_path).map_err(|e| anyhow::anyhow!(e))?;
    let model_id = engine.model_id().to_owned();
    let precision = engine.precision().as_str().to_owned();
    let actor = EngineActor::spawn(engine);
    let router = build_router(actor, store, cfg.max_upload_mib);

    let addr: SocketAddr = format!("{}:{}", cfg.host, cfg.port).parse()?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    let bound_addr = listener.local_addr()?;
    let _registry_guard = match EndpointRegistryGuard::register(bound_addr, model_id, precision)
        .await
    {
        Ok(guard) => {
            info!(path = %guard.path().display(), "Registered runtime endpoint");
            Some(guard)
        }
        Err(err) => {
            warn!(%err, "Failed to register runtime endpoint; continuing without registry file");
            None
        }
    };
    info!(%bound_addr, "Cohere Transcribe Studio listening");

    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sigterm) => {
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {}
                    _ = sigterm.recv() => {}
                }
            }
            Err(_) => {
                let _ = tokio::signal::ctrl_c().await;
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

fn api_error(status: StatusCode, msg: impl Into<String>) -> Response {
    let body = serde_json::json!({
        "error": {
            "message": msg.into(),
            "type": "invalid_request_error",
        }
    });
    (status, Json(body)).into_response()
}

async fn handle_health(State(state): State<AppState>) -> Response {
    match state.actor.health().await {
        Ok(info) => (StatusCode::OK, Json(info)).into_response(),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn handle_models(State(state): State<AppState>) -> Response {
    match state.actor.health().await {
        Ok(info) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "object": "list",
                "data": [{
                    "id": info.model,
                    "object": "model",
                    "owned_by": "CohereLabs",
                    "precision": info.precision,
                    "device": info.device,
                }]
            })),
        )
            .into_response(),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

fn ext_from_filename(name: &str) -> Option<String> {
    std::path::Path::new(name)
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
}

struct ParsedMultipartAudio {
    bytes: Vec<u8>,
    filename: String,
    language: Language,
    mode: TranscriptMode,
    timestamps: bool,
    response_format: String,
    reference_text: Option<String>,
}

async fn parse_multipart_audio(mut mp: Multipart) -> Result<ParsedMultipartAudio, String> {
    let mut bytes: Option<Vec<u8>> = None;
    let mut filename = "audio.wav".to_owned();
    let mut language = Language::Auto;
    let mut mode = TranscriptMode::Verbatim;
    let mut timestamps = true;
    let mut response_format = "json".to_owned();
    let mut reference_text: Option<String> = None;

    while let Some(field) = mp
        .next_field()
        .await
        .map_err(|e| format!("invalid multipart payload: {e}"))?
    {
        let name = field.name().unwrap_or("").to_owned();
        match name.as_str() {
            "file" | "audio" => {
                if let Some(fname) = field.file_name()
                    && !fname.is_empty()
                {
                    filename = fname.to_owned();
                }
                let data = field
                    .bytes()
                    .await
                    .map_err(|e| format!("failed reading audio upload: {e}"))?;
                bytes = Some(data.to_vec());
            }
            "language" => {
                let v = field.text().await.unwrap_or_default();
                if !v.trim().is_empty() {
                    language = Language::from_str(&v).map_err(|e| e.to_string())?;
                }
            }
            "mode" => {
                let v = field.text().await.unwrap_or_default();
                if !v.trim().is_empty() {
                    mode = TranscriptMode::from_str(&v).map_err(|e| e.to_string())?;
                }
            }
            "timestamps" => {
                let v = field.text().await.unwrap_or_default();
                timestamps =
                    !matches!(v.trim().to_ascii_lowercase().as_str(), "false" | "0" | "no");
            }
            "response_format" => {
                let v = field.text().await.unwrap_or_default();
                if !v.trim().is_empty() {
                    response_format = v.trim().to_ascii_lowercase();
                }
            }
            "text" | "reference_text" => {
                let v = field.text().await.unwrap_or_default();
                if !v.trim().is_empty() {
                    reference_text = Some(v);
                }
            }
            _ => {
                let _ = field.bytes().await;
            }
        }
    }

    let bytes = bytes.ok_or_else(|| "missing 'file' multipart audio field".to_owned())?;
    if bytes.is_empty() {
        return Err("uploaded audio file is empty".to_owned());
    }
    Ok(ParsedMultipartAudio {
        bytes,
        filename,
        language,
        mode,
        timestamps,
        response_format,
        reference_text,
    })
}

/// OpenAI Whisper API compatible endpoint: `POST /v1/audio/transcriptions`.
///
/// Supports `response_format` of `json`, `verbose_json`, `text`, `srt`, and `vtt`.
async fn handle_openai_transcriptions(State(state): State<AppState>, mp: Multipart) -> Response {
    let parsed = match parse_multipart_audio(mp).await {
        Ok(p) => p,
        Err(e) => return api_error(StatusCode::BAD_REQUEST, e),
    };
    let ext = ext_from_filename(&parsed.filename);
    let mut opts = TranscribeOptions::default();
    opts.language = parsed.language;
    opts.mode = parsed.mode;
    opts.timestamps = parsed.timestamps
        || matches!(
            parsed.response_format.as_str(),
            "verbose_json" | "srt" | "vtt"
        );

    let res = match state.actor.transcribe(parsed.bytes, ext, opts).await {
        Ok(r) => r,
        Err(e) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    };

    if let Ok(payload) = serde_json::to_value(&res) {
        let _ = state.store.insert(
            "transcribe",
            &parsed.filename,
            res.language.as_str(),
            res.metrics.audio_duration_s,
            &res.text,
            0,
            res.metrics.realtime_factor,
            &payload,
        );
    }

    let no_space = res.language.is_no_space()
        || (res.language == Language::Auto
            && cohere_transcribe_core::is_cjk_or_kana_script(&res.text));

    match parsed.response_format.as_str() {
        "text" => (StatusCode::OK, res.text).into_response(),
        "srt" => (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "application/x-subrip; charset=utf-8")],
            format_srt(&res.words, no_space),
        )
            .into_response(),
        "vtt" => (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "text/vtt; charset=utf-8")],
            format_vtt(&res.words, no_space),
        )
            .into_response(),
        "verbose_json" => (
            StatusCode::OK,
            Json(serde_json::json!({
                "task": "transcribe",
                "language": res.language.as_str(),
                "duration": res.metrics.audio_duration_s,
                "text": res.text,
                "words": res.words.iter().map(|w| serde_json::json!({
                    "word": w.text,
                    "start": w.start,
                    "end": w.end,
                })).collect::<Vec<_>>(),
                "metrics": res.metrics,
            })),
        )
            .into_response(),
        _ => (
            StatusCode::OK,
            Json(serde_json::json!({
                "text": res.text,
            })),
        )
            .into_response(),
    }
}

/// JSON request alternative for `/v1/transcribe`, `/v1/transcribe/dual`, and `/v1/align`.
#[derive(Debug, Deserialize)]
struct Base64AudioRequest {
    audio_base64: String,
    #[serde(default = "default_filename")]
    filename: String,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default = "default_true")]
    timestamps: bool,
    #[serde(default)]
    text: Option<String>,
}

fn default_filename() -> String {
    "audio.wav".to_owned()
}

const fn default_true() -> bool {
    true
}

fn decode_b64_req(req: Base64AudioRequest) -> Result<ParsedMultipartAudio, String> {
    let raw = req
        .audio_base64
        .split_once(",")
        .map_or(req.audio_base64.as_str(), |(_, rhs)| rhs);
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(raw.trim())
        .map_err(|e| format!("invalid base64 audio: {e}"))?;
    let language = match req.language.as_deref() {
        Some(l) if !l.trim().is_empty() => Language::from_str(l).map_err(|e| e.to_string())?,
        _ => Language::Auto,
    };
    let mode = match req.mode.as_deref() {
        Some(m) if !m.trim().is_empty() => {
            TranscriptMode::from_str(m).map_err(|e| e.to_string())?
        }
        _ => TranscriptMode::Verbatim,
    };
    Ok(ParsedMultipartAudio {
        bytes,
        filename: req.filename,
        language,
        mode,
        timestamps: req.timestamps,
        response_format: "json".to_owned(),
        reference_text: req.text,
    })
}

async fn extract_audio_payload(
    headers: &HeaderMap,
    req: axum::extract::Request,
) -> Result<ParsedMultipartAudio, String> {
    let is_json = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.to_ascii_lowercase().contains("application/json"));
    if is_json {
        let Json(body) = Json::<Base64AudioRequest>::from_request(req, &())
            .await
            .map_err(|e| format!("invalid JSON request: {e}"))?;
        decode_b64_req(body)
    } else {
        let mp = Multipart::from_request(req, &())
            .await
            .map_err(|e| format!("invalid multipart request: {e}"))?;
        parse_multipart_audio(mp).await
    }
}

async fn handle_transcribe(
    State(state): State<AppState>,
    headers: HeaderMap,
    req: axum::extract::Request,
) -> Response {
    let parsed = match extract_audio_payload(&headers, req).await {
        Ok(p) => p,
        Err(e) => return api_error(StatusCode::BAD_REQUEST, e),
    };
    let ext = ext_from_filename(&parsed.filename);
    let mut opts = TranscribeOptions::default();
    opts.language = parsed.language;
    opts.mode = parsed.mode;
    opts.timestamps = parsed.timestamps;

    let res = match state.actor.transcribe(parsed.bytes, ext, opts).await {
        Ok(r) => r,
        Err(e) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    };
    let mut history_id = None;
    if let Ok(payload) = serde_json::to_value(&res) {
        history_id = state
            .store
            .insert(
                "transcribe",
                &parsed.filename,
                res.language.as_str(),
                res.metrics.audio_duration_s,
                &res.text,
                0,
                res.metrics.realtime_factor,
                &payload,
            )
            .ok();
    }
    (
        StatusCode::OK,
        Json(serde_json::json!({
            "id": history_id,
            "result": res,
        })),
    )
        .into_response()
}

async fn handle_transcribe_dual(
    State(state): State<AppState>,
    headers: HeaderMap,
    req: axum::extract::Request,
) -> Response {
    let parsed = match extract_audio_payload(&headers, req).await {
        Ok(p) => p,
        Err(e) => return api_error(StatusCode::BAD_REQUEST, e),
    };
    let ext = ext_from_filename(&parsed.filename);
    let res = match state
        .actor
        .transcribe_dual(parsed.bytes, ext, parsed.language, parsed.timestamps)
        .await
    {
        Ok(r) => r,
        Err(e) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    };
    let mut history_id = None;
    if let Ok(payload) = serde_json::to_value(&res) {
        history_id = state
            .store
            .insert(
                "dual",
                &parsed.filename,
                res.language.as_str(),
                res.metrics.audio_duration_s,
                &res.clean,
                res.fillers.len(),
                res.metrics.realtime_factor,
                &payload,
            )
            .ok();
    }
    (
        StatusCode::OK,
        Json(serde_json::json!({
            "id": history_id,
            "result": res,
        })),
    )
        .into_response()
}

async fn handle_align(
    State(state): State<AppState>,
    headers: HeaderMap,
    req: axum::extract::Request,
) -> Response {
    let parsed = match extract_audio_payload(&headers, req).await {
        Ok(p) => p,
        Err(e) => return api_error(StatusCode::BAD_REQUEST, e),
    };
    let Some(ref_text) = parsed.reference_text else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "missing 'text' field with reference transcript to align",
        );
    };
    let ext = ext_from_filename(&parsed.filename);
    let res = match state
        .actor
        .align(parsed.bytes, ext, ref_text, parsed.language)
        .await
    {
        Ok(r) => r,
        Err(e) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    };
    let mut history_id = None;
    if let Ok(payload) = serde_json::to_value(&res) {
        history_id = state
            .store
            .insert(
                "align",
                &parsed.filename,
                parsed.language.as_str(),
                res.metrics.audio_duration_s,
                &res.text,
                0,
                res.metrics.realtime_factor,
                &payload,
            )
            .ok();
    }
    (
        StatusCode::OK,
        Json(serde_json::json!({
            "id": history_id,
            "result": res,
        })),
    )
        .into_response()
}

#[derive(Debug, Deserialize)]
struct HistoryQuery {
    #[serde(default = "default_limit")]
    limit: usize,
}

const fn default_limit() -> usize {
    50
}

#[derive(Debug, Serialize)]
struct HistoryListResponse {
    items: Vec<store::HistorySummary>,
}

async fn handle_history_list(
    State(state): State<AppState>,
    Query(q): Query<HistoryQuery>,
) -> Response {
    match state.store.list(q.limit.clamp(1, 200)) {
        Ok(items) => (StatusCode::OK, Json(HistoryListResponse { items })).into_response(),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn handle_history_get(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    match state.store.get(&id) {
        Ok(Some(rec)) => (StatusCode::OK, Json(rec)).into_response(),
        Ok(None) => api_error(StatusCode::NOT_FOUND, format!("history {id} not found")),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn handle_history_delete(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    match state.store.delete(&id) {
        Ok(true) => (StatusCode::OK, Json(serde_json::json!({ "deleted": id }))).into_response(),
        Ok(false) => api_error(StatusCode::NOT_FOUND, format!("history {id} not found")),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn serve_studio_asset(uri: axum::http::Uri) -> Response {
    let raw_path = uri.path().trim_start_matches('/');
    let path = if raw_path.is_empty() {
        "index.html"
    } else {
        raw_path
    };

    if let Some(file) = studio_assets::Assets::get(path) {
        let mime = mime_guess::from_path(path).first_or_octet_stream();
        return (
            StatusCode::OK,
            [(header::CONTENT_TYPE, mime.as_ref().to_owned())],
            file.data.into_owned(),
        )
            .into_response();
    }

    if let Some(index) = studio_assets::Assets::get("index.html") {
        return (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "text/html; charset=utf-8".to_owned())],
            index.data.into_owned(),
        )
            .into_response();
    }

    (StatusCode::NOT_FOUND, "Studio assets not built").into_response()
}
