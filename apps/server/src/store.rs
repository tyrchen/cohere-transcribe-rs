//! Persistent SQLite history store for Studio transcriptions, dual diffs, and alignments.
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};

use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// Summary row for listing history in the Studio sidebar.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HistorySummary {
    /// Unique record ID.
    pub id: String,
    /// Unix epoch timestamp in seconds.
    pub created_at: i64,
    /// Kind (`"transcribe"`, `"dual"`, or `"align"`).
    pub kind: String,
    /// Uploaded or sample filename.
    pub filename: String,
    /// Language code.
    pub language: String,
    /// Audio duration in seconds.
    pub audio_duration_s: f64,
    /// Preview text snippet.
    pub preview: String,
    /// Number of filler spans (for `"dual"` records).
    pub filler_count: usize,
    /// Real-time factor (`audio_s / wall_s`).
    pub realtime_factor: f64,
}

/// Full stored history entry including serialized JSON result payload.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HistoryRecord {
    /// Summary metadata.
    #[serde(flatten)]
    pub summary: HistorySummary,
    /// Full result JSON (`TranscribeResult`, `DualTranscribeResult`, or `AlignResult`).
    pub payload: serde_json::Value,
}

/// Thread-safe SQLite history store (`~/.cache/cohere-transcribe/studio.db`).
#[derive(Clone)]
pub struct HistoryStore {
    conn: Arc<Mutex<Connection>>,
}

impl std::fmt::Debug for HistoryStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HistoryStore").finish_non_exhaustive()
    }
}

impl HistoryStore {
    /// Returns the default database path (`~/.cache/cohere-transcribe/studio.db`).
    #[must_use]
    pub fn default_path() -> PathBuf {
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_owned());
        PathBuf::from(home)
            .join(".cache")
            .join("cohere-transcribe")
            .join("studio.db")
    }

    /// Opens or initializes the SQLite database at `path`.
    ///
    /// # Errors
    /// Returns an error if the parent directory cannot be created or SQLite initialization fails.
    pub fn open(path: &Path) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
        }
        let conn = Connection::open(path)
            .map_err(|e| format!("failed to open sqlite {}: {e}", path.display()))?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             CREATE TABLE IF NOT EXISTS history (
                 id TEXT PRIMARY KEY,
                 created_at INTEGER NOT NULL,
                 kind TEXT NOT NULL,
                 filename TEXT NOT NULL,
                 language TEXT NOT NULL,
                 audio_duration_s REAL NOT NULL,
                 preview TEXT NOT NULL,
                 filler_count INTEGER NOT NULL DEFAULT 0,
                 realtime_factor REAL NOT NULL DEFAULT 0.0,
                 payload_json TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_history_created ON history(created_at DESC);",
        )
        .map_err(|e| format!("failed to initialize history schema: {e}"))?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    /// Inserts a new history record and returns its generated UUID.
    ///
    /// # Errors
    /// Returns an error if SQLite insertion fails.
    #[allow(clippy::too_many_arguments)]
    pub fn insert(
        &self,
        kind: &str,
        filename: &str,
        language: &str,
        audio_duration_s: f64,
        preview: &str,
        filler_count: usize,
        realtime_factor: f64,
        payload: &serde_json::Value,
    ) -> Result<String, String> {
        let id = Uuid::new_v4().to_string();
        let created_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs() as i64);
        let preview_trunc: String = preview.chars().take(180).collect();
        let payload_json =
            serde_json::to_string(payload).map_err(|e| format!("serialize error: {e}"))?;
        let guard = self
            .conn
            .lock()
            .map_err(|_| "history db lock poisoned".to_owned())?;
        guard
            .execute(
                "INSERT INTO history (id, created_at, kind, filename, language, audio_duration_s, \
                 preview, filler_count, realtime_factor, payload_json)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                params![
                    id,
                    created_at,
                    kind,
                    filename,
                    language,
                    audio_duration_s,
                    preview_trunc,
                    filler_count as i64,
                    realtime_factor,
                    payload_json
                ],
            )
            .map_err(|e| format!("sqlite insert error: {e}"))?;
        Ok(id)
    }

    /// Lists up to `limit` most recent history summaries.
    ///
    /// # Errors
    /// Returns an error if SQLite query fails.
    pub fn list(&self, limit: usize) -> Result<Vec<HistorySummary>, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "history db lock poisoned".to_owned())?;
        let mut stmt = guard
            .prepare(
                "SELECT id, created_at, kind, filename, language, audio_duration_s, preview, \
                 filler_count, realtime_factor
                 FROM history ORDER BY created_at DESC LIMIT ?1",
            )
            .map_err(|e| format!("sqlite prepare error: {e}"))?;
        let rows = stmt
            .query_map(params![limit as i64], |r| {
                Ok(HistorySummary {
                    id: r.get(0)?,
                    created_at: r.get(1)?,
                    kind: r.get(2)?,
                    filename: r.get(3)?,
                    language: r.get(4)?,
                    audio_duration_s: r.get(5)?,
                    preview: r.get(6)?,
                    filler_count: r.get::<_, i64>(7)?.max(0) as usize,
                    realtime_factor: r.get(8)?,
                })
            })
            .map_err(|e| format!("sqlite query error: {e}"))?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row.map_err(|e| format!("sqlite row error: {e}"))?);
        }
        Ok(out)
    }

    /// Fetches one full history record by ID.
    ///
    /// # Errors
    /// Returns an error if SQLite query fails.
    pub fn get(&self, id: &str) -> Result<Option<HistoryRecord>, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "history db lock poisoned".to_owned())?;
        let row = guard
            .query_row(
                "SELECT id, created_at, kind, filename, language, audio_duration_s, preview, \
                 filler_count, realtime_factor, payload_json
                 FROM history WHERE id = ?1",
                params![id],
                |r| {
                    let payload_str: String = r.get(9)?;
                    let payload = serde_json::from_str(&payload_str)
                        .unwrap_or_else(|_| serde_json::json!({}));
                    Ok(HistoryRecord {
                        summary: HistorySummary {
                            id: r.get(0)?,
                            created_at: r.get(1)?,
                            kind: r.get(2)?,
                            filename: r.get(3)?,
                            language: r.get(4)?,
                            audio_duration_s: r.get(5)?,
                            preview: r.get(6)?,
                            filler_count: r.get::<_, i64>(7)?.max(0) as usize,
                            realtime_factor: r.get(8)?,
                        },
                        payload,
                    })
                },
            )
            .optional()
            .map_err(|e| format!("sqlite get error: {e}"))?;
        Ok(row)
    }

    /// Deletes one history record by ID, returning `true` if a row was removed.
    ///
    /// # Errors
    /// Returns an error if SQLite delete fails.
    pub fn delete(&self, id: &str) -> Result<bool, String> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| "history db lock poisoned".to_owned())?;
        let affected = guard
            .execute("DELETE FROM history WHERE id = ?1", params![id])
            .map_err(|e| format!("sqlite delete error: {e}"))?;
        Ok(affected > 0)
    }
}
