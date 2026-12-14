//! Helpers for tests that need the cached Nano checkpoint.
#![allow(clippy::disallowed_methods)]

use std::path::PathBuf;

/// Directory of the cached `cohere-transcribe-2.0-nano` snapshot (override with
/// `COHERE_TRANSCRIBE_TEST_MODEL`).
///
/// # Panics
/// Panics when no snapshot is available locally; run `cohere-transcribe doctor` or a transcription
/// once to download it.
pub fn cached_nano_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("COHERE_TRANSCRIBE_TEST_MODEL") {
        return PathBuf::from(dir);
    }
    let home = std::env::var_os("HOME").expect("HOME");
    let repo = PathBuf::from(home)
        .join(".cache/huggingface/hub/models--CohereLabs--cohere-transcribe-2.0-nano");
    let revision = std::fs::read_to_string(repo.join("refs/main"))
        .unwrap_or_else(|e| panic!("no cached Nano model at {}: {e}", repo.display()));
    repo.join("snapshots").join(revision.trim())
}
