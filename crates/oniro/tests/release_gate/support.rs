//! Minimal helper for reading public repository usage docs in tests.

use std::fs;
use std::path::{Path, PathBuf};

#[must_use]
pub(super) fn repo_path(relative: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(relative)
}

#[must_use]
pub(super) fn read_repo_file(relative: &str) -> String {
    fs::read_to_string(repo_path(relative))
        .unwrap_or_else(|error| panic!("expected {relative} to be documented: {error}"))
}
