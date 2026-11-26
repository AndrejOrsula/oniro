//! End-to-end tests of the `oniro-tune` binary.
//!
//! The tests without `#[ignore]` never train: they cover the CLI surface, validation, refusals and
//! the worker protocol, and run anywhere. The `#[ignore]`d tests train and evaluate real Oniro
//! runs (tiny CPU PPO on CartPole) and belong on a runtime host:
//!
//! ```bash
//! cargo test --locked --offline -- --ignored --test-threads=1
//! ```
//!
//! They hold Oniro's process-wide runtime lease in-process or per worker, so run them serially.

use oniro_tuning::space;
// `kill_process` by name: a `process::` prefix would read as the `std::process` imported here.
#[cfg(unix)]
use rustix::process::{Pid, Signal, kill_process};
use serde_json::Value;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};
use std::{env, fs, thread};

const BIN: &str = env!("CARGO_BIN_EXE_oniro-tune");

#[must_use]
fn spaces() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("spaces")
}

#[must_use]
fn oniro_tune(args: &[&str]) -> Output {
    Command::new(BIN)
        .args(args)
        .output()
        .expect("oniro-tune starts")
}

#[must_use]
fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

#[must_use]
fn path(path: &Path) -> &str {
    path.to_str().expect("UTF-8 test path")
}

include!("oniro_tune/pure.rs");
include!("oniro_tune/protocol.rs");
include!("oniro_tune/study.rs");
include!("oniro_tune/browser_cells.rs");
