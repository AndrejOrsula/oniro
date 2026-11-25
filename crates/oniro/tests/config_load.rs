//! Integration checks for bounded and safe loading of public run configurations.

use oniro::RunConfig;
use std::fs;
#[cfg(unix)]
use std::process::Command;

#[test]
fn public_config_load_is_bounded_before_toml_parsing() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("oversize.toml");
    fs::write(&path, vec![b' '; 256 * 1024 + 1]).expect("write oversized fixture");
    let error = RunConfig::load(&path).expect_err("oversized config must be refused");
    assert!(error.to_string().contains("262144-byte read limit"));
}

#[cfg(unix)]
#[test]
fn public_config_load_rejects_symlinks_and_fifos_without_blocking() {
    // Imported by name because a `std::os::unix::fs` module import would hide `std::fs`.
    use std::os::unix::fs::symlink;

    let dir = tempfile::tempdir().expect("tempdir");
    let regular = dir.path().join("regular.toml");
    fs::write(&regular, "").expect("write regular config");
    let link = dir.path().join("linked.toml");
    symlink(&regular, &link).expect("create symlink fixture");
    let message = RunConfig::load(&link)
        .expect_err("config symlink must be refused")
        .to_string();
    assert!(
        message.ends_with("linked.toml must be a regular file, not a symlink"),
        "{message}"
    );
    let message = RunConfig::load(dir.path())
        .expect_err("a directory must be refused")
        .to_string();
    assert!(
        message.ends_with("must be a regular file, not a directory"),
        "{message}"
    );

    let fifo = dir.path().join("config.fifo");
    let status = Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .expect("run mkfifo");
    assert!(status.success(), "mkfifo fixture creation failed");
    let message = RunConfig::load(&fifo)
        .expect_err("FIFO config must be refused")
        .to_string();
    assert!(
        message.ends_with("must be a regular file, not a special file"),
        "{message}"
    );
}
