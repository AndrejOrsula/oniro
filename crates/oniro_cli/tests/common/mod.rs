use std::process::Command;

#[must_use]
pub fn oniro() -> Command {
    Command::new(env!("CARGO_BIN_EXE_oniro"))
}
