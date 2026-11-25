//! Train agents, evaluate runs, export policies, and estimate replay memory with `oniro`.
//! Use `--json` for versioned machine-readable results.

use std::process::ExitCode;
mod cli;
mod protocol;

fn main() -> ExitCode {
    let outcome = {
        // Dropped after `run` returns, or while a panic unwinds out of it: after every
        // operation's devices are dropped, and before an error is reported.
        let _release = cli::GpuRelease;
        cli::run()
    };
    // `Display`, not `Debug`: a TOML error's `Debug` form repeats the whole input.
    outcome.unwrap_or_else(|error| {
        eprintln!("error: {error}");
        ExitCode::FAILURE
    })
}
