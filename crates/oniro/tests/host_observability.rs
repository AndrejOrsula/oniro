//! Check lifecycle and resource signals delivered to a host through one bridge, including the
//! bridge's one-install and bounded-target guarantees.
//!
//! One test function installs the process-wide `tracing` subscriber once, then checks scenarios
//! sequentially. Separate parallel tests would interfere with the global subscriber and cache.
//!
//! The scenarios cover run admission (`oniro::runtime`) and checkpoint preflight
//! (`oniro::artifacts`). WebGPU device, cancel, restart, and budget signals are tested in the wasm
//! suites in `crates/oniro_web` and `crates/oniro_web_gpu`.
#![cfg(feature = "gymnasium")]

use oniro::{RunConfig, SignalLevel};
use std::mem;
use std::sync::Mutex;

/// One signal the bridge handed the capture sink.
#[derive(Debug)]
struct Captured {
    level: SignalLevel,
    target: String,
    message: String,
}

/// The captured signals. A `static` because the bridge sink is a plain `fn`
/// pointer — deliberately, so the core never has to own or box a host closure.
static CAPTURED: Mutex<Vec<Captured>> = Mutex::new(Vec::new());

fn capture(level: SignalLevel, target: &str, message: &str) {
    CAPTURED
        .lock()
        .expect("capture sink is never poisoned")
        .push(Captured {
            level,
            target: target.to_string(),
            message: message.to_string(),
        });
}

fn drain() -> Vec<Captured> {
    mem::take(&mut *CAPTURED.lock().expect("capture sink is never poisoned"))
}

/// Every target a host may receive from this crate. The bridge's cardinality bound is that this
/// list is CLOSED: targets are static call-site data, never a run-, step-, or episode-derived
/// string, so a host's log index cannot be blown up by running longer.
const ALLOWED_TARGETS: &[&str] = &[
    "oniro::run",
    "oniro::runtime",
    "oniro::artifacts",
    "oniro::webgpu",
    "oniro::world_model",
    // The enumerated discrete planner's budget verdict — one event per planner
    // construction, fields are the config-derived estimate and the two static budgets.
    "oniro::tdmpc2",
];

#[test]
fn one_host_bridge_observes_the_lifecycle_and_resource_signals() {
    // Install the bridge once.
    assert!(
        oniro::install_signal_bridge(SignalLevel::Debug, capture),
        "the first install must connect the host sink"
    );
    assert!(
        !oniro::install_signal_bridge(SignalLevel::Debug, capture),
        "a second install must be refused, not stacked: one subscriber per process"
    );
    drain();

    // Run admission.
    // The process-wide run lease is the single admission chokepoint shared by the CLI, Python, the
    // CPU browser (through `build_step_trainer`) and the GPU browser (through
    // `try_acquire_runtime_lease`). A refusal is the one resource signal every host can hit.
    let held = oniro::try_acquire_runtime_lease().expect("the suite owns the process runtime");
    let refused = oniro::build_step_trainer(&RunConfig::default());
    assert!(
        matches!(refused, Err(oniro::OniroError::Busy)),
        "a second concurrent trainer must still be refused"
    );
    drop(held);
    let pressure = drain();
    assert!(
        pressure.iter().any(
            |Captured {
                 level,
                 target,
                 message,
             }| {
                *level == SignalLevel::Warn
                    && target == "oniro::runtime"
                    && message.contains("run admission refused")
            }
        ),
        "a refused run must reach the host as a warning on `oniro::runtime`, got: {pressure:?}"
    );

    // Checkpoint preflight.
    // Resume verification is the pre-loader preflight: it runs before any run directory is claimed,
    // so a failure here must be observable without leaving state behind.
    let temp_dir = tempfile::tempdir().expect("create private checkpoint fixture directory");
    let missing = temp_dir.path().join("absent-checkpoint");
    let resumed = oniro::run_training_resume(&RunConfig::default(), &missing);
    assert!(
        resumed.is_err(),
        "resuming from an absent checkpoint must fail"
    );
    let preflight = drain();
    assert!(
        preflight.iter().any(
            |Captured {
                 level,
                 target,
                 message,
             }| {
                *level == SignalLevel::Warn
                    && target == "oniro::artifacts"
                    && message.contains("checkpoint preflight failed")
            }
        ),
        "a failed checkpoint preflight must reach the host on `oniro::artifacts`, got: {preflight:?}"
    );
    assert!(
        !missing.exists(),
        "a failed preflight must not leave a run directory behind"
    );

    // Planner memory budget.
    // The enumerated discrete planner's budget is the one resource verdict that is taken inside the
    // core rather than by a host, so it rides this same bridge. `[tdmpc2] horizon = 20` on CartPole
    // sits exactly on the candidate cap (2^20 sequences) and 348 MiB past the plan-table budget,
    // and the refusal reaches the host BEFORE the model, replay or planner tables are built.
    let over_budget = RunConfig::from_toml_str(
        "[run]\nseed = 0\nsteps = 2\n\n[train]\nalgo = \"tdmpc2\"\nenv = \"cartpole\"\n\n\
         [tdmpc2]\nhorizon = 20\n",
    )
    .expect("the planner-budget fixture must parse");
    assert!(
        oniro::build_step_trainer(&over_budget).is_err(),
        "a plan table past the memory budget must not build a trainer"
    );
    let budget = drain();
    assert!(
        budget.iter().any(
            |Captured {
                 level,
                 target,
                 message,
             }| {
                *level == SignalLevel::Warn
                    && target == "oniro::tdmpc2"
                    && message.contains("planner budget refused")
                    && message.contains("364904448")
                    && message.contains("67108864")
            }
        ),
        "a refused planner budget must reach the host on `oniro::tdmpc2` naming the estimate and \
         the budget, got: {budget:?}"
    );

    // Target names must stay within the declared list.
    // Nothing above ran more than a handful of iterations, and every target seen must come from the
    // closed static list.
    let signals = pressure.iter().chain(preflight.iter()).chain(budget.iter());
    for Captured { target, .. } in signals {
        assert!(
            ALLOWED_TARGETS.contains(&target.as_str()),
            "unbounded telemetry target {target:?}: hosts index on target, so it must be static"
        );
    }
}
