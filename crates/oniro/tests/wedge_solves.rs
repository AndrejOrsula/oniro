//! Three resident model-based solve tests verify that the agents learn.
//!
//! A NEW file rather than an addition to `wedge_run.rs`: `wedge_run.rs` is the registry-wiring
//! cohort (checkpoint / eval / resume through `oniro::run_training`, every test small and NOT
//! `#[ignore]`d — see its own module docs). These three are minutes-long CONVERGENCE proofs
//! (400/300 iterations x 128/64 envs), the same order of cost as the `#[ignore]`d
//! `oniro_run_dreamer_resident_continuous_updates_fire` at the bottom of `wedge_run.rs` — but
//! unlike that wiring test, all three check learning, not only finite outputs. Giving
//! them their own file keeps `cargo test -p oniro --features wedge --test wedge_run` (no
//! `--ignored`) fast and keeps `--test wedge_solves -- --ignored` a single, clearly-scoped
//! "run the solves" invocation for the release checklist.
//!
//! Each test calls the SAME `oniro::wedge::solves::*` helper its mirroring
//! `examples/*_resident_solve.rs` calls, with the SAME config, against the SAME assert bar —
//! see `crates/oniro/src/wedge/solves.rs` for the shared config + curve producers.
#![cfg(feature = "wedge")]

use oniro::wedge::solves;
use std::sync::{Mutex, MutexGuard, PoisonError};

/// One resident run at a time: a second run in the process is refused with `Busy`.
fn serial() -> MutexGuard<'static, ()> {
    static SERIAL: Mutex<()> = Mutex::new(());
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

#[must_use]
fn best(curve: &[f32]) -> f32 {
    curve.iter().copied().fold(f32::MIN, f32::max)
}

#[test]
#[ignore = "minutes-long convergence proof; see docs/release_checklist.md gpu-resident tier"]
fn tdmpc2_resident_solve_learns_cartpole() {
    let _serial = serial();
    // Mirrors `examples/tdmpc2_resident_solve.rs`'s assert bar exactly: `best` (not `last`) because
    // planned-greedy evals are noisy round-to-round; 100 is a loose floor between the ~20 random
    // baseline and the 512-step `eval_steps` ceiling.
    let curve =
        solves::tdmpc2_resident_solve_curve().expect("valid TD-MPC2 solve config must train");
    let best = best(&curve);
    assert!(
        best > 100.0,
        "resident TD-MPC2 must LEARN on CartPole: best planned-greedy eval {best:.1} is not clear \
         of the ~20 random baseline\ncurve = {curve:?}"
    );
}

#[test]
#[ignore = "minutes-long convergence proof; see docs/release_checklist.md gpu-resident tier"]
fn tdmpc2_resident_continuous_solve_learns_pendulum() {
    let _serial = serial();
    // Mirrors `examples/tdmpc2_resident_continuous_solve.rs`'s assert bar exactly: Pendulum random
    // is ~-1200..-1600 and the solve range is ~-200..-170, so -600 is a floor no random-level
    // policy reaches and a learning run clears long before it converges.
    let curve = solves::tdmpc2_resident_continuous_solve_curve()
        .expect("valid continuous TD-MPC2 solve config must train");
    let best = best(&curve);
    assert!(
        best > -600.0,
        "resident continuous TD-MPC2 must LEARN on Pendulum: best planned-greedy eval return \
         {best:.1} is still at the ~-1200..-1600 random level\ncurve = {curve:?}"
    );
}

#[test]
#[ignore = "minutes-long convergence proof; see docs/release_checklist.md gpu-resident tier"]
fn dreamer_resident_solve_learns_cartpole() {
    let _serial = serial();
    // Matches the check in `examples/dreamer_resident_solve.rs`: compare `best`, not
    // `last` — behaviour learning in imagination is unstable round-to-round, so the final point can
    // land in a dip. 100 is a deliberately loose floor, far clear of the ~20 random baseline and
    // far below the 512-step `eval_steps` ceiling a solved lane reads.
    let curve =
        solves::dreamer_resident_solve_curve().expect("valid Dreamer solve config must train");
    let best = best(&curve);
    assert!(
        best > 100.0,
        "resident Dreamer must LEARN on CartPole: best greedy-recurrent eval {best:.1} is not \
         clear of the ~20 random baseline\ncurve = {curve:?}"
    );
}
