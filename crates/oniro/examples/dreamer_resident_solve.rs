//! GPU-resident DreamerV3-style CartPole training on the wedge. Prints the periodic greedy
//! recurrent-evaluation curve: mean episode length from a fresh rollout that carries RSSM GRU state
//! and picks argmax actions. Resident CartPole has no step cap, so solved lanes can reach
//! `eval_steps`; random performance is about 20.
//!
//! The config and training call use `oniro::wedge::solves::{dreamer_resident_solve_config,
//! dreamer_resident_solve_curve}`. The ignored test in `tests/wedge_solves.rs` checks the same
//! evaluation curve.
//!
//! Run: `cargo run -p oniro --features wedge --example dreamer_resident_solve --release`
#![cfg(feature = "wedge")]

use oniro::wedge::solves;
use std::time::Instant;

fn main() -> oniro::Result<()> {
    let config = solves::dreamer_resident_solve_config();

    println!(
        "resident Dreamer on CartPole: {} iters x {} envs x {} rollout_steps, window {}, \
         RSSM hidden {} groups {} classes {}, imag_horizon {}, prefill {} steps",
        config.iterations,
        config.num_envs,
        config.rollout_steps,
        config.window,
        config.rssm.hidden,
        config.rssm.groups,
        config.rssm.classes,
        config.dreamer.imag_horizon,
        config.prefill_steps,
    );
    let t = Instant::now();
    let curve = solves::dreamer_resident_solve_curve()?;
    let secs = t.elapsed().as_secs_f64();

    println!(
        "eval curve (mean greedy-recurrent episode length, every {} iters and the last):",
        config.eval_every
    );
    let evals = (0..config.iterations)
        .filter(|iter| iter.is_multiple_of(config.eval_every) || iter + 1 == config.iterations);
    for (i, (iter, v)) in evals.zip(&curve).enumerate() {
        println!("  eval[{i:>2}] (iter {iter:>3}): {v:>7.1}");
    }
    let first = curve.first().copied().unwrap_or(0.0);
    let last = curve.last().copied().unwrap_or(0.0);
    let best = curve.iter().copied().fold(f32::MIN, f32::max);
    println!("first {first:.1} | best {best:.1} | last {last:.1}  ({secs:.1}s wall)");

    // `wedge_run` checks finiteness and checkpoint creation. This example and the ignored
    // `wedge_solves` test require `best > 100.0`. The best value tolerates variation between
    // rounds; 100 clears the ~20 random baseline and stays below the 512-step `eval_steps`
    // ceiling. Without the threshold, device-window, mask, start-state or update-count
    // regressions could leave the curve near random performance while the run exits successfully.
    assert!(
        best > 100.0,
        "resident Dreamer must LEARN on CartPole: best greedy-recurrent eval {best:.1} is not \
         clear of the ~20 random baseline\ncurve = {curve:?}"
    );
    Ok(())
}
