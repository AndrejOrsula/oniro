//! GPU-resident TD-MPC2 on CartPole.
//!
//! Fresh greedy rollouts report mean episode length. Random policies last about 20 steps. A
//! solved lane can reach `eval_steps` because resident CartPole has no step cap. The ignored
//! test in `tests/wedge_solves.rs` uses the same `oniro::wedge::solves` helper.
//!
//! Run: `cargo run -p oniro --features wedge --example tdmpc2_resident_solve --release`
#![cfg(feature = "wedge")]

use oniro::wedge::solves;
use std::time::Instant;

fn main() -> oniro::Result<()> {
    let config = solves::tdmpc2_resident_solve_config();

    println!(
        "resident TD-MPC2 on CartPole: {} iters x {} envs x {} rollout_steps, plan_horizon {}, \
         latent {}, prefill {} steps",
        config.iterations,
        config.num_envs,
        config.rollout_steps,
        config.plan_horizon,
        config.latent,
        config.prefill_steps
    );
    let t = Instant::now();
    let curve = solves::tdmpc2_resident_solve_curve()?;
    let secs = t.elapsed().as_secs_f64();

    println!(
        "eval curve (mean planned-greedy episode length, every {} iters and the last):",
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

    // `wedge_run` checks finiteness and checkpoint creation. The ignored test in
    // `tests/wedge_solves.rs` also requires `best > 100.0`; checking the best evaluation
    // tolerates round-to-round noise. The 100 floor separates learning from the ~20 random
    // baseline and stays below the 512-step `eval_steps` ceiling.
    assert!(
        best > 100.0,
        "resident TD-MPC2 must LEARN on CartPole: best planned-greedy eval {best:.1} is not clear \
         of the ~20 random baseline\ncurve = {curve:?}"
    );
    Ok(())
}
