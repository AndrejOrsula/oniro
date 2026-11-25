//! Continuous TD-MPC2 on GPU-resident Pendulum.
//!
//! The MPPI planner samples actions on the host. Observations, latents, the model and Q-values
//! stay on the device. Fresh greedy rollouts report mean raw return. Random policies score about
//! -1600 to -1200. The example and `tests/wedge_solves.rs` use the same curve and require its best
//! return to exceed -600. The solve range is about -200 to -170. Reference scores are -173 for
//! resident SAC and -193 for CPU TD-MPC2.
//!
//! Run: `cargo run -p oniro --features wedge --example tdmpc2_resident_continuous_solve --release`
#![cfg(feature = "wedge")]

use oniro::wedge::solves;
use std::time::Instant;

fn main() -> oniro::Result<()> {
    let config = solves::tdmpc2_resident_continuous_solve_config();

    println!(
        "resident continuous TD-MPC2 on Pendulum: {} iters x {} envs x {} rollout_steps, \
         plan_horizon {}, latent {}, updates/iter {}, prefill {} steps",
        config.iterations,
        config.num_envs,
        config.rollout_steps,
        config.plan_horizon,
        config.latent,
        config.updates_per_iter,
        config.prefill_steps
    );
    let t = Instant::now();
    let curve = solves::tdmpc2_resident_continuous_solve_curve()?;
    let secs = t.elapsed().as_secs_f64();

    println!(
        "eval curve (mean planned-greedy episode return, every {} iters and the last):",
        config.eval_every
    );
    let evals = (0..config.iterations)
        .filter(|iter| iter.is_multiple_of(config.eval_every) || iter + 1 == config.iterations);
    for (i, (iter, v)) in evals.zip(&curve).enumerate() {
        println!("  eval[{i:>2}] (iter {iter:>3}): {v:>9.1}");
    }
    let first = curve.first().copied().unwrap_or(0.0);
    let last = curve.last().copied().unwrap_or(0.0);
    let best = curve.iter().copied().fold(f32::MIN, f32::max);
    let mid = curve.get(curve.len() / 2).copied().unwrap_or(0.0);
    println!(
        "first {first:.1} | mid {mid:.1} | best {best:.1} | last {last:.1}  ({secs:.1}s wall)"
    );

    // This example and the ignored test in `tests/wedge_solves.rs` require `best > -600.0`.
    // Random Pendulum returns are ~−1200..−1600; the solve range is ~−200..−170. The -600
    // threshold distinguishes learning from random performance and catches failure to learn
    // without rejecting a variable final point.
    assert!(
        best > -600.0,
        "resident continuous TD-MPC2 must LEARN on Pendulum: best planned-greedy eval return \
         {best:.1} is still at the ~−1200..−1600 random level\ncurve = {curve:?}"
    );
    Ok(())
}
