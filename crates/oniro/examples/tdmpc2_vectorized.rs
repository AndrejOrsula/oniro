//! Compare single-env and vectorized discrete TD-MPC2 on CartPole with the same
//! config and update count. The enumerated MPC planner batches all N environments
//! into one pass (`[N·n_seq]`), reducing per-step encoding, rollout and host argmax
//! transfer costs. Both runs use the single-env greedy planner for evaluation.
//! Random prefill is single-env in both.
//!
//! Run: `cargo run --release -p oniro --features gymnasium --example tdmpc2_vectorized -- [rounds] [num_envs] [seed]`

use std::time::Instant;

use oniro::env::CartPole;
use oniro::tdmpc2;
use oniro::tdmpc2::TdMpc2Config;
use std::env;
use std::str::FromStr;

/// The `i`th argument, or `default` when absent. A malformed value is refused rather than replaced,
/// so a typo cannot run a configuration other than the one asked for.
fn arg<T: FromStr>(i: usize, default: T) -> oniro::Result<T> {
    env::args().nth(i).map_or(Ok(default), |value| {
        value.parse().map_err(|_| {
            oniro::OniroError::InvalidConfig(format!("malformed argument {i}: {value:?}"))
        })
    })
}

#[must_use]
fn best(xs: &[f32]) -> f32 {
    xs.iter().copied().fold(f32::NEG_INFINITY, f32::max)
}

fn main() -> oniro::Result<()> {
    let rounds: usize = arg(1, 40)?;
    let num_envs: usize = arg(2, 8)?;
    let seed: u64 = arg(3, 0)?;
    let config = TdMpc2Config {
        seed,
        rounds,
        prefill_episodes: 8,
        episodes_per_round: 2,
        updates_per_round: 8,
        horizon: 3,
        batch_size: 32,
        max_episode_steps: 200,
        eval_every: rounds, // one eval near the end — keep the timed section collection-bound
        eval_episodes: 2,
        ..TdMpc2Config::default()
    };

    println!("== CartPole TD-MPC2 comparison ({rounds} rounds) ==");

    let t = Instant::now();
    let single = tdmpc2::train_tdmpc2(&config, &|s| CartPole::try_new(s))?;
    let single_s = t.elapsed().as_secs_f64();
    println!(
        "single-env       wall={single_s:6.2}s  best_eval={:6.1}",
        best(&single.real_returns)
    );

    let t = Instant::now();
    let vectorized = tdmpc2::train_tdmpc2_vectorized(&config, &|s| CartPole::try_new(s), num_envs)?;
    let vectorized_s = t.elapsed().as_secs_f64();
    println!(
        "vectorized (N={num_envs})   wall={vectorized_s:6.2}s  best_eval={:6.1}",
        best(&vectorized.real_returns)
    );

    let speedup = if vectorized_s > 0.0 {
        single_s / vectorized_s
    } else {
        f64::NAN
    };
    println!("collection speedup = {speedup:.2}x  (same #updates; batched enumerated planner)");
    Ok(())
}
