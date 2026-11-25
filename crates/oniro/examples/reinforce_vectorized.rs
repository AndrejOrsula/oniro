//! Compare single-env and vectorized REINFORCE on CartPole with the same learning
//! rule and update count. The vectorized path selects all N actions in one batched
//! policy forward pass, reducing host↔device transfers. CPU gains are modest with
//! a tiny MLP; larger models, batches and GPU runs benefit more.
//!
//! Run: `cargo run --release -p oniro --features gymnasium --example reinforce_vectorized -- [iterations] [num_envs] [seed]`

use std::time::Instant;

use oniro::env::CartPole;
use oniro::reinforce;
use oniro::reinforce::ReinforceConfig;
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
fn tail_mean(xs: &[f32], n: usize) -> f32 {
    let tail = &xs[xs.len().saturating_sub(n)..];
    tail.iter().sum::<f32>() / tail.len().max(1) as f32
}

fn main() -> oniro::Result<()> {
    let iterations: usize = arg(1, 120)?;
    let num_envs: usize = arg(2, 8)?;
    let seed: u64 = arg(3, 0)?;
    let config = ReinforceConfig {
        seed,
        iterations,
        ..ReinforceConfig::default()
    };

    println!("== CartPole REINFORCE comparison ({iterations} updates) ==");

    let t = Instant::now();
    let single = reinforce::train_reinforce(&config, &|s| CartPole::try_new(s))?;
    let single_s = t.elapsed().as_secs_f64();
    println!(
        "single-env       wall={single_s:6.2}s  final_return={:6.1}",
        tail_mean(&single.mean_returns, 5)
    );

    let t = Instant::now();
    let vectorized =
        reinforce::train_reinforce_vectorized(&config, &|s| CartPole::try_new(s), num_envs)?;
    let vectorized_s = t.elapsed().as_secs_f64();
    println!(
        "vectorized (N={num_envs})   wall={vectorized_s:6.2}s  final_return={:6.1}",
        tail_mean(&vectorized.mean_returns, 5)
    );

    let speedup = if vectorized_s > 0.0 {
        single_s / vectorized_s
    } else {
        f64::NAN
    };
    println!("collection speedup = {speedup:.2}x  (same #updates; both should learn)");
    Ok(())
}
