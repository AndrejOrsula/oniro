//! Short TD-MPC2 run on pixel CartPole with 16×16 images and a 2-frame stack
//! (512-dimensional observations). Compare real-evaluation returns with the ~9
//! untrained and ~22 random baselines.
//! Run: `cargo run --release -p oniro --features gymnasium --example tdmpc2_pixel -- [seed]`

use oniro::env::PixelCartPole;
use oniro::tdmpc2;
use oniro::tdmpc2::TdMpc2Config;
use std::env;
use std::str::FromStr;

/// `raw` parsed, or `default` when absent. A malformed value is refused rather than replaced, so a
/// typo cannot train a configuration other than the one asked for.
fn parse_or<T: FromStr>(name: &str, raw: Option<String>, default: T) -> oniro::Result<T> {
    raw.map_or(Ok(default), |value| {
        value
            .parse()
            .map_err(|_| oniro::OniroError::InvalidConfig(format!("malformed {name}: {value:?}")))
    })
}

fn main() -> oniro::Result<()> {
    let seed: u64 = parse_or("seed", env::args().nth(1), 0)?;
    let rounds: usize = parse_or("ROUNDS", env::var("ROUNDS").ok(), 40)?;

    let config = TdMpc2Config {
        seed,
        // Convolutional encoder over the 2×16×16 stacked image observation.
        pixel: Some((2, 16, 16)),
        // More capacity and training than the vector-observation run (512-dim pixels).
        hidden: 256,
        prefill_episodes: 40,
        rounds,
        episodes_per_round: 2,
        updates_per_round: 20,
        horizon: 4,
        max_episode_steps: 200,
        eval_every: 3,
        eval_episodes: 5,
        ..TdMpc2Config::default()
    };

    let outcome = tdmpc2::train_tdmpc2(&config, &|s| PixelCartPole::try_new(s))?;
    let curve: Vec<f32> = outcome
        .real_returns
        .iter()
        .map(|r| (r * 10.0).round() / 10.0)
        .collect();
    let n = outcome.real_returns.len();
    let tail = &outcome.real_returns[n.saturating_sub(3)..];
    let tail_mean = tail.iter().sum::<f32>() / tail.len().max(1) as f32;
    println!("seed={seed} pixel eval_returns={curve:?} tail_mean={tail_mean:.1}");
    Ok(())
}
