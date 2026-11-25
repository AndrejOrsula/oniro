//! Short TD-MPC2 run on CartPole. Compare its real-evaluation returns with the
//! ~9 untrained and ~22 random baselines before tuning a full solve.
//! Run: `[TH=<steps>] cargo run --release -p oniro --features gymnasium --example tdmpc2_smoke -- [seed] [full]`
//! `seed` (default 0) is the first argument; `full` anywhere trains the default full-size config
//! instead of the reduced one; `TH` sets the training latent-rollout length (default 1).

use oniro::env::CartPole;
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
    let seed: u64 = parse_or("seed", env::args().skip(1).find(|a| a != "full"), 0)?;

    let full = env::args().any(|a| a == "full");
    // Training latent-rollout length (sweep knob), via the TH env var (default 1).
    let train_horizon: usize = parse_or("TH", env::var("TH").ok(), 1)?;
    let mut config = if full {
        TdMpc2Config {
            seed,
            ..TdMpc2Config::default()
        }
    } else {
        TdMpc2Config {
            seed,
            prefill_episodes: 30,
            rounds: 30,
            episodes_per_round: 2,
            updates_per_round: 15,
            horizon: 4,
            max_episode_steps: 200,
            eval_every: 3,
            eval_episodes: 5,
            ..TdMpc2Config::default()
        }
    };

    config.train_horizon = train_horizon;
    let outcome = tdmpc2::train_tdmpc2(&config, &|seed| CartPole::try_new(seed))?;
    let curve: Vec<f32> = outcome
        .real_returns
        .iter()
        .map(|r| (r * 10.0).round() / 10.0)
        .collect();
    let n = outcome.real_returns.len();
    let tail = &outcome.real_returns[n.saturating_sub(3)..];
    let tail_mean = tail.iter().sum::<f32>() / tail.len().max(1) as f32;
    println!("th={train_horizon} seed={seed} eval_returns={curve:?} tail_mean={tail_mean:.1}");
    Ok(())
}
