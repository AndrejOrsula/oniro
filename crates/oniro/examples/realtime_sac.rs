//! Real-time async online-learning SAC on CartPole — the decoupled actor/learner loop run long
//! enough to show BOTH halves of the thesis at once:
//!   1. **It learns online.** The actor's per-episode returns climb from ~random toward the solve
//!      cap (500) as the learner's freshly-trained weights sync into the control loop, and the
//!      final greedy eval lands near solved.
//!   2. **The learner never stalls the actor.** The actor is PACED at a fixed control rate; its
//!      per-tick COMPUTE (weight pickup + inference + env step + send) stays far under the tick
//!      period even while the learner runs full-tilt gradient updates on the other thread — so
//!      almost no tick's compute overruns its period. That is the real-time decouple, on one
//!      machine.
//!
//! Run: `cargo run -p oniro --example realtime_sac --release`
#![cfg(feature = "gymnasium")]

use oniro::env::CartPole;
use oniro::realtime;
use oniro::realtime::RealtimeConfig;
use oniro::sac_continuous::SacConfig;
use std::time::Instant;

#[must_use]
fn windowed_means(returns: &[f32], windows: usize) -> Vec<(usize, f32)> {
    if returns.is_empty() || windows == 0 {
        return Vec::new();
    }
    let per = returns.len().div_ceil(windows);
    returns
        .chunks(per)
        .enumerate()
        .map(|(i, chunk)| {
            let mean = chunk.iter().sum::<f32>() / chunk.len() as f32;
            (i * per, mean)
        })
        .collect()
}

#[expect(
    clippy::cast_sign_loss,
    reason = "The plotted bar count is float-derived; this preserves saturating float-to-usize behavior for negative, non-finite, or oversized means."
)]
fn main() {
    let sac = SacConfig {
        hidden: 128,
        warmup_steps: 1_000,
        batch_size: 256,
        replay_cap: 100_000,
        reward_scale: 1.0,
        eval_max_steps: 500,
        ..SacConfig::default()
    };
    let tick_hz = 500.0_f32;
    let config = RealtimeConfig {
        sac,
        actor_steps: 30_000,
        tick_hz: Some(tick_hz),
        update_to_data_ratio: 1.0,
        weight_sync_every: 50,
        queue_cap: 2_048,
        eval_episodes: 10,
        seed: 0,
    };

    println!(
        "real-time async SAC on CartPole: actor {} ticks @ {} Hz (period {:.2} ms), \
         update:data ratio {}, weight-sync every {} updates",
        config.actor_steps,
        tick_hz,
        1e3 / tick_hz,
        config.update_to_data_ratio,
        config.weight_sync_every
    );

    let t = Instant::now();
    let outcome = realtime::train_realtime_sac(&config, &|seed| CartPole::try_new(seed))
        .expect("realtime run");
    let secs = t.elapsed().as_secs_f64();

    println!("\nonline actor returns (windowed mean — the learning curve):");
    for (start, mean) in windowed_means(&outcome.actor.returns, 12) {
        let bar = "#".repeat((mean / 500.0 * 40.0).round() as usize);
        println!("  step {start:>6}: {mean:>6.1}  {bar}");
    }

    let a = &outcome.actor;
    let period_ms = a.tick_period.as_ref().map_or(0.0, |p| p.mean_us / 1e3);
    println!(
        "\nreal-time budget (paced @ {:.2} ms/tick):\n  \
         tick COMPUTE  mean {:.1} us | p99 {:.1} us | max {:.1} us\n  \
         realized period mean {:.3} ms | compute overruns {}/{} | dropped transitions {}",
        1e3 / tick_hz,
        a.tick_compute.mean_us,
        a.tick_compute.p99_us,
        a.tick_compute.max_us,
        period_ms,
        a.missed_deadlines,
        a.steps,
        a.dropped,
    );

    let l = &outcome.learner;
    println!(
        "\nlearner: {} updates over {} received transitions ({} weight publishes), last critic loss {:.4}",
        l.updates, l.received, l.publishes, l.last_critic_loss
    );

    let eval_mean = if outcome.final_eval.is_empty() {
        0.0
    } else {
        outcome.final_eval.iter().sum::<f32>() / outcome.final_eval.len() as f32
    };
    let first = outcome.actor.returns.first().copied().unwrap_or(0.0);
    let best = outcome
        .actor
        .returns
        .iter()
        .copied()
        .fold(f32::MIN, f32::max);
    println!(
        "\nfirst online return {first:.1} | best online {best:.1} | final greedy eval mean {eval_mean:.1} (CartPole solve = 500)  ({secs:.1}s wall)"
    );
}
