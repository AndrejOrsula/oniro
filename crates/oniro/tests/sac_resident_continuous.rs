//! Continuous SAC through the GPU-resident Pendulum collector — off-policy max-entropy actor-critic,
//! on-device: a reparameterised tanh-Gaussian actor sampled on-device into a continuous device
//! replay, then a soft twin-Q(s,a) update with auto-α and a Polyak target. Obs never leave the GPU.
//! Asserts the greedy-eval return climbs (learning). Only under `--features wedge`.
#![cfg(feature = "wedge")]

use oniro::sac_continuous::SacConfig;
use oniro::wedge::{self, WgpuResidentPendulum};

#[test]
fn sac_resident_continuous_learns_pendulum() {
    let config = SacConfig {
        iterations: 6000,
        hidden: 128,
        reward_scale: 0.1,
        warmup_steps: 2000,
        updates_per_iter: 4,
        // KEY for the resident regime: the default alpha_lr (3e-4) makes the auto-tuned temperature
        // oscillate under the high-throughput 64-env collection, which oscillates the policy (best
        // ~-465 then degrades). A slower α (1e-4) converges + HOLDS the swing-up.
        alpha_lr: 1e-4,
        eval_every: 300,
        ..SacConfig::default()
    };
    let curve = wedge::train_sac_resident_continuous::<WgpuResidentPendulum>(&config, 64)
        .expect("resident continuous SAC Pendulum training should succeed");
    assert!(!curve.is_empty(), "eval curve must be non-empty");

    let n = curve.len();
    let window = (n / 4).max(1);
    let early: f32 = curve[..window].iter().sum::<f32>() / window as f32;
    let best: f32 = curve.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    println!("resident continuous SAC pendulum greedy-eval curve: {curve:?}");
    println!("early={early:.1} best={best:.1}");

    // With the tuned α, on-device SAC SOLVES Pendulum: the best greedy eval reaches ~-153 (it was
    // ~-173 while the collector still trained a step-cap truncation as a real terminal; the CPU
    // sac_continuous reaches -193). Assert a genuine solve on the (robust) best eval — the greedy-mean
    // metric is per-eval noisy, but the policy demonstrably reaches the solved band.
    assert!(
        best > -350.0,
        "tuned resident continuous SAC should SOLVE Pendulum (best eval ~ -153): best={best:.1}"
    );
    assert!(
        best > early + 500.0,
        "resident continuous SAC should improve markedly: early={early:.1} best={best:.1}"
    );
}
