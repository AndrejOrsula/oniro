//! SAC through the GPU-resident CartPole collector — discrete off-policy max-entropy actor-critic,
//! on-device: categorical actor sampled on-device into the device replay + the exact-expectation
//! update (twin Q(s), auto-α, Polyak target). Obs never leave the GPU. Asserts the greedy-eval
//! curve climbs (learning). Only under `--features wedge`.
#![cfg(feature = "wedge")]

use oniro::sac_continuous::SacConfig;
use oniro::wedge;

#[test]
fn sac_resident_learns_cartpole() {
    let config = SacConfig {
        iterations: 2000,
        hidden: 128,
        warmup_steps: 1000,
        updates_per_iter: 4,
        eval_every: 100,
        ..SacConfig::default()
    };
    let curve = wedge::train_sac_resident(&config, 64)
        .expect("resident SAC CartPole training should succeed");
    assert!(!curve.is_empty(), "eval curve must be non-empty");

    let n = curve.len();
    let window = (n / 4).max(1);
    let early: f32 = curve[..window].iter().sum::<f32>() / window as f32;
    let late: f32 = curve[n - window..].iter().sum::<f32>() / window as f32;
    println!("resident SAC cartpole greedy-eval curve: {curve:?}");
    println!("early={early:.1} late={late:.1}");

    // Random CartPole greedy ~ 20; on-device off-policy SAC drives the mean episode length up.
    assert!(
        late > early + 50.0,
        "resident SAC should improve the CartPole return: early={early:.1} late={late:.1}"
    );
}
