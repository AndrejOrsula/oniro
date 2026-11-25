//! PPO through the GPU-resident CartPole collector — on-policy actor-critic with obs kept
//! device-resident through collection AND the clipped update (only scalars sync to host for GAE).
//! Asserts the mean completed-episode return climbs (learning). Only under `--features wedge`.
#![cfg(feature = "wedge")]

use oniro::ppo::PpoConfig;
use oniro::wedge;

#[test]
fn ppo_resident_learns_cartpole() {
    let config = PpoConfig {
        iterations: 100,
        rollout_steps: 128,
        hidden: 64,
        ..PpoConfig::default()
    };
    let curve = wedge::train_ppo_resident(&config, 64)
        .expect("resident PPO CartPole training should succeed");
    assert!(!curve.is_empty(), "curve must be non-empty");

    let n = curve.len();
    let window = (n / 5).max(1);
    let early: f32 = curve[..window].iter().sum::<f32>() / window as f32;
    let late: f32 = curve[n - window..].iter().sum::<f32>() / window as f32;
    println!("resident PPO cartpole curve: {curve:?}");
    println!("early={early:.1} late={late:.1}");

    // Random CartPole ~ 20 steps; on-device PPO drives the mean episode length up markedly.
    assert!(
        late > early + 30.0,
        "resident PPO should improve the CartPole return: early={early:.1} late={late:.1}"
    );
}
