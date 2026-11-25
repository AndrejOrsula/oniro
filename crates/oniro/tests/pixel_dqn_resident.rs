//! Pixel DQN through the resident collector: off-policy conv Q-learning from the env's on-device
//! render (DQN-from-pixels, fully GPU-resident). The render's two channels encode position AND a
//! velocity-shifted ghost, so CartPole state is observable from pixels — the conv Q-net can learn
//! it. Asserts the greedy-eval curve climbs (learning), not a specific solve threshold (off-policy
//! conv-from-pixels is slower + noisier than the vector DQN).
#![cfg(feature = "wedge")]

use oniro::wedge::{self, DqnConfig, WgpuResidentCartPole};

#[test]
fn pixel_dqn_resident_learns_cartpole() {
    let config = DqnConfig {
        iterations: 120,
        num_envs: 128,
        collect_steps: 32,
        updates_per_iter: 16,
        batch_size: 128,
        replay_cap: 128 * 128,
        hidden: 128,
        learning_rate: 1e-3,
        eval_num_envs: 128,
        eval_steps: 500,
        seed: 0,
        ..Default::default()
    };
    let curve = wedge::train_dqn_resident_pixel::<WgpuResidentCartPole>(&config)
        .expect("valid CartPole pixel DQN config must train");
    assert!(!curve.is_empty(), "eval curve must be non-empty");

    let Some(&early) = curve.first() else {
        panic!("eval curve must be non-empty");
    };
    let best = curve.iter().copied().fold(f32::MIN, f32::max);
    println!("pixel DQN eval curve: {curve:?}");
    println!("early={early} best={best}");

    // early ~random (≈10); a learning conv-Q reaches hundreds of steps (a calibration run peaked
    // ~495/500). Assert substantial learning rather than an exact solve — DQN-from-pixels oscillates.
    assert!(
        best > 100.0,
        "pixel DQN should learn substantially (best {best}, early {early})"
    );
}
