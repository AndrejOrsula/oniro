//! DQN-from-pixels on the resident Flappy image env — the wedge's first REAL image env. Unlike the
//! CartPole pixel render (channel 1 bakes a velocity lookahead), Flappy renders a single plain
//! frame, so the conv Q-net must recover velocity from the 4-frame stack (the env-declared
//! `FRAME_STACK`). Everything stays on the GPU: render → stack → conv-Q → step. Asserts the
//! greedy-eval survival curve climbs well past the ~6-step no-flap baseline (learning), not a
//! specific solve threshold (DQN-from-pixels is noisy).
#![cfg(feature = "wedge")]

use oniro::wedge::{self, DqnConfig, WgpuResidentFlappy};

#[test]
fn pixel_dqn_flappy_learns() {
    let config = DqnConfig {
        iterations: 200,
        num_envs: 128,
        collect_steps: 32,
        updates_per_iter: 16,
        batch_size: 128,
        replay_cap: 128 * 128,
        hidden: 128,
        learning_rate: 1e-3,
        eval_num_envs: 128,
        eval_steps: 200,
        seed: 0,
        ..Default::default()
    };
    let curve = wedge::train_dqn_resident_pixel::<WgpuResidentFlappy>(&config)
        .expect("valid Flappy pixel resident config must train");
    assert!(!curve.is_empty(), "eval curve must be non-empty");

    let Some(&early) = curve.first() else {
        panic!("eval curve must be non-empty");
    };
    let best = curve.iter().copied().fold(f32::MIN, f32::max);
    println!("flappy pixel DQN eval curve: {curve:?}");
    println!("early={early} best={best}");

    // No-flap gravity crashes the bird in ~6 steps; a learning policy survives markedly longer.
    // Assert substantial learning rather than a solve level (DQN-from-pixels oscillates).
    assert!(
        best > 15.0,
        "flappy pixel DQN should learn to survive (best {best}, early {early})"
    );
}
