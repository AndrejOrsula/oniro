//! Off-policy DQN that SOLVES CartPole (greedy episodes 200+) with experience collected by the
//! large-N GPU-resident collector — obs device-resident, device replay buffer, fixed-minibatch
//! TD update. The returned curve is the greedy-eval mean episode length (unbounded by the short
//! collection rollout). Only under `--features wedge`.
#![cfg(feature = "wedge")]

use oniro::wedge;
use oniro::wedge::DqnConfig;

#[test]
fn dqn_resident_solves_cartpole() {
    // 256 transitions per lane: twice the default capacity.
    let config = DqnConfig {
        replay_cap: 256 * 256,
        ..DqnConfig::default()
    };
    let curve = wedge::train_dqn_resident(&config).expect("resident DQN training should succeed");
    let best = curve.iter().copied().fold(0.0f32, f32::max);
    println!("DQN resident greedy-eval curve (mean episode length): {curve:?}");
    println!("best={best:.0}");
    assert!(
        best >= 200.0,
        "DQN through the resident collector should SOLVE CartPole (greedy episode length 200+): \
         best={best:.0}\ncurve={curve:?}"
    );
}
