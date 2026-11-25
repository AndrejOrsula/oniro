//! End-to-end: REINFORCE that LEARNS CartPole with every rollout collected by the large-N
//! GPU-resident collector (obs kept device-resident through the update). The full wedge (a
//! locked vision decision) doing real RL. Only under `--features wedge`.
#![cfg(feature = "wedge")]

use oniro::wedge;
use oniro::wedge::ResidentConfig;

#[test]
fn reinforce_resident_cartpole_reward_climbs() {
    let curve = wedge::train_reinforce_resident(&ResidentConfig::default())
        .expect("resident REINFORCE CartPole training should succeed");
    let n = curve.len();
    let window = (n / 5).max(1);
    let early: f32 = curve[..window].iter().sum::<f32>() / window as f32;
    let late: f32 = curve[n - window..].iter().sum::<f32>() / window as f32;
    println!("resident REINFORCE learning curve (mean episode return): {curve:?}");
    println!("early={early:.1} late={late:.1}");
    assert!(
        late > early + 10.0,
        "resident REINFORCE should improve the CartPole episode return through the \
         GPU-resident collector: early={early:.1} late={late:.1}"
    );
}
