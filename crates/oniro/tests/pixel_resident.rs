//! The pixel wedge end-to-end: a Burn conv net LEARNS CartPole from the resident env's
//! ON-DEVICE render (obs never leaves the GPU — rendered, bridged, trained all device-side).
//! Only under `--features wedge`.
#![cfg(feature = "wedge")]

use oniro::wedge::{self, ResidentConfig, WgpuResidentCartPole};

#[test]
fn pixel_reinforce_resident_learns() {
    let curve = wedge::train_reinforce_resident_pixel::<WgpuResidentCartPole>(&ResidentConfig {
        iterations: 30,
        num_envs: 256,
        rollout_steps: 64,
        hidden: 128,
        learning_rate: 3e-3,
        gamma: 0.99,
        seed: 0,
        update: true,
    })
    .expect("valid CartPole pixel REINFORCE config must train");
    let n = curve.len();
    let window = (n / 5).max(1);
    let early: f32 = curve[..window].iter().sum::<f32>() / window as f32;
    let late: f32 = curve[n - window..].iter().sum::<f32>() / window as f32;
    println!("pixel REINFORCE learning curve (mean episode return): {curve:?}");
    println!("early={early:.1} late={late:.1}");
    assert!(
        late > early + 10.0,
        "pixel REINFORCE through the resident collector should learn CartPole from renders: \
         early={early:.1} late={late:.1}"
    );
}
