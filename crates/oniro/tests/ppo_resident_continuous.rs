//! Continuous PPO through the GPU-resident Pendulum collector — the CONTINUOUS on-device on-policy
//! actor-critic (tanh-Gaussian actor samples a torque on-device → f32 action handle straight into
//! `WgpuResidentPendulum`). Obs stay device-resident through collection AND the clipped update.
//! Asserts the collection return climbs (learning). Only under `--features wedge`.
#![cfg(feature = "wedge")]

use oniro::ppo::PpoConfig;
use oniro::wedge::{self, WgpuResidentPendulum};

#[test]
fn ppo_resident_continuous_learns_pendulum() {
    // Pendulum's `sc >= 200` cap is a time-limit truncation, not a terminal state: bootstrap GAE
    // from its final state through the environment's `truncated` channel, avoiding bare-return
    // critic targets. The baseline values (early -1293.445068359375, late
    // -843.03253173828125) supplement `late > early + 50`, which can pass despite boundary-grid
    // drift; release and test profiles match all 150 f32 points on RTX 4070.
    const EARLY_BASELINE: f32 = -1293.4;
    const LATE_BASELINE: f32 = -843.0;
    const BAND: f32 = 1.0;

    let config = PpoConfig {
        iterations: 150,
        rollout_steps: 128,
        hidden: 64,
        ..PpoConfig::default()
    };
    let curve = wedge::train_ppo_resident_continuous::<WgpuResidentPendulum>(&config, 64)
        .expect("resident continuous PPO Pendulum training should succeed");
    assert!(!curve.is_empty(), "curve must be non-empty");

    let n = curve.len();
    let window = (n / 5).max(1);
    let early: f32 = curve[..window].iter().sum::<f32>() / window as f32;
    let late: f32 = curve[n - window..].iter().sum::<f32>() / window as f32;
    println!("resident continuous PPO pendulum curve: {curve:?}");
    println!("early={early:.1} late={late:.1}");

    // Pendulum reward is a cost; random collection ~ -830 over the rollout. On-device continuous
    // PPO drives it up markedly (like the CPU continuous PPO improves Pendulum). The level pins at
    // the top of this test guard the boundary grid.
    assert!(
        (early - EARLY_BASELINE).abs() < BAND,
        "boundary grid drifted (early level): early={early:.1}, baseline {EARLY_BASELINE:.1}"
    );
    assert!(
        (late - LATE_BASELINE).abs() < BAND,
        "boundary grid drifted (late level): late={late:.1}, baseline {LATE_BASELINE:.1}"
    );
    // ... and the learning claim itself, kept independent of the levels above.
    assert!(
        late > early + 50.0,
        "resident continuous PPO should improve the Pendulum return: early={early:.1} late={late:.1}"
    );
}
