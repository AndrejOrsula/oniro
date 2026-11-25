//! GPU-resident trainers and their shared implementation facade.

pub use gymnasium::envs::{
    ResidentContinuousEnv, ResidentPixelEnv, WgpuResidentCartPole, WgpuResidentFlappy,
    WgpuResidentMountainCarContinuous, WgpuResidentPendulum, WgpuResidentPointMass,
};

mod bridge;
mod checkpoint;
mod device_ring;
mod metrics;
mod training_support;

pub(crate) use crate::round_loop::eval_due;
#[cfg(test)]
pub(crate) use bridge::test_webgpu_ready;
pub(crate) use bridge::wgpu_client;
#[cfg(test)]
use bridge::{BRIDGE_INVARIANT, OBS_DIM, bridge_i1, cartpole_obs, step_continuous, step_discrete};
use bridge::{
    action_bounds, action_lease, bridge_error, bridge_lease, bridge_obs_dim, build_continuous_env,
    build_pixel_env, burn_wgpu_device, collect_error, collect_result, float_handle,
    gumbel_max_sample, int_handle, resident_obs, step_first, step_first_handle, step_obs,
    step_reward, step_reward_handle, step_terminated, step_terminated_handle, step_truncated,
    update_error, update_result,
};
use checkpoint::{load_full_state, save_full_state};
use device_ring::{
    ContinuousDeviceRing, ContinuousWindowBatch, DeviceRing, TransitionReplay, WindowBatch,
    transition_done,
};
pub use exec::ResidentRun;
pub(crate) use metrics::Lap;
#[cfg(test)]
pub(crate) use metrics::assert_cartpole_episode_records;
#[cfg(test)]
pub(crate) use metrics::assert_one_episode_per_lane;
#[cfg(test)]
use metrics::eval_greedy;
use metrics::{
    ContinuousActionGrid, MEASURED_READ_STEPS, PendingContinuousActionGrid, ResidentEvalControls,
    episode_returns_from, finish_resident_eval_measurements, mean_episode_return_carry,
    mean_or_zero, read_first_flags, record_greedy_continuous_actions,
    record_pending_continuous_actions, record_pending_discrete_actions,
    record_resident_continuous_action_grid, record_resident_discrete_action_grid,
    resident_eval_measurements,
};
pub use metrics::{measuring, set_measuring};
pub(crate) use training_support::AlivePrefix;
use training_support::{
    EPS_FLOOR, boundaries_from_terminated, boundaries_from_terminated_continuous,
    reinforce_policy_loss, training_rows, training_rows_normalized_adv,
};

mod dqn;
mod dreamer;
mod dreamer_continuous;
/// Shared resident execution seam: typed environment surfaces, dispatch tables and adapter hooks
/// used by resident family bodies. `wedge_algo` resolves pixel and continuous `[train] env`
/// selectors through these tables to keep dispatch centralized.
pub(crate) mod exec;
mod pixel;
mod ppo;
mod reinforce;
mod sac;
mod tdmpc2;
mod tdmpc2_continuous;

pub(crate) use dqn::run_dqn_resident_admitted;
pub use dqn::{
    DqnConfig, run_dqn_resident, train_dqn_resident, train_dqn_resident_browser,
    train_dqn_resident_browser_admitted,
};
pub use dreamer::{
    DreamerResidentConfig, eval_dreamer_resident, run_dreamer_resident, train_dreamer_resident,
    train_dreamer_resident_browser, train_dreamer_resident_browser_admitted,
};
pub(crate) use dreamer::{eval_dreamer_resident_admitted, run_dreamer_resident_admitted};
pub(crate) use dreamer_continuous::OptimizerStepCounts;
pub use dreamer_continuous::{
    eval_dreamer_resident_continuous, run_dreamer_resident_continuous,
    train_dreamer_resident_continuous,
};
pub use pixel::{
    eval_pixel_resident, run_dqn_resident_pixel, run_reinforce_resident_pixel,
    train_dqn_resident_pixel, train_reinforce_resident_pixel,
};
pub use ppo::{
    eval_ppo_resident, eval_ppo_resident_continuous, run_ppo_resident, run_ppo_resident_continuous,
    train_ppo_resident, train_ppo_resident_browser, train_ppo_resident_browser_admitted,
    train_ppo_resident_continuous, train_ppo_resident_continuous_browser,
    train_ppo_resident_continuous_browser_admitted,
};
pub(crate) use ppo::{eval_ppo_resident_admitted, run_ppo_resident_admitted};
#[cfg(test)]
pub(crate) use ppo::{
    eval_ppo_resident_admitted_on, eval_ppo_resident_continuous_admitted,
    run_ppo_resident_admitted_on, run_ppo_resident_continuous_admitted,
};
pub use reinforce::{
    ResidentConfig, eval_resident, run_reinforce_resident, train_reinforce_resident,
    train_reinforce_resident_browser, train_reinforce_resident_browser_admitted,
};
pub(crate) use reinforce::{eval_resident_admitted, run_reinforce_resident_admitted};
#[cfg(test)]
pub(crate) use reinforce::{eval_resident_admitted_on, run_reinforce_resident_admitted_on};
pub use sac::{
    eval_sac_resident, eval_sac_resident_continuous, run_sac_resident, run_sac_resident_continuous,
    train_sac_resident, train_sac_resident_browser, train_sac_resident_browser_admitted,
    train_sac_resident_continuous, train_sac_resident_continuous_browser,
    train_sac_resident_continuous_browser_admitted,
};
pub(crate) use sac::{eval_sac_resident_admitted, run_sac_resident_admitted};
#[cfg(test)]
pub(crate) use sac::{eval_sac_resident_continuous_admitted, run_sac_resident_continuous_admitted};
pub use tdmpc2::{
    TdMpc2ResidentConfig, eval_tdmpc2_resident, run_tdmpc2_resident, train_tdmpc2_resident,
    train_tdmpc2_resident_browser, train_tdmpc2_resident_browser_admitted,
};
pub(crate) use tdmpc2::{eval_tdmpc2_resident_admitted, run_tdmpc2_resident_admitted};
pub use tdmpc2_continuous::{
    TdMpc2ResidentContinuousConfig, eval_tdmpc2_resident_continuous,
    run_tdmpc2_resident_continuous, train_tdmpc2_resident_continuous,
    train_tdmpc2_resident_continuous_browser, train_tdmpc2_resident_continuous_browser_admitted,
};

/// Shared config + curve producers for the resident solve examples and their mirroring `#[ignore]`d
/// tests.
///
/// See the module doc comment.
pub mod solves;

#[cfg(test)]
mod tests;
