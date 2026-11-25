//! Configuration and validation for resident DQN.

use super::learner::DqnHyper;
use crate::config::DQN_REPLAY_PER_LANE;
use crate::wedge::exec::ResidentDiscreteExt;
use crate::wedge_algo::ReplayCapacityPolicy;
use crate::{validation, wedge_algo};

/// Hyper-parameters for [`crate::wedge::train_dqn_resident`].
#[derive(Debug, Clone)]
pub struct DqnConfig {
    /// Training iterations (collect + fixed updates per iteration).
    pub iterations: usize,
    /// Parallel resident-collection lanes (fills the replay fast; the "large N").
    pub num_envs: usize,
    /// On-device steps collected per iteration.
    pub collect_steps: usize,
    /// Q-net hidden width.
    pub hidden: usize,
    /// Adam learning rate.
    pub learning_rate: f64,
    /// Discount factor.
    pub gamma: f32,
    /// RNG seed.
    pub seed: u64,
    /// FIXED minibatch size for the TD update — independent of `num_envs` (the point).
    pub batch_size: usize,
    /// Gradient updates per iteration.
    pub updates_per_iter: usize,
    /// Replay capacity in transitions (must be a multiple of `num_envs`). The default holds 128
    /// transitions per lane, the capacity an omitted `[dqn] replay_cap` selects.
    pub replay_cap: usize,
    /// Iterations between hard target-network syncs.
    pub target_update_every: usize,
    /// ε-greedy exploration probability (start; decays to `EPS_FLOOR`).
    pub epsilon: f32,
    /// Greedy evaluation cadence in iterations: evaluates after iteration 0, every later iteration
    /// whose zero-based index is a multiple of this value, and the last iteration. The returned
    /// curve holds one point per evaluation. The pixel trainer also accepts zero, which disables
    /// evaluation.
    pub eval_every: usize,
    /// Greedy-eval horizon in steps; a never-terminating (solved) lane reads this as its length.
    pub eval_steps: usize,
    /// Parallel lanes for the greedy eval.
    pub eval_num_envs: usize,
    /// The ε schedule's span across a chain of resumed runs (`[run] schedule_steps`/
    /// `schedule_offset`). `None` decays ε over this run's `iterations` from iteration 0.
    pub schedule: Option<crate::ScheduleSpan>,
}

impl Default for DqnConfig {
    fn default() -> Self {
        let num_envs = 256;
        Self {
            iterations: 150,
            num_envs,
            collect_steps: 32,
            hidden: 128,
            learning_rate: 1e-3,
            gamma: 0.99,
            seed: 0,
            batch_size: 128,
            updates_per_iter: 32,
            replay_cap: num_envs * DQN_REPLAY_PER_LANE,
            target_update_every: 10,
            // ε starts here and decays linearly to `EPS_FLOOR` across training.
            epsilon: 1.0,
            eval_every: 10,
            eval_steps: 512,
            eval_num_envs: 256,
            schedule: None,
        }
    }
}

impl DqnConfig {
    /// The LEARNER's view of this config — the seven knobs the Double-DQN update rule and its
    /// ε schedule read, as one immutable `Copy` record.
    ///
    /// This is the family's single mapping point from the public config onto
    /// [`DqnHyper`]. Both resident faces reach it — the state-vector body below and the pixel
    /// trainer in [`crate::wedge::pixel`] — so neither re-spells which fields the update rule may read,
    /// and the learner never names `DqnConfig` at all. Everything absent here (`num_envs`,
    /// `collect_steps`, `replay_cap`, `hidden`, `seed`, `eval_*`) is collection, storage,
    /// construction or evaluation, and stays with the face that owns it.
    #[must_use]
    pub(in crate::wedge) const fn hyper(&self) -> DqnHyper {
        DqnHyper {
            iterations: self.iterations,
            epsilon: self.epsilon,
            gamma: self.gamma,
            learning_rate: self.learning_rate,
            batch_size: self.batch_size,
            updates_per_iter: self.updates_per_iter,
            target_update_every: self.target_update_every,
            schedule: self.schedule,
        }
    }
}

/// The config guard, generalized over the typed discrete env surface: the Q-net's input width and
/// action count come from the env type's validated metadata, not module-level
/// CartPole constants. Other configuration bounds remain unchanged.
pub(super) fn validate_dqn_resident_config<Env: ResidentDiscreteExt>(
    config: &DqnConfig,
) -> crate::Result<()> {
    wedge_algo::validate_resident_schedule(
        "dqn",
        config.iterations,
        config.num_envs,
        config.collect_steps,
    )?;
    wedge_algo::validate_resident_eval_steps("dqn", config.eval_steps)?;
    validation::check_usize("resident.dqn.eval_num_envs", config.eval_num_envs, 1, 1_024)?;
    validation::check_usize("resident.dqn.hidden", config.hidden, 8, 512)?;
    validation::check_f64(
        "resident.dqn.learning_rate",
        config.learning_rate,
        1.0e-5,
        1.0e-2,
    )?;
    validation::check_f32("resident.dqn.gamma", config.gamma, 0.0, 0.999)?;
    validation::check_f32("resident.dqn.epsilon", config.epsilon, 0.0, 1.0)?;
    validation::check_usize(
        "resident.dqn.target_update_every",
        config.target_update_every,
        1,
        1_000_000,
    )?;
    validation::check_usize("resident.dqn.eval_every", config.eval_every, 1, 1_000_000)?;
    wedge_algo::validate_resident_update_count(
        "dqn",
        "updates_per_iter",
        config.updates_per_iter,
        64,
        true,
    )?;
    wedge_algo::validate_resident_replay(
        "dqn",
        config.replay_cap,
        config.num_envs,
        config.batch_size,
        ReplayCapacityPolicy::RequireLaneMultiple,
    )?;
    wedge_algo::checked_resident_product(
        "dqn",
        "eval_steps × eval_num_envs",
        config.eval_steps,
        config.eval_num_envs,
    )?;
    wedge_algo::validate_resident_discrete_shape("dqn", Env::OBS_DIM, config.hidden, Env::N_ACTIONS)
}
