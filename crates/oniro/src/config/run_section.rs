//! Run-level settings for the `[run]` section of an Oniro configuration.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

use super::{ScheduleSpan, Tier};

/// Run identity, output, length, and schedule settings from `[run]`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, oniro_derive::ConfigSchema)]
#[serde(default, deny_unknown_fields)]
pub struct RunSection {
    /// Run label in `<timestamp>-<slug>`. It does not affect training. Both fields must be safe
    /// path components (no `..` or NUL); a new run name must fit in 250 bytes, reserving 5 bytes of
    /// the 255-byte file-name limit for a rerun's `-<n>` suffix.
    pub slug: String,
    /// Label before `-<slug>` in the run name, used literally: training never reads the clock, so
    /// the default `00000000T000000Z` is a fixed placeholder. Rerunning the same config selects the
    /// same candidate, then the artifact adapter claims the first free `-<n>` sibling.
    /// [`crate::RunResult::run_dir`] records the directory used. Set this or `slug` to include a
    /// real date or distinguish config generations.
    pub timestamp: String,
    /// Root directory under which run directories are created.
    pub root: PathBuf,
    /// Training iterations or rounds, or Q-learning transitions. The schema allows up to
    /// 2,000,000; `q_learning` accepts that full limit, while other families retain a 1,000,000
    /// runtime limit.
    #[param(range(1..=2_000_000))]
    pub steps: u64,
    /// Horizon in iterations or rounds for schedules spanning resumed runs: CPU PPO learning-rate
    /// and entropy schedules, CPU SAC learning-rate, TD-MPC2 exploration decay and `lr_decay`,
    /// Dreamer `entropy_coef_end`, resident DQN ε, and resident TD-MPC2 exploration decay. Local
    /// iteration `i` uses position `schedule_offset + i`. `None` keeps each run's schedule at
    /// `steps` long. On resume, CPU TD-MPC2 and Dreamer use the restored round and hold the final
    /// value past the horizon. CPU PPO and SAC restore no position and restart at 0, including
    /// warmup; the GPU-resident tier also restarts. Neither setting changes resume or evaluation
    /// identity.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[param(range(1..=1_000_000))]
    pub schedule_steps: Option<u64>,
    /// Position of this run's first iteration in the shared schedule. Requires `schedule_steps`;
    /// counts iterations trained by resume ancestors on that schedule.
    #[serde(skip_serializing_if = "is_zero_u64")]
    #[param(range(0..=1_000_000))]
    pub schedule_offset: u64,
    /// Base RNG seed. Per-environment seeds depend on the family: PPO, SAC, and CPU REINFORCE use
    /// `seed + 1 + i`; model-based families use `seed + i`.
    pub seed: u64,
    /// Number of parallel collection environments. `1` uses the single-env loop; larger values
    /// batch all environments into one agent forward per step, reducing host-to-device transfers.
    /// Q-learning requires `1`.
    #[param(range(1..=1024))]
    pub num_envs: usize,
    /// Compute tier: `"auto"` (default), `"cpu"`, or `"gpu"` (GPU-resident trainer). The registry
    /// resolves the tier; action space is inferred from the environment, so `"sac"` can cover
    /// discrete or continuous environments on either tier.
    #[param(enumerated)]
    pub tier: Tier,
}

impl Default for RunSection {
    fn default() -> Self {
        Self {
            slug: "smoke".to_string(),
            timestamp: "00000000T000000Z".to_string(),
            root: PathBuf::from("runs"),
            steps: 3,
            schedule_steps: None,
            schedule_offset: 0,
            seed: 0,
            num_envs: 1,
            tier: Tier::Auto,
        }
    }
}

impl RunSection {
    /// This run's slice of a schedule spanning resumed runs, or `None` without `schedule_steps`.
    #[must_use]
    pub fn schedule_span(&self) -> Option<ScheduleSpan> {
        self.schedule_steps.map(|horizon| ScheduleSpan {
            offset: usize::try_from(self.schedule_offset).unwrap_or(usize::MAX),
            horizon: usize::try_from(horizon).unwrap_or(usize::MAX),
        })
    }
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "Serde skip predicates require a reference to the serialized field."
)]
#[must_use]
const fn is_zero_u64(value: &u64) -> bool {
    *value == 0
}
