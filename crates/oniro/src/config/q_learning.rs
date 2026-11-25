use oniro_derive::ConfigSchema;
use serde::{Deserialize, Serialize};

/// Fixed Taxi episode cap used by managed training and evaluation provenance.
pub(crate) const MAX_EPISODE_STEPS: usize = 200;

/// Exploration schedule for managed tabular Taxi Q-learning (`train.algo = "q_learning"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ConfigSchema)]
#[serde(default, deny_unknown_fields)]
pub struct QLearningSection {
    /// Initial epsilon for the linear exploration schedule.
    #[param(range(0.0..=1.0), step = 0.01)]
    pub epsilon_start: f32,
    /// Final epsilon after `epsilon_decay_transitions` transitions.
    #[param(range(0.0..=1.0), step = 0.01)]
    pub epsilon_floor: f32,
    /// Number of transitions over which epsilon decays linearly to its floor.
    #[param(range(1..=1_000_000_000))]
    pub epsilon_decay_transitions: u64,
}

impl QLearningSection {
    /// The epsilon schedule rule shared by run validation and the Taxi recipe: both ends in
    /// `[0, 1]`, a floor no higher than the start, and a decay span the schema allows.
    pub(crate) fn validate(&self) -> crate::Result<()> {
        use crate::validation;

        validation::check_f32("q_learning.epsilon_start", self.epsilon_start, 0.0, 1.0)?;
        validation::check_f32("q_learning.epsilon_floor", self.epsilon_floor, 0.0, 1.0)?;
        validation::check_u64(
            "q_learning.epsilon_decay_transitions",
            self.epsilon_decay_transitions,
            1,
            1_000_000_000,
        )?;
        if self.epsilon_floor > self.epsilon_start {
            return Err(validation::invalid(
                "q_learning.epsilon_floor",
                "must not exceed q_learning.epsilon_start",
            ));
        }
        Ok(())
    }
}

impl Default for QLearningSection {
    fn default() -> Self {
        Self {
            epsilon_start: 1.0,
            epsilon_floor: 0.05,
            epsilon_decay_transitions: 1_600_000,
        }
    }
}
