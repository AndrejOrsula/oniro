//! Discrete TD-MPC2's **in-run population**: every member shares
//! the model, Q ensemble, optimiser and replay, and owns only its planner horizon and ε-greedy
//! collection schedule. Members act in turn, one per round; the parent's `RoundUpdate` hooks
//! delegate here.

use std::path::Path;

use crate::round_loop::RoundPopulation;

use super::td_mpc2::TdMpc2;
use super::{TdMpc2Config, registry};
use crate::toolkit::progress;

impl TdMpc2 {
    /// A member's own settings, taken from `from`: the planner's horizon and the ε-greedy
    /// collection schedule. Everything else is the shared substrate's.
    const fn take_member_settings(member: &mut TdMpc2Config, from: &TdMpc2Config) {
        member.horizon = from.horizon;
        member.explore_start = from.explore_start;
        member.explore_end = from.explore_end;
    }

    /// Act and plan as `member` from now on.
    pub(super) fn load_member(&mut self, member: usize) {
        self.active = member;
        self.config = self.members[member].clone();
        self.model.set_horizon(self.config.horizon);
    }

    /// Validate `config`'s member settings for this run's actions and lanes, then give them to
    /// `member` (from now on, when it is the acting member).
    pub(super) fn set_member(
        &mut self,
        member: usize,
        config: &crate::RunConfig,
    ) -> crate::Result<()> {
        let settings = registry::tdmpc2_config(config);
        settings.validate()?;
        settings.validate_planner(self.n_actions, self.num_envs)?;
        Self::take_member_settings(&mut self.members[member], &settings);
        if member == self.active {
            self.load_member(member);
        }
        Ok(())
    }

    /// The run's population, when its controller asks for one. A resumed population restores its
    /// controller from `resume`'s checkpoints before the members take their settings.
    pub(super) fn start_population(
        &mut self,
        resume: Option<&Path>,
    ) -> crate::Result<Option<RoundPopulation>> {
        let resumed =
            progress::population_resume(resume.map(|dir| dir.join("checkpoints")).as_deref())?;
        let Some(configs) = progress::population_start()? else {
            return Ok(None);
        };
        self.members = vec![self.config.clone(); configs.len()];
        for (member, config) in configs.iter().enumerate() {
            self.set_member(member, config)?;
        }
        RoundPopulation::start(configs.len(), resumed.as_ref()).map(Some)
    }
}
