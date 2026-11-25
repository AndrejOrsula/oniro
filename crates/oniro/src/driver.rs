//! Step-at-a-time training for front ends such as browser UIs.
//!
//! [`StepTrainer`] advances training one increment at a time. Each algorithm provides a stepper
//! that keeps its loop state.

use crate::space::{ActionSpace, EnvFor};
use crate::validation;
/// A type-erased trainer for front ends. [`Self::step`] advances one increment and reports when an
/// update completes.
pub trait StepTrainer {
    /// Advance one increment. Returns `Some` on the step where a learning update completed.
    ///
    /// # Errors
    ///
    /// Returns an error if the increment's environment interaction or learning update fails.
    fn step(&mut self) -> crate::Result<Option<StepUpdate>>;
    /// Number of learning updates completed so far.
    fn updates(&self) -> usize;
    /// Total number of learning updates in this run.
    fn target(&self) -> usize;
    /// Whether the trainer has completed its target number of updates.
    fn finished(&self) -> bool;
    /// Drain one completed action-smoothness interval for an opted-in browser caller.
    ///
    /// Returns `None` unless the stepper measures action smoothness.
    #[doc(hidden)]
    fn take_smoothness_event(&mut self) -> Option<crate::MetricEvent> {
        None
    }
    /// Training curve so far, with one mean return per completed update.
    fn mean_returns(&self) -> &[f32];
    /// Mean return of episodes that ended during an update. Includes an entry only when at least
    /// one episode ended, for comparison with an environment's solved score.
    /// The training curve in [`Self::mean_returns`] uses partial episode returns for PPO and SAC
    /// when no episode ends in an update. Dreamer uses imagined returns. Defaults to
    /// [`Self::mean_returns`] for REINFORCE and TD-MPC2, whose curves contain completed episodes.
    fn episode_returns(&self) -> &[f32] {
        self.mean_returns()
    }
    /// Completed returns from the greedy display fleet on a watch-only policy stepper. Training
    /// steppers return an empty slice by default.
    fn watch_episode_returns(&self) -> &[f32] {
        &[]
    }
    /// Current training observation.
    fn observation(&self) -> &[f32];

    /// Advance up to `m` display environments by `steps` each with the current policy. Returns the
    /// latest observation for each environment, in env order, borrowed until the next call. A front
    /// end can copy these rows into reusable buffers while `step()` trains at full speed. Display
    /// environments are created as needed, match the training environment type, reset at episode
    /// end, and act greedily (argmax / mean). Defaults to an empty slice when unavailable.
    ///
    /// # Errors
    ///
    /// Returns an error if an environment cannot be built, reset or stepped, the policy cannot act,
    /// or an observation is invalid for the trainer's family.
    fn display_step(&mut self, _m: usize, _steps: usize) -> crate::Result<&[Vec<f32>]> {
        Ok(&[])
    }
}

/// Tracks completed and target updates, the training curve ([`StepTrainer::mean_returns`]), and
/// the pending action-smoothness interval. CPU trainers embed it and expand
/// [`delegate_step_trainer_state`] in their `StepTrainer` impl.
#[derive(Debug)]
pub(crate) struct StepTrainerState {
    /// Updates (iterations or rounds) completed so far.
    pub(crate) updates: usize,
    /// Updates the run performs in total.
    pub(crate) target: usize,
    /// One training-curve entry per completed update.
    pub(crate) mean_returns: Vec<f32>,
    pub(crate) pending_smoothness_event: Option<crate::MetricEvent>,
}

impl StepTrainerState {
    pub(crate) const fn new(target: usize) -> Self {
        Self {
            updates: 0,
            target,
            mean_returns: Vec::new(),
            pending_smoothness_event: None,
        }
    }

    #[must_use]
    pub(crate) const fn finished(&self) -> bool {
        self.updates >= self.target
    }
}

/// Expands the [`StepTrainer`] accessors that read a [`StepTrainerState`] field, inside an
/// `impl StepTrainer for ...` block.
macro_rules! delegate_step_trainer_state {
    ($state:ident) => {
        fn updates(&self) -> usize {
            self.$state.updates
        }

        fn target(&self) -> usize {
            self.$state.target
        }

        fn finished(&self) -> bool {
            self.$state.finished()
        }

        fn mean_returns(&self) -> &[f32] {
            &self.$state.mean_returns
        }

        fn take_smoothness_event(&mut self) -> Option<crate::MetricEvent> {
            self.$state.pending_smoothness_event.take()
        }
    };
}
pub(crate) use delegate_step_trainer_state;

/// A completed learning update returned by [`StepTrainer::step`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct StepUpdate {
    /// Zero-based index of the completed update.
    pub update_index: usize,
    /// Mean return reported for this update.
    pub mean_return: f32,
    /// Loss reported for this update.
    pub loss: f32,
    /// Named auxiliary scalars for multi-loss algorithms such as SAC's `actor_loss`, `critic_loss`
    /// and alpha. Empty for single-loss algorithms such as REINFORCE, whose only reported scalar is
    /// [`Self::loss`].
    pub aux: Vec<AuxScalar>,
}

impl StepUpdate {
    /// An update with no auxiliary scalars.
    #[must_use]
    pub const fn new(update_index: usize, mean_return: f32, loss: f32) -> Self {
        Self {
            update_index,
            mean_return,
            loss,
            aux: Vec::new(),
        }
    }

    /// The same update carrying `aux` as its auxiliary scalars.
    #[must_use]
    pub fn with_aux(mut self, aux: Vec<AuxScalar>) -> Self {
        self.aux = aux;
        self
    }
}

/// A named auxiliary scalar in a [`StepUpdate`], such as SAC's `alpha`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct AuxScalar {
    /// The scalar's stable name.
    pub name: &'static str,
    /// The scalar's value for this update.
    pub value: f32,
}

impl AuxScalar {
    /// The scalar `name` with `value`.
    #[must_use]
    pub const fn new(name: &'static str, value: f32) -> Self {
        Self { name, value }
    }
}

/// Maximum environment transitions one display request may perform per lane, for the display
/// fleet and the policy watcher alike.
pub(crate) const MAX_DISPLAY_STEPS: usize = 4_096;

#[must_use]
pub(crate) fn bounded_display_steps(steps: usize) -> usize {
    steps.min(MAX_DISPLAY_STEPS)
}

/// The greedy display fleet behind every CPU stepper's [`StepTrainer::display_step`]. Each request
/// performs at most [`MAX_DISPLAY_STEPS`] transitions per lane. The fleet grows lazily to `m` (at
/// most 64) envs, env `i` built from `make_env(10_000 + i)`, reset, and given the policy state
/// `begin()` (`()` for a stateless policy); it shrinks to `m` when asked for fewer. Each env then
/// takes `steps` `act` steps, resetting env and state at an episode end, and `obs` keeps the latest
/// observation of every env. `lanes` holds one state per env already in the fleet; a stateless
/// stepper passes the allocation-free `vec![(); envs.len()]`.
///
/// # Errors
///
/// Returns the first failed seed, build, reset, act or step, or [`crate::OniroError::Component`]
/// naming the env when `valid_obs` refuses an observation; the request then renders nothing.
pub(crate) struct DisplayFleetState<'a, E, L> {
    pub(crate) envs: &'a mut Vec<E>,
    pub(crate) obs: &'a mut Vec<Vec<f32>>,
    pub(crate) lanes: &'a mut Vec<L>,
}

pub(crate) fn step_display_fleet<S, E, L>(
    state: &mut DisplayFleetState<'_, E, L>,
    (m, steps): (usize, usize),
    valid_obs: impl Fn(&[f32]) -> bool,
    make_env: &dyn Fn(u64) -> crate::Result<E>,
    mut begin: impl FnMut() -> L,
    mut act: impl FnMut(&Vec<f32>, &mut L) -> crate::Result<S::Act>,
) -> crate::Result<()>
where
    S: ActionSpace,
    E: EnvFor<S>,
{
    let DisplayFleetState { envs, obs, lanes } = state;
    // Cap the env count so a runaway frontend request can't allocate unbounded envs.
    let m = m.min(64);
    let steps = bounded_display_steps(steps);
    let refused = |env: usize| {
        crate::OniroError::Component(format!(
            "display environment {env} returned an invalid observation"
        ))
    };
    while envs.len() < m {
        let index = envs.len();
        let mut env = make_env(validation::wrapping_seed(10_000, index)?)?;
        let observation = env.reset()?;
        if !valid_obs(&observation) {
            return Err(refused(index));
        }
        envs.push(env);
        obs.push(observation);
        lanes.push(begin());
    }
    if m < envs.len() {
        envs.truncate(m);
        obs.truncate(m);
        lanes.truncate(m);
    }
    for i in 0..envs.len() {
        for _ in 0..steps {
            if !valid_obs(&obs[i]) {
                return Err(refused(i));
            }
            let action = act(&obs[i], &mut lanes[i])?;
            let step = envs[i].step(&action)?;
            let boundary = step.terminated || step.truncated;
            let next = if boundary {
                envs[i].reset()?
            } else {
                step.observation
            };
            if !valid_obs(&next) {
                return Err(refused(i));
            }
            obs[i] = next;
            if boundary {
                lanes[i] = begin();
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{DisplayFleetState, MAX_DISPLAY_STEPS, bounded_display_steps, step_display_fleet};
    use crate::space::Discrete;
    use crate::toolkit::env::CartPole;

    #[test]
    fn a_refused_display_observation_is_a_typed_error_and_keeps_no_env() {
        let (mut envs, mut obs, mut lanes) = (Vec::new(), Vec::new(), Vec::new());
        let error = step_display_fleet::<Discrete, _, _>(
            &mut DisplayFleetState {
                envs: &mut envs,
                obs: &mut obs,
                lanes: &mut lanes,
            },
            (2, 1),
            |_| false,
            &CartPole::try_new,
            || (),
            |_, ()| Ok(0),
        )
        .expect_err("a refused observation fails the request");
        assert!(
            matches!(&error, crate::OniroError::Component(message)
                if message == "display environment 0 returned an invalid observation"),
            "{error}"
        );
        assert!(envs.is_empty() && obs.is_empty() && lanes.is_empty());
    }

    #[test]
    fn display_fleet_keeps_its_observation_rows_across_requests() {
        let (mut envs, mut obs, mut lanes) = (Vec::new(), Vec::new(), Vec::new());
        let mut request = |m| {
            step_display_fleet::<Discrete, _, _>(
                &mut DisplayFleetState {
                    envs: &mut envs,
                    obs: &mut obs,
                    lanes: &mut lanes,
                },
                (m, 1),
                |observation| observation.iter().all(|value| value.is_finite()),
                &CartPole::try_new,
                || (),
                |_, ()| Ok(0),
            )
        };
        request(3).expect("three display envs step");
        request(2).expect("the fleet shrinks to two envs");
        assert_eq!((envs.len(), obs.len(), lanes.len()), (2, 2, 2));
        assert!(obs.iter().all(|row| row.len() == 4));
    }

    #[test]
    fn display_step_requests_are_capped_without_changing_browser_sized_steps() {
        assert_eq!(bounded_display_steps(1), 1);
        assert_eq!(bounded_display_steps(2_000), 2_000);
        assert_eq!(bounded_display_steps(MAX_DISPLAY_STEPS), MAX_DISPLAY_STEPS);
        assert_eq!(bounded_display_steps(usize::MAX), MAX_DISPLAY_STEPS);
    }
}
