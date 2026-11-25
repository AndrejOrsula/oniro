//! SAC **collection**: the shared per-iteration sweep body.
//!
//! The trainer keeps construction, evaluation and the run driver; the config and browser stepper
//! live in their own leaves. This module keeps the ONE collection body both [`super::trainer::sac_run`] and
//! the browser stepper drive, so their collection curves stay identical by construction. The collector reads
//! the learner ONLY through its narrow interface (`cfg`, `policy_row`, `sample_policy_row`) — the
//! same no-reach-in rule `tests/sac_learner.rs` pins from the other side.

use rand::rngs::StdRng;

use crate::space::SacSpace;
use crate::toolkit::lanes::{Lanes, SweepRow};
use crate::toolkit::replay::TransitionReplay;
use crate::toolkit::smoothness::ActionMeasurements;

use super::{Sac, SacLearner};

/// Mutable state shared by the native and step-at-a-time collection drivers.
pub(super) struct CollectionState<'a, S: SacSpace> {
    pub(super) lanes: &'a mut Lanes<S>,
    pub(super) obs_state: &'a mut [Vec<f32>],
    pub(super) steps: &'a mut [usize],
    pub(super) ep_ret: &'a mut [f32],
    pub(super) total_steps: &'a mut usize,
    pub(super) replay: &'a mut TransitionReplay,
    pub(super) rng: &'a mut StdRng,
    pub(super) measurements: Option<&'a mut ActionMeasurements>,
}

impl<S: SacSpace> Sac<S> {
    /// Collect ONE step per lane into the replay (random actions during warmup, else an on-policy
    /// stochastic action), auto-resetting on an episode boundary, and return the iteration's mean
    /// completed-episode return (or the running mean if none completed). This is the single shared
    /// per-iteration collection body driven by BOTH [`super::sac_run`] and the browser stepper
    /// ([`super::sac_continuous_step_trainer::SacContinuousStepTrainer`]), so their collection curves are identical by
    /// construction. The optional caller-owned action measurements must span successive
    /// iterations; this method records successful replay actions and flushes lane windows only at
    /// episode boundaries, leaving interval tails for the caller to finish.
    ///
    /// It runs on the [`Lanes`] substrate as the three-pass sweep every vectorized collector uses
    /// (the shape `ppo::collection` documents at length):
    ///
    /// 1. Ascending-lane action draws off the PRE-SWEEP actor and observations. `total_steps` is
    ///    incremented right after each lane's draw, so the warmup→policy switch flips at a fixed
    ///    lane of a fixed iteration.
    /// 2. ONE `lanes.step_all`: every lane stepped in ascending order, an env-reported boundary
    ///    auto-reset inside that lane's turn (`SameStep`).
    /// 3. Ascending-lane bookkeeping — replay push in lane order, storing the FINAL (pre-reset)
    ///    observation and `terminated` ALONE as the terminal flag (a `max_episode_steps` cap or an
    ///    env truncation still bootstraps) — then ONE `lanes.reset_masked` for the lanes the
    ///    collector's OWN cap cut, which are the only lanes the sweep left un-reset
    ///    ([`Lanes::reset_masked`]'s caller-held invariant).
    ///
    /// Env stepping consults neither the policy nor `rng`, and each lane's env owns a private RNG, so
    /// batching the sweep changes neither the host RNG draw order nor any per-lane env sequence.
    pub(super) fn collect_iter(&self, state: CollectionState<'_, S>) -> crate::Result<f32> {
        self.collect_iter_by(|_| &self.learner, state)
    }

    /// [`Self::collect_iter`] with lane `i`'s on-policy action drawn from `acting(i)`'s learner,
    /// for an in-run population whose members share this collector and its replay. The draws
    /// stay in ascending lane order, so a single member draws exactly as
    /// [`Self::collect_iter`] does.
    pub(super) fn collect_iter_by<'l>(
        &self,
        acting: impl Fn(usize) -> &'l SacLearner<S>,
        state: CollectionState<'_, S>,
    ) -> crate::Result<f32>
    where
        S: 'l,
    {
        let CollectionState {
            lanes,
            obs_state,
            steps,
            ep_ret,
            total_steps,
            replay,
            rng,
            mut measurements,
        } = state;
        let num_envs = lanes.num_lanes();
        let mut completed: Vec<f32> = Vec::new();
        // Pass 1 — admit each policy row, then draw in ascending lane order only when that lane
        // has reached the warmup step count. A refused row returns before the first draw, so the
        // caller-owned RNG and progress stay untouched.
        debug_assert_eq!(obs_state.len(), num_envs, "one observation per lane");
        let rows = obs_state
            .iter()
            .take(num_envs)
            .enumerate()
            .map(|(lane, observation)| {
                if *total_steps + lane < self.warmup_steps {
                    return Ok(None);
                }
                acting(lane)
                    .policy_row(observation)
                    .map(Some)
                    .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))
            })
            .collect::<crate::Result<Vec<_>>>()?;
        let actions: Vec<S::Act> = rows
            .iter()
            .enumerate()
            .map(|(lane, row)| match row {
                None => S::warmup_action(self.learner.cfg(), rng),
                Some(row) => acting(lane).sample_policy_row(row, rng),
            })
            .collect();
        *total_steps += actions.len();
        // Pass 2 — ONE sweep.
        let rows = lanes.step_all(&actions)?;
        let env_rewards = lanes.reported_rewards(&rows)?;
        // Pass 3 — ascending-lane bookkeeping. `cap_reset[i]` marks a lane the COLLECTOR's step cap
        // cut while the env reported no boundary of its own.
        let mut cap_reset = vec![false; num_envs];
        for (i, row) in rows.into_iter().enumerate() {
            let SweepRow {
                step_observation,
                next_observation,
                reward,
                terminated,
                truncated,
            } = row;
            ep_ret[i] += env_rewards[i];
            steps[i] += 1;
            let terminal = terminated;
            let boundary = terminal || truncated || steps[i] >= self.max_episode_steps;
            // Scale ONLY the replay reward (the critic target); the metric + eval use raw returns.
            let scaled = reward * self.reward_scale;
            let stored = S::store_action(&actions[i]);
            replay.try_push(&obs_state[i], &stored, scaled, &step_observation, terminal)?;
            if let Some(measurements) = measurements.as_mut() {
                measurements.record(i, &stored, boundary)?;
            }
            if boundary {
                completed.push(ep_ret[i]);
                ep_ret[i] = 0.0;
                steps[i] = 0;
                // The env's own boundary was already autoreset by the sweep; only the cap needs one.
                cap_reset[i] = !terminated && !truncated;
            }
            // The substrate's reset observation on an env-reported boundary, else the plain step
            // observation. A cap-only lane is overwritten by its masked reset just below.
            obs_state[i] = next_observation;
        }
        // ONE masked reset for the cap-truncated lanes (a no-op when none were cut).
        for (i, observation) in lanes.reset_masked(&cap_reset)?.into_iter().enumerate() {
            if let Some(observation) = observation {
                obs_state[i] = observation;
            }
        }
        Ok(if completed.is_empty() {
            ep_ret.iter().sum::<f32>() / num_envs as f32
        } else {
            completed.iter().sum::<f32>() / completed.len() as f32
        })
    }
}
