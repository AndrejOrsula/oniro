//! Continuous Dreamer **collection**: the random-action prefill, single-step advance, episode
//! collection, and the vectorized lane sweep.
//!
//! The parent keeps construction, evaluation, the imagination round, the `RoundUpdate`/`RoundLoop`
//! trait impls, the run driver, the browser stepper and the registry mapping; this module keeps
//! the bodies that turn env steps into stored (symlogged-obs) episodes, shared verbatim by the run
//! driver and the browser stepper.

use crate::toolkit::env::ContinuousEnv;
use crate::toolkit::lanes::SweepRow;
use crate::toolkit::replay::EpisodeData;
use burn::tensor::Tensor;
use rand::rngs::StdRng;

use super::DreamerContinuous;
use crate::space::Continuous;
use crate::toolkit::lanes::Lanes;
use crate::toolkit::{replay, transitions};
use std::{mem, slice};

impl DreamerContinuous {
    fn record_action(&mut self, lane: usize, action: &[f32], boundary: bool) -> crate::Result<()> {
        let result = self
            .action_measurements
            .as_mut()
            .map_or(Ok(()), |measurements| {
                measurements.record(lane, action, boundary)
            });
        if result.is_err() {
            self.action_measurements = None;
        }
        result
    }

    pub(super) fn flush_measurement_lane(&mut self, lane: usize) -> crate::Result<()> {
        let result = self
            .action_measurements
            .as_mut()
            .map_or(Ok(()), |measurements| measurements.flush_lane(lane));
        if result.is_err() {
            self.action_measurements = None;
        }
        result
    }

    pub(super) fn validate_and_flush_measurements(&mut self, lanes: usize) -> crate::Result<()> {
        if self.action_measurements.is_none() {
            return Ok(());
        }
        // The caller constructed this bounded owner with the admitted dimensions and lane count.
        // Flushing each expected lane validates that exact owner without scratch buffers.
        for lane in 0..lanes {
            self.flush_measurement_lane(lane)?;
        }
        Ok(())
    }

    /// Prefill the replay with `episodes` uniform-random-action rollouts, then pretrain the
    /// world model on them (`pretrain_wm_steps`). The continuous analogue of the discrete
    /// behavioural-curriculum bootstrap — random actions give the RSSM broad state coverage
    /// with no pretrained policy needed. Uses the SAME `rng` the online loop continues with.
    pub(super) fn prefill<E: ContinuousEnv>(
        &mut self,
        make_env: &dyn Fn(u64) -> crate::Result<E>,
        seed: u64,
        episodes: usize,
        rng: &mut StdRng,
    ) -> crate::Result<()> {
        use rand::RngExt;
        (|| -> crate::Result<()> {
            let max_steps = self.world_model.reinforce.max_episode_steps;
            let mut env = make_env(seed)?;
            for _ in 0..episodes {
                self.flush_measurement_lane(0)?;
                let mut obs = super::symlog_obs(&env.reset()?);
                let mut ep = super::empty_episode();
                for _ in 0..max_steps {
                    let action: Vec<f32> = (0..self.act_dim)
                        .map(|k| rng.random_range(self.action_low[k]..=self.action_high[k]))
                        .collect();
                    let step = match env.step(&action) {
                        Ok(step) => step,
                        Err(error) => {
                            self.action_measurements = None;
                            return Err(error);
                        }
                    };
                    transitions::count(1);
                    let boundary = step.terminated || step.truncated || ep.len + 1 >= max_steps;
                    self.record_action(0, &action, boundary)?;
                    ep.observations.extend_from_slice(&obs);
                    ep.actions.extend_from_slice(&action);
                    ep.rewards.push(step.reward);
                    ep.len += 1;
                    ep.terminated = step.terminated;
                    if step.terminated || step.truncated {
                        break;
                    }
                    obs = super::symlog_obs(&step.observation);
                }
                replay::push_replay_capped(&mut self.replay, ep, self.replay_capacity_episodes);
            }
            self.flush_measurement_lane(0)?;
            Ok(())
        })()
        .map_err(|error| {
            self.action_measurements = None;
            error.at_phase(crate::TrainerPhase::Collect)
        })?;
        self.learner
            .update_world_model(
                &self.world_model,
                &self.replay,
                self.pretrain_wm_steps,
                rng,
                None,
            )
            .map_err(|error| error.at_phase(crate::TrainerPhase::UpdateWorldModel))?;
        Ok(())
    }

    /// Advance ONE step of on-policy collection from the RAW `*observation` under the per-episode
    /// recurrent GRU state `*h`: symlog → batched `act` → step env → buffer the transition into
    /// `*ep` (SYMLOGGED obs, executed action, RAW reward; terminal flag = last-step-wins) → advance
    /// `*observation` (RAW) / `*h`. Returns whether the episode ended this step (env terminal /
    /// truncation / `episode_steps >= max`). The per-step body shared by [`Self::collect_episode`]
    /// (which pushes `*ep` when this returns `true`) and the browser `ContinuousStepFace` (which
    /// pushes `*ep` + resets the persistent env / `*h`). Takes RAW obs and symlogs INTERNALLY so
    /// both callers keep the SAME representation the stepper needs for its frontend
    /// `observation()`; symlog is deterministic, so the symlogged value fed to `act` + buffered is
    /// byte-identical either way.
    // The args are exactly the per-step mutable collection state threaded between the two callers
    // (env + raw obs + recurrent `h` + episode buffer + step counter + rng + cap); bundling them
    // into a struct would be artificial indirection for one internal helper.
    #[expect(
        clippy::too_many_arguments,
        reason = "Threads env, obs, recurrent state, episode buffer, step count, RNG, and cap."
    )]
    pub(super) fn advance_one<E: ContinuousEnv>(
        &mut self,
        env: &mut E,
        observation: &mut Vec<f32>,
        h: &mut Tensor<2>,
        ep: &mut EpisodeData,
        episode_steps: &mut usize,
        rng: &mut StdRng,
        max_episode_steps: usize,
    ) -> crate::Result<bool> {
        let sym = super::symlog_obs(observation);
        let (actions, h_next) = match self.act_batch(slice::from_ref(&sym), h, true, rng) {
            Ok(acted) => acted,
            Err(error) => {
                self.action_measurements = None;
                return Err(error);
            }
        };
        let action = actions.into_iter().next().expect("one action for one obs");
        let step = match env.step(&action) {
            Ok(step) => step,
            Err(error) => {
                self.action_measurements = None;
                return Err(error);
            }
        };
        transitions::count(1);
        *episode_steps += 1;
        let done = step.terminated || step.truncated || *episode_steps >= max_episode_steps;
        self.record_action(0, &action, done)?;
        ep.observations.extend_from_slice(&sym);
        ep.actions.extend_from_slice(&action);
        ep.rewards.push(step.reward);
        ep.len += 1;
        ep.terminated = step.terminated;
        *h = h_next;
        if !done {
            *observation = step.observation;
        }
        Ok(done)
    }

    /// Collect ONE online episode from `env` under the current (exploring) policy, carrying
    /// the per-episode GRU state; store the executed (clipped) actions into the replay.
    pub(super) fn collect_episode<E: ContinuousEnv>(
        &mut self,
        env: &mut E,
        rng: &mut StdRng,
    ) -> crate::Result<()> {
        let max_steps = self.world_model.reinforce.max_episode_steps;
        self.flush_measurement_lane(0)?;
        let mut obs = match env.reset() {
            Ok(observation) => observation,
            Err(error) => {
                self.action_measurements = None;
                return Err(error);
            }
        };
        let mut h = self.begin_state(1);
        let mut ep = super::empty_episode();
        let mut episode_steps = 0usize;
        while !self.advance_one(
            env,
            &mut obs,
            &mut h,
            &mut ep,
            &mut episode_steps,
            rng,
            max_steps,
        )? {}
        replay::push_replay_capped(&mut self.replay, ep, self.replay_capacity_episodes);
        Ok(())
    }

    /// Collect `episodes` online episodes from the lane set: one batched recurrent actor pass
    /// advances all N GRU states per step, then ONE [`Lanes::step_all`] sweep; a lane that
    /// finishes is finalised into the replay and reset (env by the substrate or by the post-sweep
    /// masked reset, plus its GRU state). Draws `N·act_dim` rng values per step (lane-major) for
    /// determinism.
    ///
    /// `symlog` stays COLLECTOR-side (the substrate hands out raw observations, exactly as the env
    /// did), and the episode count is still checked between sweeps — this collector always
    /// completed its sweep, so the restack is semantics-preserving here and its N=2 saved values
    /// (`GOLDEN_DC2*`) must remain unchanged.
    pub(super) fn collect_vectorized(
        &mut self,
        lanes: &mut Lanes<Continuous>,
        episodes: usize,
        rng: &mut StdRng,
    ) -> crate::Result<()> {
        let max_steps = self.world_model.reinforce.max_episode_steps;
        let num_envs = lanes.num_lanes();
        self.validate_and_flush_measurements(num_envs)?;
        let reset_obs = match lanes.reset_all() {
            Ok(observations) => observations,
            Err(error) => {
                self.action_measurements = None;
                return Err(error);
            }
        };
        let mut obs: Vec<Vec<f32>> = reset_obs
            .iter()
            .map(|observation| super::symlog_obs(observation))
            .collect();
        let mut h = self.begin_state(num_envs);
        // Per-lane in-progress episode buffers + step counters.
        let mut buf: Vec<EpisodeData> = (0..num_envs).map(|_| super::empty_episode()).collect();
        let mut steps = vec![0usize; num_envs];
        let mut finished = 0usize;
        while finished < episodes {
            let (actions, h_next) = match self.act_batch(&obs, &h, true, rng) {
                Ok(acted) => acted,
                Err(error) => {
                    self.action_measurements = None;
                    return Err(error);
                }
            };
            h = h_next;
            let rows = match lanes.step_all(&actions) {
                Ok(rows) => rows,
                Err(error) => {
                    self.action_measurements = None;
                    return Err(error);
                }
            };
            // Record the whole successful sweep before bookkeeping can stop on an episode-budget
            // overshoot. The lane boundary closes its window before either kind of reset.
            if self.action_measurements.is_some() {
                for (i, row) in rows.iter().enumerate() {
                    let boundary = row.terminated || row.truncated || steps[i] + 1 >= max_steps;
                    self.record_action(i, &actions[i], boundary)?;
                }
            }
            // Only the lanes this collector's OWN `max_episode_steps` cap cut need a reset here;
            // a lane the env itself ended was already reset inside the sweep (`SameStep`).
            let mut cap_reset = vec![false; num_envs];
            for (i, row) in rows.into_iter().enumerate() {
                let SweepRow {
                    next_observation,
                    reward,
                    terminated,
                    truncated,
                    ..
                } = row;
                buf[i].observations.extend_from_slice(&obs[i]);
                buf[i].actions.extend_from_slice(&actions[i]);
                buf[i].rewards.push(reward);
                buf[i].len += 1;
                buf[i].terminated = terminated;
                steps[i] += 1;
                let done = terminated || truncated || steps[i] >= max_steps;
                if done {
                    replay::push_replay_capped(
                        &mut self.replay,
                        mem::replace(&mut buf[i], super::empty_episode()),
                        self.replay_capacity_episodes,
                    );
                    finished += 1;
                    steps[i] = 0;
                    cap_reset[i] = !terminated && !truncated;
                    // Reset this lane's recurrent state so its latent tracks one episode.
                    let fresh = self.begin_state(1);
                    h = h
                        .clone()
                        .slice_assign([i..i + 1, 0..self.rssm().hidden], fresh);
                }
                obs[i] = super::symlog_obs(&next_observation);
            }
            let reset_obs = match lanes.reset_masked(&cap_reset) {
                Ok(observations) => observations,
                Err(error) => {
                    self.action_measurements = None;
                    return Err(error);
                }
            };
            for (i, observation) in reset_obs.into_iter().enumerate() {
                if let Some(observation) = observation {
                    obs[i] = super::symlog_obs(&observation);
                }
            }
        }
        self.validate_and_flush_measurements(num_envs)?;
        Ok(())
    }
}

#[cfg(test)]
#[path = "action_measurement_tests.rs"]
mod action_measurement_tests;
