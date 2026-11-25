use crate::round_loop::{LaneSet, RoundLoop, RoundUpdate, eval_due};
use crate::space::{ActionSpace, Discrete};
use crate::toolkit::backend::Device;
use crate::toolkit::env::DiscreteEnv;
use crate::toolkit::health::Health;
use crate::toolkit::lanes::SweepRow;
use crate::toolkit::objectives::TdMpc2LossWeights;
use crate::toolkit::replay::EpisodeData;
use crate::toolkit::smoothness::ActionMeasurements;
use crate::toolkit::{distributions, objectives};
use crate::{MetricEvent, SchedulePoint};
use burn::tensor::{Int, Tensor, TensorData};
use rand::RngExt;
use rand::rngs::StdRng;

use super::{TdMpc2Config, collection, model};
use crate::toolkit::{backend, replay};
use crate::validation;
use std::f64::consts;
use std::mem;

/// Sum one masked or unmasked TD MSE contribution per Q head. The caller applies `value_coef`
/// after this helper; keeping the ensemble sum explicit preserves the per-head coefficient
/// contract (`value_coef * num_q`) without normalising by ensemble width.
#[must_use]
pub(crate) fn sum_td_mse<I>(
    mut total: Tensor<1>,
    predictions: I,
    target: &Tensor<2>,
    mask: Option<&Tensor<2>>,
) -> Tensor<1>
where
    I: IntoIterator<Item = Tensor<2>>,
{
    for prediction in predictions {
        let squared_error = (prediction - target.clone()).powf_scalar(2.0);
        total = total
            + match &mask {
                Some(mask) => (squared_error * (*mask).clone()).mean(),
                None => squared_error.mean(),
            };
    }
    total
}

// --- the TD-MPC2 agent ----------------------------------------------------

/// Discrete TD-MPC2 agent on the `round_loop::RoundLoop` seam: `act` plans by enumerated MPC over
/// the learned latent model, `observe` buffers episodes into an off-policy replay, and
/// a learning update fires once per round (after `episodes_per_round` collected episodes),
/// running `updates_per_round` gradient updates on the combined model + value loss.
/// `Option`-wrapped params move through the optimiser (which consumes + returns).
pub(super) struct TdMpc2 {
    /// The learned parameters, their EMA target, their optimiser and the enumerated planner tables
    /// — [`model::TdMpc2Model`]. Run, save and eval operations go through this model boundary.
    pub(super) model: model::TdMpc2Model,
    pub(super) config: TdMpc2Config,
    pub(super) device: Device,
    pub(super) obs_dim: usize,
    pub(super) n_actions: usize,
    pub(super) replay: Vec<EpisodeData>,
    pub(super) cur_obs: Vec<f32>,
    pub(super) cur_act: Vec<f32>,
    pub(super) cur_rew: Vec<f32>,
    pub(super) cur_len: usize,
    pub(super) episodes_this_round: usize,
    pub(super) round: usize,
    /// Rounds this run completed; positions a [`TdMpc2Config::schedule`] span.
    pub(super) rounds_run: usize,
    pub(super) losses: Vec<f32>,
    pub(super) action_measurements: Option<ActionMeasurements>,
    /// The health of the current round's updates, closed into `round_health` with the round.
    pub(super) update_health: model::UpdateHealth,
    /// Per-round health, one entry per completed round.
    pub(super) round_health: Vec<Health>,
    /// The lanes one plan covers, which a member's planner budget is checked for.
    pub(super) num_envs: usize,
    /// Each in-run population member's config; one entry without a population.
    /// Members share everything learned and differ only in their collection and planner settings
    /// (see `population.rs`), so `config` is always the active member's.
    pub(super) members: Vec<TdMpc2Config>,
    pub(super) active: usize,
}

impl TdMpc2 {
    pub(super) fn new(
        config: &TdMpc2Config,
        obs_dim: usize,
        n_actions: usize,
        device: &Device,
    ) -> Self {
        Self {
            model: model::TdMpc2Model::new(&config.model_spec(), obs_dim, n_actions, device),
            config: config.clone(),
            device: device.clone(),
            obs_dim,
            n_actions,
            replay: Vec::new(),
            cur_obs: Vec::new(),
            cur_act: Vec::new(),
            cur_rew: Vec::new(),
            cur_len: 0,
            episodes_this_round: 0,
            round: 0,
            rounds_run: 0,
            update_health: model::UpdateHealth::default(),
            round_health: Vec::new(),
            losses: Vec::new(),
            action_measurements: None,
            num_envs: 1,
            members: vec![config.clone()],
            active: 0,
        }
    }

    /// The schedules' position and length: the configured span, else the cumulative round over
    /// this run's `rounds`.
    #[must_use]
    const fn schedule_point(&self) -> SchedulePoint {
        match self.config.schedule {
            Some(span) => span.at(self.rounds_run),
            None => SchedulePoint::new(self.round, self.config.rounds),
        }
    }

    /// Current ε for ε-greedy collection (linearly decayed across rounds).
    #[must_use]
    pub(super) fn explore_eps(&self) -> f64 {
        let SchedulePoint {
            position: round,
            horizon: rounds,
        } = self.schedule_point();
        if rounds <= 1 {
            return self.config.explore_end;
        }
        // Clamp like `scheduled_lr`: on a resume that carries `round` past the original
        // schedule, an unclamped `progress > 1` would extrapolate ε BELOW `explore_end`
        // (negative when `explore_end < explore_start`), silently killing exploration.
        // In-schedule (`round ∈ [0, rounds-1]`) the clamp is a no-op → byte-identical.
        let progress = (round as f64 / (rounds - 1) as f64).clamp(0.0, 1.0);
        self.config.explore_start + (self.config.explore_end - self.config.explore_start) * progress
    }

    /// One gradient update on a batch of length-`train_horizon` windows: encode the
    /// first obs, then ROLL the latent dynamics forward, at each step accumulating the
    /// reward / continuation / TD losses (on the rolled latent) and the 1-step
    /// consistency loss (rolled latent vs the encoder of the real next obs). All
    /// per-step terms are masked by `valid` (consistency by `cmask`) and averaged over
    /// the horizon. `train_horizon == 1` is single-transition training. Returns the
    /// total loss. The learning rate for the current round: constant, or cosine-decayed to 0.1×
    /// over the run when `lr_decay` is set. Uses the restored `round` so it is
    /// resume-consistent and draws no RNG (determinism preserved).
    #[must_use]
    pub(super) fn scheduled_lr(&self) -> f64 {
        let SchedulePoint {
            position: round,
            horizon: rounds,
        } = self.schedule_point();
        if !self.config.lr_decay || rounds <= 1 {
            return self.config.learning_rate;
        }
        let progress = (round as f64 / (rounds - 1) as f64).clamp(0.0, 1.0);
        let floor = 0.1;
        let cosine = 0.5 * (1.0 + (consts::PI * progress).cos()); // 1 -> 0
        self.config.learning_rate * (floor + (1.0 - floor) * cosine)
    }

    pub(super) fn update(&mut self, rng: &mut StdRng) -> crate::Result<f32> {
        let b = self.config.batch_size;
        let horizon = self.config.train_horizon.max(1);
        let na = self.n_actions;
        let device = self.device.clone();
        let w = collection::sample_windows(
            &self.replay,
            b,
            horizon,
            self.obs_dim,
            na,
            self.config.length_weighted_replay,
            rng,
        );

        let col = |data: Vec<f32>, cols: usize| {
            Tensor::<2>::from_data(TensorData::new(data, [b, cols]), &device)
        };

        // `z` carries gradient through the dynamics across the whole window.
        let mut z = self.model.encode(col(w.obs0, self.obs_dim));

        let mut consistency = Tensor::<1>::zeros([1], &device);
        let mut reward_loss = Tensor::<1>::zeros([1], &device);
        let mut cont_loss = Tensor::<1>::zeros([1], &device);
        let mut td_loss = Tensor::<1>::zeros([1], &device);

        for t in 0..horizon {
            let act_oh = col(w.act[t].clone(), na);
            let act_idx =
                Tensor::<1, Int>::from_ints(w.aidx[t].as_slice(), &device).reshape([b, 1]);
            let valid = col(w.valid[t].clone(), 1);
            let cmask = col(w.cmask[t].clone(), 1);
            let reward_t = col(w.reward[t].clone(), 1);
            let done_t = col(w.done[t].clone(), 1);

            // Encoder of the real next obs — the consistency target AND the TD bootstrap.
            let z_next_real = self
                .model
                .encode(col(w.next_obs[t].clone(), self.obs_dim))
                .detach();
            let step = self.model.predict(z.clone(), act_oh.clone());
            let z_next_pred = step.next;

            consistency = consistency
                + ((z_next_pred.clone() - z_next_real.clone())
                    .powf_scalar(2.0)
                    .mean_dim(1)
                    * cmask)
                    .mean();
            reward_loss =
                reward_loss + ((step.reward - reward_t).powf_scalar(2.0) * valid.clone()).mean();
            let cont_target = done_t.neg().add_scalar(1.0); // 1 - done
            let cont_bce = distributions::continue_bce(
                step.cont_logit,
                cont_target,
                self.config.continue_pos_weight,
            )
            .reshape([b, 1]);
            cont_loss = cont_loss + (cont_bce * valid.clone()).mean();

            // TD target (host): y = r + γ (1-done) maxₐ minₑ Q_target(enc(obs')).
            // The action max of the ensemble min is reduced on the device; one `[b]` export.
            let target_vmax = self.model.target_q_max_min_host(z_next_real)?;
            let mut y = vec![0.0f32; b];
            let gamma = self.config.gamma;
            for i in 0..b {
                let discount = gamma * (1.0 - w.done[t][i]);
                y[i] = w.reward[t][i] + discount * target_vmax[i];
            }
            let y_t = col(y, 1);
            // NOTE: `value_coef` is PER HEAD. The per-head TD MSEs are SUMMED over the `num_q`
            // critics (not averaged), so the effective TD-loss weight is `value_coef * num_q`, and
            // changing `num_q` rescales the TD gradient. This is deliberate (each head gets its own
            // full-strength gradient); tune `value_coef` accordingly if you change `num_q`.
            td_loss = sum_td_mse(
                td_loss,
                self.model
                    .q_values(z.clone())
                    .into_iter()
                    .map(|q_m| q_m.gather(1, act_idx.clone())),
                &y_t,
                Some(&valid),
            );

            z = z_next_pred; // roll forward
        }

        let scale = 1.0 / horizon as f32;
        let health = &mut self.update_health;
        health
            .consistency
            .add(consistency.clone().inner().mul_scalar(scale));
        health
            .reward
            .add(reward_loss.clone().inner().mul_scalar(scale));
        health
            .continuation
            .add(cont_loss.clone().inner().mul_scalar(scale));
        health.value.add(td_loss.clone().inner().mul_scalar(scale));
        let total = objectives::tdmpc2_weighted_loss(
            consistency,
            reward_loss,
            cont_loss,
            td_loss,
            TdMpc2LossWeights {
                consistency: self.config.consistency_coef,
                reward: self.config.reward_coef,
                continuation: self.config.continue_coef,
                value: self.config.value_coef,
            },
            Some(scale),
        );
        let loss_val = backend::host_vec::<f32, _, _>(total.clone(), "loss")?[0];

        let lr = self.scheduled_lr();
        self.model.optimise(total, lr, &mut self.update_health);
        self.model.polyak_target();
        Ok(loss_val)
    }
}

impl TdMpc2 {
    /// ε-greedy action for one observation (collection). Draws `rng.random::<f64>()`
    /// unconditionally, then `rng.random_range` only if that draw is below
    /// [`Self::explore_eps`]. The golden traces pin this draw order.
    pub(super) fn explore_action(
        &self,
        observation: &[f32],
        rng: &mut StdRng,
    ) -> crate::Result<usize> {
        let greedy = self.greedy_action(observation)?;
        Ok(if rng.random::<f64>() < self.explore_eps() {
            rng.random_range(0..self.n_actions)
        } else {
            greedy
        })
    }

    /// Greedy (planner-argmax) action for one observation. RNG-free. The single-observation
    /// entry of the model's ONE greedy-plan implementation ([`model::TdMpc2Model::plan_from_obs`]).
    pub(super) fn greedy_action(&self, observation: &[f32]) -> crate::Result<usize> {
        Ok(self.model.plan_from_obs(observation, 1)?[0])
    }

    /// Batched ε-greedy actions for N observations (vectorized collection). ONE batched
    /// plan, then N per-env draws in env-index order, each in [`Self::explore_action`]'s order.
    fn explore_action_batch(
        &self,
        observations: &[Vec<f32>],
        rng: &mut StdRng,
    ) -> crate::Result<Vec<usize>> {
        let n = observations.len();
        let flat = observations.concat();
        let greedy = self.model.plan_from_obs(&flat, n)?;
        Ok((0..n)
            .map(|i| {
                if rng.random::<f64>() < self.explore_eps() {
                    rng.random_range(0..self.n_actions)
                } else {
                    greedy[i]
                }
            })
            .collect())
    }

    /// Mean greedy real-env return over `episodes` on the persistent `eval_env`
    /// (reset between episodes).
    pub(super) fn evaluate_on<E: DiscreteEnv>(
        &self,
        eval_env: &mut E,
        episodes: usize,
        max_episode_steps: usize,
    ) -> crate::Result<f32> {
        validation::validate_episode_count(episodes)?;
        let mut total = 0.0f32;
        for _ in 0..episodes {
            let mut obs = eval_env.reset()?;
            for _ in 0..max_episode_steps {
                let action = self
                    .greedy_action(&obs)
                    .map_err(|error| error.at_phase(crate::TrainerPhase::Evaluate))?;
                let step = eval_env.step(action)?;
                total += step.reward;
                obs = step.observation;
                if step.terminated || step.truncated {
                    break;
                }
            }
        }
        Ok(total / episodes.max(1) as f32)
    }

    /// Per-episode greedy returns over ONE persistent env built at `seed` (reset between
    /// episodes) — the top-level checkpoint-eval convention (`eval_tdmpc2`), distinct from the
    /// round-loop's own periodic [`Self::evaluate_on`], which shares this shape but a persistent
    /// env threaded across the WHOLE run rather than built once here.
    pub(super) fn greedy_episode_returns<E: DiscreteEnv, F: Fn(u64) -> crate::Result<E>>(
        &self,
        make_env: &F,
        seed: u64,
        episodes: usize,
        max_episode_steps: usize,
        mut measurements: Option<&mut ActionMeasurements>,
    ) -> crate::Result<Vec<f32>> {
        validation::validate_episode_count(episodes)?;
        let mut env = make_env(seed)?;
        let mut returns = Vec::with_capacity(episodes);
        for _ in 0..episodes {
            let mut obs = env.reset()?;
            let mut total = 0.0f32;
            for _ in 0..max_episode_steps {
                let action = self
                    .greedy_action(&obs)
                    .map_err(|error| error.at_phase(crate::TrainerPhase::Evaluate))?;
                let step = env.step(action)?;
                if let Some(measurements) = measurements.as_deref_mut() {
                    measurements.record(
                        0,
                        &<Discrete as ActionSpace>::measurement_values(&action)?,
                        step.terminated || step.truncated,
                    )?;
                }
                total += step.reward;
                obs = step.observation;
                if step.terminated || step.truncated {
                    break;
                }
            }
            if let Some(measurements) = measurements.as_deref_mut() {
                measurements.end_episode(0)?;
            }
            returns.push(total);
        }
        Ok(returns)
    }
}

impl<E: DiscreteEnv> RoundLoop<E> for TdMpc2 {
    fn collect_round(
        &mut self,
        env: &mut E,
        episodes: usize,
        rng: &mut StdRng,
    ) -> crate::Result<()> {
        let max_episode_steps = self.config.max_episode_steps;
        for _ in 0..episodes {
            self.collect_one_episode(env, rng, max_episode_steps)?;
        }
        Ok(())
    }

    fn evaluate<F: Fn(u64) -> crate::Result<E>>(
        &self,
        eval_env: &mut E,
        _make_env: &F,
        _eval_seed: u64,
        episodes: usize,
    ) -> crate::Result<f32> {
        // Discrete's convention: the PERSISTENT `eval_env`;
        // `make_env`/`eval_seed` are continuous's convention, unused here.
        self.evaluate_on(eval_env, episodes, self.config.max_episode_steps)
    }
}

impl RoundUpdate for TdMpc2 {
    type Space = Discrete;

    fn update_round(&mut self, rng: &mut StdRng) -> crate::Result<f32> {
        let loss = self.update(rng)?;
        self.losses.push(loss);
        Ok(loss)
    }

    /// Collects `episodes` complete episodes total from the persistent lane pool, ONE batched
    /// plan + ONE [`crate::lanes_support::Lanes::step_all`] sweep per super-step.
    ///
    /// NOTE: each call here starts every lane's episode bookkeeping FRESH: one call collects
    /// exactly one round, so no in-progress episode carries across a round boundary. This
    /// matches the convention continuous TD-MPC2's OWN vectorized collector already uses
    /// (it too drops every unfinished episode, i.e. any lane's
    /// in-progress episode at the round boundary).
    ///
    /// Check the episode count after each full sweep because `step_all` cannot skip lanes;
    /// episodes finished beyond the requested count stay in the result. Existing recorded traces use
    /// `num_envs == 1`; `tdmpc2_vectorized_is_deterministic` checks that this collector is
    /// deterministic.
    fn collect_round_vectorized(
        &mut self,
        lanes: &mut LaneSet<'_, Discrete>,
        episodes: usize,
        rng: &mut StdRng,
    ) -> crate::Result<()> {
        let result = (|| {
            // Discrete TD-MPC2 collects from the PERSISTENT pool (built once by the caller), so it
            // never calls `rebuild` — only Dreamer continuous wants fresh envs per round.
            let lanes = &mut *lanes.lanes;
            let n = lanes.num_lanes();
            let max_episode_steps = self.config.max_episode_steps;
            if let Some(measurements) = self.action_measurements.as_mut() {
                // Validate the entire geometry and close tails before reset_all can touch any env.
                for lane in 0..n {
                    measurements.flush_lane(lane)?;
                }
            }
            let empty = || EpisodeData {
                observations: Vec::new(),
                actions: Vec::new(),
                rewards: Vec::new(),
                len: 0,
                terminated: false,
            };
            let mut obs: Vec<Vec<f32>> = lanes.reset_all()?;
            // PER-LANE in-progress episode buffers: the shared `self.cur_*` buffer that
            // `observe_transition` writes is single-env only — funnelling N interleaved lanes
            // through it flushes a mixed-lane blob on the first done. Each lane accumulates its own
            // `EpisodeData` and flushes independently on its own done (matches continuous TD-MPC2's
            // vectorized collector).
            let mut cur: Vec<EpisodeData> = (0..n).map(|_| empty()).collect();
            let mut episode_steps = vec![0usize; n];
            let mut collected = 0usize;
            while collected < episodes {
                // Pass 1 — ONE batched plan, then the per-lane ε draws in ascending lane order off
                // those pre-sweep parameters (`explore_action_batch`, untouched).
                let actions = self
                    .explore_action_batch(&obs, rng)
                    .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))?;
                // Pass 2 — ONE sweep: every lane stepped ascending, an env-reported boundary
                // auto-reset inside that lane's turn (`SameStep`).
                let rows = lanes.step_all(&actions)?;
                // Pass 3 — ascending-lane bookkeeping.
                // `cap_reset[i]` marks a lane the COLLECTOR's step cap cut while the env reported
                // no boundary of its own: the only lanes the sweep left un-reset, and the only ones
                // `reset_masked` may select.
                let mut cap_reset = vec![false; n];
                for (i, row) in rows.into_iter().enumerate() {
                    let SweepRow {
                        next_observation,
                        reward,
                        terminated,
                        truncated,
                        ..
                    } = row;
                    cur[i].observations.extend_from_slice(&obs[i]);
                    let mut onehot = vec![0.0f32; self.n_actions];
                    onehot[actions[i]] = 1.0;
                    cur[i].actions.extend_from_slice(&onehot);
                    cur[i].rewards.push(reward);
                    cur[i].len += 1;
                    episode_steps[i] += 1;
                    let capped = episode_steps[i] >= max_episode_steps;
                    let done = terminated || truncated || capped;
                    if let Some(measurements) = self.action_measurements.as_mut() {
                        measurements.record(i, &[actions[i] as f32], done)?;
                    }
                    if done {
                        cur[i].terminated = terminated;
                        replay::push_replay_capped(
                            &mut self.replay,
                            mem::replace(&mut cur[i], empty()),
                            self.config.replay_capacity_episodes,
                        );
                        self.episodes_this_round += 1;
                        collected += 1;
                        episode_steps[i] = 0;
                        // The env's own boundary was already autoreset by the sweep; only the cap
                        // needs a reset here.
                        cap_reset[i] = !terminated && !truncated;
                    }
                    // On an env-reported boundary this is the substrate's reset observation;
                    // otherwise the plain step observation. A cap-only lane is overwritten by its
                    // masked reset just below.
                    obs[i] = next_observation;
                }
                // ONE masked reset for the cap-truncated lanes (a no-op when none were cut).
                for (i, observation) in lanes.reset_masked(&cap_reset)?.into_iter().enumerate() {
                    if let Some(observation) = observation {
                        obs[i] = observation;
                    }
                }
            }
            if let Some(measurements) = self.action_measurements.as_mut() {
                for lane in 0..n {
                    measurements.flush_lane(lane)?;
                }
            }
            Ok(())
        })();
        if result.is_err() {
            self.action_measurements = None;
        }
        result
    }

    /// Advances `self.round` once after `updates_per_round`, driving
    /// [`Self::explore_eps`]'s ε-decay and [`Self::scheduled_lr`]'s LR-decay schedules.
    fn round_completed(&mut self) -> crate::Result<()> {
        self.round += 1;
        self.rounds_run += 1;
        self.round_health.push(self.update_health.take()?);
        Ok(())
    }

    fn last_round_health(&self) -> Option<&Health> {
        self.round_health.last()
    }

    fn should_evaluate(&self, round: usize, rounds: usize) -> bool {
        eval_due(self.config.eval_every, round, rounds)
    }

    fn finish_round_measurement(&mut self, round: u64) -> crate::Result<Option<MetricEvent>> {
        self.action_measurements
            .as_mut()
            .map(|measurements| measurements.finish_interval(round))
            .transpose()
    }

    fn activate_member(&mut self, member: usize) {
        if member != self.active {
            self.load_member(member);
        }
    }

    fn configure_member(&mut self, member: usize, config: &crate::RunConfig) -> crate::Result<()> {
        self.set_member(member, config)
    }
}

// --- orchestration --------------------------------------------------------
