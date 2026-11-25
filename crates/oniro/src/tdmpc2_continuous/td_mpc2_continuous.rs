use crate::round_loop::{LaneSet, RoundLoop, RoundUpdate, eval_due};
use crate::space::Continuous;
use crate::tdmpc2::model;
use crate::toolkit::backend::Device;
use crate::toolkit::env::ContinuousEnv;
use crate::toolkit::health::Health;
use crate::toolkit::nets::GaussianParameters;
use crate::toolkit::objectives::TdMpc2LossWeights;
use crate::toolkit::replay::EpisodeData;
use crate::toolkit::smoothness::ActionMeasurements;
use crate::toolkit::{distributions, objectives};
use crate::{MetricEvent, RunConfig, tdmpc2};
use burn::tensor::{Tensor, TensorData};
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};

use super::{TdMpc2ContinuousConfig, collection};
use crate::toolkit::backend;

pub(super) struct TdMpc2Continuous {
    /// Learned model parameters and inference state: latent model, Q ensemble, policy prior,
    /// EMA target Q, action bounds, and MPPI planner ([`model::TdMpc2ContinuousModel`]).
    /// Checkpoint and inference operations go through this model interface.
    pub(super) model: model::TdMpc2ContinuousModel,
    pub(super) config: TdMpc2ContinuousConfig,
    pub(super) device: Device,
    pub(super) obs_dim: usize,
    pub(super) act_dim: usize,
    pub(super) replay: Vec<EpisodeData>,
    /// Optional training-only executed-action measurement. Kept outside the explicit checkpoint
    /// adapter; `None` allocates no collection buffer and performs no action conversion.
    pub(super) action_measurements: Option<ActionMeasurements>,
    /// Cumulative online rounds trained (carried across a resume so the RNG stream
    /// continues deterministically-but-distinctly rather than replaying from seed).
    pub(super) round: usize,
    /// The health of the current round's updates, closed into `round_health` with the round.
    pub(super) update_health: model::UpdateHealth,
    /// Per-round health diagnostics, one entry per completed round.
    pub(super) round_health: Vec<Health>,
    /// Each in-run population member's config; one entry without a population.
    /// Members share everything learned and differ only in [`Self::take_member_settings`]'s
    /// collection and planner settings, so `config` is always the active member's.
    pub(super) members: Vec<TdMpc2ContinuousConfig>,
    pub(super) active: usize,
}

impl TdMpc2Continuous {
    pub(super) fn new(
        config: &TdMpc2ContinuousConfig,
        obs_dim: usize,
        act_dim: usize,
        action_low: Vec<f32>,
        action_high: Vec<f32>,
        device: &Device,
    ) -> Self {
        Self {
            model: model::TdMpc2ContinuousModel::new(
                &config.model_spec(),
                obs_dim,
                act_dim,
                action_low,
                action_high,
                device,
            ),
            config: config.clone(),
            device: device.clone(),
            obs_dim,
            act_dim,
            replay: Vec::new(),
            action_measurements: None,
            round: 0,
            update_health: model::UpdateHealth::default(),
            round_health: Vec::new(),
            members: vec![config.clone()],
            active: 0,
        }
    }

    /// A member's own settings, taken from `from`: the planner's horizon and MPPI block and the
    /// collection noise floor. Everything else is the shared substrate's.
    const fn take_member_settings(
        member: &mut TdMpc2ContinuousConfig,
        from: &TdMpc2ContinuousConfig,
    ) {
        member.horizon = from.horizon;
        member.plan_samples = from.plan_samples;
        member.plan_pi_samples = from.plan_pi_samples;
        member.plan_elites = from.plan_elites;
        member.plan_iters = from.plan_iters;
        member.plan_temperature = from.plan_temperature;
        member.plan_init_std = from.plan_init_std;
        member.plan_min_std = from.plan_min_std;
        member.explore_std = from.explore_std;
    }

    /// Act and plan as `member` from now on.
    pub(super) fn load_member(&mut self, member: usize) {
        self.active = member;
        self.config = self.members[member].clone();
        self.model.set_planner(&self.config.model_spec());
    }

    /// Choose an action for `obs`: plan, then execute the refitted first-step
    /// mean (`explore = false`) or a bound-clamped Gaussian sample around it.
    pub(super) fn act(
        &self,
        obs: &[f32],
        explore: bool,
        rng: &mut StdRng,
    ) -> crate::Result<Vec<f32>> {
        let (mean, std) = self.model.plan_from_obs(obs, 1, rng)?.remove(0);
        Ok(if explore {
            self.explore_sample(&mean, &std, rng)
        } else {
            mean
        })
    }

    /// Batched [`Self::act`]: plan for N observations at once, then execute per env — the refitted
    /// mean (`explore = false`) or a bound-clamped Gaussian sample around it (the execution noise
    /// draws `d` values per env, in env order). At `N == 1` this reduces exactly to [`Self::act`].
    pub(super) fn act_batch(
        &self,
        observations: &[Vec<f32>],
        explore: bool,
        rng: &mut StdRng,
    ) -> crate::Result<Vec<Vec<f32>>> {
        let n = observations.len();
        let flat = observations.concat();
        let plans = self.model.plan_from_obs(&flat, n, rng)?;
        Ok(plans
            .into_iter()
            .map(|(mean, std)| {
                if explore {
                    self.explore_sample(&mean, &std, rng)
                } else {
                    mean
                }
            })
            .collect())
    }

    /// The collection-time execution noise: a Gaussian sample around the refitted first-step plan,
    /// with the `explore_std` floor applied per dim and the result clamped back into the env's box.
    /// One `d`-draw per call, in dim order — the draw order both entries always had.
    pub(super) fn explore_sample(&self, mean: &[f32], std: &[f32], rng: &mut StdRng) -> Vec<f32> {
        let (low, high) = (self.model.action_low(), self.model.action_high());
        mean.iter()
            .zip(std)
            .enumerate()
            .map(|(k, (m, s))| {
                let floor = self.config.explore_std * 0.5 * (high[k] - low[k]);
                let s = s.max(floor);
                let eps: f32 = <StandardNormal as Distribution<f32>>::sample(&StandardNormal, rng);
                (m + s * eps).clamp(low[k], high[k])
            })
            .collect()
    }

    /// One gradient update: the combined model + value loss on a transition
    /// batch (consistency, reward, continuation, TD toward the EMA target at
    /// the policy's mean next action), then a separate policy step maximising
    /// the ensemble-min Q of the policy's reparameterised action.
    pub(super) fn update(&mut self, rng: &mut StdRng) -> crate::Result<f32> {
        let b = self.config.batch_size;
        let t = collection::sample_transitions(&self.replay, b, self.obs_dim, self.act_dim, rng);
        let device = self.device.clone();

        let col = |data: Vec<f32>, cols: usize| {
            Tensor::<2>::from_data(TensorData::new(data, [b, cols]), &device)
        };

        let z = self.model.encode(col(t.obs.clone(), self.obs_dim));
        let act = col(t.act.clone(), self.act_dim);
        let z_next_real = self
            .model
            .encode(col(t.next_obs.clone(), self.obs_dim))
            .detach();
        let step = self.model.predict(z.clone(), act.clone());
        let z_next_pred = step.next;

        let cmask = col(t.cmask.clone(), 1);
        let reward_t = col(t.reward.clone(), 1);
        let done = col(t.done, 1);
        // (1 - done): the continuation BCE target and the TD-bootstrap mask, so
        // compute it once and reuse.
        let not_done = done.neg().add_scalar(1.0);

        let consistency = ((z_next_pred - z_next_real.clone())
            .powf_scalar(2.0)
            .mean_dim(1)
            * cmask)
            .mean();
        let reward_loss = (step.reward - reward_t.clone()).powf_scalar(2.0).mean();
        let cont_loss = distributions::continue_bce(
            step.cont_logit,
            not_done.clone(),
            self.config.continue_pos_weight,
        )
        .mean();

        // TD target: y = r + γ (1 - done) minₑ Q_target(z', π_mean(z')).
        let a_next = self.model.policy_mean_action(z_next_real.clone()).detach();
        let target_min = self.model.target_q_min(z_next_real, a_next).detach();
        let y = (reward_t + target_min.mul(not_done).mul_scalar(self.config.gamma)).detach();
        // NOTE (same convention as the discrete agent): `value_coef` is PER HEAD. The per-head TD
        // MSEs are SUMMED over the `num_q` critics (not averaged), so the effective TD-loss weight is
        // `value_coef * num_q` while consistency/reward/continuation each contribute a single mean.
        // Changing `num_q` therefore rescales the TD gradient against the world-model heads.
        // Deliberate (each head gets its own full-strength gradient); tune `value_coef` accordingly.
        let td_loss = tdmpc2::sum_td_mse(
            Tensor::<1>::zeros([1], &device),
            self.model.q_values(z.clone(), act),
            &y,
            None,
        );

        let health = &mut self.update_health;
        health.consistency.add(consistency.clone().inner());
        health.reward.add(reward_loss.clone().inner());
        health.continuation.add(cont_loss.clone().inner());
        health.value.add(td_loss.clone().inner());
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
            None,
        );
        let loss_val = backend::host_vec::<f32, _, _>(total.clone(), "loss")?[0];
        self.model
            .optimise(total, self.config.learning_rate, &mut self.update_health);

        // Policy step: maximise minₑ Q(z, π(z)) with the reparameterised sample
        // (z detached — the policy must not steer the encoder), plus the
        // entropy proxy. The Q values are read AFTER the model step, as they always were.
        let z_pi = z.detach();
        let GaussianParameters { mean: mu, log_std } = self.model.policy_forward(z_pi.clone());
        let noise: Vec<f32> = (0..b * self.act_dim)
            .map(|_| <StandardNormal as Distribution<f32>>::sample(&StandardNormal, rng))
            .collect();
        let eps = Tensor::<2>::from_data(TensorData::new(noise, [b, self.act_dim]), &device);
        let a_pi = self.model.squash(mu + log_std.clone().exp().mul(eps));
        let q_pi = tdmpc2::ensemble_min(&self.model.q_values(z_pi, a_pi));
        let entropy_proxy = log_std.mean();
        let pi_loss = q_pi.mean().neg() - entropy_proxy.mul_scalar(self.config.entropy_coef);
        let pi_val = backend::host_vec::<f32, _, _>(pi_loss.clone(), "policy loss")?[0];
        self.model
            .optimise_policy(pi_loss, self.config.policy_lr, &mut self.update_health);

        self.model.polyak_target();
        // The reported loss is the model loss; a non-finite policy loss replaces it so the
        // divergence guard refuses a NaN policy instead of checkpointing it.
        Ok(if pi_val.is_finite() { loss_val } else { pi_val })
    }

    /// Greedy (plan-mean) per-episode returns over fresh envs; deterministic for
    /// a fixed seed (planning draws from the seeded eval rng).
    pub(super) fn evaluate_episodes<E, F>(
        &self,
        make_env: &F,
        seed: u64,
        episodes: usize,
        mut measurements: Option<&mut ActionMeasurements>,
    ) -> crate::Result<Vec<f32>>
    where
        E: ContinuousEnv,
        F: Fn(u64) -> crate::Result<E>,
    {
        use rand::SeedableRng;
        let mut returns = Vec::with_capacity(episodes);
        for e in 0..episodes {
            let mut env = make_env(seed.wrapping_add(e as u64))?;
            let mut rng = StdRng::seed_from_u64(seed.wrapping_add(1000 + e as u64));
            let mut obs = env.reset()?;
            let mut total = 0.0f32;
            for _ in 0..self.config.max_episode_steps {
                let action = self
                    .act(&obs, false, &mut rng)
                    .map_err(|error| error.at_phase(crate::TrainerPhase::Evaluate))?;
                let step = env.step(&action)?;
                if let Some(measurements) = measurements.as_deref_mut() {
                    measurements.record_executed(0, &action, step.terminated || step.truncated)?;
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

    /// Mean greedy return — the training curve's eval point.
    pub(super) fn evaluate<E, F>(
        &self,
        make_env: &F,
        seed: u64,
        episodes: usize,
    ) -> crate::Result<f32>
    where
        E: ContinuousEnv,
        F: Fn(u64) -> crate::Result<E>,
    {
        let returns = self.evaluate_episodes(make_env, seed, episodes, None)?;
        Ok(returns.iter().sum::<f32>() / episodes.max(1) as f32)
    }
}

impl RoundUpdate for TdMpc2Continuous {
    type Space = Continuous;

    fn update_round(&mut self, rng: &mut StdRng) -> crate::Result<f32> {
        self.update(rng)
    }

    fn collect_round_vectorized(
        &mut self,
        lanes: &mut LaneSet<'_, Continuous>,
        episodes: usize,
        rng: &mut StdRng,
    ) -> crate::Result<()> {
        // Continuous TD-MPC2 collects from the PERSISTENT lane pool, so it never rebuilds.
        self.collect_episodes_vectorized(lanes.lanes, episodes, rng)
    }

    fn round_completed(&mut self) -> crate::Result<()> {
        self.round += 1;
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

    fn configure_member(&mut self, member: usize, config: &RunConfig) -> crate::Result<()> {
        let settings = super::tdmpc2_continuous_config(config);
        settings.validate()?;
        Self::take_member_settings(&mut self.members[member], &settings);
        if member == self.active {
            self.load_member(member);
        }
        Ok(())
    }
}

impl<E: ContinuousEnv> RoundLoop<E> for TdMpc2Continuous {
    fn collect_round(
        &mut self,
        env: &mut E,
        episodes: usize,
        rng: &mut StdRng,
    ) -> crate::Result<()> {
        for _ in 0..episodes {
            self.collect_episode(env, true, rng)?;
        }
        Ok(())
    }

    /// Uses fresh per-episode envs/RNGs built from `make_env`/`eval_seed`, unlike the
    /// discrete variant's persistent `eval_env`. Matches [`Self::evaluate`] exactly.
    fn evaluate<F: Fn(u64) -> crate::Result<E>>(
        &self,
        _eval_env: &mut E,
        make_env: &F,
        eval_seed: u64,
        episodes: usize,
    ) -> crate::Result<f32> {
        Self::evaluate(self, make_env, eval_seed, episodes)
    }
}
