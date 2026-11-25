use crate::toolkit::nets::GaussianParameters;
use crate::world_model::RoundMetric;
use burn::module::Module;
use burn::tensor::{Tensor, TensorData};
use rand::rngs::StdRng;
use rand_distr::StandardNormal;

use super::super::learner::{DreamerLearner, RoundHealth};
use super::super::{DreamerConfig, WorldModelConfig};
use super::behaviour::{
    ContinuousBehaviourLosses, behaviour_losses_continuous, behaviour_losses_continuous_pathwise,
};
use crate::reinforce_continuous::GaussianPolicy;
use crate::round_loop::{LaneSet, RoundLoop, RoundUpdate, eval_due};
use crate::space::Continuous;
use crate::toolkit::backend::Device;
use crate::toolkit::env::ContinuousEnv;
use crate::toolkit::health::Health;
use crate::toolkit::replay::EpisodeData;
use crate::toolkit::rssm::{Rssm, RssmConfig};
use crate::toolkit::smoothness::ActionMeasurements;
use crate::toolkit::{backend, distributions};
use crate::{MetricEvent, validation};
use std::slice;

/// Continuous-action Dreamer agent. Mirrors `super::super::Dreamer` field-for-field, with a
/// `GaussianPolicy` actor and the action-box affine (`mid`/`half`) + bounds precomputed
/// as `[1, act_dim]` device tensors (broadcast over the batch each imagined step).
///
/// Parameters, optimiser moments, and update state live in the shared `DreamerLearner`; this type
/// keeps acting, collection, evaluation, random-action prefill, reported traces, and run-loop
/// knobs.
pub(super) struct DreamerContinuous {
    pub(super) learner: DreamerLearner<GaussianPolicy>,
    /// The world-model update's config (a mixed section the learner borrows — see
    /// [`super::super::learner`]'s module docs); its `snapshot_count`/`episodes_per_snapshot` also size
    /// the random-action prefill.
    pub(super) world_model: WorldModelConfig,
    /// Base seed for the per-round vectorized lane rebuild.
    pub(super) seed: u64,
    /// World-model gradient steps per online round.
    pub(super) wm_steps_per_round: usize,
    /// World-model gradient steps on the prefill buffer, before the online loop.
    pub(super) pretrain_wm_steps: usize,
    /// Real-env evaluation cadence (rounds).
    pub(super) eval_every: usize,
    /// Emit per-round progress logs. Logging-only.
    pub(super) verbose: bool,
    /// Optional FIFO episode cap enforced on every replay mutation (`DreamerConfig`'s field of the
    /// same name; `None` = unbounded, the default used for fixed-value comparisons).
    pub(super) replay_capacity_episodes: Option<usize>,
    // action box: bounds (host, for env clamping) + the affine/bounds device tensors.
    pub(super) act_dim: usize,
    pub(super) action_low: Vec<f32>,
    pub(super) action_high: Vec<f32>,
    pub(super) action_mid: Tensor<2>,  // [1, act_dim]
    pub(super) action_half: Tensor<2>, // [1, act_dim]
    pub(super) low_t: Tensor<2>,       // [1, act_dim]
    pub(super) high_t: Tensor<2>,      // [1, act_dim]
    pub(super) replay: Vec<EpisodeData>,
    /// Private interval-owned measurements of successfully executed training actions.
    /// `None` leaves the default collection path free of trace buffers and action conversion.
    pub(super) action_measurements: Option<ActionMeasurements>,
    pub(super) imagined_returns: Vec<f32>,
    pub(super) actor_losses: Vec<f32>,
    pub(super) critic_losses: Vec<f32>,
    /// Per-round `(actor, critic, imagined)` means — one entry per `update_round`, the
    /// summary a `StepTrainer`/`MetricEvent` logs (the per-AC-step full traces stay in
    /// `imagined_returns`/`actor_losses`/`critic_losses`).
    pub(super) round_metrics: Vec<RoundMetric>,
    /// Per-round health, one entry per completed round beside `round_metrics`.
    pub(super) round_health: Vec<Health>,
    /// 0-based round counter for the vectorized collection env seeds (`seed + n*num_envs`),
    /// reset to 0 at the start of each run (NOT the learner's round, which is resume-offset).
    pub(super) vec_round: usize,
}

impl DreamerContinuous {
    /// Build the model + Gaussian actor + critic for a continuous env of the given dims.
    /// Assumes the caller has just called `WmBackend::seed`; the init order
    /// (Rssm → Actor → Critic) is load-bearing for reproducibility, matching
    /// [`super::super::Dreamer::new`].
    pub(super) fn new(
        config: &DreamerConfig,
        obs_dim: usize,
        act_dim: usize,
        action_low: Vec<f32>,
        action_high: Vec<f32>,
        device: &Device,
    ) -> Self {
        let mut world_model = config.world_model.clone();
        world_model.rssm.obs_dim = obs_dim;
        // The GRU action-input WIDTH is `act_dim` for continuous (`n_actions` one-hot
        // for discrete). The whole world-model pipeline reads this field as the width only.
        world_model.rssm.n_actions = act_dim;
        let rssm = world_model.rssm.clone();
        let hidden = rssm.hidden;
        let learner = DreamerLearner::new(
            &config.hyper(),
            rssm,
            device,
            // `actor_grad_clip` clips each actor parameter's gradient norm — the pathwise actor
            // backprops through the full imagined GRU unroll, so the gradient can explode without
            // clipping (the stabilizer TD-MPC2's continuous agent relies on). `None` = unclipped.
            config.actor_grad_clip,
            move |state_dim, device| GaussianPolicy::new(state_dim, act_dim, hidden, device),
            // A DETACHED value-copy for the EMA target (`soft_update(tau=0)` = copy live, detached
            // — same numbers a bare `clone()` gives, so the score-function path is byte-unchanged).
            // The detach matters for the PATHWISE actor: it reads the target critic ON-TAPE, and a
            // bare clone shares the live critic's autodiff nodes on the first AC step (the "Node
            // should have a step registered" panic); later steps' `soft_update` already detach.
            |critic| critic.clone().soft_update(critic, 0.0),
        );

        let mid: Vec<f32> = action_low
            .iter()
            .zip(&action_high)
            .map(|(lo, hi)| 0.5 * (lo + hi))
            .collect();
        let half: Vec<f32> = action_low
            .iter()
            .zip(&action_high)
            .map(|(lo, hi)| 0.5 * (hi - lo))
            .collect();
        let row = |v: Vec<f32>| Tensor::<2>::from_data(TensorData::new(v, [1, act_dim]), device);

        Self {
            learner,
            world_model,
            seed: config.seed,
            wm_steps_per_round: config.wm_steps_per_round,
            pretrain_wm_steps: config.pretrain_wm_steps,
            eval_every: config.eval_every,
            verbose: config.verbose,
            replay_capacity_episodes: config.replay_capacity_episodes,
            act_dim,
            action_mid: row(mid),
            action_half: row(half),
            low_t: row(action_low.clone()),
            high_t: row(action_high.clone()),
            action_low,
            action_high,
            replay: Vec::new(),
            action_measurements: None,
            imagined_returns: Vec::new(),
            actor_losses: Vec::new(),
            critic_losses: Vec::new(),
            round_metrics: Vec::new(),
            round_health: Vec::new(),
            vec_round: 0,
        }
    }

    #[must_use]
    pub(super) const fn model(&self) -> &Rssm {
        self.learner.model()
    }
    #[must_use]
    pub(super) const fn actor(&self) -> &GaussianPolicy {
        self.learner.actor()
    }
    /// The derived RSSM shape — what acting and collection size themselves from.
    #[must_use]
    pub(super) const fn rssm(&self) -> &RssmConfig {
        self.learner.rssm()
    }
    #[must_use]
    pub(super) const fn device(&self) -> &Device {
        self.learner.device()
    }

    /// Fresh per-episode recurrent GRU state `[n, hidden]`.
    #[must_use]
    pub(super) fn begin_state(&self, n: usize) -> Tensor<2> {
        Tensor::<2>::zeros([n, self.rssm().hidden], self.device())
    }

    /// Batched recurrent act over `n` observations: encode → posterior latent → actor
    /// Gaussian → per-env host sample (or greedy mean) → clip to the box → advance all N
    /// GRU states in ONE step. Returns the executed (clipped) actions `[n][act_dim]` and
    /// the advanced state. `explore` draws `n * act_dim` standard-normal values from `rng`
    /// (env-major, dim-minor) so a fixed seed reproduces the run.
    pub(super) fn act_batch(
        &self,
        observations: &[Vec<f32>],
        h: &Tensor<2>,
        explore: bool,
        rng: &mut StdRng,
    ) -> crate::Result<(Vec<Vec<f32>>, Tensor<2>)> {
        use rand::RngExt;
        let n = observations.len();
        let action_dim = self.act_dim;
        // Act without autodiff, networks and inputs alike: every operation on an autodiff tensor
        // registers a graph step that only a later `backward()` frees, so evaluation (which never
        // runs one) would grow the graph with every step. The backend's softmax kernel replaces
        // autodiff's composed one here, so the latent can differ from training's in the last bit.
        let model = self.model().valid();
        let actor = self.actor().valid();
        let device = backend::inference_device(self.device());
        let h = h.clone().inner();
        let mut flat = Vec::with_capacity(n * self.rssm().obs_dim);
        for obs in observations {
            flat.extend_from_slice(obs);
        }
        let obs_t =
            Tensor::<2>::from_data(TensorData::new(flat, [n, self.rssm().obs_dim]), &device);
        let feature = model.encoder.forward(obs_t);
        let post = model
            .posterior
            .forward(Tensor::cat(vec![h.clone(), feature], 1))
            .reshape([n, self.rssm().groups, self.rssm().classes]);
        let z = distributions::soft_latent_unimix(post, self.rssm().unimix); // [n, latent]
        let state = Tensor::cat(vec![h.clone(), z.clone()], 1);
        let GaussianParameters {
            mean: mean_raw,
            log_std,
        } = actor.forward(state);
        // Bounded mean + std, exported to host for sampling (matches `crate::space::Continuous`).
        let mean =
            self.action_mid.clone().inner() + self.action_half.clone().inner() * mean_raw.tanh();
        // Mean rows then std rows, read in one transfer.
        let mut mean_h = backend::host_vec::<f32, _, _>(
            Tensor::cat(vec![mean, log_std.exp()], 0),
            "mean and std",
        )?;
        let std_h = mean_h.split_off(n * action_dim);
        validation::validate_policy_values(&mean_h, "Dreamer")?;
        validation::validate_policy_values(&std_h, "Dreamer")?;

        let mut executed = vec![0.0f32; n * action_dim]; // flat [n, act_dim], fed to the GRU
        let mut actions: Vec<Vec<f32>> = Vec::with_capacity(n);
        for lane in 0..n {
            let mut action = vec![0.0f32; action_dim];
            for dim in 0..action_dim {
                let mu = mean_h[lane * action_dim + dim];
                let raw = if explore {
                    let eps: f32 = rng.sample(StandardNormal);
                    mu + std_h[lane * action_dim + dim] * eps
                } else {
                    mu
                };
                let clipped = raw.clamp(self.action_low[dim], self.action_high[dim]);
                action[dim] = clipped;
                executed[lane * action_dim + dim] = clipped;
            }
            actions.push(action);
        }
        let action_t = Tensor::<2>::from_data(TensorData::new(executed, [n, action_dim]), &device);
        let h_next = model.gru.step(Tensor::cat(vec![z, action_t], 1), h);
        Ok((actions, Tensor::from_inner(h_next)))
    }

    /// DIAGNOSTIC: how much of the UPRIGHT region has the collection covered? For Pendulum
    /// `obs[0]` is `symlog(cos θ)` (upright `cos θ≈1 → symlog≈0.693`; bottom `cos θ≈-1 → ≈-0.693`).
    /// Returns `(total states, max symlog(cos θ) ever stored, fraction with symlog(cos θ) > 0.5`
    /// i.e. `cos θ > ~0.65`, within ~49° of the top`)`. If `max` stays well below ~0.69 and the
    /// fraction is ~0, the replay never sees upright → a DATA wall (no world-model machinery can
    /// help; directed/planning exploration is needed), distinct from a learning wall.
    #[cfg(test)]
    #[must_use]
    pub(super) fn replay_upright_stats(&self) -> (usize, f32, f32) {
        let obs_dim = self.rssm().obs_dim.max(1);
        let (mut total, mut near, mut max_c) = (0usize, 0usize, f32::NEG_INFINITY);
        for ep in &self.replay {
            for i in 0..(ep.observations.len() / obs_dim) {
                let c = ep.observations[i * obs_dim]; // symlog(cos θ)
                total += 1;
                if c > max_c {
                    max_c = c;
                }
                if c > 0.5 {
                    near += 1;
                }
            }
        }
        let frac = if total > 0 {
            near as f32 / total as f32
        } else {
            0.0
        };
        (total, max_c, frac)
    }

    /// One round of the active behaviour's actor+critic training purely in imagination. Returns
    /// the round-mean `(actor, critic, imagined)` (mirrors `super::super::Dreamer`'s AC block, and shares
    /// every implementation of it through the learner). `record` appends the per-step traces (the
    /// lead member's alone in a population). Stores the advanced return-spread EMA; the caller
    /// advances the learner's round (the entropy schedule reads it PRE-increment).
    pub(super) fn ac_round(
        &mut self,
        rng: &mut StdRng,
        health: &mut RoundHealth,
        record: bool,
    ) -> Result<RoundMetric, super::super::AcRoundStop> {
        // Entropy schedule (linear decay across the run; constant when `entropy_coef_end` None).
        let entropy_coef = self.learner.entropy_coef();
        let mut range_ema = self.learner.return_range_ema();
        // Imagination actor: score-function (default) or dynamics-backprop (`pathwise`).
        let losses: ContinuousBehaviourLosses = if self.learner.hyper().pathwise {
            behaviour_losses_continuous_pathwise
        } else {
            behaviour_losses_continuous
        };

        let ac_steps = self.learner.hyper().ac_steps_per_round;
        let mut actor_sum = 0.0f32;
        let mut critic_sum = 0.0f32;
        let mut imagined_sum = 0.0f32;
        for _ in 0..ac_steps {
            // The imagination root is drawn with `rssm.unimix` — the same mix `run_sequence` fit
            // the heads on and the same one every LATER step of both imagination branches applies
            // to the prior. The default `unimix` is zero, where the mix is inert; TOML can
            // configure `[world_model.rssm] unimix` for both training and imagination.
            //
            // The root is a replay-prefix posterior state: the recursion is replayed over the
            // `imag_root_prefix` steps before the sampled index, so the rollout starts where the
            // deployed policy would be rather than at zero recurrent depth. The continuous replay
            // stores SYMLOGGED observations, and the prefix reads the same stored rows the
            // world-model recursion does, so both see one convention.
            let (h0, z0) = self.learner.imagination_roots(&self.replay, rng);
            let (actor_loss, critic_loss, imagined) = losses(
                self.learner.model(),
                self.learner.actor(),
                self.learner.critic(),
                self.learner.target_critic(),
                self.learner.twohot(),
                self.learner.hyper(),
                entropy_coef,
                &mut range_ema,
                self.learner.rssm(),
                &self.action_mid,
                &self.action_half,
                &self.low_t,
                &self.high_t,
                h0,
                z0,
                self.learner.device(),
                rng,
            )?;
            let (actor_value, critic_value) =
                super::super::behaviour_step_values(&actor_loss, &critic_loss, imagined)?;
            if record {
                self.actor_losses.push(actor_value);
                self.critic_losses.push(critic_value);
                self.imagined_returns.push(imagined);
            }
            actor_sum += actor_value;
            critic_sum += critic_value;
            imagined_sum += imagined;

            // Critic step, then actor step (both from the same forward), then the slow EMA of the
            // value target — one implementation, shared with the discrete face.
            self.learner
                .apply_behaviour_step(actor_loss, critic_loss, health);
        }
        self.learner.store_return_range_ema(range_ema);
        let n = ac_steps.max(1) as f32;
        Ok(RoundMetric {
            actor: actor_sum / n,
            critic: critic_sum / n,
            imagined: imagined_sum / n,
        })
    }

    /// Greedy (policy-mean) real-env eval: `episodes` fresh episodes from `make_env(seed)`,
    /// carrying the per-episode GRU state. Inference only; greedy draws no host RNG (the
    /// mean is deterministic). Returns the per-episode returns.
    pub(super) fn eval_greedy<E: ContinuousEnv, F>(
        &self,
        make_env: &F,
        seed: u64,
        episodes: usize,
        mut measurements: Option<&mut ActionMeasurements>,
    ) -> crate::Result<Vec<f32>>
    where
        F: Fn(u64) -> crate::Result<E>,
    {
        use rand::SeedableRng;
        let max_steps = self.world_model.reinforce.max_episode_steps;
        let mut rng = StdRng::seed_from_u64(seed);
        let mut returns = Vec::with_capacity(episodes);
        for e in 0..episodes {
            let mut env = make_env(seed.wrapping_add(e as u64))?;
            let mut obs = symlog_obs(&env.reset()?);
            let mut h = self.begin_state(1);
            let mut total = 0.0f32;
            for _ in 0..max_steps {
                let (actions, h_next) =
                    self.act_batch(slice::from_ref(&obs), &h, false, &mut rng)?;
                let step = env.step(&actions[0])?;
                if let Some(measurements) = measurements.as_deref_mut() {
                    measurements.record_executed(
                        0,
                        &actions[0],
                        step.terminated || step.truncated,
                    )?;
                }
                total += step.reward;
                h = h_next;
                if step.terminated || step.truncated {
                    break;
                }
                obs = symlog_obs(&step.observation);
            }
            if let Some(measurements) = measurements.as_deref_mut() {
                measurements.end_episode(0)?;
            }
            returns.push(total);
        }
        Ok(returns)
    }
}

/// Symlog compression `sign(x)·ln(1+|x|)` applied per observation component, so the shared
/// RSSM sees a scale-balanced observation. Pendulum's `θ̇ ∈ [-8,8]` vs `cos/sin ∈ [-1,1]`
/// would otherwise dominate the encoder/decoder MSE and starve the swing-up signal — the
/// classic DreamerV3 motivation. Applied at EVERY env-obs ingestion (collection, prefill,
/// eval); the decoder reconstructs in this compressed space (internal — the eval return
/// always uses the env's RAW reward, never touched).
#[must_use]
pub(super) fn symlog_obs(raw: &[f32]) -> Vec<f32> {
    raw.iter()
        .map(|&x| x.signum() * (1.0 + x.abs()).ln())
        .collect()
}

#[must_use]
pub(super) const fn empty_episode() -> EpisodeData {
    EpisodeData {
        observations: Vec::new(),
        actions: Vec::new(),
        rewards: Vec::new(),
        len: 0,
        terminated: false,
    }
}

impl RoundUpdate for DreamerContinuous {
    type Space = Continuous;

    /// Continuous Dreamer rebuilds a FRESH lane set each round (diverse start-state coverage
    /// across the growing replay), lane `i` seeded `config.seed + vec_round·num_envs + i` — so it
    /// uses the persistent pool only for its WIDTH and collects from the rebuilt set.
    fn collect_round_vectorized(
        &mut self,
        lanes: &mut LaneSet<'_, Continuous>,
        episodes: usize,
        rng: &mut StdRng,
    ) -> crate::Result<()> {
        let num_envs = lanes.lanes.num_lanes();
        let round_seed = self
            .seed
            .wrapping_add((self.vec_round as u64).wrapping_mul(num_envs as u64));
        self.vec_round += 1;
        if let Err(error) = self.validate_and_flush_measurements(num_envs) {
            self.action_measurements = None;
            return Err(error);
        }
        let mut round_lanes = match (lanes.rebuild)(round_seed) {
            Ok(lanes) => lanes,
            Err(error) => {
                self.action_measurements = None;
                return Err(error);
            }
        };
        self.collect_vectorized(&mut round_lanes, episodes, rng)
    }

    /// One round = a world-model update then an actor+critic imagination update (composite;
    /// `updates_per_round == 1`). Records the per-round `(actor, critic, imagined)` means.
    fn update_round(&mut self, rng: &mut StdRng) -> crate::Result<f32> {
        let mut health = RoundHealth::default();
        self.learner
            .update_world_model(
                &self.world_model,
                &self.replay,
                self.wm_steps_per_round,
                rng,
                Some(&mut health),
            )
            .map_err(|error| error.at_phase(crate::TrainerPhase::UpdateWorldModel))?;
        // An in-run population trains every member's actor-critic in index order on the one world
        // model. The active member is the run's lead, which records the round; another member whose
        // objectives turn non-finite stops learning until an exploit replaces it, and any other
        // failure ends the run as the lead's would. Without a population the run's one behaviour is
        // the lead.
        let lead = self.learner.active_member();
        let mut lead_means = None;
        for member in 0..self.learner.member_count() {
            self.learner.activate_member(member);
            if member == lead {
                lead_means = Some(self.ac_round(rng, &mut health, true).map_err(|stop| {
                    stop.into_error()
                        .at_phase(crate::TrainerPhase::UpdateActorValuePlanner)
                })?);
            } else if self.learner.member_healthy(member) {
                let round = match super::super::take_forced_member_stop() {
                    Some(stop) => Err(stop),
                    None => self
                        .ac_round(rng, &mut RoundHealth::default(), false)
                        .map(drop),
                };
                match round {
                    Ok(()) => {}
                    Err(super::super::AcRoundStop::NonFinite(_)) => self.learner.mark_diverged(),
                    // Not divergence: the run fails as it would for the lead, which acts again.
                    Err(super::super::AcRoundStop::Failed(error)) => {
                        self.learner.activate_member(lead);
                        return Err(error.at_phase(crate::TrainerPhase::UpdateActorValuePlanner));
                    }
                }
            }
        }
        self.learner.activate_member(lead);
        // Advance the round (entropy schedule) once, however many members learned in it.
        self.learner.advance_round();
        let RoundMetric {
            actor,
            critic,
            imagined,
        } = lead_means.expect("the lead member learns every round");
        self.round_metrics.push(RoundMetric {
            actor,
            critic,
            imagined,
        });
        self.round_health
            .push(health.finish(self.learner.return_scale())?);
        if self.verbose {
            // Label with the round that just completed (already advanced above).
            tracing::info!(
                target: "oniro::world_model",
                round = self.learner.round().saturating_sub(1),
                actor_loss = actor,
                critic_loss = critic,
                imagined_return = imagined,
                "Dreamer continuous update"
            );
        }
        Ok(actor)
    }

    /// No-op: `update_round` already advances the learner's round (the entropy schedule
    /// reads it pre-increment), so a second bump here would double-count.
    fn round_completed(&mut self) -> crate::Result<()> {
        Ok(())
    }

    fn last_round_health(&self) -> Option<&Health> {
        self.round_health.last()
    }

    fn should_evaluate(&self, round: usize, rounds: usize) -> bool {
        eval_due(self.eval_every, round, rounds)
    }

    fn finish_round_measurement(&mut self, round: u64) -> crate::Result<Option<MetricEvent>> {
        self.action_measurements
            .as_mut()
            .map(|measurements| measurements.finish_interval(round))
            .transpose()
    }

    fn activate_member(&mut self, member: usize) {
        self.learner.activate_member(member);
    }

    fn copy_member(&mut self, recipient: usize, donor: usize) {
        self.learner.copy_member(recipient, donor);
    }

    fn member_healthy(&self, member: usize) -> bool {
        self.learner.member_healthy(member)
    }

    fn configure_member(&mut self, member: usize, config: &crate::RunConfig) -> crate::Result<()> {
        let settings = super::dreamer_continuous_config(config);
        settings.validate()?;
        self.learner.configure_member(member, &settings.hyper());
        Ok(())
    }
}

impl<E: ContinuousEnv> RoundLoop<E> for DreamerContinuous {
    fn collect_round(
        &mut self,
        env: &mut E,
        episodes: usize,
        rng: &mut StdRng,
    ) -> crate::Result<()> {
        for _ in 0..episodes {
            self.collect_episode(env, rng)?;
        }
        self.flush_measurement_lane(0)?;
        Ok(())
    }

    /// Greedy (policy-mean) eval on FRESH per-episode envs from `make_env(eval_seed + e)` —
    /// continuous's convention (ignores the persistent `eval_env`, which it never uses).
    fn evaluate<F: Fn(u64) -> crate::Result<E>>(
        &self,
        _eval_env: &mut E,
        make_env: &F,
        eval_seed: u64,
        episodes: usize,
    ) -> crate::Result<f32> {
        let returns = self.eval_greedy(make_env, eval_seed, episodes, None)?;
        let mean = returns.iter().sum::<f32>() / returns.len().max(1) as f32;
        if self.verbose {
            tracing::info!(
                target: "oniro::world_model",
                round = self.learner.round().saturating_sub(1),
                mean_return = mean,
                "Dreamer continuous evaluation"
            );
        }
        Ok(mean)
    }
}
