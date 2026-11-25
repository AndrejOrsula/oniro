//! Discrete Dreamer agent, outcomes, and run stability summary.

use crate::space::ActionSpace;
use crate::world_model::RoundMetric;
use burn::module::Module;
use burn::tensor::{Tensor, TensorData};
use rand::SeedableRng;
use rand::rngs::StdRng;

use super::super::WorldModelConfig;
use super::super::learner::{DreamerLearner, RoundHealth};
use super::dreamer_config::DreamerConfig;

use crate::round_loop::{LaneSet, RoundLoop, RoundUpdate, eval_due};
use crate::space::Discrete;
use crate::toolkit::backend::Device;
use crate::toolkit::env::DiscreteEnv;
use crate::toolkit::health::Health;
use crate::toolkit::lanes::SweepRow;
use crate::toolkit::nets::{Actor, Critic};
use crate::toolkit::replay::EpisodeData;
use crate::toolkit::rssm::{Rssm, RssmConfig};
use crate::toolkit::smoothness::ActionMeasurements;
use crate::toolkit::{backend, distributions, replay};
use crate::validation;
use std::mem;

/// Outcome of behaviour learning: the real-env return at each evaluation point
/// (the proof — a policy trained PURELY in imagination should make the real
/// CartPole return climb), plus diagnostics.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct DreamerOutcome {
    /// Mean real-environment return at each evaluation point.
    pub real_returns: Vec<f32>,
    /// Mean imagined return recorded for each actor-critic update.
    pub imagined_returns: Vec<f32>,
    /// Actor loss recorded for each actor-critic update.
    pub actor_losses: Vec<f32>,
    /// Critic loss recorded for each actor-critic update.
    pub critic_losses: Vec<f32>,
}

/// Stability summary of one Dreamer run's real-eval curve — the quantities the multi-seed sweep
/// aggregates.
///
/// `tail_mean`/`wobble` (mean and std of the last `tail_k` evals) capture the converged level and
/// its round-to-round jitter; `best`/`final_return` bound the curve.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct RunStability {
    /// Mean of the final `tail_k` returns, or the whole curve when it is shorter.
    pub tail_mean: f32,
    /// Population standard deviation of the final `tail_k` returns.
    pub wobble: f32,
    /// Highest return in the evaluation curve.
    pub best: f32,
    /// Most recent return in the evaluation curve.
    pub final_return: f32,
}

/// Summarise a real-eval return curve over its last `tail_k` points (clamped to
/// the curve length). Empty curves yield zeros.
#[must_use]
pub fn run_stability(real_returns: &[f32], tail_k: usize) -> RunStability {
    let n = real_returns.len();
    if n == 0 {
        return RunStability {
            tail_mean: 0.0,
            wobble: 0.0,
            best: 0.0,
            final_return: 0.0,
        };
    }
    let k = tail_k.clamp(1, n);
    let tail = &real_returns[n - k..];
    let tail_mean = tail.iter().sum::<f32>() / k as f32;
    let variance = tail.iter().map(|x| (x - tail_mean).powi(2)).sum::<f32>() / k as f32;
    RunStability {
        tail_mean,
        wobble: variance.sqrt(),
        best: real_returns
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max),
        final_return: real_returns[n - 1],
    }
}

/// Dreamer-style agent: an RSSM world model plus an actor + critic over the latent
/// state `cat(h, z)`. `act` advances a per-episode GRU state `h` (the recurrent RSSM
/// state); `observe_transition` buffers collected episodes into the replay; `update_round`
/// fires once per round (`episodes_per_round` collected episodes), updating the world
/// model on the grown replay and then the actor-critic purely in imagination.
///
/// `self.world_model.rssm` (and the learner's `rssm` copy) carry the env's obs/action dims, set at
/// construction.
///
/// Parameters, optimiser moments, and update state live in `DreamerLearner`; this type keeps
/// acting, collection, evaluation, bootstrap, reported traces, and its run-loop knobs.
pub(crate) struct Dreamer {
    pub(in crate::world_model) learner: DreamerLearner<Actor>,
    /// The world-model update's config AND the behavioural curriculum's — a mixed section the
    /// learner borrows for its one world-model method rather than absorbing (see
    /// [`super::super::learner`]'s module docs).
    pub(super) world_model: WorldModelConfig,
    /// World-model gradient steps per online round.
    wm_steps_per_round: usize,
    /// World-model gradient steps on the prefill buffer, before the online loop.
    pub(super) pretrain_wm_steps: usize,
    /// Real-env evaluation cadence (rounds).
    eval_every: usize,
    /// Optional FIFO episode cap enforced on every replay mutation (`DreamerConfig`'s field of the
    /// same name; `None` = unbounded, the default used for fixed-value comparisons).
    pub(super) replay_capacity_episodes: Option<usize>,
    pub(crate) replay: Vec<EpisodeData>,
    /// Optional executed-action measurement owned by this collection interval.
    pub(in crate::world_model) action_measurements: Option<ActionMeasurements>,
    // in-progress collected episode (the `Agent::observe` buffer).
    pub(super) current_obs: Vec<f32>,
    pub(super) current_act: Vec<f32>,
    pub(super) current_rew: Vec<f32>,
    pub(super) current_len: usize,
    /// Real (environment) return of the most recently completed collected episode.
    pub(crate) last_episode_return: f32,
    pub(crate) episodes_this_round: usize,
    // diagnostics accumulated across learn-steps (read after the run).
    pub(crate) imagined_returns: Vec<f32>,
    pub(crate) actor_losses: Vec<f32>,
    pub(crate) critic_losses: Vec<f32>,
    /// Per-round `(actor_mean, critic_mean, imagined_mean)` summary, recorded by
    /// `RoundUpdate::update_round`.
    /// `run_dreamer`'s per-round `MetricEvent`s and the step-trainer read this (no chunk-and-sum
    /// rebuild); one entry per completed round.
    pub(crate) round_metrics: Vec<RoundMetric>,
    /// Per-round health, one entry per completed round beside `round_metrics`.
    pub(crate) round_health: Vec<Health>,
}

impl Dreamer {
    /// Build the learner for an env of the given dims and declared per-step reward bound
    /// ([`DiscreteEnv::reward_bound`], which caps the imagined λ-returns). Assumes the caller has
    /// just called `WmBackend::seed` so the init draws are deterministic; the load-bearing init
    /// order lives in [`DreamerLearner::new`], which both faces share.
    pub(crate) fn new(
        config: &DreamerConfig,
        obs_dim: usize,
        n_actions: usize,
        reward_bound: f32,
        device: &Device,
    ) -> Self {
        let mut world_model = config.world_model.clone();
        world_model.rssm.obs_dim = obs_dim;
        world_model.rssm.n_actions = n_actions;
        let rssm = world_model.rssm.clone();
        let hidden = rssm.hidden;
        // The one mapper builds the record; only the environment's bound is not the config's.
        let mut hyper = config.hyper();
        hyper.reward_bound = reward_bound;
        let learner = DreamerLearner::new(
            &hyper,
            rssm,
            device,
            // `[dreamer] actor_grad_clip` is a continuous-PATHWISE knob; the discrete imagination
            // actor is score-function and has always run its optimiser unclipped.
            None,
            move |state_dim, device| Actor::new(state_dim, hidden, n_actions, device),
            // The discrete EMA target is a bare value copy of the freshly-initialised critic.
            Critic::clone,
        );
        Self {
            learner,
            world_model,
            wm_steps_per_round: config.wm_steps_per_round,
            pretrain_wm_steps: config.pretrain_wm_steps,
            eval_every: config.eval_every,
            replay_capacity_episodes: config.replay_capacity_episodes,
            replay: Vec::new(),
            action_measurements: None,
            current_obs: Vec::new(),
            current_act: Vec::new(),
            current_rew: Vec::new(),
            current_len: 0,
            last_episode_return: 0.0,
            episodes_this_round: 0,
            imagined_returns: Vec::new(),
            actor_losses: Vec::new(),
            critic_losses: Vec::new(),
            round_metrics: Vec::new(),
            round_health: Vec::new(),
        }
    }

    #[must_use]
    pub(crate) const fn model(&self) -> &Rssm {
        self.learner.model()
    }
    #[must_use]
    pub(crate) const fn actor(&self) -> &Actor {
        self.learner.actor()
    }
    /// The derived RSSM shape — what acting and collection size themselves from.
    #[must_use]
    pub(crate) const fn rssm(&self) -> &RssmConfig {
        self.learner.rssm()
    }
    #[must_use]
    pub(super) const fn device(&self) -> &Device {
        self.learner.device()
    }
    /// Rounds completed (the resume offset a checkpoint carries).
    #[must_use]
    pub(crate) const fn round(&self) -> usize {
        self.learner.round()
    }
}

impl Dreamer {
    /// A fresh per-episode recurrent GRU state `h` (`[1, hidden]`, zeros). Zeros is the crate's
    /// start-state convention, not an arbitrary choice: the world-model training recursion reads
    /// its first posterior at exactly this `h` too (see `toolkit::rssm`'s module docs), so step 0
    /// of a real episode is a state the loss actually fit.
    #[must_use]
    pub(crate) fn begin_episode(&self) -> Tensor<2> {
        Tensor::<2>::zeros([1, self.rssm().hidden], self.device())
    }

    /// Choose one action for `observation`, advancing the per-episode recurrent GRU state `episode`
    /// in place. `explore` samples the actor categorical (ONE host RNG draw); greedy is argmax and
    /// draws nothing.
    pub(crate) fn act(
        &self,
        observation: &[f32],
        episode: &mut Tensor<2>,
        explore: bool,
        rng: &mut StdRng,
    ) -> crate::Result<usize> {
        // Act without autodiff, networks and inputs alike: every operation on an autodiff tensor
        // registers a graph step that only a later `backward()` frees, so evaluation (which never
        // runs one) would grow the graph with every step. The backend's softmax kernel replaces
        // autodiff's composed one here, so the latent can differ from training's in the last bit.
        let model = self.model().valid();
        let actor = self.actor().valid();
        let device = backend::inference_device(self.device());
        let h = episode.clone().inner();
        let obs_t = Tensor::<2>::from_data(
            TensorData::new(observation.to_vec(), [1, self.rssm().obs_dim]),
            &device,
        );
        let feature = model.encoder.forward(obs_t);
        let post = model
            .posterior
            .forward(Tensor::cat(vec![h.clone(), feature], 1))
            .reshape([1, self.rssm().groups, self.rssm().classes]);
        // Unimix as in the world-model training recursion (`run_sequence`): acting on a plain
        // softmax latent while the model was fit on `(1-u)·softmax + u/classes` would condition
        // the actor on a distribution the heads never saw. `unimix = 0` short-circuits verbatim.
        let z = distributions::soft_latent_unimix(post, self.rssm().unimix);
        let state = Tensor::cat(vec![h.clone(), z.clone()], 1);
        let logits = backend::host_vec::<f32, _, _>(actor.logits(state), "logits")?;
        validation::validate_policy_values(&logits, "Dreamer")?;
        let action = if explore {
            distributions::sample_categorical(&distributions::host_softmax(&logits), rng)
        } else {
            distributions::argmax(&logits)
        };
        let mut onehot = vec![0.0f32; self.rssm().n_actions];
        onehot[action] = 1.0;
        let onehot_t =
            Tensor::<2>::from_data(TensorData::new(onehot, [1, self.rssm().n_actions]), &device);
        *episode = Tensor::from_inner(model.gru.step(Tensor::cat(vec![z, onehot_t], 1), h));
        Ok(action)
    }

    /// Per-episode GREEDY returns over fresh envs built from `make_env(seed)` — the checkpoint-eval
    /// convention (`eval_dreamer`). Greedy
    /// act (argmax) draws no RNG; deterministic for a fixed `seed` (only the env's own seeded RNG).
    pub(crate) fn evaluate_episodes<E, F>(
        &self,
        make_env: &F,
        seed: u64,
        episodes: usize,
        max_episode_steps: usize,
        mut measurements: Option<&mut ActionMeasurements>,
    ) -> crate::Result<Vec<f32>>
    where
        E: DiscreteEnv,
        F: Fn(u64) -> crate::Result<E>,
    {
        let mut env = make_env(seed)?;
        // Greedy `act` ignores this RNG; it exists only to satisfy the signature.
        let mut rng = StdRng::seed_from_u64(seed);
        let mut returns = Vec::with_capacity(episodes);
        for _ in 0..episodes {
            let mut observation = env.reset()?;
            let mut episode = self.begin_episode();
            let mut total = 0.0f32;
            for _ in 0..max_episode_steps {
                let action = self.act(&observation, &mut episode, false, &mut rng)?;
                let step = env.step(action)?;
                if let Some(measurements) = measurements.as_deref_mut() {
                    measurements.record(
                        0,
                        &<Discrete as ActionSpace>::measurement_values(&action)?,
                        step.terminated || step.truncated,
                    )?;
                }
                total += step.reward;
                observation = step.observation;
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

impl Dreamer {
    /// `ac_steps_per_round` imagination actor+critic updates of the active behaviour, returning
    /// the round-mean `(actor, critic, imagined)`. `record` appends the per-step traces (the
    /// lead member's alone in a population). Stores the advanced return-spread EMA; the caller
    /// advances the round.
    fn ac_round(
        &mut self,
        rng: &mut StdRng,
        health: &mut RoundHealth,
        record: bool,
    ) -> Result<RoundMetric, super::super::AcRoundStop> {
        // The entropy bonus for this round (a linear decay across the run, constant when
        // `entropy_coef_end` is None) plus a local copy of the return-spread EMA, so
        // `behaviour_losses` can advance it without conflicting with the immutable learner borrows
        // in the same call.
        let entropy_coef = self.learner.entropy_coef();
        let mut range_ema = self.learner.return_range_ema();

        // c. Train actor + critic purely in imagination. The full per-AC-step
        // traces are accumulated into the agent's own fields (read back after the
        // run); the recorded triple is the round MEAN.
        let ac_steps = self.learner.hyper().ac_steps_per_round;
        let mut actor_sum = 0.0f32;
        let mut critic_sum = 0.0f32;
        let mut imagined_sum = 0.0f32;
        for _ in 0..ac_steps {
            let (h0, z0) = self.learner.imagination_roots(&self.replay, rng);
            let (actor_loss, critic_loss, imagined) = super::super::behaviour_losses(
                self.learner.model(),
                self.learner.actor(),
                self.learner.critic(),
                self.learner.target_critic(),
                self.learner.twohot(),
                self.learner.hyper(),
                entropy_coef,
                &mut range_ema,
                self.learner.rssm(),
                h0,
                z0,
                self.learner.device(),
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
            // value target — one implementation, shared with the continuous face.
            self.learner
                .apply_behaviour_step(actor_loss, critic_loss, health);
        }
        // Persist the updated return-spread EMA.
        self.learner.store_return_range_ema(range_ema);
        let n = ac_steps.max(1) as f32;
        Ok(RoundMetric {
            actor: actor_sum / n,
            critic: critic_sum / n,
            imagined: imagined_sum / n,
        })
    }
}

impl RoundUpdate for Dreamer {
    type Space = Discrete;

    /// One full Dreamer round: world-model update on the grown replay, then `ac_steps_per_round`
    /// imagination actor+critic updates. Keeps the `episodes_this_round = 0` reset, the
    /// PRE-increment round read in the entropy schedule, and the round advance at the end. Records
    /// the per-round `(actor, critic, imagined)` mean triple and returns the actor-loss mean.
    fn update_round(&mut self, rng: &mut StdRng) -> crate::Result<f32> {
        self.episodes_this_round = 0;
        let mut health = RoundHealth::default();

        // b. Update the world model on the grown replay (corrects exploits).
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
        let lead_metric = lead_means.expect("the lead member learns every round");
        self.round_metrics.push(lead_metric);
        self.round_health
            .push(health.finish(self.learner.return_scale())?);
        Ok(lead_metric.actor)
    }

    /// Vectorized collection across the persistent lane pool: ONE batched recurrent actor pass +
    /// ONE [`crate::lanes_support::Lanes::step_all`] sweep per super-step, PER-LANE episode
    /// buffers + PER-LANE GRU state, flush-per-lane-done. Never rebuilds (Dreamer discrete keeps a
    /// persistent pool). Fresh-per-round convention, as in discrete TD-MPC2: each call
    /// starts every lane's bookkeeping fresh. NOT bit-identical to the single-env path (parallel
    /// streams reorder collection); no saved expected values cover `num_envs > 1`.
    ///
    /// SWEEP COMPLETION: a batched sweep cannot skip lanes, so the count is checked after
    /// the sweep and the overshoot episodes are kept.
    fn collect_round_vectorized(
        &mut self,
        lanes: &mut LaneSet<'_, Discrete>,
        episodes: usize,
        rng: &mut StdRng,
    ) -> crate::Result<()> {
        let lanes = &mut *lanes.lanes;
        let n = lanes.num_lanes();
        let max_episode_steps = self.world_model.reinforce.max_episode_steps;
        let na = self.rssm().n_actions;
        let empty = || EpisodeData {
            observations: Vec::new(),
            actions: Vec::new(),
            rewards: Vec::new(),
            len: 0,
            terminated: false,
        };
        if let Err(error) = self.flush_action_measurement_lanes(n) {
            self.action_measurements = None;
            return Err(error);
        }
        let mut obs: Vec<Vec<f32>> = match lanes.reset_all() {
            Ok(observations) => observations,
            Err(error) => {
                self.action_measurements = None;
                return Err(error);
            }
        };
        let mut hs: Vec<Tensor<2>> = (0..n).map(|_| self.begin_episode()).collect();
        let mut cur: Vec<EpisodeData> = (0..n).map(|_| empty()).collect();
        let mut episode_steps = vec![0usize; n];
        let mut collected = 0usize;
        while collected < episodes {
            // ONE batched recurrent actor pass over all N RSSM states (advances `hs` in place),
            // then ONE sweep, then ascending-lane bookkeeping, with the per-lane GRU reset kept on
            // every done row.
            let actions = match self.act_batch(&obs, &mut hs, true, rng) {
                Ok(actions) => actions,
                Err(error) => {
                    self.action_measurements = None;
                    return Err(error);
                }
            };
            let rows = match lanes.step_all(&actions) {
                Ok(rows) => rows,
                Err(error) => {
                    self.action_measurements = None;
                    return Err(error);
                }
            };
            // Only lanes the COLLECTOR's cap cut need a reset here; an env-reported boundary was
            // already autoreset inside the sweep (`SameStep`).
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
                let mut onehot = vec![0.0f32; na];
                onehot[actions[i]] = 1.0;
                cur[i].actions.extend_from_slice(&onehot);
                cur[i].rewards.push(reward);
                cur[i].len += 1;
                episode_steps[i] += 1;
                let capped = episode_steps[i] >= max_episode_steps;
                let done = terminated || truncated || capped;
                self.record_executed_action(i, actions[i], done)?;
                if done {
                    cur[i].terminated = terminated;
                    replay::push_replay_capped(
                        &mut self.replay,
                        mem::replace(&mut cur[i], empty()),
                        self.replay_capacity_episodes,
                    );
                    self.episodes_this_round += 1;
                    collected += 1;
                    episode_steps[i] = 0;
                    cap_reset[i] = !terminated && !truncated;
                    // Reset this lane's recurrent state so its latent tracks one episode.
                    hs[i] = self.begin_episode();
                }
                obs[i] = next_observation;
            }
            let reset = match lanes.reset_masked(&cap_reset) {
                Ok(reset) => reset,
                Err(error) => {
                    self.action_measurements = None;
                    return Err(error);
                }
            };
            for (i, observation) in reset.into_iter().enumerate() {
                if let Some(observation) = observation {
                    obs[i] = observation;
                }
            }
        }
        if let Err(error) = self.flush_action_measurement_lanes(n) {
            self.action_measurements = None;
            return Err(error);
        }
        Ok(())
    }

    /// NO-OP: `update_round` already advances the learner's round at its end and the schedule reads
    /// it PRE-increment, so this per-round hook must NOT increment again.
    fn round_completed(&mut self) -> crate::Result<()> {
        Ok(())
    }

    fn last_round_health(&self) -> Option<&Health> {
        self.round_health.last()
    }

    fn should_evaluate(&self, round: usize, rounds: usize) -> bool {
        eval_due(self.eval_every, round, rounds)
    }

    fn finish_round_measurement(
        &mut self,
        round: u64,
    ) -> crate::Result<Option<crate::MetricEvent>> {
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
        let settings = super::super::registry::dreamer_config(config);
        settings.validate()?;
        self.learner.configure_member(member, &settings.hyper());
        Ok(())
    }
}

impl<E: DiscreteEnv> RoundLoop<E> for Dreamer {
    /// Collect `episodes` complete episodes on the persistent single `env`, each with a FRESH GRU
    /// state and an env reset at the episode start. Every episode runs to `done`, so resetting at
    /// the start matches resetting on `done` (same reset count and order, same env RNG stream,
    /// same per-step act draw order).
    fn collect_round(
        &mut self,
        env: &mut E,
        episodes: usize,
        rng: &mut StdRng,
    ) -> crate::Result<()> {
        let max_episode_steps = self.world_model.reinforce.max_episode_steps;
        for _ in 0..episodes {
            let mut episode = self.begin_episode();
            if let Err(error) = self.flush_action_measurement_lane(0) {
                self.action_measurements = None;
                return Err(error);
            }
            let mut observation = match env.reset() {
                Ok(observation) => observation,
                Err(error) => {
                    self.action_measurements = None;
                    return Err(error);
                }
            };
            let mut episode_steps = 0usize;
            while !self.advance_one(
                env,
                &mut observation,
                &mut episode,
                &mut episode_steps,
                rng,
                max_episode_steps,
            )? {}
        }
        if let Err(error) = self.flush_action_measurement_lane(0) {
            self.action_measurements = None;
            return Err(error);
        }
        Ok(())
    }

    /// Mean GREEDY real-env return over `episodes` on the persistent `eval_env` (reset per episode,
    /// FRESH per-episode GRU state). Greedy act (argmax) draws no RNG; `make_env`/`eval_seed` are
    /// unused (discrete's convention). Divides by the `episodes` argument
    /// (= `eval_episodes_real`).
    fn evaluate<F: Fn(u64) -> crate::Result<E>>(
        &self,
        eval_env: &mut E,
        _make_env: &F,
        _eval_seed: u64,
        episodes: usize,
    ) -> crate::Result<f32> {
        let max_episode_steps = self.world_model.reinforce.max_episode_steps;
        let mut eval_rng = StdRng::seed_from_u64(0); // greedy act draws nothing; satisfies `act`
        let mut total = 0.0f32;
        for _ in 0..episodes {
            let mut observation = eval_env.reset()?;
            let mut episode = self.begin_episode();
            for _ in 0..max_episode_steps {
                let action = self.act(&observation, &mut episode, false, &mut eval_rng)?;
                let step = eval_env.step(action)?;
                total += step.reward;
                observation = step.observation;
                if step.terminated || step.truncated {
                    break;
                }
            }
        }
        Ok(total / episodes as f32)
    }
}
