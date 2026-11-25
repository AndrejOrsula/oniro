//! Dreamer learner state: the RSSM world model, actor, critic, target critic, optimisers,
//! two-hot value codec, and update scalars shared by the discrete and continuous CPU families.
//!
//! Each round updates the world model from replay, then updates the critic and actor in
//! imagination, applies the target critic's Polyak average, and advances the entropy and
//! advantage schedule.
//!
//! `DreamerLearner` is generic over the actor under burn's own module bounds (`Module`
//! plus [`burn::store::ModuleSnapshot`]), with no new trait: the two things that differ per face,
//! how the actor is built and its imagination loss, arrive as function arguments. So the discrete
//! `Actor` and continuous `GaussianPolicy` faces share one implementation of every update part.
//!
//! The learner owns every parameter, optimiser moment and the EMA, so a correctness fix to a
//! Dreamer update changes one site for the whole CPU family. Collection, evaluation, browser
//! stepping, replay, run progress, and family checkpoint adapters remain in the face modules and
//! must not reach into it; `tests/dreamer_learner.rs` pins the boundary. The nets are `Option`s
//! because optimiser steps and `soft_update` take and return them; they are present between
//! updates, which the `expect`s rely on. Its checkpoint artefacts are listed in
//! [`LEARNER_ARTEFACTS`]. Both interfaces remain byte-exact against the saved expected values in
//! `tests/model_based_golden.rs` and the continuous-family fixtures in
//! [`crate::world_model::continuous`].

use crate::SchedulePoint;
use burn::module::{Module, ModuleVisitor, Param};
use burn::optim::{AdamConfig, GradientsParams, ModuleOptimizer};
use burn::store::ModuleSnapshot;
use burn::tensor::Tensor;
use rand::rngs::StdRng;

use std::path::Path;

use crate::toolkit;
use crate::toolkit::backend::Device;
// Keep by-name import: `health` parameter shadows `crate::toolkit::health`.
use crate::toolkit::checkpoint;
use crate::toolkit::health::{DeviceMean, Health, grad_norm_tensor};
use crate::toolkit::nets::Critic;
use crate::toolkit::replay::{EpisodeData, ValidatedReplay};
use crate::toolkit::rssm::{Rssm, RssmConfig};
use world_model::unstable::Twohot;

use super::WorldModelConfig;
use crate::run_metadata::WriteDirectory;
#[cfg(test)]
use burn::grad_clipping::GradientClipping;
use std::mem;

/// The RSSM world model's optimiser. Named here rather than in a face module because the learner
/// owns it; `super::wm_update` takes it by value, so its signature names this alias too.
pub(crate) type WorldModelOptimizer = ModuleOptimizer;
/// The critic's optimiser. Burn 0.22's `ModuleOptimizer` is not generic over the module, so the
/// actor's optimiser is the same type and needs no alias.
type CriticOptim = ModuleOptimizer;
/// Builds a face's actor from the latent state width `hidden + latent_dim`.
type ActorBuilder<A> = Box<dyn Fn(usize, &Device) -> A + Send + Sync>;

/// The ten checkpoint artefacts the LEARNER writes and reads, in write order.
///
/// A run reports twelve; the other two — `replay.json` and `progress.json` — are the face modules'
/// collection data and run progress, so the artefact LEDGER is assembled there. This constant is
/// what stops the two faces from re-spelling the same ten names, which is exactly what they did.
pub(crate) const LEARNER_ARTEFACTS: [&str; 10] = [
    "world_model.safetensors",
    "actor.safetensors",
    "critic.safetensors",
    "target_critic.safetensors",
    "world_model_state.bpk",
    "actor_state.bpk",
    "critic_state.bpk",
    "wm_optim.bpk",
    "actor_optim.bpk",
    "critic_optim.bpk",
];

/// The immutable Dreamer learner knobs, as ONE value.
///
/// Both CPU faces cloned the WHOLE public family config — a struct with a nested
/// `WorldModelConfig`, which itself nests a `ReinforceConfig` and an `RssmConfig` — and kept it as a
/// field, so collection, evaluation and the browser steppers could read an actor learning rate as
/// easily as the update could. It also travelled ON as an argument: the imagination losses took a
/// borrow of it and read five to seven scalars off it, and the continuous actor-critic round
/// spelled that seventeen-parameter signature out IN FULL as an `fn` pointer type to choose between
/// the score-function and pathwise branches.
///
/// These are fixed for the whole run, so they are data, not a config the learner keeps
/// re-querying: the family config maps onto this record at exactly one point (the `hyper` mapper in
/// [`crate::world_model::agent`], next to the config it maps) and the record is what travels. This
/// module never names the public config type at all, which is what the boundary test pins. The one
/// knob the config cannot know, `reward_bound`, is the environment's; the mapper fills in the unit
/// default and the discrete face replaces it with its environment's declared bound.
///
/// The knobs that are NOT here belong to other responsibilities and stay named fields of the face
/// modules: `seed`, `world_model` (the curriculum + the world-model update's own config),
/// `episodes_per_round`, `wm_steps_per_round`, `pretrain_wm_steps`, `eval_every`,
/// `eval_episodes_real`, and `verbose`.
///
/// `rounds` IS here despite reading like a run-loop knob, because the entropy schedule below is the
/// only thing that reads it: the coefficient decays linearly in `round / (rounds - 1)`.
///
/// `actor_grad_clip` is deliberately ABSENT. It is a continuous-PATHWISE-only construction knob
/// that the discrete face documents itself as ignoring, so it travels as an explicit constructor
/// argument instead — folding it into this shared record is how a future edit would silently start
/// clipping the discrete actor's gradients.
#[derive(Clone, Copy, Debug)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "the learner's knob record: each bool is an independent learner switch"
)]
pub(crate) struct DreamerHyper {
    /// Online rounds — read ONLY by the entropy schedule (see the type docs).
    pub rounds: usize,
    /// Actor-critic updates per round (imagined rollouts).
    pub ac_steps_per_round: usize,
    /// Imagined trajectories per actor-critic update.
    pub imag_batch: usize,
    /// Imagination horizon (short — the critic bootstraps beyond it).
    pub imag_horizon: usize,
    /// Maximum replay-PREFIX depth re-run to recover an imagination root.
    pub imag_root_prefix: usize,
    /// Actor Adam step size.
    pub actor_lr: f64,
    /// Critic Adam step size.
    pub critic_lr: f64,
    /// Return discount in the imagined λ-returns.
    pub gamma: f32,
    /// λ for the imagined λ-returns.
    pub lambda: f32,
    /// Actor entropy-bonus weight at round 0.
    pub entropy_coef: f32,
    /// Terminal entropy-bonus weight; `None` keeps the coefficient constant.
    pub entropy_coef_end: Option<f32>,
    /// Value head: `0`/`1` selects the scalar regression critic, `>= 2` the two-hot categorical one.
    /// Consumed once, at construction.
    pub value_bins: usize,
    /// Symlog-space half-range for the two-hot value bins (also the pathwise on-tape value decode).
    pub value_symlog_range: f32,
    /// Polyak (EMA) retention for the target critic.
    pub critic_ema_tau: f32,
    /// Scale actor advantages by an EMA of the imagined-return spread instead of z-normalising.
    pub adv_return_ema: bool,
    /// EMA decay for that return-spread estimate.
    pub return_ema_decay: f32,
    /// Continuous imagination actor gradient: score-function (`false`) or pathwise (`true`).
    pub pathwise: bool,
    /// Continuous imagination latents: soft prior (`false`) or straight-through hard samples.
    pub imagine_hard_latent: bool,
    /// The entropy schedule's span across resumed runs; `None` spans `rounds` from the restored
    /// round.
    pub schedule: Option<crate::ScheduleSpan>,
    /// Weight imagined losses by predicted survival (see the public config's
    /// `continuation_weighted`).
    pub continuation_weighted: bool,
    /// Largest per-step reward magnitude of the environment (`DiscreteEnv::reward_bound`): the
    /// discrete imagined λ-returns are clipped to `±reward_bound / (1 - γ)` and left unclipped when
    /// it is infinite. The continuous imagination never clips and ignores it.
    pub reward_bound: f32,
}

/// One Dreamer round's health, accumulated on the device and read once when
/// the round closes: the world-model loss terms and gradient norm averaged over its world-model
/// steps, and the critic and actor gradient norms averaged over its imagination steps.
#[derive(Default)]
pub(crate) struct RoundHealth {
    pub(crate) kl: DeviceMean,
    pub(crate) recon: DeviceMean,
    pub(crate) reward: DeviceMean,
    pub(crate) continuation: DeviceMean,
    pub(crate) wm_grad_norm: DeviceMean,
    critic_grad_norm: DeviceMean,
    actor_grad_norm: DeviceMean,
}

impl RoundHealth {
    /// The round's values; `return_scale` is the DreamerV3 return scale the round left, when the
    /// run scales advantages by it.
    pub(super) fn finish(self, return_scale: Option<f32>) -> crate::Result<Health> {
        let mut health = Health::default();
        health.push_device_mean("kl", self.kl)?;
        health.push_device_mean("recon", self.recon)?;
        health.push_device_mean("reward", self.reward)?;
        health.push_device_mean("continuation", self.continuation)?;
        if let Some(scale) = return_scale {
            health.push("return_scale", f64::from(scale));
        }
        health.push_device_mean("wm_grad_norm", self.wm_grad_norm)?;
        health.push_device_mean("critic_grad_norm", self.critic_grad_norm)?;
        health.push_device_mean("actor_grad_norm", self.actor_grad_norm)?;
        Ok(health)
    }
}

/// The mutable Dreamer learner: the RSSM world model, the actor, the live critic and its Polyak
/// target, all three Adam states, the two-hot value codec, the derived RSSM shape, the device they
/// live on, the round counter the entropy schedule reads, the imagined-return spread EMA, and the
/// immutable knobs the update rule reads.
///
/// `A` is the action-space face's actor — `toolkit::nets::Actor` for the discrete Dreamer,
/// `reinforce_continuous::GaussianPolicy` for the continuous one. The bounds are burn's own: no
/// trait is declared here.
pub(crate) struct DreamerLearner<A: Module> {
    model: Option<Rssm>,
    wm_optim: Option<WorldModelOptimizer>,
    actor: Option<A>,
    critic: Option<Critic>,
    /// Slow EMA copy of the critic (DreamerV3 target network) supplying the λ-return
    /// targets/bootstrap. `critic_ema_tau == 0` keeps it equal to `critic`.
    target_critic: Option<Critic>,
    actor_optim: ModuleOptimizer,
    /// The face's actor constructor from [`Self::new`], kept so a fresh in-run population can give
    /// each member its own lazily initialized actor (see [`Self::start_population`]).
    actor_builder: ActorBuilder<A>,
    /// Construction-only actor clipping policy. Kept outside [`DreamerHyper`] because it remains
    /// specific to the continuous pathwise face, but retained so resume can rebuild the exact
    /// optimiser adaptor before loading its moment record.
    actor_grad_clip: Option<f32>,
    critic_optim: CriticOptim,
    /// Two-hot value codec when the categorical critic is enabled (`value_bins >= 2`); `None`
    /// selects the scalar regression head.
    twohot: Option<Twohot>,
    /// The derived RSSM shape — the family config's `world_model.rssm` with the env's `obs_dim` and
    /// action width filled in. Immutable after construction; the face modules read it for acting
    /// and collection through [`Self::rssm`].
    rssm: RssmConfig,
    device: Device,
    /// Rounds completed. Drives the entropy schedule, which reads it PRE-increment, and is the
    /// resume offset a checkpoint carries.
    round: usize,
    /// Rounds this run completed; positions a [`DreamerHyper::schedule`] span.
    rounds_run: usize,
    /// EMA of the imagined-return 5–95% spread (the DreamerV3 advantage scale). Pure arithmetic —
    /// no RNG.
    return_range_ema: f32,
    hyper: DreamerHyper,
    /// An in-run population's members; empty without one. The active member's behaviour lives in
    /// the fields above, so its slot is `None`.
    members: Vec<Option<Behaviour<A>>>,
    /// Members whose behaviour diverged; they stop learning until an exploit replaces them.
    diverged: Vec<bool>,
    active: usize,
}

/// One in-run population member's behaviour learner: its actor, live critic and
/// Polyak target, both Adam states, imagined-return spread EMA and knobs. Members share the world
/// model, its optimiser, the replay and the round counter.
#[derive(Clone)]
struct Behaviour<A: Module> {
    actor: Option<A>,
    critic: Option<Critic>,
    target_critic: Option<Critic>,
    actor_optim: ModuleOptimizer,
    critic_optim: CriticOptim,
    return_range_ema: f32,
    hyper: DreamerHyper,
}

/// Whether any float parameter of `module` already holds a value; a lazy parameter draws its own
/// on first use.
#[must_use]
fn any_param_initialized<M: Module>(module: &M) -> bool {
    struct Initialized(bool);
    impl ModuleVisitor for Initialized {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            self.0 |= param.is_initialized();
        }
    }
    let mut visitor = Initialized(false);
    module.visit(&mut visitor);
    visitor.0
}

/// The artefacts [`DreamerLearner::save_members`] writes under each member's prefix.
const MEMBER_ARTEFACTS: [&str; 8] = [
    "actor.safetensors",
    "critic.safetensors",
    "target_critic.safetensors",
    "actor_state.bpk",
    "critic_state.bpk",
    "actor_optim.bpk",
    "critic_optim.bpk",
    "progress.json",
];

impl<A> DreamerLearner<A>
where
    A: Module + ModuleSnapshot,
{
    #[must_use]
    fn actor_optimizer(actor_grad_clip: Option<f32>) -> ModuleOptimizer {
        toolkit::nets::adam_config(actor_grad_clip).init()
    }

    /// Build the world model, actor and critic on `device`, plus their three fresh Adam states.
    ///
    /// The init ORDER (Rssm → Actor → Critic → the critic's forced lazy init) is load-bearing for
    /// reproducibility: every net draws from the PROCESS-GLOBAL init RNG, so callers seed the
    /// backend immediately before constructing and anything inserted between these draws shifts the
    /// stream. Both faces construct in this one order, which is why one constructor serves both.
    ///
    /// The two per-face pieces arrive as ordinary arguments rather than trait methods:
    ///
    /// * `build_actor` receives the latent state width `hidden + latent_dim` and builds the face's
    ///   actor head at its fixed RNG-stream point (after the world model, before the critic).
    /// * `target_from_live` takes the EMA target copy. The discrete face uses a bare `clone`; the
    ///   continuous face uses `soft_update(&critic, 0.0)`, which is the same NUMBERS detached — it
    ///   needs the detach because its pathwise actor reads the target critic ON-TAPE and a bare
    ///   clone would share the live critic's autodiff nodes on the first step.
    /// * `actor_grad_clip` clips each ACTOR parameter's gradient norm (the actor optimiser only).
    ///   The discrete face passes `None` unconditionally, because `[dreamer] actor_grad_clip` is
    ///   documented as a continuous-pathwise knob the discrete Dreamer ignores.
    #[must_use]
    pub(crate) fn new(
        hyper: &DreamerHyper,
        rssm: RssmConfig,
        device: &Device,
        actor_grad_clip: Option<f32>,
        build_actor: impl Fn(usize, &Device) -> A + Send + Sync + 'static,
        target_from_live: impl FnOnce(&Critic) -> Critic,
    ) -> Self {
        let model = Rssm::new(&rssm, device);
        let wm_optim = AdamConfig::new().init();
        let state_dim = rssm.hidden + rssm.latent_dim();
        // Two-hot categorical critic outputs one logit per bin; the scalar head is a single output.
        // Building the codec here keeps `value_bins` authoritative.
        let twohot = (hyper.value_bins >= 2)
            .then(|| Twohot::new(hyper.value_bins, hyper.value_symlog_range));
        let n_outputs = twohot.as_ref().map_or(1, Twohot::bins);
        let actor = build_actor(state_dim, device);
        let critic = Critic::new(state_dim, rssm.hidden, n_outputs, device);
        // Burn initialises params LAZILY (on first use). Force the critic's init now with a
        // throwaway forward — deterministic, drawing only the critic's own seeded weights — then
        // take the target copy, so the EMA target is a true VALUE copy of the live critic (proper
        // target-network init) and not an independent re-draw.
        let _ = critic.raw(Tensor::<2>::zeros([1, state_dim], device));
        let target_critic = target_from_live(&critic);
        let actor_optim = Self::actor_optimizer(actor_grad_clip);
        let critic_optim = AdamConfig::new().init();
        Self {
            model: Some(model),
            wm_optim: Some(wm_optim),
            actor: Some(actor),
            critic: Some(critic),
            target_critic: Some(target_critic),
            actor_optim,
            actor_builder: Box::new(build_actor),
            actor_grad_clip,
            critic_optim,
            twohot,
            rssm,
            device: device.clone(),
            round: 0,
            rounds_run: 0,
            return_range_ema: 1.0,
            hyper: *hyper,
            members: Vec::new(),
            diverged: Vec::new(),
            active: 0,
        }
    }

    /// The frozen world model — what acting, evaluation and imagination all read (never train).
    #[must_use]
    pub(crate) const fn model(&self) -> &Rssm {
        self.model.as_ref().expect("model present between updates")
    }

    /// The current actor — the face modules' acting and evaluation heads.
    #[must_use]
    pub(crate) const fn actor(&self) -> &A {
        self.actor.as_ref().expect("actor present between updates")
    }

    #[cfg(test)]
    pub(super) fn replace_actor(&mut self, actor: A) {
        self.actor = Some(actor);
    }

    /// The LIVE critic, which the imagination loss regresses toward the λ-return targets.
    #[must_use]
    pub(super) const fn critic(&self) -> &Critic {
        self.critic
            .as_ref()
            .expect("critic present between updates")
    }

    /// The slow EMA TARGET critic, which supplies those targets and the bootstrap.
    #[must_use]
    pub(super) const fn target_critic(&self) -> &Critic {
        self.target_critic
            .as_ref()
            .expect("target critic present between updates")
    }

    /// The two-hot value codec, or `None` for the scalar regression head.
    #[must_use]
    pub(super) const fn twohot(&self) -> Option<&Twohot> {
        self.twohot.as_ref()
    }

    /// The derived RSSM shape (env dims filled in) — what the face modules' acting, collection and
    /// imagination all size themselves from.
    #[must_use]
    pub(super) const fn rssm(&self) -> &RssmConfig {
        &self.rssm
    }

    /// The device every net and every imagined tensor lives on.
    #[must_use]
    pub(super) const fn device(&self) -> &Device {
        &self.device
    }

    /// The immutable knob record. Handed to the imagination losses, which read between five and
    /// seven of its fields.
    #[must_use]
    pub(super) const fn hyper(&self) -> &DreamerHyper {
        &self.hyper
    }

    /// Rounds completed (the resume offset a checkpoint carries).
    #[must_use]
    pub(super) const fn round(&self) -> usize {
        self.round
    }

    /// The current imagined-return spread EMA — taken out before an actor-critic round so the
    /// imagination losses can advance it, and handed back by [`Self::store_return_range_ema`].
    #[must_use]
    pub(super) const fn return_range_ema(&self) -> f32 {
        self.return_range_ema
    }

    /// `steps` world-model gradient updates on `replay` (Adam state persists across calls, so the
    /// online updates keep momentum). `world_model.rssm` must already carry the env's dims.
    pub(super) fn update_world_model(
        &mut self,
        world_model: &WorldModelConfig,
        replay: &[EpisodeData],
        steps: usize,
        rng: &mut StdRng,
        health: Option<&mut RoundHealth>,
    ) -> crate::Result<()> {
        let replay =
            ValidatedReplay::try_new(replay, world_model.rssm.obs_dim, world_model.rssm.n_actions)?;
        let model = self
            .model
            .take()
            .expect("model present at world-model update");
        let optim = self
            .wm_optim
            .take()
            .expect("wm optim present at world-model update");
        let (model, optim, result) = super::wm_update(
            model,
            optim,
            super::diagnostic::WmUpdateContext {
                config: world_model,
                replay,
                steps,
                rng,
                device: &self.device,
                health,
            },
        );
        self.model = Some(model);
        self.wm_optim = Some(optim);
        result
    }

    /// The actor entropy bonus for the round about to run: a linear decay from
    /// [`DreamerHyper::entropy_coef`] to `entropy_coef_end` across the run, constant when that is
    /// `None`. Reads `round` PRE-increment, which is why
    /// [`Self::advance_round`] advances it at the END of the round. `round` is cumulative across a
    /// resume, which then runs `rounds` more, so the decay holds at `entropy_coef_end` once it is
    /// reached instead of extrapolating past it (and below zero). A [`DreamerHyper::schedule`]
    /// span replaces both: the decay then runs over the span's horizon, at its offset plus the
    /// rounds this run completed.
    #[must_use]
    pub(super) fn entropy_coef(&self) -> f32 {
        let SchedulePoint {
            position: round,
            horizon: rounds,
        } = match self.hyper.schedule {
            Some(span) => span.at(self.rounds_run),
            None => SchedulePoint::new(self.round, self.hyper.rounds),
        };
        let progress = if rounds > 1 {
            (round as f32 / (rounds - 1) as f32).min(1.0)
        } else {
            0.0
        };
        let entropy_end = self
            .hyper
            .entropy_coef_end
            .unwrap_or(self.hyper.entropy_coef);
        self.hyper.entropy_coef + (entropy_end - self.hyper.entropy_coef) * progress
    }

    /// Draw one actor-critic step's imagination roots from `replay` — `imag_batch` rows, each a
    /// replay `(episode, step)` whose recurrent state is recovered by replaying up to
    /// `imag_root_prefix` steps of the posterior recursion. Returned detached.
    pub(super) fn imagination_roots(
        &self,
        replay: &[EpisodeData],
        rng: &mut StdRng,
    ) -> (Tensor<2>, Tensor<2>) {
        super::sample_start_states(
            self.model(),
            &self.rssm,
            replay,
            self.hyper.imag_batch,
            self.hyper.imag_root_prefix,
            rng,
            &self.device,
        )
    }

    /// Apply ONE imagination step's losses: critic Adam step, then actor Adam step (both from the
    /// same forward), then the Polyak EMA of the target critic toward the just-updated live critic
    /// (`τ == 0` keeps them identical, i.e. no target network).
    ///
    /// Both losses are taken BY VALUE because `backward` consumes them; the caller reads their
    /// scalar values first, both in one device→host read (`behaviour_step_values`). Never
    /// call this with a non-finite imagined return — the face aborts the round first, which is what
    /// keeps a diverged world model from reaching any optimiser.
    ///
    /// The step's critic and actor gradient norms, before the actor's optional clipping, are added
    /// to `health`.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "taking the losses by value releases their autodiff graphs when the step returns"
    )]
    pub(super) fn apply_behaviour_step(
        &mut self,
        actor_loss: Tensor<1>,
        critic_loss: Tensor<1>,
        health: &mut RoundHealth,
    ) {
        let grads = critic_loss.backward();
        let grads = GradientsParams::from_grads(grads, self.critic());
        health
            .critic_grad_norm
            .add_some(grad_norm_tensor::<_>(self.critic(), &grads));
        let critic = self.critic.take().expect("critic present at step");
        self.critic = Some(self.critic_optim.step(self.hyper.critic_lr, critic, grads));

        let grads = actor_loss.backward();
        let grads = GradientsParams::from_grads(grads, self.actor());
        health
            .actor_grad_norm
            .add_some(grad_norm_tensor::<_>(self.actor(), &grads));
        let actor = self.actor.take().expect("actor present at step");
        self.actor = Some(self.actor_optim.step(self.hyper.actor_lr, actor, grads));

        // `soft_update`'s tau is the target RETENTION, so the DreamerV3 EMA rate maps straight onto
        // it: keep `critic_ema_tau` of the target, mix in the rest of the live critic.
        let target = self
            .target_critic
            .take()
            .expect("target critic present at step");
        let updated = {
            let live = self.critic.as_ref().expect("critic present after step");
            target.soft_update(live, self.hyper.critic_ema_tau)
        };
        self.target_critic = Some(updated);
    }

    /// The DreamerV3 return scale `max(1, S)` the imagination losses divide advantages by, from
    /// the persisted spread EMA `S`; `None` when `adv_return_ema` is off and advantages are not
    /// scaled by it.
    #[must_use]
    pub(super) fn return_scale(&self) -> Option<f32> {
        self.hyper
            .adv_return_ema
            .then(|| self.return_range_ema.max(1.0))
    }

    /// Persist the advantage-scale EMA the imagination losses advanced over the active member's
    /// actor-critic steps.
    pub(super) const fn store_return_range_ema(&mut self, return_range_ema: f32) {
        self.return_range_ema = return_range_ema;
    }

    /// Close the round: advance the round counter the entropy schedule reads, once per round
    /// however many members learned in it.
    pub(super) const fn advance_round(&mut self) {
        self.round += 1;
        self.rounds_run += 1;
    }

    /// A copy of the active member's behaviour learner.
    #[must_use]
    fn behaviour(&self) -> Behaviour<A> {
        Behaviour {
            actor: self.actor.clone(),
            critic: self.critic.clone(),
            target_critic: self.target_critic.clone(),
            actor_optim: self.actor_optim.clone(),
            critic_optim: self.critic_optim.clone(),
            return_range_ema: self.return_range_ema,
            hyper: self.hyper,
        }
    }

    /// Exchange the active behaviour learner with `slot`'s.
    const fn swap_behaviour(&mut self, slot: &mut Behaviour<A>) {
        mem::swap(&mut self.actor, &mut slot.actor);
        mem::swap(&mut self.critic, &mut slot.critic);
        mem::swap(&mut self.target_critic, &mut slot.target_critic);
        mem::swap(&mut self.actor_optim, &mut slot.actor_optim);
        mem::swap(&mut self.critic_optim, &mut slot.critic_optim);
        mem::swap(&mut self.return_range_ema, &mut slot.return_range_ema);
        mem::swap(&mut self.hyper, &mut slot.hyper);
    }

    /// Start an in-run population of `members`: each member begins as a copy
    /// of the current behaviour learner, and member 0 is active. Burn initializes parameters
    /// lazily, and an actor no update or load has touched yet draws its own weights in each
    /// member: Burn 0.22 clones share one pending initialization, so members after the first get
    /// a freshly built actor instead of a clone. An initialized actor is copied.
    pub(super) fn start_population(&mut self, members: usize) {
        let pending_actor = !any_param_initialized(self.actor());
        let state_dim = self.rssm.hidden + self.rssm.latent_dim();
        self.members = (0..members)
            .map(|member| {
                (member != 0).then(|| {
                    let mut behaviour = self.behaviour();
                    if pending_actor {
                        behaviour.actor = Some((self.actor_builder)(state_dim, &self.device));
                    }
                    behaviour
                })
            })
            .collect();
        self.diverged = vec![false; members];
        self.active = 0;
    }

    /// Members whose behaviour learns each round: one without a population.
    #[must_use]
    pub(super) fn member_count(&self) -> usize {
        self.members.len().max(1)
    }

    /// The member whose behaviour acts, evaluates and learns next.
    #[must_use]
    pub(super) const fn active_member(&self) -> usize {
        self.active
    }

    /// Make `member`'s behaviour the active one. A no-op without a population.
    pub(super) fn activate_member(&mut self, member: usize) {
        if member == self.active || self.members.is_empty() {
            return;
        }
        let mut incoming = self.members[member]
            .take()
            .expect("an inactive member's slot holds its behaviour");
        self.swap_behaviour(&mut incoming);
        self.members[self.active] = Some(incoming);
        self.active = member;
    }

    /// Make `recipient` a copy of `donor`'s behaviour learner (an exploit), which also clears a
    /// divergence. Every parameter of `donor` has been initialized by its updates.
    pub(super) fn copy_member(&mut self, recipient: usize, donor: usize) {
        let mut copy = if donor == self.active {
            self.behaviour()
        } else {
            self.members[donor]
                .clone()
                .expect("an inactive member's slot holds its behaviour")
        };
        if recipient == self.active {
            self.swap_behaviour(&mut copy);
        } else {
            self.members[recipient] = Some(copy);
        }
        if let Some(diverged) = self.diverged.get_mut(recipient) {
            *diverged = false;
        }
    }

    /// Re-read `member`'s live-updatable knobs from `hyper`: the actor and
    /// critic step sizes, the entropy bonus and the λ-return mix. Without a population, member 0
    /// is the run's own behaviour.
    pub(super) fn configure_member(&mut self, member: usize, hyper: &DreamerHyper) {
        let knobs = if member == self.active {
            &mut self.hyper
        } else {
            &mut self.members[member]
                .as_mut()
                .expect("an inactive member's slot holds its behaviour")
                .hyper
        };
        *knobs = DreamerHyper {
            actor_lr: hyper.actor_lr,
            critic_lr: hyper.critic_lr,
            entropy_coef: hyper.entropy_coef,
            lambda: hyper.lambda,
            ..*knobs
        };
    }

    /// Whether `member`'s behaviour is still learning (its objectives stayed finite).
    #[must_use]
    pub(super) fn member_healthy(&self, member: usize) -> bool {
        !self.diverged.get(member).copied().unwrap_or(false)
    }

    /// Record that the active member's behaviour diverged.
    pub(super) fn mark_diverged(&mut self) {
        if let Some(diverged) = self.diverged.get_mut(self.active) {
            *diverged = true;
        }
    }

    /// Write every population member's behaviour learner under its prefix, and report the
    /// artefacts written. Must run before [`Self::save_state`], which spends the active member.
    pub(super) fn save_members(&self, ckpt_dir: &WriteDirectory) -> crate::Result<Vec<String>> {
        let mut written = Vec::new();
        for (member, slot) in self.members.iter().enumerate() {
            let behaviour = match slot {
                Some(behaviour) => behaviour.clone(),
                None => self.behaviour(),
            };
            let prefix = checkpoint::member_prefix(member);
            let file = |name: &str| ckpt_dir.file(format!("{prefix}{name}"));
            let actor = behaviour.actor.expect("actor present between updates");
            let critic = behaviour.critic.expect("critic present between updates");
            toolkit::save_module_to(&actor, &file("actor.safetensors")?)?;
            toolkit::save_module_to(&critic, &file("critic.safetensors")?)?;
            toolkit::save_module_to(
                behaviour
                    .target_critic
                    .as_ref()
                    .expect("target critic present between updates"),
                &file("target_critic.safetensors")?,
            )?;
            checkpoint::save_module_record_to(actor, &file("actor_state.bpk")?)?;
            checkpoint::save_module_record_to(critic, &file("critic_state.bpk")?)?;
            checkpoint::save_record_to(
                behaviour.actor_optim.to_record(),
                &file("actor_optim.bpk")?,
            )?;
            checkpoint::save_record_to(
                behaviour.critic_optim.to_record(),
                &file("critic_optim.bpk")?,
            )?;
            checkpoint::save_progress_to(
                checkpoint::Progress {
                    round: self.round,
                    return_range_ema: Some(behaviour.return_range_ema),
                    ..checkpoint::Progress::default()
                },
                &file("progress.json")?,
            )?;
            written.extend(
                MEMBER_ARTEFACTS
                    .iter()
                    .map(|name| format!("{prefix}{name}")),
            );
        }
        Ok(written)
    }

    /// Restore every population member's behaviour learner from the artefacts
    /// [`Self::save_members`] wrote. The population must already be started.
    pub(super) fn load_members(&mut self, ck: &Path) -> crate::Result<()> {
        for member in 0..self.members.len() {
            let mut behaviour = self.members[member]
                .take()
                .unwrap_or_else(|| self.behaviour());
            self.load_behaviour(&mut behaviour, ck, &checkpoint::member_prefix(member))?;
            if member == self.active {
                self.swap_behaviour(&mut behaviour);
            } else {
                self.members[member] = Some(behaviour);
            }
        }
        Ok(())
    }

    /// Restore one member's behaviour learner from the artefacts under `prefix`, in
    /// [`Self::load_state`]'s order: the name-keyed weights as the shape guard, then the
    /// id-preserving records the Adam moments are keyed by, then the moments.
    fn load_behaviour(
        &self,
        behaviour: &mut Behaviour<A>,
        ck: &Path,
        prefix: &str,
    ) -> crate::Result<()> {
        let path = |name: &str| ck.join(format!("{prefix}{name}"));
        toolkit::load_module::<_>(
            behaviour.actor.as_mut().expect("actor present"),
            &path("actor.safetensors"),
        )?;
        toolkit::load_module::<_>(
            behaviour.critic.as_mut().expect("critic present"),
            &path("critic.safetensors"),
        )?;
        toolkit::load_module::<_>(
            behaviour
                .target_critic
                .as_mut()
                .expect("target critic present"),
            &path("target_critic.safetensors"),
        )?;
        let actor = behaviour.actor.take().expect("actor present");
        behaviour.actor = Some(checkpoint::load_module_record(actor, &path("actor_state"))?);
        let critic = behaviour.critic.take().expect("critic present");
        behaviour.critic = Some(checkpoint::load_module_record(
            critic,
            &path("critic_state"),
        )?);
        behaviour.actor_optim = Self::actor_optimizer(self.actor_grad_clip)
            .load_record(checkpoint::load_record(&path("actor_optim"))?);
        behaviour.critic_optim = AdamConfig::new()
            .init()
            .load_record(checkpoint::load_record(&path("critic_optim"))?);
        if let Some(ema) = checkpoint::load_progress(&path("progress.json"))?.return_range_ema {
            behaviour.return_range_ema = ema;
        }
        Ok(())
    }

    /// The learner's contribution to a checkpoint's `progress.json`. The face module owns the file
    /// itself (it is checkpoint-adapter data); these two scalars are learner state.
    #[must_use]
    pub(super) fn progress(&self) -> checkpoint::Progress {
        checkpoint::Progress {
            round: self.round,
            return_range_ema: Some(self.return_range_ema),
            ..checkpoint::Progress::default()
        }
    }

    /// Restore those two scalars from a resumed run's `progress.json`. An absent EMA keeps the
    /// constructor's `1.0`.
    pub(super) const fn restore_progress(&mut self, progress: &checkpoint::Progress) {
        self.round = progress.round;
        if let Some(ema) = progress.return_range_ema {
            self.return_range_ema = ema;
        }
    }

    /// Write the learner's training state into `ckpt_dir`, in [`LEARNER_ARTEFACTS`] order.
    ///
    /// Two groups. (1) The portable, name-keyed safetensors that `eval` and the browsers reload —
    /// the world model and the actor — plus the live critic and the EMA target, which are not
    /// inference artefacts but are exactly what a resume needs (the actor is trained against the
    /// critic, so restoring it beside a randomly-initialised value function drags the policy back
    /// toward noise, and the target is the critic's LAG rather than a copy of it). (2) The
    /// id-preserving records of the three OPTIMISED nets, which restore the `ParamId`s the Adam
    /// states are keyed by, followed by those three Adam states.
    ///
    /// `save_module_record` CONSUMES its module, so the learner is SPENT afterwards: this is the
    /// end-of-run save, and the caller drops the agent right after assembling its artefact ledger.
    pub(super) fn save_state(&mut self, ckpt_dir: &WriteDirectory) -> crate::Result<()> {
        toolkit::save_module_to(self.model(), &ckpt_dir.file("world_model.safetensors")?)?;
        toolkit::save_module_to(self.actor(), &ckpt_dir.file("actor.safetensors")?)?;
        toolkit::save_module_to(self.critic(), &ckpt_dir.file("critic.safetensors")?)?;
        toolkit::save_module_to(
            self.target_critic(),
            &ckpt_dir.file("target_critic.safetensors")?,
        )?;
        let model = self.model.take().expect("model present");
        checkpoint::save_module_record_to(model, &ckpt_dir.file("world_model_state.bpk")?)?;
        let actor = self.actor.take().expect("actor present");
        checkpoint::save_module_record_to(actor, &ckpt_dir.file("actor_state.bpk")?)?;
        let critic = self.critic.take().expect("critic present");
        checkpoint::save_module_record_to(critic, &ckpt_dir.file("critic_state.bpk")?)?;
        checkpoint::save_record_to(
            self.wm_optim
                .as_ref()
                .expect("wm optim present")
                .to_record(),
            &ckpt_dir.file("wm_optim.bpk")?,
        )?;
        checkpoint::save_record_to(
            self.actor_optim.to_record(),
            &ckpt_dir.file("actor_optim.bpk")?,
        )?;
        checkpoint::save_record_to(
            self.critic_optim.to_record(),
            &ckpt_dir.file("critic_optim.bpk")?,
        )?;
        Ok(())
    }

    /// Restore everything [`Self::save_state`] wrote, from a `checkpoints` directory.
    ///
    /// The name-keyed safetensors go first because they are the SHAPE guard — they validate every
    /// expected tensor and fail loudly on a config/shape mismatch, which the record loads below do
    /// not — and the world model's failure is routed through the typed refusal so a moved
    /// RSSM knob is named rather than reported as a raw `ShapeMismatch`. The same weights are then
    /// re-applied to the three OPTIMISED nets from their id-preserving records, so each optimiser
    /// record (keyed by `ParamId`) aligns and its Adam moments actually restore; safetensors drop
    /// `ParamId`s, which would silently no-op the moment restore.
    ///
    /// The actor optimiser is rebuilt through the same constructor as cold start, including the
    /// continuous face's optional gradient-clipping adaptor, before its Adam moments are loaded.
    pub(super) fn load_state(&mut self, ck: &Path) -> crate::Result<()> {
        super::load_world_model_checkpoint(
            self.model.as_mut().expect("model present"),
            &ck.join("world_model.safetensors"),
            &self.rssm,
        )?;
        toolkit::load_module::<_>(
            self.actor.as_mut().expect("actor present"),
            &ck.join("actor.safetensors"),
        )?;
        toolkit::load_module::<_>(
            self.critic.as_mut().expect("critic present"),
            &ck.join("critic.safetensors"),
        )?;
        toolkit::load_module::<_>(
            self.target_critic.as_mut().expect("target critic present"),
            &ck.join("target_critic.safetensors"),
        )?;
        let model = self.model.take().expect("model present");
        self.model = Some(checkpoint::load_module_record(
            model,
            &ck.join("world_model_state"),
        )?);
        let actor = self.actor.take().expect("actor present");
        self.actor = Some(checkpoint::load_module_record(
            actor,
            &ck.join("actor_state"),
        )?);
        let critic = self.critic.take().expect("critic present");
        self.critic = Some(checkpoint::load_module_record(
            critic,
            &ck.join("critic_state"),
        )?);
        self.wm_optim = Some(
            AdamConfig::new()
                .init()
                .load_record(checkpoint::load_record(&ck.join("wm_optim"))?),
        );
        self.actor_optim = Self::actor_optimizer(self.actor_grad_clip)
            .load_record(checkpoint::load_record(&ck.join("actor_optim"))?);
        self.critic_optim = AdamConfig::new()
            .init()
            .load_record(checkpoint::load_record(&ck.join("critic_optim"))?);
        Ok(())
    }

    #[cfg(test)]
    #[must_use]
    pub(super) fn actor_gradient_clip_norm(&self) -> Option<f32> {
        match self.actor_optim.grad_clipping() {
            Some(GradientClipping::Norm(norm)) => Some(*norm),
            _ => None,
        }
    }

    /// Warm-load the two INFERENCE artefacts from `ckpt_dir` — the world model (acting advances the
    /// per-episode latent through its encoder/posterior/GRU) and the actor. The critic, the target,
    /// the moments and the replay are training state a greedy eval never reads, which is why this is
    /// not [`Self::load_state`]; the critic stays at its random init and is never consulted.
    ///
    /// This was spelled outside the type on both faces, reaching into `model` and
    /// `actor` directly.
    pub(crate) fn load_inference(&mut self, ckpt_dir: &Path) -> crate::Result<()> {
        super::load_world_model_checkpoint(
            self.model
                .as_mut()
                .expect("model present after construction"),
            &ckpt_dir.join("world_model.safetensors"),
            &self.rssm,
        )?;
        toolkit::load_module::<_>(
            self.actor
                .as_mut()
                .expect("actor present after construction"),
            &ckpt_dir.join("actor.safetensors"),
        )?;
        Ok(())
    }
}
