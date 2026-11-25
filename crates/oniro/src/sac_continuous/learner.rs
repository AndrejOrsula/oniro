//! SAC **learner state**: the actor, the twin Q critic and its Polyak target, both optimisers'
//! moments, the auto-tuned entropy temperature, and the four-part update that consumes them.
//!
//! The split is by RESPONSIBILITY, not by size. [`crate::sac_continuous`] keeps collection,
//! evaluation, the browser stepper, the family checkpoint adapter and the registry mapping; this
//! module keeps the one thing those all share and none of them may reach into — the mutable learner.
//! Everything that reads or writes the nets, the Adam states and the temperature is here, so a
//! correctness fix to the SAC update rule (the soft twin-Q target, the actor objective, the
//! temperature step, the Polyak mix) changes exactly one implementation site for the whole CPU
//! family. The boundary is pinned by `tests/sac_learner.rs`.
//!
//! **SAC's update is a four-part schedule**: critic → actor →
//! temperature → target. The nets are `Option`s because Burn's optimiser step and the Polyak
//! `soft_update` both CONSUME the module and hand back the new one; they are `Some` at every
//! observable point (between updates), which is what the `expect`s below assert. The temperature is
//! a host `f32` (`α = exp(log_alpha)`): α is constant with respect to the nets, so no in-graph
//! parameter is needed — but it IS learner state, it is tuned by its own analytic gradient toward
//! `target_entropy`, and it is the one scalar the checkpoint carries beyond the module weights.
//!
//! The interface is deliberately narrow and trait-free: build from one immutable [`SacHyper`]
//! record, read the derived action-space configuration, draw a stochastic or greedy action from the
//! current actor, take a detached inference snapshot of it, apply one update from a replay
//! minibatch, read the tuned temperature, and save / load / warm-load the state.
//!
//! THREE consumers reach this type, and the third is why the interface is `pub(crate)` rather than
//! `pub(super)`: the CPU trainer (`super::Sac`, both action kinds), the browser stepper, and the
//! real-time online learner ([`crate::realtime`]), which builds one on a spawned thread and never
//! collects or evaluates at all. That last one is the family's alias [`crate::sac::SacD`].
//!
//! What did NOT move: collection data and the replay itself belong to the parent module — the
//! learner only samples from a replay it is handed — and so does the family's checkpoint ADAPTER.
//! The artefact NAME list, the `sac_state.json` codec and the incomplete-set pre-flight
//! (`super::CHECKPOINT_ARTEFACTS`, `super::checkpoint_adapter::save_scalars_to`, `super::load_scalars`,
//! `super::require_artefacts`) stay in the parent because they are the wire contract the
//! GPU-RESIDENT SAC trainers share; this module owns only which of its OWN state goes into them.
//!
//! All four saved traces in `tests/sac_golden.rs` remain byte-exact, including the final
//! temperature.

use burn::optim::{AdamConfig, GradientsParams, ModuleOptimizer};
use burn::tensor::{Tensor, TensorData};
use rand::rngs::StdRng;

use std::path::Path;

use super::checkpoint_adapter;

use crate::space::SacSpace;
use crate::toolkit::backend::Device;
use crate::toolkit::health::{Health, Mean};
use crate::toolkit::objectives::SacActorLoss;
use crate::toolkit::replay::TransitionReplay;
use crate::toolkit::{checkpoint, health};

use super::{CHECKPOINT_ARTEFACTS, SAC_STATE_SCHEMA_VERSION, SacScalars};
use crate::run_metadata::WriteDirectory;
use crate::toolkit;
use crate::toolkit::backend;
use std::mem;

/// The immutable SAC learner knobs, as ONE value.
///
/// These knobs are fixed for the whole run, so they are data, not a config the learner keeps
/// re-querying: the family config maps onto this record at exactly one point — the parent module's
/// `hyper` mapper — and the record is what travels. The learner never names the public config type.
///
/// The knobs that are NOT here — `reward_scale`, `warmup_steps`, `max_episode_steps`,
/// `eval_max_steps`, plus the orchestration knobs (`seed`, `replay_cap`, `updates_per_iter`,
/// `iterations`, `eval_every`, `eval_episodes`) — belong to collection, evaluation and the run loop,
/// which stay in the parent module. That is the boundary this record draws: everything in it is read
/// by the construction or the update rule below, and nothing else is.
///
/// `batch_size` is here because it is the update's OWN minibatch size (the number of transitions
/// [`SacLearner::try_update`] draws from the replay). The run loop separately uses it as the
/// replay-fill condition for learning; combining these checks belongs in the collection code.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SacHyper {
    /// Actor / critic hidden width — consumed once, at net construction.
    pub hidden: usize,
    /// Adam step size, shared by the actor and the critic.
    pub learning_rate: f64,
    /// Temperature (`log_alpha`) step size.
    pub alpha_lr: f32,
    /// Return discount in the soft twin-Q target.
    pub gamma: f32,
    /// Polyak (EMA) mix-in rate for the target Q.
    pub tau: f32,
    /// Transitions drawn from the replay per gradient update.
    pub batch_size: usize,
    /// Initial temperature (`α = exp(log_alpha)`), consumed once at construction.
    pub init_alpha: f32,
    /// Target entropy override; `None` uses the space's heuristic (`0.98·ln|A|` discrete,
    /// `-act_dim` continuous). Consumed once at construction.
    pub target_entropy: Option<f32>,
    /// The actor and critic step size's schedule, applied through
    /// [`SacLearner::schedule_at`].
    pub lr_schedule: crate::ScheduleFamily,
}

/// The mutable SAC learner: the actor, the live twin-Q critic and its Polyak target, both Adam
/// states, the auto-tuned temperature, the device they live on, the derived action-space
/// configuration, the resolved target entropy, and the immutable knobs the update rule reads.
///
/// The nets are `Option`s so the update can MOVE each one through `Optimizer::step` /
/// `SacSpace::soft_update`, which consume the module and return the stepped one; they are `Some` at
/// every observable point, which is what the `expect`s assert.
pub(crate) struct SacLearner<S: SacSpace> {
    actor: Option<S::Actor>,
    q: Option<S::Critic>,
    q_target: Option<S::Critic>,
    actor_optim: ModuleOptimizer,
    q_optim: ModuleOptimizer,
    log_alpha: f32, // host scalar; α = exp(log_alpha), auto-tuned toward the space target entropy
    device: Device,
    /// The per-space run config (obs dim + `n_actions` / `act_dim` + action-box affine), built once from
    /// the probe env via [`crate::space::ActionSpace::try_build_cfg`].
    cfg: S::Cfg,
    /// For `S = Continuous`, target entropy in normalized `u ∈ [-1, 1]^act_dim` coordinates. The
    /// environment affine affects only executed actions, so this scalar remains `-act_dim` by
    /// default for every choice of finite action bounds; the discrete specialization supplies its
    /// categorical target instead.
    target_entropy: f32,
    hyper: SacHyper,
    /// Health of the updates since the last [`Self::take_health`].
    health: SacHealth,
    /// The learning-rate schedule's multiplier at the current iteration ([`Self::schedule_at`]);
    /// exactly `1` without a schedule.
    lr_scale: f64,
}

/// The SAC health of the updates since the last [`SacLearner::take_health`]. The entropy is the
/// host value the temperature update reads; the other values stay on the device until that call
/// reads them all at once.
#[derive(Default)]
struct SacHealth {
    entropy: Mean,
    updates: Vec<UpdateValues>,
}

/// One completed update's device values, without autodiff.
struct UpdateValues {
    critic_loss: Tensor<1>,
    critic_grad_norm: Tensor<1>,
    actor_grad_norm: Tensor<1>,
    /// Every critic member's value of the replayed actions, member-major.
    replayed_q: Vec<Tensor<1>>,
}

impl<S: SacSpace> SacLearner<S> {
    /// Infallible construction for callers that have already preflighted the action metadata — the
    /// real-time online learner builds its learner inside the spawned learner thread, past every
    /// validation boundary.
    pub(crate) fn new(
        hyper: &SacHyper,
        obs_dim: usize,
        meta: S::HostMeta,
        device: &Device,
    ) -> Self {
        Self::try_new(hyper, obs_dim, meta, device)
            .expect("SAC action metadata must be preflighted before construction")
    }

    /// Build the learner from the probe env's [`crate::space::ActionSpace::HostMeta`] (`n_actions`
    /// discrete / `(act_dim, low, high)` continuous). The net-init ORDER (critic ensemble first,
    /// then actor) is fixed: it decides which draws of the process-global weight-init RNG stream
    /// each net receives, and thus the initial weights for a given seed.
    pub(super) fn try_new(
        hyper: &SacHyper,
        obs_dim: usize,
        meta: S::HostMeta,
        device: &Device,
    ) -> crate::Result<Self> {
        let cfg = S::try_build_cfg(obs_dim, hyper.hidden, meta, device)?;
        let q = S::build_critic(&cfg, device);
        let target_entropy = S::target_entropy(&cfg, hyper.target_entropy);
        Ok(Self {
            actor: Some(S::build_actor(&cfg, device)),
            q_target: Some(q.clone()),
            q: Some(q),
            actor_optim: AdamConfig::new().init(),
            q_optim: AdamConfig::new().init(),
            log_alpha: hyper.init_alpha.max(1e-4).ln(),
            device: device.clone(),
            cfg,
            target_entropy,
            hyper: *hyper,
            health: SacHealth::default(),
            lr_scale: 1.0,
        })
    }

    #[must_use]
    const fn actor(&self) -> &S::Actor {
        self.actor.as_ref().expect("actor present")
    }

    #[must_use]
    const fn q(&self) -> &S::Critic {
        self.q.as_ref().expect("q present")
    }

    /// The derived action-space configuration — what the parent module's collector hands to
    /// [`SacSpace::warmup_action`], and what sizes the run's replay.
    #[must_use]
    pub(super) const fn cfg(&self) -> &S::Cfg {
        &self.cfg
    }

    /// Position the learning-rate schedule for the next updates at schedule
    /// `position` of `horizon`. Without a schedule the multiplier stays exactly `1`.
    pub(crate) fn schedule_at(&mut self, position: usize, horizon: usize) {
        self.lr_scale = self.hyper.lr_schedule.multiplier(position, horizon);
    }

    /// The actor and critic step size of the next update.
    #[must_use]
    fn learning_rate(&self) -> f64 {
        self.hyper.learning_rate * self.lr_scale
    }

    /// Become a copy of `donor`'s learning state: its nets, both Adam states,
    /// temperature, knobs and schedule position. The action-space configuration, device and target
    /// entropy are the run's, shared by every member. Every parameter of `donor` must already be
    /// initialized (it has run an update): burn initializes parameters lazily, and each copy of an
    /// uninitialized one would draw its own weights.
    pub(crate) fn copy_learning_state_from(&mut self, donor: &Self) {
        self.actor.clone_from(&donor.actor);
        self.q.clone_from(&donor.q);
        self.q_target.clone_from(&donor.q_target);
        self.actor_optim = donor.actor_optim.clone();
        self.q_optim = donor.q_optim.clone();
        self.log_alpha = donor.log_alpha;
        self.hyper = donor.hyper;
        self.lr_scale = donor.lr_scale;
        self.health = SacHealth::default();
    }

    /// Re-read the live-updatable knobs from `hyper`: the actor and critic
    /// step size, the temperature step size and the Polyak rate.
    pub(crate) const fn apply_live(&mut self, hyper: &SacHyper) {
        self.hyper = SacHyper {
            learning_rate: hyper.learning_rate,
            alpha_lr: hyper.alpha_lr,
            tau: hyper.tau,
            ..self.hyper
        };
    }

    /// The critic loss of the last update since the previous call (`None` when no update ran) and
    /// the health of those updates, read from the device at once; resets both. The health is the
    /// temperature `alpha` the updates left, and the means over them of the policy entropy
    /// estimate the temperature update reads (`-E[log π]`; for continuous actions, in the
    /// normalized action coordinates), the mean and standard deviation of every critic member's
    /// value of the replayed minibatch actions, and the critic and actor global gradient norms.
    /// Empty when no update ran.
    pub(crate) fn take_health(&mut self) -> crate::Result<(Option<f32>, Health)> {
        let span = mem::take(&mut self.health);
        let mut health = Health::default();
        if span.entropy.value().is_some() {
            health.push("alpha", f64::from(self.alpha()));
            if !self.hyper.lr_schedule.is_constant() {
                health.push("learning_rate", self.learning_rate());
            }
        }
        let mut widths = Vec::with_capacity(span.updates.len());
        let mut tensors = Vec::new();
        for update in span.updates {
            widths.push(update.replayed_q.iter().map(|q| q.dims()[0]).sum::<usize>());
            tensors.extend([
                update.critic_loss,
                update.critic_grad_norm,
                update.actor_grad_norm,
            ]);
            tensors.extend(update.replayed_q);
        }
        let values = if tensors.is_empty() {
            Vec::new()
        } else {
            backend::host_vec::<f32, _, _>(Tensor::cat(tensors, 0), "SAC update health")
                .map_err(|error| error.at_phase(crate::TrainerPhase::UpdateActorValuePlanner))?
        };
        let (mut q_mean, mut q_std) = (Mean::default(), Mean::default());
        let (mut critic_grad_norm, mut actor_grad_norm) = (Mean::default(), Mean::default());
        let mut last_loss = None;
        let mut rest = values.as_slice();
        for width in widths {
            let (update, tail) = rest.split_at(3 + width);
            rest = tail;
            last_loss = Some(update[0]);
            critic_grad_norm.add(f64::from(update[1]));
            actor_grad_norm.add(f64::from(update[2]));
            let (mean, std) = health::mean_and_std(&update[3..]);
            q_mean.add(mean);
            q_std.add(std);
        }
        health.push_mean("entropy", span.entropy);
        health.push_mean("q_mean", q_mean);
        health.push_mean("q_std", q_std);
        health.push_mean("critic_grad_norm", critic_grad_norm);
        health.push_mean("actor_grad_norm", actor_grad_norm);
        Ok((last_loss, health))
    }

    /// The auto-tuned temperature `α = exp(log_alpha)` — the run's reported `final_alpha` and the
    /// browser stepper's per-update diagnostic.
    #[must_use]
    pub(super) fn alpha(&self) -> f32 {
        self.log_alpha.exp()
    }

    /// A detached inference-backend snapshot of the actor (`.valid()` drops the autodiff graph). For
    /// `S = Discrete` this is the [`crate::toolkit::nets::PolicyNet`] snapshot the real-time async
    /// learner publishes to its actor thread ([`crate::realtime`]).
    #[must_use]
    pub(crate) fn actor_snapshot(&self) -> S::Actor {
        use burn::module::Module;
        self.actor().clone().valid()
    }

    /// One observation's admitted policy row ([`SacSpace::PolicyRow`]). Draws no RNG; a
    /// non-finite policy output is an error.
    pub(super) fn policy_row(&self, obs: &[f32]) -> crate::Result<S::PolicyRow> {
        S::policy_row(self.actor(), &self.cfg, obs, &self.device)
    }

    /// A stochastic on-policy collection action from an admitted row: a categorical sample
    /// (discrete) or a tanh-Gaussian sample (continuous), drawn from `rng` in the established
    /// order.
    pub(super) fn sample_policy_row(&self, row: &S::PolicyRow, rng: &mut StdRng) -> S::Act {
        S::sample_policy_row(&self.cfg, row, rng)
    }

    /// The greedy (deterministic) action host-side, for collection warmup fallthrough + eval:
    /// `argmax` logits (discrete) or the clipped mean (continuous). Draws no RNG. A non-finite
    /// policy output is an error.
    pub(super) fn greedy_action(&self, obs: &[f32]) -> crate::Result<S::Act> {
        S::greedy_action(self.actor(), &self.cfg, obs, &self.device)
    }

    /// One SAC gradient update from a replay minibatch: critic (soft twin-Q target) → actor
    /// → temperature (analytic) → Polyak target. [`Self::take_health`] reads its critic loss. The
    /// action-kind-specific critic + actor losses (discrete exact-expectation vs continuous
    /// reparameterised sample — and, for continuous, the DETACHED next-action sample the target
    /// needs) are the [`SacSpace`] hooks; the schedule, optimiser steps, α update, and target EMA
    /// are shared. The RNG draw order is the host replay sample, then any continuous device
    /// samples.
    pub(crate) fn try_update(
        &mut self,
        replay: &TransitionReplay,
        rng: &mut StdRng,
    ) -> crate::Result<()> {
        let completed = self.try_update_interruptible(replay, rng, || false)?;
        debug_assert!(completed, "the never-cancel predicate completes the update");
        Ok(())
    }

    /// One SAC update with cooperative cancellation between backend phases.
    ///
    /// `Ok(false)` means cancellation won before the next phase. Any module temporarily taken for
    /// a consuming Burn operation is restored first, so the learner stays structurally valid for
    /// its final actor snapshot. A backend operation already in progress cannot be preempted; the
    /// next predicate check runs immediately after that operation returns.
    #[expect(
        clippy::too_many_lines,
        reason = "keeps cancellation checks and fallible reads in critic, actor, and target update order"
    )]
    pub(crate) fn try_update_interruptible(
        &mut self,
        replay: &TransitionReplay,
        rng: &mut StdRng,
        mut cancelled: impl FnMut() -> bool,
    ) -> crate::Result<bool> {
        if cancelled() {
            return Ok(false);
        }

        let batch = self.hyper.batch_size;
        let sample = replay
            .try_sample(batch, rng)
            .map_err(|error| error.at_phase(crate::TrainerPhase::UpdateActorValuePlanner))?;
        let dev = self.device.clone();
        let obs_dim = S::obs_dim(&self.cfg);
        let s = Tensor::<2>::from_data(TensorData::new(sample.obs, [batch, obs_dim]), &dev);
        let a = S::replay_act(sample.act, batch, &self.cfg, &dev);
        let r = Tensor::<1>::from_data(TensorData::new(sample.rew, [batch]), &dev);
        let s2 = Tensor::<2>::from_data(TensorData::new(sample.next_obs, [batch, obs_dim]), &dev);
        let done = Tensor::<1>::from_data(TensorData::new(sample.done, [batch]), &dev);
        let alpha = self.log_alpha.exp();
        if cancelled() {
            return Ok(false);
        }

        // ---- Critic: soft twin-Q target (the space samples + detaches any next action internally). ----
        let q = self
            .q
            .as_ref()
            .expect("live critic is installed between optimizer steps");
        let (critic_loss, replayed_q) = S::critic_loss(crate::space::SacCriticInput {
            q,
            q_target: self
                .q_target
                .as_ref()
                .expect("target critic remains installed between Polyak updates"),
            actor: self.actor(),
            cfg: &self.cfg,
            observations: s.clone(),
            actions: a,
            rewards: r,
            next_observations: s2,
            done,
            alpha,
            gamma: self.hyper.gamma,
            device: &dev,
        });
        let critic_loss_value = critic_loss.clone().inner();
        if cancelled() {
            return Ok(false);
        }
        let grads = GradientsParams::from_grads(critic_loss.backward(), q);
        if cancelled() {
            return Ok(false);
        }
        let critic_grad_norm = health::grad_norm_tensor::<_>(q, &grads);
        let q = self
            .q
            .take()
            .expect("live critic remains installed until the optimizer step");
        self.q = Some(self.q_optim.step(self.learning_rate(), q, grads));
        if cancelled() {
            return Ok(false);
        }

        // ---- Actor + temperature. The space returns the pre-step mean log-probability alongside
        // the loss for the analytic α gradient. For `S = Continuous`, this is
        // `mean_normalized_log_prob = E[logπ_u] = -H_u`; its affine environment-action map is not
        // part of the scalar, and the continuous target entropy uses the same normalized coords.
        // The discrete specialization supplies its categorical log-probability/target instead. ----
        let actor = self.actor();
        let SacActorLoss {
            loss: actor_loss,
            mean_log_prob,
        } = S::actor_loss(
            self.q
                .as_ref()
                .expect("live critic is restored after every optimizer step"),
            actor,
            &self.cfg,
            s,
            alpha,
            &dev,
        )
        .map_err(|error| error.at_phase(crate::TrainerPhase::UpdateActorValuePlanner))?;
        if cancelled() {
            return Ok(false);
        }
        let grads = GradientsParams::from_grads(actor_loss.backward(), actor);
        if cancelled() {
            return Ok(false);
        }
        let actor_grad_norm = health::grad_norm_tensor::<_>(actor, &grads);
        let actor = self
            .actor
            .take()
            .expect("actor remains installed until the optimizer step");
        self.actor = Some(self.actor_optim.step(self.learning_rate(), actor, grads));
        self.log_alpha = (self.log_alpha
            + self.hyper.alpha_lr * (mean_log_prob + self.target_entropy))
            .clamp(-10.0, 2.0);
        if cancelled() {
            return Ok(false);
        }

        // ---- Polyak target update. `soft_update`'s tau is the target RETENTION (τ=1 keeps the
        // target, τ=0 copies live), so the standard SAC mix-in coefficient `tau` maps to `1 - tau`
        // (slow target: keep 1-tau of the target, mix in tau of live). ----
        let qt = self
            .q_target
            .take()
            .expect("target critic remains installed between Polyak updates");
        self.q_target = Some(S::soft_update(
            qt,
            self.q
                .as_ref()
                .expect("live critic is restored after every optimizer step"),
            1.0 - self.hyper.tau,
        ));

        // A parameter without a gradient leaves no norm; it reads as zero.
        let zero = || Tensor::<1>::zeros([1], &dev).inner();
        self.health.entropy.add(-f64::from(mean_log_prob));
        self.health.updates.push(UpdateValues {
            critic_loss: critic_loss_value,
            critic_grad_norm: critic_grad_norm.unwrap_or_else(zero),
            actor_grad_norm: actor_grad_norm.unwrap_or_else(zero),
            replayed_q,
        });
        Ok(true)
    }

    /// Write the learner's training state into `ckpt_dir`, returning the artefact filenames.
    ///
    /// Three groups. (1) The ACTOR: the portable, name-keyed `policy.safetensors` (the inference
    /// artefact `eval` and the browser reload), the id-preserving `policy_state` record, and its Adam
    /// moments. (2) The CRITICS: the live twin Q's id-preserving `critic_state` record plus its own
    /// Adam moments, and the Polyak target as `target_q.safetensors` (an EMA net is never optimised,
    /// so it stays on the safetensors path — the rule [`crate::toolkit::checkpoint`]'s header states
    /// and TD-MPC2 follows). (3) `sac_state.json`, the one host scalar the update carries: the
    /// auto-tuned `log_alpha`.
    ///
    /// The critics are not INFERENCE artefacts, but they are exactly what a resume needs: SAC's actor
    /// loss is backprop THROUGH Q, so restoring the actor against a randomly-initialised critic drags
    /// the trained policy toward a random value function. The REPLAY is collection state, not
    /// learner state: the run driver persists it beside these files as `replay.json`
    /// (`checkpoint::save_transition_replay_if_within_limit`), with the collector's step count.
    pub(super) fn save_state(&self, ckpt_dir: &WriteDirectory) -> crate::Result<Vec<String>> {
        self.save_state_prefixed(ckpt_dir, "")
    }

    /// [`Self::save_state`] with every artefact name prefixed by `prefix` (an in-run population
    /// member's `member{m}_`; no dot, which burn's record paths would read as an extension).
    pub(super) fn save_state_prefixed(
        &self,
        ckpt_dir: &WriteDirectory,
        prefix: &str,
    ) -> crate::Result<Vec<String>> {
        let file = |name: &str| ckpt_dir.file(format!("{prefix}{name}"));
        toolkit::save_module_to(self.actor(), &file("policy.safetensors")?)?;
        checkpoint::save_module_record_to(self.actor().clone(), &file("policy_state.bpk")?)?;
        checkpoint::save_record_to(self.actor_optim.to_record(), &file("policy_optim.bpk")?)?;
        checkpoint::save_module_record_to(self.q().clone(), &file("critic_state.bpk")?)?;
        checkpoint::save_record_to(self.q_optim.to_record(), &file("critic_optim.bpk")?)?;
        toolkit::save_module_to(
            self.q_target
                .as_ref()
                .expect("target critic remains installed between Polyak updates"),
            &file("target_q.safetensors")?,
        )?;
        checkpoint_adapter::save_scalars_to(
            SacScalars {
                schema_version: SAC_STATE_SCHEMA_VERSION,
                log_alpha: self.log_alpha,
            },
            &file("sac_state.json")?,
        )?;
        Ok(CHECKPOINT_ARTEFACTS
            .iter()
            .map(|name| format!("{prefix}{name}"))
            .collect())
    }

    /// Restore everything [`Self::save_state`] wrote. A missing artefact is an ERROR, not a silent
    /// cold-start of that piece (the discipline the resident resume tests already pin for the Adam
    /// record), so a checkpoint written before the critics were persisted is rejected outright rather
    /// than half-restored — by `super::require_artefacts` up front, which names the missing file
    /// (the loaders themselves report a path-less `FileNotFound`).
    ///
    /// The ACTOR takes three steps, in the order that makes its moments actually take effect: the
    /// portable name-keyed weights (a shape guard) → the id-preserving record, which restores the
    /// `ParamId`s the Adam state is keyed by → the moments. The live CRITIC takes only the last two:
    /// it is not an inference/interop artefact, so `save_state` writes no `critic.safetensors` for it
    /// to be shape-checked against. The Polyak TARGET is not optimised, so it is the safetensors
    /// artefact alone.
    pub(super) fn load_state(&mut self, ck: &Path) -> crate::Result<()> {
        self.load_state_prefixed(ck, "")
    }

    /// [`Self::load_state`] of the artefacts [`Self::save_state_prefixed`] wrote under `prefix`.
    pub(super) fn load_state_prefixed(&mut self, ck: &Path, prefix: &str) -> crate::Result<()> {
        super::require_artefacts_prefixed(ck, prefix)?;
        let path = |name: &str| ck.join(format!("{prefix}{name}"));
        toolkit::load_module::<_>(
            self.actor.as_mut().expect("actor present"),
            &path("policy.safetensors"),
        )?;
        let actor = self.actor.take().expect("actor present");
        self.actor = Some(checkpoint::load_module_record(
            actor,
            &path("policy_state"),
        )?);
        self.actor_optim = AdamConfig::new()
            .init()
            .load_record(checkpoint::load_record(&path("policy_optim"))?);
        // The twin critics + their moments: without these the restored actor's first gradient steps
        // optimise it against an untrained Q.
        let q = self.q.take().expect("q present");
        self.q = Some(checkpoint::load_module_record(q, &path("critic_state"))?);
        self.q_optim = AdamConfig::new()
            .init()
            .load_record(checkpoint::load_record(&path("critic_optim"))?);
        // The Polyak target is the critic's LAG, not a copy of it, so it is restored in its own right
        // (re-cloning `q` here would silently reset the target EMA).
        toolkit::load_module::<_>(
            self.q_target
                .as_mut()
                .expect("target critic remains installed between Polyak updates"),
            &path("target_q.safetensors"),
        )?;
        self.log_alpha = super::load_scalars(&path("sac_state.json"))?.log_alpha;
        Ok(())
    }

    /// Warm-load the portable `policy.safetensors` from `ckpt_dir` into the actor (the checkpoint
    /// EVAL path; errors on a shape mismatch — never evaluates random weights). The critics, the
    /// moments and the temperature are training state a greedy eval never reads, which is why this is
    /// not [`Self::load_state`].
    ///
    pub(super) fn load_policy(&mut self, ckpt_dir: &Path) -> crate::Result<()> {
        toolkit::load_module::<_>(
            self.actor.as_mut().expect("actor present"),
            &ckpt_dir.join("policy.safetensors"),
        )
    }

    pub(super) fn load_policy_bytes(&mut self, bytes: &[u8]) -> crate::Result<()> {
        toolkit::load_module_from_bytes::<_>(self.actor.as_mut().expect("actor present"), bytes)
    }
}

/// Test-only probes for the parent module's resume and target-entropy guards, which assert on state
/// the production interface deliberately does not expose. Kept behind `cfg(test)` so the shipped
/// interface stays the narrow one above.
#[cfg(test)]
impl<S: SacSpace> SacLearner<S> {
    /// The live twin-Q critic (fingerprinted by the resume guard).
    #[must_use]
    pub(super) fn live_critic(&self) -> &S::Critic {
        self.q()
    }

    /// The Polyak target critic — a LAG of the live one, not a copy, which is exactly what the
    /// resume guard checks came back.
    #[must_use]
    pub(super) fn target_critic(&self) -> &S::Critic {
        self.q_target
            .as_ref()
            .expect("target critic remains installed between Polyak updates")
    }

    /// The raw `log α`, compared bit-for-bit by the resume guard (production reads the exponentiated
    /// [`Self::alpha`]).
    #[must_use]
    pub(super) fn log_alpha(&self) -> f32 {
        self.log_alpha
    }

    /// The resolved target entropy the temperature is tuned toward.
    #[must_use]
    pub(super) fn target_entropy(&self) -> f32 {
        self.target_entropy
    }

    /// Replace the actor in tests that need a precisely controlled forward pass.
    pub(super) fn replace_actor(&mut self, actor: S::Actor) {
        self.actor = Some(actor);
    }
}
