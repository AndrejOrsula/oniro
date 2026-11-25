//! Diagnostic world-model training (open-loop obs-prediction curves): [`WorldModelConfig`],
//! [`WorldModelOutcome`], and [`train_world_model_cartpole`].

use super::WorldModelOptimizer;
use burn::optim::{AdamConfig, GradientsParams};
use burn::tensor::Tensor;
use rand::SeedableRng;
use rand::rngs::StdRng;

use crate::reinforce::{PolicySnapshot, ReinforceConfig};
use crate::runtime::RuntimeContext;
use crate::toolkit::backend::Device;
use crate::toolkit::env::{CartPole, DiscreteEnv};
use crate::toolkit::replay::ValidatedReplay;
use crate::toolkit::rssm::{Rssm, RssmConfig};
use crate::toolkit::{backend, health, replay, rssm};
use crate::{reinforce, validation};

/// A trained world model plus the artefacts the diagnostic caller needs.
struct BuiltWorldModel {
    /// The trained model.
    model: Rssm,
    /// The policy snapshots of the behavioural curriculum.
    snapshots: Vec<PolicySnapshot>,
    /// The per-iteration loss trace.
    train_losses: Vec<f32>,
}

// --- world-model training (diagnostic) ------------------------------------

#[derive(Clone, Debug)]
/// Configuration for CartPole world-model training and its open-loop diagnostic.
///
/// The diagnostic compares held-out prediction curves with simple baselines. Its results do not
/// determine whether training passes or whether the policy learns the task. See [`WorldModelOutcome`] for the returned curves.
pub struct WorldModelConfig {
    /// Seed used for policy collection, RSSM initialization, and replay sampling.
    pub seed: u64,
    /// World-model training iterations (one masked window batch each).
    pub iterations: usize,
    /// Number of replay windows sampled in each training iteration.
    pub batch_size: usize,
    /// Fixed training-window length (steps).
    pub window: usize,
    /// Posterior warmup steps before the open-loop rollout in the eval. The CartPole diagnostic
    /// requires at least one; ordinary Dreamer permits zero through the shared validator.
    pub warmup: usize,
    /// Open-loop rollout length (the long horizon being proven).
    pub horizon: usize,
    /// Adam learning rate for world-model updates.
    pub learning_rate: f64,
    /// Number of REINFORCE policy snapshots in the behavioural curriculum.
    pub snapshot_count: usize,
    /// Episodes collected per snapshot for the training buffer.
    pub episodes_per_snapshot: usize,
    /// Held-out terminating ("approach to a fall") episodes for the eval.
    pub eval_episodes: usize,
    /// Weight on the free-running overshoot loss (multi-step prior prediction).
    pub overshoot_scale: f64,
    /// Weight on the continuation (termination) BCE loss.
    pub continue_scale: f64,
    /// REINFORCE training used to produce the snapshot curriculum.
    pub reinforce: ReinforceConfig,
    /// RSSM architecture and loss configuration. Observation and action dimensions are set from
    /// the CartPole environment when the model is built.
    pub rssm: RssmConfig,
}

impl Default for WorldModelConfig {
    fn default() -> Self {
        Self {
            seed: 0,
            iterations: 250,
            batch_size: 32,
            window: 20,
            warmup: 5,
            horizon: 20,
            learning_rate: 3e-4,
            snapshot_count: 5,
            episodes_per_snapshot: 8,
            eval_episodes: 16,
            overshoot_scale: 1.0,
            continue_scale: 1.0,
            reinforce: ReinforceConfig {
                iterations: 80,
                max_episode_steps: 200,
                ..ReinforceConfig::default()
            },
            rssm: RssmConfig::default(),
        }
    }
}

impl WorldModelConfig {
    /// The open-loop diagnostic needs an observed posterior before predicting forward.
    fn validate_diagnostic(&self) -> crate::Result<()> {
        self.validate()?;
        if self.warmup > self.horizon {
            return Err(crate::OniroError::InvalidConfig(format!(
                "world_model.warmup must not exceed horizon; got {} > {}",
                self.warmup, self.horizon
            )));
        }
        self.warmup.checked_add(self.horizon).ok_or_else(|| {
            crate::OniroError::InvalidConfig(
                "world_model warmup + horizon overflows usize".to_string(),
            )
        })?;
        validation::check_usize("world_model.warmup", self.warmup, 1, 100)
    }

    /// Validate shared world-model training fields before replay or device allocation. The
    /// diagnostic-only relation between posterior warmup and open-loop horizon is enforced by
    /// `validate_diagnostic`.
    pub(crate) fn validate(&self) -> crate::Result<()> {
        validation::check_usize("world_model.iterations", self.iterations, 0, 5_000)?;
        validation::check_usize("world_model.batch_size", self.batch_size, 1, 512)?;
        validation::check_usize("world_model.window", self.window, 2, 200)?;
        validation::check_usize("world_model.warmup", self.warmup, 0, 100)?;
        validation::check_overshoot_warmup("world_model", self.warmup, self.window)?;
        validation::check_usize("world_model.horizon", self.horizon, 1, 200)?;
        validation::check_f64(
            "world_model.learning_rate",
            self.learning_rate,
            1.0e-6,
            0.01,
        )?;
        validation::check_usize("world_model.snapshot_count", self.snapshot_count, 1, 50)?;
        validation::check_usize(
            "world_model.episodes_per_snapshot",
            self.episodes_per_snapshot,
            1,
            100,
        )?;
        validation::check_usize("world_model.eval_episodes", self.eval_episodes, 1, 100)?;
        validation::check_f64(
            "world_model.overshoot_scale",
            self.overshoot_scale,
            0.0,
            10.0,
        )?;
        validation::check_f64("world_model.continue_scale", self.continue_scale, 0.0, 10.0)?;
        self.reinforce.validate()?;

        let rssm = &self.rssm;
        validation::check_usize("world_model.rssm.hidden", rssm.hidden, 8, 1_024)?;
        validation::check_usize("world_model.rssm.groups", rssm.groups, 1, 64)?;
        validation::check_usize("world_model.rssm.classes", rssm.classes, 1, 64)?;
        validation::check_usize("world_model.rssm.feature", rssm.feature, 8, 1_024)?;
        validation::check_f64("world_model.rssm.free_bits", rssm.free_bits, 0.0, 3.0)?;
        validation::check_f64("world_model.rssm.kl_balance", rssm.kl_balance, 0.0, 1.0)?;
        validation::check_f64("world_model.rssm.kl_scale", rssm.kl_scale, 0.0, 5.0)?;
        validation::check_f32("world_model.rssm.unimix", rssm.unimix, 0.0, 1.0)?;
        validation::check_usize("world_model.rssm.reward_bins", rssm.reward_bins, 0, 255)?;
        validation::check_f32(
            "world_model.rssm.reward_symlog_range",
            rssm.reward_symlog_range,
            1.0,
            20.0,
        )?;
        rssm.groups.checked_mul(rssm.classes).ok_or_else(|| {
            crate::OniroError::InvalidConfig(
                "world_model.rssm groups × classes overflows usize".to_string(),
            )
        })?;
        Ok(())
    }
}

/// Diagnostic trace from the world-model build.
///
/// Obs-prediction is a weak metric on CartPole (static states favour "no change", chaotic falls are
/// unpredictable past a few steps), so these curves are DIAGNOSTICS, not a proof — the proof is
/// behaviour learning ([`train_dreamer`](super::train_dreamer)).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct WorldModelOutcome {
    /// Weighted total world-model training loss recorded after each iteration.
    pub train_losses: Vec<f32>,
    /// Open-loop (prior-rollout) prediction MSE per horizon, after training.
    pub model_curve_end: Vec<f32>,
    /// Latent-frozen ablation (same model, dynamics OFF) — the fair dynamics
    /// baseline (pays the same autoencoding floor as the model).
    pub model_frozen_curve: Vec<f32>,
    /// Velocity-extrapolation reference (raw obs; dodges the autoencoding floor).
    pub velocity_curve: Vec<f32>,
    /// Persistence (predict-no-change) reference.
    pub persistence_curve: Vec<f32>,
}

/// Inputs shared by one world-model update span. The model and optimiser stay separate because
/// the update returns both even when a sample or device read fails before the optimiser step.
pub(crate) struct WmUpdateContext<'replay, 'health> {
    pub(crate) config: &'replay WorldModelConfig,
    pub(crate) replay: ValidatedReplay<'replay>,
    pub(crate) steps: usize,
    pub(crate) rng: &'replay mut StdRng,
    pub(crate) device: &'replay Device,
    pub(crate) health: Option<&'health mut super::learner::RoundHealth>,
}

/// `steps` world-model gradient updates on the replay buffer (Adam state in
/// `optim` persists across calls, so online updates keep momentum). `config.rssm`
/// must already carry the env's obs/action dims. `health`, when given, accumulates each step's
/// loss terms and gradient norm without a device read.
pub(crate) fn wm_update(
    mut model: Rssm,
    mut optim: WorldModelOptimizer,
    context: WmUpdateContext<'_, '_>,
) -> (Rssm, WorldModelOptimizer, crate::Result<()>) {
    let WmUpdateContext {
        config,
        replay,
        steps,
        rng,
        device,
        mut health,
    } = context;
    for _ in 0..steps {
        let grads = match wm_gradients(&model, config, &replay, rng, device, health.as_deref_mut())
        {
            Ok(grads) => grads,
            Err(error) => return (model, optim, Err(error)),
        };
        model = optim.step(config.learning_rate, model, grads);
    }
    (model, optim, Ok(()))
}

/// The weighted world-model objective: reconstruction + reward + KL + overshoot + continuation.
#[must_use]
fn wm_total(losses: rssm::SeqLosses, config: &WorldModelConfig) -> Tensor<1> {
    losses.recon
        + losses.reward
        + losses.kl.mul_scalar(config.rssm.kl_scale as f32)
        + losses.open_loop.mul_scalar(config.overshoot_scale as f32)
        + losses
            .continue_loss
            .mul_scalar(config.continue_scale as f32)
}

/// One [`wm_update`] step up to its optimiser step: sample a window batch, run the sequence
/// losses, record health, and return the gradients of the weighted total.
fn wm_gradients(
    model: &Rssm,
    config: &WorldModelConfig,
    replay: &ValidatedReplay<'_>,
    rng: &mut StdRng,
    device: &Device,
    mut health: Option<&mut super::learner::RoundHealth>,
) -> crate::Result<GradientsParams> {
    let min_valid = (config.window / 2).max(4);
    let window =
        replay.try_sample_window_batch(config.batch_size, config.window, min_valid, rng, device)?;
    let losses = rssm::run_sequence(
        model,
        &config.rssm,
        &window.obs,
        &window.act,
        &window.rew,
        &window.cont,
        &window.mask,
        config.warmup,
        rng,
        device,
    )?;
    if let Some(health) = health.as_deref_mut() {
        health.kl.add(losses.kl.clone().inner());
        health.recon.add(losses.recon.clone().inner());
        health.reward.add(losses.reward.clone().inner());
        health
            .continuation
            .add(losses.continue_loss.clone().inner());
    }
    let grads = wm_total(losses, config).backward();
    let grads = GradientsParams::from_grads(grads, model);
    if let Some(health) = health {
        health
            .wm_grad_norm
            .add_some(health::grad_norm_tensor::<_>(model, &grads));
    }
    Ok(grads)
}

/// Train the RSSM world model (recon + reward + KL + overshoot + continuation) on
/// a behavioural curriculum collected from `make_env`. Returns the trained model,
/// the policy snapshots, and the per-iteration loss trace.
/// Deterministic for a fixed seed.
fn build_world_model<E, F>(
    config: &WorldModelConfig,
    make_env: &F,
    device: &Device,
) -> crate::Result<BuiltWorldModel>
where
    E: DiscreteEnv,
    F: Fn(u64) -> crate::Result<E>,
{
    // Behavioural curriculum: train REINFORCE, snapshot a spread of policies.
    let snapshots = reinforce::collect_policy_snapshots_admitted(
        &config.reinforce,
        config.snapshot_count,
        make_env,
        None,
    )?;

    // Re-seed for deterministic RSSM init (policy training advanced the global
    // Flex RNG); env actions + window sampling use a separate seeded RNG.
    device.seed(config.seed);
    let mut env = make_env(config.seed)?;
    let mut rssm = config.rssm.clone();
    rssm.obs_dim = env.obs_dim();
    rssm.n_actions = env.n_actions();
    let mut model = Rssm::new(&rssm, device);
    let mut optim = AdamConfig::new().init();
    let mut rng = StdRng::seed_from_u64(config.seed);

    let train_episodes = replay::collect_curriculum(
        &snapshots,
        &mut env,
        &mut rng,
        config.episodes_per_snapshot,
        config.reinforce.max_episode_steps,
    )?;

    let min_valid = (config.window / 2).max(4);
    let train_replay = ValidatedReplay::try_new(&train_episodes, rssm.obs_dim, rssm.n_actions)?;
    let mut train_losses = Vec::with_capacity(config.iterations);
    for _ in 0..config.iterations {
        let window = train_replay.try_sample_window_batch(
            config.batch_size,
            config.window,
            min_valid,
            &mut rng,
            device,
        )?;
        let losses = rssm::run_sequence(
            &model,
            &rssm,
            &window.obs,
            &window.act,
            &window.rew,
            &window.cont,
            &window.mask,
            config.warmup,
            &mut rng,
            device,
        )
        .map_err(|error| error.at_phase(crate::TrainerPhase::UpdateWorldModel))?;
        let total = wm_total(losses, config);
        let total_value = backend::host_vec::<f32, _, _>(total.clone(), "loss")
            .map_err(|error| error.at_phase(crate::TrainerPhase::UpdateWorldModel))?[0];
        let grads = total.backward();
        let grads = GradientsParams::from_grads(grads, &model);
        model = optim.step(config.learning_rate, model, grads);
        train_losses.push(total_value);
    }

    Ok(BuiltWorldModel {
        model,
        snapshots,
        train_losses,
    })
}

/// Train the CartPole world model and report its open-loop diagnostic curves.
///
/// CartPole-specific: the velocity-extrapolation baseline assumes CartPole's
/// `[x, x_dot, theta, theta_dot]` layout. Requires `warmup >= 1`; zero returns `InvalidConfig`
/// before curriculum, device, environment or model work.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` fails diagnostic validation, and an error if the REINFORCE
/// policy curriculum, the CartPole environment, replay validation or window sampling, or the
/// held-out evaluation collection fails.
pub fn train_world_model_cartpole(config: &WorldModelConfig) -> crate::Result<WorldModelOutcome> {
    // The runtime context manages the process-wide lease — see [`super::train_dreamer`]. This
    // diagnostic owns its CartPole factory internally, so the context still refuses a second
    // operation with `Busy` before any model or replay work begins.
    RuntimeContext::admit_family_training(config.seed, || {
        train_world_model_cartpole_admitted(config)
    })
}

pub(crate) fn train_world_model_cartpole_admitted(
    config: &WorldModelConfig,
) -> crate::Result<WorldModelOutcome> {
    config.validate_diagnostic()?;
    let device = backend::device();
    let make_env = |seed| CartPole::try_new(seed);
    let BuiltWorldModel {
        model,
        snapshots,
        train_losses,
    } = build_world_model(config, &make_env, &device)?;

    // Held-out eval (disjoint seed) of terminating "approach to a fall" windows.
    let mut env = make_env(config.seed.wrapping_add(1))?;
    let (obs_dim, n_actions) = (env.obs_dim(), env.n_actions());
    let mut rng = StdRng::seed_from_u64(config.seed.wrapping_add(1));
    let eval_length = config.warmup + config.horizon;
    let eval_episodes = replay::collect_fall_eval_episodes(
        &snapshots,
        &mut env,
        &mut rng,
        config.eval_episodes,
        eval_length,
        config.reinforce.max_episode_steps,
    )?;
    let replay::EvaluationBatch {
        observations: eval_obs,
        actions: eval_act,
    } = replay::stack_eval(&eval_episodes, eval_length, obs_dim, n_actions, &device);
    let rssm::BaselineCurves {
        velocity: velocity_curve,
        persistence: persistence_curve,
    } = rssm::baseline_curves(&eval_obs, config.warmup, config.horizon)
        .map_err(|error| error.at_phase(crate::TrainerPhase::Evaluate))?;
    let mut rssm = config.rssm.clone();
    rssm.obs_dim = obs_dim;
    rssm.n_actions = n_actions;
    let (model_curve_end, model_frozen_curve) = rssm::model_horizon_error(
        &model,
        &rssm,
        &eval_obs,
        &eval_act,
        config.warmup,
        config.horizon,
        &device,
    )
    .map_err(|error| error.at_phase(crate::TrainerPhase::Evaluate))?;

    Ok(WorldModelOutcome {
        train_losses,
        model_curve_end,
        model_frozen_curve,
        velocity_curve,
        persistence_curve,
    })
}

#[cfg(test)]
mod tests {
    use super::WorldModelConfig;

    /// `run_sequence` predicts steps `warmup..window` open-loop; with `warmup >= window` there is
    /// none, and the overshoot term silently becomes zero. Training refuses that up front.
    #[test]
    fn training_refuses_a_warmup_that_leaves_no_overshoot_step() {
        for warmup in [20, 25] {
            let config = WorldModelConfig {
                window: 20,
                warmup,
                ..WorldModelConfig::default()
            };
            let error = config
                .validate()
                .expect_err("warmup >= window leaves no predicted step");
            assert!(
                matches!(&error, crate::OniroError::InvalidConfig(message)
                    if message.contains("world_model.warmup") && message.contains("world_model.window")),
                "{error}"
            );
        }
        WorldModelConfig {
            window: 20,
            warmup: 19,
            ..WorldModelConfig::default()
        }
        .validate()
        .expect("one predicted step is enough");
    }

    #[test]
    fn diagnostic_requires_an_observed_step_without_changing_shared_validation() {
        let mut config = WorldModelConfig {
            warmup: 0,
            ..WorldModelConfig::default()
        };
        config.validate().expect("validate succeeds");
        assert!(matches!(
            config.validate_diagnostic(),
            Err(crate::OniroError::InvalidConfig(message)) if message.contains("world_model.warmup")
        ));
        config.warmup = 1;
        config
            .validate_diagnostic()
            .expect("validate_diagnostic succeeds");

        config.window = 30;
        config.warmup = 25;
        config.horizon = 20;
        config.validate().expect("validate succeeds");
        assert!(matches!(
            config.validate_diagnostic(),
            Err(crate::OniroError::InvalidConfig(message))
                if message.contains("must not exceed horizon")
        ));
    }
}
