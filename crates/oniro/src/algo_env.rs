//! Concrete env SELECTORS shared by the training-algorithm registry blocks (co-located with their
//! trainers). Each algo's `train`/`eval` builds ONE concrete env factory here — a closure the
//! generic trainers monomorphise over a single [`crate::env::DiscreteEnv`] / [`crate::env::ContinuousEnv`] type — from the
//! `[train] env` name (and `[train] pixel` on the discrete side). Behind the `gymnasium` feature.

use crate::space::{Continuous, Discrete};
use crate::toolkit::checkpoint;
use crate::toolkit::env::{
    Acrobot, CartPole, ContinuousEnv, DiscreteEnv, EnvStep, EvalNormalizedEnv, Flappy, MountainCar,
    MountainCarContinuous, Pendulum, PixelCartPole, PointMass, Taxi,
};
#[cfg(feature = "gymnasium_rapier")]
use crate::toolkit::env::{Lander, Pusher};
use crate::toolkit::lanes::{LaneSource, Lanes, NormLayers};
use crate::{OniroError, RunConfig, toolkit};
use gymnasium::envs::{
    AcrobotConfig, AcrobotEnv, CartPoleConfig, CartPoleEnv, MountainCarConfig,
    MountainCarContinuousConfig, MountainCarContinuousEnv, MountainCarEnv, PendulumConfig,
    PendulumEnv, PointMassConfig, PointMassEnv, TaxiConfig, TaxiEnv,
};
#[cfg(feature = "gymnasium_rapier")]
use gymnasium::envs::{LanderConfig, LanderEnv, PusherConfig, PusherEnv};
use std::fmt;
use std::fmt::{Debug, Formatter};
use std::path::Path;

/// One concrete DISCRETE env factory (captures the `Copy` kind), so the generic
/// trainers monomorphise over a single [`crate::env::DiscreteEnv`] type. Errors if `train.env`
/// is not a discrete env (e.g. a continuous algo pointed at `pendulum`).
pub(crate) fn discrete_make_env(
    config: &RunConfig,
) -> crate::Result<impl Fn(u64) -> crate::Result<EnvSelected> + use<>> {
    // `[train] pixel = Some(n)` selects the pixel-rendered CartPole (validate() already
    // ensured algo=tdmpc2 + env=cartpole); otherwise parse the vector env name.
    let kind = match config.train.pixel {
        Some(side) => EnvKind::PixelCartPole(side),
        None => EnvKind::parse(&config.train.env)?,
    };
    Ok(move |seed: u64| EnvSelected::build(kind, seed))
}

/// One concrete CONTINUOUS env factory, so the continuous trainers monomorphise
/// over a single [`crate::env::ContinuousEnv`] type. Errors if `train.env` is not a continuous
/// env (e.g. a discrete algo pointed at a continuous env, or vice versa).
pub(crate) fn continuous_make_env(
    config: &RunConfig,
) -> crate::Result<impl Fn(u64) -> crate::Result<ContinuousEnvSelected> + use<>> {
    let kind = ContinuousEnvKind::parse(&config.train.env)?;
    Ok(move |seed: u64| ContinuousEnvSelected::build(kind, seed))
}

/// The concrete pre-seeded DISCRETE gymnasium envs a `Lanes` set is built from.
///
/// This is the vector counterpart of `EnvSelected`: `EnvSelected` gives the generic trainers one
/// monomorphic *scalar* env type, while this hands `Lanes::gym_discrete` a homogeneous `Vec` of one
/// concrete gymnasium env type — which is what `SyncVectorEnv` requires (its workers share one
/// action/observation space type). The oniro wrapper shell (`toolkit::env`) is deliberately absent:
/// on this path the vector env, not the wrapper, does the stepping.
#[non_exhaustive]
pub enum DiscreteGymEnvs {
    /// Gymnasium CartPole lanes.
    CartPole(Vec<CartPoleEnv>),
    /// Gymnasium MountainCar lanes.
    MountainCar(Vec<MountainCarEnv>),
    /// Gymnasium Acrobot lanes.
    Acrobot(Vec<AcrobotEnv>),
    /// Gymnasium Taxi lanes.
    Taxi(Vec<TaxiEnv>),
    #[cfg(feature = "gymnasium_rapier")]
    /// Rapier-backed gymnasium Lander lanes.
    Lander(Vec<LanderEnv>),
}

// Manual: the wrapped gymnasium envs do not implement `Debug`.
impl Debug for DiscreteGymEnvs {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let (env, lanes) = match self {
            Self::CartPole(envs) => ("CartPole", envs.len()),
            Self::MountainCar(envs) => ("MountainCar", envs.len()),
            Self::Acrobot(envs) => ("Acrobot", envs.len()),
            Self::Taxi(envs) => ("Taxi", envs.len()),
            #[cfg(feature = "gymnasium_rapier")]
            Self::Lander(envs) => ("Lander", envs.len()),
        };
        f.debug_struct("DiscreteGymEnvs")
            .field("env", &env)
            .field("lanes", &lanes)
            .finish_non_exhaustive()
    }
}

/// The continuous counterpart of [`DiscreteGymEnvs`].
#[non_exhaustive]
pub enum ContinuousGymEnvs {
    /// Gymnasium Pendulum lanes.
    Pendulum(Vec<PendulumEnv>),
    /// Gymnasium continuous MountainCar lanes.
    MountainCarContinuous(Vec<MountainCarContinuousEnv>),
    /// Gymnasium PointMass lanes.
    PointMass(Vec<PointMassEnv>),
    #[cfg(feature = "gymnasium_rapier")]
    /// Rapier-backed gymnasium Pusher lanes.
    Pusher(Vec<PusherEnv>),
}

// Manual: the wrapped gymnasium envs do not implement `Debug`.
impl Debug for ContinuousGymEnvs {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let (env, lanes) = match self {
            Self::Pendulum(envs) => ("Pendulum", envs.len()),
            Self::MountainCarContinuous(envs) => ("MountainCarContinuous", envs.len()),
            Self::PointMass(envs) => ("PointMass", envs.len()),
            #[cfg(feature = "gymnasium_rapier")]
            Self::Pusher(envs) => ("Pusher", envs.len()),
        };
        f.debug_struct("ContinuousGymEnvs")
            .field("env", &env)
            .field("lanes", &lanes)
            .finish_non_exhaustive()
    }
}

/// Build `seeds.len()` gymnasium envs of one concrete type, each seeded exactly as the
/// [`crate::toolkit::env`] wrapper seeds its inner env (`XxxConfig::default().with_seed(seed)`) —
/// the seed derivation stays the collector's, and this is the same inner construction, minus the
/// wrapper shell.
fn gym_envs<E, C>(seeds: &[u64], config: impl Fn(u64) -> C) -> crate::Result<Vec<E>>
where
    E: gymnasium::Env<Config = C>,
{
    seeds
        .iter()
        .map(|seed| E::new(config(*seed)).map_err(toolkit::env_error))
        .collect()
}

/// One DISCRETE lane set for the CLI path.
///
/// `[train] env` (or `[train] pixel`) picks the backend, `seeds` carries the family's frozen
/// per-lane seed derivation, `norm` the (registry-validated) normalization layers. Pixel
/// observations route to the native backend — `PixelCartPole` is an oniro composite, not a
/// gymnasium `Env` — where normalization is unavailable by construction.
///
/// # Errors
///
/// Returns an error if `[train] env` names no known discrete environment, if the pixel size is
/// out of range, if an environment fails to construct, if normalization is requested for a
/// native (pixel or Flappy) backend, or if the lane backend cannot be built.
pub fn discrete_lanes(
    config: &RunConfig,
    seeds: &[u64],
    norm: Option<NormLayers>,
) -> crate::Result<Lanes<Discrete>> {
    if let Some(side) = config.train.pixel {
        let envs = seeds
            .iter()
            .map(|seed| PixelCartPole::with_size(*seed, side, side))
            .collect::<crate::Result<Vec<_>>>()?;
        return Lanes::native(envs, norm);
    }
    let envs = match EnvKind::parse(&config.train.env)? {
        EnvKind::Flappy => {
            let envs = seeds
                .iter()
                .map(|seed| Flappy::try_new(*seed))
                .collect::<crate::Result<Vec<_>>>()?;
            return Lanes::native(envs, norm);
        }
        EnvKind::CartPole => DiscreteGymEnvs::CartPole(gym_envs(seeds, |seed| {
            CartPoleConfig::default().with_seed(seed)
        })?),
        EnvKind::MountainCar => DiscreteGymEnvs::MountainCar(gym_envs(seeds, |seed| {
            MountainCarConfig::default().with_seed(seed)
        })?),
        EnvKind::Acrobot => DiscreteGymEnvs::Acrobot(gym_envs(seeds, |seed| {
            AcrobotConfig::default().with_seed(seed)
        })?),
        EnvKind::Taxi => DiscreteGymEnvs::Taxi(gym_envs(seeds, |seed| {
            TaxiConfig::default().with_seed(seed)
        })?),
        #[cfg(feature = "gymnasium_rapier")]
        EnvKind::Lander => DiscreteGymEnvs::Lander(gym_envs(seeds, |seed| {
            LanderConfig::default().with_seed(seed)
        })?),
        // `EnvKind::parse` never yields the pixel variant (only `[train] pixel` does), and that
        // case returned above.
        EnvKind::PixelCartPole(_) => {
            return Err(OniroError::InvalidConfig(
                "pixel observations are selected by `[train] pixel`, not by `[train] env`"
                    .to_string(),
            ));
        }
    };
    Lanes::gym_discrete(envs, norm)
}

/// The continuous counterpart of [`discrete_lanes`] (no pixel path: no continuous env renders).
///
/// # Errors
///
/// Returns an error if `[train] env` names no known continuous environment, or if an
/// environment or the gymnasium lane backend fails to construct.
pub fn continuous_lanes(
    config: &RunConfig,
    seeds: &[u64],
    norm: Option<NormLayers>,
) -> crate::Result<Lanes<Continuous>> {
    let envs = match ContinuousEnvKind::parse(&config.train.env)? {
        ContinuousEnvKind::Pendulum => ContinuousGymEnvs::Pendulum(gym_envs(seeds, |seed| {
            PendulumConfig::default().with_seed(seed)
        })?),
        ContinuousEnvKind::MountainCarContinuous => {
            ContinuousGymEnvs::MountainCarContinuous(gym_envs(seeds, |seed| {
                MountainCarContinuousConfig::default().with_seed(seed)
            })?)
        }
        ContinuousEnvKind::PointMass => ContinuousGymEnvs::PointMass(gym_envs(seeds, |seed| {
            PointMassConfig::default().with_seed(seed)
        })?),
        #[cfg(feature = "gymnasium_rapier")]
        ContinuousEnvKind::Pusher => ContinuousGymEnvs::Pusher(gym_envs(seeds, |seed| {
            PusherConfig::default().with_seed(seed)
        })?),
    };
    Lanes::gym_continuous(envs, norm)
}

/// The normalization layers this run's `[train]` section asks for, or `None` when both flags are
/// off — which is the byte-unchanged bare-vector path (`NormLayers::any`), not a no-op wrapper
/// nesting. The reward discount is `[train] gamma` verbatim (the statistic is shaped by the
/// discount the trainer optimises against, so there is no second knob to disagree with it).
///
/// The registry has already refused every combination this crate cannot honour by the time a
/// trainer calls this (see `registry::check_combination`), so it does not re-validate.
#[must_use]
pub(crate) fn norm_layers(config: &RunConfig) -> Option<NormLayers> {
    let layers = NormLayers {
        obs: config.train.normalize_obs,
        reward: config.train.normalize_reward,
        epsilon: config.train.normalize_epsilon,
        reward_gamma: f64::from(config.train.gamma),
    };
    layers.any().then_some(layers)
}

/// Refuses `[train] normalize_obs` / `normalize_reward` for a CPU browser stepper. The registry
/// admits normalization for the families whose native collection runs on the gymnasium vector
/// backend, but every browser stepper collects from native env lanes, which hold no normalization
/// statistics: building it anyway would train on raw observations and rewards with the flags set.
pub(crate) fn refuse_browser_normalization(config: &RunConfig, algo: &str) -> crate::Result<()> {
    if norm_layers(config).is_some() {
        return Err(OniroError::InvalidConfig(format!(
            "algorithm \"{algo}\" cannot normalize observations or rewards in the browser: its \
             stepper collects from native env lanes, which carry no normalization statistics; \
             set `[train] normalize_obs` and `normalize_reward` to false"
        )));
    }
    Ok(())
}

/// The CLI path's DISCRETE lane construction, as the closure half of a
/// [`crate::toolkit::lanes::LaneSource`]: the run's env + normalization knobs, applied to whatever
/// per-lane seeds the family's frozen derivation produces.
pub(crate) fn discrete_lane_builder(
    config: &RunConfig,
) -> impl Fn(&[u64]) -> crate::Result<Lanes<Discrete>> + '_ {
    let norm = norm_layers(config);
    move |seeds: &[u64]| discrete_lanes(config, seeds, norm)
}

/// The continuous counterpart of [`discrete_lane_builder`].
pub(crate) fn continuous_lane_builder(
    config: &RunConfig,
) -> impl Fn(&[u64]) -> crate::Result<Lanes<Continuous>> + '_ {
    let norm = norm_layers(config);
    move |seeds: &[u64]| continuous_lanes(config, seeds, norm)
}

/// Run a CPU trainer against the CLI path's DISCRETE [`LaneSource`]: the run's
/// [`discrete_lane_builder`] and `[train] normalize_epsilon`.
#[must_use]
pub(crate) fn with_discrete_lanes<T>(
    config: &RunConfig,
    train: impl FnOnce(&LaneSource<'_, Discrete>) -> T,
) -> T {
    let builder = discrete_lane_builder(config);
    train(&LaneSource {
        builder: &builder,
        epsilon: config.train.normalize_epsilon,
    })
}

/// The continuous counterpart of [`with_discrete_lanes`].
#[must_use]
pub(crate) fn with_continuous_lanes<T>(
    config: &RunConfig,
    train: impl FnOnce(&LaneSource<'_, Continuous>) -> T,
) -> T {
    let builder = continuous_lane_builder(config);
    train(&LaneSource {
        builder: &builder,
        epsilon: config.train.normalize_epsilon,
    })
}

/// The FROZEN observation statistics an `Algo::eval` must apply, or `None` when this run does not
/// normalize observations (`[train] normalize_reward` alone needs nothing at eval — eval
/// returns stay in raw env units).
///
/// For a run that DOES normalize observations the load is unconditional: a missing or corrupt
/// `norm_state.json` is an error, because evaluating such a checkpoint on raw observations reports
/// the policy as broken rather than reporting that the artefact is.
fn eval_obs_stats(
    config: &RunConfig,
    ckpt_dir: &Path,
) -> crate::Result<Option<gymnasium::NormalizeObservationState>> {
    if !config.train.normalize_obs {
        return Ok(None);
    }
    let state = checkpoint::load_norm_state(ckpt_dir)?;
    state
        .obs
        .ok_or_else(|| {
            OniroError::InvalidConfig(
                "this run normalizes observations (`[train] normalize_obs`) but its \
             norm_state.json carries no observation statistics"
                    .to_string(),
            )
        })
        .map(Some)
}

/// The DISCRETE eval env factory for a checkpoint: the family's own factory, wrapped in the frozen
/// observation transform. Wrapping is UNCONDITIONAL — `EvalNormalizedEnv` with no statistics is
/// the identity — so an eval path has one shape whether or not the run normalized.
pub(crate) fn discrete_eval_env<'a>(
    config: &'a RunConfig,
    ckpt_dir: &Path,
) -> crate::Result<impl Fn(u64) -> crate::Result<EvalNormalizedEnv<EnvSelected>> + 'a + use<'a>> {
    let stats = eval_obs_stats(config, ckpt_dir)?;
    let make_env = discrete_make_env(config)?;
    Ok(move |seed: u64| {
        let env = make_env(seed)?;
        let obs_dim = DiscreteEnv::obs_dim(&env);
        EvalNormalizedEnv::try_new(env, stats.as_ref(), config.train.normalize_epsilon, obs_dim)
    })
}

/// The continuous counterpart of [`discrete_eval_env`].
pub(crate) fn continuous_eval_env<'a>(
    config: &'a RunConfig,
    ckpt_dir: &Path,
) -> crate::Result<
    impl Fn(u64) -> crate::Result<EvalNormalizedEnv<ContinuousEnvSelected>> + 'a + use<'a>,
> {
    let stats = eval_obs_stats(config, ckpt_dir)?;
    let make_env = continuous_make_env(config)?;
    Ok(move |seed: u64| {
        let env = make_env(seed)?;
        let obs_dim = ContinuousEnv::obs_dim(&env);
        EvalNormalizedEnv::try_new(env, stats.as_ref(), config.train.normalize_epsilon, obs_dim)
    })
}

#[derive(Clone, Copy)]
pub(crate) enum EnvKind {
    CartPole,
    MountainCar,
    Acrobot,
    Taxi,
    Flappy,
    #[cfg(feature = "gymnasium_rapier")]
    Lander,
    /// Pixel-rendered CartPole with `side x side` 2-channel stacked frames.
    PixelCartPole(usize),
}

impl EnvKind {
    fn parse(name: &str) -> crate::Result<Self> {
        match name {
            "cartpole" => Ok(Self::CartPole),
            "mountaincar" => Ok(Self::MountainCar),
            "acrobot" => Ok(Self::Acrobot),
            "taxi" => Ok(Self::Taxi),
            "flappy" => Ok(Self::Flappy),
            #[cfg(feature = "gymnasium_rapier")]
            "lander" => Ok(Self::Lander),
            other => Err(OniroError::InvalidConfig(format!(
                "unknown train.env {other:?} (expected \"cartpole\", \"mountaincar\", \"acrobot\", \"taxi\", \"flappy\", and optional \"lander\")"
            ))),
        }
    }
}

/// Enum over the supported envs so a single concrete `make_env` closure can build
/// either, letting the generic trainers monomorphise over one `DiscreteEnv` type.
pub(crate) enum EnvSelected {
    CartPole(CartPole),
    MountainCar(MountainCar),
    Acrobot(Acrobot),
    Taxi(Taxi),
    Flappy(Flappy),
    #[cfg(feature = "gymnasium_rapier")]
    Lander(Box<Lander>),
    PixelCartPole(PixelCartPole),
}

impl EnvSelected {
    fn build(kind: EnvKind, seed: u64) -> crate::Result<Self> {
        match kind {
            EnvKind::CartPole => CartPole::try_new(seed).map(Self::CartPole),
            EnvKind::MountainCar => MountainCar::try_new(seed).map(Self::MountainCar),
            EnvKind::Acrobot => Acrobot::try_new(seed).map(Self::Acrobot),
            EnvKind::Taxi => Taxi::try_new(seed).map(Self::Taxi),
            EnvKind::Flappy => Flappy::try_new(seed).map(Self::Flappy),
            #[cfg(feature = "gymnasium_rapier")]
            EnvKind::Lander => Lander::try_new(seed).map(Box::new).map(Self::Lander),
            EnvKind::PixelCartPole(side) => {
                PixelCartPole::with_size(seed, side, side).map(Self::PixelCartPole)
            }
        }
    }
}

/// Forward one [`DiscreteEnv`] call to the concrete env an [`EnvSelected`] holds.
macro_rules! each_discrete {
    ($selected:ident, $env:ident => $call:expr) => {
        match $selected {
            EnvSelected::CartPole($env) => $call,
            EnvSelected::MountainCar($env) => $call,
            EnvSelected::Acrobot($env) => $call,
            EnvSelected::Taxi($env) => $call,
            EnvSelected::Flappy($env) => $call,
            #[cfg(feature = "gymnasium_rapier")]
            EnvSelected::Lander($env) => $call,
            EnvSelected::PixelCartPole($env) => $call,
        }
    };
}

impl DiscreteEnv for EnvSelected {
    fn obs_dim(&self) -> usize {
        each_discrete!(self, e => e.obs_dim())
    }
    fn n_actions(&self) -> usize {
        each_discrete!(self, e => e.n_actions())
    }
    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        each_discrete!(self, e => e.reset())
    }
    fn step(&mut self, action: usize) -> crate::Result<EnvStep> {
        each_discrete!(self, e => e.step(action))
    }
    fn reward_bound(&self) -> f32 {
        each_discrete!(self, e => e.reward_bound())
    }
}

#[derive(Clone, Copy)]
pub(crate) enum ContinuousEnvKind {
    Pendulum,
    MountainCarContinuous,
    PointMass,
    #[cfg(feature = "gymnasium_rapier")]
    Pusher,
}

impl ContinuousEnvKind {
    fn parse(name: &str) -> crate::Result<Self> {
        match name {
            "pendulum" => Ok(Self::Pendulum),
            "mountaincarcontinuous" => Ok(Self::MountainCarContinuous),
            "pointmass" => Ok(Self::PointMass),
            #[cfg(feature = "gymnasium_rapier")]
            "pusher" => Ok(Self::Pusher),
            other => Err(OniroError::InvalidConfig(format!(
                "unknown continuous train.env {other:?} (expected \"pendulum\", \
                 \"mountaincarcontinuous\", \"pointmass\", and optional \"pusher\")"
            ))),
        }
    }
}

/// Enum over the supported CONTINUOUS envs so a single concrete `make_env` closure
/// can build one, letting the continuous trainers monomorphise over one
/// [`crate::env::ContinuousEnv`] type (mirroring `EnvSelected` on the discrete side).
pub(crate) enum ContinuousEnvSelected {
    Pendulum(Pendulum),
    MountainCarContinuous(MountainCarContinuous),
    PointMass(PointMass),
    #[cfg(feature = "gymnasium_rapier")]
    Pusher(Box<Pusher>),
}

impl ContinuousEnvSelected {
    fn build(kind: ContinuousEnvKind, seed: u64) -> crate::Result<Self> {
        match kind {
            ContinuousEnvKind::Pendulum => Pendulum::try_new(seed).map(Self::Pendulum),
            ContinuousEnvKind::MountainCarContinuous => {
                MountainCarContinuous::try_new(seed).map(Self::MountainCarContinuous)
            }
            ContinuousEnvKind::PointMass => PointMass::try_new(seed).map(Self::PointMass),
            #[cfg(feature = "gymnasium_rapier")]
            ContinuousEnvKind::Pusher => Pusher::try_new(seed).map(Box::new).map(Self::Pusher),
        }
    }
}

/// Forward one [`ContinuousEnv`] call to the concrete env a [`ContinuousEnvSelected`] holds.
macro_rules! each_continuous {
    ($selected:ident, $env:ident => $call:expr) => {
        match $selected {
            ContinuousEnvSelected::Pendulum($env) => $call,
            ContinuousEnvSelected::MountainCarContinuous($env) => $call,
            ContinuousEnvSelected::PointMass($env) => $call,
            #[cfg(feature = "gymnasium_rapier")]
            ContinuousEnvSelected::Pusher($env) => $call,
        }
    };
}

impl ContinuousEnv for ContinuousEnvSelected {
    fn obs_dim(&self) -> usize {
        each_continuous!(self, e => e.obs_dim())
    }
    fn act_dim(&self) -> usize {
        each_continuous!(self, e => e.act_dim())
    }
    fn action_low(&self) -> Vec<f32> {
        each_continuous!(self, e => e.action_low())
    }
    fn action_high(&self) -> Vec<f32> {
        each_continuous!(self, e => e.action_high())
    }
    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        each_continuous!(self, e => e.reset())
    }
    fn step(&mut self, action: &[f32]) -> crate::Result<EnvStep> {
        each_continuous!(self, e => e.step(action))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::toolkit::lanes::SweepRow;

    /// The seed derivation is the collector's, and `discrete_lanes` / `continuous_lanes` build the
    /// vector env's workers directly from the gymnasium config rather than through the
    /// `toolkit::env` wrapper shell that [`discrete_make_env`] uses. This pins that detour to be
    /// invisible: lane `i` of a lane set built from `seeds` is the SAME env, step for step, as the
    /// scalar env the family's own factory builds at `seeds[i]` — the property every restacked
    /// collector's byte parity rests on (a per-lane seed silently offset by one would keep every
    /// determinism test green while changing every return value).
    ///
    /// `action_for` picks the NEXT action from a lane's own most recent observation, reactively
    /// per lane, rather than a fixed script: at this raw layer `truncated` is always `false` (the
    /// per-family step cap is a collector-side concept — see `toolkit::lanes` — never applied
    /// here), and none of `cartpole`/`mountaincar`/`acrobot` reaches `terminated` from a *constant*
    /// action except cartpole (empirically confirmed: a constant push topples it in <10 steps;
    /// mountaincar and acrobot never terminate from a constant action even after 2000 steps —
    /// both are genuinely hard-exploration tasks that need a momentum-pumping controller). A
    /// reactive bang-bang (push in the direction of the lane's own velocity/angular-velocity sign)
    /// reliably terminates both within ~130 steps across the seeds this file uses.
    fn assert_lane_matches_factory_discrete(
        config: &RunConfig,
        seeds: &[u64],
        steps: usize,
        action_for: impl Fn(&[f32]) -> usize,
        require_boundary: bool,
    ) {
        let mut lanes = discrete_lanes(config, seeds, None).expect("discrete_lanes succeeds");
        let factory = discrete_make_env(config).expect("discrete_make_env succeeds");
        let mut scalars: Vec<EnvSelected> = seeds
            .iter()
            .map(|seed| factory(*seed).expect("factory succeeds"))
            .collect();

        let lane_reset = lanes.reset_all().expect("reset_all succeeds");
        for (lane, env) in scalars.iter_mut().enumerate() {
            assert_eq!(
                lane_reset[lane],
                DiscreteEnv::reset(env).expect("DiscreteEnv::reset succeeds"),
                "lane {lane} reset observation must equal the factory env's at seed {}",
                seeds[lane]
            );
        }
        let mut lane_obs = lane_reset;
        // Set once the `terminated || truncated` branch below actually fires — the assertion at
        // the bottom of this function is what pins the autoreset-comparison code to being
        // exercised at all, rather than silently skipped over a too-short action stream.
        let mut saw_boundary = false;
        for step in 0..steps {
            let per_lane: Vec<usize> = lane_obs.iter().map(|obs| action_for(obs)).collect();
            let rows = lanes.step_all(&per_lane).expect("step_all succeeds");
            for (lane, row) in rows.iter().enumerate() {
                let SweepRow {
                    step_observation,
                    reward,
                    terminated,
                    truncated,
                    ..
                } = row;
                let scalar = DiscreteEnv::step(&mut scalars[lane], per_lane[lane])
                    .expect("DiscreteEnv::step succeeds");
                assert_eq!(
                    (step_observation, *reward, *terminated, *truncated),
                    (
                        &scalar.observation,
                        scalar.reward,
                        scalar.terminated,
                        scalar.truncated
                    ),
                    "lane {lane} diverged from the factory env at step {step}"
                );
                lane_obs[lane] = if scalar.terminated || scalar.truncated {
                    saw_boundary = true;
                    // Keep the scalar twin on the lane's `SameStep` autoreset schedule.
                    let reset_obs = DiscreteEnv::reset(&mut scalars[lane])
                        .expect("DiscreteEnv::reset succeeds");
                    assert_eq!(
                        row.next_observation, reset_obs,
                        "lane {lane}'s autoreset observation must equal the factory env's reset"
                    );
                    reset_obs
                } else {
                    row.next_observation.clone()
                };
            }
        }
        if require_boundary {
            assert!(
                saw_boundary,
                "the terminated||truncated autoreset-comparison branch must fire at least once \
                 over {steps} steps — widen the driving action if it did not"
            );
        }
    }

    #[must_use]
    fn config_for(env: &str) -> RunConfig {
        let mut config = RunConfig::default();
        config.train.env = env.to_string();
        config
    }

    /// Push in the direction of the sign of `obs[axis]` (a velocity / angular-velocity
    /// component) — the classic bang-bang momentum pump that solves mountaincar/acrobot-style
    /// underactuated swing-ups, which a *constant* action structurally cannot (confirmed by
    /// direct probing: >2000 steps of constant action never terminates either env).
    fn bang_bang(axis: usize) -> impl Fn(&[f32]) -> usize {
        move |obs: &[f32]| if obs[axis] >= 0.0 { 2 } else { 0 }
    }

    #[test]
    fn discrete_lanes_match_the_factory_env_per_seed() {
        // Three lanes at plain seeds, plus an out-of-order pair so a lane/seed transposition
        // cannot pass by symmetry (no per-lane derivation is applied here — this only proves
        // `discrete_lanes` resets/steps lane `i` identically to the factory env built directly
        // at `seeds[i]`). `steps` is generously above the empirically observed
        // steps-to-termination for every seed used here, so the terminated||truncated
        // autoreset-comparison branch is exercised reliably rather than by luck.
        assert_lane_matches_factory_discrete(&config_for("cartpole"), &[1, 2, 3], 40, |_| 1, true);
        assert_lane_matches_factory_discrete(&config_for("cartpole"), &[9, 4], 40, |_| 1, true);
        // obs = [position, velocity]; pump on velocity sign.
        assert_lane_matches_factory_discrete(
            &config_for("mountaincar"),
            &[1, 2, 3],
            200,
            bang_bang(1),
            true,
        );
        assert_lane_matches_factory_discrete(
            &config_for("mountaincar"),
            &[9, 4],
            200,
            bang_bang(1),
            true,
        );
        // obs = [cos t1, sin t1, cos t2, sin t2, w1, w2]; pump on the second joint's angular
        // velocity sign.
        assert_lane_matches_factory_discrete(
            &config_for("acrobot"),
            &[1, 2, 3],
            150,
            bang_bang(5),
            true,
        );
        assert_lane_matches_factory_discrete(
            &config_for("acrobot"),
            &[9, 4],
            150,
            bang_bang(5),
            true,
        );
    }

    #[test]
    #[expect(
        clippy::cast_sign_loss,
        reason = "Taxi observations encode nonnegative discrete row and column ids as exact f32 integers."
    )]
    fn new_discrete_lanes_match_scalar_factories_and_preserve_spaces() {
        for seeds in [&[1u64, 2, 3][..], &[9u64, 4][..]] {
            assert_lane_matches_factory_discrete(
                &config_for("taxi"),
                seeds,
                12,
                |obs| (obs[0] as usize + obs[1] as usize) % 6,
                false,
            );
            let config = config_for("taxi");
            let make = discrete_make_env(&config).expect("discrete_make_env succeeds");
            let env = make(seeds[0]).expect("make succeeds");
            assert_eq!((env.obs_dim(), env.n_actions()), (4, 6));
        }

        #[cfg(feature = "gymnasium_rapier")]
        for seeds in [&[1u64, 2][..], &[9u64, 4][..]] {
            assert_lane_matches_factory_discrete(
                &config_for("lander"),
                seeds,
                8,
                |obs| if obs[4] >= 0.0 { 2 } else { 0 },
                false,
            );
            let config = config_for("lander");
            let make = discrete_make_env(&config).expect("discrete_make_env succeeds");
            let env = make(seeds[0]).expect("make succeeds");
            assert_eq!((env.obs_dim(), env.n_actions()), (9, 4));
        }
    }

    #[test]
    fn flappy_scalar_uses_shared_features_and_preserves_native_step_results() {
        use gymnasium::Env;
        use gymnasium::envs::{FlappyConfig, FlappyEnv, FlappyFeaturesV1};

        let seed = 41;
        let mut selected = discrete_make_env(&config_for("flappy"))
            .expect("discrete_make_env succeeds")(seed)
        .expect("the expression succeeds");
        assert_eq!(
            (
                DiscreteEnv::obs_dim(&selected),
                DiscreteEnv::n_actions(&selected)
            ),
            (6, 2)
        );
        let mut native = FlappyEnv::new(FlappyConfig::default().with_seed(seed))
            .expect("FlappyEnv::new succeeds");
        let mut features = FlappyFeaturesV1::new();
        let reset = native.reset().expect("reset succeeds");
        let expected = features
            .reset(
                reset
                    .observation
                    .as_slice_memory_order()
                    .expect("as_slice_memory_order succeeds"),
            )
            .expect("reset succeeds")
            .to_vec();
        assert_eq!(
            DiscreteEnv::reset(&mut selected).expect("DiscreteEnv::reset succeeds"),
            expected
        );

        DiscreteEnv::step(&mut selected, 2).expect_err("DiscreteEnv::step is refused");
        for action in [1, 0, 0, 1, 0, 1, 1, 0] {
            let raw = native
                .step(FlappyEnv::action(action).expect("FlappyEnv::action succeeds"))
                .expect("step succeeds");
            let expected = features
                .observe(
                    raw.observation
                        .as_slice_memory_order()
                        .expect("as_slice_memory_order succeeds"),
                )
                .expect("observe succeeds")
                .to_vec();
            let actual =
                DiscreteEnv::step(&mut selected, action).expect("DiscreteEnv::step succeeds");
            assert_eq!(
                (
                    actual.observation,
                    actual.reward,
                    actual.terminated,
                    actual.truncated,
                ),
                (expected, raw.reward, raw.terminated, raw.truncated),
            );
            if raw.terminated || raw.truncated {
                break;
            }
        }
    }

    #[test]
    fn flappy_native_lanes_keep_independent_feature_histories() {
        use gymnasium::Env;
        use gymnasium::envs::{FlappyConfig, FlappyEnv, FlappyFeaturesV1};

        let config = config_for("flappy");
        let seeds = [41, 7];
        let mut lanes = discrete_lanes(&config, &seeds, None).expect("discrete_lanes succeeds");
        assert_eq!(lanes.obs_dim(), 6);
        let mut natives: Vec<_> = seeds
            .iter()
            .map(|seed| {
                FlappyEnv::new(FlappyConfig::default().with_seed(*seed))
                    .expect("FlappyEnv::new succeeds")
            })
            .collect();
        let mut features = vec![FlappyFeaturesV1::new(); seeds.len()];
        let reset = lanes.reset_all().expect("reset_all succeeds");
        for lane in 0..seeds.len() {
            let raw = natives[lane].reset().expect("reset succeeds");
            let expected = features[lane]
                .reset(
                    raw.observation
                        .as_slice_memory_order()
                        .expect("as_slice_memory_order succeeds"),
                )
                .expect("reset succeeds")
                .to_vec();
            assert_eq!(reset[lane], expected, "lane {lane} reset parity");
        }
        let masked = lanes
            .reset_masked(&[true, false])
            .expect("reset_masked succeeds");
        let raw = natives[0].reset().expect("reset succeeds");
        let reset_features = features[0]
            .reset(
                raw.observation
                    .as_slice_memory_order()
                    .expect("as_slice_memory_order succeeds"),
            )
            .expect("reset succeeds")
            .to_vec();
        assert_eq!(
            masked[0].as_ref().expect("the value is present"),
            &reset_features
        );
        assert_eq!(masked[1], None);
        discrete_lanes(
            &config,
            &seeds,
            Some(NormLayers {
                obs: true,
                reward: false,
                epsilon: 1e-8,
                reward_gamma: 0.99,
            }),
        )
        .expect_err("discrete_lanes is refused");

        for sweep in 0..10 {
            let actions = [sweep % 2, (sweep + 1) % 2];
            let rows = lanes.step_all(&actions).expect("step_all succeeds");
            for lane in 0..seeds.len() {
                let raw = natives[lane]
                    .step(FlappyEnv::action(actions[lane]).expect("FlappyEnv::action succeeds"))
                    .expect("step succeeds");
                let expected = features[lane]
                    .observe(
                        raw.observation
                            .as_slice_memory_order()
                            .expect("as_slice_memory_order succeeds"),
                    )
                    .expect("observe succeeds")
                    .to_vec();
                assert_eq!(
                    (
                        &rows[lane].step_observation,
                        rows[lane].reward,
                        rows[lane].terminated,
                        rows[lane].truncated,
                    ),
                    (&expected, raw.reward, raw.terminated, raw.truncated,),
                    "lane {lane} diverged at sweep {sweep}"
                );
                if raw.terminated || raw.truncated {
                    let reset = natives[lane].reset().expect("reset succeeds");
                    let reset_features = features[lane]
                        .reset(
                            reset
                                .observation
                                .as_slice_memory_order()
                                .expect("as_slice_memory_order succeeds"),
                        )
                        .expect("reset succeeds")
                        .to_vec();
                    assert_eq!(rows[lane].next_observation, reset_features);
                }
            }
        }
    }

    #[test]
    fn continuous_lanes_match_the_factory_env_per_seed() {
        // Pendulum never terminates by design (see its docstring: "200-step truncation is the
        // driver's job") and truncation is a collector-side concept never applied at this raw
        // layer, so its own iteration below cannot exercise the terminated||truncated branch —
        // it is still parity-checked step-for-step, just not relied on for the boundary pin.
        // mountaincarcontinuous CAN terminate, but (like mountaincar) never does from a constant
        // action; a reactive bang-bang on its own velocity sign reliably reaches the goal within
        // ~110 steps. pointmass (like pendulum) never terminates on its own, so its iteration
        // contributes step-for-step parity — over a genuinely 2-DIM action, the first in this
        // suite — but not the boundary pin. `saw_boundary` is tracked across the WHOLE test
        // (all envs, both seed sets) and asserted once at the end, since only
        // mountaincarcontinuous can ever set it.
        type ActionFor = fn(&[f32]) -> Vec<f32>;
        let mut saw_boundary = false;
        let scenarios: [(&str, ActionFor, usize); 3] = [
            ("pendulum", |_: &[f32]| vec![2.0_f32], 50),
            (
                "mountaincarcontinuous",
                |obs: &[f32]| vec![if obs[1] >= 0.0 { 1.0 } else { -1.0 }],
                150,
            ),
            // obs = [x, y, vx, vy]; thrust toward the origin on both axes, exercising both
            // per-dimension bounds (dim 0 in ±1, dim 1 in ±2).
            (
                "pointmass",
                |obs: &[f32]| {
                    vec![
                        if obs[0] >= 0.0 { -1.0 } else { 1.0 },
                        if obs[1] >= 0.0 { -2.0 } else { 2.0 },
                    ]
                },
                50,
            ),
        ];
        for (env, action_for, steps) in scenarios {
            for seeds in [vec![1u64, 2, 3], vec![9u64, 4]] {
                let config = config_for(env);
                let mut lanes =
                    continuous_lanes(&config, &seeds, None).expect("continuous_lanes succeeds");
                let factory = continuous_make_env(&config).expect("continuous_make_env succeeds");
                let mut scalars: Vec<ContinuousEnvSelected> = seeds
                    .iter()
                    .map(|seed| factory(*seed).expect("factory succeeds"))
                    .collect();

                let lane_reset = lanes.reset_all().expect("reset_all succeeds");
                for (lane, scalar) in scalars.iter_mut().enumerate() {
                    assert_eq!(
                        lane_reset[lane],
                        ContinuousEnv::reset(scalar).expect("ContinuousEnv::reset succeeds")
                    );
                }
                let mut lane_obs = lane_reset;
                for step in 0..steps {
                    let per_lane: Vec<Vec<f32>> =
                        lane_obs.iter().map(|obs| action_for(obs)).collect();
                    let rows = lanes.step_all(&per_lane).expect("step_all succeeds");
                    for (lane, row) in rows.iter().enumerate() {
                        let scalar = ContinuousEnv::step(&mut scalars[lane], &per_lane[lane])
                            .expect("ContinuousEnv::step succeeds");
                        assert_eq!(
                            (
                                &row.step_observation,
                                row.reward,
                                row.terminated,
                                row.truncated
                            ),
                            (
                                &scalar.observation,
                                scalar.reward,
                                scalar.terminated,
                                scalar.truncated
                            ),
                            "lane {lane} diverged from the factory env at step {step}"
                        );
                        lane_obs[lane] = if scalar.terminated || scalar.truncated {
                            saw_boundary = true;
                            let reset_obs = ContinuousEnv::reset(&mut scalars[lane])
                                .expect("ContinuousEnv::reset succeeds");
                            assert_eq!(row.next_observation, reset_obs);
                            reset_obs
                        } else {
                            row.next_observation.clone()
                        };
                    }
                }
            }
        }
        assert!(
            saw_boundary,
            "the terminated||truncated autoreset-comparison branch must fire at least once \
             across the continuous scenarios above"
        );
    }

    #[cfg(feature = "gymnasium_rapier")]
    #[test]
    fn pusher_lanes_match_scalar_factories_and_preserve_bounds() {
        for seeds in [&[1u64, 2, 3][..], &[9u64, 4][..]] {
            let config = config_for("pusher");
            let mut lanes =
                continuous_lanes(&config, seeds, None).expect("continuous_lanes succeeds");
            let factory = continuous_make_env(&config).expect("continuous_make_env succeeds");
            let mut scalars: Vec<ContinuousEnvSelected> = seeds
                .iter()
                .map(|seed| factory(*seed).expect("factory succeeds"))
                .collect();
            for scalar in &scalars {
                assert_eq!(
                    (
                        ContinuousEnv::obs_dim(scalar),
                        ContinuousEnv::act_dim(scalar),
                        ContinuousEnv::action_low(scalar),
                        ContinuousEnv::action_high(scalar),
                    ),
                    (10, 2, vec![-1.0, -1.0], vec![1.0, 1.0])
                );
            }

            let lane_reset = lanes.reset_all().expect("reset_all succeeds");
            for (lane, scalar) in scalars.iter_mut().enumerate() {
                assert_eq!(
                    lane_reset[lane],
                    ContinuousEnv::reset(scalar).expect("ContinuousEnv::reset succeeds"),
                    "seed {} reset differs",
                    seeds[lane]
                );
            }
            let mut lane_obs = lane_reset;
            for step in 0..6 {
                let actions: Vec<Vec<f32>> = lane_obs
                    .iter()
                    .map(|obs| {
                        vec![
                            if obs[2] >= 0.0 { 1.0 } else { -1.0 },
                            if obs[3] >= 0.0 { 1.0 } else { -1.0 },
                        ]
                    })
                    .collect();
                let rows = lanes.step_all(&actions).expect("step_all succeeds");
                for (lane, row) in rows.iter().enumerate() {
                    let scalar = ContinuousEnv::step(&mut scalars[lane], &actions[lane])
                        .expect("ContinuousEnv::step succeeds");
                    assert_eq!(
                        (
                            &row.step_observation,
                            row.reward,
                            row.terminated,
                            row.truncated
                        ),
                        (
                            &scalar.observation,
                            scalar.reward,
                            scalar.terminated,
                            scalar.truncated
                        ),
                        "seed {} diverged at step {step}",
                        seeds[lane]
                    );
                    lane_obs[lane] = if scalar.terminated || scalar.truncated {
                        let reset = ContinuousEnv::reset(&mut scalars[lane])
                            .expect("ContinuousEnv::reset succeeds");
                        assert_eq!(row.next_observation, reset);
                        reset
                    } else {
                        row.next_observation.clone()
                    };
                }
            }

            let mut env = factory(seeds[0]).expect("factory succeeds");
            assert!(
                ContinuousEnv::step(&mut env, &[0.0]).is_err(),
                "Pusher must reject malformed action dimensions"
            );
        }
    }

    /// The discrete Dreamer clips λ-returns using each environment's
    /// `reward_range`. The four unit-reward tasks use the `±1/(1-γ)` cap from the fixtures
    /// (bound exactly 1). Taxi declares `[-10, 20]` (+20 drop-off, -10 illegal action), giving it
    /// a bound of 20. Lander (±100 on touchdown or crash) declares no reward bound and is not clipped.
    #[test]
    fn registry_environments_report_their_declared_reward_bound() {
        let expected = [
            (EnvKind::CartPole, 1.0),
            (EnvKind::MountainCar, 1.0),
            (EnvKind::Acrobot, 1.0),
            (EnvKind::Flappy, 1.0),
            (EnvKind::PixelCartPole(8), 1.0),
            (EnvKind::Taxi, 20.0),
            #[cfg(feature = "gymnasium_rapier")]
            (EnvKind::Lander, f32::INFINITY),
        ];
        for (kind, bound) in expected {
            let env = EnvSelected::build(kind, 0).expect("EnvSelected::build succeeds");
            assert_eq!(env.reward_bound().to_bits(), f32::to_bits(bound));
        }
    }
}
