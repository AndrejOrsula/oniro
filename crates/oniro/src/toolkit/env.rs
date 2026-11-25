//! The trainer's view of an environment: thin vector-f32 adapter traits that
//! decouple the agents and driver from gymnasium's typed `Env` generics. Any
//! discrete-action env with a continuous f32 observation can be trained by
//! implementing [`crate::env::DiscreteEnv`] ([`CartPole`], [`MountainCar`], [`Acrobot`]);
//! continuous-action envs implement [`crate::env::ContinuousEnv`] ([`Pendulum`],
//! [`MountainCarContinuous`], [`PointMass`]).

use std::fmt;

use gymnasium::envs::{
    AcrobotConfig, AcrobotEnv, CartPoleConfig, CartPoleEnv, FlappyConfig, FlappyEnv,
    FlappyFeaturesV1, MountainCarConfig, MountainCarContinuousConfig, MountainCarContinuousEnv,
    MountainCarEnv, Observation, PendulumConfig, PendulumEnv, PointMassConfig, PointMassEnv,
    TaxiConfig, TaxiEnv,
};
#[cfg(feature = "gymnasium_rapier")]
use gymnasium::envs::{LanderConfig, LanderEnv, PusherConfig, PusherEnv};
use gymnasium::space::{BoxBounds, BoxSpace, DiscreteSpace};
use gymnasium::{
    Env, EnvConfig as GymEnvConfig, EnvSpec, GymnasiumError, GymnasiumResult, NormalizeObservation,
    NormalizeObservationState, ResetReturn, RewardRange, StepReturn, TensorLike, Wrapper,
};
use std::borrow::Cow;
use std::mem;

/// Map a gymnasium error into oniro's error type.
#[expect(
    clippy::needless_pass_by_value,
    reason = "a `map_err` adapter receives the error by value"
)]
#[must_use]
pub fn env_error(error: GymnasiumError) -> crate::OniroError {
    crate::OniroError::Component(format!("env: {error}"))
}

/// One environment step result with an observation flattened to an `f32` vector.
///
/// `observation` is the final, pre-reset observation, including on termination or truncation.
#[derive(Clone, Debug)]
pub struct EnvStep {
    /// Flattened observation produced by this transition, before any reset.
    pub observation: Vec<f32>,
    /// Reward paid for this transition.
    pub reward: f32,
    /// Whether the environment reached a terminal state.
    pub terminated: bool,
    /// Whether the episode ended because of a time or other external limit.
    pub truncated: bool,
}

/// A discrete-action environment with a continuous `f32` observation vector.
///
/// `obs_dim` / `n_actions` are the runtime shapes the nets and replay buffers are built from;
/// actions are `0..n_actions`.
pub trait DiscreteEnv {
    /// Number of values in each flattened observation.
    fn obs_dim(&self) -> usize;
    /// Number of discrete actions, numbered from zero.
    fn n_actions(&self) -> usize;
    /// Reset to a start state, returning the initial observation.
    ///
    /// # Errors
    ///
    /// Returns an error if the environment fails to reset or yields an unusable observation.
    fn reset(&mut self) -> crate::Result<Vec<f32>>;
    /// Apply a discrete action; returns the transition outcome.
    ///
    /// # Errors
    ///
    /// Returns an error if `action` is invalid for the environment, or if the environment fails
    /// to step or yields an unusable observation.
    fn step(&mut self, action: usize) -> crate::Result<EnvStep>;
    /// A bound on the magnitude of per-step rewards, or `f32::INFINITY` if none is declared.
    ///
    /// Only discrete Dreamer uses this bound. It clips imagined λ-returns to `±reward_bound / (1 - γ)`. The default is `1.0`, so override it when rewards can leave `[-1, 1]`. An unbounded
    /// environment should return `f32::INFINITY`.
    fn reward_bound(&self) -> f32 {
        1.0
    }
}

/// A continuous-action environment with a continuous `f32` observation vector.
///
/// Actions are `act_dim` f32 values; `action_low`/`action_high` give the per-dimension bounds a
/// policy squashes into and a planner clamps to. Envs mirror gymnasium's semantics and clip (not
/// reject) out-of-bounds actions.
pub trait ContinuousEnv {
    /// Number of values in each flattened observation.
    fn obs_dim(&self) -> usize;
    /// Number of values in each continuous action.
    fn act_dim(&self) -> usize;
    /// Lower bound for each action dimension.
    fn action_low(&self) -> Vec<f32>;
    /// Upper bound for each action dimension.
    fn action_high(&self) -> Vec<f32>;
    /// Reset to a start state, returning the initial observation.
    ///
    /// # Errors
    ///
    /// Returns an error if the environment fails to reset or yields an unusable observation.
    fn reset(&mut self) -> crate::Result<Vec<f32>>;
    /// Apply a continuous action (`act_dim` values); returns the transition
    /// outcome.
    ///
    /// # Errors
    ///
    /// Returns an error if `action` is invalid for the environment, or if the environment fails
    /// to step or yields an unusable observation.
    fn step(&mut self, action: &[f32]) -> crate::Result<EnvStep>;
}

/// Flatten a gymnasium observation into a contiguous f32 vector.
fn obs_vec(observation: &Observation) -> crate::Result<Vec<f32>> {
    observation
        .as_slice_memory_order()
        .map(<[f32]>::to_vec)
        .ok_or_else(|| crate::OniroError::Component("observation is not contiguous".to_string()))
}

/// Reset a gymnasium env and flatten its first observation.
fn reset_observation<E: Env<TensorLike = Observation>>(env: &mut E) -> crate::Result<Vec<f32>> {
    let reset = env.reset().map_err(env_error)?;
    obs_vec(&reset.observation)
}

/// Flattened element count of a box observation/action space — the runtime
/// vector length the nets and replay buffers are built from. Read from the
/// gymnasium env's declared space so oniro never re-hardcodes a shape.
#[must_use]
fn box_dim(space: &BoxSpace<f32>) -> usize {
    space.shape().iter().product()
}

/// One side of a box action space's per-dimension bounds, chosen by `side` from each
/// `(low, high)` pair — one entry per action dimension (identical bounds broadcast across
/// every dimension). The policy squashes into and the planner clamps to these, sourced
/// from the env.
#[must_use]
fn box_bound(space: &BoxSpace<f32>, side: fn((f32, f32)) -> f32) -> Vec<f32> {
    match space.bounds() {
        BoxBounds::Identical(bounds) => vec![side(*bounds); box_dim(space)],
        BoxBounds::Independent(pairs) => pairs.iter().copied().map(side).collect(),
    }
}

/// The per-step reward magnitude a gymnasium registration declares: the larger magnitude of the
/// ends of its `reward_range`, or `f32::INFINITY` when the range or either end is undeclared, or
/// when the registration metadata cannot be built at all.
#[must_use]
fn declared_reward_bound(spec: GymnasiumResult<EnvSpec>) -> f32 {
    match spec.ok().and_then(|spec| spec.reward_range()) {
        Some(RewardRange {
            min: Some(min),
            max: Some(max),
        }) => min.abs().max(max.abs()) as f32,
        _ => f32::INFINITY,
    }
}

/// Number of discrete actions (`0..n`) a discrete action space admits.
#[must_use]
const fn discrete_n(space: &DiscreteSpace) -> usize {
    space.end() - space.start()
}

/// CartPole (4-dim observation `[x, x_dot, theta, theta_dot]`, 2 actions, +1
/// reward per surviving step, terminates on a fall).
pub struct CartPole {
    inner: CartPoleEnv,
}

// Manual: the wrapped gymnasium env does not implement `Debug`.
impl fmt::Debug for CartPole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CartPole").finish_non_exhaustive()
    }
}

impl CartPole {
    /// Build the environment seeded with `seed`.
    ///
    /// # Errors
    ///
    /// Returns an error if the underlying gymnasium environment fails to construct.
    pub fn try_new(seed: u64) -> crate::Result<Self> {
        let inner =
            CartPoleEnv::new(CartPoleConfig::default().with_seed(seed)).map_err(env_error)?;
        Ok(Self { inner })
    }
}

impl DiscreteEnv for CartPole {
    fn obs_dim(&self) -> usize {
        box_dim(self.inner.observation_space())
    }
    fn n_actions(&self) -> usize {
        discrete_n(self.inner.action_space())
    }
    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        reset_observation(&mut self.inner)
    }
    fn step(&mut self, action: usize) -> crate::Result<EnvStep> {
        let step = self
            .inner
            .step(CartPoleEnv::action(action).map_err(env_error)?)
            .map_err(env_error)?;
        Ok(EnvStep {
            observation: obs_vec(&step.observation)?,
            reward: step.reward,
            terminated: step.terminated,
            truncated: step.truncated,
        })
    }
    fn reward_bound(&self) -> f32 {
        declared_reward_bound(CartPoleEnv::spec())
    }
}

/// MountainCar (2-dim observation `[position, velocity]`, 3 actions, -1 reward per step, terminates
/// on reaching the goal).
///
/// This hard-exploration task differs from CartPole in observation and action dimensions. It tests
/// generality, not learning performance.
pub struct MountainCar {
    inner: MountainCarEnv,
}

// Manual: the wrapped gymnasium env does not implement `Debug`.
impl fmt::Debug for MountainCar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MountainCar").finish_non_exhaustive()
    }
}

impl MountainCar {
    /// Build the environment seeded with `seed`.
    ///
    /// # Errors
    ///
    /// Returns an error if the underlying gymnasium environment fails to construct.
    pub fn try_new(seed: u64) -> crate::Result<Self> {
        let inner =
            MountainCarEnv::new(MountainCarConfig::default().with_seed(seed)).map_err(env_error)?;
        Ok(Self { inner })
    }
}

impl DiscreteEnv for MountainCar {
    fn obs_dim(&self) -> usize {
        box_dim(self.inner.observation_space())
    }
    fn n_actions(&self) -> usize {
        discrete_n(self.inner.action_space())
    }
    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        reset_observation(&mut self.inner)
    }
    fn step(&mut self, action: usize) -> crate::Result<EnvStep> {
        let step = self
            .inner
            .step(MountainCarEnv::action(action).map_err(env_error)?)
            .map_err(env_error)?;
        Ok(EnvStep {
            observation: obs_vec(&step.observation)?,
            reward: step.reward,
            terminated: step.terminated,
            truncated: step.truncated,
        })
    }
    fn reward_bound(&self) -> f32 {
        declared_reward_bound(MountainCarEnv::spec())
    }
}

/// Acrobot: a 6-dim observation `[cos θ1, sin θ1, cos θ2, sin θ2, ω1, ω2]` and 3 actions applying
/// torque `{-1, 0, +1}` to the actuated joint.
///
/// Each step rewards `-1`, and the episode terminates when the lower link swings above the target
/// height. Acrobot poses a harder credit-assignment and exploration problem than CartPole. It tests
/// whether a short-horizon planner can use learned values to reach the goal.
pub struct Acrobot {
    inner: AcrobotEnv,
}

// Manual: the wrapped gymnasium env does not implement `Debug`.
impl fmt::Debug for Acrobot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Acrobot").finish_non_exhaustive()
    }
}

impl Acrobot {
    /// Build the environment seeded with `seed`.
    ///
    /// # Errors
    ///
    /// Returns an error if the underlying gymnasium environment fails to construct.
    pub fn try_new(seed: u64) -> crate::Result<Self> {
        let inner = AcrobotEnv::new(AcrobotConfig::default().with_seed(seed)).map_err(env_error)?;
        Ok(Self { inner })
    }
}

impl DiscreteEnv for Acrobot {
    fn obs_dim(&self) -> usize {
        box_dim(self.inner.observation_space())
    }
    fn n_actions(&self) -> usize {
        discrete_n(self.inner.action_space())
    }
    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        reset_observation(&mut self.inner)
    }
    fn step(&mut self, action: usize) -> crate::Result<EnvStep> {
        let step = self
            .inner
            .step(AcrobotEnv::action(action).map_err(env_error)?)
            .map_err(env_error)?;
        Ok(EnvStep {
            observation: obs_vec(&step.observation)?,
            reward: step.reward,
            terminated: step.terminated,
            truncated: step.truncated,
        })
    }
    fn reward_bound(&self) -> f32 {
        declared_reward_bound(AcrobotEnv::spec())
    }
}

/// Taxi (4-dim observation, 6 actions). The native task exposes its compact state vector
/// directly; its own successful drop-off termination and reward are preserved.
pub struct Taxi {
    inner: TaxiEnv,
}

impl Taxi {
    /// Build the environment seeded with `seed`.
    ///
    /// # Errors
    ///
    /// Returns an error if the underlying gymnasium environment fails to construct.
    pub fn try_new(seed: u64) -> crate::Result<Self> {
        let inner = TaxiEnv::new(TaxiConfig::default().with_seed(seed)).map_err(env_error)?;
        Ok(Self { inner })
    }
}

impl DiscreteEnv for Taxi {
    fn obs_dim(&self) -> usize {
        box_dim(self.inner.observation_space())
    }
    fn n_actions(&self) -> usize {
        discrete_n(self.inner.action_space())
    }
    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        reset_observation(&mut self.inner)
    }
    fn step(&mut self, action: usize) -> crate::Result<EnvStep> {
        let step = self
            .inner
            .step(TaxiEnv::action(action).map_err(env_error)?)
            .map_err(env_error)?;
        Ok(EnvStep {
            observation: obs_vec(&step.observation)?,
            reward: step.reward,
            terminated: step.terminated,
            truncated: step.truncated,
        })
    }
    fn reward_bound(&self) -> f32 {
        declared_reward_bound(TaxiEnv::spec())
    }
}

/// Native pixel Flappy with the shared versioned six-feature temporal adapter.
pub struct Flappy {
    inner: FlappyEnv,
    features: FlappyFeaturesV1,
}

impl Flappy {
    /// Build the environment seeded with `seed`.
    ///
    /// # Errors
    ///
    /// Returns an error if the underlying gymnasium environment fails to construct.
    pub fn try_new(seed: u64) -> crate::Result<Self> {
        let inner = FlappyEnv::new(FlappyConfig::default().with_seed(seed)).map_err(env_error)?;
        Ok(Self {
            inner,
            features: FlappyFeaturesV1::new(),
        })
    }
}

impl DiscreteEnv for Flappy {
    fn obs_dim(&self) -> usize {
        6
    }
    fn n_actions(&self) -> usize {
        2
    }
    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        let reset = self.inner.reset().map_err(env_error)?;
        let pixels = obs_vec(&reset.observation)?;
        self.features
            .reset(&pixels)
            .map(|features| features.to_vec())
            .map_err(env_error)
    }
    fn step(&mut self, action: usize) -> crate::Result<EnvStep> {
        let step = self
            .inner
            .step(FlappyEnv::action(action).map_err(env_error)?)
            .map_err(env_error)?;
        let pixels = obs_vec(&step.observation)?;
        let observation = self.features.observe(&pixels).map_err(env_error)?.to_vec();
        Ok(EnvStep {
            observation,
            reward: step.reward,
            terminated: step.terminated,
            truncated: step.truncated,
        })
    }
    fn reward_bound(&self) -> f32 {
        declared_reward_bound(FlappyEnv::spec())
    }
}

/// Discrete Rapier Lander (9-dim observation, 4 actions).
#[cfg(feature = "gymnasium_rapier")]
pub struct Lander {
    inner: LanderEnv,
}

#[cfg(feature = "gymnasium_rapier")]
impl Lander {
    /// Build the environment seeded with `seed`.
    ///
    /// # Errors
    ///
    /// Returns an error if the underlying gymnasium environment fails to construct.
    pub fn try_new(seed: u64) -> crate::Result<Self> {
        let inner = LanderEnv::new(LanderConfig::default().with_seed(seed)).map_err(env_error)?;
        Ok(Self { inner })
    }
}

#[cfg(feature = "gymnasium_rapier")]
impl DiscreteEnv for Lander {
    fn obs_dim(&self) -> usize {
        box_dim(self.inner.observation_space())
    }
    fn n_actions(&self) -> usize {
        discrete_n(self.inner.action_space())
    }
    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        reset_observation(&mut self.inner)
    }
    fn step(&mut self, action: usize) -> crate::Result<EnvStep> {
        let step = self
            .inner
            .step(LanderEnv::action(action).map_err(env_error)?)
            .map_err(env_error)?;
        Ok(EnvStep {
            observation: obs_vec(&step.observation)?,
            reward: step.reward,
            terminated: step.terminated,
            truncated: step.truncated,
        })
    }
    fn reward_bound(&self) -> f32 {
        declared_reward_bound(LanderEnv::spec())
    }
}

/// Pendulum (3-dim observation `[cos θ, sin θ, θ̇]`, 1-dim torque action in `[-2, 2]`, dense
/// negative reward `-(θ² + 0.1·θ̇² + 0.001·u²)`, never terminates — 200-step truncation is the
/// driver's job).
///
/// The first continuous-action environment in this stack. Swinging up requires torque modulation
/// that a discrete action set cannot express, which the continuous TD-MPC2 planner and policy support.
pub struct Pendulum {
    inner: PendulumEnv,
}

// Manual: the wrapped gymnasium env does not implement `Debug`.
impl fmt::Debug for Pendulum {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Pendulum").finish_non_exhaustive()
    }
}

impl Pendulum {
    /// Build the environment seeded with `seed`.
    ///
    /// # Errors
    ///
    /// Returns an error if the underlying gymnasium environment fails to construct.
    pub fn try_new(seed: u64) -> crate::Result<Self> {
        let inner =
            PendulumEnv::new(PendulumConfig::default().with_seed(seed)).map_err(env_error)?;
        Ok(Self { inner })
    }
}

impl ContinuousEnv for Pendulum {
    fn obs_dim(&self) -> usize {
        box_dim(self.inner.observation_space())
    }
    fn act_dim(&self) -> usize {
        box_dim(self.inner.action_space())
    }
    fn action_low(&self) -> Vec<f32> {
        box_bound(self.inner.action_space(), |(low, _)| low)
    }
    fn action_high(&self) -> Vec<f32> {
        box_bound(self.inner.action_space(), |(_, high)| high)
    }
    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        reset_observation(&mut self.inner)
    }
    fn step(&mut self, action: &[f32]) -> crate::Result<EnvStep> {
        if action.len() != 1 {
            return Err(crate::OniroError::Component(format!(
                "Pendulum action must have 1 dimension, got {}",
                action.len()
            )));
        }
        let step = self
            .inner
            .step(PendulumEnv::action(action[0]).map_err(env_error)?)
            .map_err(env_error)?;
        Ok(EnvStep {
            observation: obs_vec(&step.observation)?,
            reward: step.reward,
            terminated: step.terminated,
            truncated: step.truncated,
        })
    }
}

/// MountainCarContinuous: a 2-dim observation `[position, velocity]` and a 1-dim force action in
/// `[-1, 1]`.
///
/// The reward is `-0.1·a²` per step plus `+100` on reaching the goal (position ≥ 0.45 with velocity
/// ≥ 0), which terminates the episode. Unlike Pendulum, MountainCarContinuous is a hard-exploration
/// task: the sparse goal reward and per-step penalty discourage the momentum needed to reach it. This
/// tests model-based planning with sparse rewards, alongside Pendulum's dense shaping.
pub struct MountainCarContinuous {
    inner: MountainCarContinuousEnv,
}

// Manual: the wrapped gymnasium env does not implement `Debug`.
impl fmt::Debug for MountainCarContinuous {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MountainCarContinuous")
            .finish_non_exhaustive()
    }
}

impl MountainCarContinuous {
    /// Build the environment seeded with `seed`.
    ///
    /// # Errors
    ///
    /// Returns an error if the underlying gymnasium environment fails to construct.
    pub fn try_new(seed: u64) -> crate::Result<Self> {
        let inner =
            MountainCarContinuousEnv::new(MountainCarContinuousConfig::default().with_seed(seed))
                .map_err(env_error)?;
        Ok(Self { inner })
    }
}

impl ContinuousEnv for MountainCarContinuous {
    fn obs_dim(&self) -> usize {
        box_dim(self.inner.observation_space())
    }
    fn act_dim(&self) -> usize {
        box_dim(self.inner.action_space())
    }
    fn action_low(&self) -> Vec<f32> {
        box_bound(self.inner.action_space(), |(low, _)| low)
    }
    fn action_high(&self) -> Vec<f32> {
        box_bound(self.inner.action_space(), |(_, high)| high)
    }
    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        reset_observation(&mut self.inner)
    }
    fn step(&mut self, action: &[f32]) -> crate::Result<EnvStep> {
        if action.len() != 1 {
            return Err(crate::OniroError::Component(format!(
                "MountainCarContinuous action must have 1 dimension, got {}",
                action.len()
            )));
        }
        let step = self
            .inner
            .step(MountainCarContinuousEnv::action(action[0]).map_err(env_error)?)
            .map_err(env_error)?;
        Ok(EnvStep {
            observation: obs_vec(&step.observation)?,
            reward: step.reward,
            terminated: step.terminated,
            truncated: step.truncated,
        })
    }
}

/// PointMass has a 4-dimensional observation `[x, y, vx, vy]` and a 2-dimensional thrust action with
/// different symmetric bounds for each dimension.
///
/// The bounds are `ax ∈ [-1, 1]` and `ay ∈ [-2, 2]`; the reward is the dense negative
/// `-(‖p‖ + 0.05·‖a‖²)`, and the environment never terminates (the driver truncates at 200 steps).
/// PointMass is the first environment here with `act_dim > 1`. Its per-dimension action bounds come
/// from its `BoxSpace`, so continuous agents must support vector actions with independent bounds.
pub struct PointMass {
    inner: PointMassEnv,
}

// Manual: the wrapped gymnasium env does not implement `Debug`.
impl fmt::Debug for PointMass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PointMass").finish_non_exhaustive()
    }
}

impl PointMass {
    /// Build the environment seeded with `seed`.
    ///
    /// # Errors
    ///
    /// Returns an error if the underlying gymnasium environment fails to construct.
    pub fn try_new(seed: u64) -> crate::Result<Self> {
        let inner =
            PointMassEnv::new(PointMassConfig::default().with_seed(seed)).map_err(env_error)?;
        Ok(Self { inner })
    }
}

impl ContinuousEnv for PointMass {
    fn obs_dim(&self) -> usize {
        box_dim(self.inner.observation_space())
    }
    fn act_dim(&self) -> usize {
        box_dim(self.inner.action_space())
    }
    fn action_low(&self) -> Vec<f32> {
        box_bound(self.inner.action_space(), |(low, _)| low)
    }
    fn action_high(&self) -> Vec<f32> {
        box_bound(self.inner.action_space(), |(_, high)| high)
    }
    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        reset_observation(&mut self.inner)
    }
    fn step(&mut self, action: &[f32]) -> crate::Result<EnvStep> {
        if action.len() != 2 {
            return Err(crate::OniroError::Component(format!(
                "PointMass action must have 2 dimensions, got {}",
                action.len()
            )));
        }
        let step = self
            .inner
            .step(PointMassEnv::action(action[0], action[1]).map_err(env_error)?)
            .map_err(env_error)?;
        Ok(EnvStep {
            observation: obs_vec(&step.observation)?,
            reward: step.reward,
            terminated: step.terminated,
            truncated: step.truncated,
        })
    }
}

/// Rapier Pusher (10-dim observation, two bounded thrust actions in `[-1, 1]`).
#[cfg(feature = "gymnasium_rapier")]
pub struct Pusher {
    inner: PusherEnv,
}

#[cfg(feature = "gymnasium_rapier")]
impl Pusher {
    /// Build the environment seeded with `seed`.
    ///
    /// # Errors
    ///
    /// Returns an error if the underlying gymnasium environment fails to construct.
    pub fn try_new(seed: u64) -> crate::Result<Self> {
        let inner = PusherEnv::new(PusherConfig::default().with_seed(seed)).map_err(env_error)?;
        Ok(Self { inner })
    }
}

#[cfg(feature = "gymnasium_rapier")]
impl ContinuousEnv for Pusher {
    fn obs_dim(&self) -> usize {
        box_dim(self.inner.observation_space())
    }
    fn act_dim(&self) -> usize {
        box_dim(self.inner.action_space())
    }
    fn action_low(&self) -> Vec<f32> {
        box_bound(self.inner.action_space(), |(low, _)| low)
    }
    fn action_high(&self) -> Vec<f32> {
        box_bound(self.inner.action_space(), |(_, high)| high)
    }
    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        reset_observation(&mut self.inner)
    }
    fn step(&mut self, action: &[f32]) -> crate::Result<EnvStep> {
        if action.len() != 2 {
            return Err(crate::OniroError::Component(format!(
                "Pusher action must have 2 dimensions, got {}",
                action.len()
            )));
        }
        let step = self
            .inner
            .step(PusherEnv::action(action[0], action[1]).map_err(env_error)?)
            .map_err(env_error)?;
        Ok(EnvStep {
            observation: obs_vec(&step.observation)?,
            reward: step.reward,
            terminated: step.terminated,
            truncated: step.truncated,
        })
    }
}

/// CartPole with pixel observations, for the "learn control from images" demo.
///
/// It wraps gymnasium's CartPole without changing its dynamics, reward, or termination. The wrapper
/// renders the cart and pole state as a small grayscale image, using `x` for the cart column and
/// `theta` for the pole tilt. A single frame does not reveal velocity, so each observation stacks
/// the previous and current frames and has `obs_dim = 2 * height * width`. The rendered image is an
/// Oniro observation transform over gymnasium's CartPole dynamics.
pub struct PixelCartPole {
    inner: CartPoleEnv,
    height: usize,
    width: usize,
    obs_dim: usize,
    prev: Vec<f32>,
}

// Manual: the wrapped gymnasium env does not implement `Debug`.
impl fmt::Debug for PixelCartPole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PixelCartPole")
            .field("height", &self.height)
            .field("width", &self.width)
            .field("obs_dim", &self.obs_dim)
            .finish_non_exhaustive()
    }
}

impl PixelCartPole {
    /// Default 16×16 frames (→ 512-dim stacked observation).
    ///
    /// # Errors
    ///
    /// Returns an error if the underlying gymnasium environment fails to construct.
    pub fn try_new(seed: u64) -> crate::Result<Self> {
        Self::with_size(seed, 16, 16)
    }

    /// Build the environment with `height`×`width` frames, seeded with `seed`.
    ///
    /// # Errors
    ///
    /// Returns an error if `height` or `width` is outside `[1, 256]`, if the stacked observation
    /// size overflows, or if the underlying gymnasium environment fails to construct.
    pub fn with_size(seed: u64, height: usize, width: usize) -> crate::Result<Self> {
        const MAX_PIXEL_SIDE: usize = 256;
        if height == 0 || width == 0 || height > MAX_PIXEL_SIDE || width > MAX_PIXEL_SIDE {
            return Err(crate::OniroError::InvalidConfig(format!(
                "pixel CartPole height and width must each be in [1, {MAX_PIXEL_SIDE}], got {height}x{width}"
            )));
        }
        let frame_len = height.checked_mul(width).ok_or_else(|| {
            crate::OniroError::InvalidConfig(format!(
                "pixel CartPole frame dimensions overflow: {height}x{width}"
            ))
        })?;
        let obs_dim = frame_len.checked_mul(2).ok_or_else(|| {
            crate::OniroError::InvalidConfig(format!(
                "pixel CartPole stacked observation dimensions overflow: 2x{height}x{width}"
            ))
        })?;
        let inner =
            CartPoleEnv::new(CartPoleConfig::default().with_seed(seed)).map_err(env_error)?;
        Ok(Self {
            inner,
            height,
            width,
            obs_dim,
            prev: vec![0.0; frame_len],
        })
    }

    /// Render `[x, x_dot, theta, theta_dot]` to an `height*width` grayscale frame: a
    /// 3-wide cart mark on the bottom row at the column mapped from `x ∈ [-2.4, 2.4]`,
    /// and the pole as a line rising from the cart, swaying by `sin(theta)`.
    #[expect(
        clippy::cast_sign_loss,
        reason = "The pole grid uses ceil-to-usize float-cast behavior for its step count, then clamps that count to at least one."
    )]
    #[must_use]
    fn render(&self, raw: &[f32]) -> Vec<f32> {
        let (h, w) = (self.height, self.width);
        let mut img = vec![0.0f32; h * w];
        let mut put = |r: f32, c: f32| {
            let (r, c) = (r.round() as i32, c.round() as i32);
            if let (Ok(r), Ok(c)) = (usize::try_from(r), usize::try_from(c))
                && r < h
                && c < w
            {
                img[r * w + c] = 1.0;
            }
        };
        let x = raw[0];
        let theta = raw[2];
        let cart_col = ((x + 2.4) / 4.8).clamp(0.0, 1.0) * (w as f32 - 1.0);
        let bottom = h as f32 - 1.0;
        for dc in -1..=1 {
            put(bottom, cart_col + dc as f32);
        }
        let pole_len = h as f32 - 2.0;
        let steps = (pole_len.ceil() as usize).max(1);
        for s in 0..=steps {
            let f = s as f32 / steps as f32;
            put(bottom - f * pole_len, cart_col + theta.sin() * f * pole_len);
        }
        img
    }

    #[must_use]
    fn stacked(&self, current: &[f32]) -> Vec<f32> {
        let mut obs = self.prev.clone();
        obs.extend_from_slice(current);
        obs
    }
}

impl DiscreteEnv for PixelCartPole {
    fn obs_dim(&self) -> usize {
        self.obs_dim
    }
    fn n_actions(&self) -> usize {
        discrete_n(self.inner.action_space())
    }
    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        let reset = self.inner.reset().map_err(env_error)?;
        let current = self.render(&obs_vec(&reset.observation)?);
        self.prev.clone_from(&current); // first step has no motion → prev = current
        Ok(self.stacked(&current))
    }
    fn step(&mut self, action: usize) -> crate::Result<EnvStep> {
        let step = self
            .inner
            .step(CartPoleEnv::action(action).map_err(env_error)?)
            .map_err(env_error)?;
        let current = self.render(&obs_vec(&step.observation)?);
        let observation = self.stacked(&current);
        self.prev = current;
        Ok(EnvStep {
            observation,
            reward: step.reward,
            terminated: step.terminated,
            truncated: step.truncated,
        })
    }
    fn reward_bound(&self) -> f32 {
        declared_reward_bound(CartPoleEnv::spec())
    }
}

// ---------------------------------------------------------------------------------------------
// Eval-side frozen observation normalization
// ---------------------------------------------------------------------------------------------

/// A seam env that applies FROZEN observation-normalization statistics to whatever it wraps.
///
/// The ARITHMETIC lives upstream: this is gymnasium's [`NormalizeObservation`] with
/// `set_update_running_mean(false)` — the wrapper's own freeze toggle, whose frozen transform is
/// the exact f64 pipeline its updating path applies (widen each value to f64, compute
/// `(x - mean) / sqrt(m2/count + epsilon)` entirely in f64 — the denominator is an f64 square
/// root, never a precomputed f32 reciprocal, which would agree only to about a ulp — and narrow
/// back). `count == 0` is the identity (the wrapper's own no-op rule: a run checkpointed before
/// its first batch normalizes nothing), and NaN passes through bit-preserved (the wrapper declines
/// to "fix" upstream NaN it cannot fold into statistics anyway). This type is TRAIT GLUE only:
/// [`NormalizeObservation`] is a gymnasium [`Wrapper`] driven through
/// [`Wrapper::wrap_observation`], and this adapter mounts it on oniro's scalar [`crate::env::DiscreteEnv`] /
/// [`crate::env::ContinuousEnv`] seam.
///
/// Eval does not attach a LIVE (updating) wrapper: it applies the transform the training wrapper
/// WOULD have applied, from a snapshot — either the live statistics at an in-training eval point,
/// or the ones [`crate::toolkit::checkpoint::load_norm_state`] read back for `oniro eval`. An eval
/// therefore never perturbs the statistics the trainer is still accumulating, and two evals of one
/// checkpoint are identical.
///
/// Reward normalization has no eval counterpart on purpose: it is a training-signal transform, so
/// eval returns stay in raw env units and remain comparable with a normalize-off run's.
pub(crate) struct EvalNormalizedEnv<E> {
    inner: E,
    /// The `gymnasium` wrapper, permanently frozen. With no installed statistics — the run does not
    /// normalize observations (`state = None`), or it does but they have seen no batch yet
    /// (`count == 0`) — the frozen transform is the identity, so wrapping is UNCONDITIONAL and a
    /// non-normalizing eval is bit-identical to an unwrapped one by the wrapper's own no-op rule.
    normalizer: NormalizeObservation<ObsSeamEnv>,
    /// Token env instance for [`Wrapper::wrap_observation`]'s `&E` parameter (which
    /// [`NormalizeObservation`] never reads).
    seam: ObsSeamEnv,
}

impl<E> EvalNormalizedEnv<E> {
    /// Wrap `inner` with the statistics `state` describes, using the run's
    /// `[train] normalize_epsilon`. `state = None` (or a `count == 0` snapshot) is the identity.
    ///
    /// `expected_obs_dim` is the wrapped env's observation width: a checkpoint whose statistics
    /// belong to a different env is a config mistake refused HERE (`set_state_checked`, the
    /// width-validated door) rather than surfacing later as a half-normalized observation that
    /// merely looks like a bad policy.
    pub(crate) fn try_new(
        inner: E,
        state: Option<&NormalizeObservationState>,
        epsilon: f64,
        expected_obs_dim: usize,
    ) -> crate::Result<Self> {
        let mut normalizer = NormalizeObservation::<ObsSeamEnv>::new()
            .try_with_epsilon(epsilon)
            .map_err(env_error)?;
        normalizer.set_update_running_mean(false);
        if let Some(state) = state {
            normalizer
                .set_state_checked(state.clone(), expected_obs_dim)
                .map_err(env_error)?;
        }
        Ok(Self {
            inner,
            normalizer,
            seam: ObsSeamEnv::new(ObsSeamConfig).map_err(env_error)?,
        })
    }

    /// The frozen transform, applied through the wrapper's own [`Wrapper::wrap_observation`] door
    /// (zero-copy: [`ObsSeamTensor`]'s borrowed host view IS the observation vector).
    fn normalized(&mut self, observation: Vec<f32>) -> crate::Result<Vec<f32>> {
        let mut tensor = ObsSeamTensor(observation);
        self.normalizer
            .wrap_observation(&self.seam, &mut tensor)
            .map_err(env_error)?;
        Ok(tensor.0)
    }

    fn normalized_reset(&mut self, observation: Vec<f32>) -> crate::Result<Vec<f32>> {
        self.normalized(observation)
    }

    fn normalized_step(&mut self, mut step: EnvStep) -> crate::Result<EnvStep> {
        step.observation = self.normalized(mem::take(&mut step.observation))?;
        Ok(step)
    }
}

/// Zero-copy [`TensorLike`] over the seam's `Vec<f32>` observation row, so
/// [`NormalizeObservation`]'s borrowed-host fast path applies the frozen transform in place on the
/// very vector the trainer traffics in — no backend round trip.
struct ObsSeamTensor(Vec<f32>);

impl TensorLike<f32> for ObsSeamTensor {
    fn shape(&self) -> Cow<'_, [usize]> {
        Cow::Owned(vec![self.0.len()])
    }

    fn from_shape_vec(shape: &[usize], data: Vec<f32>) -> GymnasiumResult<Self> {
        let expected: usize = shape.iter().product();
        if expected != data.len() {
            return Err(GymnasiumError::ValueError(format!(
                "ObsSeamTensor expects {expected} element(s) for shape {shape:?}, got {}",
                data.len()
            )));
        }
        Ok(Self(data))
    }

    fn is_contiguous(&self) -> bool {
        true
    }

    fn ensure_contiguous(&mut self) -> GymnasiumResult<()> {
        Ok(())
    }

    fn to_vec(&self) -> GymnasiumResult<Vec<f32>> {
        Ok(self.0.clone())
    }

    fn with_host_read<R>(&self, f: impl FnOnce(&[f32]) -> R) -> GymnasiumResult<Option<R>> {
        Ok(Some(f(&self.0)))
    }

    fn with_host_write<R>(
        &mut self,
        f: impl FnOnce(&mut [f32]) -> R,
    ) -> GymnasiumResult<Option<R>> {
        Ok(Some(f(&mut self.0)))
    }

    fn replace_from_vec(&mut self, data: Vec<f32>) -> GymnasiumResult<()> {
        self.0 = data;
        Ok(())
    }
}

/// Marker config for [`ObsSeamEnv`] (the [`Env`] contract requires one; there is nothing to
/// configure).
#[derive(Clone, Copy)]
struct ObsSeamConfig;

impl GymEnvConfig for ObsSeamConfig {}

/// A never-stepped [`Env`] TYPE ANCHOR for [`NormalizeObservation`]'s generics: it fixes
/// `DType = f32` / `TensorLike = ObsSeamTensor` and supplies the (unread) `&E` argument of
/// [`Wrapper::wrap_observation`]. The real stepping is [`EvalNormalizedEnv`]'s inner env's — an
/// oniro seam env, not a gymnasium one — so `step`/`reset` here are unreachable and refuse. Its
/// spaces are placeholder 1-wide boxes for the same reason: [`NormalizeObservation`] never
/// consults them (it sizes lazily from the observations themselves).
struct ObsSeamEnv {
    action_space: BoxSpace<f32>,
    observation_space: BoxSpace<f32>,
}

impl Env for ObsSeamEnv {
    type DType = f32;
    type TensorLike = ObsSeamTensor;
    type ActionDType = f32;
    type ActionTensorLike = ObsSeamTensor;
    type Config = ObsSeamConfig;
    type ActionSpace = BoxSpace<f32>;
    type ObservationSpace = BoxSpace<f32>;
    type RewardType = f32;
    type InfoType = ();

    fn action_space(&self) -> &Self::ActionSpace {
        &self.action_space
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.observation_space
    }

    fn new(_cfg: Self::Config) -> GymnasiumResult<Self> {
        Ok(Self {
            action_space: BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0)?,
            observation_space: BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0)?,
        })
    }

    fn step(&mut self, _action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
        Err(GymnasiumError::ValueError(
            "ObsSeamEnv is a type anchor for the frozen normalizer and is never stepped"
                .to_string(),
        ))
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        Err(GymnasiumError::ValueError(
            "ObsSeamEnv is a type anchor for the frozen normalizer and is never reset".to_string(),
        ))
    }
}

impl<E: DiscreteEnv> DiscreteEnv for EvalNormalizedEnv<E> {
    fn obs_dim(&self) -> usize {
        self.inner.obs_dim()
    }
    fn n_actions(&self) -> usize {
        self.inner.n_actions()
    }
    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        let observation = self.inner.reset()?;
        self.normalized_reset(observation)
    }
    fn step(&mut self, action: usize) -> crate::Result<EnvStep> {
        let step = self.inner.step(action)?;
        self.normalized_step(step)
    }
    // Only observations are normalized; rewards pass through unchanged.
    fn reward_bound(&self) -> f32 {
        self.inner.reward_bound()
    }
}

impl<E: ContinuousEnv> ContinuousEnv for EvalNormalizedEnv<E> {
    fn obs_dim(&self) -> usize {
        self.inner.obs_dim()
    }
    fn act_dim(&self) -> usize {
        self.inner.act_dim()
    }
    fn action_low(&self) -> Vec<f32> {
        self.inner.action_low()
    }
    fn action_high(&self) -> Vec<f32> {
        self.inner.action_high()
    }
    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        let observation = self.inner.reset()?;
        self.normalized_reset(observation)
    }
    fn step(&mut self, action: &[f32]) -> crate::Result<EnvStep> {
        let step = self.inner.step(action)?;
        self.normalized_step(step)
    }
}

#[cfg(test)]
mod pixel_cartpole_tests {
    use super::PixelCartPole;

    #[test]
    fn pixel_cartpole_rejects_zero_oversize_and_overflowing_dimensions() {
        for (height, width) in [(0, 16), (16, 0), (257, 16), (16, 257), (usize::MAX, 2)] {
            let Err(error) = PixelCartPole::with_size(0, height, width) else {
                panic!("invalid public pixel dimensions must be rejected before allocation");
            };
            assert!(
                error.to_string().contains("pixel"),
                "dimension refusal must name the pixel surface: {error}"
            );
        }
        PixelCartPole::with_size(0, 256, 256)
            .expect("the documented maximum square frame must remain accepted");
    }
}
