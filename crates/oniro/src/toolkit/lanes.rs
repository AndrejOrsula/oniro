//! `Lanes` — the ONE lane substrate every vectorized collector steps.
//!
//! Before this seam existed, each of the six vectorized collectors hand-rolled the same per-lane
//! interleave (step lane `i`; if it ended, reset it immediately; feed the reset observation to the
//! next sweep's batched forward), which is exactly the loop a vector env already implements.
//! [`Lanes`] states that loop once, as a sweep contract:
//!
//! ```text
//! for lane in 0..N (ascending):
//!     step(action[lane])
//!     if terminated || truncated { reset(lane) immediately }   // SameStep autoreset
//! ```
//!
//! and offers it over two backends:
//!
//! - **Gym** — a gymnasium [`SyncVectorEnv`] under [`VectorAutoResetMode::SameStep`], optionally
//!   under the normalization wrapper stack. This is the only backend that can normalize, because
//!   normalization statistics are *shared across lanes* and therefore live at the vector level.
//! - **Native** — a serial loop over oniro's own env seam ([`crate::space::EnvFor`]), which the Gym
//!   backend cannot cover: the generic public `train_*<E, F>` entry points accept any caller
//!   env, unit tests use in-crate stub envs, and `PixelCartPole` is an oniro composite (render +
//!   frame stack), not a gymnasium `Env`.
//!
//! The two backends are pinned bit-identical to each other AND to an independent per-lane loop by
//! `tests/lanes_conformance.rs`; that oracle, not this module's prose, is what makes restacking a
//! collector byte-safe.
//!
//! # Why `SameStep`
//!
//! `SameStep` is the only autoreset mode that reproduces the per-lane interleave. Under it a done
//! lane's env is reset *within* the same step call — the same env-internal RNG order the per-lane
//! loop produces — and the reset observation becomes the row that feeds the next sweep, while the
//! final observation is preserved separately. `NextStep` would instead emit a synthetic reset entry
//! on the following sweep, which the policy would consume a draw for: an RNG-order change, i.e. a
//! byte-parity break.
//!
//! # A note on visibility
//!
//! Everything here is crate-internal: `toolkit` is a private module. The items are declared `pub`
//! rather than `pub(crate)` only so the `#[doc(hidden)] lanes_support` shim can re-export them for
//! `tests/lanes_conformance.rs` — an integration test is a separate crate and sees nothing else.
//! `lanes_support` re-exports `ActionSpace`/`EnvFor` alongside `Lanes` itself, so those bounds are
//! reachable-`pub` for real (not merely `pub(crate)` masquerading as `pub`) and need no
//! `private_bounds`/`private_interfaces` allow. The private `LaneBackend` trait — never
//! re-exported — only ever appears behind [`Lanes`]'s private `backend` field, which is not part
//! of any public item's interface either, so it needs no allow. There is deliberately no
//! module-wide allow here: if a future change actually needs one, it belongs on that specific
//! item, not blanket over the file.
//!
//! # The external step cap
//!
//! The per-family `max_episode_steps` cap is a boundary the env never reports, so it stays
//! collector-side and is executed through [`Lanes::reset_masked`]. Routing it
//! through the substrate (rather than resetting an env behind the substrate's back) is what lets
//! the reward normalizer see it: a masked reset zeroes precisely those lanes' discounted-return
//! accumulators.

use std::marker::PhantomData;

use gymnasium::envs::{ContinuousAction, DiscreteAction, Observation};
use gymnasium::space::{BoxSpace, DiscreteSpace};
use gymnasium::{
    Env, Info, NormalizeObservationState, SyncVectorEnv, TensorLike, VectorAutoResetMode,
    VectorEnv, VectorNormalizeObservation, VectorNormalizeReward, VectorNormalizeRewardState,
    VectorResetOptions, VectorStepReturn, VectorWrapper, WrappedVectorEnv,
};

use crate::algo_env::{ContinuousGymEnvs, DiscreteGymEnvs};
use crate::space::{ActionSpace, Continuous, ContinuousHostMeta, Discrete, EnvFor};
use crate::toolkit::transitions;
use crate::{toolkit, validation};
use gymnasium::space::BoxBounds;
#[cfg(test)]
use std::cell::Cell;
use std::fmt;
use std::fmt::{Debug, Formatter};

/// One lane's outcome for one sweep.
///
/// The two observations differ ONLY on a lane that ended this sweep, and that split is the whole
/// point of the struct: the collectors need the final observation for the transition they are
/// recording and the reset observation for the next forward pass, which a single env yields from
/// two different places (the `EnvStep` and a following `env.reset()`).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct SweepRow {
    /// Byte-compatible with `EnvStep.observation`: on a done lane this is the FINAL
    /// (pre-reset) observation.
    pub step_observation: Vec<f32>,
    /// Observation to feed the next sweep's forward: the reset obs on a done lane, else identical
    /// to [`SweepRow::step_observation`]. This is a second owned allocation by contract. The browser
    /// whole-session ledger prices one observation-width same-step duplicate per emitted row.
    pub next_observation: Vec<f32>,
    /// Reward used as the training signal; normalized when a reward layer is active.
    pub reward: f32,
    /// Whether the environment terminated this transition.
    pub terminated: bool,
    /// Whether the environment truncated this transition.
    pub truncated: bool,
}

/// Which normalization wrappers to layer over a Gym-backed lane set, and with what knobs.
///
/// `epsilon` is shared by both wrappers (one config knob, `[train] normalize_epsilon`);
/// `reward_gamma` is the training discount (reward normalization rescales by the running
/// std of the *discounted return*, so the discount that shapes the statistic is the one the
/// trainer optimises against, not a second knob that could silently disagree with it).
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct NormLayers {
    /// Whether to normalize observations with running vector-level statistics.
    pub obs: bool,
    /// Whether to normalize rewards with running discounted-return statistics.
    pub reward: bool,
    /// Positive finite epsilon added to normalization variance.
    pub epsilon: f64,
    /// Discount used to accumulate returns for reward normalization; must be in `[0, 1)`.
    pub reward_gamma: f64,
}

impl Default for NormLayers {
    fn default() -> Self {
        Self {
            obs: false,
            reward: false,
            epsilon: 1e-8,
            reward_gamma: 0.99,
        }
    }
}

impl NormLayers {
    /// Whether any layer is actually requested — `Some(NormLayers { obs: false, reward: false, .. })`
    /// is treated as no stack at all, so a config with both flags off produces the byte-identical
    /// bare `SyncVectorEnv` path rather than a no-op wrapper nesting.
    #[must_use]
    pub const fn any(&self) -> bool {
        self.obs || self.reward
    }

    pub(crate) fn validate(&self) -> crate::Result<()> {
        if !self.epsilon.is_finite() || self.epsilon <= 0.0 {
            return Err(crate::OniroError::InvalidConfig(format!(
                "normalization epsilon must be finite and > 0, got {}",
                self.epsilon
            )));
        }
        if !self.reward_gamma.is_finite() || !(0.0..1.0).contains(&self.reward_gamma) {
            return Err(crate::OniroError::InvalidConfig(format!(
                "normalization reward gamma must be finite and in [0, 1), got {}",
                self.reward_gamma
            )));
        }
        Ok(())
    }
}

/// Where a collector's lane substrate comes from, handed to the trainers by the CLI/registry path.
///
/// The trainers' generic entry points (`train_ppo<E, F>` and friends) accept ANY caller env and so
/// can only build [`Lanes::native`] from their `make_env`; the registry path instead builds the
/// gymnasium vector stack (which is the only backend that can normalize) from the run's config. A
/// run function takes `Option<&LaneSource<S>>`: `None` is the generic, native, never-normalizing
/// construction it always did, `Some` is the CLI path's.
#[non_exhaustive]
pub struct LaneSource<'a, S: ActionSpace> {
    /// Builds `seeds.len()` lanes, with lane `i` seeded by `seeds[i]`. Seed derivation stays in the
    /// collector and is fixed per family; changing it changes every expected result. Only lane
    /// construction moves here.
    pub builder: &'a dyn Fn(&[u64]) -> crate::Result<Lanes<S>>,
    /// `[train] normalize_epsilon`, carried alongside because the trainer needs it at its periodic
    /// eval points to rebuild the FROZEN transform from the live statistics — the statistics
    /// snapshot alone does not determine it.
    pub epsilon: f64,
}

/// A checkpointable snapshot of the live normalization statistics (the `norm_state.json`
/// artefact).
///
/// `version` exists so a future statistic layout is a refusal, not a silent misinterpretation of
/// someone's resumed run.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct NormState {
    /// Snapshot format version, checked against [`NORM_STATE_VERSION`].
    pub version: u32,
    /// Observation normalization statistics, when that layer is enabled.
    pub obs: Option<NormalizeObservationState>,
    /// Reward normalization statistics, when that layer is enabled.
    pub reward: Option<VectorNormalizeRewardState>,
}

/// The current [`NormState::version`].
pub const NORM_STATE_VERSION: u32 = 1;

impl NormState {
    pub(crate) fn validate(&self) -> crate::Result<()> {
        if self.version != NORM_STATE_VERSION {
            return Err(crate::OniroError::InvalidConfig(format!(
                "normalization state version {} is not supported (expected {NORM_STATE_VERSION})",
                self.version
            )));
        }
        if self.obs.is_none() && self.reward.is_none() {
            return Err(crate::OniroError::InvalidConfig(
                "normalization state must contain an observation or reward layer".to_string(),
            ));
        }
        if let Some(obs) = &self.obs {
            validate_observation_state(obs)?;
            validate_zero_count_observation_state(obs)?;
        }
        if let Some(reward) = &self.reward {
            validate_reward_state(reward)?;
            validate_zero_count_reward_state(reward)?;
        }
        Ok(())
    }
}

pub(crate) fn validate_observation_state(state: &NormalizeObservationState) -> crate::Result<()> {
    if state.mean.len() != state.m2.len() {
        return Err(crate::OniroError::InvalidConfig(format!(
            "normalization observation state has mean width {} and m2 width {}",
            state.mean.len(),
            state.m2.len()
        )));
    }
    if state.count > 0 && state.mean.is_empty() {
        return Err(crate::OniroError::InvalidConfig(
            "normalization observation state has samples but no dimensions".to_string(),
        ));
    }
    let moments = state.mean.iter().zip(&state.m2);
    for (index, (&mean, &m2)) in moments.enumerate() {
        if !mean.is_finite() || !m2.is_finite() || m2 < 0.0 {
            return Err(crate::OniroError::InvalidConfig(format!(
                "normalization observation moment {index} must be finite with m2 >= 0; got mean={mean}, m2={m2}"
            )));
        }
    }
    Ok(())
}

pub(crate) fn validate_reward_state(state: &VectorNormalizeRewardState) -> crate::Result<()> {
    if state.count > 0 && state.discounted_returns.is_empty() {
        return Err(crate::OniroError::InvalidConfig(
            "normalization reward state has samples but no lane accumulators".to_string(),
        ));
    }
    if !state.mean.is_finite() || !state.m2.is_finite() || state.m2 < 0.0 {
        return Err(crate::OniroError::InvalidConfig(format!(
            "normalization reward moments must be finite with m2 >= 0; got mean={}, m2={}",
            state.mean, state.m2
        )));
    }
    for (index, value) in state.discounted_returns.iter().enumerate() {
        if !value.is_finite() {
            return Err(crate::OniroError::InvalidConfig(format!(
                "normalization reward accumulator {index} must be finite, got {value}"
            )));
        }
    }
    Ok(())
}

fn validate_zero_count_observation_state(state: &NormalizeObservationState) -> crate::Result<()> {
    if state.count == 0
        && state
            .mean
            .iter()
            .zip(&state.m2)
            .any(|(&mean, &m2)| mean != 0.0 || m2 != 0.0)
    {
        return Err(crate::OniroError::InvalidConfig(
            "normalization observation state has zero samples but non-zero mean or m2".to_string(),
        ));
    }
    Ok(())
}

fn validate_zero_count_reward_state(state: &VectorNormalizeRewardState) -> crate::Result<()> {
    if state.count == 0 && (state.mean != 0.0 || state.m2 != 0.0) {
        return Err(crate::OniroError::InvalidConfig(
            "normalization reward state has zero samples but non-zero mean or m2".to_string(),
        ));
    }
    if state.count == 0 && state.discounted_returns.iter().any(|value| *value != 0.0) {
        return Err(crate::OniroError::InvalidConfig(
            "normalization reward state has zero samples but a non-zero discounted return"
                .to_string(),
        ));
    }
    Ok(())
}

#[cfg(test)]
thread_local! {
    static FAIL_BOTH_OBSERVATION_INSTALL: Cell<bool> = const { Cell::new(false) };
}

#[cfg(test)]
fn inject_both_observation_install_failure() {
    FAIL_BOTH_OBSERVATION_INSTALL.with(|failure| failure.set(true));
}

/// N environment lanes stepped as one sweep.
///
/// The backend is held behind a trait object rather than the enum the rest of the crate uses for
/// this shape (`EnvSelected`): the Gym backend's type depends on the concrete gymnasium env AND on
/// which wrapper nesting is active, so an enum variant would have to name a type that only exists
/// per action space. One virtual call per *sweep* (not per lane, not per env step) is not a
/// measurable cost next to the env dynamics it dispatches to.
pub struct Lanes<S: ActionSpace> {
    backend: Box<dyn LaneBackend<S>>,
}

impl<S: ActionSpace> Debug for Lanes<S> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Lanes")
            .field("num_lanes", &self.backend.num_lanes())
            .field("obs_dim", &self.backend.obs_dim())
            .finish_non_exhaustive()
    }
}

impl<S: ActionSpace> Lanes<S> {
    /// Number of parallel environment lanes in this set.
    #[must_use]
    pub fn num_lanes(&self) -> usize {
        self.backend.num_lanes()
    }

    /// Width of each lane's flattened observation.
    #[must_use]
    pub fn obs_dim(&self) -> usize {
        self.backend.obs_dim()
    }

    /// Action-space metadata shared by all lanes.
    #[must_use]
    pub fn space_meta(&self) -> S::HostMeta {
        self.backend.space_meta()
    }

    /// Initial reset of all lanes; returns per-lane observations.
    ///
    /// # Errors
    ///
    /// Returns an error if any lane's environment fails to reset or yields an unusable
    /// observation.
    pub fn reset_all(&mut self) -> crate::Result<Vec<Vec<f32>>> {
        self.backend.reset_all()
    }

    /// Step every lane once, ascending order, `SameStep` autoreset.
    ///
    /// # Errors
    ///
    /// Returns an error if `actions` does not hold exactly one action per lane, or if any lane's
    /// environment fails to step or reset.
    pub fn step_all(&mut self, actions: &[S::Act]) -> crate::Result<Vec<SweepRow>> {
        if actions.len() != self.backend.num_lanes() {
            return Err(crate::OniroError::Component(format!(
                "step_all expects one action per lane ({}), got {}",
                self.backend.num_lanes(),
                actions.len()
            )));
        }
        let rows = self.backend.step_all(actions)?;
        #[cfg(feature = "gymnasium")]
        transitions::count(rows.len());
        Ok(rows)
    }

    /// Collector-driven cap truncation: reset exactly the masked lanes (whose envs did NOT report
    /// done), returning the reset observation for those lanes and `None` for the rest.
    ///
    /// # Collector contract
    ///
    /// `mask[lane]` must be `true` ONLY for a lane whose most recent [`Lanes::step_all`] row did
    /// NOT report `terminated || truncated` this sweep. A lane the env itself just finished has
    /// already been reset (the `SameStep` autoreset, or the native backend's immediate reset) —
    /// resetting it again here would draw a second time from that env's RNG, an order the per-lane
    /// loop never produces. Neither backend can enforce this itself (a `Lanes` value has
    /// no memory of the collector's just-computed done flags to check the mask against), so this
    /// is a caller-held invariant, documented here rather than asserted in the backend.
    ///
    /// # Errors
    ///
    /// Returns an error if `mask` does not hold exactly one flag per lane, or if a masked lane's
    /// environment fails to reset.
    pub fn reset_masked(&mut self, mask: &[bool]) -> crate::Result<Vec<Option<Vec<f32>>>> {
        let num_lanes = self.backend.num_lanes();
        if mask.len() != num_lanes {
            return Err(crate::OniroError::Component(format!(
                "reset_masked expects one flag per lane ({num_lanes}), got {}",
                mask.len()
            )));
        }
        if !mask.iter().any(|reset| *reset) {
            // An all-false mask is a no-op here, not an error: collectors call this once per sweep
            // and most sweeps cap no lane. (gymnasium itself rejects an empty reset mask.)
            return Ok(vec![None; num_lanes]);
        }
        self.backend.reset_masked(mask)
    }

    /// The most recent [`Lanes::step_all`] sweep's raw per-lane rewards, in lane order, when a
    /// reward-normalization layer rescaled that sweep's [`SweepRow::reward`]s; `None` when the rows
    /// already carry raw rewards (no reward layer). Collectors use it to report returns in
    /// environment units while training on the normalized rewards.
    #[must_use]
    pub fn raw_rewards(&self) -> Option<&[f32]> {
        self.backend.raw_rewards()
    }

    /// The sweep's per-lane rewards in environment units: [`Lanes::raw_rewards`] under a reward
    /// layer, else each row's own [`SweepRow::reward`]. Every collector sums its reported episode
    /// returns from these, so the return metric never depends on the training-signal rescale.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend reported raw rewards for a sweep of a different width.
    pub fn reported_rewards(&self, rows: &[SweepRow]) -> crate::Result<Vec<f32>> {
        match self.raw_rewards() {
            None => Ok(rows.iter().map(|row| row.reward).collect()),
            Some(raw) if raw.len() == rows.len() => Ok(raw.to_vec()),
            Some(_) => Err(crate::OniroError::Component(format!(
                "the lane set reported raw rewards for a sweep that is not {} lanes wide",
                rows.len()
            ))),
        }
    }

    /// Live normalization snapshot — `Some` only on a Gym backend that actually carries layers.
    #[must_use]
    pub fn norm_state(&self) -> Option<NormState> {
        self.backend.norm_state()
    }

    /// Install a previously checkpointed [`NormState`]. Refuses (rather than silently defaulting)
    /// when the snapshot does not match the layers this lane set carries, so a resumed run cannot
    /// quietly continue with restarted statistics.
    ///
    /// # Errors
    ///
    /// Returns an error if `state` is internally inconsistent, or if it does not match the
    /// normalization layers this lane set carries (including a lane set that carries none).
    pub fn set_norm_state(&mut self, state: NormState) -> crate::Result<()> {
        state.validate()?;
        self.backend.set_norm_state(state)
    }
}

impl Lanes<Discrete> {
    /// Gymnasium-backed lanes over pre-seeded scalar envs (`SameStep`). `norm` layers the wrapper
    /// stack; `None` (or an all-off [`NormLayers`]) is a bare [`SyncVectorEnv`].
    ///
    /// # Errors
    ///
    /// Returns an error if `envs` is empty, if `norm` is invalid, or if the lanes' observation or
    /// action spaces disagree.
    pub fn gym_discrete(envs: DiscreteGymEnvs, norm: Option<NormLayers>) -> crate::Result<Self> {
        let backend: Box<dyn LaneBackend<Discrete>> = match envs {
            DiscreteGymEnvs::CartPole(envs) => Box::new(GymDiscreteLanes::try_new(envs, norm)?),
            DiscreteGymEnvs::MountainCar(envs) => Box::new(GymDiscreteLanes::try_new(envs, norm)?),
            DiscreteGymEnvs::Acrobot(envs) => Box::new(GymDiscreteLanes::try_new(envs, norm)?),
            DiscreteGymEnvs::Taxi(envs) => Box::new(GymDiscreteLanes::try_new(envs, norm)?),
            #[cfg(feature = "gymnasium_rapier")]
            DiscreteGymEnvs::Lander(envs) => Box::new(GymDiscreteLanes::try_new(envs, norm)?),
        };
        Ok(Self { backend })
    }
}

impl Lanes<Continuous> {
    /// Gymnasium-backed lanes over pre-seeded scalar envs (`SameStep`), continuous actions.
    ///
    /// # Errors
    ///
    /// Returns an error if `envs` is empty, if `norm` is invalid, or if the lanes' observation or
    /// action spaces disagree.
    pub fn gym_continuous(
        envs: ContinuousGymEnvs,
        norm: Option<NormLayers>,
    ) -> crate::Result<Self> {
        let backend: Box<dyn LaneBackend<Continuous>> = match envs {
            ContinuousGymEnvs::Pendulum(envs) => Box::new(GymContinuousLanes::try_new(envs, norm)?),
            ContinuousGymEnvs::MountainCarContinuous(envs) => {
                Box::new(GymContinuousLanes::try_new(envs, norm)?)
            }
            ContinuousGymEnvs::PointMass(envs) => {
                Box::new(GymContinuousLanes::try_new(envs, norm)?)
            }
            #[cfg(feature = "gymnasium_rapier")]
            ContinuousGymEnvs::Pusher(envs) => Box::new(GymContinuousLanes::try_new(envs, norm)?),
        };
        Ok(Self { backend })
    }
}

impl<S: ActionSpace> Lanes<S> {
    /// Native serial backend over any seam envs (generic `train_*` entry points, in-crate stub
    /// envs, `PixelCartPole`). Normalization is unavailable here — the statistics are a
    /// vector-level object gymnasium owns — so `norm` carrying any layer is a construction error
    /// rather than a silent drop. The CLI path never reaches it: registry validation refuses
    /// the combination first.
    ///
    /// # Errors
    ///
    /// Returns an error if `norm` enables any layer, if `envs` is empty, or if a lane's
    /// observation dimension is zero or its observation or action metadata disagrees with lane 0's.
    pub fn native<E: EnvFor<S> + 'static>(
        envs: Vec<E>,
        norm: Option<NormLayers>,
    ) -> crate::Result<Self> {
        if norm.is_some_and(|layers| layers.any()) {
            return Err(crate::OniroError::InvalidConfig(
                "observation/reward normalization needs the gymnasium vector backend; it is \
                 unavailable for this env (pixel observations or a caller-supplied env)"
                    .to_string(),
            ));
        }
        Ok(Self {
            backend: Box::new(NativeLanes::try_new(envs)?),
        })
    }
}

/// The sweep contract, per backend. Private: [`Lanes`] is the only caller, and it validates the
/// per-lane widths before dispatching so every implementation can index by lane.
trait LaneBackend<S: ActionSpace> {
    fn num_lanes(&self) -> usize;
    fn obs_dim(&self) -> usize;
    fn space_meta(&self) -> S::HostMeta;
    fn reset_all(&mut self) -> crate::Result<Vec<Vec<f32>>>;
    fn step_all(&mut self, actions: &[S::Act]) -> crate::Result<Vec<SweepRow>>;
    /// See [`Lanes::reset_masked`]'s collector contract: `mask` must not select a lane the env
    /// itself just finished this sweep. Neither backend tracks per-lane done state across calls,
    /// so there is nothing here to `debug_assert` against — the invariant is caller-held.
    fn reset_masked(&mut self, mask: &[bool]) -> crate::Result<Vec<Option<Vec<f32>>>>;
    fn raw_rewards(&self) -> Option<&[f32]> {
        None
    }
    fn norm_state(&self) -> Option<NormState> {
        None
    }
    fn set_norm_state(&mut self, _state: NormState) -> crate::Result<()> {
        Err(crate::OniroError::InvalidConfig(
            "this lane set carries no normalization layers, so no normalization state can be \
             installed"
                .to_string(),
        ))
    }
}

// ---------------------------------------------------------------------------------------------
// Native backend
// ---------------------------------------------------------------------------------------------

/// The serial loop that runs the per-lane interleave literally.
struct NativeLanes<S: ActionSpace, E: EnvFor<S>> {
    envs: Vec<E>,
    obs_dim: usize,
    marker: PhantomData<fn() -> S>,
}

impl<S: ActionSpace, E: EnvFor<S>> NativeLanes<S, E> {
    fn try_new(envs: Vec<E>) -> crate::Result<Self> {
        let first = envs.first().ok_or_else(|| {
            crate::OniroError::InvalidConfig("a lane set needs at least one env".to_string())
        })?;
        let obs_dim = EnvFor::<S>::obs_dim(first);
        if obs_dim == 0 {
            return Err(crate::OniroError::InvalidConfig(
                "lane 0 observation dimension must be greater than zero".to_string(),
            ));
        }
        let expected_meta = EnvFor::<S>::space_meta(first);
        for (lane, env) in envs.iter().enumerate() {
            let lane_dim = EnvFor::<S>::obs_dim(env);
            if lane_dim != obs_dim {
                return Err(crate::OniroError::InvalidConfig(format!(
                    "lane {lane} has observation dim {lane_dim}, but lane 0 has {obs_dim}"
                )));
            }
            let meta = EnvFor::<S>::space_meta(env);
            // No tensors are constructed here. Trainers validate their actual hidden width when
            // building the model; one suffices for the lane's observation/action metadata check.
            S::validate_action_spec(lane_dim, 1, &meta)
                .and_then(|()| S::validate_matching_action_metadata(&expected_meta, &meta))
                .map_err(|error| {
                    crate::OniroError::InvalidConfig(format!(
                        "lane {lane} action metadata: {error}"
                    ))
                })?;
        }
        Ok(Self {
            envs,
            obs_dim,
            marker: PhantomData,
        })
    }
}

impl<S: ActionSpace, E: EnvFor<S>> LaneBackend<S> for NativeLanes<S, E> {
    fn num_lanes(&self) -> usize {
        self.envs.len()
    }

    fn obs_dim(&self) -> usize {
        self.obs_dim
    }

    fn space_meta(&self) -> S::HostMeta {
        EnvFor::<S>::space_meta(&self.envs[0])
    }

    fn reset_all(&mut self) -> crate::Result<Vec<Vec<f32>>> {
        self.envs
            .iter_mut()
            .enumerate()
            .map(|(lane, env)| {
                let row = EnvFor::<S>::reset(env)?;
                validation::validate_observation_width(
                    &row,
                    self.obs_dim,
                    format_args!("lane {lane} reset"),
                )?;
                Ok(row)
            })
            .collect()
    }

    fn step_all(&mut self, actions: &[S::Act]) -> crate::Result<Vec<SweepRow>> {
        let mut rows = Vec::with_capacity(self.envs.len());
        for (lane, env) in self.envs.iter_mut().enumerate() {
            let step = EnvFor::<S>::step(env, &actions[lane])?;
            validation::validate_observation_width(
                &step.observation,
                self.obs_dim,
                format_args!("lane {lane} step"),
            )?;
            // The reset is immediate — inside this lane's iteration, before the next lane steps —
            // which is what keeps the env-internal RNG order identical to gymnasium's `SameStep`
            // autoreset.
            let next_observation = if step.terminated || step.truncated {
                let row = EnvFor::<S>::reset(env)?;
                validation::validate_observation_width(
                    &row,
                    self.obs_dim,
                    format_args!("lane {lane} autoreset"),
                )?;
                row
            } else {
                // `SweepRow` must simultaneously retain the transition observation and the value
                // fed to the next forward pass. This clone is explicit in browser memory admission.
                step.observation.clone()
            };
            rows.push(SweepRow {
                step_observation: step.observation,
                next_observation,
                reward: step.reward,
                terminated: step.terminated,
                truncated: step.truncated,
            });
        }
        Ok(rows)
    }

    fn reset_masked(&mut self, mask: &[bool]) -> crate::Result<Vec<Option<Vec<f32>>>> {
        let mut rows = Vec::with_capacity(self.envs.len());
        for (lane, env) in self.envs.iter_mut().enumerate() {
            rows.push(if mask[lane] {
                let row = EnvFor::<S>::reset(env)?;
                validation::validate_observation_width(
                    &row,
                    self.obs_dim,
                    format_args!("lane {lane} masked reset"),
                )?;
                Some(row)
            } else {
                None
            });
        }
        Ok(rows)
    }
}

// ---------------------------------------------------------------------------------------------
// Gym backend
// ---------------------------------------------------------------------------------------------

/// The scalar gymnasium envs this backend can vectorize: f32 observations, f32 rewards, plain
/// `Info`, and a box observation space (every classic-control env in the stack).
trait GymLaneEnv:
    Env<
        DType = f32,
        TensorLike = Observation,
        RewardType = f32,
        InfoType = Info,
        ObservationSpace = BoxSpace<f32>,
    >
where
    Self::ActionSpace: Clone,
{
}

impl<E> GymLaneEnv for E
where
    E: Env<
            DType = f32,
            TensorLike = Observation,
            RewardType = f32,
            InfoType = Info,
            ObservationSpace = BoxSpace<f32>,
        >,
    E::ActionSpace: Clone,
{
}

/// The innermost layer of every reward-normalizing stack: it records each sweep's raw rewards
/// before [`VectorNormalizeReward`] rescales them, so collectors can still report returns in
/// environment units ([`Lanes::raw_rewards`]). It transforms nothing.
#[derive(Default)]
struct RawRewardTap {
    rewards: Vec<f32>,
}

impl<V: VectorEnv<RewardType = f32>> VectorWrapper<V> for RawRewardTap {
    fn wrap_step_return(
        &mut self,
        _env: &V,
        step_return: &mut VectorStepReturn<V>,
    ) -> gymnasium::GymnasiumResult<()> {
        self.rewards.clone_from(&step_return.rewards);
        Ok(())
    }
}

type Tapped<E> = WrappedVectorEnv<SyncVectorEnv<E>, RawRewardTap>;
type RewardOnly<E> = WrappedVectorEnv<Tapped<E>, VectorNormalizeReward<Tapped<E>>>;
type ObsOnly<E> = WrappedVectorEnv<SyncVectorEnv<E>, VectorNormalizeObservation<SyncVectorEnv<E>>>;

#[must_use]
fn tapped<E: GymLaneEnv>(base: SyncVectorEnv<E>) -> Tapped<E> {
    WrappedVectorEnv::new(base, RawRewardTap::default())
}
type Full<E> = WrappedVectorEnv<RewardOnly<E>, VectorNormalizeObservation<RewardOnly<E>>>;

/// The wrapper stack, one variant per layer combination — and every variant is now a single
/// wrapped-env value implementing [`VectorEnv`].
///
/// `VectorNormalizeObservation` declares its transformed (unbounded) space through
/// `VectorWrapper::observation_space` and `VectorWrapper::batched_observation_space`.
/// [`WrappedVectorEnv`] validates post-wrap observations against that declared space, allowing
/// observation normalization to nest inside the wrapper stack —
/// reward normalization closest to the env (above only the transform-free [`RawRewardTap`]),
/// observation normalization outermost ([`WrappedVectorEnv::wrap`]) — and step/reset dispatch is
/// one uniform `VectorEnv` call per arm (`with_stack!`).
///
/// Four variants remain because the four layer combinations are four distinct static types (each
/// nesting is its own monomorphization); collapsing further would require a dishonest no-op
/// normalizer layer. The enum is the same forwarding idiom `EnvSelected` uses to give generic
/// trainers one monomorphic environment shape while preserving one shared normalizer across all
/// lanes.
// Keep wrapped payloads as explicit type parameters: Rust 1.92 rustdoc ICEs while deriving
// auto-trait bounds through `GymLaneEnv`'s associated-type equalities here. The aliases below
// preserve these concrete payloads and layout; the implementation blocks retain their bounds.
enum Stack<Plain, Reward, Obs, Both> {
    Plain(Plain),
    Reward(Reward),
    Obs(Obs),
    Both(Both),
}

type GymStack<E> = Stack<SyncVectorEnv<E>, RewardOnly<E>, ObsOnly<E>, Full<E>>;

/// Uniform dispatch over the four stack arms: bind the arm's wrapped-env value (every arm is a
/// [`VectorEnv`]) and evaluate one shared expression. This is what the hoist-era four-arm
/// duplication collapsed into.
macro_rules! with_stack {
    ($stack:expr_2021, $env:ident => $body:expr_2021) => {
        match $stack {
            Stack::Plain($env) => $body,
            Stack::Reward($env) => $body,
            Stack::Obs($env) => $body,
            Stack::Both($env) => $body,
        }
    };
}

/// Shared Gym-backend state and logic; the discrete and continuous lane types differ only in how
/// they build the batched action tensor and what space metadata they report.
struct GymLanesState<S> {
    stack: S,
    num_lanes: usize,
    obs_dim: usize,
}

type GymLanes<E> = GymLanesState<GymStack<E>>;

impl<E: GymLaneEnv> GymLanesState<GymStack<E>> {
    fn try_new(envs: Vec<E>, norm: Option<NormLayers>) -> crate::Result<Self> {
        if let Some(layers) = norm {
            layers.validate()?;
        }
        let first = envs.first().ok_or_else(|| {
            crate::OniroError::InvalidConfig("a lane set needs at least one env".to_string())
        })?;
        // Read the shape from the env's declared space, as `toolkit::env` does, so oniro never
        // re-hardcodes an observation width.
        let obs_dim: usize = first.observation_space().shape().iter().product();
        let num_lanes = envs.len();
        // `from_envs` also checks shapes: it rejects a worker whose action/observation space
        // shape disagrees with lane 0's.
        let base = SyncVectorEnv::from_envs(envs, VectorAutoResetMode::SameStep)
            .map_err(toolkit::env_error)?;
        let stack = match norm {
            Some(layers) if layers.any() => {
                let reward = || {
                    VectorNormalizeReward::new()
                        .with_gamma(layers.reward_gamma)
                        .with_epsilon(layers.epsilon)
                };
                // The observation normalizer is generic over the env it sits on, so each nesting
                // instantiates it at a different `V` — hence a per-arm constructor rather than one
                // shared closure.
                match (layers.obs, layers.reward) {
                    (false, true) => Stack::Reward(WrappedVectorEnv::new(tapped(base), reward())),
                    (true, false) => Stack::Obs(WrappedVectorEnv::new(
                        base,
                        VectorNormalizeObservation::<SyncVectorEnv<E>>::new()
                            .with_epsilon(layers.epsilon),
                    )),
                    // Reward normalization closest to the env, observation normalization
                    // outermost — gymnasium's documented stack order, composed via `wrap`.
                    (true, true) => Stack::Both(
                        WrappedVectorEnv::new(tapped(base), reward()).wrap(
                            VectorNormalizeObservation::<RewardOnly<E>>::new()
                                .with_epsilon(layers.epsilon),
                        ),
                    ),
                    (false, false) => unreachable!("guarded by NormLayers::any"),
                }
            }
            _ => Stack::Plain(base),
        };
        Ok(Self {
            stack,
            num_lanes,
            obs_dim,
        })
    }

    /// Step the stack with an already-batched action tensor. `VectorEnv::step` is qualified
    /// because [`WrappedVectorEnv`]'s inherent `step` shadows the trait method and returns the
    /// INNER env's step type.
    fn step_all(&mut self, actions: E::ActionTensorLike) -> crate::Result<Vec<SweepRow>> {
        let (num_lanes, obs_dim) = (self.num_lanes, self.obs_dim);
        with_stack!(&mut self.stack, env => {
            sweep_rows(VectorEnv::step(env, actions), num_lanes, obs_dim)
        })
    }

    /// Full (unmasked) reset of every lane.
    fn reset_all(&mut self) -> crate::Result<Vec<Vec<f32>>> {
        let (num_lanes, obs_dim) = (self.num_lanes, self.obs_dim);
        let observations = with_stack!(&mut self.stack, env => {
            VectorEnv::reset(env, VectorResetOptions::new()).map(|reset| reset.observations)
        })
        .map_err(toolkit::env_error)?;
        observation_rows(&observations, num_lanes, obs_dim)
    }

    /// Masked (cap-truncation) reset, refused when the mask selects a lane the most recent sweep
    /// already autoreset: on the bare stack through the substrate's own
    /// [`SyncVectorEnv::reset_checked`]; on a wrapped stack the wrapper hooks must still run (the
    /// reward normalizer zeroes exactly the masked lanes' accumulators in `wrap_reset_return`),
    /// so the identical refusal is enforced against the base env's
    /// [`SyncVectorEnv::autoreset_last_step`] bookkeeping — the substrate's other documented door
    /// for exactly this invariant — before the wrapped reset dispatches.
    fn reset_masked(&mut self, mask: &[bool]) -> crate::Result<Vec<Vec<f32>>> {
        let (num_lanes, obs_dim) = (self.num_lanes, self.obs_dim);
        let options = masked_reset_options(mask);
        let observations = match &mut self.stack {
            Stack::Plain(env) => {
                env.reset_checked(options)
                    .map_err(toolkit::env_error)?
                    .observations
            }
            Stack::Reward(env) => {
                guard_masked_reset(&env.env.env, mask)?;
                VectorEnv::reset(env, options)
                    .map_err(toolkit::env_error)?
                    .observations
            }
            Stack::Obs(env) => {
                guard_masked_reset(&env.env, mask)?;
                VectorEnv::reset(env, options)
                    .map_err(toolkit::env_error)?
                    .observations
            }
            Stack::Both(env) => {
                guard_masked_reset(&env.env.env.env, mask)?;
                VectorEnv::reset(env, options)
                    .map_err(toolkit::env_error)?
                    .observations
            }
        };
        observation_rows(&observations, num_lanes, obs_dim)
    }

    /// The last sweep's raw rewards, recorded by the [`RawRewardTap`] under the reward layer;
    /// `None` when no reward layer rescales the rows.
    #[must_use]
    fn raw_rewards(&self) -> Option<&[f32]> {
        match &self.stack {
            Stack::Plain(_) | Stack::Obs(_) => None,
            Stack::Reward(env) => Some(&env.env.wrapper.rewards),
            Stack::Both(env) => Some(&env.env.env.wrapper.rewards),
        }
    }

    /// Live-layer capture through the nesting: each arm's wrapper(s) are reached through
    /// [`WrappedVectorEnv`]'s public `wrapper`/`env` fields — the outermost layer's wrapper is
    /// `env.wrapper`, and `Both`'s inner reward layer is one level down at `env.env.wrapper`.
    #[must_use]
    fn norm_state(&self) -> Option<NormState> {
        match &self.stack {
            Stack::Plain(_) => None,
            Stack::Reward(env) => Some(NormState {
                version: NORM_STATE_VERSION,
                obs: None,
                reward: Some(env.wrapper.state()),
            }),
            Stack::Obs(env) => Some(NormState {
                version: NORM_STATE_VERSION,
                obs: Some(env.wrapper.state()),
                reward: None,
            }),
            Stack::Both(env) => Some(NormState {
                version: NORM_STATE_VERSION,
                obs: Some(env.wrapper.state()),
                reward: Some(env.env.wrapper.state()),
            }),
        }
    }

    fn set_norm_state(&mut self, state: NormState) -> crate::Result<()> {
        state.validate()?;
        // Refused, not defaulted: a snapshot that does not describe this run's layers would
        // otherwise resume with silently restarted statistics.
        let (obs_layer, reward_layer) = match &self.stack {
            Stack::Plain(_) => (false, false),
            Stack::Reward(_) => (false, true),
            Stack::Obs(_) => (true, false),
            Stack::Both(_) => (true, true),
        };
        if state.obs.is_some() != obs_layer || state.reward.is_some() != reward_layer {
            return Err(crate::OniroError::InvalidConfig(format!(
                "normalization state describes (obs: {}, reward: {}) but this run normalizes \
                 (obs: {obs_layer}, reward: {reward_layer})",
                state.obs.is_some(),
                state.reward.is_some(),
            )));
        }
        // Installs go through gymnasium's WIDTH-CHECKED doors (`set_state_checked` against
        // `num_lanes`/`obs_dim`): on a fresh wrapper (this runs BEFORE `reset_all`) the plain
        // `set_state` width guards are vacuous — the reward guard only fires once
        // `discounted_returns` is already non-empty, and the observation guard only fires once
        // `mean` is already established — so a wrong-width blob must be refused at load time
        // rather than fail (or silently misalign lanes/dimensions) once the wrapper first sees a
        // real batch.
        match (&mut self.stack, state.obs, state.reward) {
            (Stack::Plain(_), _, _) => Err(crate::OniroError::InvalidConfig(
                "this lane set carries no normalization layers, so no normalization state can be \
                 installed"
                    .to_string(),
            )),
            (Stack::Reward(env), _, Some(reward)) => env
                .wrapper
                .set_state_checked(reward, self.num_lanes)
                .map_err(toolkit::env_error),
            (Stack::Obs(env), Some(obs), _) => env
                .wrapper
                .set_state_checked(obs, self.obs_dim)
                .map_err(toolkit::env_error),
            (Stack::Both(env), Some(obs), Some(reward)) => {
                // Two sequential installs (reward at `env.env.wrapper`, obs at `env.wrapper`)
                // remain in the stacked shape, so the manual rollback survives too: both live
                // wrappers must be restored if the second setter ever rejects after the first
                // has committed.
                let previous_reward = env.env.wrapper.state();
                let previous_obs = env.wrapper.state();
                if let Err(error) = env.env.wrapper.set_state_checked(reward, self.num_lanes) {
                    // Upstream currently validates before assignment, but restore defensively in
                    // case a future fallible check is added after mutation.
                    env.env
                        .wrapper
                        .set_state(previous_reward)
                        .map_err(toolkit::env_error)?;
                    return Err(toolkit::env_error(error));
                }
                #[cfg(test)]
                let obs_install =
                    if FAIL_BOTH_OBSERVATION_INSTALL.with(|failure| failure.replace(false)) {
                        Err(gymnasium::GymnasiumError::ValueError(
                            "injected Both-layer observation install failure".to_string(),
                        ))
                    } else {
                        env.wrapper.set_state_checked(obs, self.obs_dim)
                    };
                #[cfg(not(test))]
                let obs_install = env.wrapper.set_state_checked(obs, self.obs_dim);

                if let Err(error) = obs_install {
                    env.env
                        .wrapper
                        .set_state(previous_reward)
                        .map_err(toolkit::env_error)?;
                    env.wrapper
                        .set_state(previous_obs)
                        .map_err(toolkit::env_error)?;
                    return Err(toolkit::env_error(error));
                }
                Ok(())
            }
            _ => Err(crate::OniroError::InvalidConfig(
                "normalization state does not match the lane stack".to_string(),
            )),
        }
    }
}

/// The wrapped arms' counterpart of [`SyncVectorEnv::reset_checked`]: refuse a cap-truncation
/// mask that selects a lane the most recent sweep already autoreset, per the base env's own
/// [`SyncVectorEnv::autoreset_last_step`] bookkeeping (which the substrate exposes for exactly
/// this caller-held invariant). Resetting such a lane again would draw a second time from that
/// env's RNG — an order the per-lane loop never produces.
fn guard_masked_reset<E: GymLaneEnv>(base: &SyncVectorEnv<E>, mask: &[bool]) -> crate::Result<()> {
    if let Some(lane) = mask
        .iter()
        .zip(base.autoreset_last_step())
        .position(|(&selected, &autoreset)| selected && autoreset)
    {
        return Err(crate::OniroError::Component(format!(
            "reset_masked selects lane {lane}, which the previous sweep already autoreset; \
             resetting it again would double-reset the fresh episode (a collector \
             bookkeeping bug — the mask may only select lanes the collector's own cap cut)"
        )));
    }
    Ok(())
}

/// Turn one vector step return into per-lane [`SweepRow`]s.
///
/// The `SameStep` contract is what makes this a two-line rule: `observations` always carries the
/// row that feeds the next forward (the reset observation on a done lane), and
/// `final_observations` — a full-width batch that falls back to `observations` on lanes that did
/// not end — carries the pre-reset observation for the lanes `final_observation_mask` selects.
fn sweep_rows<V>(
    step: gymnasium::GymnasiumResult<VectorStepReturn<V>>,
    num_lanes: usize,
    obs_dim: usize,
) -> crate::Result<Vec<SweepRow>>
where
    V: VectorEnv<BatchedTensorLike = Observation, RewardType = f32>,
{
    let step = step.map_err(toolkit::env_error)?;
    let next = observation_rows(&step.observations, num_lanes, obs_dim)?;
    let finals = step
        .final_observations
        .as_ref()
        .map(|observations| observation_rows(observations, num_lanes, obs_dim))
        .transpose()?;
    let mut rows = Vec::with_capacity(num_lanes);
    for (lane, next_observation) in next.into_iter().enumerate() {
        let ended = step.final_observation_mask[lane];
        let step_observation = if ended {
            finals.as_ref().ok_or_else(|| {
                crate::OniroError::Component(format!(
                    "lane {lane} reports a final observation but the step return carries none"
                ))
            })?[lane]
                .clone()
        } else {
            // Same ownership contract as native lanes: one extra observation allocation per row,
            // explicitly priced by browser memory admission.
            next_observation.clone()
        };
        rows.push(SweepRow {
            step_observation,
            next_observation,
            reward: step.rewards[lane],
            terminated: step.terminations[lane],
            truncated: step.truncations[lane],
        });
    }
    Ok(rows)
}

/// Split a `[num_lanes, obs_dim]` batched observation into per-lane f32 rows, through the same
/// contiguous-slice path the scalar wrappers use (`toolkit::env::obs_vec`).
fn observation_rows(
    observations: &Observation,
    num_lanes: usize,
    obs_dim: usize,
) -> crate::Result<Vec<Vec<f32>>> {
    let values = observations.as_slice_memory_order().ok_or_else(|| {
        crate::OniroError::Component("batched observation is not contiguous".to_string())
    })?;
    if values.len() != num_lanes * obs_dim {
        return Err(crate::OniroError::Component(format!(
            "batched observation has {} value(s), expected {num_lanes} x {obs_dim}",
            values.len()
        )));
    }
    Ok(values.chunks(obs_dim).map(<[f32]>::to_vec).collect())
}

/// The masked-reset options for a sweep's capped lanes.
#[must_use]
fn masked_reset_options(mask: &[bool]) -> VectorResetOptions {
    VectorResetOptions::new().with_reset_mask(mask.to_vec())
}

/// Keep only the masked lanes' observations (the rest are the vector env's cached last
/// observations, which the caller must not mistake for a reset).
#[must_use]
fn select_masked(rows: Vec<Vec<f32>>, mask: &[bool]) -> Vec<Option<Vec<f32>>> {
    rows.into_iter()
        .zip(mask)
        .map(|(row, reset)| reset.then_some(row))
        .collect()
}

/// Gym lanes over a DISCRETE-action gymnasium env.
struct GymDiscreteLanesState<Inner> {
    inner: Inner,
    n_actions: usize,
}

type GymDiscreteLanes<E> = GymDiscreteLanesState<GymLanes<E>>;

impl<E> GymDiscreteLanesState<GymLanes<E>>
where
    E: GymLaneEnv
        + Env<ActionDType = usize, ActionTensorLike = DiscreteAction, ActionSpace = DiscreteSpace>,
{
    fn try_new(envs: Vec<E>, norm: Option<NormLayers>) -> crate::Result<Self> {
        let n_actions = {
            let first = envs.first().ok_or_else(|| {
                crate::OniroError::InvalidConfig("a lane set needs at least one env".to_string())
            })?;
            let space = first.action_space();
            space.end() - space.start()
        };
        Ok(Self {
            inner: GymLanes::try_new(envs, norm)?,
            n_actions,
        })
    }
}

impl<E> LaneBackend<Discrete> for GymDiscreteLanesState<GymLanes<E>>
where
    E: GymLaneEnv
        + Env<ActionDType = usize, ActionTensorLike = DiscreteAction, ActionSpace = DiscreteSpace>,
{
    fn num_lanes(&self) -> usize {
        self.inner.num_lanes
    }

    fn obs_dim(&self) -> usize {
        self.inner.obs_dim
    }

    fn space_meta(&self) -> usize {
        self.n_actions
    }

    fn reset_all(&mut self) -> crate::Result<Vec<Vec<f32>>> {
        self.inner.reset_all()
    }

    fn step_all(&mut self, actions: &[usize]) -> crate::Result<Vec<SweepRow>> {
        // A `DiscreteSpace` action is a 1-element tensor, so the batch is `[num_lanes, 1]`.
        let batched: DiscreteAction =
            TensorLike::from_shape_vec(&[self.inner.num_lanes, 1], actions.to_vec())
                .map_err(toolkit::env_error)?;
        self.inner.step_all(batched)
    }

    fn reset_masked(&mut self, mask: &[bool]) -> crate::Result<Vec<Option<Vec<f32>>>> {
        let rows = self.inner.reset_masked(mask)?;
        Ok(select_masked(rows, mask))
    }

    fn raw_rewards(&self) -> Option<&[f32]> {
        self.inner.raw_rewards()
    }

    fn norm_state(&self) -> Option<NormState> {
        self.inner.norm_state()
    }

    fn set_norm_state(&mut self, state: NormState) -> crate::Result<()> {
        self.inner.set_norm_state(state)
    }
}

/// Gym lanes over a CONTINUOUS-action gymnasium env.
struct GymContinuousLanesState<Inner> {
    inner: Inner,
    act_dim: usize,
    action_low: Vec<f32>,
    action_high: Vec<f32>,
}

type GymContinuousLanes<E> = GymContinuousLanesState<GymLanes<E>>;

impl<E> GymContinuousLanesState<GymLanes<E>>
where
    E: GymLaneEnv
        + Env<ActionDType = f32, ActionTensorLike = ContinuousAction, ActionSpace = BoxSpace<f32>>,
{
    fn try_new(envs: Vec<E>, norm: Option<NormLayers>) -> crate::Result<Self> {
        let (act_dim, action_low, action_high) = {
            let first = envs.first().ok_or_else(|| {
                crate::OniroError::InvalidConfig("a lane set needs at least one env".to_string())
            })?;
            let space = first.action_space();
            let act_dim: usize = space.shape().iter().product();
            let (low, high) = match space.bounds() {
                BoxBounds::Identical((low, high)) => (vec![*low; act_dim], vec![*high; act_dim]),
                BoxBounds::Independent(pairs) => pairs.iter().copied().unzip(),
            };
            (act_dim, low, high)
        };
        Ok(Self {
            inner: GymLanes::try_new(envs, norm)?,
            act_dim,
            action_low,
            action_high,
        })
    }
}

impl<E> LaneBackend<Continuous> for GymContinuousLanesState<GymLanes<E>>
where
    E: GymLaneEnv
        + Env<ActionDType = f32, ActionTensorLike = ContinuousAction, ActionSpace = BoxSpace<f32>>,
{
    fn num_lanes(&self) -> usize {
        self.inner.num_lanes
    }

    fn obs_dim(&self) -> usize {
        self.inner.obs_dim
    }

    fn space_meta(&self) -> ContinuousHostMeta {
        ContinuousHostMeta::new(
            self.act_dim,
            self.action_low.clone(),
            self.action_high.clone(),
        )
    }

    fn reset_all(&mut self) -> crate::Result<Vec<Vec<f32>>> {
        self.inner.reset_all()
    }

    fn step_all(&mut self, actions: &[Vec<f32>]) -> crate::Result<Vec<SweepRow>> {
        let mut values = Vec::with_capacity(self.inner.num_lanes * self.act_dim);
        for (lane, action) in actions.iter().enumerate() {
            if action.len() != self.act_dim {
                return Err(crate::OniroError::Component(format!(
                    "lane {lane} action must have {} dimension(s), got {}",
                    self.act_dim,
                    action.len()
                )));
            }
            values.extend_from_slice(action);
        }
        let batched: ContinuousAction =
            TensorLike::from_shape_vec(&[self.inner.num_lanes, self.act_dim], values)
                .map_err(toolkit::env_error)?;
        self.inner.step_all(batched)
    }

    fn reset_masked(&mut self, mask: &[bool]) -> crate::Result<Vec<Option<Vec<f32>>>> {
        let rows = self.inner.reset_masked(mask)?;
        Ok(select_masked(rows, mask))
    }

    fn raw_rewards(&self) -> Option<&[f32]> {
        self.inner.raw_rewards()
    }

    fn norm_state(&self) -> Option<NormState> {
        self.inner.norm_state()
    }

    fn set_norm_state(&mut self, state: NormState) -> crate::Result<()> {
        self.inner.set_norm_state(state)
    }
}

#[cfg(test)]
#[path = "lanes/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "lanes/native_contract_tests.rs"]
mod native_contract_tests;
