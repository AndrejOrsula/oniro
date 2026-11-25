//! REINFORCE **collection**: the vectorized exactly-`count` episode sweep, the single-env episode
//! roll, and the behavioural-curriculum snapshot loop.
//!
//! The trainer owns construction, evaluation, and generic run drivers. This module owns episode
//! collection and `PolicySnapshot`, the frozen-policy producer used by world-model replay.

use rand::SeedableRng;
use rand::rngs::StdRng;

use crate::toolkit::distributions;
use crate::toolkit::env::DiscreteEnv;
use crate::toolkit::smoothness::ActionMeasurements;

use crate::space::{ActionSpace, Discrete};

use crate::toolkit::backend::Device;
use crate::toolkit::lanes::{Lanes, SweepRow};
use crate::toolkit::nets::PolicyNet;
use crate::toolkit::replay::Policy;

use super::trainer::{EpisodeGen, ReinforceConfig, ReinforceGen};
use crate::runtime::RuntimeContext;
use crate::space::EnvFor;
use crate::toolkit::{backend, transitions};
use crate::validation;
use std::mem;

// --- policy snapshots ---

/// A frozen policy captured during REINFORCE training.
///
/// Acts *stochastically* (samples the policy), so exploration falls out of the snapshot's own
/// entropy: early snapshots are near-uniform (≈ random, fast failures), late ones are peaked (long
/// balanced runs that eventually slip). Pooling a spread of these gives the world-model buffer the
/// full reachable distribution — balanced horizons *and* the approach to a fall.
#[derive(Debug)]
pub struct PolicySnapshot {
    /// The policy without autodiff, converted once when the snapshot is taken.
    policy: PolicyNet,
    /// The device without autodiff, for the observations the policy is fed.
    device: Device,
}

impl PolicySnapshot {
    fn new(policy: &PolicyNet, device: &Device) -> Self {
        use burn::module::Module;
        Self {
            policy: policy.clone().valid(),
            device: backend::inference_device(device),
        }
    }
}

impl Policy for PolicySnapshot {
    /// Sample an action for one observation (same stochastic rule as the live
    /// `Reinforce` agent, minus the autodiff graph). Neither the parameters nor the input carry
    /// autodiff: every Autodiff op registers a graph step that only `backward` frees, and prefill
    /// runs none.
    fn act(&self, observation: &[f32], rng: &mut StdRng) -> crate::Result<usize> {
        use burn::tensor::{Tensor, TensorData, activation};

        let input = Tensor::<2>::from_data(
            TensorData::new(observation.to_vec(), [1, observation.len()]),
            &self.device,
        );
        let probabilities = backend::host_vec::<f32, _, _>(
            activation::softmax(self.policy.forward(input), 1),
            "policy probabilities export to host",
        )?;
        validation::validate_policy_values(&probabilities, "REINFORCE snapshot")?;
        Ok(distributions::sample_categorical(&probabilities, rng))
    }
}

impl<S: ActionSpace> ReinforceGen<S> {
    /// Collect EXACTLY `count` complete episodes from N lanes stepped IN PARALLEL — ONE batched
    /// forward per step for all N, then ONE [`crate::lanes_support::Lanes::step_all`] sweep. Reset-per-collect: all N are
    /// reset at the start of the call and a lane that ends is auto-reset within its own turn of the
    /// sweep (`SameStep`); the collector's own `max_episode_steps` cap — a boundary the env never
    /// reports — is executed as ONE masked reset after the sweep's bookkeeping. The N per-step
    /// action draws happen in lane order, off the PRE-sweep policy parameters.
    ///
    /// PER-LANE QUOTAS. Lane `i` contributes its first `count / N` episodes, plus one more when
    /// `i < count % N`, in completion order. Stopping on a fixed per-lane episode count, not on the
    /// first `count` episodes to finish, keeps the batch an unbiased sample of the policy's
    /// episodes: the first episodes to finish across lanes are disproportionately short ones. A
    /// batched sweep cannot skip lanes, so a lane past its quota keeps stepping until every quota is
    /// met and its further episodes are discarded (their actions still draw from `rng`).
    ///
    /// The returned mean is in raw environment units: under a reward-normalization layer the
    /// stored episode rewards are the normalized training signal, and the returns are summed from
    /// [`crate::lanes_support::Lanes::reported_rewards`].
    pub(super) fn collect_episodes_vectorized(
        &self,
        lanes: &mut Lanes<S>,
        count: usize,
        rng: &mut StdRng,
        mut measurements: Option<&mut ActionMeasurements>,
    ) -> crate::Result<(Vec<EpisodeGen<S>>, f32)> {
        let n = lanes.num_lanes();
        if let Some(measurements) = measurements.as_mut() {
            for lane in 0..n {
                measurements.flush_lane(lane)?;
            }
        }
        let mut obs: Vec<Vec<f32>> = lanes.reset_all()?;
        let mut cur: Vec<EpisodeGen<S>> = (0..n).map(|_| EpisodeGen::default()).collect();
        let mut ret_acc = vec![0.0f32; n];
        let mut steps = vec![0usize; n];
        let mut done: Vec<EpisodeGen<S>> = Vec::with_capacity(count);
        let mut total_return = 0.0f32;
        let quota = |lane: usize| count / n + usize::from(lane < count % n);
        let mut kept = vec![0usize; n];
        loop {
            // Pass 1 — ascending-lane policy draws off the PRE-sweep parameters (buffered: a batched
            // sweep cannot interleave a draw between two lanes' steps).
            let (params, width) = self.learner.params_batch(&obs)?;
            let mut actions: Vec<S::Act> = Vec::with_capacity(n);
            for i in 0..n {
                let env_action = S::sample_row(
                    self.learner.cfg(),
                    &params[i * width..(i + 1) * width],
                    rng,
                    &mut cur[i].act,
                )
                .action;
                cur[i].obs.extend_from_slice(&obs[i]);
                actions.push(env_action);
            }
            // Pass 2 — ONE sweep: every lane stepped in ascending order, an env-reported boundary
            // auto-reset inside that lane's turn.
            let rows = lanes.step_all(&actions)?;
            let env_rewards = lanes.reported_rewards(&rows)?;
            // Pass 3 — ascending-lane bookkeeping. `cap_reset[i]` marks a lane the COLLECTOR's step
            // cap cut while the env reported no boundary of its own: the only lanes the sweep left
            // un-reset, and the only ones `reset_masked` may select.
            let mut cap_reset = vec![false; n];
            for (i, row) in rows.into_iter().enumerate() {
                let SweepRow {
                    next_observation,
                    reward,
                    terminated,
                    truncated,
                    ..
                } = row;
                cur[i].rewards.push(reward);
                ret_acc[i] += env_rewards[i];
                steps[i] += 1;
                let capped = steps[i] >= self.max_episode_steps;
                if let Some(measurements) = measurements.as_mut() {
                    measurements.record(
                        i,
                        &S::measurement_values(&actions[i])?,
                        terminated || truncated || capped,
                    )?;
                }
                if terminated || truncated || capped {
                    let episode = mem::take(&mut cur[i]);
                    if kept[i] < quota(i) {
                        kept[i] += 1;
                        done.push(episode);
                        total_return += ret_acc[i];
                    }
                    ret_acc[i] = 0.0;
                    steps[i] = 0;
                    cap_reset[i] = !terminated && !truncated;
                }
                obs[i] = next_observation;
            }
            // ONE masked reset for the cap-truncated lanes (a no-op when none were cut).
            for (i, observation) in lanes.reset_masked(&cap_reset)?.into_iter().enumerate() {
                if let Some(observation) = observation {
                    obs[i] = observation;
                }
            }
            // The quotas sum to `count`, so this is every lane at its quota.
            if done.len() >= count {
                break;
            }
        }
        let mean_return = total_return / done.len().max(1) as f32;
        Ok((done, mean_return))
    }

    /// Roll ONE episode on the persistent `env` (reset at the episode start); returns the episode
    /// (raw stored actions) and its RAW undiscounted return. One action draw per step, via the seam
    /// sampler (categorical for discrete, per-dim Gaussian for continuous).
    pub(super) fn collect_episode<E: EnvFor<S>>(
        &self,
        env: &mut E,
        rng: &mut StdRng,
        mut measurements: Option<&mut ActionMeasurements>,
    ) -> crate::Result<(EpisodeGen<S>, f32)> {
        if let Some(measurements) = measurements.as_mut() {
            measurements.flush_lane(0)?;
        }
        let mut obs = env.reset()?;
        let obs_dim = S::obs_dim(self.learner.cfg());
        let mut ep = EpisodeGen::default();
        let mut ret = 0.0f32;
        for index in 0..self.max_episode_steps {
            let (params, width) = self.learner.params(&obs)?;
            let env_action =
                S::sample_row(self.learner.cfg(), &params[0..width], rng, &mut ep.act).action;
            ep.obs.extend_from_slice(&obs);
            let step = env.step(&env_action)?;
            transitions::count(1);
            validation::validate_observation_width(
                &step.observation,
                obs_dim,
                format_args!("episode step {index}"),
            )?;
            if let Some(measurements) = measurements.as_mut() {
                measurements.record(
                    0,
                    &S::measurement_values(&env_action)?,
                    step.terminated || step.truncated || index + 1 >= self.max_episode_steps,
                )?;
            }
            ep.rewards.push(step.reward);
            ret += step.reward;
            if step.terminated || step.truncated {
                break;
            }
            obs = step.observation;
        }
        Ok((ep, ret))
    }
}

/// Train REINFORCE on `make_env` and capture `snapshot_count` evenly-spaced policy snapshots.
///
/// The snapshots run from an early near-untrained one through the final policy and form the
/// behavioural curriculum used to fill the world-model replay buffer. Deterministic for a fixed
/// [`ReinforceConfig::seed`]; like [`super::train_reinforce`] it touches the process-global
/// Flex init RNG, so run it serially when reproducibility matters.
///
/// It runs its own training loop so it can snapshot the policy at chosen iterations, which the
/// shared training driver does not model.
///
/// `snapshot_count` must be in `1..=config.iterations` (one training iteration per snapshot). It
/// comes STRAIGHT from the user's `[world_model] snapshot_count` — whose `#[param(range(1..=50))]`
/// only feeds the JSON schema, and which `RunConfig::validate` does not inspect — so an out-of-range
/// value is reported as `InvalidConfig` rather than aborting the process on a bare `assert!`.
///
/// # Errors
///
/// Returns an invalid-config error if `config` fails validation or `snapshot_count` is outside
/// `1..=config.iterations`, [`crate::OniroError::Busy`] if another run holds the process-wide
/// runtime lease, and an error if an environment, the learner or a training step fails.
pub fn collect_policy_snapshots<E, F>(
    config: &ReinforceConfig,
    snapshot_count: usize,
    make_env: &F,
) -> crate::Result<Vec<PolicySnapshot>>
where
    E: DiscreteEnv,
    F: Fn(u64) -> crate::Result<E>,
{
    // Invalid caller input is deterministic even if another valid run owns the process lease.
    // This preflight is pure and is repeated by the admitted path because root orchestration calls
    // that path directly under its own context.
    validate_policy_snapshot_request(config, snapshot_count)?;
    // The runtime context holds the process-wide runtime lease — see
    // [`crate::reinforce::train_reinforce`]. Admission stays after the preflight above, preserving
    // error precedence.
    RuntimeContext::admit_family_training(config.seed, || {
        collect_policy_snapshots_admitted(config, snapshot_count, make_env, None)
    })
}

fn validate_policy_snapshot_request(
    config: &ReinforceConfig,
    snapshot_count: usize,
) -> crate::Result<()> {
    config.validate()?;
    if snapshot_count == 0 {
        return Err(crate::OniroError::InvalidConfig(
            "world_model.snapshot_count must be >= 1 (need at least one snapshot)".to_string(),
        ));
    }
    if config.iterations < snapshot_count {
        return Err(crate::OniroError::InvalidConfig(format!(
            "world_model.snapshot_count ({snapshot_count}) must be <= the curriculum's REINFORCE \
             iterations ({}) — need at least one training iteration per snapshot",
            config.iterations,
        )));
    }
    Ok(())
}

/// Measured snapshot training borrows its owner's interval. If collection, reset or measurement
/// fails, that owner must discard the interval instead of reporting partial success.
pub(crate) fn collect_policy_snapshots_admitted<E, F>(
    config: &ReinforceConfig,
    snapshot_count: usize,
    make_env: &F,
    measurements: Option<&mut ActionMeasurements>,
) -> crate::Result<Vec<PolicySnapshot>>
where
    E: DiscreteEnv,
    F: Fn(u64) -> crate::Result<E>,
{
    collect_policy_snapshots_updating(
        config,
        snapshot_count,
        make_env,
        measurements,
        |agent, episodes| agent.learner.update(episodes),
    )
}

/// The snapshot loop with its learner update passed in, so a test can make the update fail.
fn collect_policy_snapshots_updating<E, F, U>(
    config: &ReinforceConfig,
    snapshot_count: usize,
    make_env: &F,
    mut measurements: Option<&mut ActionMeasurements>,
    mut update: U,
) -> crate::Result<Vec<PolicySnapshot>>
where
    E: DiscreteEnv,
    F: Fn(u64) -> crate::Result<E>,
    U: FnMut(&mut ReinforceGen<Discrete>, &[EpisodeGen<Discrete>]) -> crate::Result<f32>,
{
    // Checked before any env/backend work, so a bad `[world_model]`/`[train]` value costs nothing.
    // `iterations >= 1` (from `validate`) is also what keeps the `iterations - 1` spacing below from
    // underflowing.
    validate_policy_snapshot_request(config, snapshot_count)?;
    let device = backend::device();
    // `seed + 1`, apart from the action RNG at `seed` (see `crate::reinforce::reinforce_run_gen`).
    let mut env = make_env(validation::wrapping_seed(config.seed, 1)?)?;
    let (obs_dim, n_actions) = (env.obs_dim(), env.n_actions());
    device.seed(config.seed); // seed weight init BEFORE constructing the agent

    let mut agent =
        ReinforceGen::<Discrete>::try_new(&config.hyper(), obs_dim, n_actions, &device)?;
    let mut rng = StdRng::seed_from_u64(config.seed);

    // Snapshot iterations: evenly spaced over training, inclusive of the first
    // update (k=0) and the final policy (k=count-1).
    let snapshot_at: Vec<usize> = (0..snapshot_count)
        .map(|k| {
            if snapshot_count == 1 {
                config.iterations - 1
            } else {
                k * (config.iterations - 1) / (snapshot_count - 1)
            }
        })
        .collect();

    let mut snapshots = Vec::with_capacity(snapshot_count);
    for iteration in 0..config.iterations {
        let mut episodes = Vec::with_capacity(config.episodes_per_update);
        for _ in 0..config.episodes_per_update {
            let (ep, _ret) =
                agent.collect_episode(&mut env, &mut rng, measurements.as_deref_mut())?;
            episodes.push(ep);
        }
        update(&mut agent, &episodes)
            .map_err(|error| error.at_phase(crate::TrainerPhase::UpdateActorValuePlanner))?;
        if snapshot_at.contains(&iteration) {
            snapshots.push(PolicySnapshot::new(agent.learner.policy(), &device));
        }
    }
    if let Some(measurements) = measurements {
        measurements.flush_lane(0)?;
    }
    Ok(snapshots)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::toolkit::env::{CartPole, DiscreteEnv, EnvStep};
    use crate::toolkit::nets::PolicyNet;
    use crate::toolkit::replay;
    use crate::toolkit::replay::Policy;
    use burn::module::{Module, ModuleMapper, Param};
    use burn::store::{ModuleSnapshot, SafetensorsStore};
    use burn::tensor::{Tensor, TensorData, activation};
    use rand::{RngExt, SeedableRng};
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;

    struct SnapshotEnv {
        episode: usize,
        step: usize,
        actions: Rc<RefCell<Vec<usize>>>,
    }

    impl DiscreteEnv for SnapshotEnv {
        fn obs_dim(&self) -> usize {
            1
        }
        fn n_actions(&self) -> usize {
            2
        }
        fn reset(&mut self) -> crate::Result<Vec<f32>> {
            self.episode += 1;
            self.step = 0;
            Ok(vec![0.0])
        }
        fn step(&mut self, action: usize) -> crate::Result<EnvStep> {
            self.actions.borrow_mut().push(action);
            self.step += 1;
            let terminated = self.episode == 1 && self.step == 2;
            let truncated = self.episode == 2 && self.step == 3;
            Ok(EnvStep {
                observation: vec![self.step as f32],
                reward: if action == 0 { 1.0 } else { -1.0 },
                terminated,
                truncated,
            })
        }
    }

    struct FailingSnapshotEnv;
    impl DiscreteEnv for FailingSnapshotEnv {
        fn obs_dim(&self) -> usize {
            1
        }
        fn n_actions(&self) -> usize {
            2
        }
        fn reset(&mut self) -> crate::Result<Vec<f32>> {
            Ok(vec![0.0])
        }
        fn step(&mut self, _action: usize) -> crate::Result<EnvStep> {
            Err(crate::OniroError::Component("snapshot step failed".into()))
        }
    }

    #[must_use]
    fn snapshot_config() -> ReinforceConfig {
        ReinforceConfig {
            seed: 0xd2ea_2026,
            iterations: 2,
            episodes_per_update: 1,
            max_episode_steps: 3,
            hidden: 8,
            ..ReinforceConfig::default()
        }
    }

    #[test]
    fn a_failed_update_is_returned_and_stops_the_snapshot_loop() {
        let _guard = crate::test_rng_guard();
        let updates = Cell::new(0);
        let make_env = |seed: u64| CartPole::try_new(seed);
        let result = collect_policy_snapshots_updating(
            &snapshot_config(),
            2,
            &make_env,
            None,
            |_agent, _episodes| {
                updates.set(updates.get() + 1);
                Err(crate::OniroError::Component("update refused".into()))
            },
        );
        let Err(error) = result else {
            panic!("a failed update must not produce snapshots");
        };
        assert_eq!(updates.get(), 1, "the loop must stop at the first failure");
        assert!(
            matches!(
                &error,
                crate::OniroError::Phase {
                    phase: crate::TrainerPhase::UpdateActorValuePlanner,
                    error: inner,
                } if matches!(
                    &**inner,
                    crate::OniroError::Component(message) if message == "update refused"
                )
            ),
            "the error must keep the update failure and name the update phase: {error:?}"
        );
    }

    /// Serialized parameters of a policy snapshot.
    #[derive(Debug, PartialEq)]
    struct ParameterRecord {
        /// Safetensors header describing the tensor layouts.
        header: serde_json::Value,
        /// Safetensors payload containing the raw parameter bytes.
        bytes: Vec<u8>,
    }

    #[must_use]
    fn parameter_record(snapshot: &PolicySnapshot) -> ParameterRecord {
        let mut store = SafetensorsStore::from_bytes(None);
        snapshot
            .policy
            .save_into(&mut store)
            .expect("policy serialization succeeds");
        let bytes = store.get_bytes().expect("policy bytes are available");
        let header_len =
            u64::from_le_bytes(bytes[..8].try_into().expect("the conversion fits")) as usize;
        let header = serde_json::from_slice(&bytes[8..8 + header_len])
            .expect("safetensors metadata is valid JSON");
        ParameterRecord {
            header,
            bytes: bytes[8 + header_len..].to_vec(),
        }
    }

    /// Match the deterministic finite weights used by the REINFORCE overflow regression: the
    /// finite `f32::MAX` observation overflows both hidden activations and both action logits.
    struct ExtremePolicyParams;

    impl ModuleMapper for ExtremePolicyParams {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            let (id, tensor, mapper) = param.consume();
            let dims = tensor.dims();
            let value: f32 = match dims.as_slice() {
                [1, 8] => 2.0,  // fc1 weight
                [8, 2] => 1.0,  // fc2 weight
                [8 | 2] => 0.0, // fc1/fc2 biases
                other => panic!("unexpected policy parameter shape {other:?}"),
            };
            assert!(value.is_finite(), "fixture source parameters are finite");
            let device = tensor.device();
            Param::from_mapped_value(id, Tensor::full(dims, value, &device), mapper)
        }
    }

    struct ExtremeObservationCurriculumEnv {
        steps: Rc<Cell<usize>>,
    }

    impl DiscreteEnv for ExtremeObservationCurriculumEnv {
        fn obs_dim(&self) -> usize {
            1
        }

        fn n_actions(&self) -> usize {
            2
        }

        fn reset(&mut self) -> crate::Result<Vec<f32>> {
            Ok(vec![f32::MAX])
        }

        fn step(&mut self, _action: usize) -> crate::Result<EnvStep> {
            self.steps.set(self.steps.get() + 1);
            Ok(EnvStep {
                observation: vec![f32::MAX],
                reward: 0.0,
                terminated: true,
                truncated: false,
            })
        }
    }

    #[test]
    fn snapshot_curriculum_rejects_non_finite_probabilities_before_sampling_or_stepping() {
        let _guard = crate::test_rng_guard();
        let device = backend::device();
        let policy = PolicyNet::new(1, 8, 2, &device).map(&mut ExtremePolicyParams);
        let snapshot = PolicySnapshot::new(&policy, &device);

        let parameter_bytes = parameter_record(&snapshot).bytes;
        assert_eq!(parameter_bytes.len() % 4, 0);
        assert!(
            parameter_bytes.chunks_exact(4).all(|bytes| {
                f32::from_le_bytes(bytes.try_into().expect("f32 parameter width")).is_finite()
            }),
            "the source snapshot parameters must all be finite"
        );

        let logits = snapshot
            .policy
            .forward(Tensor::<2>::from_data(
                TensorData::new(vec![f32::MAX], [1, 1]),
                &snapshot.device,
            ))
            .into_data()
            .try_to_vec::<f32>()
            .expect("snapshot logits export");
        assert_eq!(logits, [f32::INFINITY, f32::INFINITY]);
        let probabilities = activation::softmax(
            Tensor::<2>::from_data(TensorData::new(logits, [1, 2]), &snapshot.device),
            1,
        )
        .into_data()
        .try_to_vec::<f32>()
        .expect("snapshot probability export");
        assert!(
            probabilities
                .iter()
                .any(|probability| !probability.is_finite()),
            "the finite source fixture must produce invalid action probabilities"
        );

        let steps = Rc::new(Cell::new(0));
        let mut env = ExtremeObservationCurriculumEnv {
            steps: steps.clone(),
        };
        let mut rng = StdRng::seed_from_u64(0xe17e);
        let mut untouched_rng = StdRng::seed_from_u64(0xe17e);
        let result = replay::collect_curriculum(&[snapshot], &mut env, &mut rng, 1, 1);
        let Err(error) = result else {
            panic!("non-finite snapshot probabilities must abort curriculum collection");
        };

        assert!(
            matches!(&error, crate::OniroError::Component(message) if message.contains("finite") || message.contains("non-finite")),
            "expected typed policy-output failure, got {error}"
        );
        assert_eq!(
            steps.get(),
            0,
            "invalid probabilities must not reach env.step"
        );
        assert_eq!(
            rng.random::<u64>(),
            untouched_rng.random::<u64>(),
            "invalid probabilities must not consume action-selection RNG"
        );
    }

    #[test]
    fn snapshot_tap_preserves_actions_and_all_snapshot_parameters() {
        let _guard = crate::test_rng_guard();
        let config = snapshot_config();
        let actions_off = Rc::new(RefCell::new(Vec::new()));
        let actions_on = Rc::new(RefCell::new(Vec::new()));
        let off_factory = |_: u64| {
            Ok(SnapshotEnv {
                episode: 0,
                step: 0,
                actions: actions_off.clone(),
            })
        };
        let on_factory = |_: u64| {
            Ok(SnapshotEnv {
                episode: 0,
                step: 0,
                actions: actions_on.clone(),
            })
        };

        // Each full pipeline initializes Burn lazily before the next reseed.
        let snapshots_off =
            collect_policy_snapshots_admitted::<SnapshotEnv, _>(&config, 2, &off_factory, None)
                .expect("disabled snapshot training succeeds");
        let mut measurements = ActionMeasurements::try_new(1, None).expect("lane is valid");
        let snapshots_on = collect_policy_snapshots_admitted::<SnapshotEnv, _>(
            &config,
            2,
            &on_factory,
            Some(&mut measurements),
        )
        .expect("measured snapshot training succeeds");
        assert_eq!(*actions_on.borrow(), *actions_off.borrow());
        assert_eq!(snapshots_on.len(), snapshots_off.len());

        for (measured, disabled) in snapshots_on.iter().zip(&snapshots_off) {
            assert_eq!(parameter_record(measured), parameter_record(disabled));
            for seed in 0..8 {
                let mut measured_rng = StdRng::seed_from_u64(seed);
                let mut disabled_rng = StdRng::seed_from_u64(seed);
                assert_eq!(
                    measured
                        .act(&[0.25], &mut measured_rng)
                        .expect("act succeeds"),
                    disabled
                        .act(&[0.25], &mut disabled_rng)
                        .expect("act succeeds"),
                    "snapshot outputs match for seed {seed}"
                );
            }
        }
        let event = measurements.finish(2).expect("snapshot stage closes");
        let values = event.values();
        assert_eq!(values["decisions"], 5.0);
        assert_eq!(
            values["windows"], 2.0,
            "termination and truncation cut traces"
        );
    }

    #[test]
    fn snapshot_tap_propagates_the_original_step_error_for_owner_discard() {
        let _guard = crate::test_rng_guard();
        let config = ReinforceConfig {
            iterations: 1,
            episodes_per_update: 1,
            max_episode_steps: 2,
            hidden: 8,
            ..snapshot_config()
        };
        let factory = |_: u64| Ok(FailingSnapshotEnv);
        let mut measurements = ActionMeasurements::try_new(1, None).expect("lane is valid");
        let result = collect_policy_snapshots_admitted::<FailingSnapshotEnv, _>(
            &config,
            1,
            &factory,
            Some(&mut measurements),
        );
        let Err(error) = result else {
            panic!("the measurement owner must receive the failed stage");
        };
        assert!(
            matches!(error, crate::OniroError::Component(message) if message == "snapshot step failed")
        );
        // The borrowed interval is intentionally not finished or emitted on this error path.
    }

    /// `[world_model] snapshot_count` is user TOML with no enforced bound (`#[param(range(..))]` is
    /// schema metadata, and `RunConfig::validate` never looks at `[world_model]`), so an
    /// out-of-range value must surface as `InvalidConfig` before the run directory and
    /// `config.toml` are written. Both bounds fire before any env/backend work, so no global-RNG
    /// guard is needed here.
    #[test]
    fn out_of_range_snapshot_count_is_rejected() {
        let make_env = |seed| CartPole::try_new(seed);
        let config = ReinforceConfig {
            iterations: 2,
            episodes_per_update: 1,
            max_episode_steps: 5,
            hidden: 8,
            ..ReinforceConfig::default()
        };

        // `let Err(..) else` rather than `expect_err`: `PolicySnapshot` is not `Debug`.
        let Err(zero) = collect_policy_snapshots(&config, 0, &make_env) else {
            panic!("snapshot_count = 0 must be rejected");
        };
        assert!(
            zero.to_string().contains("snapshot_count"),
            "the error must name snapshot_count, got: {zero}"
        );

        let Err(too_many) = collect_policy_snapshots(&config, config.iterations + 1, &make_env)
        else {
            panic!("more snapshots than training iterations must be rejected");
        };
        assert!(
            too_many.to_string().contains("snapshot_count"),
            "the error must name snapshot_count, got: {too_many}"
        );
    }
}
