//! REINFORCE **learner state**: the parameters, the optimiser moments, and the policy-gradient
//! update that consumes them.
//!
//! [`crate::reinforce`] exposes the family facade; trainer, collection, managed, stepper and registry
//! leaves own their respective paths; this module owns the mutable learner. Everything that reads or writes the
//! policy head and the Adam state is here, so a correctness fix to the REINFORCE update rule (the
//! returns-to-go recursion, the per-batch normalisation, the loss, the optimiser step) changes
//! exactly one implementation site for the whole family: discrete CPU, continuous CPU, single-env,
//! both vectorized collectors, and the browser stepper all reach this type. The boundary is pinned
//! by `tests/reinforce_learner.rs`.
//!
//! The interface is deliberately narrow: build from one immutable [`ReinforceHyper`] record, read
//! policy parameters for one row or a batch, apply one update over collected episodes, and
//! save/load the state. Collection data ([`EpisodeGen`]) lives in the trainer leaf — the
//! learner only consumes it — and so does the family's checkpoint ADAPTER (which artefacts a run
//! reports, the normalisation statistics, the ledger); the learner owns serialization of its
//! parameters and moments.
//!
//! `tests/reinforce_golden.rs` stays byte-exact.

use burn::optim::{AdamConfig, GradientsParams, ModuleOptimizer};
use burn::tensor::{Tensor, TensorData};

use std::path::Path;

use crate::space::{ActionSpace, HostPolicyParameters};
use crate::toolkit::backend::Device;
use crate::toolkit::{checkpoint, returns};

use super::trainer::EpisodeGen;
use crate::run_metadata::WriteDirectory;
use crate::toolkit::backend;
use crate::{space, toolkit, validation};

/// The immutable REINFORCE hyper-parameters, as ONE value.
///
/// The knobs are fixed for the whole run, so they are data, not an argument train: each typed
/// family config ([`super::ReinforceConfig`], `crate::ReinforceContinuousConfig`) maps onto this
/// record at exactly one point and the record is what travels.
///
/// `max_episode_steps` is the COLLECTOR's episode-step cap (a boundary the env never reports), so
/// the learner does not read it — [`super::ReinforceGen`] does. It rides in the same record
/// because it is the same kind of thing: a run-fixed knob that every REINFORCE entry point has to
/// deliver from its own config type.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ReinforceHyper {
    /// Policy hidden width — consumed once, at head construction.
    pub hidden: usize,
    /// Return discount for the update's returns-to-go recursion.
    pub gamma: f32,
    /// Adam step size.
    pub learning_rate: f64,
    /// The collector's per-episode step cap (see the type docs — not a learner knob).
    pub max_episode_steps: usize,
    /// Entropy-bonus weight in the REINFORCE loss (0 for the discrete family member).
    pub entropy_coef: f32,
}

/// The mutable REINFORCE learner: the policy head, its Adam state, the device they live on, and
/// the derived action-space configuration, plus the three knobs the update rule reads.
///
/// The policy is an `Option` because Burn's optimiser step CONSUMES the module and returns the
/// stepped one; it is `Some` at every observable point (between updates), which is what the two
/// `expect`s below assert.
pub(crate) struct ReinforceLearner<S: ActionSpace> {
    policy: Option<S::Head>,
    optim: ModuleOptimizer,
    device: Device,
    cfg: S::Cfg,
    gamma: f32,
    learning_rate: f64,
    entropy_coef: f32,
}

impl<S: ActionSpace> ReinforceLearner<S> {
    /// Build the head and a fresh Adam state on `device`. The head draws from the PROCESS-GLOBAL
    /// init RNG, so callers seed the backend before constructing (see
    /// [`super::reinforce_run_gen`]); the construction order is shared with the other run
    /// paths.
    pub(super) fn try_new(
        hyper: &ReinforceHyper,
        obs_dim: usize,
        meta: S::HostMeta,
        device: &Device,
    ) -> crate::Result<Self> {
        let cfg = S::try_build_cfg(obs_dim, hyper.hidden, meta, device)?;
        Ok(Self {
            policy: Some(S::build_head(&cfg, device)),
            optim: AdamConfig::new().init(),
            device: device.clone(),
            cfg,
            gamma: hyper.gamma,
            learning_rate: hyper.learning_rate,
            entropy_coef: hyper.entropy_coef,
        })
    }

    pub(super) fn load_policy_bytes(&mut self, bytes: &[u8]) -> crate::Result<()> {
        toolkit::load_module_from_bytes::<_>(self.policy.as_mut().expect("policy present"), bytes)
    }

    /// The derived action-space configuration — what the parent module's collectors and evaluators
    /// hand to [`ActionSpace::sample_row`] / [`ActionSpace::greedy`].
    #[must_use]
    pub(super) const fn cfg(&self) -> &S::Cfg {
        &self.cfg
    }

    #[must_use]
    pub(super) const fn policy(&self) -> &S::Head {
        self.policy
            .as_ref()
            .expect("policy present between updates")
    }

    /// One `[1, obs_dim]` policy forward → per-row policy params + width (host).
    pub(super) fn params(&self, obs: &[f32]) -> crate::Result<(Vec<f32>, usize)> {
        let obs_dim = S::obs_dim(&self.cfg);
        validation::validate_observation_width(obs, obs_dim, format_args!("REINFORCE policy"))?;
        let input =
            Tensor::<2>::from_data(TensorData::new(obs.to_vec(), [1, obs_dim]), &self.device);
        let HostPolicyParameters {
            parameters: params,
            row_width: width,
        } = S::collect_policy_host(self.policy(), input, &self.cfg)?;
        validation::validate_policy_values(&params, "REINFORCE")?;
        Ok((params, width))
    }

    /// ONE batched `[n, obs_dim]` policy forward → flat per-row params (`[n * width]`) + width.
    pub(super) fn params_batch(&self, obs: &[Vec<f32>]) -> crate::Result<(Vec<f32>, usize)> {
        let n = obs.len();
        let obs_dim = S::obs_dim(&self.cfg);
        let mut flat = Vec::with_capacity(n * obs_dim);
        for (lane, o) in obs.iter().enumerate() {
            validation::validate_observation_width(
                o,
                obs_dim,
                format_args!("REINFORCE policy lane {lane}"),
            )?;
            flat.extend_from_slice(o);
        }
        let input = Tensor::<2>::from_data(TensorData::new(flat, [n, obs_dim]), &self.device);
        let HostPolicyParameters {
            parameters: params,
            row_width: width,
        } = S::collect_policy_host(self.policy(), input, &self.cfg)?;
        validation::validate_policy_values(&params, "REINFORCE")?;
        Ok((params, width))
    }

    /// One policy-gradient update over a batch of episodes; returns the scalar loss. Per-episode
    /// discounted return-to-go, per-batch normalisation, then the shared REINFORCE loss.
    pub(super) fn update(&mut self, episodes: &[EpisodeGen<S>]) -> crate::Result<f32> {
        let obs_dim = S::obs_dim(&self.cfg);
        let width = S::stored_width(&self.cfg);
        let mut observations: Vec<f32> = Vec::new();
        let mut actions: Vec<S::Stored> = Vec::new();
        let mut returns: Vec<f32> = Vec::new();
        for ep in episodes {
            observations.extend_from_slice(&ep.obs);
            actions.extend_from_slice(&ep.act);
            returns.extend_from_slice(&returns::episode_returns_to_go(&ep.rewards, self.gamma));
        }
        let batch = returns.len();
        returns::normalize_in_place(&mut returns);
        let dev = self.device.clone();
        let obs_t = Tensor::<2>::from_data(TensorData::new(observations, [batch, obs_dim]), &dev);
        let act_t = S::act_batch(&actions, batch, width, &dev);
        let ret_t = Tensor::<1>::from_data(TensorData::new(returns, [batch]), &dev);
        let policy = self.policy();
        let loss = space::reinforce_loss::<S>(
            policy,
            S::loss_meta(&self.cfg),
            obs_t,
            act_t,
            ret_t,
            self.entropy_coef,
        );
        let loss_val = backend::host_vec::<f32, _, _>(loss.clone(), "loss")?[0];
        let grads = GradientsParams::from_grads(loss.backward(), policy);
        let policy = self
            .policy
            .take()
            .expect("policy remains installed until the optimizer step");
        self.policy = Some(self.optim.step(self.learning_rate, policy, grads));
        Ok(loss_val)
    }

    /// Load a portable `policy.safetensors` into the policy head (inference warm-load; errors on a
    /// shape mismatch — never trains on random weights).
    pub(crate) fn load_policy(&mut self, path: &Path) -> crate::Result<()> {
        toolkit::load_module::<_>(self.policy.as_mut().expect("policy present"), path)?;
        Ok(())
    }

    /// Save the full training state: portable `policy.safetensors` + id-preserving `policy_state` +
    /// optimiser `policy_optim`. Returns the checkpoint filenames.
    pub(crate) fn save_checkpoint(
        mut self,
        ckpt_dir: &WriteDirectory,
    ) -> crate::Result<Vec<String>> {
        toolkit::save_module_to(self.policy(), &ckpt_dir.file("policy.safetensors")?)?;
        let policy_owned = self.policy.take().expect("policy present after training");
        checkpoint::save_module_record_to(policy_owned, &ckpt_dir.file("policy_state.bpk")?)?;
        checkpoint::save_record_to(self.optim.to_record(), &ckpt_dir.file("policy_optim.bpk")?)?;
        Ok(vec![
            "policy.safetensors".to_string(),
            "policy_state.bpk".to_string(),
            "policy_optim.bpk".to_string(),
        ])
    }
}

/// Restore a REINFORCE learner's policy weights + Adam moments from a `resume` checkpoint dir (the
/// full-state warm restart the CLI `run_*` path writes: portable weights → id-preserving record →
/// optimiser moments). No-op when `resume` is `None`.
///
/// The device is the learner's own.
pub(super) fn load_reinforce_resume<S: ActionSpace>(
    learner: &mut ReinforceLearner<S>,
    resume: Option<&Path>,
) -> crate::Result<()> {
    if let Some(dir) = resume {
        let ck = dir.join("checkpoints");
        toolkit::load_module::<_>(
            learner.policy.as_mut().expect("policy present"),
            &ck.join("policy.safetensors"),
        )?;
        let policy = learner.policy.take().expect("policy present");
        learner.policy = Some(checkpoint::load_module_record(
            policy,
            &ck.join("policy_state"),
        )?);
        learner.optim = AdamConfig::new()
            .init()
            .load_record(checkpoint::load_record(&ck.join("policy_optim"))?);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reinforce::ReinforceGen;
    use crate::space::Discrete;
    use crate::toolkit::backend;
    use crate::toolkit::env::{DiscreteEnv, EnvStep};
    use crate::toolkit::lanes::Lanes;
    use burn::module::{ModuleMapper, Param};
    use burn::tensor::{Tensor, TensorData};
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};
    use std::cell::Cell;
    use std::rc::Rc;

    /// Install deterministic weights which turn the finite observation `f32::MAX` into
    /// `[+inf, +inf]` logits: fc1 weights are 2, biases 0; fc2 weights are 1, biases 0.
    struct ExtremePolicyParams;

    impl ModuleMapper for ExtremePolicyParams {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            let (id, tensor, mapper) = param.consume();
            let dims = tensor.dims();
            let value = match dims.as_slice() {
                [1, 8] => 2.0,  // fc1 weight
                [8, 2] => 1.0,  // fc2 weight
                [8 | 2] => 0.0, // fc1/fc2 biases
                other => panic!("unexpected policy parameter shape {other:?}"),
            };
            let device = tensor.device();
            Param::from_mapped_value(id, Tensor::full(dims, value, &device), mapper)
        }
    }

    struct ExtremeObservationEnv {
        steps: Rc<Cell<usize>>,
    }

    #[must_use]
    fn extreme_agent() -> ReinforceGen<Discrete> {
        use burn::module::Module;
        let device = backend::device();
        let hyper = ReinforceHyper {
            hidden: 8,
            gamma: 0.99,
            learning_rate: 1.0e-3,
            max_episode_steps: 1,
            entropy_coef: 0.0,
        };
        let mut agent = ReinforceGen::<Discrete>::new(&hyper, 1, 2, &device);
        let policy = agent.learner.policy.take().expect("policy present");
        agent.learner.policy = Some(policy.map(&mut ExtremePolicyParams));
        agent
    }

    impl DiscreteEnv for ExtremeObservationEnv {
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
    fn discrete_collection_rejects_non_finite_logits_before_sampling_or_stepping() {
        let _guard = crate::test_rng_guard();
        let agent = extreme_agent();

        // Pin raw network output independently from the checked params() boundary.
        let input = Tensor::<2>::from_data(
            TensorData::new(vec![f32::MAX], [1, 1]),
            &agent.learner.device,
        );
        let raw_logits = agent
            .learner
            .policy()
            .forward(input)
            .into_data()
            .try_to_vec::<f32>()
            .expect("policy logits export");
        assert_eq!(raw_logits, [f32::INFINITY, f32::INFINITY]);

        let steps = Rc::new(Cell::new(0));
        let mut env = ExtremeObservationEnv {
            steps: steps.clone(),
        };
        let mut rng = StdRng::seed_from_u64(0xe17e);
        let mut untouched_rng = StdRng::seed_from_u64(0xe17e);
        let result = agent.collect_episode(&mut env, &mut rng, None);
        let Err(error) = result else {
            panic!("non-finite discrete logits must abort collection");
        };

        assert!(
            matches!(&error, crate::OniroError::Component(message) if message.contains("non-finite") || message.contains("finite")),
            "expected typed policy-output failure, got {error}"
        );
        assert_eq!(steps.get(), 0, "invalid logits must not reach env.step");
        assert_eq!(
            rng.random::<u64>(),
            untouched_rng.random::<u64>(),
            "invalid logits must not consume action RNG"
        );
    }

    #[test]
    fn vectorized_discrete_collection_rejects_non_finite_logits_before_sampling_or_stepping() {
        let _guard = crate::test_rng_guard();
        let agent = extreme_agent();
        let steps = Rc::new(Cell::new(0));
        let mut lanes = Lanes::<Discrete>::native(
            vec![ExtremeObservationEnv {
                steps: steps.clone(),
            }],
            None,
        )
        .expect("one valid lane");
        let mut rng = StdRng::seed_from_u64(0xba7c);
        let mut untouched_rng = StdRng::seed_from_u64(0xba7c);

        let Err(error) = agent.collect_episodes_vectorized(&mut lanes, 1, &mut rng, None) else {
            panic!("non-finite discrete logits must abort vectorized collection");
        };
        assert!(matches!(
            &error,
            crate::OniroError::Component(message)
                if message.contains("REINFORCE") && message.contains("non-finite")
        ));
        assert_eq!(steps.get(), 0, "invalid logits must not reach a lane step");
        assert_eq!(
            rng.random::<u64>(),
            untouched_rng.random::<u64>(),
            "invalid logits must not consume action RNG"
        );
    }
}
