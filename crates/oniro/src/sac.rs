//! Discrete SAC is an off-policy maximum-entropy actor-critic for
//! [`crate::env::DiscreteEnv`]s such as CartPole and Acrobot.
//!
//! A categorical actor, twin Q(s) critics, and replay use an auto-tuned entropy temperature.
//! Objectives take exact expectations over the finite action set; each Q(s) output represents one
//! action. The target uses clipped double-Q and target entropy `0.98·ln|A|`. Discrete and
//! continuous SAC share configuration and replay machinery. Runs are deterministic for a fixed
//! `(seed, num_envs)`.

use crate::registry::{
    Algo, BrowserCaps, CONTINUOUS, Caps, DISCRETE, EnvKind, Normalizes, PopulationHosting,
    TrainOutcome,
};
use crate::run_metadata::WriteDirectory;
use crate::runtime::RuntimeContext;
use crate::sac_continuous::{SacConfig, SacLearner, SacOutcome, SacRunOptions};
use crate::space::{Continuous, Discrete};
use crate::toolkit::env::DiscreteEnv;
use crate::{
    FamilyRun, MetricEvent, RunConfig, Tier, algo_env, registry, sac_continuous, validation,
    wedge_algo,
};
use std::path::Path;

/// Discrete specialization of [`crate::sac_continuous::SacLearner`], used by the real-time learner.
/// It owns learner state and update operations; collection and evaluation happen elsewhere.
pub(crate) type SacD = SacLearner<Discrete>;

/// Train discrete SAC on any [`crate::env::DiscreteEnv`] and return the learning curve. Deterministic for a
/// fixed `(seed, num_envs)`.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `num_envs` fails validation, and an error if an environment,
/// the learner or a training step fails.
pub fn train_sac<E, F>(
    config: &SacConfig,
    make_env: &F,
    num_envs: usize,
) -> crate::Result<SacOutcome>
where
    E: DiscreteEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    // Acquire the runtime lease and seed context before environment or backend work.
    RuntimeContext::admit_family_training(config.seed, || {
        Ok(sac_continuous::sac_run::<Discrete, E, F>(config, make_env, None, None, num_envs)?.0)
    })
}

/// Train discrete SAC (optionally resuming from `resume`), save the agent's training state, and
/// return per-iteration [`MetricEvent`]s, the checkpoint filenames, and the final greedy-eval return.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `num_envs` fails validation, an error if `ckpt_dir` cannot
/// be opened for writing or the `resume` state cannot be loaded, and an error if an environment, a
/// training step, the greedy evaluation or a checkpoint write fails.
pub fn run_sac<E, F>(
    config: &SacConfig,
    make_env: &F,
    ckpt_dir: &Path,
    resume: Option<&Path>,
    num_envs: usize,
) -> crate::Result<FamilyRun>
where
    E: DiscreteEnv + 'static,
    F: Fn(u64) -> crate::Result<E>,
{
    // The runtime context handles the lease — see [`train_sac`].
    RuntimeContext::admit_family_training(config.seed, || {
        validation::validate_num_envs(num_envs)?;
        config.validate()?;
        let write_directory = WriteDirectory::open(ckpt_dir, "SAC checkpoint")?;
        sac_continuous::run_sac_generic::<Discrete, E, F>(
            SacRunOptions {
                config,
                lane_source: None,
                ckpt_dir: &write_directory,
                resume,
                num_envs,
                event_metric: "sac.update",
                measure: false,
            },
            make_env,
        )
    })
}

/// Load a discrete SAC checkpoint (the actor `policy.safetensors`) and run `episodes` GREEDY
/// real-env episodes, returning the per-episode returns.
///
/// # Errors
///
/// Returns [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, an
/// invalid-config error if `config` or `episodes` fails validation, and an error if an environment
/// or an evaluation episode fails, or if the checkpoint in `ckpt_dir` cannot be loaded or does not
/// match `config`.
pub fn eval_sac<E, F>(
    config: &SacConfig,
    make_env: &F,
    ckpt_dir: &Path,
    episodes: usize,
) -> crate::Result<Vec<f32>>
where
    E: DiscreteEnv,
    F: Fn(u64) -> crate::Result<E>,
{
    // An evaluation context (no owned seed — the caller's config carries it into the family
    // boundary, as root's archived-config evaluation does) handles the runtime lease.
    RuntimeContext::admit_evaluation(|| {
        sac_continuous::eval_sac_generic::<Discrete, E, F>(
            config, make_env, ckpt_dir, episodes, None,
        )
    })
}

// ---- Registry block (co-located with the trainer; see `crate::registry::Algo`). ---------------
// Reuses `sac_config` from `crate::sac_continuous` (discrete + continuous SAC share one `[sac]` mapper).

use crate::algo_env::{continuous_make_env, discrete_make_env};
use crate::driver::StepTrainer;

pub(crate) struct SacAlgo;
impl Algo for SacAlgo {
    fn name(&self) -> &'static str {
        "sac"
    }
    fn caps(&self) -> Caps {
        // The sac FAMILY: CPU + GPU-resident, discrete + continuous.
        Caps {
            supports: &[
                (DISCRETE, Tier::Cpu),
                (CONTINUOUS, Tier::Cpu),
                (DISCRETE, Tier::Gpu),
                (CONTINUOUS, Tier::Gpu),
            ],
            pixel_supports: &[], // no pixel encoder (state-only)
            // The CPU SAC pool runs through `Lanes` at every width, including 1.
            normalizes: Normalizes::Always,
            // Managed collection measures executed actions on both CPU and both resident faces;
            // resident intervals close at the evaluation cadence.
            measures: &[
                (DISCRETE, Tier::Cpu),
                (CONTINUOUS, Tier::Cpu),
                (DISCRETE, Tier::Gpu),
                (CONTINUOUS, Tier::Gpu),
            ],
        }
    }
    fn config_schema(&self) -> Vec<(&'static str, serde_json::Value)> {
        vec![("sac", crate::SacSection::json_schema())]
    }
    fn config_section_for(&self, _kind: EnvKind) -> Option<&'static str> {
        Some("sac")
    }
    fn live_config_keys(&self, _kind: EnvKind, tier: Tier) -> &'static [&'static str] {
        match tier {
            Tier::Cpu => &["sac.learning_rate", "sac.alpha_lr", "sac.tau"],
            _ => &[],
        }
    }
    fn hosts_population(&self, _kind: EnvKind, tier: Tier) -> PopulationHosting {
        match tier {
            Tier::Cpu => PopulationHosting::Yes,
            _ => PopulationHosting::No,
        }
    }

    fn train(
        &self,
        config: &RunConfig,
        write_directory: &WriteDirectory,
        resume: Option<&Path>,
    ) -> crate::Result<TrainOutcome> {
        validation::validate_num_envs(config.run.num_envs)?;
        let typed_config = sac_continuous::sac_config(config);
        typed_config.validate()?;
        match registry::resolved_cell(config, &self.caps()) {
            // The CLI path collects from the GYMNASIUM vector stack — the one backend that can
            // carry the `[train] normalize_*` wrappers; with both flags off it is a bare
            // `SyncVectorEnv`, pinned bit-identical to the native backend by
            // `tests/lanes_conformance.rs` and by `gym_and_native_lane_sources_train_identically`.
            (EnvKind::Discrete, Tier::Cpu) => {
                let make_env = discrete_make_env(config)?;
                algo_env::with_discrete_lanes(config, |lanes| {
                    sac_continuous::run_sac_generic::<Discrete, _, _>(
                        SacRunOptions {
                            config: &typed_config,
                            lane_source: Some(lanes),
                            ckpt_dir: write_directory,
                            resume,
                            num_envs: config.run.num_envs,
                            event_metric: "sac.update",
                            measure: config.smoothing.measure,
                        },
                        &make_env,
                    )
                })
                .map(TrainOutcome::from)
            }
            (EnvKind::Continuous, Tier::Cpu) => {
                let make_env = continuous_make_env(config)?;
                algo_env::with_continuous_lanes(config, |lanes| {
                    sac_continuous::run_sac_generic::<Continuous, _, _>(
                        SacRunOptions {
                            config: &typed_config,
                            lane_source: Some(lanes),
                            ckpt_dir: write_directory,
                            resume,
                            num_envs: config.run.num_envs,
                            event_metric: "sac_continuous.update",
                            measure: config.smoothing.measure,
                        },
                        &make_env,
                    )
                })
                .map(TrainOutcome::from)
            }
            (EnvKind::Discrete, Tier::Gpu) => {
                wedge_algo::sac_train_resident_discrete(config, write_directory, resume)
            }
            (EnvKind::Continuous, Tier::Gpu) => {
                wedge_algo::sac_train_resident_continuous(config, write_directory, resume)
            }
            _ => Err(crate::OniroError::InvalidConfig(
                "unsupported (action-space, tier) for algo \"sac\"".into(),
            )),
        }
    }
    fn eval(
        &self,
        config: &RunConfig,
        ckpt_dir: &Path,
        episodes: usize,
        measurement_events: Option<&mut Vec<MetricEvent>>,
    ) -> crate::Result<Vec<f32>> {
        validation::validate_episode_count(episodes)?;
        let typed_config = sac_continuous::sac_config(config);
        typed_config.validate()?;
        match registry::resolved_cell(config, &self.caps()) {
            // Eval envs carry the FROZEN observation transform (identity for a non-normalizing
            // run); rewards are never transformed at eval.
            (EnvKind::Discrete, Tier::Cpu) => {
                let make_env = algo_env::discrete_eval_env(config, ckpt_dir)?;
                sac_continuous::eval_sac_generic::<Discrete, _, _>(
                    &typed_config,
                    &make_env,
                    ckpt_dir,
                    episodes,
                    measurement_events,
                )
            }
            (EnvKind::Continuous, Tier::Cpu) => {
                let make_env = algo_env::continuous_eval_env(config, ckpt_dir)?;
                sac_continuous::eval_sac_generic::<Continuous, _, _>(
                    &typed_config,
                    &make_env,
                    ckpt_dir,
                    episodes,
                    measurement_events,
                )
            }
            (EnvKind::Discrete, Tier::Gpu) => wedge_algo::sac_eval_resident_discrete(
                config,
                ckpt_dir,
                episodes,
                measurement_events,
            ),
            (EnvKind::Continuous, Tier::Gpu) => wedge_algo::sac_eval_resident_continuous(
                config,
                ckpt_dir,
                episodes,
                measurement_events,
            ),
            _ => Err(crate::OniroError::InvalidConfig(
                "unsupported (action-space, tier) for algo \"sac\"".into(),
            )),
        }
    }
    fn browser_caps(&self) -> BrowserCaps {
        BrowserCaps {
            // Only the CONTINUOUS SAC path has a browser stepper (see `step_trainer` below).
            cpu_spaces: &[CONTINUOUS],
            // 25 Pendulum episodes per lane, which the browser's `[sac]` preset solves.
            cpu_default_iterations: 5000,
            cpu_default_num_envs: 4,
            cpu_max_num_envs: validation::MAX_NUM_ENVS,
            // The resident CartPole cell's browser config ends here at a median return of 340 over
            // ten probed seeds, above the solved bar on two; by 1000 iterations some fall back.
            resident_default_iterations: 800,
            // Discrete resident SAC is CartPole-only; the continuous resident browser variant is
            // checked against both continuous resident envs. `pointmass` is not offered until a
            // browser variant is checked there. The browser roster comes from these cells. Each
            // declares 256 lanes, which sets the picker default.
            resident_cells: &[
                ("cartpole", 256),
                ("pendulum", 256),
                ("mountaincarcontinuous", 256),
            ],
            // One update per transition (four lanes) at a faster learning rate and a smaller batch:
            // the library's one update per four transitions does not solve Pendulum in the browser
            // budget.
            // For PointMass, this recipe beat the shared recipe on held-out seeds and reached -76
            // on all ten browser seeds.
            cpu_recipes: &[
                (
                    "pointmass",
                    "[sac]\nlearning_rate = 0.0016876300921681514\nbatch_size = 128\nupdates_per_iter = 4\ntau = 0.0015740878\nalpha_lr = 0.00021968625\n\n[train]\ngamma = 0.98957115\n",
                ),
                (
                    "*",
                    "[sac]\nlearning_rate = 0.001\nbatch_size = 128\nupdates_per_iter = 4\n",
                ),
            ],
            // Half-width networks on every resident cell. On CartPole, eight updates per 256-lane step
            // learn within the default budget (the library's one does not), and a point every 100
            // iterations keeps the curve live.
            resident_recipes: &[
                (
                    "cartpole",
                    "[sac]\nhidden = 64\nupdates_per_iter = 8\neval_every = 100\n",
                ),
                ("*", "[sac]\nhidden = 64\n"),
            ],
        }
    }
    fn step_trainer(&self, config: &RunConfig) -> crate::Result<Box<dyn StepTrainer>> {
        validation::validate_num_envs(config.run.num_envs)?;
        // Only the CONTINUOUS SAC path has a browser stepper; a discrete env gets a friendly
        // "not in the browser" error.
        let spec = registry::env_spec(&config.train.env)
            .expect("environment was resolved during run configuration validation");
        if spec.kind != EnvKind::Continuous {
            return Err(crate::OniroError::InvalidConfig(format!(
                "algorithm \"sac\" is not yet available in the browser for a {:?} env",
                spec.kind
            )));
        }
        sac_continuous::sac_continuous_step_trainer(config)
    }
    fn step_trainer_with_policy(
        &self,
        config: &RunConfig,
        policy_weights: &[u8],
    ) -> crate::Result<Box<dyn StepTrainer>> {
        validation::validate_num_envs(config.run.num_envs)?;
        let spec = registry::env_spec(&config.train.env)
            .expect("environment was resolved during run configuration validation");
        if spec.kind != EnvKind::Continuous {
            return Err(crate::OniroError::InvalidConfig(format!(
                "algorithm \"sac\" is not yet available in the browser for a {:?} env",
                spec.kind
            )));
        }
        sac_continuous::sac_continuous_step_trainer_with_policy(config, Some(policy_weights))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::realtime;
    use crate::realtime::RealtimeConfig;
    use crate::runtime::RuntimeContext;
    use crate::toolkit::env::CartPole;
    use std::cell::Cell;
    use std::time::Duration;
    use std::{fs, thread};

    /// Acquires a family training context, tolerating a transient hold by a fail-fast lib test
    /// that does not take [`crate::test_rng_guard`] (see `crate::runtime::context::tests`).
    #[must_use]
    fn family_context_eventually(seed: u64) -> RuntimeContext {
        for _ in 0..2000 {
            match RuntimeContext::for_family_training(seed) {
                Ok(context) => return context,
                Err(crate::OniroError::Busy) => {
                    thread::sleep(Duration::from_millis(1));
                }
                Err(other) => panic!("context acquisition must only fail Busy, got: {other}"),
            }
        }
        panic!("the runtime lease stayed foreign-held for two seconds");
    }

    /// Every direct discrete-SAC entry point enters through the private
    /// [`crate::runtime::RuntimeContext`], which adopts the process-wide lease — one guard, not
    /// two. Holding a family context therefore refuses every direct entry with the exact same
    /// `Busy` before any env or backend work (the counted factory proves it), the public lease
    /// seam sees the same hold, and the family training context owns the family config's seed.
    ///
    /// The real-time online-learning entry ([`crate::realtime::train_realtime_sac`]) is the SAC
    /// family's async face and admits through the same context — after its own `validate`, which is
    /// where its bare lease sat, so the config/admission error precedence is unchanged.
    #[test]
    fn sac_direct_entries_enter_through_the_runtime_context() {
        let _guard = crate::test_rng_guard(); // serialise on the process-wide runtime lease
        let config = SacConfig {
            seed: 61,
            ..SacConfig::default()
        };
        let context = family_context_eventually(config.seed);
        assert_eq!(
            context.seed(),
            Some(61),
            "the family training context owns the family config's seed"
        );

        let constructed = Cell::new(0usize);
        let make_env = |seed: u64| {
            constructed.set(constructed.get() + 1);
            CartPole::try_new(seed)
        };

        let busy = train_sac(&config, &make_env, 2)
            .expect_err("a held context must refuse a second direct run");
        assert!(matches!(busy, crate::OniroError::Busy));
        assert_eq!(
            busy.to_string(),
            "oniro runtime is busy",
            "busy semantics (including the message) must not change"
        );
        assert!(matches!(
            run_sac(&config, &make_env, Path::new("no-such-ckpt-dir"), None, 2),
            Err(crate::OniroError::Busy)
        ));
        assert!(matches!(
            eval_sac(&config, &make_env, Path::new("no-such-ckpt-dir"), 1),
            Err(crate::OniroError::Busy)
        ));
        assert!(matches!(
            realtime::train_realtime_sac(&RealtimeConfig::default(), &make_env),
            Err(crate::OniroError::Busy)
        ));
        assert!(
            matches!(
                crate::try_acquire_runtime_lease().map(|_| ()),
                Err(crate::OniroError::Busy)
            ),
            "the public runtime-lease seam must see the family context's hold — one guard, not two"
        );
        assert_eq!(constructed.get(), 0, "Busy must precede env construction");
        drop(context);

        // Reverse direction: the public lease blocks the family boundary through the same guard.
        let lease = loop {
            match crate::try_acquire_runtime_lease() {
                Ok(lease) => break lease,
                Err(crate::OniroError::Busy) => {
                    thread::sleep(Duration::from_millis(1));
                }
                Err(other) => panic!("lease acquisition must only fail Busy, got: {other}"),
            }
        };
        assert!(matches!(
            train_sac(&config, &make_env, 2),
            Err(crate::OniroError::Busy)
        ));
        drop(lease);
    }

    /// Return the production section of a family source file, before its unit tests.
    #[must_use]
    fn sac_production_section(relative: &str) -> String {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(relative);
        let mut source = fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("expected {relative} to exist: {error}"));
        if relative == "src/wedge/sac.rs" {
            for child in ["src/wedge/sac/discrete.rs", "src/wedge/sac/continuous.rs"] {
                let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(child);
                source.push_str(
                    &fs::read_to_string(&path)
                        .unwrap_or_else(|error| panic!("expected {child} to exist: {error}")),
                );
            }
        }
        match source.find("\nmod tests {") {
            Some(index) => source[..index].to_string(),
            None => source,
        }
    }

    /// SAC entry points use [`crate::runtime::RuntimeContext`] for admission and never acquire a
    /// bare [`crate::runtime::RuntimeLease`]. Counts pin admission at every direct entry point.
    ///
    /// `src/realtime.rs` carries the family's single online-learning training entry and no
    /// evaluation entry of its own (its final greedy eval runs inside the admitted body).
    #[test]
    fn sac_family_entry_points_admit_through_the_runtime_context_only() {
        for (relative, training, evaluation) in [
            ("src/sac.rs", 2usize, 1usize),
            ("src/sac_continuous.rs", 0, 0),
            ("src/sac_continuous/sac_config.rs", 0, 0),
            ("src/sac_continuous/trainer.rs", 2, 1),
            ("src/sac_continuous/sac_continuous_step_trainer.rs", 0, 0),
            ("src/wedge/sac.rs", 6, 2),
            ("src/realtime.rs", 1, 0),
        ] {
            let production = sac_production_section(relative);
            assert!(
                !production.contains("RuntimeLease::try_acquire"),
                "{relative} still takes a bare runtime lease; the `sac` family admits through \
                 `RuntimeContext::for_family_training` / `for_evaluation`, which ADOPT that same \
                 single runtime-lease guard"
            );
            assert_eq!(
                (production
                    .matches("RuntimeContext::for_family_training")
                    .count()
                    + production
                        .matches("RuntimeContext::admit_family_training")
                        .count()),
                training,
                "{relative} must construct exactly {training} family training contexts — one per \
                 direct training entry point"
            );
            assert_eq!(
                (production.matches("RuntimeContext::for_evaluation").count()
                    + production
                        .matches("RuntimeContext::admit_evaluation")
                        .count()),
                evaluation,
                "{relative} must construct exactly {evaluation} evaluation contexts — one per \
                 direct evaluation entry point"
            );
        }
    }
}
