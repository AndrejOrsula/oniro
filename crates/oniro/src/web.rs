//! Front-end (browser) entry: build a step-at-a-time trainer from a [`RunConfig`], dispatching on
//! the configured algorithm via the same `Algo` registry the CLI uses. Adding a web-enabled algo
//! needs only its [`crate::registry::Algo::step_trainer`] override — this dispatch and every
//! front-end stay unchanged.

use crate::algo_env::{ContinuousEnvSelected, EnvSelected};
use crate::driver::{StepTrainer, StepUpdate};
use crate::env::{ContinuousEnv, DiscreteEnv};
use crate::environment_metadata::EnvKind;
use crate::registry::Algo;
use crate::runtime::{LeasedStepTrainer, RuntimeContext};
use crate::{
    OniroError, RunConfig, algo_env, driver, environment_metadata, registry, run_metadata,
    validation,
};

/// Build a display-only greedy CPU policy watcher. It owns no learner and performs no updates;
/// callers advance its display environments with [`StepTrainer::display_step`].
///
/// API policy: `unstable` — `docs/api_policy.md` (`hatch:cpu-policy-watcher`).
///
/// # Errors
///
/// Returns an error if `config` fails validation at the CPU tier or names a combination the CPU
/// tier cannot run, if `policy` does not match the configured cell (see
/// [`crate::LoadedPolicy::watch_for_config`]), or [`crate::OniroError::Busy`] if another run holds
/// the process-wide runtime lease. Display environment construction is lazy; if it fails,
/// [`StepTrainer::display_step`] returns that error.
pub fn build_policy_watcher(
    config: &RunConfig,
    policy: crate::LoadedPolicy,
) -> crate::Result<Box<dyn StepTrainer>> {
    let mut host = config.clone();
    host.run.tier = crate::Tier::Cpu;
    host.validate()?;
    policy.watch_for_config(&host)?;
    admit(config, || {
        Ok(Box::new(PolicyWatcher::try_new(config, policy)?))
    })
}

enum WatchEnvs {
    Discrete(Vec<EnvSelected>),
    Continuous(Vec<ContinuousEnvSelected>),
}

const WATCH_EPISODE_RETURN_HISTORY: usize = 512;

fn retain_watch_episode_return(history: &mut Vec<f32>, episode_return: f32) {
    if history.len() >= WATCH_EPISODE_RETURN_HISTORY {
        let excess = history.len() + 1 - WATCH_EPISODE_RETURN_HISTORY;
        history.drain(..excess);
    }
    history.push(episode_return);
}

struct PolicyWatcher {
    policy: crate::LoadedPolicy,
    config: RunConfig,
    envs: WatchEnvs,
    observations: Vec<Vec<f32>>,
    returns: Vec<f32>,
    /// Steps taken in each lane's current episode.
    lengths: Vec<usize>,
    /// The env factories leave the time limit to the driver; Watch cuts episodes at the horizon a
    /// managed checkpoint evaluation uses.
    step_limit: usize,
    episode_returns: Vec<f32>,
}

impl PolicyWatcher {
    fn try_new(config: &RunConfig, policy: crate::LoadedPolicy) -> crate::Result<Self> {
        let envs = match environment_metadata::env_spec(&config.train.env)
            .ok_or_else(|| OniroError::InvalidConfig("unknown watch environment".into()))?
            .kind
        {
            EnvKind::Discrete => WatchEnvs::Discrete(Vec::new()),
            EnvKind::Continuous => WatchEnvs::Continuous(Vec::new()),
        };
        Ok(Self {
            policy,
            config: config.clone(),
            envs,
            observations: Vec::new(),
            returns: Vec::new(),
            lengths: Vec::new(),
            step_limit: run_metadata::evaluation_step_limit(config)?,
            episode_returns: Vec::new(),
        })
    }
}

impl StepTrainer for PolicyWatcher {
    fn step(&mut self) -> crate::Result<Option<StepUpdate>> {
        Ok(None)
    }
    fn updates(&self) -> usize {
        0
    }
    fn target(&self) -> usize {
        usize::MAX
    }
    fn finished(&self) -> bool {
        false
    }
    fn mean_returns(&self) -> &[f32] {
        &self.episode_returns
    }
    fn episode_returns(&self) -> &[f32] {
        &self.episode_returns
    }
    fn watch_episode_returns(&self) -> &[f32] {
        &self.episode_returns
    }
    fn observation(&self) -> &[f32] {
        self.observations.first().map_or(&[], Vec::as_slice)
    }
    #[expect(
        clippy::cast_sign_loss,
        reason = "Policy::act returns a float-encoded discrete action; this preserves saturating float-to-usize conversion before environment validation."
    )]
    fn display_step(&mut self, m: usize, steps: usize) -> crate::Result<&[Vec<f32>]> {
        // The same per-request caps as the training steppers' display fleet.
        let m = m.min(64);
        let steps = driver::bounded_display_steps(steps);
        match &mut self.envs {
            WatchEnvs::Discrete(envs) => {
                while envs.len() < m {
                    let seed = validation::wrapping_seed(10_000, envs.len())?;
                    let mut env = algo_env::discrete_make_env(&self.config)
                        .and_then(|factory| factory(seed))?;
                    let obs = DiscreteEnv::reset(&mut env)?;
                    envs.push(env);
                    self.observations.push(obs);
                    self.returns.push(0.0);
                    self.lengths.push(0);
                }
                envs.truncate(m);
                self.observations.truncate(m);
                self.returns.truncate(m);
                self.lengths.truncate(m);
                let watch_lanes = envs
                    .iter_mut()
                    .zip(&mut self.observations)
                    .zip(&mut self.returns)
                    .zip(&mut self.lengths);
                for (((env, observation), episode_return), length) in watch_lanes {
                    for _ in 0..steps {
                        let action = self.policy.act(observation)?;
                        let outcome = DiscreteEnv::step(env, action[0] as usize)?;
                        *episode_return += outcome.reward;
                        *length += 1;
                        if outcome.terminated || outcome.truncated || *length >= self.step_limit {
                            retain_watch_episode_return(&mut self.episode_returns, *episode_return);
                            *episode_return = 0.0;
                            *length = 0;
                            let obs = DiscreteEnv::reset(env)?;
                            *observation = obs;
                        } else {
                            *observation = outcome.observation;
                        }
                    }
                }
            }
            WatchEnvs::Continuous(envs) => {
                while envs.len() < m {
                    let seed = validation::wrapping_seed(10_000, envs.len())?;
                    let mut env = algo_env::continuous_make_env(&self.config)
                        .and_then(|factory| factory(seed))?;
                    let obs = ContinuousEnv::reset(&mut env)?;
                    envs.push(env);
                    self.observations.push(obs);
                    self.returns.push(0.0);
                    self.lengths.push(0);
                }
                envs.truncate(m);
                self.observations.truncate(m);
                self.returns.truncate(m);
                self.lengths.truncate(m);
                let watch_lanes = envs
                    .iter_mut()
                    .zip(&mut self.observations)
                    .zip(&mut self.returns)
                    .zip(&mut self.lengths);
                for (((env, observation), episode_return), length) in watch_lanes {
                    for _ in 0..steps {
                        let action = self.policy.act(observation)?;
                        let outcome = ContinuousEnv::step(env, &action)?;
                        *episode_return += outcome.reward;
                        *length += 1;
                        if outcome.terminated || outcome.truncated || *length >= self.step_limit {
                            retain_watch_episode_return(&mut self.episode_returns, *episode_return);
                            *episode_return = 0.0;
                            *length = 0;
                            let obs = ContinuousEnv::reset(env)?;
                            *observation = obs;
                        } else {
                            *observation = outcome.observation;
                        }
                    }
                }
            }
        }
        Ok(&self.observations)
    }
}

/// Build a step-at-a-time [`StepTrainer`] for `config.train.algo`, ready for a browser event loop
/// to advance one increment per frame (see [`StepTrainer::step`]).
///
/// Dispatches through the shared `Algo` registry used by the CLI's `run`. An algorithm is
/// web-enabled when it overrides `crate::registry::Algo::step_trainer`. Returns a clear
/// message if the config is invalid (unknown algo or env, an unsupported algo/env/pixel
/// combination, an out-of-range `[train]` knob) or if the algo is not yet web-enabled (the trait
/// default).
///
/// The returned stepper holds process-wide run exclusivity for its lifetime. The caller's event
/// loop advances the operation one frame at a time. A second concurrent training surface, such as
/// another stepper, a native run, or the resident browser, receives
/// [`crate::OniroError::Busy`] until it is dropped.
///
/// The combination is validated at the `Cpu` tier regardless of `[run] tier`. These steppers train
/// on the host, so GPU-only capabilities such as resident pixel encoders, resident environments,
/// and `dqn` cannot be built here, including in `wedge` builds.
///
/// API policy: `supported` — `docs/api_policy.md` (`helper:build_step_trainer`).
///
/// # Errors
///
/// Returns an invalid-config error if `config` fails validation, names an unknown algorithm or a
/// combination the CPU tier cannot run, names an algorithm that is not web-enabled, or sets a
/// `[run] num_envs` wider than the family's stepper trains
/// ([`crate::AlgoInfo::browser_cpu_max_num_envs`]);
/// [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease; and an error
/// if the stepper's environments or learner cannot be built.
pub fn build_step_trainer(config: &RunConfig) -> crate::Result<Box<dyn StepTrainer>> {
    // Validate first, as `run_training` does: the `Algo::step_trainer` overrides assume a valid
    // config, and a caller can change `RunConfig`'s public fields after `from_toml_str`. Validate
    // at `Tier::Cpu`, the tier every override builds (a host environment and a CPU agent), not the
    // tier `[run] tier` resolves to. Under `Auto`, a `wedge` build can resolve `Gpu`, which accepts
    // resident-only cells (`dqn`, Flappy pixels, `pixel = 64` on `reinforce`) and applies
    // resident-only rules such as SAC's per-lane replay capacity.
    let mut host_config = config.clone();
    host_config.run.tier = crate::Tier::Cpu;
    host_config.validate()?;
    let algo = &config.train.algo;
    let algo_impl = registry::find_algo(algo)
        .ok_or_else(|| OniroError::InvalidConfig(format!("unknown train.algo {algo:?}")))?;
    refuse_untrained_lanes(config, algo_impl)?;
    // Admission through the private per-operation `RuntimeContext`, which adopts the process-wide
    // lease (one guard, not two). The context is what the returned stepper carries: building a
    // browser trainer is the start of an operation whose scope is the life of that stepper.
    admit(config, || algo_impl.step_trainer(config))
}

/// Build a CPU step trainer with the exported actor weights installed before its first update.
///
/// API policy: `unstable` — `docs/api_policy.md` (`hatch:cpu-policy-warm-start`).
///
/// # Errors
///
/// Returns an error if `config` fails validation, names an unknown algorithm or a combination the
/// CPU tier cannot run, sets a `[run] num_envs` wider than the family's stepper trains, if
/// `policy` carries observation normalization or does not match the
/// configured learner (see [`crate::LoadedPolicy::warm_start_for_config`]),
/// [`crate::OniroError::Busy`] if another run holds the process-wide runtime lease, and an error
/// if the stepper cannot be built or the policy weights cannot be installed.
pub fn build_step_trainer_with_policy(
    config: &RunConfig,
    policy: &crate::LoadedPolicy,
) -> crate::Result<Box<dyn StepTrainer>> {
    let mut host_config = config.clone();
    host_config.run.tier = crate::Tier::Cpu;
    host_config.validate()?;
    let algo = registry::find_algo(&config.train.algo).ok_or_else(|| {
        OniroError::InvalidConfig(format!("unknown train.algo {:?}", config.train.algo))
    })?;
    refuse_untrained_lanes(config, algo)?;
    if !policy.has_identity_observation_normalization() {
        return Err(OniroError::ArtifactCompatibility(
            "CPU step-trainer warm-start does not support manifest observation normalization"
                .into(),
        ));
    }
    let policy_weights = policy.warm_start_for_config(&host_config)?;
    admit(config, || {
        algo.step_trainer_with_policy(config, policy_weights)
    })
}

/// Refuse a `[run] num_envs` wider than the family's stepper trains. A stepper that replicates
/// the managed run's single-env setup would otherwise train a different run than
/// [`crate::run_training`] of the same config, with nothing telling the caller. A family with no
/// CPU stepper is left to its own `step_trainer` refusal.
fn refuse_untrained_lanes(config: &RunConfig, algo: &'static dyn Algo) -> crate::Result<()> {
    let caps = algo.browser_caps();
    if !caps.cpu_spaces.is_empty() && config.run.num_envs > caps.cpu_max_num_envs {
        return Err(OniroError::InvalidConfig(format!(
            "run.num_envs = {} is wider than the {:?} browser stepper trains (at most {}); \
             run_training of this config would train a different run",
            config.run.num_envs, config.train.algo, caps.cpu_max_num_envs
        )));
    }
    Ok(())
}

/// The one admission site shared by every browser entry point: take the per-operation
/// [`crate::runtime::RuntimeContext`] (which adopts the process-wide lease, so a concurrent
/// surface gets `Busy`), build the stepper, and hand back a wrapper that holds the context for
/// the stepper's whole life.
fn admit(
    config: &RunConfig,
    build: impl FnOnce() -> crate::Result<Box<dyn StepTrainer>>,
) -> crate::Result<Box<dyn StepTrainer>> {
    let context = RuntimeContext::for_training(config, None, None)?;
    let trainer = build()?;
    Ok(LeasedStepTrainer::wrap(trainer, context))
}

#[cfg(test)]
mod tests {
    use super::{
        WATCH_EPISODE_RETURN_HISTORY, build_policy_watcher, build_step_trainer,
        build_step_trainer_with_policy, retain_watch_episode_return,
    };
    use crate::runtime::RuntimeContext;
    use crate::{OniroError, RunConfig, driver};
    use std::path::Path;
    use std::time::Duration;
    use std::{fs, thread};

    #[must_use]
    fn policy_fixture(family: &str) -> crate::LoadedPolicy {
        let fixture = match family {
            "ppo" => "ppo_discrete",
            "reinforce" => "reinforce_discrete",
            "sac" => "sac_continuous",
            _ => panic!("unexpected fixture family"),
        };
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/policy_export")
            .join(fixture);
        crate::LoadedPolicy::from_bytes(
            &fs::read(dir.join(format!("{fixture}.policy.json")))
                .expect("test fixture operation succeeds"),
            &fs::read(dir.join(format!("{fixture}.safetensors")))
                .expect("test fixture operation succeeds"),
        )
        .expect("test fixture operation succeeds")
    }

    #[must_use]
    fn policy_config(family: &str) -> RunConfig {
        let mut config = RunConfig::default();
        config.train.algo = family.into();
        config.train.env = if family == "sac" {
            "pendulum"
        } else {
            "cartpole"
        }
        .into();
        match family {
            "ppo" => config.ppo.hidden = 8,
            "reinforce" => config.train.hidden = 8,
            "sac" => config.sac.hidden = 16,
            _ => unreachable!(),
        }
        config.run.num_envs = 1;
        config
    }

    #[test]
    fn policy_warm_start_matches_greedy_watcher_for_supported_cpu_families() {
        let _guard = crate::test_rng_guard();
        for family in ["ppo", "reinforce", "sac"] {
            let policy = policy_fixture(family);
            let config = policy_config(family);
            let mut watcher = build_policy_watcher(&config, policy.clone())
                .expect("build_policy_watcher succeeds");
            let expected = watcher.display_step(1, 1).expect("display step").to_vec();
            assert_eq!(watcher.updates(), 0);
            drop(watcher);
            let mut warm_started = build_step_trainer_with_policy(&config, &policy)
                .expect("build_step_trainer_with_policy succeeds");
            let actual = warm_started
                .display_step(1, 1)
                .expect("display step")
                .to_vec();
            assert_eq!(actual.len(), expected.len(), "{family}");
            for (actual_row, expected_row) in actual.iter().zip(expected) {
                assert_eq!(actual_row.len(), expected_row.len(), "{family}");
                for (actual, expected) in actual_row.iter().zip(expected_row) {
                    assert!(
                        (actual - expected).abs() <= 1e-5,
                        "{family}: {actual} != {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn policy_warm_start_refuses_family_env_and_width_mismatches() {
        let policy = policy_fixture("reinforce");
        let mut config = policy_config("reinforce");
        config.train.algo = "ppo".into();
        assert!(matches!(
            policy.warm_start_for_config(&config),
            Err(OniroError::ArtifactCompatibility(_))
        ));
        config.train.algo = "reinforce".into();
        config.train.env = "mountaincar".into();
        assert!(matches!(
            policy.warm_start_for_config(&config),
            Err(OniroError::ArtifactCompatibility(_))
        ));
        config.train.env = "cartpole".into();
        config.train.hidden = 16;
        assert!(matches!(
            policy.warm_start_for_config(&config),
            Err(OniroError::ArtifactCompatibility(_))
        ));
    }

    #[test]
    fn policy_watch_ignores_learner_width_but_refuses_family_and_env_mismatches() {
        let _guard = crate::test_rng_guard();
        for family in ["ppo", "reinforce", "sac"] {
            let mut config = policy_config(family);
            config.ppo.hidden = 64;
            config.train.hidden = 64;
            config.sac.hidden = 128;
            policy_fixture(family)
                .warm_start_for_config(&config)
                .expect_err("warm_start_for_config is refused");
            let mut watcher = build_policy_watcher(&config, policy_fixture(family))
                .unwrap_or_else(|error| panic!("{family}: {error}"));
            let rows = watcher.display_step(1, 1).expect("display step").to_vec();
            assert!(rows.len() == 1 && !rows[0].is_empty(), "{family}");
        }
        assert!(matches!(
            build_policy_watcher(&policy_config("ppo"), policy_fixture("reinforce")),
            Err(OniroError::ArtifactCompatibility(_))
        ));
        let mut config = policy_config("reinforce");
        config.train.env = "acrobot".into();
        assert!(matches!(
            build_policy_watcher(&config, policy_fixture("reinforce")),
            Err(OniroError::ArtifactCompatibility(_))
        ));
    }

    #[test]
    fn policy_warm_start_refuses_unsupported_manifest_observation_normalization() {
        let fixture = "reinforce_discrete";
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/policy_export")
            .join(fixture);
        let manifest: Vec<u8> =
            fs::read(dir.join(format!("{fixture}.policy.json"))).expect("read succeeds");
        let weights = fs::read(dir.join(format!("{fixture}.safetensors"))).expect("read succeeds");
        let mut manifest: serde_json::Value =
            serde_json::from_slice(&manifest).expect("from_slice succeeds");
        manifest["obs_norm"] = serde_json::json!({
            "mean": [0.25, 0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0, 1.0],
            "clip": null
        });
        let policy = crate::LoadedPolicy::from_bytes(
            &serde_json::to_vec(&manifest).expect("to_vec succeeds"),
            &weights,
        )
        .expect("LoadedPolicy::from_bytes succeeds");
        let config = policy_config("reinforce");
        let Err(error) = build_step_trainer_with_policy(&config, &policy) else {
            panic!(
                "normalized policy must not be silently warm-started without a normalizing learner"
            );
        };
        assert!(
            matches!(error, OniroError::ArtifactCompatibility(message) if message.contains("observation normalization"))
        );
    }

    #[test]
    fn policy_watcher_records_completed_returns_without_updates() {
        let _guard = crate::test_rng_guard();
        let config = policy_config("reinforce");
        let mut watcher = build_policy_watcher(&config, policy_fixture("reinforce"))
            .expect("build_policy_watcher succeeds");
        watcher.display_step(1, 2_000).expect("display step");
        assert_eq!(watcher.updates(), 0);
        assert!(!watcher.watch_episode_returns().is_empty());
    }

    /// The env factories leave the time limit to the driver, so Watch must cut each episode at
    /// the same horizon a managed evaluation uses; Pendulum never terminates on its own.
    #[test]
    fn policy_watcher_truncates_episodes_at_the_evaluation_step_limit() {
        let _guard = crate::test_rng_guard();
        {
            let mut config = policy_config("sac");
            config.sac.eval_max_steps = 7;
            let mut watcher = build_policy_watcher(&config, policy_fixture("sac"))
                .expect("build_policy_watcher succeeds");
            watcher.display_step(2, 20).expect("display step");
            assert_eq!(watcher.watch_episode_returns().len(), 4);
        }
        let mut config = policy_config("reinforce");
        config.train.max_episode_steps = 3;
        let mut watcher = build_policy_watcher(&config, policy_fixture("reinforce"))
            .expect("build_policy_watcher succeeds");
        watcher.display_step(1, 9).expect("display step");
        assert_eq!(watcher.watch_episode_returns(), [3.0; 3]);
    }

    /// A watch request is capped like the training steppers' display fleet: at most
    /// `MAX_DISPLAY_STEPS` transitions per lane, so a larger caller value cannot block the frame.
    #[test]
    fn policy_watcher_caps_display_steps_per_request() {
        let _guard = crate::test_rng_guard();
        let mut config = policy_config("sac");
        config.sac.eval_max_steps = 1024;
        let mut watcher = build_policy_watcher(&config, policy_fixture("sac"))
            .expect("build_policy_watcher succeeds");
        watcher
            .display_step(1, 2 * driver::MAX_DISPLAY_STEPS)
            .expect("display step");
        assert_eq!(
            watcher.watch_episode_returns().len(),
            driver::MAX_DISPLAY_STEPS / 1024
        );
    }

    #[test]
    fn watch_episode_return_history_keeps_only_latest_window() {
        let mut history = Vec::new();
        for episode in 0..(WATCH_EPISODE_RETURN_HISTORY + 7) {
            retain_watch_episode_return(&mut history, episode as f32);
        }
        assert_eq!(history.len(), WATCH_EPISODE_RETURN_HISTORY);
        assert_eq!(history[0], 7.0);
        assert_eq!(
            history.last(),
            Some(&((WATCH_EPISODE_RETURN_HISTORY + 6) as f32))
        );
    }

    /// A caller can set `RunConfig`'s public fields without validation, and the
    /// `Algo::step_trainer` overrides assume a valid config. An unknown env name must return an
    /// error rather than panicking on wasm.
    #[test]
    fn an_unknown_env_is_an_error_not_a_panic() {
        let mut config = RunConfig::default();
        config.train.env = "cartpol".to_string(); // one letter short of "cartpole"
        // `Box<dyn StepTrainer>` is not `Debug`, so unwrap the Result by hand rather than
        // `expect_err`.
        let Err(err) = build_step_trainer(&config) else {
            panic!("an unknown env must not build a trainer");
        };
        assert!(
            matches!(err, OniroError::InvalidConfig(ref m) if m.contains("unknown train.env")),
            "expected an InvalidConfig naming the env, got: {err}"
        );
    }

    /// The other half of the skipped validation: the algo/env/pixel matrix is what stops `pixel =
    /// 64` on `reinforce` from building a `PixelCartPole` and training a plain MLP on the `2*64*64`
    /// flattened frame — `ReinforceAlgo`'s `Caps::pixel_supports` is `[(Discrete, Gpu)]`, i.e. its
    /// CPU path has no pixel encoder at all.
    ///
    /// Runs under BOTH feature sets, and the `wedge` build is the interesting one. Without `wedge`
    /// the tier resolves to `Cpu` and plain `validate` already rejects this. WITH `wedge`,
    /// `Tier::Auto` resolves to `Gpu` (reinforce DOES have a resident conv encoder) and `validate`
    /// passes — yet `ReinforceAlgo::step_trainer` ignores the tier and builds the host stepper
    /// anyway, so the run would be exactly the silent mistrain above. Only the `Tier::Cpu`-pinned
    /// second check in [`build_step_trainer`] closes that, which is why this test must NOT be
    /// restricted to builds without `wedge`; that would skip the configuration that exposes this
    /// failure.
    ///
    /// A measured pixel request is refused too, either by the measurement opt-in's own refusal of
    /// pixel observations or by the pixel check, whichever the registry reaches first.
    #[test]
    fn a_pixel_request_on_a_family_without_a_cpu_pixel_encoder_is_an_error() {
        for measure in [false, true] {
            let mut config = RunConfig::default(); // reinforce × cartpole
            config.train.pixel = Some(64);
            config.smoothing.measure = measure;
            let Err(err) = build_step_trainer(&config) else {
                panic!("a pixel request must not build a plain-MLP stepper (measure {measure})");
            };
            assert!(
                matches!(err, OniroError::InvalidConfig(ref m)
                    if m.contains("train.pixel") || (measure && m.contains("pixel observations"))),
                "expected an InvalidConfig refusing the pixel request, got: {err}"
            );
        }
    }

    /// Under `Auto` a `wedge` build resolves SAC to the resident tier, whose floored per-lane
    /// replay rule (600 lanes floor a 1000-transition replay to 600 < batch 700) does not bind the
    /// host trainer the browser builds, so the stepper must still build.
    #[test]
    fn browser_validation_skips_resident_only_rules() {
        let _guard = crate::test_rng_guard();
        let mut config = RunConfig::default();
        config.train.algo = "sac".to_string();
        config.train.env = "pendulum".to_string();
        config.run.num_envs = 600;
        config.sac.replay_cap = 1000;
        config.sac.batch_size = 700;
        assert_eq!(config.run.tier, crate::Tier::Auto);
        build_step_trainer(&config).expect("the host SAC stepper has no per-lane replay floor");
    }

    /// The registry admits `[train] normalize_*` for the vectorized families, but every browser
    /// stepper collects from native env lanes without normalization statistics: each must refuse
    /// the flags rather than silently train on raw data.
    #[test]
    fn browser_steppers_refuse_normalization() {
        let _guard = crate::test_rng_guard();
        for (algo, env) in [
            ("ppo", "cartpole"),
            ("sac", "pendulum"),
            ("reinforce", "cartpole"),
        ] {
            for (obs, reward) in [(true, false), (false, true)] {
                let mut config = RunConfig::default();
                config.train.algo = algo.to_string();
                config.train.env = env.to_string();
                config.run.tier = crate::Tier::Cpu;
                config.run.num_envs = 2;
                config.train.normalize_obs = obs;
                config.train.normalize_reward = reward;
                config.validate().expect("validate succeeds");
                let Err(err) = build_step_trainer(&config) else {
                    panic!("{algo} on {env} built a browser stepper that ignores normalization");
                };
                assert!(
                    matches!(err, OniroError::InvalidConfig(ref m) if m.contains("in the browser")),
                    "{algo}: {err}"
                );
            }
        }
    }

    /// The continuous TD-MPC2 stepper validates its section like the discrete one: no prefill
    /// and no online episodes leave replay empty at the first update, which panicked the page.
    #[test]
    fn the_continuous_tdmpc2_stepper_refuses_an_empty_replay() {
        let _guard = crate::test_rng_guard();
        let mut config = RunConfig::default();
        config.train.algo = "tdmpc2".to_string();
        config.train.env = "pendulum".to_string();
        config.run.tier = crate::Tier::Cpu;
        config.tdmpc2_continuous.prefill_episodes = 0;
        config.tdmpc2_continuous.episodes_per_round = 0;
        config.validate().expect("validate succeeds");
        let Err(err) = build_step_trainer(&config) else {
            panic!("an empty-replay continuous TD-MPC2 stepper must not build");
        };
        assert!(
            matches!(err, OniroError::InvalidConfig(ref m) if m.contains("prefill_episodes")),
            "{err}"
        );
    }

    /// The default browser config (REINFORCE on CartPole) must still build a stepper.
    #[test]
    fn a_valid_config_still_builds_a_stepper() {
        let _guard = crate::test_rng_guard();
        build_step_trainer(&RunConfig::default()).expect("build_step_trainer succeeds");
    }

    #[test]
    fn browser_smoothness_emits_after_update_and_requires_drain_before_progress() {
        let _guard = crate::test_rng_guard();
        let mut config = RunConfig::default();
        config.run.steps = 2;
        config.run.seed = 91;
        config.train.episodes_per_update = 1;
        config.train.max_episode_steps = 2;
        let mut plain = build_step_trainer(&config).expect("build_step_trainer succeeds");
        let plain_update = plain
            .step()
            .expect("step succeeds")
            .expect("the inner value is present");
        let plain_second = plain
            .step()
            .expect("step succeeds")
            .expect("the inner value is present");
        assert!(plain.take_smoothness_event().is_none());
        drop(plain);
        let mut measured_config = config.clone();
        measured_config.smoothing.measure = true;
        let mut measured =
            build_step_trainer(&measured_config).expect("build_step_trainer succeeds");
        let measured_update = measured
            .step()
            .expect("step succeeds")
            .expect("the inner value is present");
        assert_eq!(plain_update.update_index, measured_update.update_index);
        assert_eq!(plain_update.mean_return, measured_update.mean_return);
        assert_eq!(plain_update.loss, measured_update.loss);

        let updates = measured.updates();
        assert!(matches!(measured.step(), Err(OniroError::InvalidConfig(_))));
        assert_eq!(measured.updates(), updates);
        let event = measured
            .take_smoothness_event()
            .expect("take_smoothness_event succeeds");
        assert_eq!(event.name(), "action.smoothness");
        assert_eq!(event.phase(), "train");
        assert_eq!(event.step(), 0);
        assert!(event.values()["decisions"] >= 1.0);
        let measured_second = measured
            .step()
            .expect("step succeeds")
            .expect("the inner value is present");
        assert_eq!(plain_second.mean_return, measured_second.mean_return);
        assert_eq!(plain_second.loss, measured_second.loss);
        assert_eq!(
            measured
                .take_smoothness_event()
                .expect("take_smoothness_event succeeds")
                .step(),
            1
        );
    }

    #[test]
    fn browser_dreamer_smoothness_excludes_prefill_and_matches_disabled_round() {
        let _guard = crate::test_rng_guard();
        let mut config = RunConfig::default();
        config.train.algo = "dreamer".to_string();
        config.run.seed = 93;
        config.run.steps = 1;
        config.train.max_episode_steps = 2;
        config.dreamer.episodes_per_round = 1;
        config.dreamer.pretrain_wm_steps = 0;
        // `DreamerConfig::validate` requires one world-model and one actor-critic step per round.
        config.dreamer.wm_steps_per_round = 1;
        config.dreamer.ac_steps_per_round = 1;
        config.world_model.snapshot_count = 1;
        config.world_model.episodes_per_snapshot = 1;
        config.world_model.batch_size = 1;
        config.world_model.window = 2;
        config.world_model.warmup = 1;
        config.world_model.rssm.hidden = 8;
        config.world_model.rssm.groups = 1;
        config.world_model.rssm.classes = 2;

        let mut plain = build_step_trainer(&config).expect("build_step_trainer succeeds");
        let mut plain_decisions = 0_u64;
        let plain_update = loop {
            plain_decisions += 1;
            if let Some(update) = plain.step().expect("step succeeds") {
                break update;
            }
        };
        assert!(plain.take_smoothness_event().is_none());
        drop(plain);

        let mut measured_config = config;
        measured_config.smoothing.measure = true;
        let mut measured =
            build_step_trainer(&measured_config).expect("build_step_trainer succeeds");
        let mut measured_decisions = 0_u64;
        let measured_update = loop {
            measured_decisions += 1;
            if let Some(update) = measured.step().expect("step succeeds") {
                break update;
            }
        };
        assert_eq!(plain_decisions, measured_decisions);
        assert_eq!(plain_update.update_index, measured_update.update_index);
        assert_eq!(plain_update.mean_return, measured_update.mean_return);
        assert_eq!(plain_update.loss, measured_update.loss);
        assert!(
            measured.step().is_err(),
            "drain is required before another step"
        );
        let event = measured
            .take_smoothness_event()
            .expect("take_smoothness_event succeeds");
        assert_eq!(event.name(), "action.smoothness");
        assert_eq!(event.step(), 0);
        assert_eq!(event.values()["decisions"], measured_decisions as f64);
        assert!(measured_decisions <= 2, "prefill actions entered the event");
        assert!(
            measured.step().expect("step succeeds").is_none(),
            "a drained one-round run is finished"
        );
    }

    /// Acquires a training context, tolerating a transient hold by a fail-fast lib test that does
    /// not take [`crate::test_rng_guard`] (see `crate::runtime::context::tests`).
    #[must_use]
    fn training_context_eventually(config: &RunConfig) -> RuntimeContext {
        for _ in 0..2000 {
            match RuntimeContext::for_training(config, None, None) {
                Ok(context) => return context,
                Err(OniroError::Busy) => {
                    thread::sleep(Duration::from_millis(1));
                }
                Err(other) => panic!("context acquisition must only fail Busy, got: {other}"),
            }
        }
        panic!("the runtime lease stayed foreign-held for two seconds");
    }

    /// The in-tree browser entry point admits through the private
    /// [`crate::runtime::RuntimeContext`], which adopts the process-wide lease — ONE guard, not
    /// two. Three properties:
    ///
    /// 1. Admission stays last. A held context does not turn a broken config into `Busy`: the
    ///    `validate` -> `find_algo` -> admission order decides which error a browser displays.
    /// 2. A valid config is refused with the `Busy` error, and the public lease seam sees the
    ///    same hold.
    /// 3. The RETURNED stepper owns run exclusivity for its whole life (the browser advances it one
    ///    frame at a time, long after this function has returned) and releases it on drop.
    #[test]
    fn the_step_trainer_seam_admits_through_the_runtime_context() {
        let _guard = crate::test_rng_guard(); // serialise on the process-wide runtime lease
        let config = RunConfig::default();
        let context = training_context_eventually(&config);

        let mut unknown_env = RunConfig::default();
        unknown_env.train.env = "cartpol".to_string();
        let Err(precedence) = build_step_trainer(&unknown_env) else {
            panic!("an unknown env must not build a trainer");
        };
        assert!(
            matches!(precedence, OniroError::InvalidConfig(ref m) if m.contains("unknown train.env")),
            "admission must stay LAST: a broken config outranks a busy runtime, got: {precedence}"
        );

        let Err(busy) = build_step_trainer(&config) else {
            panic!("a held context must refuse a second browser stepper");
        };
        assert!(matches!(busy, OniroError::Busy));
        assert_eq!(
            busy.to_string(),
            "oniro runtime is busy",
            "busy semantics (including the message) must not change"
        );
        assert!(
            matches!(
                crate::try_acquire_runtime_lease().map(|_| ()),
                Err(OniroError::Busy)
            ),
            "the public runtime-lease seam must see the browser context's hold — one guard, not two"
        );
        drop(context);

        let trainer = build_step_trainer(&config).unwrap_or_else(|error| {
            panic!("the context was released, so the stepper must build: {error}")
        });
        assert!(
            matches!(
                crate::try_acquire_runtime_lease().map(|_| ()),
                Err(OniroError::Busy)
            ),
            "the returned stepper holds the run exclusivity for its whole life"
        );
        drop(trainer);
        assert!(
            crate::try_acquire_runtime_lease().is_ok(),
            "dropping the stepper releases the same single guard"
        );
    }

    /// Everything in a source file BEFORE its unit-test module. Tests legitimately reach for the
    /// public lease seam (`crate::try_acquire_runtime_lease`) to prove the reverse direction;
    /// production entry points must not take the private lease themselves.
    #[must_use]
    fn production_section(relative: &str) -> String {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(relative);
        let source = fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("expected {relative} to exist: {error}"));
        match source.find("\nmod tests {") {
            Some(index) => source[..index].to_string(),
            None => source,
        }
    }

    /// Guard against bare lease acquisition: the in-tree browser seam may not take a bare
    /// [`crate::runtime::RuntimeLease`], and neither may the wrapper that carries the hold past
    /// this function's return. The private [`crate::runtime::RuntimeContext`] adopts that same
    /// single guard, so a bare acquisition would be a regression.
    ///
    /// The DETACHED GPU browser (`crates/oniro_web_gpu/src/backend/gpu_backend.rs`) is deliberately NOT
    /// covered: it keeps the public `hatch:runtime-lease`, because `RuntimeContext` is `pub(crate)`
    /// and that consumer needs run exclusivity, not a context. `crates/oniro/tests/api_policy.rs`
    /// pins that hatch and its detached consumer from the other side.
    #[test]
    fn the_browser_step_trainer_seam_admits_through_the_runtime_context_only() {
        let web = production_section("src/web.rs");
        assert!(
            !web.contains("RuntimeLease::try_acquire"),
            "src/web.rs still takes a bare runtime lease; the browsers admit through \
             `RuntimeContext::for_training`, which ADOPTS that same single runtime-lease guard"
        );
        assert_eq!(
            web.matches("RuntimeContext::for_training").count(),
            1,
            "src/web.rs must construct training contexts at exactly one admission site, shared by \
             every browser entry point"
        );

        // The wrapper that outlives `build_step_trainer` must carry the CONTEXT, not a bare lease:
        // that hold is the whole reason the browser stepper is operation-scoped.
        let runtime = format!(
            "{}\n{}",
            production_section("src/runtime.rs"),
            fs::read_to_string(
                Path::new(env!("CARGO_MANIFEST_DIR")).join("src/runtime/leased_step_trainer.rs"),
            )
            .expect("leased step-trainer owner exists")
        );
        assert!(
            !runtime.contains("_lease: RuntimeLease"),
            "the browser step-trainer wrapper must hold a `RuntimeContext`, not a bare lease"
        );
        assert!(
            runtime.contains("_context: RuntimeContext"),
            "the browser step-trainer wrapper must keep its adopted context alive for the whole \
             life of the returned stepper"
        );
    }
}
