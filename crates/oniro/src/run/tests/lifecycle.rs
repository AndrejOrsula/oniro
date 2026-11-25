use super::population;
use crate::run::RunArtifacts;
use crate::{registry, run, sac_continuous};
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::path::Path;
#[cfg(unix)]
use std::path::PathBuf;
use std::rc::Rc;
use std::{fs, mem};

#[test]
fn evaluation_seed_override_uses_verified_checkpoint_config() {
    let _guard = crate::test_rng_guard();
    let run_dir =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/policy_export/ppo_discrete");
    let config_path = run_dir.join("config.toml");
    let archived_config = fs::read(&config_path).expect("read succeeds");

    let report =
        crate::evaluate_run_with_seed(&run_dir, 1, 42).expect("evaluate_run_with_seed succeeds");
    let mut expected_config =
        crate::RunConfig::load(&config_path).expect("RunConfig::load succeeds");
    expected_config.run.seed = 42;
    let artifacts = RunArtifacts::at(run_dir);
    let verified = artifacts.verify(None).expect("verify succeeds");
    let algo = registry::find_algo("ppo").expect("find_algo succeeds");
    let expected_returns = algo
        .eval(
            &expected_config,
            &verified.snapshot.checkpoint_dir(),
            1,
            None,
        )
        .expect("eval succeeds");

    assert_eq!(report.evaluation_seed(), 42);
    assert_eq!(report.returns(), expected_returns);
    assert_eq!(
        fs::read(config_path).expect("read succeeds"),
        archived_config
    );
}

/// A run that fails before producing anything RELEASES its claim, so retrying a broken config
/// does not litter the run root with abandoned `-<n>` siblings — the claim must not turn every
/// failed attempt into a permanent directory. `[train] hidden = 0` is the case: `RunConfig`
/// validation passes it (`hidden` is per-algo), and `ReinforceConfig::validate` rejects it INSIDE
/// `algo.train`, i.e. after the directory has been claimed and its `config.toml` written but
/// before any env, weight or checkpoint exists.
///
/// Nothing here trains, so the process-global Flex init RNG is never touched — but this test
/// STILL takes `test_rng_guard`, because that guard's second duty is serialising the runtime
/// lease and `RuntimeContext::for_training` takes the lease as its first act, before any
/// validation. Reasoning about the RNG duty alone is what made this test unguarded, and an
/// unguarded lease holder does not merely slow its neighbours down: the lease REFUSES rather
/// than queues, so the guarded training tests around it failed with `Busy`. Measured before the
/// fix at 4 failures in 80 runs of `run::tests::`.
#[test]
fn a_failed_run_that_wrote_nothing_releases_its_claimed_directory() {
    let _guard = crate::test_rng_guard(); // serialise on the process-wide runtime lease
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let root = tmp.path().join("runs");
    // Tier pinned: the failure this needs is `ReinforceConfig::validate` rejecting `hidden = 0`
    // INSIDE `algo.train` — after the directory is claimed, before anything is written — and
    // that is the CPU trainer's own tier check. Under `Auto` a `--features wedge` build resolves to
    // the GPU-resident dispatch, which brings a device up and fails (if at all) somewhere else
    // entirely, so the assertions would be about code the test never executed. See
    // `RunConfig::with_tier`.
    let mut config = crate::RunConfig::default()
        .with_run_root(&root)
        .with_steps(1)
        .with_tier(crate::Tier::Cpu);
    config.train.hidden = 0;

    // Twice: the SECOND attempt is the one that would have taken a `-2` sibling.
    for attempt in 1..=2 {
        let err = crate::run_training(&config).expect_err("hidden = 0 must be rejected");
        assert!(
            err.to_string().contains("hidden"),
            "attempt {attempt} must fail on the zeroed knob, got: {err}"
        );
        assert!(
            !root.exists()
                || fs::read_dir(&root)
                    .expect("read_dir succeeds")
                    .next()
                    .is_none(),
            "attempt {attempt} left an abandoned run directory behind"
        );
    }
}

/// Takes `test_rng_guard` for the lease, not the RNG: `run_training_resume` reaches
/// `RuntimeContext::for_training`, which acquires the process-wide lease BEFORE the resume
/// validation this test is about, so an unguarded run of it can refuse a concurrent guarded
/// training test with `Busy`. See the guard's own docs for the rule.
#[test]
fn rejected_resume_does_not_claim_a_run_directory() {
    let _guard = crate::test_rng_guard(); // serialise on the process-wide runtime lease
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let root = tmp.path().join("runs");
    let ancestor = tmp.path().join("ancestor");
    fs::create_dir_all(ancestor.join("checkpoints")).expect("create_dir_all succeeds");
    fs::write(ancestor.join("checkpoints/meta.json"), "not json").expect("write succeeds");

    let config = crate::RunConfig::default()
        .with_run_root(&root)
        .with_steps(1)
        .with_tier(crate::Tier::Cpu);
    crate::run_training_resume(&config, &ancestor)
        .expect_err("malformed ancestor metadata must reject resume");

    assert!(
        !root.exists(),
        "read-only resume validation must happen before the run directory is claimed"
    );
}

#[test]
fn sac_width_eight_update_reports_a_critic_loss() {
    let _guard = crate::test_rng_guard();
    let temp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = crate::RunConfig::default()
        .with_run_root(temp.path().join("ancestor"))
        .with_steps(2)
        .with_tier(crate::Tier::Cpu);
    config.train.algo = "sac".into();
    config.train.env = "mountaincar".into();
    config.sac.hidden = 8;
    config.sac.batch_size = 2;
    config.sac.warmup_steps = 0;
    config.sac.eval_max_steps = 2;
    config.sac.eval_episodes = 1;
    let trained = crate::run_training(&config).expect("run_training succeeds");
    let metrics = fs::read_to_string(trained.run_dir().join("metrics.jsonl"))
        .expect("read_to_string succeeds");
    let events: Vec<serde_json::Value> = metrics
        .lines()
        .map(|line| serde_json::from_str(line).expect("from_str succeeds"))
        .collect();
    assert!(
        events.iter().any(|e| e["values"]["critic_loss"]
            .as_f64()
            .is_some_and(|v| v.is_finite() && v != 0.0)),
        "{metrics}"
    );
}

/// The crash-safe half of the observer, at the seam (no trainer in the tree can be asked to die
/// mid-round): the round loop's points land in `metrics.jsonl` AS THEY HAPPEN, so a run that
/// never returns from `algo.train` still leaves the rounds it finished — and the authoritative
/// end-of-run write then TRUNCATES them, so a completed run's file is unchanged by any of this.
#[test]
fn a_streamed_round_curve_survives_a_run_that_never_finished() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let metrics_path = tmp.path().join("metrics.jsonl");

    {
        let _observer = run::install_observer(&metrics_path, None);
        assert!(
            !metrics_path.exists(),
            "installing the observer must not create the file — a trainer that streams \
             nothing has to leave the run directory exactly as it was"
        );
        run::round_tick(0, 1.5, None, None, &[]).expect("no hook, so no abort");
        run::round_tick(1, 0.5, Some(42.0), None, &[]).expect("no hook, so no abort");
    }

    let streamed = fs::read_to_string(&metrics_path).expect("the partial curve exists");
    let lines: Vec<&str> = streamed.lines().collect();
    let [first_line, second_line] = lines.as_slice() else {
        panic!("one line per completed round: {streamed}");
    };
    let first: crate::MetricEvent = serde_json::from_str(first_line).expect("from_str succeeds");
    assert_eq!((first.step(), first.name()), (0, "round"));
    assert_eq!(first.values().get("loss"), Some(&1.5));
    assert_eq!(
        first.values().get("return"),
        None,
        "a non-eval round must not fabricate a return"
    );
    let second: crate::MetricEvent = serde_json::from_str(second_line).expect("from_str succeeds");
    assert_eq!(second.values().get("return"), Some(&42.0));

    // What `run_training_impl` does once the trainer returns: the algorithm's own events replace
    // the partial ones rather than appending to them.
    fs::write(&metrics_path, "{\"authoritative\":true}\n").expect("write succeeds");
    assert_eq!(
        fs::read_to_string(&metrics_path).expect("read_to_string succeeds"),
        "{\"authoritative\":true}\n"
    );
}

#[cfg(unix)]
#[expect(
    clippy::too_many_lines,
    reason = "builds and validates managed checkpoint fixtures"
)]
fn managed_checkpoint_authority_fixture(family: &str, env: &str, pixel: Option<usize>) {
    struct ReplaceRun {
        run: PathBuf,
        original: PathBuf,
        replaced: bool,
    }
    impl crate::RunObserver for ReplaceRun {
        fn observe(&mut self, event: crate::RunEvent<'_>) -> crate::Result<()> {
            if !self.replaced && matches!(event, crate::RunEvent::Progress(_)) {
                self.replaced = true;
                fs::rename(&self.run, &self.original)?;
                fs::create_dir_all(self.run.join(".checkpoints-staging"))?;
                fs::write(self.run.join("sentinel"), b"external run")?;
                fs::write(
                    self.run.join(".checkpoints-staging/sentinel"),
                    b"external staging",
                )?;
            }
            Ok(())
        }
    }
    let _guard = crate::test_rng_guard();
    {
        let tmp = tempfile::tempdir().expect("tempdir succeeds");
        let mut config = crate::RunConfig::default()
            .with_run_root(tmp.path().join("runs"))
            .with_steps(1)
            .with_tier(crate::Tier::Cpu);
        config.train.algo = family.into();
        config.train.env = env.into();
        config.train.pixel = pixel;
        config.run.num_envs = 2;
        config.train.normalize_obs = true;
        config.train.normalize_reward = true;
        match family {
            "reinforce" => {
                if env == "cartpole" {
                    config.train.episodes_per_update = 2;
                }
                config.train.max_episode_steps = 4;
                config.reinforce_continuous.hidden = 16;
                config.reinforce_continuous.episodes_per_update = 2;
                config.reinforce_continuous.eval_every = 1;
                config.reinforce_continuous.eval_episodes = 1;
            }
            "ppo" => {
                config.ppo.hidden = 16;
                config.ppo.rollout_steps = 4;
                config.ppo.max_episode_steps = 4;
                config.ppo.epochs = 1;
                config.ppo.minibatches = 1;
                config.ppo.eval_every = 1;
                config.ppo.eval_episodes = 1;
                config.ppo.eval_max_steps = 4;
            }
            "sac" => {
                config.sac.hidden = 16;
                config.sac.batch_size = 2;
                config.sac.warmup_steps = 0;
                config.sac.updates_per_iter = 1;
                config.sac.max_episode_steps = 4;
                config.sac.eval_every = 1;
                config.sac.eval_episodes = 1;
                config.sac.eval_max_steps = 4;
            }
            "dreamer" => {
                config.run.num_envs = 1;
                config.train.normalize_obs = false;
                config.train.normalize_reward = false;
                config.train.max_episode_steps = 8;
                config.dreamer.pretrain_wm_steps = 1;
                config.dreamer.episodes_per_round = 1;
                config.dreamer.wm_steps_per_round = 1;
                config.dreamer.ac_steps_per_round = 1;
                config.dreamer.imag_batch = 4;
                config.dreamer.imag_horizon = 2;
                config.dreamer.eval_every = 1;
                config.dreamer.eval_episodes_real = 1;
                config.world_model.batch_size = 4;
                config.world_model.window = 4;
                config.world_model.warmup = 1;
                config.world_model.snapshot_count = 1;
                config.world_model.episodes_per_snapshot = 1;
                config.world_model.rssm.hidden = 16;
                config.world_model.rssm.groups = 2;
                config.world_model.rssm.classes = 4;
                config.world_model.rssm.feature = 16;
            }
            "tdmpc2" => {
                config.run.num_envs = 1;
                config.train.normalize_obs = false;
                config.train.normalize_reward = false;
                config.train.max_episode_steps = 8;
                config.tdmpc2.hidden = 16;
                config.tdmpc2.latent = 8;
                config.tdmpc2.horizon = 2;
                config.tdmpc2.train_horizon = 2;
                config.tdmpc2.batch_size = 4;
                config.tdmpc2.prefill_episodes = 1;
                config.tdmpc2.episodes_per_round = 1;
                config.tdmpc2.updates_per_round = 1;
                config.tdmpc2.eval_every = 1;
                config.tdmpc2.eval_episodes = 1;
                config.tdmpc2_continuous.hidden = 16;
                config.tdmpc2_continuous.latent = 8;
                config.tdmpc2_continuous.horizon = 2;
                config.tdmpc2_continuous.batch_size = 4;
                config.tdmpc2_continuous.prefill_episodes = 1;
                config.tdmpc2_continuous.episodes_per_round = 1;
                config.tdmpc2_continuous.updates_per_round = 1;
                config.tdmpc2_continuous.eval_every = 1;
                config.tdmpc2_continuous.eval_episodes = 1;
                config.tdmpc2_continuous.plan_samples = 4;
                config.tdmpc2_continuous.plan_pi_samples = 0;
                config.tdmpc2_continuous.plan_elites = 2;
                config.tdmpc2_continuous.plan_iters = 1;
            }
            _ => unreachable!("fixture only covers the named families"),
        }
        let run = config.run_dir();
        let original = tmp.path().join("original-run");
        crate::run_training_with_observer(
            &config,
            None,
            ReplaceRun {
                run: run.clone(),
                original: original.clone(),
                replaced: false,
            },
        )
        .unwrap_or_else(|error| {
            panic!("{env}: managed checkpoint save must keep its claim: {error}")
        });
        let mut names = if family == "dreamer" {
            vec![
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
                "replay.json",
                "progress.json",
            ]
        } else if family == "tdmpc2" {
            let mut names = vec![
                "latent_model.safetensors",
                "q.safetensors",
                "nets_state.bpk",
                "target_q.safetensors",
                "optim.bpk",
                "replay.json",
                "progress.json",
            ];
            if env == "pendulum" {
                names.extend(["policy.safetensors", "pi_optim.bpk", "policy_state.bpk"]);
            }
            names
        } else {
            vec![
                "policy.safetensors",
                "policy_state.bpk",
                "policy_optim.bpk",
                "norm_state.json",
            ]
        };
        if family == "sac" {
            names.extend([
                "critic_state.bpk",
                "critic_optim.bpk",
                "target_q.safetensors",
                "sac_state.json",
                "replay.json",
            ]);
        }
        for name in names {
            assert!(
                original.join("checkpoints").join(name).is_file(),
                "{env}: missing {name}"
            );
            assert!(
                !run.join(".checkpoints-staging").join(name).exists(),
                "{env}: redirected {name}"
            );
        }
        assert_eq!(
            fs::read(run.join("sentinel")).expect("read succeeds"),
            b"external run"
        );
        assert_eq!(
            fs::read(run.join(".checkpoints-staging/sentinel")).expect("read succeeds"),
            b"external staging"
        );
        crate::evaluate_run(&original, 1).expect("evaluate_run succeeds");
        let resumed = config.with_run_root(tmp.path().join("resume"));
        crate::run_training_resume(&resumed, &original).expect("run_training_resume succeeds");
    }
}

#[cfg(unix)]
#[test]
fn managed_reinforce_checkpoints_keep_discrete_claimed_authority() {
    managed_checkpoint_authority_fixture("reinforce", "cartpole", None);
}

#[cfg(unix)]
#[test]
fn managed_reinforce_checkpoints_keep_continuous_claimed_authority() {
    managed_checkpoint_authority_fixture("reinforce", "pendulum", None);
}

#[cfg(unix)]
#[test]
fn managed_ppo_checkpoints_keep_discrete_claimed_authority() {
    managed_checkpoint_authority_fixture("ppo", "cartpole", None);
}

#[cfg(unix)]
#[test]
fn managed_ppo_checkpoints_keep_continuous_claimed_authority() {
    managed_checkpoint_authority_fixture("ppo", "pendulum", None);
}

#[cfg(unix)]
#[test]
fn managed_sac_checkpoints_keep_discrete_claimed_authority() {
    managed_checkpoint_authority_fixture("sac", "cartpole", None);
}

#[cfg(unix)]
#[test]
fn managed_sac_checkpoints_keep_continuous_claimed_authority() {
    managed_checkpoint_authority_fixture("sac", "pendulum", None);
}

#[cfg(unix)]
#[test]
fn managed_dreamer_checkpoints_keep_discrete_claimed_authority() {
    managed_checkpoint_authority_fixture("dreamer", "cartpole", None);
}

#[cfg(unix)]
#[test]
fn managed_dreamer_checkpoints_keep_continuous_claimed_authority() {
    managed_checkpoint_authority_fixture("dreamer", "pendulum", None);
}

#[cfg(unix)]
#[test]
fn managed_dreamer_checkpoints_keep_pixel_claimed_authority() {
    managed_checkpoint_authority_fixture("dreamer", "cartpole", Some(16));
}

#[cfg(unix)]
#[test]
fn managed_tdmpc2_checkpoints_keep_discrete_claimed_authority() {
    managed_checkpoint_authority_fixture("tdmpc2", "cartpole", None);
}

#[cfg(unix)]
#[test]
fn managed_tdmpc2_checkpoints_keep_continuous_claimed_authority() {
    managed_checkpoint_authority_fixture("tdmpc2", "pendulum", None);
}

#[cfg(unix)]
#[test]
fn managed_tdmpc2_checkpoints_keep_pixel_claimed_authority() {
    managed_checkpoint_authority_fixture("tdmpc2", "cartpole", Some(16));
}

#[test]
fn public_observer_receives_progress_then_one_final_curve() {
    struct Recorder(Rc<RefCell<Vec<String>>>);

    impl crate::RunObserver for Recorder {
        fn observe(&mut self, event: crate::RunEvent<'_>) -> crate::Result<()> {
            let label = match event {
                crate::RunEvent::Progress(metric) => format!("progress:{}", metric.step()),
                crate::RunEvent::MetricsFinalized(metrics) => {
                    format!("final:{}", metrics.len())
                }
                crate::RunEvent::ConfigUpdated(update) => format!("config:{}", update.step()),
            };
            self.0.borrow_mut().push(label);
            Ok(())
        }
    }

    let _guard = crate::test_rng_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = crate::RunConfig::default()
        .with_run_root(tmp.path().join("runs"))
        .with_steps(1)
        .with_tier(crate::Tier::Cpu);
    config.train.episodes_per_update = 1;
    config.train.max_episode_steps = 4;

    let seen = Rc::new(RefCell::new(Vec::new()));
    crate::run_training_with_observer(&config, None, Recorder(Rc::clone(&seen)))
        .expect("observed run succeeds");

    let seen = seen.borrow();
    assert_eq!(seen.first().map(String::as_str), Some("progress:0"));
    assert_eq!(
        seen.iter()
            .filter(|event| event.starts_with("final:"))
            .count(),
        1,
        "authoritative metrics must be delivered exactly once: {seen:?}"
    );
}

/// The `health.*` keys a managed CPU run attaches to its progress events (their union), and
/// its authoritative curve (`metrics.jsonl`).
#[must_use]
pub(super) fn health_of_a_managed_run(
    config: &crate::RunConfig,
) -> (BTreeSet<String>, Vec<crate::MetricEvent>) {
    let _guard = crate::test_rng_guard();
    let (progress, curve, _) = observed_run(config, None);
    (progress, curve)
}

/// [`health_of_a_managed_run`] for a caller already holding the RNG guard, optionally
/// resuming, with the run's result.
#[must_use]
pub(super) fn observed_run(
    config: &crate::RunConfig,
    resume: Option<&Path>,
) -> (BTreeSet<String>, Vec<crate::MetricEvent>, crate::RunResult) {
    type Seen = Rc<RefCell<(BTreeSet<String>, Vec<crate::MetricEvent>)>>;
    struct Recorder(Seen);

    impl crate::RunObserver for Recorder {
        fn observe(&mut self, event: crate::RunEvent<'_>) -> crate::Result<()> {
            let mut seen = self.0.borrow_mut();
            match event {
                crate::RunEvent::Progress(metric) => seen.0.extend(
                    metric
                        .values()
                        .keys()
                        .filter(|key| key.starts_with("health."))
                        .cloned(),
                ),
                crate::RunEvent::MetricsFinalized(metrics) => seen.1 = metrics.to_vec(),
                crate::RunEvent::ConfigUpdated(_) => {}
            }
            Ok(())
        }
    }

    let seen = Seen::default();
    let result = crate::run_training_with_observer(config, resume, Recorder(Rc::clone(&seen)))
        .expect("observed run succeeds");
    let (progress, curve) = seen.take();
    (progress, curve, result)
}

/// The `health.*` keys over `events` (their union).
#[must_use]
pub(super) fn health_keys(events: &[crate::MetricEvent]) -> BTreeSet<String> {
    events
        .iter()
        .flat_map(|event| event.values().keys())
        .filter(|key| key.starts_with("health."))
        .cloned()
        .collect()
}

#[must_use]
pub(super) fn health_key_set(names: &[&str]) -> BTreeSet<String> {
    names.iter().map(|name| format!("health.{name}")).collect()
}

/// Every PPO iteration reports its update health beside its loss.
#[test]
fn a_ppo_run_reports_update_health_on_progress_and_in_its_curve() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = crate::RunConfig::default()
        .with_run_root(tmp.path().join("runs"))
        .with_steps(2)
        .with_tier(crate::Tier::Cpu);
    config.train.algo = "ppo".to_string();
    config.ppo.hidden = 8;
    config.ppo.rollout_steps = 16;
    config.ppo.epochs = 2;
    config.ppo.minibatches = 2;
    config.ppo.eval_episodes = 1;
    config.ppo.eval_max_steps = 8;
    let (progress, curve) = health_of_a_managed_run(&config);
    let expected = health_key_set(&[
        "approx_kl",
        "clip_fraction",
        "entropy",
        "explained_variance",
        "grad_norm",
    ]);
    assert_eq!(progress, expected);
    assert_eq!(health_keys(&curve), expected);
    for event in &curve {
        let value = |name: &str| event.values()[&format!("health.{name}")];
        assert!(value("approx_kl") >= 0.0, "{event:?}");
        assert!((0.0..=1.0).contains(&value("clip_fraction")), "{event:?}");
        assert!(value("entropy") > 0.0, "{event:?}");
        assert!(value("grad_norm") > 0.0, "{event:?}");
    }
}

/// With `ppo.kl_target`, each update's learning rate is the previous one
/// adapted by its approximate KL, reported as `health.learning_rate`, persisted in
/// `ppo_state.json` and restored by resume. Without it no file is written.
#[test]
fn a_kl_targeted_ppo_run_adapts_persists_and_resumes_its_learning_rate() {
    use crate::ppo::learner::{self, PPO_STATE_FILE};

    let _guard = crate::test_rng_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = crate::RunConfig::default()
        .with_run_root(tmp.path().join("runs"))
        .with_steps(3)
        .with_tier(crate::Tier::Cpu);
    config.train.algo = "ppo".to_string();
    config.ppo.hidden = 8;
    config.ppo.rollout_steps = 16;
    config.ppo.epochs = 4;
    config.ppo.minibatches = 2;
    config.ppo.learning_rate = 1.0e-3;
    config.ppo.eval_episodes = 1;
    config.ppo.eval_max_steps = 8;
    // A target no update reaches half of, so the rate grows by 1.5 per update.
    let target = 1.0;
    config.ppo.kl_target = Some(target);

    let (_, curve, first) = observed_run(&config, None);
    let rates: Vec<f64> = curve
        .iter()
        .map(|event| event.values()["health.learning_rate"])
        .collect();
    let mut expected = vec![1.0e-3];
    for event in &curve[..curve.len() - 1] {
        let previous = *expected.last().expect("a last item is present");
        expected.push(learner::kl_adapted_learning_rate(
            previous,
            event.values()["health.approx_kl"],
            f64::from(target),
        ));
    }
    assert_eq!(rates, expected);
    assert!(rates[2] > rates[0], "{rates:?}");
    assert!(
        first
            .checkpoint_file_paths()
            .iter()
            .any(|path| path.ends_with(PPO_STATE_FILE))
    );

    // The resumed run continues from the rate the first one left, not from `learning_rate`.
    let last = curve.last().expect("a last item is present").values();
    let resumed_rate = learner::kl_adapted_learning_rate(
        last["health.learning_rate"],
        last["health.approx_kl"],
        f64::from(target),
    );
    config.run.slug = "resumed".to_string();
    config.run.steps = 1;
    let (_, resumed, _) = observed_run(&config, Some(first.run_dir()));
    assert_eq!(resumed[0].values()["health.learning_rate"], resumed_rate);

    config.run.slug = "fixed".to_string();
    config.ppo.kl_target = None;
    let (_, curve, fixed) = observed_run(&config, None);
    assert!(
        curve
            .iter()
            .all(|event| !event.values().contains_key("health.learning_rate"))
    );
    assert!(
        !fixed
            .checkpoint_file_paths()
            .iter()
            .any(|path| path.ends_with(PPO_STATE_FILE))
    );
}

/// What a [`LiveUpdater`] saw of a run.
#[derive(Default)]
pub(super) struct LiveSeen {
    pub(super) losses: Vec<f64>,
    pub(super) transitions: Vec<f64>,
    pub(super) updates: Vec<crate::MetricEvent>,
    pub(super) curve: Vec<crate::MetricEvent>,
}

/// An observer requesting `updates` after the progress event of iteration `at`.
struct LiveUpdater {
    at: u64,
    updates: Vec<crate::ConfigUpdate>,
    seen: Rc<RefCell<LiveSeen>>,
}

impl crate::RunObserver for LiveUpdater {
    fn observe(&mut self, event: crate::RunEvent<'_>) -> crate::Result<()> {
        let mut seen = self.seen.borrow_mut();
        match event {
            crate::RunEvent::Progress(metric) => {
                seen.losses.push(metric.values()["loss"]);
                seen.transitions
                    .push(metric.values().get("transitions").copied().unwrap_or(0.0));
            }
            crate::RunEvent::ConfigUpdated(update) => seen.updates.push(update.clone()),
            crate::RunEvent::MetricsFinalized(metrics) => seen.curve = metrics.to_vec(),
        }
        Ok(())
    }

    fn config_updates(
        &mut self,
        progress: &crate::MetricEvent,
    ) -> crate::Result<Vec<crate::ConfigUpdate>> {
        Ok(if progress.step() == self.at {
            mem::take(&mut self.updates)
        } else {
            Vec::new()
        })
    }
}

/// Run `config` with a [`LiveUpdater`], for a caller holding the RNG guard.
pub(super) fn live_updated_run(
    config: &crate::RunConfig,
    at: u64,
    updates: &[(&str, f64)],
) -> crate::Result<(LiveSeen, crate::RunResult)> {
    let seen = Rc::<RefCell<LiveSeen>>::default();
    let observer = LiveUpdater {
        at,
        updates: updates
            .iter()
            .map(|(key, value)| crate::ConfigUpdate::new(*key, *value))
            .collect(),
        seen: Rc::clone(&seen),
    };
    let result = crate::run_training_with_observer(config, None, observer)?;
    Ok((seen.take(), result))
}

#[must_use]
pub(super) fn live_ppo_config(root: &Path, steps: u64) -> crate::RunConfig {
    let mut config = crate::RunConfig::default()
        .with_run_root(root.join("runs"))
        .with_steps(steps)
        .with_tier(crate::Tier::Cpu);
    config.train.algo = "ppo".to_string();
    config.ppo.hidden = 8;
    config.ppo.rollout_steps = 16;
    config.ppo.epochs = 2;
    config.ppo.minibatches = 2;
    config.ppo.eval_episodes = 1;
    config.ppo.eval_max_steps = 8;
    config
}

/// An update requested at an iteration boundary is validated, reported with
/// its step and effective value, kept at the end of `metrics.jsonl`, and trains every later
/// iteration; a learning-rate update restarts the `kl_target` adaptation from the new rate.
#[test]
fn a_live_ppo_update_applies_from_the_next_iteration_and_is_logged_with_its_step() {
    use crate::ppo::learner;

    let _guard = crate::test_rng_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = live_ppo_config(tmp.path(), 3);
    config.ppo.learning_rate = 1.0e-3;
    config.ppo.kl_target = Some(1.0);
    let (seen, result) = live_updated_run(
        &config,
        0,
        &[("ppo.learning_rate", 2.0e-3), ("ppo.clip", 0.3)],
    )
    .expect("live_updated_run succeeds");

    let expected = crate::MetricEvent::new(0, "config", "config.update")
        .with_value("ppo.learning_rate", 2.0e-3)
        .with_value("ppo.clip", f64::from(0.3f32));
    assert_eq!(seen.updates, vec![expected.clone()]);
    let (update, curve) = seen.curve.split_last().expect("split_last succeeds");
    assert_eq!(update, &expected);
    let rates: Vec<f64> = curve
        .iter()
        .map(|event| event.values()["health.learning_rate"])
        .collect();
    let adapted =
        learner::kl_adapted_learning_rate(2.0e-3, curve[1].values()["health.approx_kl"], 1.0);
    assert_eq!(rates, vec![1.0e-3, 2.0e-3, adapted]);
    let metrics = fs::read_to_string(result.run_dir().join("metrics.jsonl"))
        .expect("read_to_string succeeds");
    let last: crate::MetricEvent =
        serde_json::from_str(metrics.lines().last().expect("a last item is present"))
            .expect("from_str succeeds");
    assert_eq!(last, expected);
    // The archived config stays the requested one.
    let archived =
        fs::read_to_string(result.run_dir().join("config.toml")).expect("read_to_string succeeds");
    let archived: crate::RunConfig = toml::from_str(&archived).expect("from_str succeeds");
    assert_eq!(archived.ppo.learning_rate, 1.0e-3);

    // A loss weight changes the update of the next iteration, not of the one that reported.
    config.ppo.kl_target = None;
    config.run.steps = 2;
    config.run.slug = "fixed".to_string();
    let (fixed, _) = live_updated_run(&config, 0, &[]).expect("live_updated_run succeeds");
    config.run.slug = "entropy".to_string();
    let (updated, _) = live_updated_run(&config, 0, &[("ppo.entropy_coef", 0.1)])
        .expect("live_updated_run succeeds");
    assert_eq!(fixed.losses[0], updated.losses[0]);
    assert_ne!(fixed.losses[1], updated.losses[1]);
    assert!(fixed.updates.is_empty());
    assert!(fixed.curve.iter().all(|event| event.phase() != "config"));
}

///  on SAC: the step sizes and Polyak rate change from the next iteration.
#[test]
fn a_live_sac_update_applies_from_the_next_iteration() {
    let _guard = crate::test_rng_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = crate::RunConfig::default()
        .with_run_root(tmp.path().join("runs"))
        .with_steps(8)
        .with_tier(crate::Tier::Cpu);
    config.train.algo = "sac".to_string();
    config.sac.hidden = 16;
    config.sac.warmup_steps = 4;
    config.sac.batch_size = 4;
    config.sac.eval_episodes = 1;
    config.sac.eval_max_steps = 8;
    let (fixed, _) = live_updated_run(&config, 4, &[]).expect("live_updated_run succeeds");
    config.run.slug = "updated".to_string();
    let updates = [
        ("sac.learning_rate", 1.0e-2),
        ("sac.alpha_lr", 1.0e-2),
        ("sac.tau", 0.5),
    ];
    let (live, _) = live_updated_run(&config, 4, &updates).expect("live_updated_run succeeds");
    let [update] = live.updates.as_slice() else {
        panic!("one live update expected: {:?}", live.updates);
    };
    assert_eq!(update.step(), 4);
    assert_eq!(fixed.losses[..=4], live.losses[..=4]);
    assert_ne!(fixed.losses, live.losses);
}

/// Live update rejection cases include a key outside the run's allow-list, a value its validation refuses, a
/// non-finite value and a run of a family without live keys all abort with `InvalidConfig`.
#[test]
fn a_live_update_outside_the_allow_list_or_range_aborts_the_run() {
    type Refusal<'a> = (&'a str, &'a [(&'a str, f64)], &'a str);
    let _guard = crate::test_rng_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = live_ppo_config(tmp.path(), 2);
    let refusals: [Refusal<'_>; 3] = [
        ("identity", &[("ppo.hidden", 16.0)], "not updatable"),
        ("range", &[("ppo.clip", 0.9)], "ppo.clip"),
        (
            "finite",
            &[("ppo.entropy_coef", f64::NAN)],
            "must be finite",
        ),
    ];
    for (slug, updates, message) in refusals {
        config.run.slug = slug.to_string();
        let error = live_updated_run(&config, 0, updates)
            .err()
            .expect("refused");
        assert!(
            matches!(error, crate::OniroError::InvalidConfig(_))
                && error.to_string().contains(message),
            "{slug}: {error}"
        );
    }
    config.train.algo = "reinforce".to_string();
    config.run.slug = "reinforce".to_string();
    let error = live_updated_run(&config, 0, &[("ppo.clip", 0.3)])
        .err()
        .expect("refused");
    assert!(
        error.to_string().contains("accepts no live config updates"),
        "{error}"
    );
}

/// PPO's learning-rate and entropy schedules follow their family over the
/// run's horizon, report the values each update used, and a resumed segment chain on one
/// `[run] schedule_steps` span continues the schedule where the previous segment stopped,
/// while a resume without a span restarts its own schedule from 0, as `schedule_steps`
/// documents. A default config archives no schedule key.
#[test]
fn a_scheduled_ppo_run_follows_its_schedule_family_across_segments() {
    let _guard = crate::test_rng_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let plain = live_ppo_config(tmp.path(), 1);
    let archived = plain.to_toml_string().expect("to_toml_string succeeds");
    for key in ["_shape", "_final_ratio", "_warmup ", "_warmup="] {
        assert!(!archived.contains(key), "{key}: {archived}");
    }

    let mut config = live_ppo_config(tmp.path(), 4);
    config.ppo.learning_rate = 1.0e-3;
    config.ppo.lr_shape = crate::ScheduleShape::Linear;
    config.ppo.lr_final_ratio = 0.25;
    config.ppo.entropy_shape = crate::ScheduleShape::Cosine;
    config.ppo.entropy_final_ratio = 0.0;
    config.ppo.entropy_warmup = 0.25;
    let (_, curve, _) = observed_run(&config, None);
    let values = |curve: &[crate::MetricEvent], key: &str| -> Vec<f64> {
        curve.iter().map(|event| event.values()[key]).collect()
    };
    let rates = values(&curve, "health.learning_rate");
    let expected: Vec<f64> = (0..4)
        .map(|position| 1.0e-3 * config.ppo.lr_schedule().multiplier(position, 4))
        .collect();
    assert_eq!(rates, expected);
    assert!((rates[3] - 0.25e-3).abs() < 1e-12, "{rates:?}");
    let entropy = values(&curve, "health.entropy_coef");
    let expected: Vec<f64> = (0..4)
        .map(|position| {
            let scale = config.ppo.entropy_schedule().multiplier(position, 4) as f32;
            f64::from(config.ppo.entropy_coef * scale)
        })
        .collect();
    assert_eq!(entropy, expected);
    assert_eq!(entropy[3], 0.0);

    // Two resumed segments of 2 on one 4-iteration span walk the same schedule.
    config.run.schedule_steps = Some(4);
    config.run.steps = 2;
    config.run.slug = "first".to_string();
    let (_, first, first_run) = observed_run(&config, None);
    config.run.schedule_offset = 2;
    config.run.slug = "second".to_string();
    let (_, second, _) = observed_run(&config, Some(first_run.run_dir()));
    let chained: Vec<f64> = values(&first, "health.learning_rate")
        .into_iter()
        .chain(values(&second, "health.learning_rate"))
        .collect();
    assert_eq!(chained, rates);

    // PPO restores no schedule position, so without a span the resume starts over.
    config.run.schedule_steps = None;
    config.run.schedule_offset = 0;
    config.run.slug = "unspanned".to_string();
    let (_, restarted, _) = observed_run(&config, Some(first_run.run_dir()));
    let own: Vec<f64> = (0..2)
        .map(|position| 1.0e-3 * config.ppo.lr_schedule().multiplier(position, 2))
        .collect();
    assert_eq!(values(&restarted, "health.learning_rate"), own);
    assert_eq!(own[0], 1.0e-3);
}

///  on SAC: the actor and critic step size follow the learning-rate schedule.
#[test]
fn a_scheduled_sac_run_reports_the_learning_rate_its_updates_used() {
    let _guard = crate::test_rng_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = crate::RunConfig::default()
        .with_run_root(tmp.path().join("runs"))
        .with_steps(8)
        .with_tier(crate::Tier::Cpu);
    config.train.algo = "sac".to_string();
    config.sac.hidden = 16;
    config.sac.warmup_steps = 4;
    config.sac.batch_size = 4;
    config.sac.eval_episodes = 1;
    config.sac.eval_max_steps = 8;
    config.sac.lr_shape = crate::ScheduleShape::Cosine;
    config.sac.lr_final_ratio = 0.1;
    let (_, curve, _) = observed_run(&config, None);
    let rates: Vec<Option<f64>> = curve
        .iter()
        .map(|event| event.values().get("health.learning_rate").copied())
        .collect();
    let schedule = config.sac.lr_schedule();
    let expected: Vec<Option<f64>> = (0..8)
        .map(|position| {
            (position >= 3).then(|| config.sac.learning_rate * schedule.multiplier(position, 8))
        })
        .collect();
    assert_eq!(rates, expected);
}

/// A two-round CPU Dreamer run on `env` small enough for a unit test.
#[must_use]
pub(super) fn tiny_dreamer_config(root: &Path, env: &str) -> crate::RunConfig {
    let mut config = crate::RunConfig::default()
        .with_run_root(root.join("runs"))
        .with_steps(2)
        .with_tier(crate::Tier::Cpu);
    config.train.algo = "dreamer".to_string();
    config.train.env = env.to_string();
    config.train.max_episode_steps = 8;
    config.dreamer.pretrain_wm_steps = 1;
    config.dreamer.episodes_per_round = 1;
    config.dreamer.wm_steps_per_round = 2;
    config.dreamer.ac_steps_per_round = 2;
    config.dreamer.imag_batch = 4;
    config.dreamer.imag_horizon = 2;
    config.dreamer.eval_every = 1;
    config.dreamer.eval_episodes_real = 1;
    config.dreamer.adv_return_ema = true;
    config.world_model.batch_size = 4;
    config.world_model.window = 4;
    config.world_model.warmup = 1;
    config.world_model.snapshot_count = 1;
    config.world_model.episodes_per_snapshot = 1;
    config.world_model.rssm.hidden = 16;
    config.world_model.rssm.groups = 2;
    config.world_model.rssm.classes = 4;
    config.world_model.rssm.feature = 16;
    config
}

/// A two-round CPU TD-MPC2 run on `env` (either action space) small enough for a unit test.
#[must_use]
pub(super) fn tiny_tdmpc2_config(root: &Path, env: &str) -> crate::RunConfig {
    let mut config = crate::RunConfig::default()
        .with_run_root(root.join("runs"))
        .with_steps(2)
        .with_tier(crate::Tier::Cpu);
    config.train.algo = "tdmpc2".to_string();
    config.train.env = env.to_string();
    config.train.max_episode_steps = 8;
    config.tdmpc2.hidden = 16;
    config.tdmpc2.latent = 8;
    config.tdmpc2.horizon = 2;
    config.tdmpc2.train_horizon = 2;
    config.tdmpc2.batch_size = 4;
    config.tdmpc2.prefill_episodes = 1;
    config.tdmpc2.episodes_per_round = 1;
    config.tdmpc2.updates_per_round = 2;
    config.tdmpc2.eval_every = 1;
    config.tdmpc2.eval_episodes = 1;
    config.tdmpc2_continuous.hidden = 16;
    config.tdmpc2_continuous.latent = 8;
    config.tdmpc2_continuous.horizon = 2;
    config.tdmpc2_continuous.batch_size = 4;
    config.tdmpc2_continuous.prefill_episodes = 1;
    config.tdmpc2_continuous.episodes_per_round = 1;
    config.tdmpc2_continuous.updates_per_round = 2;
    config.tdmpc2_continuous.eval_every = 1;
    config.tdmpc2_continuous.eval_episodes = 1;
    config.tdmpc2_continuous.plan_samples = 4;
    config.tdmpc2_continuous.plan_pi_samples = 0;
    config.tdmpc2_continuous.plan_elites = 2;
    config.tdmpc2_continuous.plan_iters = 1;
    config
}

/// Every CPU family's progress events carry the environment transitions its
/// collection stepped since the previous event (prefill included, evaluation excluded).
#[test]
fn every_cpu_family_reports_the_transitions_it_collected() {
    let _guard = crate::test_rng_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let transitions = |config: &crate::RunConfig| -> Vec<f64> {
        live_updated_run(config, u64::MAX, &[])
            .expect("live_updated_run succeeds")
            .0
            .transitions
    };

    let mut ppo = live_ppo_config(tmp.path(), 2);
    ppo.run.num_envs = 2;
    assert_eq!(transitions(&ppo), vec![32.0, 32.0]);

    let mut sac = crate::RunConfig::default()
        .with_run_root(tmp.path().join("runs"))
        .with_steps(3)
        .with_tier(crate::Tier::Cpu);
    sac.train.algo = "sac".to_string();
    sac.run.slug = "sac".to_string();
    sac.sac.hidden = 16;
    sac.sac.eval_episodes = 1;
    sac.sac.eval_max_steps = 8;
    assert_eq!(transitions(&sac), vec![1.0; 3]);

    let mut reinforce = crate::RunConfig::default()
        .with_run_root(tmp.path().join("runs"))
        .with_steps(2)
        .with_tier(crate::Tier::Cpu);
    reinforce.run.slug = "reinforce".to_string();
    reinforce.train.max_episode_steps = 8;
    reinforce.train.episodes_per_update = 2;
    for counted in transitions(&reinforce) {
        assert!((2.0..=16.0).contains(&counted), "{counted}");
    }

    for env in ["cartpole", "pendulum"] {
        let mut dreamer = tiny_dreamer_config(tmp.path(), env);
        dreamer.run.slug = format!("dreamer-{env}");
        let mut tdmpc2 = tiny_tdmpc2_config(tmp.path(), env);
        tdmpc2.run.slug = format!("tdmpc2-{env}");
        for config in [dreamer, tdmpc2] {
            let counted = transitions(&config);
            let [prefill, collected] = counted.as_slice() else {
                panic!(
                    "two transition counts expected for {}: {counted:?}",
                    config.run.slug
                );
            };
            // The first round also counts the prefill (and Dreamer's behavioural curriculum);
            // the second collects one capped episode.
            assert!(
                *prefill >= 1.0 && (1.0..=8.0).contains(collected),
                "{}: {counted:?}",
                config.run.slug
            );
        }
    }
}

/// What a [`Populated`] run's observer and controller saw.
#[derive(Default)]
pub(super) struct PopulationSeen {
    pub(super) updates: Vec<crate::MetricEvent>,
    pub(super) progress: Vec<crate::MetricEvent>,
    pub(super) decisions: Vec<(u64, Vec<crate::MemberReport>)>,
    pub(super) restored: Option<serde_json::Value>,
}

/// A population controller following a script: fixed member parameters, `exploit` at its
/// first decision, and `best` from its first decision on.
pub(super) struct ScriptedPopulation {
    pub(super) params: Vec<Vec<crate::ConfigUpdate>>,
    pub(super) exploit: Option<crate::MemberExploit>,
    pub(super) best: usize,
    pub(super) decided: bool,
    pub(super) experimental: bool,
    pub(super) seen: Rc<RefCell<PopulationSeen>>,
}

impl crate::PopulationController for ScriptedPopulation {
    fn members(&self) -> usize {
        self.params.len()
    }

    fn params(&self, member: usize) -> crate::Result<Vec<crate::ConfigUpdate>> {
        Ok(self.params[member].clone())
    }

    fn decide(
        &mut self,
        step: u64,
        reports: &[crate::MemberReport],
    ) -> crate::Result<Vec<crate::MemberExploit>> {
        self.seen
            .borrow_mut()
            .decisions
            .push((step, reports.to_vec()));
        self.decided = true;
        Ok(self.exploit.take().into_iter().collect())
    }

    fn best(&self) -> Option<usize> {
        self.decided.then_some(self.best)
    }

    fn snapshot(&self) -> crate::Result<serde_json::Value> {
        Ok(serde_json::json!({
            "decided": self.decided,
            "exploit_left": self.exploit.is_some(),
        }))
    }

    fn restore(&mut self, snapshot: &serde_json::Value) -> crate::Result<()> {
        self.decided = snapshot["decided"] == true;
        if snapshot["exploit_left"] == false {
            self.exploit = None;
        }
        self.seen.borrow_mut().restored = Some(snapshot.clone());
        Ok(())
    }

    fn experimental(&self) -> bool {
        self.experimental
    }
}

/// An observer offering a [`ScriptedPopulation`] and requesting `live`  updates after the
/// first iteration.
struct Populated {
    controller: ScriptedPopulation,
    live: Vec<crate::ConfigUpdate>,
}

impl crate::RunObserver for Populated {
    fn observe(&mut self, event: crate::RunEvent<'_>) -> crate::Result<()> {
        let mut seen = self.controller.seen.borrow_mut();
        match event {
            crate::RunEvent::Progress(metric) => seen.progress.push(metric.clone()),
            crate::RunEvent::ConfigUpdated(update) => seen.updates.push(update.clone()),
            crate::RunEvent::MetricsFinalized(_) => {}
        }
        Ok(())
    }

    fn config_updates(
        &mut self,
        _progress: &crate::MetricEvent,
    ) -> crate::Result<Vec<crate::ConfigUpdate>> {
        Ok(mem::take(&mut self.live))
    }

    fn population(&mut self) -> Option<&mut dyn crate::PopulationController> {
        Some(&mut self.controller)
    }
}

/// The population every test scripts: three members with their own step sizes, and, at the
/// first decision, member 2 copies member 1 with a new Polyak rate. Member 1 is the best.
#[must_use]
pub(super) fn scripted_population(seen: &Rc<RefCell<PopulationSeen>>) -> ScriptedPopulation {
    let update = |key: &str, value: f64| crate::ConfigUpdate::new(key, value);
    ScriptedPopulation {
        params: vec![
            vec![update("sac.learning_rate", 3.0e-4)],
            vec![update("sac.learning_rate", 1.0e-3), update("sac.tau", 0.01)],
            vec![update("sac.alpha_lr", 1.0e-3)],
        ],
        exploit: Some(crate::MemberExploit {
            recipient: 2,
            donor: 1,
            updates: vec![update("sac.tau", 0.02)],
        }),
        best: 1,
        decided: false,
        experimental: false,
        seen: Rc::clone(seen),
    }
}

/// Run `config` with `controller`, for a caller holding the RNG guard.
pub(super) fn populated_run(
    config: &crate::RunConfig,
    resume: Option<&Path>,
    controller: impl FnOnce(&Rc<RefCell<PopulationSeen>>) -> ScriptedPopulation,
    live: &[(&str, f64)],
) -> crate::Result<(PopulationSeen, crate::RunResult)> {
    let seen = Rc::<RefCell<PopulationSeen>>::default();
    let observer = Populated {
        controller: controller(&seen),
        live: live
            .iter()
            .map(|(key, value)| crate::ConfigUpdate::new(*key, *value))
            .collect(),
    };
    let result = crate::run_training_with_observer(config, resume, observer)?;
    Ok((seen.take(), result))
}

/// A CPU SAC run that learns from its fourth iteration and evaluates every fourth.
#[must_use]
pub(super) fn population_sac_config(root: &Path, steps: u64) -> crate::RunConfig {
    let mut config = crate::RunConfig::default()
        .with_run_root(root.join("runs"))
        .with_steps(steps)
        .with_tier(crate::Tier::Cpu);
    config.train.algo = "sac".to_string();
    config.sac.hidden = 16;
    config.sac.batch_size = 4;
    config.sac.warmup_steps = 4;
    config.sac.eval_every = 4;
    config.sac.eval_episodes = 1;
    config.sac.eval_max_steps = 8;
    config
}

/// A population shares one SAC run. Each member's live keys are logged at
/// step 0, every evaluation reports every member at the shared step count, an exploit copies
/// the donor with the donor's values under the update, the run reports and deploys the best
/// member, its checkpoint holds every member and the controller, and the run is deterministic.
#[test]
fn a_sac_population_shares_one_run_and_exploits_at_its_evaluations() {
    let _guard = crate::test_rng_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = population_sac_config(tmp.path(), 12);
    let (seen, result) =
        populated_run(&config, None, scripted_population, &[]).expect("populated_run succeeds");

    let keys = ["sac.alpha_lr", "sac.learning_rate", "sac.tau"];
    let value = |event: &crate::MetricEvent, key: &str| event.values()[key];
    let [first, second, third, exploit] = seen.updates.as_slice() else {
        panic!("four population updates expected: {:?}", seen.updates);
    };
    for (member, event) in [first, second, third].into_iter().enumerate() {
        assert_eq!((event.step(), value(event, "member")), (0, member as f64));
        assert!(keys.iter().all(|key| event.values().contains_key(*key)));
        assert!(!event.values().contains_key("donor"));
    }
    assert_eq!(value(second, "sac.learning_rate"), 1.0e-3);
    assert_eq!(
        (
            exploit.step(),
            value(exploit, "member"),
            value(exploit, "donor")
        ),
        (3, 2.0, 1.0)
    );
    assert_eq!(value(exploit, "sac.tau"), f64::from(0.02f32));
    assert_eq!(
        value(exploit, "sac.learning_rate"),
        value(second, "sac.learning_rate"),
        "the recipient inherits the donor's values it does not update"
    );

    let steps: Vec<u64> = seen.decisions.iter().map(|(step, _)| *step).collect();
    assert_eq!(steps, [3, 7, 11]);
    for ((_, reports), progress) in seen.decisions.iter().zip([4.0, 8.0, 12.0]) {
        assert_eq!(reports.len(), 3);
        for (member, report) in reports.iter().enumerate() {
            assert_eq!((report.member, report.progress), (member, progress));
            assert!(report.healthy && report.fitness.is_finite());
        }
    }

    assert_eq!(seen.progress.len(), 12);
    assert_eq!(value(&seen.progress[0], "population.lead"), 0.0);
    assert!(!seen.progress[0].values().contains_key("return"));
    for event in [&seen.progress[3], &seen.progress[7], &seen.progress[11]] {
        assert_eq!(value(event, "population.lead"), 1.0);
        assert_eq!(value(event, "return"), value(event, "member.1.return"));
        assert!(event.values().contains_key("member.2.return"));
    }

    let checkpoints = result.run_dir().join("checkpoints");
    let record: serde_json::Value = serde_json::from_slice(
        &fs::read(checkpoints.join("population.json")).expect("read succeeds"),
    )
    .expect("from_slice succeeds");
    assert_eq!(
        record,
        serde_json::json!({
            "schema_version": 1,
            "members": 3,
            "deployed": 1,
            "next_member": record["next_member"],
            "transitions": 12,
            "controller": {"decided": true, "exploit_left": false},
        })
    );
    assert!(
        record["next_member"]
            .as_u64()
            .expect("the value is an unsigned integer")
            < 3
    );
    for name in sac_continuous::CHECKPOINT_ARTEFACTS {
        for member in 0..3 {
            assert!(checkpoints.join(format!("member{member}_{name}")).is_file());
        }
        assert!(checkpoints.join(name).is_file());
    }
    assert_eq!(
        population::safetensors_parts(&checkpoints.join("policy.safetensors")),
        population::safetensors_parts(&checkpoints.join("member1_policy.safetensors")),
        "the top-level learner is the deployed member"
    );
    crate::evaluate_run(result.run_dir(), 1).expect("evaluate_run succeeds");

    config.run.slug = "again".to_string();
    let (again, _) =
        populated_run(&config, None, scripted_population, &[]).expect("populated_run succeeds");
    assert_eq!(again.progress, seen.progress);
    assert_eq!(again.updates, seen.updates);
    assert_eq!(again.decisions, seen.decisions);
}

/// A population resume restores every member, the shared step count and the
/// controller's snapshot; a plain resume continues the deployed member; a population cannot
/// resume a checkpoint that holds none.
#[test]
fn a_sac_population_resumes_its_members_and_controller() {
    let _guard = crate::test_rng_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = population_sac_config(tmp.path(), 12);
    let (_, first) =
        populated_run(&config, None, scripted_population, &[]).expect("populated_run succeeds");

    config.run.steps = 4;
    config.run.slug = "resumed".to_string();
    let (resumed, _) = populated_run(&config, Some(first.run_dir()), scripted_population, &[])
        .expect("populated_run succeeds");
    assert_eq!(
        resumed.restored,
        Some(serde_json::json!({"decided": true, "exploit_left": false}))
    );
    assert_eq!(
        resumed.updates.len(),
        3,
        "the restored controller exploits no more"
    );
    let [(_, reports)] = resumed.decisions.as_slice() else {
        panic!("one resumed decision expected: {:?}", resumed.decisions);
    };
    let [lead_report, ..] = reports.as_slice() else {
        panic!("at least one member report expected: {reports:?}");
    };
    assert_eq!(lead_report.progress, 16.0);
    assert_eq!(
        population::value_of(&resumed.progress[0], "population.lead"),
        1.0
    );

    config.run.slug = "plain".to_string();
    let (_, curve, _) = observed_run(&config, Some(first.run_dir()));
    assert_eq!(curve.len(), 4);

    config.run.slug = "single".to_string();
    let (_, _, single) = observed_run(&config, None);
    config.run.slug = "refused".to_string();
    let error = populated_run(&config, Some(single.run_dir()), scripted_population, &[])
        .err()
        .expect("refused");
    assert!(
        error
            .to_string()
            .contains("resumes only a population checkpoint"),
        "{error}"
    );
}
