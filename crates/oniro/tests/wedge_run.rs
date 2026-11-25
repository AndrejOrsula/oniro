//! The wedge trainers wired into the `oniro run` config path, with checkpoint / eval / resume:
//! training writes the learning curve to `metrics.jsonl` AND a full-state checkpoint (portable
//! `policy.safetensors` + the id record + Adam moments); `evaluate_run` reloads it for a greedy
//! rollout; `run_training_resume` FULL-STATE resumes a new run from it. Only under
//! `--features wedge`.
//!
//! `harness = false` (libtest-mimic, same flags and filters as libtest) so that `main` releases the
//! wgpu devices after the last trial, before the process exits.
#![cfg(feature = "wedge")]

#[path = "support/serial.rs"]
mod serial;

mod test_api {
    use crate::serial;
    use std::path::Path;

    pub use ::oniro::{RunConfig, TdMpc2ContinuousSection, Tier};

    static RUNTIME_GUARD: serial::SerialLock = serial::SerialLock::new();

    #[must_use]
    fn runtime_guard() -> serial::SerialGuard {
        RUNTIME_GUARD.lock()
    }

    pub fn run_training(config: &RunConfig) -> ::oniro::Result<::oniro::RunResult> {
        let _guard = runtime_guard();
        ::oniro::run_training(config)
    }

    #[cfg(unix)]
    pub fn run_with_observer(
        config: &RunConfig,
        observer: impl ::oniro::RunObserver + 'static,
    ) -> ::oniro::Result<::oniro::RunResult> {
        let _guard = runtime_guard();
        ::oniro::run_training_with_observer(config, None, observer)
    }

    pub fn run_training_resume(
        config: &RunConfig,
        resume_from: impl AsRef<Path>,
    ) -> ::oniro::Result<::oniro::RunResult> {
        let _guard = runtime_guard();
        ::oniro::run_training_resume(config, resume_from)
    }

    pub fn evaluate_run(
        run_dir: impl AsRef<Path>,
        episodes: usize,
    ) -> ::oniro::Result<::oniro::EvalReport> {
        let _guard = runtime_guard();
        ::oniro::evaluate_run(run_dir, episodes)
    }
}

use libtest_mimic::{Arguments, Trial};
use oniro::RunConfig;
use std::fs;
use std::path::Path;
#[cfg(unix)]
use std::path::PathBuf;
use test_api as oniro;

#[must_use]
fn base_config(root: &Path, slug: &str, steps: u64) -> RunConfig {
    // The GPU-resident path uses `algo = <family>` + `[run] tier = "gpu"`. This base uses the
    // resident REINFORCE family on cartpole.
    let mut c = RunConfig::default()
        .with_run_root(root.join("runs"))
        .with_slug(slug)
        .with_timestamp("2000-01-05T00-00-00Z")
        .with_steps(steps);
    c.train.algo = "reinforce".to_string();
    c.train.env = "cartpole".to_string();
    c.run.num_envs = 64;
    c.run.tier = oniro::Tier::Gpu;
    c
}

#[cfg(unix)]
fn retained_resident_writer(family: &str, env: &str, pixel: Option<usize>) {
    struct ReplaceRun {
        run: PathBuf,
        original: PathBuf,
        replaced: bool,
    }
    impl ::oniro::RunObserver for ReplaceRun {
        fn observe(&mut self, event: ::oniro::RunEvent<'_>) -> ::oniro::Result<()> {
            if !self.replaced && matches!(event, ::oniro::RunEvent::Progress(_)) {
                self.replaced = true;
                fs::rename(&self.run, &self.original)?;
                fs::create_dir_all(self.run.join(".checkpoints-staging"))?;
                fs::write(self.run.join("sentinel"), b"replacement run")?;
                fs::write(
                    self.run.join(".checkpoints-staging/sentinel"),
                    b"replacement stage",
                )?;
            }
            Ok(())
        }
    }
    let tmp = tempfile::tempdir().expect("resident retained-authority fixture operation succeeds");
    let mut config = base_config(tmp.path(), "retained", 2);
    config.train.algo = family.into();
    config.train.env = env.into();
    config.train.pixel = pixel;
    config.run.num_envs = 32;
    let run = config
        .run
        .root
        .join(format!("{}-{}", config.run.timestamp, config.run.slug));
    let original = tmp.path().join("original");
    oniro::run_with_observer(
        &config,
        ReplaceRun {
            run: run.clone(),
            original: original.clone(),
            replaced: false,
        },
    )
    .expect("resident retained-authority fixture operation succeeds");
    let checkpoint = original.join("checkpoints");
    let meta: ::oniro::RunMeta = serde_json::from_slice(
        &fs::read(checkpoint.join("meta.json"))
            .expect("resident retained-authority fixture operation succeeds"),
    )
    .expect("resident retained-authority fixture operation succeeds");
    assert!(
        !meta.checkpoints.is_empty(),
        "{family} {env} {pixel:?} run must record at least one checkpoint"
    );
    // Every resident run records its observation layout, pixel frame stacks included; the
    // evaluation and resume below then verify it against the layout they derive.
    assert!(
        meta.obs_layout_fingerprint.is_some(),
        "{family} {env} {pixel:?} recorded no observation layout"
    );
    for name in &meta.checkpoints {
        assert!(checkpoint.join(name).is_file(), "missing {name}");
        assert!(
            !run.join(".checkpoints-staging").join(name).exists(),
            "redirected {name}"
        );
    }
    assert_eq!(
        fs::read(run.join("sentinel"))
            .expect("resident retained-authority fixture operation succeeds"),
        b"replacement run",
        "replacement run directory must retain its sentinel"
    );
    assert_eq!(
        fs::read(run.join(".checkpoints-staging/sentinel"))
            .expect("resident retained-authority fixture operation succeeds"),
        b"replacement stage",
        "replacement staging directory must retain its sentinel"
    );
    assert_eq!(
        fs::read_dir(run.join(".checkpoints-staging"))
            .expect("resident retained-authority fixture operation succeeds")
            .count(),
        1,
        "replacement staging directory must contain only its sentinel"
    );
    let report = oniro::evaluate_run(&original, 1)
        .expect("resident retained-authority fixture operation succeeds");
    assert_eq!(
        report.returns().len(),
        1,
        "resident eval must return one episode"
    );
    let first_return = report
        .returns()
        .first()
        .expect("resident eval must return one episode");
    assert!(
        first_return.is_finite(),
        "resident eval return must be finite"
    );
    oniro::run_training_resume(&config.with_run_root(tmp.path().join("resume")), &original)
        .expect("resident retained-authority fixture operation succeeds");
}

#[cfg(unix)]
macro_rules! retained_resident_tests {
    ($($name:ident: $family:literal, $env:literal, $pixel:expr_2021;)*) => {$(
        fn $name() { retained_resident_writer($family, $env, $pixel); }
    )*};
}

#[cfg(unix)]
retained_resident_tests! {
    retained_resident_reinforce: "reinforce", "cartpole", None;
    retained_resident_reinforce_pixel: "reinforce", "cartpole", Some(16);
    retained_resident_dqn: "dqn", "cartpole", None;
    retained_resident_dqn_pixel: "dqn", "cartpole", Some(16);
    retained_resident_ppo: "ppo", "cartpole", None;
    retained_resident_ppo_continuous: "ppo", "pendulum", None;
    retained_resident_sac: "sac", "cartpole", None;
    retained_resident_sac_continuous: "sac", "pendulum", None;
    retained_resident_dreamer: "dreamer", "cartpole", None;
    retained_resident_dreamer_continuous: "dreamer", "pendulum", None;
    retained_resident_tdmpc2: "tdmpc2", "cartpole", None;
    retained_resident_tdmpc2_continuous: "tdmpc2", "pendulum", None;
}

fn oniro_run_reinforce_resident_checkpoints_and_evals() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let result = oniro::run_training(&base_config(tmp.path(), "wedge_smoke", 4))
        .expect("run_training succeeds");

    // metrics: one resident.update line per iteration.
    let metrics = fs::read_to_string(result.metrics_path()).expect("read_to_string succeeds");
    let lines: Vec<_> = metrics.lines().collect();
    assert_eq!(lines.len(), 4, "one resident.update line per iteration");
    assert!(
        lines
            .iter()
            .all(|l| l.contains(r#""name":"resident.update""#) && l.contains(r#""return""#)),
        "metrics must be resident.update events"
    );

    // Full-state checkpoint: the portable safetensors PLUS the id record + Adam moments.
    for f in ["policy.safetensors", "policy_state.bpk", "policy_optim.bpk"] {
        assert!(
            result.run_dir().join("checkpoints").join(f).is_file(),
            "full-state checkpoint must write {f}"
        );
    }

    // eval reloads the checkpoint + runs a greedy rollout.
    let report = oniro::evaluate_run(result.run_dir(), 8).expect("evaluate_run succeeds");
    assert_eq!(
        report.algo(),
        "reinforce",
        "eval must preserve the resident algorithm"
    );
    assert_eq!(
        report.returns().len(),
        8,
        "eval must return all requested episodes"
    );
    assert!(
        report.returns().iter().all(|r| r.is_finite()),
        "resident eval returns must be finite"
    );

    // the saved config round-trips the wedge algo.
    let reloaded = RunConfig::load(result.config_path()).expect("RunConfig::load succeeds");
    assert_eq!(
        reloaded.train.algo, "reinforce",
        "saved config must preserve the resident algorithm"
    );
}

fn oniro_run_reinforce_resident_resume() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let first = oniro::run_training(&base_config(tmp.path(), "wedge_first", 3))
        .expect("run_training succeeds");

    // Full-state resume from the first RUN dir into a NEW run (different slug -> different dir).
    // The trainer restores the policy weights + id record + Adam moments from <run>/checkpoints/.
    let second =
        oniro::run_training_resume(&base_config(tmp.path(), "wedge_resume", 3), first.run_dir())
            .expect("run_training_resume succeeds");

    assert_ne!(
        first.run_dir(),
        second.run_dir(),
        "resume must write to a new run directory"
    );
    assert!(
        second
            .run_dir()
            .join("checkpoints/policy.safetensors")
            .is_file(),
        "resumed reinforce run must write its policy checkpoint"
    );

    // Full-state resume REQUIRES the Adam-moment record: remove it and resume must FAIL. A
    // weights-only warm-start would not need it, so this proves the resume is truly full-state.
    fs::remove_file(first.run_dir().join("checkpoints/policy_optim.bpk"))
        .expect("remove_file succeeds");
    let no_moments = oniro::run_training_resume(
        &base_config(tmp.path(), "wedge_nomoments", 3),
        first.run_dir(),
    );
    assert!(
        no_moments.is_err(),
        "full-state resume must require the Adam-moment record (policy_optim.bpk)"
    );
}

fn oniro_run_dqn_resident_checkpoints_and_evals() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = base_config(tmp.path(), "wedge_dqn", 4);
    config.train.algo = "dqn".to_string();
    config.dqn.eval_steps = 64;

    let result = oniro::run_training(&config).expect("run_training succeeds");
    assert!(
        result
            .run_dir()
            .join("checkpoints/policy.safetensors")
            .is_file(),
        "dqn_resident must checkpoint its Q-net"
    );

    let report = oniro::evaluate_run(result.run_dir(), 8).expect("evaluate_run succeeds");
    assert_eq!(
        report.algo(),
        "dqn",
        "eval must preserve the resident algorithm"
    );
    assert_eq!(
        report.returns().len(),
        8,
        "eval must return all requested episodes"
    );
    assert_eq!(
        report.max_episode_steps(),
        64,
        "eval must use the configured DQN episode ceiling"
    );
    assert!(
        report
            .returns()
            .iter()
            .all(|r| r.is_finite() && *r > 0.0 && *r <= 64.0),
        "managed DQN eval must execute the manifest-recorded dqn.eval_steps ceiling"
    );
}

fn oniro_run_tdmpc2_resident_checkpoints_and_evals() {
    // The first MODEL-BASED trainer on the wedge, driven through the `oniro run` registry path:
    // the `tdmpc2_resident` config mapper reuses the shared `[tdmpc2]` section, then the resident
    // trainer collects on-device planned rollouts, checkpoints its latent model + Q-ensemble, and
    // `evaluate_run` reloads it for a greedy PLANNED rollout. A small run (updates need not fire) —
    // this guards the registry/mapper/checkpoint/eval wiring, not convergence (see the solve example).
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = base_config(tmp.path(), "wedge_tdmpc2", 4);
    config.train.algo = "tdmpc2".to_string();
    config.run.num_envs = 32; // enumerated planner runs per env/step — keep the test snappy

    let result = oniro::run_training(&config).expect("run_training succeeds");
    assert!(
        result
            .run_dir()
            .join("checkpoints/policy.safetensors")
            .is_file(),
        "tdmpc2_resident must checkpoint its latent model + Q-ensemble"
    );

    let report = oniro::evaluate_run(result.run_dir(), 8).expect("evaluate_run succeeds");
    assert_eq!(
        report.algo(),
        "tdmpc2",
        "eval must preserve the resident algorithm"
    );
    assert_eq!(
        report.returns().len(),
        8,
        "eval must return all requested episodes"
    );
    assert!(
        report.returns().iter().all(|r| r.is_finite()),
        "planned eval returns must be finite"
    );
}

fn oniro_run_tdmpc2_resident_resume() {
    // Mirror `oniro_run_reinforce_resident_resume` for the FIRST model-based flagship: train run A,
    // FULL-STATE resume into a NEW run B (different slug -> different dir), then prove the resume is
    // truly full-state by removing A's Adam-moment record (`policy_optim.bpk`, saved via
    // `save_full_state`) and asserting a fresh resume FAILS. A weights-only warm-start would not
    // need the moments, so the required-and-missing error is what makes the resume full-state.
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut a = base_config(tmp.path(), "wedge_tdmpc2_first", 3);
    a.train.algo = "tdmpc2".to_string();
    a.run.num_envs = 32; // the enumerated planner runs per env/step — keep it snappy
    let first = oniro::run_training(&a).expect("run_training succeeds");

    // Full-state resume from A's checkpoint dir into a NEW run (the latent model + Q-ensemble +
    // Adam moments are reloaded; the EMA target Q restarts from the reloaded live Q).
    let mut b = base_config(tmp.path(), "wedge_tdmpc2_resume", 3);
    b.train.algo = "tdmpc2".to_string();
    b.run.num_envs = 32;
    let second =
        oniro::run_training_resume(&b, first.run_dir()).expect("run_training_resume succeeds");

    assert_ne!(
        first.run_dir(),
        second.run_dir(),
        "resume must write to a new run directory"
    );
    assert!(
        second
            .run_dir()
            .join("checkpoints/policy.safetensors")
            .is_file(),
        "resumed tdmpc2 run must write its policy checkpoint"
    );

    // Remove A's Adam-moment record and assert a fresh resume FAILS: full-state resume REQUIRES it.
    fs::remove_file(first.run_dir().join("checkpoints/policy_optim.bpk"))
        .expect("remove_file succeeds");
    let mut c = base_config(tmp.path(), "wedge_tdmpc2_nomoments", 3);
    c.train.algo = "tdmpc2".to_string();
    c.run.num_envs = 32;
    let no_moments = oniro::run_training_resume(&c, first.run_dir());
    assert!(
        no_moments.is_err(),
        "full-state resume must require the Adam-moment record (policy_optim.bpk)"
    );
}

fn oniro_run_tdmpc2_resident_continuous_checkpoints_and_evals() {
    // The CONTINUOUS model-based cell of the `oniro run` GPU-resident matrix. Every other wedge_run
    // test drives DISCRETE cartpole; this one drives tdmpc2 + a CONTINUOUS env (Pendulum) +
    // `[run] tier = "gpu"`, so the registry dispatches to the resident MPPI trainer
    // (`tdmpc2_train_resident_continuous`), checkpoints its latent model + Q-ensemble + policy prior,
    // and `evaluate_run` reloads it for a greedy PLANNED rollout. Guards the continuous-GPU
    // registry/mapper/checkpoint/eval wiring (the low-level trainer's CONVERGENCE is covered by
    // `mountaincarcontinuous_resident` + the `tdmpc2_resident_continuous_solve` example). A tiny run.
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = base_config(tmp.path(), "wedge_tdmpc2_cont", 4);
    config.train.algo = "tdmpc2".to_string();
    config.train.env = "pendulum".to_string();
    config.train.max_episode_steps = 50; // keep the tiny wiring run snappy
    config.run.num_envs = 32;
    // Shrink the continuous section so 4 iterations run fast — this is a wiring guard, not a solve.
    config.tdmpc2_continuous = oniro::TdMpc2ContinuousSection {
        latent: 16,
        hidden: 32,
        horizon: 3,
        batch_size: 16,
        plan_samples: 32,
        plan_pi_samples: 4,
        plan_elites: 8,
        plan_iters: 2,
        prefill_episodes: 2,
        episodes_per_round: 1,
        updates_per_round: 2,
        eval_every: 2,
        eval_episodes: 1,
        ..oniro::TdMpc2ContinuousSection::default()
    };

    let result = oniro::run_training(&config).expect("run_training succeeds");
    assert!(
        result
            .run_dir()
            .join("checkpoints/policy.safetensors")
            .is_file(),
        "continuous tdmpc2_resident must checkpoint its latent model + Q-ensemble + policy prior"
    );

    let report = oniro::evaluate_run(result.run_dir(), 4).expect("evaluate_run succeeds");
    assert_eq!(
        report.algo(),
        "tdmpc2",
        "eval must preserve the resident algorithm"
    );
    assert_eq!(
        report.env(),
        "pendulum",
        "eval must preserve the continuous environment"
    );
    assert_eq!(
        report.returns().len(),
        4,
        "eval must return all requested episodes"
    );
    assert!(
        report.returns().iter().all(|r| r.is_finite()),
        "greedy planned-eval returns must be finite"
    );
}

fn oniro_run_dreamer_resident_checkpoints_and_evals() {
    // The missing checkpoint+eval guard for the SECOND model-based flagship, mirroring the
    // tdmpc2_resident one: the resident Dreamer collects recurrent rollouts, checkpoints its
    // RSSM + actor + critic as one `policy.safetensors`, and `evaluate_run` reloads it for a greedy
    // RECURRENT rollout. A small run (updates need not fire) — this guards the registry / mapper /
    // checkpoint / eval wiring, not convergence.
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = base_config(tmp.path(), "wedge_dreamer", 4);
    config.train.algo = "dreamer".to_string();
    config.run.num_envs = 32; // the recurrent eval carries GRU state per step — keep it snappy

    let result = oniro::run_training(&config).expect("run_training succeeds");
    assert!(
        result
            .run_dir()
            .join("checkpoints/policy.safetensors")
            .is_file(),
        "dreamer_resident must checkpoint its RSSM + actor + critic"
    );

    let report = oniro::evaluate_run(result.run_dir(), 8).expect("evaluate_run succeeds");
    assert_eq!(
        report.algo(),
        "dreamer",
        "eval must preserve the resident algorithm"
    );
    assert_eq!(
        report.returns().len(),
        8,
        "eval must return all requested episodes"
    );
    assert!(
        report.returns().iter().all(|r| r.is_finite()),
        "resident eval returns must be finite"
    );
}

fn oniro_run_dreamer_resident_resume() {
    // Full-state resume for the resident Dreamer. Unlike tdmpc2 (one optimiser), Dreamer keeps
    // THREE optimiser records (world-model / actor / critic, saved by `save_dreamer_state` as
    // `wm_optim.bpk` / `actor_optim.bpk` / `critic_optim.bpk`). Train run A, resume into a NEW run
    // B, then remove ONE optimiser record (`wm_optim.bpk`) and assert a fresh resume FAILS — proving
    // the resume actually restores all three optimiser states rather than cold-starting.
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut a = base_config(tmp.path(), "wedge_dreamer_first", 3);
    a.train.algo = "dreamer".to_string();
    a.run.num_envs = 32;
    let first = oniro::run_training(&a).expect("run_training succeeds");
    // Confirm all three optimiser records were written (the resume load reads each of them).
    for f in ["wm_optim.bpk", "actor_optim.bpk", "critic_optim.bpk"] {
        assert!(
            first.run_dir().join("checkpoints").join(f).is_file(),
            "dreamer full-state checkpoint must write {f}"
        );
    }

    let mut b = base_config(tmp.path(), "wedge_dreamer_resume", 3);
    b.train.algo = "dreamer".to_string();
    b.run.num_envs = 32;
    let second =
        oniro::run_training_resume(&b, first.run_dir()).expect("run_training_resume succeeds");

    assert_ne!(
        first.run_dir(),
        second.run_dir(),
        "resume must write to a new run directory"
    );
    assert!(
        second
            .run_dir()
            .join("checkpoints/policy.safetensors")
            .is_file(),
        "resumed dreamer run must write its policy checkpoint"
    );

    // Remove ONE of the three optimiser records and assert a fresh resume FAILS: the resume loads
    // all three (world-model / actor / critic Adam moments), so a missing one must error.
    fs::remove_file(first.run_dir().join("checkpoints/wm_optim.bpk"))
        .expect("remove_file succeeds");
    let mut c = base_config(tmp.path(), "wedge_dreamer_nomoments", 3);
    c.train.algo = "dreamer".to_string();
    c.run.num_envs = 32;
    let no_moments = oniro::run_training_resume(&c, first.run_dir());
    assert!(
        no_moments.is_err(),
        "full-state resume must require the world-model Adam-moment record (wm_optim.bpk)"
    );
}

fn oniro_run_dreamer_resident_continuous_checkpoints_and_evals() {
    // The CONTINUOUS cell of the resident Dreamer matrix: algo = dreamer + a CONTINUOUS env
    // (Pendulum) + `[run] tier = "gpu"` → the registry dispatches to
    // `dreamer_train_resident_continuous`, which collects recurrent rollouts into a
    // `ContinuousDeviceRing` (float actions via `float_handle`), checkpoints its RSSM +
    // GaussianPolicy actor + critic as one `policy.safetensors`, and `evaluate_run` reloads it for a
    // greedy RECURRENT rollout. A small run (updates need not fire) — guards the continuous-GPU
    // registry / mapper / checkpoint / eval wiring, not convergence (the CPU sibling documents the
    // hard cold-start swing-up regime).
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = base_config(tmp.path(), "wedge_dreamer_cont", 4);
    config.train.algo = "dreamer".to_string();
    config.train.env = "pendulum".to_string();
    config.run.num_envs = 32; // the recurrent eval carries GRU state per step — keep it snappy

    let result = oniro::run_training(&config).expect("run_training succeeds");
    assert!(
        result
            .run_dir()
            .join("checkpoints/policy.safetensors")
            .is_file(),
        "continuous dreamer_resident must checkpoint its RSSM + GaussianPolicy actor + critic"
    );

    let report = oniro::evaluate_run(result.run_dir(), 1).expect("evaluate_run succeeds");
    assert_eq!(
        report.algo(),
        "dreamer",
        "eval must preserve the resident algorithm"
    );
    assert_eq!(
        report.env(),
        "pendulum",
        "eval must preserve the continuous environment"
    );
    assert_eq!(
        report.returns().len(),
        1,
        "eval must return the requested episode"
    );
    assert!(
        report.returns().iter().all(|r| r.is_finite()),
        "continuous eval returns must be finite"
    );
}

// Ignored by default: fires the GPU update path for many iterations, slower than the wiring guards; run on demand.
fn oniro_run_dreamer_resident_continuous_updates_fire() {
    // Beyond the wiring guard: run enough iterations that the resident collector clears prefill and
    // the WM-update (`wm_update_c` → `run_sequence` on FLOAT actions) + imagination AC
    // (`behaviour_losses_continuous`, reused UNCHANGED) actually FIRE on-device. Asserts the full
    // resident continuous path runs finite end-to-end on the GPU (not convergence).
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = base_config(tmp.path(), "wedge_dreamer_cont_upd", 8);
    config.train.algo = "dreamer".to_string();
    config.train.env = "pendulum".to_string();
    config.run.num_envs = 64; // 8·64·16 = 8192 collected > the 4000-step prefill → updates fire

    let result = oniro::run_training(&config).expect("run_training succeeds");
    let metrics = fs::read_to_string(result.metrics_path()).expect("read_to_string succeeds");
    assert!(
        metrics.lines().count() >= 1,
        "training must log resident metrics"
    );
    let events: Vec<serde_json::Value> = metrics
        .lines()
        .map(|line| serde_json::from_str(line).expect("from_str succeeds"))
        .collect();
    let updates: Vec<_> = events
        .iter()
        .filter(|event| event["name"] == "resident.update")
        .collect();
    let count_fields = [
        "world_model_optimizer_steps",
        "actor_optimizer_steps",
        "critic_optimizer_steps",
    ];
    assert!(
        !updates.is_empty(),
        "managed run must preserve resident.update events"
    );
    let before_prefill = updates
        .iter()
        .find(|event| event["step"] == 0)
        .expect("the item is found");
    for field in count_fields {
        assert_eq!(
            before_prefill["values"][field], 0.0,
            "{field} before prefill"
        );
    }
    assert!(
        updates.iter().any(|event| {
            count_fields.iter().all(|field| {
                event["values"][field]
                    .as_f64()
                    .is_some_and(|count| count > 0.0)
            })
        }),
        "world-model, actor, and critic optimizer steps must be positive after prefill"
    );
    let report = oniro::evaluate_run(result.run_dir(), 1).expect("evaluate_run succeeds");
    assert_eq!(
        report.returns().len(),
        1,
        "continuous eval must return the requested episode"
    );
    assert!(
        report.returns().iter().all(|r| r.is_finite()),
        "continuous eval returns must be finite"
    );
}

fn resident_eval_reloads_from_config_and_produces_a_valid_eval() {
    // For both model-based trainers, this checks config reconstruction: `evaluate_run` rebuilds
    // the net from the run's `config.toml` and loads the
    // checkpoint by name, so a mapper drift that reconstructs a differently-SHAPED net makes
    // `load_module` error and this test panic at the `unwrap()`.
    //
    // This does not check:
    //   * bit-equality to `meta.final_metric` — the training's last eval-curve point and a fresh
    //     `evaluate_run` use different episode counts and horizons, so equality is not expected;
    //   * LEARNING. The bound below is `(0, eval_horizon]`, and the eval horizon is the configured
    //     per-episode ceiling, so an untrained ~9-step CartPole return passes. Separating a
    //     learned policy from a random one needs a minutes-long resident training run on the GPU
    //     box — the `*_resident_solve` examples assert their curves clear the ~20 random baseline,
    //     unlike this 4-iteration wiring guard.
    // A CartPole return is a completed-episode length (or the full eval window for a
    // never-terminating lane), so every return is `> 0` and `<= eval horizon`.
    for algo in ["tdmpc2", "dreamer"] {
        let tmp = tempfile::tempdir().expect("tempdir succeeds");
        let mut config = base_config(tmp.path(), "wedge_parity", 4);
        config.train.algo = algo.to_string();
        config.run.num_envs = 32;
        let result = oniro::run_training(&config).expect("run_training succeeds");

        // `meta.json` carries the training's last eval-curve point; assert it round-trips as finite
        // (the recorded provenance the reloaded eval is compared against for sanity, not equality).
        let episodes = 8usize;
        let report =
            oniro::evaluate_run(result.run_dir(), episodes).expect("evaluate_run succeeds");
        assert_eq!(
            report.algo(),
            algo,
            "reloaded eval must preserve the configured algorithm"
        );
        assert!(
            report.train_final_metric().is_finite(),
            "{algo}: recorded training final_metric must be finite, got {}",
            report.train_final_metric()
        );

        // The reloaded eval must reproduce a VALID CartPole eval: exact-count, finite, and every
        // per-episode return in (0, configured eval horizon].
        let eval_horizon = config.train.max_episode_steps as f32;
        assert_eq!(
            report.returns().len(),
            episodes,
            "{algo}: managed eval must return exactly the requested episode count"
        );
        for (i, &r) in report.returns().iter().enumerate() {
            assert!(
                r.is_finite(),
                "{algo}: eval return[{i}] must be finite, got {r}"
            );
            assert!(
                r > 0.0 && r <= eval_horizon,
                "{algo}: eval return[{i}] must be a plausible CartPole return in (0, {eval_horizon}], got {r}"
            );
        }
        assert!(
            report.mean_return().is_finite() && report.mean_return() > 0.0,
            "{algo}: reloaded mean eval return must be finite and positive, got {}",
            report.mean_return()
        );

        // The negative control that makes the assertions above mean "the WEIGHTS were reloaded"
        // rather than "some net produced numbers": both resident evals read
        // `checkpoints/policy.safetensors` (`wedge_algo`'s eval arms), so with it gone the eval must
        // ERROR. Without this, an `evaluate_run` that silently fell back to a freshly-initialised
        // net would satisfy every bound above — an untrained CartPole return is finite, positive and
        // well inside the eval horizon. Same discipline as the `*_resident_resume` tests, which
        // delete an Adam record and require the resume to refuse it.
        fs::remove_file(result.run_dir().join("checkpoints/policy.safetensors"))
            .expect("remove_file succeeds");
        assert!(
            oniro::evaluate_run(result.run_dir(), episodes).is_err(),
            "{algo}: eval must LOAD the checkpoint — with policy.safetensors removed it has to fail, \
             not evaluate a fresh net"
        );
    }
}

fn oniro_run_pixel_resident_checkpoints_and_evals() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = base_config(tmp.path(), "wedge_pixel", 3);
    config.train.pixel = Some(16); // the conv-net variant over the on-device render

    let result = oniro::run_training(&config).expect("run_training succeeds");
    assert!(
        result
            .run_dir()
            .join("checkpoints/policy.safetensors")
            .is_file(),
        "the pixel resident trainer must checkpoint its conv net"
    );

    let report = oniro::evaluate_run(result.run_dir(), 8).expect("evaluate_run succeeds");
    assert_eq!(
        report.algo(),
        "reinforce",
        "pixel eval must preserve the resident algorithm"
    );
    assert_eq!(
        report.returns().len(),
        8,
        "pixel eval must return all requested episodes"
    );
    assert!(
        report.returns().iter().all(|r| r.is_finite()),
        "pixel eval returns must be finite"
    );
}

fn oniro_run_dqn_resident_pixel_checkpoints_and_evals() {
    // `dqn_resident` + `[train] pixel` routes through the registry to the conv Q-net (pixel DQN);
    // the config is unchanged apart from the pixel flag, proving the orthogonal-flag wiring.
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = base_config(tmp.path(), "wedge_dqn_pixel", 3);
    config.train.algo = "dqn".to_string();
    config.train.pixel = Some(16);

    let result = oniro::run_training(&config).expect("run_training succeeds");
    for f in ["policy.safetensors", "policy_state.bpk", "policy_optim.bpk"] {
        assert!(
            result.run_dir().join("checkpoints").join(f).is_file(),
            "pixel DQN must write full-state checkpoint {f}"
        );
    }

    let report = oniro::evaluate_run(result.run_dir(), 8).expect("evaluate_run succeeds");
    assert_eq!(
        report.algo(),
        "dqn",
        "pixel eval must preserve the resident algorithm"
    );
    assert_eq!(
        report.returns().len(),
        8,
        "pixel eval must return all requested episodes"
    );
    assert!(
        report.returns().iter().all(|r| r.is_finite()),
        "pixel eval returns must be finite"
    );
}

fn dqn_section_knobs_reach_both_resident_faces() {
    // The configured eval cadence must reach both resident faces. With five iterations,
    // `eval_every = 2` yields points at 0, 2, and 4 on both the state and pixel faces.
    let steps_of = |result: &::oniro::RunResult| -> Vec<u64> {
        let metrics = fs::read_to_string(result.metrics_path()).expect("read_to_string succeeds");
        metrics
            .lines()
            .map(|line| {
                let event: serde_json::Value =
                    serde_json::from_str(line).expect("from_str succeeds");
                event["step"]
                    .as_u64()
                    .expect("the value is an unsigned integer")
            })
            .collect()
    };

    // State-vector face.
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = base_config(tmp.path(), "wedge_dqn_knobs", 5);
    config.train.algo = "dqn".to_string();
    config.dqn.eval_every = 2;
    let result = oniro::run_training(&config).expect("run_training succeeds");
    assert_eq!(
        steps_of(&result),
        vec![0, 2, 4],
        "[dqn] eval_every must set the state-vector face's eval cadence"
    );

    // Pixel face: same section, same mapper, conv-Q trainer.
    let mut config = base_config(tmp.path(), "wedge_dqn_pixel_knobs", 5);
    config.train.algo = "dqn".to_string();
    config.train.pixel = Some(16);
    config.dqn.eval_every = 2;
    let result = oniro::run_training(&config).expect("run_training succeeds");
    assert_eq!(
        steps_of(&result),
        vec![0, 2, 4],
        "[dqn] eval_every must set the pixel face's eval cadence"
    );

    // And the ingress half of the replay invariant is live on the run path: an off-multiple
    // explicit `[dqn] replay_cap` is refused BY NAME before any device work (the trainer's own
    // ring-capacity assertion backs it up at runtime).
    let mut config = base_config(tmp.path(), "wedge_dqn_offmultiple", 5);
    config.train.algo = "dqn".to_string();
    config.dqn.replay_cap = Some(config.run.num_envs * 128 + 1);
    let err = oniro::run_training(&config).expect_err("an off-multiple replay_cap must refuse");
    assert!(
        err.to_string().contains("dqn.replay_cap"),
        "the refusal must name dqn.replay_cap, got: {err}"
    );
}

fn oniro_run_dqn_resident_pixel_flappy_checkpoints_and_evals() {
    // The real image env end-to-end through the run path: `dqn_resident` + `flappy` + `[train]
    // pixel` routes via the registry to the resident Flappy conv Q-net (single plain frame +
    // frame-stack), writes a full-state checkpoint, and evals it. Only the env name differs from
    // the CartPole pixel-DQN test — the generic trainer + env→E dispatch handle the rest.
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = base_config(tmp.path(), "wedge_dqn_flappy", 3);
    config.train.algo = "dqn".to_string();
    config.train.env = "flappy".to_string();
    config.train.pixel = Some(16);

    let result = oniro::run_training(&config).expect("run_training succeeds");
    for f in ["policy.safetensors", "policy_state.bpk", "policy_optim.bpk"] {
        assert!(
            result.run_dir().join("checkpoints").join(f).is_file(),
            "flappy pixel DQN must write full-state checkpoint {f}"
        );
    }

    let report = oniro::evaluate_run(result.run_dir(), 8).expect("evaluate_run succeeds");
    assert_eq!(
        report.algo(),
        "dqn",
        "Flappy eval must preserve the resident algorithm"
    );
    assert_eq!(
        report.returns().len(),
        8,
        "Flappy eval must return all requested episodes"
    );
    assert!(
        report.returns().iter().all(|r| r.is_finite()),
        "Flappy eval returns must be finite"
    );
}

/// One trial per test function, named by its identifier, so a trial and its function cannot
/// disagree on the name that filters and `--list` print.
macro_rules! trials {
    ($($name:ident),* $(,)?) => {
        vec![$(Trial::test(stringify!($name), || {
            $name();
            Ok(())
        })),*]
    };
}

#[cfg(unix)]
#[must_use]
fn retained_resident_trials() -> Vec<Trial> {
    trials![
        retained_resident_dqn,
        retained_resident_dqn_pixel,
        retained_resident_dreamer,
        retained_resident_dreamer_continuous,
        retained_resident_ppo,
        retained_resident_ppo_continuous,
        retained_resident_reinforce,
        retained_resident_reinforce_pixel,
        retained_resident_sac,
        retained_resident_sac_continuous,
        retained_resident_tdmpc2,
        retained_resident_tdmpc2_continuous,
    ]
}

fn main() {
    let args = Arguments::from_args();
    let mut trials = trials![
        dqn_section_knobs_reach_both_resident_faces,
        oniro_run_dqn_resident_checkpoints_and_evals,
        oniro_run_dqn_resident_pixel_checkpoints_and_evals,
        oniro_run_dqn_resident_pixel_flappy_checkpoints_and_evals,
        oniro_run_dreamer_resident_checkpoints_and_evals,
        oniro_run_dreamer_resident_continuous_checkpoints_and_evals,
        oniro_run_dreamer_resident_resume,
        oniro_run_pixel_resident_checkpoints_and_evals,
        oniro_run_reinforce_resident_checkpoints_and_evals,
        oniro_run_reinforce_resident_resume,
        oniro_run_tdmpc2_resident_checkpoints_and_evals,
        oniro_run_tdmpc2_resident_continuous_checkpoints_and_evals,
        oniro_run_tdmpc2_resident_resume,
        resident_eval_reloads_from_config_and_produces_a_valid_eval,
    ];
    trials.extend(
        trials![oniro_run_dreamer_resident_continuous_updates_fire]
            .into_iter()
            .map(|trial| trial.with_ignored_flag(true)),
    );
    #[cfg(unix)]
    trials.extend(retained_resident_trials());
    let conclusion = libtest_mimic::run(&args, trials);
    // Every trial has returned and dropped its tensors, so the wgpu device runners can be joined
    // here instead of racing the driver inside `exit()`.
    let released = ::oniro::release_gpu_devices();
    eprintln!("wedge_run: released {released} gpu device(s) before exit");
    conclusion.exit();
}
