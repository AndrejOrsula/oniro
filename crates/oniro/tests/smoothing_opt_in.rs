//! Managed smoothness opt-in: `[smoothing] measure = true` on a managed run.
//!
//! The pure half pins the config contract — the section is invisible when off, round-trips when
//! on, rejects unknown keys, and is refused outside the measured cells (and on pixel observations).
//! The browser test exercises its bounded event-drain seam. The run half pins the
//! measurement-only promise across measured cells: CPU REINFORCE, PPO, SAC, TD-MPC2 and Dreamer on
//! both action kinds; resident REINFORCE, PPO, SAC, DQN, TD-MPC2 and Dreamer on their declared
//! cells under `--features wedge`. Family metric lines are byte-identical to unmeasured runs, and
//! each `action.smoothness` event sits directly after the family event of its interval.
//!
//! Weight initialisation draws from the backend's process-global RNG, so every `run_training` call
//! in this binary holds one file-local mutex (see `tests/normalize_determinism.rs`).
#![cfg(feature = "gymnasium")]

#[path = "support/serial.rs"]
mod serial;

use oniro::RunConfig;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

static RUNTIME_GUARD: serial::SerialLock = serial::SerialLock::new();

#[must_use]
fn runtime_guard() -> serial::SerialGuard {
    RUNTIME_GUARD.lock()
}

fn parse(algo: &str, env: &str, extra: &str) -> oniro::Result<RunConfig> {
    RunConfig::from_toml_str(&format!(
        "[run]\nseed = 0\nsteps = 3\ntier = \"cpu\"\n\n\
         [train]\nalgo = \"{algo}\"\nenv = \"{env}\"\n\n{extra}"
    ))
}

#[test]
fn the_section_is_invisible_when_off_and_round_trips_when_on() {
    let off = RunConfig::default()
        .to_toml_string()
        .expect("to_toml_string succeeds");
    assert!(
        !off.contains("smoothing"),
        "the default config must not grow a [smoothing] table:\n{off}"
    );

    let on =
        parse("reinforce", "cartpole", "[smoothing]\nmeasure = true\n").expect("the text parses");
    assert!(on.smoothing.measure);
    let written = on.to_toml_string().expect("to_toml_string succeeds");
    assert!(written.contains("[smoothing]"), "{written}");
    assert_eq!(
        RunConfig::from_toml_str(&written).expect("RunConfig::from_toml_str succeeds"),
        on
    );

    let unknown = parse("reinforce", "cartpole", "[smoothing]\nwindow = 8\n")
        .expect_err("an unknown [smoothing] key must be refused");
    assert!(unknown.to_string().contains("window"), "{unknown}");
}

#[test]
fn only_the_measured_cpu_cells_accept_the_opt_in() {
    let on = "[smoothing]\nmeasure = true\n";
    for algo in ["reinforce", "ppo", "sac", "tdmpc2", "dreamer"] {
        for env in ["cartpole", "pendulum"] {
            parse(algo, env, on)
                .unwrap_or_else(|error| panic!("{algo} on {env} must accept measure: {error}"));
        }
    }

    // Dreamer's CPU pixel encoder supports this CPU pixel case, so smoothing validation must reject
    // it: these tests cover state-observation runs only.
    let pixel = |extra: &str| {
        RunConfig::from_toml_str(&format!(
            "[run]\nseed = 0\nsteps = 3\ntier = \"cpu\"\n\n\
             [train]\nalgo = \"dreamer\"\nenv = \"cartpole\"\npixel = 64\n\n{extra}"
        ))
    };
    let error = pixel(on)
        .expect_err("a pixel run must refuse measure")
        .to_string();
    assert!(error.contains("smoothing.measure"), "{error}");
    // With smoothing off, the same combination remains valid; only smoothing validation rejects it.
    pixel("").expect("pixel succeeds");
}

#[test]
fn browser_stepper_exposes_opted_in_smoothness_as_a_bounded_drain_event() {
    let _guard = runtime_guard();
    let mut config = tiny("reinforce", "cartpole", 1);

    let mut plain = oniro::build_step_trainer(&config).expect("build_step_trainer succeeds");
    assert!(plain.step().expect("step succeeds").is_some());
    assert!(plain.take_smoothness_event().is_none());
    drop(plain);

    config.smoothing.measure = true;
    let mut measured = oniro::build_step_trainer(&config).expect("build_step_trainer succeeds");
    assert!(measured.step().expect("step succeeds").is_some());

    let updates = measured.updates();
    assert!(
        measured.step().is_err(),
        "pending event must be drained first"
    );
    assert_eq!(
        measured.updates(),
        updates,
        "a refused step must not progress"
    );

    let event = measured
        .take_smoothness_event()
        .expect("the opted-in stepper returns its completed interval event");
    assert_eq!(event.name(), "action.smoothness");
    assert_eq!(event.phase(), "train");
    assert_eq!(event.step(), 0);
    let values = event.values();
    assert_eq!(values["version"], 1.0);
    assert_eq!(values["dimensions"], 1.0);
    assert!((1.0..=256.0).contains(&values["decisions"]));
    assert!(values["windows"] >= 1.0);
    assert!(values.values().all(|value| value.is_finite()));
    assert!(
        measured.take_smoothness_event().is_none(),
        "drain consumes the event"
    );

    assert!(
        measured.step().expect("step succeeds").is_some(),
        "draining permits progress"
    );
    assert_eq!(measured.updates(), updates + 1);
    drop(measured);
}

// ---- Managed runs (learning path). ----------------------------------------------

fn tiny(algo: &str, env: &str, num_envs: usize) -> RunConfig {
    let budget = match algo {
        "ppo" => {
            "[ppo]\nhidden = 16\nrollout_steps = 16\nepochs = 1\nminibatches = 1\n\
             max_episode_steps = 20\neval_episodes = 1\neval_max_steps = 20\n"
        }
        "sac" => {
            "[sac]\nhidden = 16\nbatch_size = 8\nreplay_cap = 1000\nwarmup_steps = 8\n\
             updates_per_iter = 1\neval_every = 2\neval_episodes = 1\nmax_episode_steps = 20\n\
             eval_max_steps = 20\n"
        }
        "tdmpc2" => {
            "[tdmpc2]\nlatent = 16\nhidden = 32\nbatch_size = 16\nprefill_episodes = 2\n\
             updates_per_round = 1\neval_episodes = 1\n\n\
             [tdmpc2_continuous]\nlatent = 16\nhidden = 32\nbatch_size = 16\nplan_samples = 32\n\
             plan_pi_samples = 8\nplan_elites = 8\nplan_iters = 2\nprefill_episodes = 2\n\
             updates_per_round = 1\neval_episodes = 1\n"
        }
        "dreamer" => {
            "[dreamer]\nimag_batch = 16\nimag_horizon = 4\npretrain_wm_steps = 8\n\
             episodes_per_round = 2\nwm_steps_per_round = 4\nac_steps_per_round = 4\n\
             eval_episodes_real = 1\n\n\
             [world_model]\nbatch_size = 8\nwindow = 10\nwarmup = 3\n\
             snapshot_count = 2\nepisodes_per_snapshot = 3\n\n\
             [world_model.rssm]\nhidden = 32\nfeature = 32\ngroups = 4\nclasses = 4\n"
        }
        _ => "",
    };
    // `[train]` carries only the sizing keys the family reads; validation refuses the others.
    let train = match (algo, env) {
        ("reinforce", "cartpole") => {
            "hidden = 8\nepisodes_per_update = 2\nmax_episode_steps = 20\n"
        }
        ("reinforce" | "tdmpc2" | "dreamer", _) => "max_episode_steps = 20\n",
        _ => "",
    };
    RunConfig::from_toml_str(&format!(
        "[run]\nseed = 7\nsteps = 3\nnum_envs = {num_envs}\ntier = \"cpu\"\n\n\
         [train]\nalgo = \"{algo}\"\nenv = \"{env}\"\n{train}\n{budget}"
    ))
    .expect("test fixture operation succeeds")
}

// (algo, env, num_envs, expected interval steps). `steps = 3` iterations (or rounds); SAC
// measures at its eval cadence (`eval_every = 2` plus the last iteration), the model-based
// families once per online round.
const CELLS: [(&str, &str, usize, &[u64]); 16] = [
    ("reinforce", "cartpole", 1, &[0, 1, 2]),
    ("reinforce", "cartpole", 2, &[0, 1, 2]),
    ("reinforce", "pendulum", 1, &[0, 1, 2]),
    ("reinforce", "pendulum", 2, &[0, 1, 2]),
    ("ppo", "cartpole", 2, &[0, 1, 2]),
    ("ppo", "pendulum", 2, &[0, 1, 2]),
    ("sac", "cartpole", 2, &[1, 2]),
    ("sac", "pendulum", 2, &[1, 2]),
    ("tdmpc2", "cartpole", 1, &[0, 1, 2]),
    ("tdmpc2", "cartpole", 2, &[0, 1, 2]),
    ("tdmpc2", "pendulum", 1, &[0, 1, 2]),
    ("tdmpc2", "pendulum", 2, &[0, 1, 2]),
    ("dreamer", "cartpole", 1, &[0, 1, 2]),
    ("dreamer", "cartpole", 2, &[0, 1, 2]),
    ("dreamer", "pendulum", 1, &[0, 1, 2]),
    ("dreamer", "pendulum", 2, &[0, 1, 2]),
];

/// Every run cell's config passes validation. Pure, so a bad budget fails on any host instead of
/// only on the learning host.
#[test]
fn every_run_cell_config_validates() {
    for (algo, env, num_envs, _) in CELLS {
        tiny(algo, env, num_envs);
    }
    #[cfg(feature = "wedge")]
    for (algo, env, num_envs, _) in RESIDENT_CELLS {
        resident(algo, env, num_envs);
    }
}

/// What one trained and evaluated run left behind.
struct TrainedRun {
    /// The run's metric lines.
    lines: Vec<String>,
    /// Its evaluation report.
    report: oniro::EvalReport,
}

/// Train `config`, then evaluate its checkpoint for [`EVAL_EPISODES`] episodes: the metric lines
/// plus the evaluation report.
#[must_use]
fn train_and_evaluate(config: &RunConfig, root: &Path, slug: &str) -> TrainedRun {
    let config = config
        .clone()
        .with_run_root(root.to_path_buf())
        .with_slug(slug)
        .with_timestamp("2000-01-14T00-00-00Z");
    let (result, report) = {
        let _guard = runtime_guard();
        let result = oniro::run_training(&config).expect("test fixture operation succeeds");
        let report = oniro::evaluate_run(result.run_dir(), EVAL_EPISODES)
            .expect("test fixture operation succeeds");
        (result, report)
    };
    let lines = fs::read_to_string(result.metrics_path())
        .expect("test fixture operation succeeds")
        .lines()
        .map(str::to_string)
        .collect();
    TrainedRun { lines, report }
}

/// Evaluation episodes per measured cell: more than one, so the summary spans an episode reset.
const EVAL_EPISODES: usize = 2;

#[must_use]
fn event(line: &str) -> oniro::MetricEvent {
    serde_json::from_str(line).unwrap_or_else(|error| panic!("{error}: {line}"))
}

/// Every measured cell, measured and not: the family lines must be byte-identical (measurement
/// never changes training), and each `action.smoothness` event must directly follow the last
/// family event of its interval's step, at exactly the expected interval steps.
#[test]
fn measuring_adds_interval_events_and_changes_nothing_else() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let root = tmp.path().join("runs");
    for (algo, env, num_envs, expected) in CELLS {
        let label = format!("{algo}_{env}_{num_envs}");
        assert_measured_cell(&label, &tiny(algo, env, num_envs), &root, expected);
    }
}

/// Run `off` unmeasured and measured: the family lines must be byte-identical, and each
/// `action.smoothness` event must directly follow the last family event of its step, at exactly
/// `expected` interval steps. Evaluating both checkpoints must give identical returns; only the
/// measured run's report carries a smoothness summary.
fn assert_measured_cell(label: &str, off: &RunConfig, root: &Path, expected: &[u64]) {
    let mut on = off.clone();
    on.smoothing.measure = true;

    let TrainedRun {
        lines: plain,
        report: plain_report,
    } = train_and_evaluate(off, root, &format!("{label}_off"));
    let TrainedRun {
        lines: measured,
        report: measured_report,
    } = train_and_evaluate(&on, root, &format!("{label}_on"));
    assert_measured_report(label, &plain_report, &measured_report);
    assert!(
        plain.iter().all(|line| !line.contains("action.smoothness")),
        "{label}: an unmeasured run must not measure"
    );

    let family: Vec<_> = measured
        .iter()
        .filter(|line| event(line).name() != "action.smoothness")
        .cloned()
        .collect();
    assert_eq!(family, plain, "{label}: measuring must not change training");

    let mut steps = Vec::new();
    for (index, line) in measured.iter().enumerate() {
        let current = event(line);
        if current.name() != "action.smoothness" {
            continue;
        }
        assert_eq!(current.phase(), "train", "{label}: {line}");
        assert_eq!(
            current.values().get("version"),
            Some(&1.0),
            "{label}: {line}"
        );
        assert!(
            current.values().get("decisions").is_some_and(|&n| n > 0.0),
            "{label}: an interval collects decisions: {line}"
        );
        let previous = event(&measured[index.checked_sub(1).expect("a family event first")]);
        assert_eq!(
            (previous.step(), previous.name() == "action.smoothness"),
            (current.step(), false),
            "{label}: smoothness must directly follow its interval's family event"
        );
        if let Some(next) = measured.get(index + 1) {
            assert!(
                event(next).step() > current.step(),
                "{label}: smoothness must close its interval's step"
            );
        }
        steps.push(current.step());
    }
    assert_eq!(steps, expected, "{label}: interval steps");
}

/// The evaluation half of [`assert_measured_cell`]: measuring changes no return, an unmeasured
/// report has no summary (and serializes without the key), and a tapped measured report has one.
fn assert_measured_report(label: &str, plain: &oniro::EvalReport, measured: &oniro::EvalReport) {
    assert_eq!(
        plain.returns(),
        measured.returns(),
        "{label}: measuring must not change evaluation returns"
    );
    assert!(plain.action_smoothness().is_none(), "{label}: unmeasured");
    let json = serde_json::to_value(plain).expect("test fixture operation succeeds");
    assert!(json.get("action_smoothness").is_none(), "{label}: {json}");
    let summary = measured
        .action_smoothness()
        .unwrap_or_else(|| panic!("{label}: a measured evaluation reports a summary"));
    assert_eq!(summary.get("version"), Some(&1.0), "{label}: {summary:?}");
    assert!(
        summary
            .get("windows")
            .is_some_and(|&n| n >= EVAL_EPISODES as f64),
        "{label}: every episode closes at least one window: {summary:?}"
    );
    assert!(
        summary.get("decisions").is_some_and(|&n| n > 0.0),
        "{label}: {summary:?}"
    );
    let json = serde_json::to_value(measured).expect("test fixture operation succeeds");
    assert_eq!(
        json["action_smoothness"]["version"], 1.0,
        "{label}: the summary serializes additively: {json}"
    );
    assert_measured_episodes(label, plain, measured, summary);
}

/// The per-episode half: an unmeasured report has none (and no key); a measured one has exactly
/// one summary per return, in the returns' lane-major order. A CPU cell steps its episodes on one
/// lane in sequence, so entry `i` is `(lane 0, episode i)` and the complete episodes partition the
/// pooled decisions. A resident cell's entries are the lane-major prefix of its fixed-horizon
/// rollout, whose dropped trailing partial episodes the pooled summary still counts.
fn assert_measured_episodes(
    label: &str,
    plain: &oniro::EvalReport,
    measured: &oniro::EvalReport,
    summary: &BTreeMap<String, f64>,
) {
    assert!(plain.action_smoothness_episodes().is_none(), "{label}");
    let json = serde_json::to_value(plain).expect("test fixture operation succeeds");
    assert!(
        json.get("action_smoothness_episodes").is_none(),
        "{label}: {json}"
    );
    let episodes = measured
        .action_smoothness_episodes()
        .unwrap_or_else(|| panic!("{label}: a measured evaluation reports its episodes"));
    assert_eq!(episodes.len(), measured.returns().len(), "{label}: aligned");
    let identity: Vec<(u32, u32)> = episodes
        .iter()
        .map(|episode| (episode.lane(), episode.episode()))
        .collect();
    let sequential = !label.ends_with("_resident");
    if sequential {
        let expected: Vec<(u32, u32)> = (0..episodes.len() as u32).map(|i| (0, i)).collect();
        assert_eq!(identity, expected, "{label}: one lane, episodes in order");
    } else {
        assert_eq!(identity.first(), Some(&(0, 0)), "{label}: {identity:?}");
        for pair in identity.windows(2) {
            let ((lane, episode), next) = (pair[0], pair[1]);
            assert!(
                next == (lane, episode + 1) || next == (lane + 1, 0),
                "{label}: lane-major order: {identity:?}"
            );
        }
    }
    let mut decisions = 0.0;
    for episode in episodes {
        let values = episode.values();
        assert_eq!(values.get("version"), Some(&1.0), "{label}: {values:?}");
        assert!(
            !values.contains_key("lane"),
            "{label}: identity is not a value"
        );
        decisions += values["decisions"];
    }
    if label.contains("_cartpole_") {
        // CartPole pays 1 per executed step, so each entry's decisions are its own return: an
        // entry shifted onto a neighbouring episode fails here even when the totals agree.
        let episode_returns = episodes.iter().zip(measured.returns()).enumerate();
        for (index, (episode, &ret)) in episode_returns {
            assert_eq!(
                episode.values()["decisions"],
                f64::from(ret),
                "{label}: entry {index} is the episode of returns[{index}]"
            );
        }
    }
    if sequential {
        assert_eq!(
            decisions, summary["decisions"],
            "{label}: episodes partition decisions"
        );
    } else {
        assert!(
            decisions <= summary["decisions"],
            "{label}: a prefix of the rollout"
        );
    }
    let json = serde_json::to_value(measured).expect("test fixture operation succeeds");
    let rows = json["action_smoothness_episodes"]
        .as_array()
        .unwrap_or_else(|| panic!("{label}: episodes serialize additively: {json}"));
    assert_eq!(rows.len(), episodes.len(), "{label}");
    assert_eq!(rows[0]["lane"], 0, "{label}: {json}");
    assert_eq!(rows[0]["episode"], 0, "{label}: {json}");
    assert_eq!(rows[0]["values"]["version"], 1.0, "{label}: {json}");
}

/// The measured resident cells: (algo, env, `num_envs`, expected interval steps). `steps = 3`
/// iterations. REINFORCE and PPO close an interval every iteration; SAC, DQN, TD-MPC2 and Dreamer
/// close one per evaluation point (`eval_every = 2`, plus the last iteration). TD-MPC2's and
/// Dreamer's lane counts end the fixed managed prefill (TD-MPC2: 2,000 discrete, 4,000 continuous
/// steps; Dreamer: 4,000 steps) inside iteration 0, so every interval holds policy decisions.
#[cfg(feature = "wedge")]
const RESIDENT_CELLS: [(&str, &str, usize, &[u64]); 10] = [
    ("reinforce", "cartpole", 8, &[0, 1, 2]),
    ("ppo", "cartpole", 8, &[0, 1, 2]),
    ("ppo", "pendulum", 8, &[0, 1, 2]),
    ("sac", "cartpole", 8, &[0, 2]),
    ("sac", "pendulum", 8, &[0, 2]),
    ("dqn", "cartpole", 8, &[0, 2]),
    ("tdmpc2", "cartpole", 256, &[0, 2]),
    ("tdmpc2", "pendulum", 512, &[0, 2]),
    ("dreamer", "cartpole", 512, &[0, 2]),
    ("dreamer", "pendulum", 512, &[0, 2]),
];

#[cfg(feature = "wedge")]
fn resident(algo: &str, env: &str, num_envs: usize) -> RunConfig {
    // Only discrete REINFORCE and DQN read `[train] hidden`; validation refuses it elsewhere.
    let train = if matches!(algo, "reinforce" | "dqn") {
        "hidden = 16\n"
    } else {
        ""
    };
    RunConfig::from_toml_str(&format!(
        "[run]\nseed = 7\nsteps = 3\nnum_envs = {num_envs}\ntier = \"gpu\"\n\n\
         [train]\nalgo = \"{algo}\"\nenv = \"{env}\"\n{train}\n\
         [ppo]\nhidden = 16\nrollout_steps = 16\nepochs = 1\nminibatches = 1\n\n\
         [sac]\nhidden = 16\nbatch_size = 8\nreplay_cap = 1000\nwarmup_steps = 8\n\
         updates_per_iter = 1\neval_every = 2\n\n\
         [dqn]\ncollect_steps = 4\nbatch_size = 16\nupdates_per_iter = 2\neval_every = 2\n\
         eval_steps = 64\neval_num_envs = 8\n\n\
         [tdmpc2]\nlatent = 16\nhidden = 32\nbatch_size = 16\nupdates_per_round = 1\n\
         eval_every = 2\n\n\
         [tdmpc2_continuous]\nlatent = 16\nhidden = 32\nbatch_size = 16\nplan_samples = 32\n\
         plan_pi_samples = 8\nplan_elites = 8\nplan_iters = 2\nupdates_per_round = 1\n\
         eval_every = 2\n\n\
         [dreamer]\nwm_steps_per_round = 1\nac_steps_per_round = 1\nimag_horizon = 4\n\
         eval_every = 2\n\n\
         [world_model]\nbatch_size = 8\nwindow = 10\nwarmup = 3\n\n\
         [world_model.rssm]\nhidden = 32\nfeature = 32\ngroups = 4\nclasses = 4\n"
    ))
    .expect("test fixture operation succeeds")
}

/// The resident REINFORCE (discrete), PPO, SAC, TD-MPC2 and Dreamer (both kinds) and DQN (state)
/// trainers: same promise, at each family's interval cadence.
/// GPU host only (`--features wedge`); both runs share one process, where resident curves are
/// reproducible.
#[cfg(feature = "wedge")]
#[test]
fn resident_measurement_adds_interval_events_and_changes_nothing_else() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let root = tmp.path().join("runs");
    for (algo, env, num_envs, expected) in RESIDENT_CELLS {
        let off = resident(algo, env, num_envs);
        assert_measured_cell(&format!("{algo}_{env}_resident"), &off, &root, expected);
    }
}

/// Resident cells without a tap refuse the opt-in at validation.
#[cfg(feature = "wedge")]
#[test]
fn untapped_resident_cells_refuse_the_opt_in() {
    for (algo, env, extra) in [
        ("dqn", "cartpole", "pixel = 64\n"),
        ("reinforce", "cartpole", "pixel = 64\n"),
    ] {
        let error = RunConfig::from_toml_str(&format!(
            "[run]\nseed = 0\nsteps = 3\ntier = \"gpu\"\n\n\
             [train]\nalgo = \"{algo}\"\nenv = \"{env}\"\n{extra}\n[smoothing]\nmeasure = true\n"
        ))
        .expect_err(&format!(
            "resident {algo} on {env} {extra:?} must refuse measure"
        ))
        .to_string();
        assert!(error.contains("smoothing.measure"), "{algo}/{env}: {error}");
    }
    for (algo, env, _, _) in RESIDENT_CELLS {
        parse_at_gpu(algo, env);
    }
}

#[cfg(feature = "wedge")]
fn parse_at_gpu(algo: &str, env: &str) {
    RunConfig::from_toml_str(&format!(
        "[run]\nseed = 0\nsteps = 3\ntier = \"gpu\"\n\n\
         [train]\nalgo = \"{algo}\"\nenv = \"{env}\"\n\n[smoothing]\nmeasure = true\n"
    ))
    .unwrap_or_else(|error| panic!("resident {algo} on {env} must accept measure: {error}"));
}
