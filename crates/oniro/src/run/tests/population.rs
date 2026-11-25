use super::lifecycle::{self, PopulationSeen, ScriptedPopulation};
use crate::reinforce_continuous::ReinforceContinuousConfig;
use crate::run_metadata::WriteDirectory;
#[cfg(feature = "wedge")]
use crate::toolkit::backend;
use crate::toolkit::checkpoint;
use crate::toolkit::env::Pendulum;
use crate::{reinforce_continuous, run};
#[cfg(feature = "wedge")]
use burn::tensor::Tensor;
use std::cell::{Cell, RefCell};
use std::path::Path;
use std::rc::Rc;
use std::{fs, io, slice};

/// A safetensors file's parsed header and tensor bytes. Burn writes header metadata in no
/// fixed order, so two saves compare equal only after parsing the header.
#[must_use]
pub(super) fn safetensors_parts(path: &Path) -> (serde_json::Value, Vec<u8>) {
    let bytes = fs::read(path).expect("read succeeds");
    let header = usize::try_from(u64::from_le_bytes(
        bytes[..8].try_into().expect("the conversion fits"),
    ))
    .expect("try_from succeeds");
    (
        serde_json::from_slice(&bytes[8..8 + header]).expect("from_slice succeeds"),
        bytes[8 + header..].to_vec(),
    )
}

#[must_use]
pub(super) fn value_of(event: &crate::MetricEvent, key: &str) -> f64 {
    event.values()[key]
}

/// A population the run cannot host, a member parameter outside the
/// allow-list, a live update, an exploit that copies a member onto itself, and an empty
/// population all abort with `InvalidConfig`.
#[test]
fn a_population_the_run_cannot_host_or_that_breaks_its_contract_aborts() {
    let _guard = crate::test_rng_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let config = lifecycle::population_sac_config(tmp.path(), 4);
    let refused = |config: &crate::RunConfig,
                   slug: &str,
                   controller: &dyn Fn(&Rc<RefCell<PopulationSeen>>) -> ScriptedPopulation,
                   live: &[(&str, f64)],
                   message: &str| {
        let mut config = config.clone();
        config.run.slug = slug.to_string();
        let error = lifecycle::populated_run(&config, None, controller, live)
            .err()
            .expect("refused");
        assert!(
            matches!(error, crate::OniroError::InvalidConfig(_))
                && error.to_string().contains(message),
            "{slug}: {error}"
        );
    };

    let mut reinforce = lifecycle::live_ppo_config(tmp.path(), 2);
    reinforce.train.algo = "reinforce".to_string();
    refused(
        &reinforce,
        "reinforce",
        &lifecycle::scripted_population,
        &[],
        "hosts no in-run population",
    );
    refused(
        &config,
        "identity",
        &|seen| ScriptedPopulation {
            params: vec![vec![crate::ConfigUpdate::new("sac.gamma", 0.9)]],
            ..lifecycle::scripted_population(seen)
        },
        &[],
        "not updatable",
    );
    refused(
        &config,
        "live",
        &lifecycle::scripted_population,
        &[("sac.tau", 0.5)],
        "only from its population controller",
    );
    refused(
        &config,
        "self",
        &|seen| ScriptedPopulation {
            exploit: Some(crate::MemberExploit {
                recipient: 1,
                donor: 1,
                updates: Vec::new(),
            }),
            ..lifecycle::scripted_population(seen)
        },
        &[],
        "is not a copy",
    );
    refused(
        &config,
        "empty",
        &|seen| ScriptedPopulation {
            params: Vec::new(),
            ..lifecycle::scripted_population(seen)
        },
        &[],
        "1 to 16 members",
    );

    // A member refused at the start leaves no run directory, even after a valid member.
    for (slug, invalid) in [("first", 0), ("later", 2)] {
        refused(
            &config,
            slug,
            &|seen| {
                let mut population = lifecycle::scripted_population(seen);
                population.params[invalid] =
                    vec![crate::ConfigUpdate::new("sac.learning_rate", f64::INFINITY)];
                population
            },
            &[],
            "must be finite",
        );
        let run_dir = config
            .run
            .root
            .join(format!("{}-{slug}", config.run.timestamp));
        assert!(!run_dir.exists(), "{slug}: {}", run_dir.display());
    }
}

/// The model-based population the experiment tests script for `config`'s algorithm and
/// action space: two members with their own live values, and, at the first decision, member 0
/// copies member 1 with one more update. Member 1 is the best. Opts into the experiment.
#[must_use]
fn scripted_model_based_population(
    config: &crate::RunConfig,
    seen: &Rc<RefCell<PopulationSeen>>,
) -> ScriptedPopulation {
    let update = |key: &str, value: f64| crate::ConfigUpdate::new(key, value);
    let (first, second, exploit) = match (config.train.algo.as_str(), config.train.env.as_str()) {
        ("dreamer", _) => (
            update("dreamer.actor_lr", 1.0e-3),
            update("dreamer.entropy_coef", 1.0e-2),
            update("dreamer.lambda", 0.9),
        ),
        ("tdmpc2", "cartpole") => (
            update("tdmpc2.explore_start", 0.5),
            update("tdmpc2.horizon", 1.0),
            update("tdmpc2.explore_end", 0.01),
        ),
        _ => (
            update("tdmpc2_continuous.plan_temperature", 1.0),
            update("tdmpc2_continuous.plan_samples", 6.0),
            update("tdmpc2_continuous.explore_std", 0.2),
        ),
    };
    ScriptedPopulation {
        params: vec![vec![first], vec![second]],
        exploit: Some(crate::MemberExploit {
            recipient: 0,
            donor: 1,
            updates: vec![exploit],
        }),
        best: 1,
        decided: false,
        experimental: true,
        seen: Rc::clone(seen),
    }
}

/// The four experimental model-based population cells, each a three-round run that evaluates
/// every round.
#[must_use]
fn model_based_population_configs(root: &Path) -> Vec<crate::RunConfig> {
    let mut configs = Vec::new();
    for env in ["cartpole", "pendulum"] {
        for mut config in [
            lifecycle::tiny_dreamer_config(root, env),
            lifecycle::tiny_tdmpc2_config(root, env),
        ] {
            config.run.steps = 3;
            config.run.slug = format!("{}-{env}", config.train.algo);
            configs.push(config);
        }
    }
    configs
}

/// CPU Dreamer and TD-MPC2 host a population only for a controller
/// that opts into the unmeasured experiment. Then every evaluation reports every member at
/// the shared transition count, an exploit copies the donor's member state under the update,
/// the run reports and deploys the best member, its checkpoint holds the population (and each
/// Dreamer member's actor-critic), the run is deterministic, and it resumes as a population or
/// as its deployed member.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "checks population sharing and experiment semantics"
)]
fn a_model_based_population_is_an_experiment_that_shares_its_world_model() {
    let _guard = crate::test_rng_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let value = |event: &crate::MetricEvent, key: &str| event.values()[key];
    for mut config in model_based_population_configs(tmp.path()) {
        let slug = config.run.slug.clone();
        let cell = config.clone();
        let controller =
            |seen: &Rc<RefCell<PopulationSeen>>| scripted_model_based_population(&cell, seen);
        config.run.slug = format!("{slug}-refused");
        let error = lifecycle::populated_run(
            &config,
            None,
            |seen| ScriptedPopulation {
                experimental: false,
                ..controller(seen)
            },
            &[],
        )
        .err()
        .expect("refused");
        assert!(
            matches!(error, crate::OniroError::InvalidConfig(_))
                && error.to_string().contains("unmeasured experiment"),
            "{slug}: {error}"
        );

        config.run.slug = slug.clone();
        let (seen, result) = lifecycle::populated_run(&config, None, controller, &[])
            .expect("populated_run succeeds");
        let [first, second, exploit] = seen.updates.as_slice() else {
            panic!(
                "three population updates expected for {slug}: {:?}",
                seen.updates
            );
        };
        for (member, event) in [first, second].into_iter().enumerate() {
            assert_eq!((event.step(), value(event, "member")), (0, member as f64));
        }
        assert_eq!(
            (
                exploit.step(),
                value(exploit, "member"),
                value(exploit, "donor")
            ),
            (0, 0.0, 1.0),
            "{slug}"
        );

        let steps: Vec<u64> = seen.decisions.iter().map(|(step, _)| *step).collect();
        assert_eq!(steps, [0, 1, 2], "{slug}");
        let mut last_progress = 0.0;
        for (_, reports) in &seen.decisions {
            let [first, second] = reports.as_slice() else {
                panic!("two member reports expected for {slug}: {reports:?}");
            };
            assert!(first.progress > last_progress, "{slug}");
            last_progress = first.progress;
            for (member, report) in [first, second].into_iter().enumerate() {
                assert_eq!((report.member, report.progress), (member, last_progress));
                assert!(report.healthy && report.fitness.is_finite(), "{slug}");
            }
        }
        assert_eq!(seen.progress.len(), 3, "{slug}");
        for event in &seen.progress {
            assert_eq!(value(event, "population.lead"), 1.0, "{slug}");
            assert_eq!(value(event, "return"), value(event, "member.1.return"));
            assert!(event.values().contains_key("member.0.return"));
        }

        let checkpoints = result.run_dir().join("checkpoints");
        let record: serde_json::Value = serde_json::from_slice(
            &fs::read(checkpoints.join("population.json")).expect("read succeeds"),
        )
        .expect("from_slice succeeds");
        assert_eq!(
            (&record["members"], &record["deployed"]),
            (&serde_json::json!(2), &serde_json::json!(1)),
            "{slug}"
        );
        assert_eq!(record["transitions"].as_f64(), Some(last_progress));
        if config.train.algo == "dreamer" {
            for name in [
                "actor.safetensors",
                "critic.safetensors",
                "target_critic.safetensors",
                "actor_state.bpk",
                "critic_state.bpk",
                "actor_optim.bpk",
                "critic_optim.bpk",
                "progress.json",
            ] {
                for member in 0..2 {
                    assert!(checkpoints.join(format!("member{member}_{name}")).is_file());
                }
            }
            assert_eq!(
                safetensors_parts(&checkpoints.join("actor.safetensors")),
                safetensors_parts(&checkpoints.join("member1_actor.safetensors")),
                "{slug}: the top-level actor is the deployed member's"
            );
            assert_ne!(
                safetensors_parts(&checkpoints.join("member0_actor.safetensors")).1,
                safetensors_parts(&checkpoints.join("member1_actor.safetensors")).1,
                "{slug}: the members learn their own actors"
            );
        }
        crate::evaluate_run(result.run_dir(), 1).expect("evaluate_run succeeds");

        config.run.slug = format!("{slug}-again");
        let (again, _) = lifecycle::populated_run(&config, None, controller, &[])
            .expect("populated_run succeeds");
        assert_eq!(again.progress, seen.progress, "{slug}");
        assert_eq!(again.updates, seen.updates, "{slug}");
        assert_eq!(again.decisions, seen.decisions, "{slug}");

        config.run.steps = 1;
        config.run.slug = format!("{slug}-resumed");
        let (resumed, _) =
            lifecycle::populated_run(&config, Some(result.run_dir()), controller, &[])
                .expect("populated_run succeeds");
        assert_eq!(
            resumed.restored,
            Some(serde_json::json!({"decided": true, "exploit_left": false})),
            "{slug}"
        );
        let [(_, reports)] = resumed.decisions.as_slice() else {
            panic!(
                "one resumed decision expected for {slug}: {:?}",
                resumed.decisions
            );
        };
        let [lead_report, ..] = reports.as_slice() else {
            panic!("a member report expected for {slug}: {reports:?}");
        };
        assert!(lead_report.progress > last_progress, "{slug}");
        assert_eq!(value(&resumed.progress[0], "population.lead"), 1.0);

        config.run.slug = format!("{slug}-plain");
        let (_, curve, _) = lifecycle::observed_run(&config, Some(result.run_dir()));
        assert_eq!(curve.len(), 1, "{slug}");
    }
}

/// A non-lead Dreamer member (discrete and continuous faces) whose actor-critic round
/// turns non-finite is marked diverged and the run goes on without it learning; any other
/// failure in that round ends the run, as it would for the lead, instead of passing for
/// divergence.
#[test]
fn a_dreamer_member_diverges_only_on_non_finite_objectives() {
    use crate::world_model;
    use crate::world_model::ForcedMemberStop;
    let _guard = crate::test_rng_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let dreamer_configs = model_based_population_configs(tmp.path())
        .into_iter()
        .filter(|config| config.train.algo == "dreamer");
    for config in dreamer_configs {
        let slug = config.run.slug.clone();
        let cell = config.clone();
        // No exploit: an unhealthy member must never donate.
        let controller = |seen: &Rc<RefCell<PopulationSeen>>| ScriptedPopulation {
            exploit: None,
            best: 0,
            ..scripted_model_based_population(&cell, seen)
        };

        let mut diverging = config.clone();
        diverging.run.slug = format!("{slug}-diverged");
        let (seen, _) = world_model::with_forced_member_stop(ForcedMemberStop::NonFinite, || {
            lifecycle::populated_run(&diverging, None, controller, &[])
        })
        .unwrap_or_else(|error| panic!("{slug}: divergence must not end the run: {error}"));
        assert_eq!(seen.decisions.len(), 3, "{slug}");
        for (step, reports) in &seen.decisions {
            assert!(reports[0].healthy, "{slug} step {step}: the lead learns on");
            assert!(!reports[1].healthy, "{slug} step {step}: member 1 diverged");
        }

        let mut failing = config;
        failing.run.slug = format!("{slug}-failed");
        let error = world_model::with_forced_member_stop(ForcedMemberStop::Failed, || {
            lifecycle::populated_run(&failing, None, controller, &[])
        })
        .err()
        .unwrap_or_else(|| panic!("{slug}: a member failure must end the run"));
        assert_eq!(
            error.phase(),
            Some(crate::TrainerPhase::UpdateActorValuePlanner),
            "{slug}: {error}"
        );
        assert!(
            error
                .to_string()
                .contains("forced population member failure"),
            "{slug}: {error}"
        );
    }
}

///  on the model-based families: a live update applies from the next round,
/// and an integer key takes only a whole value.
#[test]
fn a_live_model_based_update_applies_from_the_next_round() {
    let _guard = crate::test_rng_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    for (mut config, key, update) in [
        (
            lifecycle::tiny_dreamer_config(tmp.path(), "cartpole"),
            "dreamer.actor_lr",
            1.0e-2,
        ),
        (
            lifecycle::tiny_dreamer_config(tmp.path(), "pendulum"),
            "dreamer.entropy_coef",
            0.05,
        ),
        (
            {
                // Greedy collection until the update turns exploration on.
                let mut config = lifecycle::tiny_tdmpc2_config(tmp.path(), "cartpole");
                config.tdmpc2.explore_start = 0.0;
                config.tdmpc2.explore_end = 0.0;
                config
            },
            "tdmpc2.explore_start",
            1.0,
        ),
        (
            lifecycle::tiny_tdmpc2_config(tmp.path(), "pendulum"),
            "tdmpc2_continuous.plan_samples",
            8.0,
        ),
    ] {
        config.run.steps = 3;
        let slug = format!("{}-{}", config.train.algo, config.train.env);
        config.run.slug = format!("{slug}-fixed");
        let (fixed, _) =
            lifecycle::live_updated_run(&config, 0, &[]).expect("live_updated_run succeeds");
        config.run.slug = format!("{slug}-updated");
        let (updated, _) = lifecycle::live_updated_run(&config, 0, &[(key, update)])
            .expect("live_updated_run succeeds");
        let [update_event] = updated.updates.as_slice() else {
            panic!("one live update expected for {slug}: {:?}", updated.updates);
        };
        assert_eq!(update_event.step(), 0);
        // An `f32` field reports its effective (rounded) value.
        assert!((update_event.values()[key] - update).abs() < 1e-6, "{slug}");
        assert_eq!(fixed.losses[0], updated.losses[0], "{slug}");
        assert_ne!(fixed.losses, updated.losses, "{slug}");
    }

    let mut config = lifecycle::tiny_tdmpc2_config(tmp.path(), "cartpole");
    for (slug, value) in [("fraction", 1.5), ("negative", -1.0)] {
        config.run.slug = slug.to_string();
        let error = lifecycle::live_updated_run(&config, 0, &[("tdmpc2.horizon", value)])
            .err()
            .expect("refused");
        assert!(
            matches!(error, crate::OniroError::InvalidConfig(_))
                && error
                    .to_string()
                    .contains("must be a non-negative whole number"),
            "{slug}: {error}"
        );
    }
}

/// The PPO population the  PPO tests script: two members with their own step size and clip
/// range, and, at the first decision, member 0 copies member 1 with a new entropy weight.
/// Member 1 is the best.
#[must_use]
fn scripted_ppo_population(seen: &Rc<RefCell<PopulationSeen>>) -> ScriptedPopulation {
    let update = |key: &str, value: f64| crate::ConfigUpdate::new(key, value);
    ScriptedPopulation {
        params: vec![
            vec![update("ppo.learning_rate", 1.0e-3)],
            vec![update("ppo.clip", 0.3)],
        ],
        exploit: Some(crate::MemberExploit {
            recipient: 0,
            donor: 1,
            updates: vec![update("ppo.entropy_coef", 0.02)],
        }),
        best: 1,
        decided: false,
        experimental: false,
        seen: Rc::clone(seen),
    }
}

/// A normalizing CPU PPO run on two lanes that evaluates every second iteration.
#[must_use]
fn population_ppo_config(root: &Path, steps: u64) -> crate::RunConfig {
    let mut config = lifecycle::live_ppo_config(root, steps);
    config.run.num_envs = 2;
    config.ppo.eval_every = 2;
    config.train.normalize_obs = true;
    config.train.normalize_reward = true;
    config
}

///  on PPO: each member trains on its own block of lanes with its own
/// statistics, every evaluation reports both members at the shared transition count, an
/// exploit copies the donor's learner and statistics, the checkpoint holds every member with
/// its statistics, and the run is deterministic and resumes as a population.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "checks ppo population lane separation and training"
)]
fn a_ppo_population_trains_its_members_on_disjoint_lane_blocks() {
    let _guard = crate::test_rng_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut config = population_ppo_config(tmp.path(), 4);
    let (seen, result) = lifecycle::populated_run(&config, None, scripted_ppo_population, &[])
        .expect("populated_run succeeds");

    let value = |event: &crate::MetricEvent, key: &str| event.values()[key];
    let [first, second, exploit] = seen.updates.as_slice() else {
        panic!("three population updates expected: {:?}", seen.updates);
    };
    assert_eq!(value(first, "ppo.learning_rate"), 1.0e-3);
    assert_eq!(value(second, "ppo.clip"), f64::from(0.3f32));
    assert_eq!(
        (
            exploit.step(),
            value(exploit, "member"),
            value(exploit, "donor")
        ),
        (1, 0.0, 1.0)
    );
    assert_eq!(value(exploit, "ppo.clip"), f64::from(0.3f32));
    assert_eq!(value(exploit, "ppo.entropy_coef"), f64::from(0.02f32));
    let decided: Vec<(u64, f64)> = seen
        .decisions
        .iter()
        .map(|(step, reports)| {
            let [_, second, ..] = reports.as_slice() else {
                panic!("a second member report expected: {reports:?}");
            };
            (*step, second.progress)
        })
        .collect();
    assert_eq!(
        decided,
        [(1, 64.0), (3, 128.0)],
        "16 rollout steps on 2 lanes"
    );
    assert!(
        seen.decisions
            .iter()
            .all(|(_, reports)| reports.len() == 2 && reports.iter().all(|r| r.healthy))
    );
    assert_eq!(seen.progress.len(), 4);
    let [_, second, _, fourth] = seen.progress.as_slice() else {
        panic!("four progress events expected: {:?}", seen.progress);
    };
    for event in [second, fourth] {
        assert_eq!(value(event, "population.lead"), 1.0);
        assert_eq!(value(event, "return"), value(event, "member.1.return"));
    }

    let checkpoints = result.run_dir().join("checkpoints");
    let record: serde_json::Value = serde_json::from_slice(
        &fs::read(checkpoints.join("population.json")).expect("read succeeds"),
    )
    .expect("from_slice succeeds");
    assert_eq!(
        (&record["deployed"], &record["transitions"]),
        (&serde_json::json!(1), &serde_json::json!(128))
    );
    for member in 0..2 {
        for name in ["policy.safetensors", "policy_optim.bpk", "norm_state.json"] {
            assert!(checkpoints.join(format!("member{member}_{name}")).is_file());
        }
    }
    assert_eq!(
        safetensors_parts(&checkpoints.join("policy.safetensors")),
        safetensors_parts(&checkpoints.join("member1_policy.safetensors")),
        "the top-level learner is the deployed member"
    );
    let statistics = |name: &str| -> serde_json::Value {
        serde_json::from_slice(&fs::read(checkpoints.join(name)).expect("read succeeds"))
            .expect("from_slice succeeds")
    };
    let (top, deployed) = (
        statistics("norm_state.json"),
        statistics("member1_norm_state.json"),
    );
    assert_eq!(top["obs"], deployed["obs"]);
    assert_eq!(top["reward"]["mean"], deployed["reward"]["mean"]);
    assert_eq!(
        top["reward"]["discounted_returns"],
        serde_json::json!([0.0, 0.0])
    );
    assert_eq!(
        deployed["reward"]["discounted_returns"]
            .as_array()
            .expect("the value is an array")
            .len(),
        1,
        "each member's block is one lane"
    );
    crate::evaluate_run(result.run_dir(), 1).expect("evaluate_run succeeds");

    config.run.slug = "again".to_string();
    let (again, _) = lifecycle::populated_run(&config, None, scripted_ppo_population, &[])
        .expect("populated_run succeeds");
    assert_eq!(again.progress, seen.progress);
    assert_eq!(again.updates, seen.updates);
    assert_eq!(again.decisions, seen.decisions);

    config.run.steps = 2;
    config.run.slug = "resumed".to_string();
    let (resumed, _) = lifecycle::populated_run(
        &config,
        Some(result.run_dir()),
        scripted_ppo_population,
        &[],
    )
    .expect("populated_run succeeds");
    assert!(resumed.restored.is_some());
    assert_eq!(
        resumed.updates.len(),
        2,
        "the restored controller exploits no more"
    );
    let [(_, reports)] = resumed.decisions.as_slice() else {
        panic!("one resumed decision expected: {:?}", resumed.decisions);
    };
    let [lead_report, ..] = reports.as_slice() else {
        panic!("a member report expected: {reports:?}");
    };
    assert_eq!(lead_report.progress, 192.0);
    config.run.slug = "plain".to_string();
    let (_, curve, _) = lifecycle::observed_run(&config, Some(result.run_dir()));
    assert_eq!(curve.len(), 2);
}

///  on PPO: lanes that do not split evenly across the members, and action
/// measurement, which a lane-block population does not support, abort with `InvalidConfig`.
#[test]
fn a_ppo_population_needs_even_lane_blocks_and_no_measurement() {
    let _guard = crate::test_rng_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    for (slug, num_envs, measure, message) in [
        ("uneven", 3, false, "divisible"),
        ("measured", 2, true, "does not measure"),
    ] {
        let mut config = population_ppo_config(tmp.path(), 2);
        config.run.slug = slug.to_string();
        config.run.num_envs = num_envs;
        config.smoothing.measure = measure;
        let error = lifecycle::populated_run(&config, None, scripted_ppo_population, &[])
            .err()
            .expect("refused");
        assert!(
            matches!(error, crate::OniroError::InvalidConfig(_))
                && error.to_string().contains(message),
            "{slug}: {error}"
        );
    }
}

/// Every SAC iteration that updated reports the health of its updates; the
/// warmup iterations, which run none, report none.
#[test]
fn a_sac_run_reports_update_health_once_it_learns() {
    for env in ["cartpole", "pendulum"] {
        let tmp = tempfile::tempdir().expect("tempdir succeeds");
        let mut config = crate::RunConfig::default()
            .with_run_root(tmp.path().join("runs"))
            .with_steps(8)
            .with_tier(crate::Tier::Cpu);
        config.train.algo = "sac".to_string();
        config.train.env = env.to_string();
        config.sac.hidden = 16;
        config.sac.batch_size = 4;
        config.sac.warmup_steps = 4;
        config.sac.eval_every = 4;
        config.sac.eval_episodes = 1;
        config.sac.eval_max_steps = 8;
        let (progress, curve) = lifecycle::health_of_a_managed_run(&config);
        let expected = lifecycle::health_key_set(&[
            "actor_grad_norm",
            "alpha",
            "critic_grad_norm",
            "entropy",
            "q_mean",
            "q_std",
        ]);
        assert_eq!(progress, expected, "{env}");
        assert_eq!(lifecycle::health_keys(&curve), expected, "{env}");
        let learned: Vec<bool> = curve
            .iter()
            .map(|event| event.values().contains_key("health.alpha"))
            .collect();
        assert_eq!(
            learned,
            [false, false, false, true, true, true, true, true],
            "{env}"
        );
        let learned_events = curve
            .iter()
            .filter(|event| event.values().contains_key("health.alpha"));
        for event in learned_events {
            let value = |name: &str| event.values()[&format!("health.{name}")];
            assert!(value("alpha") > 0.0, "{env} {event:?}");
            assert!(value("q_std") >= 0.0, "{env} {event:?}");
            assert!(value("critic_grad_norm") > 0.0, "{env} {event:?}");
            assert!(value("actor_grad_norm") > 0.0, "{env} {event:?}");
        }
    }
}

/// Every Dreamer round reports its world-model and behaviour health, both
/// faces through the shared learner.
#[test]
fn a_dreamer_run_reports_round_health() {
    for env in ["cartpole", "pendulum"] {
        let tmp = tempfile::tempdir().expect("tempdir succeeds");
        let config = lifecycle::tiny_dreamer_config(tmp.path(), env);
        let (progress, curve) = lifecycle::health_of_a_managed_run(&config);
        let expected = lifecycle::health_key_set(&[
            "actor_grad_norm",
            "continuation",
            "critic_grad_norm",
            "kl",
            "recon",
            "return_scale",
            "reward",
            "wm_grad_norm",
        ]);
        assert_eq!(progress, expected, "{env}");
        assert!(!curve.is_empty(), "{env}");
        for event in &curve {
            let keys = lifecycle::health_keys(slice::from_ref(event));
            assert_eq!(keys, expected, "{env} {event:?}");
            let value = |name: &str| event.values()[&format!("health.{name}")];
            assert!(value("return_scale") >= 1.0, "{env} {event:?}");
            assert!(value("wm_grad_norm") > 0.0, "{env} {event:?}");
            assert!(value("critic_grad_norm") > 0.0, "{env} {event:?}");
        }
    }
}

/// Every TD-MPC2 round reports its update health, the continuous face with
/// its policy step's gradient norm.
#[test]
fn a_tdmpc2_run_reports_round_health() {
    for (env, policy) in [("cartpole", false), ("pendulum", true)] {
        let tmp = tempfile::tempdir().expect("tempdir succeeds");
        let config = lifecycle::tiny_tdmpc2_config(tmp.path(), env);
        let (progress, curve) = lifecycle::health_of_a_managed_run(&config);
        let mut names = vec![
            "consistency",
            "continuation",
            "grad_norm",
            "reward",
            "value",
        ];
        if policy {
            names.push("policy_grad_norm");
        }
        let expected = lifecycle::health_key_set(&names);
        assert_eq!(progress, expected, "{env}");
        assert!(!curve.is_empty(), "{env}");
        for event in &curve {
            assert_eq!(
                lifecycle::health_keys(slice::from_ref(event)),
                expected,
                "{env} {event:?}"
            );
            assert!(event.values()["health.grad_norm"] > 0.0, "{env} {event:?}");
        }
    }
}

/// The interrupt half: a hook that says stop ABORTS the run with its own error, at the iteration
/// boundary — this is what lets `oniro.train(...)` in Python raise `KeyboardInterrupt` instead of
/// queueing the SIGINT until the (multi-minute) run returns. A real REINFORCE run, because the
/// point of the test is that the hook is reached from inside `algo.train`; 5 iterations of
/// cartpole is cheap and the hook stops it at the first one anyway. Touches the process-global
/// init RNG, hence `test_rng_guard`.
#[test]
fn an_iteration_hook_that_errors_aborts_the_run() {
    let _guard = crate::test_rng_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let root = tmp.path().join("runs");
    // Tier pinned to the CPU trainer: the seam this asserts on is `iteration_tick` and the
    // events it streams carry a `loss`, which is a CPU-tier property (the resident tick has no
    // loss to report — see `resident_tick`, and `a_resident_run_is_interruptible_too` for the
    // GPU-tier twin of this test). Pinning keeps the subject of the test a property of the
    // config rather than of the build. See `RunConfig::with_tier`.
    let config = crate::RunConfig::default()
        .with_run_root(&root)
        .with_steps(5)
        .with_tier(crate::Tier::Cpu);

    // `IterationHook` is `'static` (the observer outlives this stack frame from the trainer's
    // point of view), so the counter is shared by ownership rather than by borrow.
    let seen = Rc::new(Cell::new(0u64));
    let counter = Rc::clone(&seen);
    let err = crate::run_training_interruptible(
        &config,
        None,
        Box::new(move |iteration| {
            counter.set(counter.get() + 1);
            Err(crate::OniroError::Interrupted(iteration))
        }),
    )
    .expect_err("the hook asked to stop, so the run must fail");
    assert!(
        matches!(err, crate::OniroError::Interrupted(0)),
        "the hook's own error must reach the caller verbatim, got: {err}"
    );
    assert_eq!(
        seen.get(),
        1,
        "training must stop at the first refused iteration, not run to completion"
    );
    // The refused iteration had COMPLETED — it is streamed before the hook is asked — so the run
    // directory holds a one-point curve and is KEPT. (`claim_run_dir` explains why that trade
    // goes this way; the other half, a run that fails before any iteration completes, is pinned
    // by `a_failed_run_that_wrote_nothing_releases_its_claimed_directory`.)
    let run_dir = fs::read_dir(&root)
        .expect("the run root exists")
        .map(|entry| entry.expect("entry").path())
        .next()
        .expect("the interrupted run kept the iteration it finished");
    let curve = fs::read_to_string(run_dir.join("metrics.jsonl"))
        .expect("iteration 0 was streamed before the hook refused to continue");
    assert_eq!(
        curve.lines().count(),
        1,
        "exactly the one completed iteration: {curve}"
    );
    let event: crate::MetricEvent =
        serde_json::from_str(curve.lines().next().expect("another item is present"))
            .expect("from_str succeeds");
    assert_eq!((event.step(), event.name()), (0, "iteration"));
    assert!(event.values().contains_key("loss"), "{curve}");
}

/// The GPU-tier twin of `an_iteration_hook_that_errors_aborts_the_run`: under `--features wedge`,
/// where [`crate::Tier::Auto`] resolves most configs to the GPU-resident dispatch, the hook and
/// the crash-safe curve must reach the resident trainers too, or `oniro.train(...)` would be
/// uninterruptible and a resident run that died mid-training would write no `metrics.jsonl`.
/// Both halves are asserted here, against a REAL resident REINFORCE run through the same public
/// entry point, because the thing being pinned is the WIRING: that `wedge::reinforce`'s loop
/// actually calls `resident_tick`.
///
/// The seam is reached via the thread-local `ObserverHub`, so `run_training_impl` installing it
/// around `algo.train` is what makes a `pub(crate)` call from inside the trainer sufficient — no
/// `run_*_resident` wrapper signature carries a callback. Tier pinned to `Gpu` for the same
/// reason the CPU tests pin `Cpu`: the subject of a test must not depend on the build's features.
/// Tiny (4 lanes, 16 hidden) and stopped at its first iteration, so it is one 64-step rollout on
/// the local GPU; touches the process-global init RNG, hence `test_rng_guard`.
#[cfg(feature = "wedge")]
#[test]
fn a_resident_run_is_interruptible_too() {
    let _guard = crate::test_rng_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let root = tmp.path().join("runs");
    let mut config = crate::RunConfig::default()
        .with_run_root(&root)
        .with_steps(5)
        .with_tier(crate::Tier::Gpu);
    config.run.num_envs = 4;
    config.train.hidden = 16;

    let seen = Rc::new(Cell::new(0u64));
    let counter = Rc::clone(&seen);
    let err = crate::run_training_interruptible(
        &config,
        None,
        Box::new(move |iteration| {
            counter.set(counter.get() + 1);
            Err(crate::OniroError::Interrupted(iteration))
        }),
    )
    .expect_err("the hook asked to stop, so the resident run must fail too");
    assert!(
        matches!(err, crate::OniroError::Interrupted(0)),
        "the hook's own error must reach the caller verbatim, got: {err}"
    );
    assert_eq!(
        seen.get(),
        1,
        "the resident loop must stop at the first refused iteration, not run to completion"
    );

    // …and the refused iteration had COMPLETED, so its curve point is already on disk — the
    // half of this that survives a kill rather than a cooperative abort.
    let run_dir = fs::read_dir(&root)
        .expect("the run root exists")
        .map(|entry| entry.expect("entry").path())
        .next()
        .expect("the interrupted resident run kept the iteration it finished");
    let curve = fs::read_to_string(run_dir.join("metrics.jsonl"))
        .expect("iteration 0 was streamed before the hook refused to continue");
    assert_eq!(
        curve.lines().count(),
        1,
        "exactly the one completed iteration: {curve}"
    );
    let event: crate::MetricEvent =
        serde_json::from_str(curve.lines().next().expect("another item is present"))
            .expect("from_str succeeds");
    assert_eq!((event.step(), event.name()), (0, "iteration"));
    // A resident point carries the RETURN its curve is made of and no `loss` — that tier's
    // losses never leave the device. See `resident_tick`.
    assert!(event.values().contains_key("return"), "{curve}");
    assert!(
        !event.values().contains_key("loss"),
        "the resident seam must not fabricate a loss it never read back: {curve}"
    );
    // Drain the device before returning. NOT part of what is asserted: an aborted resident run
    // is the one exit from `run_training_impl` that leaves the wgpu queue loaded — the success
    // path drains it implicitly when the checkpoint save reads every weight back to host — and a
    // process that exits within milliseconds of that segfaults inside the driver's teardown,
    // which is what running this test ALONE does. One tiny host read submits and waits for
    // everything queued behind it. Measured to be a property of the backend's teardown rather
    // than of the interrupt path: a resident run whose CHECKPOINT SAVE fails behaves the same,
    // and adding any later GPU test to the selection makes both go away.
    let _drained = Tensor::<1>::zeros([1], &backend::device()).into_data();
}

/// The per-iteration families stream too, and the trainer's OWN events REPLACE those generic
/// points rather than appending to them — otherwise a salvaged file would carry the same
/// iterations twice, under two names. At the seam, because the thing being pinned is the
/// replace; `a_failed_checkpoint_save_keeps_the_finished_curve` pins the wiring.
#[test]
fn the_trainers_own_events_replace_the_generic_partial_curve() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let metrics_path = tmp.path().join("metrics.jsonl");

    {
        let _observer = run::install_observer(&metrics_path, None);
        run::iteration_tick(0, 1.5, None).expect("no hook, so no abort");
        run::iteration_tick(1, 0.5, Some(42.0)).expect("no hook, so no abort");

        let streamed = fs::read_to_string(&metrics_path).expect("the partial curve exists");
        let lines: Vec<&str> = streamed.lines().collect();
        assert_eq!(
            lines.len(),
            2,
            "one line per completed iteration: {streamed}"
        );
        let first: crate::MetricEvent = serde_json::from_str(lines[0]).expect("from_str succeeds");
        assert_eq!((first.step(), first.name()), (0, "iteration"));
        assert_eq!(first.values().get("loss"), Some(&1.5));
        assert_eq!(
            first.values().get("return"),
            None,
            "an iteration that did not evaluate must not fabricate a return"
        );
        let second: crate::MetricEvent = serde_json::from_str(lines[1]).expect("from_str succeeds");
        assert_eq!(second.values().get("return"), Some(&42.0));

        // What every `run_*` wrapper now does one line BEFORE its fallible checkpoint save.
        run::stream_events(&[
            crate::MetricEvent::new(0, "train", "reinforce.update").with_value("loss", 1.5),
            crate::MetricEvent::new(1, "train", "reinforce.update").with_value("loss", 0.5),
        ])
        .expect("final metric persistence succeeds");
    }

    let salvaged = fs::read_to_string(&metrics_path).expect("the authoritative curve");
    let lines: Vec<&str> = salvaged.lines().collect();
    assert_eq!(
        lines.len(),
        2,
        "the algorithm's events REPLACE the generic ones, they do not append: {salvaged}"
    );
    for line in lines {
        let event: crate::MetricEvent = serde_json::from_str(line).expect("from_str succeeds");
        assert_eq!(event.name(), "reinforce.update", "{salvaged}");
    }
}

#[test]
fn a_checkpoint_fault_can_only_happen_after_authoritative_metrics() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let metrics_path = tmp.path().join("metrics.jsonl");
    let events = [crate::MetricEvent::new(0, "train", "family.update").with_value("loss", 1.25)];

    let _observer = run::install_observer(&metrics_path, None);
    run::iteration_tick(0, 9.0, None).expect("iteration_tick succeeds");
    let error = run::checkpoint_after_events(&events, || -> crate::Result<()> {
        let curve = fs::read_to_string(&metrics_path).expect("read_to_string succeeds");
        let event: crate::MetricEvent =
            serde_json::from_str(curve.trim()).expect("from_str succeeds");
        assert_eq!(event.name(), "family.update", "{curve}");
        Err(io::Error::other("injected checkpoint fault").into())
    })
    .expect_err("the injected persistence fault propagates");

    assert_eq!(error.phase(), Some(crate::TrainerPhase::Checkpoint));
    assert!(error.to_string().contains("injected checkpoint fault"));
    let curve = fs::read_to_string(&metrics_path).expect("read_to_string succeeds");
    assert!(curve.contains("\"family.update\""), "{curve}");
    assert!(!curve.contains("\"iteration\""), "{curve}");

    let already_phased = run::checkpoint_after_events(&[], || -> crate::Result<()> {
        Err(crate::OniroError::Phase {
            phase: crate::TrainerPhase::Collect,
            error: Box::new(crate::OniroError::Component(
                "injected pre-classified failure".to_string(),
            )),
        })
    })
    .expect_err("the injected pre-classified failure propagates");
    assert_eq!(
        already_phased.phase(),
        Some(crate::TrainerPhase::Collect),
        "a checkpoint boundary must not overwrite an existing precise phase"
    );
    assert_eq!(
        already_phased.to_string().matches("phase failed").count(),
        1,
        "an existing phase must not be nested inside another Phase error"
    );
}

/// Every CPU family/action-space adapter is forced through the tested ordering boundary.
/// Generic REINFORCE, PPO and SAC each cover both action spaces; the other four adapters are
/// distinct.
#[test]
fn every_cpu_adapter_uses_the_checkpoint_after_events_boundary() {
    let adapters = [
        (
            "reinforce-both",
            concat!(
                include_str!("../../reinforce.rs"),
                include_str!("../../reinforce/trainer.rs"),
                include_str!("../../reinforce/managed.rs"),
                include_str!("../../reinforce/registry.rs"),
                include_str!("../../reinforce/reinforce_step_trainer.rs"),
            ),
        ),
        (
            "ppo-both",
            concat!(
                include_str!("../../ppo.rs"),
                include_str!("../../ppo/ppo_config.rs"),
                include_str!("../../ppo/trainer.rs"),
                include_str!("../../ppo/ppo_step_trainer.rs"),
                include_str!("../../ppo/registry.rs"),
            ),
        ),
        (
            "sac-both",
            concat!(
                include_str!("../../sac_continuous.rs"),
                include_str!("../../sac_continuous/sac_config.rs"),
                include_str!("../../sac_continuous/trainer.rs"),
                include_str!("../../sac_continuous/sac_continuous_step_trainer.rs"),
                include_str!("../../sac_continuous/collection.rs"),
                include_str!("../../sac_continuous/checkpoint_adapter.rs"),
                include_str!("../../sac_continuous/learner.rs"),
            ),
        ),
        (
            "tdmpc2-discrete",
            concat!(
                include_str!("../../tdmpc2.rs"),
                include_str!("../../tdmpc2/td_mpc2_config.rs"),
                include_str!("../../tdmpc2/td_mpc2.rs"),
                include_str!("../../tdmpc2/trainer.rs"),
                include_str!("../../tdmpc2/browser_memory.rs"),
                include_str!("../../tdmpc2/collection.rs"),
                include_str!("../../tdmpc2/model.rs"),
                include_str!("../../tdmpc2/model/planner.rs"),
                include_str!("../../tdmpc2/registry.rs"),
                include_str!("../../tdmpc2/population.rs"),
            ),
        ),
        (
            "tdmpc2-continuous",
            concat!(
                include_str!("../../tdmpc2_continuous.rs"),
                include_str!("../../tdmpc2_continuous/td_mpc2_continuous_config.rs"),
                include_str!("../../tdmpc2_continuous/td_mpc2_continuous.rs"),
                include_str!("../../tdmpc2_continuous/trainer.rs"),
                include_str!("../../tdmpc2_continuous/collection.rs"),
            ),
        ),
        (
            "dreamer-discrete",
            include_str!("../../world_model/entry.rs"),
        ),
        (
            "dreamer-continuous",
            concat!(
                include_str!("../../world_model/continuous.rs"),
                include_str!("../../world_model/continuous/collection.rs"),
                include_str!("../../world_model/continuous/dreamer_continuous.rs"),
                include_str!("../../world_model/continuous/behaviour.rs"),
                include_str!("../../world_model/continuous/entry.rs"),
                include_str!("../../world_model/continuous/continuous_step_face.rs"),
            ),
        ),
    ];

    let reinforce_continuous = include_str!("../../reinforce_continuous.rs");
    assert!(
        reinforce_continuous.contains("reinforce::run_reinforce_gen_from(")
            && !reinforce_continuous.contains("progress::stream_events"),
        "reinforce-continuous must reach the boundary through the generic REINFORCE run"
    );
    for (adapter, source) in adapters {
        assert_eq!(
            source.matches("progress::checkpoint_after_events").count(),
            1,
            "{adapter} must have exactly one family-neutral checkpoint boundary"
        );
        assert!(
            !source.contains("progress::stream_events"),
            "{adapter} must not bypass the checkpoint boundary"
        );
    }
}

/// The headline failure the streaming exists for, end to end on a REAL run: training COMPLETES
/// and the end-of-run checkpoint save then fails, which must not discard the learning curve. The
/// save is made to fail the
/// way `toolkit::checkpoint`'s own tests model a crash — a directory squatting on the staging
/// path, so `save_module`'s write cannot land — planted from the iteration hook, the only caller
/// code that runs after the run directory is claimed and before the save is attempted.
///
/// Two iterations of cartpole is cheap; the run touches the process-global init RNG, hence
/// `test_rng_guard`.
#[test]
fn a_failed_checkpoint_save_keeps_the_finished_curve() {
    let _guard = crate::test_rng_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let root = tmp.path().join("runs");
    // Tier pinned to the CPU trainer: this asserts on the CPU checkpoint-save failure path and
    // on the algorithm's OWN `"reinforce.update"` events replacing the streamed generic ones —
    // a `stream_events` handover the resident wrappers have no place for (they checkpoint
    // inside the trainer). See `RunConfig::with_tier`.
    let config = crate::RunConfig::default()
        .with_run_root(&root)
        .with_steps(2)
        .with_tier(crate::Tier::Cpu);
    // The run root is empty, so the claim resolves to the config's own path — which is what lets
    // the hook name the checkpoint file it has to block before that file's directory exists.
    let run_dir = config.run_dir();
    let policy = run_dir.join("checkpoints").join("policy.safetensors");
    let poison = checkpoint::staging_path(&policy);

    let err = crate::run_training_interruptible(
        &config,
        None,
        Box::new(move |_iteration| {
            fs::create_dir_all(&poison).expect("block the checkpoint write");
            Ok(())
        }),
    )
    .expect_err("a blocked checkpoint write must fail the run");
    assert!(err.to_string().contains("checkpoint"), "{err}");
    assert!(
        !policy.exists(),
        "the checkpoint really did not get written"
    );

    let curve = fs::read_to_string(run_dir.join("metrics.jsonl"))
        .expect("the finished curve was streamed before the save was attempted");
    let events: Vec<crate::MetricEvent> = curve
        .lines()
        .map(|line| serde_json::from_str(line).expect("each line is a MetricEvent"))
        .collect();
    assert_eq!(events.len(), 2, "both completed iterations: {curve}");
    for (i, event) in events.iter().enumerate() {
        assert_eq!(event.step(), i as u64);
        assert_eq!(
            event.name(),
            "reinforce.update",
            "the ALGORITHM's own events, not the generic partial ones: {curve}"
        );
        assert!(event.values().contains_key("loss"), "{curve}");
        assert!(event.values().contains_key("return"), "{curve}");
    }
    // No `meta.json`: this is a SALVAGED curve, and that file remains the discriminator.
    assert!(!run_dir.join("checkpoints").join("meta.json").exists());
}

#[test]
fn continuous_reinforce_save_failure_keeps_authoritative_events() {
    let _guard = crate::test_rng_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let metrics_path = tmp.path().join("metrics.jsonl");
    let blocked_checkpoints = tmp.path().join("checkpoints");
    fs::create_dir_all(blocked_checkpoints.join("policy.safetensors-tmp"))
        .expect("create_dir_all succeeds");
    let write_directory = WriteDirectory::open(&blocked_checkpoints, "fixture")
        .expect("WriteDirectory::open succeeds");
    let config = ReinforceContinuousConfig {
        iterations: 1,
        max_episode_steps: 10,
        hidden: 8,
        episodes_per_update: 1,
        eval_every: 1,
        eval_episodes: 1,
        ..Default::default()
    };

    {
        let _observer = run::install_observer(&metrics_path, None);
        reinforce_continuous::run_reinforce_continuous_from::<Pendulum, _>(
            &config,
            &|seed| Pendulum::try_new(seed),
            None,
            &write_directory,
            None,
            1,
            false,
        )
        .expect_err("an occupied temporary leaf must refuse checkpoint creation");
    }

    let curve = fs::read_to_string(&metrics_path).expect("read_to_string succeeds");
    let events: Vec<crate::MetricEvent> = curve
        .lines()
        .map(|line| serde_json::from_str(line).expect("from_str succeeds"))
        .collect();
    let [event] = events.as_slice() else {
        panic!("one event expected: {curve}");
    };
    assert_eq!(event.name(), "reinforce_continuous.update", "{curve}");
    assert!(event.values().contains_key("loss"), "{curve}");
    assert!(event.values().contains_key("return"), "{curve}");
}

/// Every completed iteration ticks — including the LAST one on the persistent-env vectorized
/// REINFORCE path, whose budget check must not sit between the final update and its tick: that
/// would contradict [`crate::IterationHook`]'s "once per COMPLETED training iteration" and drop the
/// last point of the partial curve. `num_envs = 2`
/// selects that path; the other two REINFORCE loops are plain `for iter in 0..iterations` and
/// cannot skip their last. Touches the process-global init RNG, hence `test_rng_guard`.
#[test]
fn the_persistent_vectorized_path_ticks_on_its_final_update() {
    let _guard = crate::test_rng_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    // Tier pinned to the CPU trainer: the off-by-one being pinned is in the CPU REINFORCE
    // trainer's own persistent-env loop, which only the CPU dispatch runs. See
    // `RunConfig::with_tier`.
    let mut config = crate::RunConfig::default()
        .with_run_root(tmp.path().join("runs"))
        .with_steps(3)
        .with_tier(crate::Tier::Cpu);
    config.run.num_envs = 2;

    let seen = Rc::new(RefCell::new(Vec::new()));
    let recorder = Rc::clone(&seen);
    crate::run_training_interruptible(
        &config,
        None,
        Box::new(move |iteration| {
            recorder.borrow_mut().push(iteration);
            Ok(())
        }),
    )
    .expect("the run completes");
    assert_eq!(
        *seen.borrow(),
        vec![0, 1, 2],
        "one tick per completed update, the final one INCLUDED"
    );
}

/// The two halves together, end to end on a REAL model-based run: a TD-MPC2 run interrupted at
/// round 1 must leave a `metrics.jsonl` holding the rounds it DID finish — the case the whole
/// stream exists for, since TD-MPC2 builds its own `"tdmpc2.round"` events only after its last
/// round and checkpoints only after that, so before this a run killed at hour 5 of 6 wrote no
/// curve at all. Also pins the wiring `a_streamed_round_curve_survives_a_run_that_never_finished`
/// cannot: that the round loop actually calls the tick, with the round's real numbers.
///
/// The knobs are the smallest TD-MPC2 that trains (mirroring `tdmpc2`'s own unit tests), and the
/// run touches the process-global init RNG, hence `test_rng_guard`.
#[test]
fn an_interrupted_model_based_run_keeps_the_rounds_it_finished() {
    let _guard = crate::test_rng_guard();
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let root = tmp.path().join("runs");
    // Tier pinned to the CPU trainer: the tick this asserts on is `round_tick` — the `"round"`
    // event name and the mean update `loss` on it belong to `round_loop::run_rounds`, which the
    // GPU-resident dispatch bypasses (a resident round IS an iteration and ticks as one). See
    // `RunConfig::with_tier`.
    let mut config = crate::RunConfig::default()
        .with_run_root(&root)
        .with_tier(crate::Tier::Cpu);
    config.train.algo = "tdmpc2".to_string();
    config.train.env = "cartpole".to_string();
    config.train.max_episode_steps = 20;
    config.run.seed = 5;
    config.run.steps = 3; // 3 rounds; the hook stops the run at the second one
    config.tdmpc2.latent = 8;
    config.tdmpc2.hidden = 16;
    config.tdmpc2.horizon = 2;
    config.tdmpc2.batch_size = 8;
    config.tdmpc2.prefill_episodes = 2;
    config.tdmpc2.episodes_per_round = 1;
    config.tdmpc2.updates_per_round = 2;
    config.tdmpc2.eval_every = 2;
    config.tdmpc2.eval_episodes = 1;

    let err = crate::run_training_interruptible(
        &config,
        None,
        Box::new(|round| {
            if round >= 1 {
                return Err(crate::OniroError::Interrupted(round));
            }
            Ok(())
        }),
    )
    .expect_err("the hook stops the run at round 1");
    assert!(matches!(err, crate::OniroError::Interrupted(1)), "{err}");

    // The claim was NOT released even though `checkpoints/` is empty (TD-MPC2 saves only at the
    // end) — the partial curve is the artefact worth keeping.
    let run_dir = fs::read_dir(&root)
        .expect("the run root exists")
        .map(|entry| entry.expect("entry").path())
        .next()
        .expect("the interrupted run kept its directory");
    let curve = fs::read_to_string(run_dir.join("metrics.jsonl"))
        .expect("the partial curve was streamed as the rounds completed");
    let events: Vec<crate::MetricEvent> = curve
        .lines()
        .map(|line| serde_json::from_str(line).expect("each line is a MetricEvent"))
        .collect();
    assert_eq!(
        events.len(),
        2,
        "rounds 0 and 1 completed before the hook refused round 1: {curve}"
    );
    assert_eq!(events[0].step(), 0);
    assert_eq!(events[1].step(), 1);
    for event in &events {
        assert_eq!(
            event.name(),
            "round",
            "the generic round-loop event, not the algo's"
        );
        assert!(event.values().contains_key("loss"), "{curve}");
    }
    // `eval_every = 2` evaluates round 0 (and the last round, which never ran), so exactly the
    // first point carries a real return — the stream must not invent one for round 1.
    assert!(events[0].values().contains_key("return"), "{curve}");
    assert!(!events[1].values().contains_key("return"), "{curve}");
    // No `meta.json`: the discriminator between this partial curve and an authoritative one.
    assert!(!run_dir.join("checkpoints").join("meta.json").exists());
}
