use super::{config, validation};
use crate::wedge::{DqnConfig, OptimizerStepCounts};

#[test]
fn optimizer_counts_extend_resident_updates_without_changing_their_identity() {
    let outcome = || super::wedge_outcome(&[1.5, -2.0], Vec::new(), 4, 3);
    let counts = [
        OptimizerStepCounts::default(),
        OptimizerStepCounts {
            world_model: 1,
            actor: 2,
            critic: 2,
        },
        OptimizerStepCounts {
            world_model: 2,
            actor: 4,
            critic: 4,
        },
        OptimizerStepCounts {
            world_model: 3,
            actor: 6,
            critic: 6,
        },
    ];
    let before = outcome();
    let counted =
        super::with_optimizer_counts(outcome(), &counts).expect("with_optimizer_counts succeeds");
    assert_eq!(counted.events.len(), before.events.len());
    for (before, after) in before.events.iter().zip(&counted.events) {
        assert_eq!(after.name(), before.name());
        assert_eq!(after.phase(), before.phase());
        assert_eq!(after.step(), before.step());
        assert_eq!(after.values()["return"], before.values()["return"]);
    }
    let last = counted.events[1].values();
    assert_eq!(counted.events[1].step(), 3);
    assert_eq!(last["world_model_optimizer_steps"], 3.0);
    assert_eq!(last["actor_optimizer_steps"], 6.0);
    assert_eq!(last["critic_optimizer_steps"], 6.0);
    assert_eq!(counted.events[0].values()["actor_optimizer_steps"], 0.0);

    let Err(error) = super::with_optimizer_counts(outcome(), &counts[..2]) else {
        panic!("an eval point without counts is a component failure");
    };
    assert!(matches!(error, crate::OniroError::Component(_)));
}

#[test]
fn resident_browser_config_rejects_zero_lanes() {
    for (algo, env) in [
        ("dreamer", "cartpole"),
        ("tdmpc2", "cartpole"),
        ("tdmpc2", "pendulum"),
    ] {
        let mut config = crate::RunConfig::default();
        config.train.algo = algo.into();
        config.train.env = env.into();
        config.run.num_envs = 0;
        let error = super::resident_browser_config(&config)
            .expect_err("resident browser mapper must reject zero lanes");
        assert!(matches!(error, crate::OniroError::InvalidConfig(_)));
    }

    // Each lane-rounding mapper refuses zero lanes itself, not only behind the entry check.
    let mut zero_lanes = crate::RunConfig::default();
    zero_lanes.run.num_envs = 0;
    assert!(matches!(
        config::dreamer_resident_config(&zero_lanes),
        Err(crate::OniroError::InvalidConfig(_))
    ));
    assert!(matches!(
        config::tdmpc2_resident_config(&zero_lanes),
        Err(crate::OniroError::InvalidConfig(_))
    ));
    assert!(matches!(
        config::tdmpc2_resident_continuous_config(&zero_lanes),
        Err(crate::OniroError::InvalidConfig(_))
    ));
    assert_eq!(
        validation::lane_rounded_capacity(1_000, 3).expect("lane_rounded_capacity succeeds"),
        999
    );
    assert_eq!(
        validation::lane_rounded_capacity(2, 3).expect("lane_rounded_capacity succeeds"),
        3
    );

    let mut dqn = crate::RunConfig::default();
    dqn.run.num_envs = usize::MAX;
    let error = config::dqn_config(&dqn).expect_err("default DQN capacity must be checked");
    assert!(matches!(error, crate::OniroError::InvalidConfig(_)));
}

#[test]
fn managed_resident_eval_uses_the_recorded_limit_and_a_proved_lane_bound() {
    let mut config = crate::RunConfig::default();
    config.train.max_episode_steps = 37;
    assert_eq!(
        validation::resident_managed_eval_steps(&config, 8)
            .expect("resident_managed_eval_steps succeeds"),
        37
    );

    let error = validation::resident_managed_eval_steps(&config, 257)
        .expect_err("one managed resident batch has exactly 256 guaranteed lanes");
    assert!(
        error.to_string().contains("episodes") && error.to_string().contains("256"),
        "unexpected resident episode-bound error: {error}"
    );
}

#[test]
fn managed_resident_eval_selects_the_exact_stable_prefix() {
    let exact = validation::exact_resident_eval_returns("dqn", 2, vec![10.0, 20.0], None)
        .expect("exact_resident_eval_returns succeeds");
    assert_eq!(exact, vec![10.0, 20.0]);

    let surplus =
        validation::exact_resident_eval_returns("dqn", 2, vec![10.0, 20.0, 30.0, 40.0], None)
            .expect("exact_resident_eval_returns succeeds");
    assert_eq!(surplus, vec![10.0, 20.0]);
}

/// The managed prefix keeps the per-episode records of exactly the kept returns, after
/// proving the tap closed one episode per raw return, and consumes the count event.
#[test]
fn managed_resident_eval_keeps_the_aligned_episode_record_prefix() {
    use crate::toolkit::smoothness::{ActionMeasurements, EPISODE_EVENT, EVENT};
    let stream = || {
        let mut measurements = ActionMeasurements::try_new(2, None)
            .expect("ActionMeasurements::try_new succeeds")
            .with_episodes(256);
        for lane in [0, 0, 1] {
            measurements
                .record(lane, &[1.0], false)
                .expect("record succeeds");
            measurements
                .end_episode(lane)
                .expect("end_episode succeeds");
        }
        let mut events = Vec::new();
        measurements
            .finish_into(0, &mut events)
            .expect("finish_into succeeds");
        events
    };
    let mut events = stream();
    let kept =
        validation::exact_resident_eval_returns("ppo", 2, vec![1.0, 1.0, 1.0], Some(&mut events))
            .expect("exact_resident_eval_returns succeeds");
    assert_eq!(kept, vec![1.0, 1.0]);
    let names: Vec<&str> = events.iter().map(crate::MetricEvent::name).collect();
    assert_eq!(names, [EVENT, EPISODE_EVENT, EPISODE_EVENT]);
    assert_eq!(events[2].values()["lane"], 0.0);
    assert_eq!(events[2].values()["episode"], 1.0);

    let mut misaligned = stream();
    let error =
        validation::exact_resident_eval_returns("ppo", 2, vec![1.0; 4], Some(&mut misaligned))
            .expect_err("exact_resident_eval_returns is refused");
    assert!(error.to_string().contains("episode count"), "{error}");

    // A cell without episode accounting passes its pooled summary through untouched.
    let pooled = ActionMeasurements::try_new(1, None)
        .expect("ActionMeasurements::try_new succeeds")
        .finish(0)
        .expect("finish succeeds");
    let mut untapped = vec![pooled.clone()];
    validation::exact_resident_eval_returns("ppo", 1, vec![1.0, 2.0], Some(&mut untapped))
        .expect("exact_resident_eval_returns succeeds");
    assert_eq!(untapped, [pooled]);
}

#[test]
fn managed_resident_eval_rejects_an_underfilled_stream() {
    let error = validation::exact_resident_eval_returns("dreamer", 3, vec![10.0, 20.0], None)
        .expect_err("managed evaluation must not fabricate a missing episode return");
    assert_eq!(
        error.to_string(),
        "component error: resident dreamer evaluation requested 3 episodes but produced only 2"
    );
}

/// The observable end of the rule, through the same mapper every resident trainer returns
/// through: the `MetricEvent` `step` that reaches `metrics.jsonl` must be the ITERATION the
/// point was measured at. A 21-iteration run at cadence 10 evaluates at 0, 10 and 20 — those
/// are the three steps written, not the curve indices 0, 1, 2.
#[test]
fn wedge_outcome_stamps_each_event_with_its_measurement_iteration() {
    let outcome = super::wedge_outcome(&[1.0, 2.0, 3.0], Vec::new(), 21, 10);
    let steps: Vec<u64> = outcome
        .events
        .iter()
        .map(super::super::observability::MetricEvent::step)
        .collect();
    assert_eq!(steps, vec![0, 10, 20]);
    // The curve's LAST point stays the reported final metric, whatever its step.
    assert!((outcome.final_metric - 3.0).abs() < 1e-9);
}

/// An eval-cadence curve must be labelled with the ITERATION each point was measured at, not
/// with its position in the vector. The resident trainers evaluate when
/// `iteration % eval_every == 0 || iteration + 1 == iterations`, so a 100-iteration run at the
/// default cadence 10 yields 11 points measured at 0, 10, …, 90 and the forced final 99 — the
/// point taken at iteration 90 must be written to `metrics.jsonl` as step 90, not step 9.
#[test]
fn eval_cadence_points_carry_their_real_iteration() {
    let iters = super::curve_iterations(11, 100, 10);
    assert_eq!(iters.len(), 11);
    assert_eq!(iters[0], 0);
    assert_eq!(iters[9], 90);
    assert_eq!(iters[10], 99, "the final iteration is always evaluated");
}

/// A per-iteration curve (resident REINFORCE / PPO) passes `eval_every = 1`, which must be the
/// identity — every iteration is a point, and the last one is `iterations - 1`.
#[test]
fn per_iteration_curves_are_the_identity() {
    assert_eq!(super::curve_iterations(4, 4, 1), vec![0, 1, 2, 3]);
}

/// Defensive fallback: when the rebuilt schedule does not match the curve length (a trainer
/// changed its push rule, or a run that stopped early), fall back to the curve index rather
/// than inventing iteration numbers or dropping points. `eval_every = 0` — which makes the
/// trainers' `eval_every > 0 && …` guard push nothing — is the degenerate case of the same
/// rule.
#[test]
fn a_curve_that_does_not_match_the_schedule_falls_back_to_its_index() {
    assert_eq!(super::curve_iterations(3, 100, 10), vec![0, 1, 2]);
    assert_eq!(super::curve_iterations(2, 100, 0), vec![0, 1]);
}

/// `[world_model] batch_size` is the resident Dreamer's ONE batch knob — it sizes the
/// world-model window minibatch, the imagination start-state batch it is pinned to, and the
/// update-readiness threshold. It was absent from the struct literal, so a config asking for a small
/// batch (to fit a small device) silently trained at `DreamerResidentConfig::default()`'s 64
/// while its archived `config.toml` recorded the requested value.
#[test]
fn the_resident_dreamer_reads_the_world_model_batch_size() {
    let mut config = crate::RunConfig::default();
    config.world_model.batch_size = 8;
    assert_eq!(
        config::dreamer_resident_config(&config)
            .expect("dreamer_resident_config succeeds")
            .batch_size,
        8
    );
    // The section default must reach the resident path too — not the wedge struct's own 64.
    let default_section = crate::RunConfig::default();
    assert_eq!(
        config::dreamer_resident_config(&default_section)
            .expect("dreamer_resident_config succeeds")
            .batch_size,
        default_section.world_model.batch_size
    );
}

/// The update-to-data ratio and the greedy-eval cadence have exact resident counterparts
/// (`updates_per_iter` / `eval_every`, a resident round being an iteration), and the CPU mapper
/// wires both — so leaving them out of the resident literal was a tier-specific DROP, not a
/// knob without meaning: the run performed the wedge default 16 updates instead of the
/// configured count, and evaluated on the wedge default cadence.
#[test]
fn the_resident_tdmpc2_reads_the_update_and_eval_cadence_knobs() {
    let mut config = crate::RunConfig::default();
    config.tdmpc2.updates_per_round = 100;
    config.tdmpc2.eval_every = 1;
    let cfg = config::tdmpc2_resident_config(&config).expect("tdmpc2_resident_config succeeds");
    assert_eq!(cfg.updates_per_iter, 100);
    assert_eq!(cfg.eval_every, 1);
    // …and the `[tdmpc2]` defaults, not the wedge struct's (16 / 10), apply to a bare config.
    let default_section = crate::RunConfig::default();
    let cfg =
        config::tdmpc2_resident_config(&default_section).expect("tdmpc2_resident_config succeeds");
    assert_eq!(
        cfg.updates_per_iter,
        default_section.tdmpc2.updates_per_round
    );
    assert_eq!(cfg.eval_every, default_section.tdmpc2.eval_every);
}

/// The CONTINUOUS resident TD-MPC2 has the SAME two counterparts (`updates_per_iter`,
/// `eval_every`) as the discrete one, so dropping them here made two identically-named TOML
/// keys behave differently on one tier: `[tdmpc2] updates_per_round` was honoured while
/// `[tdmpc2_continuous] updates_per_round = 60` silently ran the wedge default 40, and the
/// configured eval cadence 3 ran at 10. A mapper asymmetry is exactly the kind of drift a
/// reader comparing the two sections cannot see.
#[test]
fn the_resident_continuous_tdmpc2_reads_the_update_and_eval_cadence_knobs() {
    let mut config = crate::RunConfig::default();
    config.tdmpc2_continuous.updates_per_round = 100;
    config.tdmpc2_continuous.eval_every = 1;
    let cfg = config::tdmpc2_resident_continuous_config(&config)
        .expect("tdmpc2_resident_continuous_config succeeds");
    assert_eq!(cfg.updates_per_iter, 100);
    assert_eq!(cfg.eval_every, 1);
    // …and the `[tdmpc2_continuous]` defaults (60 / 3), not the wedge struct's (40 / 10).
    let default_section = crate::RunConfig::default();
    let cfg = config::tdmpc2_resident_continuous_config(&default_section)
        .expect("tdmpc2_resident_continuous_config succeeds");
    assert_eq!(
        cfg.updates_per_iter,
        default_section.tdmpc2_continuous.updates_per_round
    );
    assert_eq!(cfg.eval_every, default_section.tdmpc2_continuous.eval_every);
}

/// The `DqnConfig` a default `RunConfig` maps to must equal expected literals field-by-field
/// (default `[run]`: steps 3 / `num_envs` 1 / seed 0; default `[train]`: hidden 64 / lr 1e-2 /
/// gamma 0.99). Resident behaviour at defaults must not change — byte-identical inputs to the
/// trainers.
#[test]
fn a_default_run_config_maps_to_the_pre_section_dqn_literals() {
    let cfg = config::dqn_config(&crate::RunConfig::default()).expect("dqn_config succeeds");
    assert_eq!(cfg.iterations, 3);
    assert_eq!(cfg.num_envs, 1);
    assert_eq!(cfg.collect_steps, 32);
    assert_eq!(cfg.hidden, 64);
    assert_eq!(cfg.learning_rate, 1e-2);
    assert_eq!(cfg.gamma, 0.99);
    assert_eq!(cfg.seed, 0);
    assert_eq!(cfg.batch_size, 128);
    assert_eq!(cfg.updates_per_iter, 32);
    assert_eq!(cfg.replay_cap, 128, "num_envs × 128 at num_envs = 1");
    assert_eq!(cfg.target_update_every, 10);
    assert_eq!(cfg.epsilon, 1.0);
    assert_eq!(cfg.eval_every, 10);
    assert_eq!(cfg.eval_steps, 512);
    assert_eq!(cfg.eval_num_envs, 256);
}

/// Every one of the nine `[dqn]` knobs must land on its `DqnConfig` counterpart. Distinct
/// off-default values per field so a crossed wire cannot cancel out; the auto replay capacity
/// (`None` → `num_envs × 128`) and an explicit multiple both covered.
#[test]
fn every_dqn_section_knob_reaches_the_resident_config() {
    let mut config = crate::RunConfig::default();
    config.run.num_envs = 4;
    config.dqn.collect_steps = 7;
    config.dqn.batch_size = 24;
    config.dqn.updates_per_iter = 5;
    config.dqn.replay_cap = Some(4 * 300);
    config.dqn.target_update_every = 3;
    config.dqn.epsilon = 0.25;
    config.dqn.eval_every = 2;
    config.dqn.eval_steps = 96;
    config.dqn.eval_num_envs = 16;
    let cfg = config::dqn_config(&config).expect("dqn_config succeeds");
    assert_eq!(cfg.collect_steps, 7);
    assert_eq!(cfg.batch_size, 24);
    assert_eq!(cfg.updates_per_iter, 5);
    assert_eq!(cfg.replay_cap, 1200);
    assert_eq!(cfg.target_update_every, 3);
    assert_eq!(cfg.epsilon, 0.25);
    assert_eq!(cfg.eval_every, 2);
    assert_eq!(cfg.eval_steps, 96);
    assert_eq!(cfg.eval_num_envs, 16);

    // Omitted replay_cap keeps the auto capacity at THIS width, not a fixed 128.
    config.dqn.replay_cap = None;
    assert_eq!(
        config::dqn_config(&config)
            .expect("dqn_config succeeds")
            .replay_cap,
        4 * 128
    );
}

/// Drift guard: the `[dqn]` section defaults must mirror `wedge::DqnConfig::default()` on the
/// eight scalar knobs, exactly as `[sac]` mirrors `SacConfig` — so the section and the typed
/// API cannot quietly diverge. The section's `None` capacity maps to the typed default's at the
/// typed default's width, since both are `num_envs × DQN_REPLAY_PER_LANE`.
#[test]
fn dqn_section_defaults_mirror_the_wedge_config_defaults() {
    let section = crate::DqnSection::default();
    let wedge = DqnConfig::default();
    let mut run = crate::RunConfig::default();
    run.run.num_envs = wedge.num_envs;
    assert_eq!(
        config::dqn_config(&run)
            .expect("dqn_config succeeds")
            .replay_cap,
        wedge.replay_cap
    );
    assert_eq!(section.collect_steps, wedge.collect_steps);
    assert_eq!(section.batch_size, wedge.batch_size);
    assert_eq!(section.updates_per_iter, wedge.updates_per_iter);
    assert_eq!(section.replay_cap, None);
    assert_eq!(section.target_update_every, wedge.target_update_every);
    assert_eq!(section.epsilon, wedge.epsilon);
    assert_eq!(section.eval_every, wedge.eval_every);
    assert_eq!(section.eval_steps, wedge.eval_steps);
    assert_eq!(section.eval_num_envs, wedge.eval_num_envs);
}

/// A resident Dreamer ITERATION is what `[dreamer]` calls a round, so its per-round WM/AC
/// update counts and its eval cadence have exact same-NAMED counterparts on
/// `DreamerResidentConfig`.
/// They were missing from the literal, so a config asking for the CPU tier's 10 WM + 12 AC
/// steps at cadence 4 ran the wedge struct's 8 + 8 at cadence 10 — the same silent
/// tier-specific drop `[world_model] batch_size` had, and invisible in the archived
/// `config.toml`.
#[test]
fn the_resident_dreamer_reads_the_per_round_update_and_eval_knobs() {
    let mut config = crate::RunConfig::default();
    config.dreamer.wm_steps_per_round = 3;
    config.dreamer.ac_steps_per_round = 5;
    config.dreamer.eval_every = 7;
    let cfg = config::dreamer_resident_config(&config).expect("dreamer_resident_config succeeds");
    assert_eq!(cfg.wm_steps_per_round, 3);
    assert_eq!(cfg.ac_steps_per_round, 5);
    assert_eq!(cfg.eval_every, 7);
    // …and the `[dreamer]` defaults (10 / 12 / 4), not the wedge struct's (8 / 8 / 10).
    let default_section = crate::RunConfig::default();
    let cfg = config::dreamer_resident_config(&default_section)
        .expect("dreamer_resident_config succeeds");
    assert_eq!(
        cfg.wm_steps_per_round,
        default_section.dreamer.wm_steps_per_round
    );
    assert_eq!(
        cfg.ac_steps_per_round,
        default_section.dreamer.ac_steps_per_round
    );
    assert_eq!(cfg.eval_every, default_section.dreamer.eval_every);
}
