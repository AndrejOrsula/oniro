use super::super::WorldModelConfig;
use super::{Dreamer, DreamerConfig};
use crate::reinforce::ReinforceConfig;
use crate::round_loop::RoundUpdate;
use crate::toolkit::backend;
use crate::toolkit::checkpoint::Progress;
use crate::toolkit::replay::EpisodeData;
use burn::tensor::Tensor;
use rand::SeedableRng;
use rand::rngs::StdRng;

/// A fresh in-run population draws each member's actor on its own, because Burn 0.22 clones
/// share one lazy initialization; a population started from an initialized actor (a resumed
/// or trained one) copies it into every member.
#[test]
fn a_fresh_population_draws_each_members_actor_and_copies_an_initialized_one() {
    let _guard = crate::test_rng_guard();
    let device = backend::device();
    let config = DreamerConfig::default();
    let probe = |agent: &Dreamer| {
        let rssm = agent.learner.rssm();
        let state = Tensor::<2>::ones([1, rssm.hidden + rssm.latent_dim()], &device);
        agent
            .learner
            .actor()
            .logits(state)
            .into_data()
            .try_to_vec::<f32>()
            .expect("actor logits export")
    };

    let mut fresh = Dreamer::new(&config, 4, 2, 1.0, &device);
    fresh.learner.start_population(2);
    let first = probe(&fresh);
    fresh.learner.activate_member(1);
    assert_ne!(
        probe(&fresh),
        first,
        "member 1 drew the same actor as member 0"
    );

    let mut trained = Dreamer::new(&config, 4, 2, 1.0, &device);
    let before = probe(&trained);
    trained.learner.start_population(2);
    trained.learner.activate_member(1);
    assert_eq!(probe(&trained), before, "an initialized actor is copied");
}

/// The resident trainers' guard passes a constant schedule (no end, or an end equal to the
/// start) and refuses a ramp by naming the field and the caller's context.
#[test]
fn require_constant_entropy_refuses_only_a_ramp() {
    let mut config = DreamerConfig::default();
    config
        .require_constant_entropy("ctx")
        .expect("require_constant_entropy succeeds");
    config.entropy_coef_end = Some(config.entropy_coef);
    config
        .require_constant_entropy("ctx")
        .expect("require_constant_entropy succeeds");
    config.entropy_coef_end = Some(config.entropy_coef / 10.0);
    match config.require_constant_entropy("ctx") {
        Err(crate::OniroError::InvalidConfig(message)) => assert!(
            message.starts_with("ctx: ") && message.contains("dreamer.entropy_coef_end"),
            "{message}"
        ),
        other => panic!("expected InvalidConfig, got {other:?}"),
    }
}

/// The config mapper alone keeps the unit reward scale (the GPU-resident trainers read
/// it there), and the discrete face's learner carries the bound its environment declared, which
/// is what caps the imagined λ-returns.
#[test]
fn the_learner_caps_returns_at_the_environment_reward_bound() {
    let _guard = crate::test_rng_guard();
    let device = backend::device();
    let config = DreamerConfig::default();
    assert_eq!(config.hyper().reward_bound.to_bits(), 1.0f32.to_bits());
    for bound in [1.0, 20.0, f32::INFINITY] {
        let agent = Dreamer::new(&config, 4, 2, bound, &device);
        assert_eq!(
            agent.learner.hyper().reward_bound.to_bits(),
            bound.to_bits()
        );
    }
}

/// A resumed run restores the cumulative round and then trains `rounds` more, so the entropy
/// decay must hold at its end value rather than extrapolate past it and go negative.
#[test]
fn the_entropy_decay_holds_its_end_value_after_a_resume() {
    let _guard = crate::test_rng_guard();
    let device = backend::device();
    let config = DreamerConfig {
        rounds: 3,
        entropy_coef: 3e-3,
        entropy_coef_end: Some(1e-3),
        ..DreamerConfig::default()
    };
    let mut agent = Dreamer::new(&config, 4, 2, 1.0, &device);
    let at = |agent: &mut Dreamer, round| {
        agent.learner.restore_progress(&Progress {
            round,
            ..Progress::default()
        });
        agent.learner.entropy_coef()
    };
    let close = |value: f32, expected: f32| (value - expected).abs() < 1e-9;
    assert!(close(at(&mut agent, 0), 3e-3));
    assert!(close(at(&mut agent, 1), 2e-3));
    let end = at(&mut agent, 2);
    assert!(close(end, 1e-3), "{end}");
    for resumed in [3, 5, 100] {
        assert_eq!(
            at(&mut agent, resumed).to_bits(),
            end.to_bits(),
            "round {resumed}"
        );
    }
}

/// a chain of resumed segments carrying one `[run] schedule_steps` span decays the
/// entropy bonus exactly as one unsegmented run does; without it the decay completes inside
/// the first segment.
#[test]
fn a_segment_chain_on_one_schedule_span_matches_the_unsegmented_entropy_decay() {
    let _guard = crate::test_rng_guard();
    let device = backend::device();
    let (total, segment) = (9, 3);
    let base = DreamerConfig {
        entropy_coef: 3e-3,
        entropy_coef_end: Some(1e-3),
        ..DreamerConfig::default()
    };
    // One run of `rounds` rounds resumed at cumulative round `start`, as `resume` restores it.
    let trace = |config: &DreamerConfig, start: usize| -> Vec<u32> {
        let mut agent = Dreamer::new(config, 4, 2, 1.0, &device);
        agent.learner.restore_progress(&Progress {
            round: start,
            ..Progress::default()
        });
        (0..config.rounds)
            .map(|_| {
                let coef = agent.learner.entropy_coef().to_bits();
                agent.learner.store_return_range_ema(1.0);
                agent.learner.advance_round();
                coef
            })
            .collect()
    };
    let whole = trace(
        &DreamerConfig {
            rounds: total,
            ..base.clone()
        },
        0,
    );
    let (mut spanned, mut per_run) = (Vec::new(), Vec::new());
    for offset in (0..total).step_by(segment) {
        let segment_config = DreamerConfig {
            rounds: segment,
            ..base.clone()
        };
        spanned.extend(trace(
            &DreamerConfig {
                schedule: Some(crate::ScheduleSpan {
                    offset,
                    horizon: total,
                }),
                ..segment_config.clone()
            },
            offset,
        ));
        per_run.extend(trace(&segment_config, offset));
    }
    assert_eq!(spanned, whole);
    assert_ne!(
        per_run, whole,
        "without a schedule span, each resumed segment restarts its schedule"
    );
}

#[test]
fn review_cpu_dreamer_vector_replay_budget_includes_final_sweep_and_cap() {
    // Discrete Dreamer has a one-episode bootstrap here and requests one online episode.
    // A four-lane final sweep may complete three extra episodes before the collector stops.
    let config = DreamerConfig {
        rounds: 1,
        episodes_per_round: 1,
        replay_capacity_episodes: None,
        world_model: WorldModelConfig {
            snapshot_count: 1,
            episodes_per_snapshot: 1,
            reinforce: ReinforceConfig {
                max_episode_steps: 10_000,
                ..ReinforceConfig::default()
            },
            ..WorldModelConfig::default()
        },
        ..DreamerConfig::default()
    };
    assert!(
        config.validate_replay_budget(44_000, 2, 4).is_err(),
        "the admitted byte estimate must include three completed tail episodes from the last four-lane sweep"
    );

    let capped = DreamerConfig {
        replay_capacity_episodes: Some(2),
        ..config
    };
    capped
        .validate_replay_budget(44_000, 2, 4)
        .expect("the replay cap bounds retained replay despite sweep overshoot");
}

#[test]
fn a_resumed_replay_replaces_the_prefill_in_the_budget() {
    let config = DreamerConfig {
        rounds: 1,
        episodes_per_round: 1,
        replay_capacity_episodes: None,
        world_model: WorldModelConfig {
            snapshot_count: 1,
            episodes_per_snapshot: 1,
            reinforce: ReinforceConfig {
                max_episode_steps: 10_000,
                ..ReinforceConfig::default()
            },
            ..WorldModelConfig::default()
        },
        ..DreamerConfig::default()
    };
    config
        .validate_replay_budget(44_000, 2, 1)
        .expect("one prefill episode plus one online episode fits");
    assert!(
        config.validate_replay_budget_from(44_000, 2, 1, 4).is_err(),
        "four loaded episodes plus one online episode must be priced, not the one-episode prefill"
    );
    DreamerConfig {
        replay_capacity_episodes: Some(2),
        ..config
    }
    .validate_replay_budget_from(44_000, 2, 1, 2)
    .expect("the cap still bounds a resumed replay");
}

#[must_use]
fn behaviour_outputs(agent: &Dreamer) -> (Vec<f32>, Vec<f32>) {
    let state_dim = agent.rssm().hidden + agent.rssm().latent_dim();
    let state = Tensor::<2>::zeros([1, state_dim], agent.device());
    let actor = agent
        .actor()
        .logits(state.clone())
        .into_data()
        .try_to_vec::<f32>()
        .expect("actor output export");
    let critic = agent
        .learner
        .critic()
        .raw(state)
        .into_data()
        .try_to_vec::<f32>()
        .expect("critic output export");
    (actor, critic)
}

#[test]
fn non_finite_behaviour_round_aborts_before_actor_or_critic_optimisation() {
    let _guard = crate::test_rng_guard();
    let device = backend::device();
    device.seed(17);
    let config = DreamerConfig {
        wm_steps_per_round: 0,
        pretrain_wm_steps: 1,
        ac_steps_per_round: 1,
        imag_batch: 1,
        imag_horizon: 2,
        world_model: WorldModelConfig {
            batch_size: 1,
            window: 1,
            ..WorldModelConfig::default()
        },
        ..DreamerConfig::default()
    };

    let mut agent = Dreamer::new(&config, 4, 2, 1.0, &device);
    agent.replay.push(EpisodeData {
        observations: vec![0.1, -0.2, 0.3, -0.4],
        actions: vec![1.0, 0.0],
        rewards: vec![1.0],
        len: 1,
        terminated: false,
    });
    let before = behaviour_outputs(&agent);
    let mut rng = StdRng::seed_from_u64(23);

    let error =
        super::super::behaviour::with_forced_non_finite_return(|| agent.update_round(&mut rng))
            .expect_err("the injected non-finite return must abort the round");

    assert_eq!(
        error.phase(),
        Some(crate::TrainerPhase::UpdateActorValuePlanner)
    );
    assert!(error.to_string().contains("imagined return"));
    assert_eq!(behaviour_outputs(&agent), before);
    assert!(agent.actor_losses.is_empty());
    assert!(agent.critic_losses.is_empty());
    assert!(agent.imagined_returns.is_empty());
    assert!(agent.round_metrics.is_empty());
    assert_eq!(
        agent.round(),
        0,
        "failed round must not advance its schedule"
    );
}

fn assert_non_finite_behaviour_objective_aborts(
    objective: super::super::behaviour::BehaviourObjective,
) {
    let _guard = crate::test_rng_guard();
    let device = backend::device();
    device.seed(17);
    let config = DreamerConfig {
        wm_steps_per_round: 0,
        pretrain_wm_steps: 1,
        ac_steps_per_round: 1,
        imag_batch: 1,
        imag_horizon: 2,
        world_model: WorldModelConfig {
            batch_size: 1,
            window: 2,
            warmup: 1,
            ..WorldModelConfig::default()
        },
        ..DreamerConfig::default()
    };
    config
        .validate()
        .expect("the discrete objective-fault fixture is valid");
    let mut agent = Dreamer::new(&config, 4, 2, 1.0, &device);
    agent.replay.push(EpisodeData {
        observations: vec![0.1, -0.2, 0.3, -0.4],
        actions: vec![1.0, 0.0],
        rewards: vec![1.0],
        len: 1,
        terminated: false,
    });
    let before = behaviour_outputs(&agent);
    let ema_before = agent.learner.return_range_ema();

    let mut rng = StdRng::seed_from_u64(23);
    let (result, evidence) =
        super::super::behaviour::with_forced_non_finite_objective(objective, || {
            agent.update_round(&mut rng)
        });

    assert!(
        evidence.injected,
        "the objective fault must be injected: {objective:?}"
    );
    assert!(
        evidence.finite_imagined_returns_validated,
        "imagined returns must validate before asserting objective failure: {objective:?}"
    );
    let error = result.expect_err("non-finite behaviour objective must abort the update");
    assert_eq!(
        error.phase(),
        Some(crate::TrainerPhase::UpdateActorValuePlanner)
    );
    assert!(error.to_string().contains("non-finite"), "{error}");
    assert_eq!(behaviour_outputs(&agent), before);
    assert_eq!(agent.learner.return_range_ema(), ema_before);
    assert!(agent.actor_losses.is_empty());
    assert!(agent.critic_losses.is_empty());
    assert!(agent.imagined_returns.is_empty());
    assert!(agent.round_metrics.is_empty());
    assert_eq!(agent.round(), 0);
}

#[test]
fn non_finite_actor_log_probability_aborts_before_optimizer_or_progress() {
    assert_non_finite_behaviour_objective_aborts(
        super::super::behaviour::BehaviourObjective::ActorLogProbability,
    );
}

#[test]
fn non_finite_live_critic_prediction_aborts_before_optimizer_or_progress() {
    assert_non_finite_behaviour_objective_aborts(
        super::super::behaviour::BehaviourObjective::LiveCriticPrediction,
    );
}

#[test]
fn malformed_replay_reports_the_world_model_update_phase() {
    let _guard = crate::test_rng_guard();
    let device = backend::device();
    device.seed(17);
    let config = DreamerConfig {
        wm_steps_per_round: 1,
        ac_steps_per_round: 0,
        world_model: WorldModelConfig {
            batch_size: 1,
            window: 1,
            ..WorldModelConfig::default()
        },
        ..DreamerConfig::default()
    };
    let mut agent = Dreamer::new(&config, 4, 2, 1.0, &device);
    agent.replay.push(EpisodeData {
        observations: vec![0.1, -0.2, 0.3],
        actions: vec![1.0, 0.0],
        rewards: vec![1.0],
        len: 1,
        terminated: false,
    });

    let error = agent
        .update_round(&mut StdRng::seed_from_u64(23))
        .expect_err("malformed replay must fail before the world-model optimizer step");
    assert_eq!(error.phase(), Some(crate::TrainerPhase::UpdateWorldModel));
    assert!(error.to_string().contains("replay"), "{error}");
}

/// A world-model update that fails before its optimiser step (here a zero-row window batch)
/// hands the model and optimiser back to the learner, so the next update still runs instead of
/// panicking on a missing model.
#[test]
fn a_failed_world_model_update_keeps_the_model_and_optimiser() {
    let _guard = crate::test_rng_guard();
    let device = backend::device();
    device.seed(17);
    let config = DreamerConfig {
        world_model: WorldModelConfig {
            batch_size: 1,
            window: 4,
            ..WorldModelConfig::default()
        },
        ..DreamerConfig::default()
    };
    let mut agent = Dreamer::new(&config, 4, 2, 1.0, &device);
    let len = 8;
    agent.replay.push(EpisodeData {
        observations: (0..len * 4).map(|i| (i as f32 * 0.1).sin()).collect(),
        actions: (0..len)
            .flat_map(|t| [(t % 2) as f32, ((t + 1) % 2) as f32])
            .collect(),
        rewards: vec![1.0; len],
        len,
        terminated: false,
    });
    let mut rng = StdRng::seed_from_u64(23);
    let zero_batch = WorldModelConfig {
        batch_size: 0,
        ..agent.world_model.clone()
    };

    let error = agent
        .learner
        .update_world_model(&zero_batch, &agent.replay, 1, &mut rng, None)
        .expect_err("a zero-row window batch is refused");
    assert!(matches!(error, crate::OniroError::Replay(_)), "{error}");
    agent
        .learner
        .update_world_model(&agent.world_model, &agent.replay, 1, &mut rng, None)
        .expect("the learner keeps its model and optimiser after the failed update");
}
