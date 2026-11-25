use super::td_mpc2_continuous::TdMpc2Continuous;
use super::td_mpc2_continuous_config::{self, TdMpc2ContinuousConfig};
use super::trainer::{self, TdMpc2ContinuousStepTrainer};
use crate::algo_env::ContinuousEnvSelected;
use crate::driver::{StepTrainer, StepTrainerState};
use crate::tdmpc2_continuous::collection;
use crate::toolkit::backend;
use crate::toolkit::env::{ContinuousEnv, Pendulum};
use crate::toolkit::replay::EpisodeData;
use crate::toolkit::smoothness::{ActionMeasurements, Aggregate};
use crate::{FamilyRun, MetricEvent, RunConfig, tdmpc2};
use burn::tensor::{Tensor, TensorData};
use rand::SeedableRng;
use rand::rngs::StdRng;

#[test]
fn review_cpu_tdmpc2_continuous_vector_replay_budget_includes_final_sweep_and_cap() {
    // One prefill episode plus one requested episode fits. Four-lane collection can retain
    // four online episodes in its final sweep, so the actual peak is five before capping.
    let config = TdMpc2ContinuousConfig {
        rounds: 1,
        episodes_per_round: 1,
        prefill_episodes: 1,
        max_episode_steps: 10_000,
        replay_capacity_episodes: None,
        ..TdMpc2ContinuousConfig::default()
    };
    assert!(
        config.validate_replay_budget(44_000, 2, 4).is_err(),
        "the admitted byte estimate must include three completed tail episodes from the last four-lane sweep"
    );

    let capped = TdMpc2ContinuousConfig {
        replay_capacity_episodes: Some(2),
        ..config
    };
    capped
        .validate_replay_budget(44_000, 2, 4)
        .expect("the replay cap bounds retained replay despite sweep overshoot");
}

#[test]
fn review_cpu_tdmpc2_continuous_zero_online_episodes_do_not_step_browser_env() {
    use rand::SeedableRng;

    let _guard = crate::test_rng_guard();
    let config = TdMpc2ContinuousConfig {
        episodes_per_round: 0,
        updates_per_round: 1,
        prefill_episodes: 1,
        eval_episodes: 1,
        horizon: 1,
        latent: 8,
        hidden: 16,
        batch_size: 1,
        max_episode_steps: 2,
        plan_samples: 1,
        plan_pi_samples: 0,
        plan_elites: 1,
        plan_iters: 1,
        ..TdMpc2ContinuousConfig::default()
    };
    let device = backend::device();
    device.seed(config.seed);
    let mut env = Pendulum::try_new(config.seed).expect("Pendulum::try_new succeeds");
    let (obs_dim, act_dim) = (env.obs_dim(), env.act_dim());
    let (low, high) = (env.action_low(), env.action_high());
    let observation = env.reset().expect("reset succeeds");
    config.validate().expect("validate succeeds");
    config
        .validate_env_shapes(obs_dim, act_dim, &low, &high)
        .expect("validate_env_shapes succeeds");
    let mut agent = TdMpc2Continuous::new(&config, obs_dim, act_dim, low, high, &device);
    agent.replay.push(EpisodeData {
        observations: vec![0.0; 2 * obs_dim],
        actions: vec![0.0; 2 * act_dim],
        rewards: vec![1.0, 1.0],
        len: 2,
        terminated: false,
    });
    let make_env: Box<dyn Fn(u64) -> crate::Result<ContinuousEnvSelected>> =
        Box::new(|seed| Pendulum::try_new(seed).map(ContinuousEnvSelected::Pendulum));
    let mut stepper = TdMpc2ContinuousStepTrainer {
        agent,
        env: ContinuousEnvSelected::Pendulum(env),
        rng: StdRng::seed_from_u64(config.seed),
        observation: observation.clone(),
        episode_steps: 0,
        cur_obs: Vec::new(),
        cur_act: Vec::new(),
        cur_rew: Vec::new(),
        cur_len: 0,
        episodes_this_round: 0,
        max_episode_steps: config.max_episode_steps,
        eval_episodes: config.eval_episodes,
        eval_seed: config.seed.wrapping_add(7),
        progress: StepTrainerState::new(1),
        display_envs: Vec::new(),
        display_obs: Vec::new(),
        display_rng: StdRng::seed_from_u64(config.seed),
        make_env,
    };

    assert!(stepper.step().expect("step succeeds").is_some());
    assert_eq!(
        stepper.episode_steps, 0,
        "zero online quota must not step the training env"
    );
    assert_eq!(stepper.observation, observation);
    assert_eq!(stepper.episodes_this_round, 0);
}

/// A synthetic replay episode for `sample_transitions`: `len` steps, a distinct constant
/// action vector, sequential observations, distinct rewards. `terminated` marks a real
/// termination vs a truncation/step-cap. Mirrors `tdmpc2::tests::ep`, adapted for a flat
/// (non-one-hot) continuous action of `act_dim` values per step.
#[must_use]
fn ep_c(len: usize, terminated: bool, obs_dim: usize, act_dim: usize) -> EpisodeData {
    EpisodeData {
        observations: (0..len * obs_dim).map(|i| i as f32).collect(),
        actions: (0..len * act_dim).map(|i| 100.0 + i as f32).collect(),
        rewards: (0..len).map(|t| -(t as f32) - 1.0).collect(),
        len,
        terminated,
    }
}

/// The continuous TD term uses the same per-head MSE sum as the discrete agent, without a
/// transition mask. Reusing one prediction leaf gives every head the same error and makes the
/// width scaling of both loss and gradient deterministic.
#[must_use]
fn continuous_td_contribution(num_q: usize) -> (f32, f32) {
    let device = backend::device();
    let value_coef = 0.4f32;
    let prediction =
        Tensor::<2>::from_data(TensorData::new(vec![1.25f32], [1, 1]), &device).require_grad();
    let target = Tensor::<2>::from_data(TensorData::new(vec![0.5f32], [1, 1]), &device);
    let total = tdmpc2::sum_td_mse(
        Tensor::<1>::zeros([1], &device),
        (0..num_q).map(|_| prediction.clone()),
        &target,
        None,
    )
    .mul_scalar(value_coef);
    let loss = total
        .clone()
        .into_data()
        .try_to_vec::<f32>()
        .expect("try_to_vec succeeds")[0];
    let gradient = prediction
        .grad(&total.backward())
        .expect("the shared prediction must receive the TD gradient")
        .into_data()
        .try_to_vec::<f32>()
        .expect("try_to_vec succeeds")[0];
    (loss, gradient)
}

#[test]
fn continuous_td_value_coef_is_per_head_and_scales_with_ensemble_width() {
    let (one_loss, one_gradient) = continuous_td_contribution(1);
    let (three_loss, three_gradient) = continuous_td_contribution(3);
    assert!((three_loss - 3.0 * one_loss).abs() < 1e-6);
    assert!((three_gradient - 3.0 * one_gradient).abs() < 1e-6);
    assert!(three_loss.is_finite() && three_gradient.is_finite());
}

// `sample_transitions`'s boundary semantics (module doc above the function): at an episode's
// final stored step the next-obs placeholder is the CURRENT obs (not the unavailable true
// next obs) and is excluded from the consistency term (`cmask = 0`); a TERMINATED boundary
// additionally zeroes the TD bootstrap (`done = 1`) while a TRUNCATED (step-cap) one keeps
// bootstrapping from the placeholder (`done = 0`) — the deliberate approximation the doc
// names. 1-step episodes give a single window start `g = 0`, so every assertion below is
// rng-independent and exact (not an aggregate/sum).
//
// This is the continuous sibling of `tdmpc2::tests::sample_windows_masks_terminal_vs_truncated_boundaries`;
// the resident-ring counterpart properties live in `toolkit/ring_window.rs`'s doc comment.
#[test]
fn sample_transitions_masks_terminal_vs_truncated_boundaries() {
    let (obs_dim, act_dim) = (2, 1);
    let mut rng = StdRng::seed_from_u64(0);

    // 1-step TERMINATED episode.
    let term = vec![ep_c(1, true, obs_dim, act_dim)];
    let t = collection::sample_transitions(&term, 4, obs_dim, act_dim, &mut rng);
    for b in 0..4 {
        assert_eq!(
            t.done[b], 1.0,
            "terminated boundary -> done=1 (TD bootstrap zeroed)"
        );
        assert_eq!(
            t.cmask[b], 0.0,
            "no stored next obs -> excluded from consistency"
        );
        // The next-obs placeholder must be exactly the CURRENT obs (step 0's own row) —
        // assert the bytes, not just the mask.
        let obs_row = &t.obs[b * obs_dim..(b + 1) * obs_dim];
        let next_row = &t.next_obs[b * obs_dim..(b + 1) * obs_dim];
        assert_eq!(
            next_row, obs_row,
            "next-obs placeholder must equal the current obs at the final stored step"
        );
    }

    // 1-step TRUNCATED episode: done MUST be 0 (still bootstraps), placeholder + cmask same.
    let trunc = vec![ep_c(1, false, obs_dim, act_dim)];
    let t = collection::sample_transitions(&trunc, 4, obs_dim, act_dim, &mut rng);
    for b in 0..4 {
        assert_eq!(
            t.done[b], 0.0,
            "truncated boundary -> done=0 (bootstraps, not terminal)"
        );
        assert_eq!(t.cmask[b], 0.0);
        let obs_row = &t.obs[b * obs_dim..(b + 1) * obs_dim];
        let next_row = &t.next_obs[b * obs_dim..(b + 1) * obs_dim];
        assert_eq!(next_row, obs_row);
    }
}

/// A non-boundary transition (a real next obs stored) gets `cmask = 1` and the TRUE next
/// obs, not the current-obs placeholder — the counterpart fixture to the boundary test
/// above, pinned exactly via a 2-step episode where `g = 0` is the only non-final start.
#[test]
fn sample_transitions_real_next_obs_when_not_at_boundary() {
    let (obs_dim, act_dim) = (2, 1);
    let replay = vec![ep_c(2, true, obs_dim, act_dim)];
    // batch=1 with a 2-step episode: `g` is 0 or 1. Sample repeatedly with a fresh, fixed-seed
    // rng each time until g=0 is hit, then assert the exact bytes for that draw (each draw is
    // itself fully deterministic — seeded, not random).
    let mut saw_non_boundary = false;
    for seed in 0..16u64 {
        let mut r = StdRng::seed_from_u64(seed);
        let t = collection::sample_transitions(&replay, 1, obs_dim, act_dim, &mut r);
        let obs0 = t.obs[0];
        if obs0 == 0.0 {
            // g == 0: a real next obs is stored (step 1's obs row = [2.0, 3.0]).
            saw_non_boundary = true;
            assert_eq!(t.cmask[0], 1.0, "a real next obs is stored -> cmask=1");
            assert_eq!(
                &t.next_obs[0..obs_dim],
                &[2.0, 3.0],
                "next_obs must be the TRUE next observation, not a placeholder"
            );
            assert_eq!(
                t.done[0], 0.0,
                "not the episode's last stored step -> done=0"
            );
        }
    }
    assert!(
        saw_non_boundary,
        "expected at least one seed in 0..16 to draw g=0 on a 2-step episode"
    );
}

// The stepper's greedy-eval curve must reproduce `tdmpc2_continuous_run`'s
// `real_returns` elementwise, in order. This is the correctness LOCK for continuous
// TD-MPC2's web step API: if `tdmpc2_continuous_step_trainer`'s setup diverges from
// `tdmpc2_continuous_run`'s (a reordered seed, a different prefill, a different
// eval-env seed) the two curves diverge and this fails. Kept SMALL (few rounds, tiny
// nets/replay/prefill/plan) — the MPPI planner is compute-heavy.
#[test]
fn tdmpc2_continuous_stepper_matches_run() {
    let _guard = crate::test_rng_guard(); // serialise on the global Flex seed RNG
    let device = backend::device();

    let mut rc = RunConfig::default();
    rc.train.algo = "tdmpc2".to_string();
    rc.train.env = "pendulum".to_string();
    rc.run.seed = 5;
    rc.run.steps = 3; // >= 2 rounds
    rc.train.max_episode_steps = 20;
    rc.tdmpc2_continuous.latent = 8;
    rc.tdmpc2_continuous.hidden = 16;
    rc.tdmpc2_continuous.horizon = 2;
    rc.tdmpc2_continuous.batch_size = 8;
    rc.tdmpc2_continuous.plan_samples = 8;
    rc.tdmpc2_continuous.plan_pi_samples = 2;
    rc.tdmpc2_continuous.plan_elites = 4;
    rc.tdmpc2_continuous.plan_iters = 1;
    rc.tdmpc2_continuous.prefill_episodes = 2;
    rc.tdmpc2_continuous.episodes_per_round = 1;
    rc.tdmpc2_continuous.updates_per_round = 2;
    rc.tdmpc2_continuous.eval_every = 1;
    rc.tdmpc2_continuous.eval_episodes = 1;
    let config = td_mpc2_continuous_config::tdmpc2_continuous_config(&rc);
    let make_env = |seed| Pendulum::try_new(seed);

    device.seed(config.seed);
    let (outcome_run, _) = trainer::tdmpc2_continuous_run(&config, &make_env, None, None, 1)
        .expect("tdmpc2_continuous_run succeeds");
    let curve_run = outcome_run.real_returns;

    device.seed(config.seed);
    let mut stepper = trainer::tdmpc2_continuous_step_trainer(&rc)
        .expect("tdmpc2_continuous_step_trainer succeeds");
    while !stepper.finished() {
        stepper.step().expect("step succeeds");
    }
    let curve_step = stepper.mean_returns().to_vec();

    assert!(
        !curve_run.is_empty(),
        "expected a non-empty eval trace (eval_every = 1)"
    );
    assert_eq!(
        curve_run.len(),
        curve_step.len(),
        "TdMpc2ContinuousStepTrainer produced a different number of eval points than \
             tdmpc2_continuous_run ({} vs {})",
        curve_step.len(),
        curve_run.len()
    );
    assert_eq!(
        curve_run, curve_step,
        "TdMpc2ContinuousStepTrainer's greedy-eval curve diverged from \
             tdmpc2_continuous_run's — its setup (seed / prefill / eval seed / RNG) must \
             replicate tdmpc2_continuous_run's exactly"
    );
}

#[test]
fn tdmpc2_continuous_stepper_rejects_non_finite_update_loss_and_clears_measurements() {
    let _guard = crate::test_rng_guard();
    let mut rc = RunConfig::default();
    rc.train.algo = "tdmpc2".to_string();
    rc.train.env = "pendulum".to_string();
    rc.run.seed = 41;
    rc.run.steps = 1;
    rc.train.max_episode_steps = 2;
    rc.tdmpc2_continuous.latent = 8;
    rc.tdmpc2_continuous.hidden = 16;
    rc.tdmpc2_continuous.horizon = 1;
    rc.tdmpc2_continuous.batch_size = 1;
    rc.tdmpc2_continuous.plan_samples = 1;
    rc.tdmpc2_continuous.plan_pi_samples = 0;
    rc.tdmpc2_continuous.plan_elites = 1;
    rc.tdmpc2_continuous.plan_iters = 1;
    rc.tdmpc2_continuous.prefill_episodes = 1;
    rc.tdmpc2_continuous.episodes_per_round = 1;
    rc.tdmpc2_continuous.updates_per_round = 1;
    rc.tdmpc2_continuous.eval_every = 1;
    rc.tdmpc2_continuous.eval_episodes = 1;

    let config = td_mpc2_continuous_config::tdmpc2_continuous_config(&rc);
    let device = backend::device();
    device.seed(config.seed);
    let make_env: Box<dyn Fn(u64) -> crate::Result<ContinuousEnvSelected>> =
        Box::new(|seed| Pendulum::try_new(seed).map(ContinuousEnvSelected::Pendulum));
    let mut rng = StdRng::seed_from_u64(config.seed);
    let mut env = make_env(config.seed).expect("make_env succeeds");
    let (obs_dim, act_dim) = (env.obs_dim(), env.act_dim());
    let (low, high) = (env.action_low(), env.action_high());
    let mut agent = TdMpc2Continuous::new(&config, obs_dim, act_dim, low, high, &device);
    agent
        .prefill(&mut env, &mut rng, config.prefill_episodes)
        .expect("prefill succeeds");
    for episode in &mut agent.replay {
        episode.rewards.fill(f32::NAN);
    }
    let bounds: Vec<_> = agent
        .model
        .action_low()
        .iter()
        .zip(agent.model.action_high().iter())
        .map(|(&lo, &hi)| (lo, hi))
        .collect();
    agent.action_measurements = Some(
        ActionMeasurements::try_new(1, Some(&bounds))
            .expect("ActionMeasurements::try_new succeeds"),
    );
    // Keep the real update path while skipping an unrelated collection step.
    agent.config.episodes_per_round = 0;
    let observation = env.reset().expect("reset succeeds");
    let mut stepper = TdMpc2ContinuousStepTrainer {
        agent,
        env,
        rng,
        observation,
        episode_steps: 0,
        cur_obs: Vec::new(),
        cur_act: Vec::new(),
        cur_rew: Vec::new(),
        cur_len: 0,
        episodes_this_round: 0,
        max_episode_steps: config.max_episode_steps,
        eval_episodes: config.eval_episodes,
        eval_seed: config.seed.wrapping_add(7),
        progress: StepTrainerState::new(config.rounds),
        display_envs: Vec::new(),
        display_obs: Vec::new(),
        display_rng: StdRng::seed_from_u64(config.seed),
        make_env,
    };

    let error = stepper
        .step()
        .expect_err("a NaN replay reward must abort the real optimizer update");
    assert_eq!(
        error.phase(),
        Some(crate::TrainerPhase::UpdateActorValuePlanner)
    );
    assert!(error.to_string().contains("training diverged"));
    assert_eq!(
        stepper.updates(),
        0,
        "failed update must not complete a round"
    );
    assert_eq!(
        stepper.agent.round, 0,
        "failed update must not advance agent state"
    );
    assert!(
        stepper.progress.mean_returns.is_empty(),
        "failed update must not evaluate"
    );
    assert!(
        stepper.agent.action_measurements.is_none(),
        "failed update must release action measurements"
    );
    // Under `gpu` this backend is Wgpu, and the failed update leaves device work queued. Drain
    // it before the test process tears down CubeCL and wgpu (the NVIDIA loader teardown race).
    drop(stepper);
    #[cfg(feature = "gpu")]
    device
        .sync()
        .expect("CubeCL should drain pending GPU work after the failed update");
}

#[test]
fn a_non_finite_policy_loss_is_reported_by_the_update() {
    let _guard = crate::test_rng_guard();
    let mut rc = RunConfig::default();
    rc.train.algo = "tdmpc2".to_string();
    rc.train.env = "pendulum".to_string();
    rc.run.seed = 43;
    rc.train.max_episode_steps = 2;
    rc.tdmpc2_continuous.latent = 8;
    rc.tdmpc2_continuous.hidden = 16;
    rc.tdmpc2_continuous.horizon = 1;
    rc.tdmpc2_continuous.batch_size = 1;
    rc.tdmpc2_continuous.prefill_episodes = 1;

    let config = td_mpc2_continuous_config::tdmpc2_continuous_config(&rc);
    let device = backend::device();
    device.seed(config.seed);
    let mut rng = StdRng::seed_from_u64(config.seed);
    let mut env = Pendulum::try_new(config.seed).expect("Pendulum::try_new succeeds");
    let (low, high) = (env.action_low(), env.action_high());
    let mut agent =
        TdMpc2Continuous::new(&config, env.obs_dim(), env.act_dim(), low, high, &device);
    agent
        .prefill(&mut env, &mut rng, config.prefill_episodes)
        .expect("prefill succeeds");
    assert!(
        agent
            .update(&mut rng)
            .expect("test tensor read succeeds")
            .is_finite(),
        "a sound update is finite"
    );
    // Only the policy objective reads `entropy_coef`; the model loss stays finite.
    agent.config.entropy_coef = f32::NAN;
    assert!(
        !agent
            .update(&mut rng)
            .expect("test tensor read succeeds")
            .is_finite(),
        "a NaN policy loss must reach the divergence guard"
    );
    drop(agent);
    #[cfg(feature = "gpu")]
    device.sync().expect("CubeCL should drain pending GPU work");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "compares measured and plain stepper outputs end to end"
)]
fn action_measurement_browser_stepper_matches_unmeasured_collection_and_update() {
    use rand::RngExt;
    let _guard = crate::test_rng_guard();
    let mut rc = RunConfig::default();
    rc.train.algo = "tdmpc2".to_string();
    rc.train.env = "pendulum".to_string();
    rc.run.seed = 918;
    rc.run.steps = 1;
    rc.train.max_episode_steps = 2;
    rc.tdmpc2_continuous.latent = 8;
    rc.tdmpc2_continuous.hidden = 16;
    rc.tdmpc2_continuous.horizon = 1;
    rc.tdmpc2_continuous.batch_size = 1;
    rc.tdmpc2_continuous.plan_samples = 1;
    rc.tdmpc2_continuous.plan_pi_samples = 0;
    rc.tdmpc2_continuous.plan_elites = 1;
    rc.tdmpc2_continuous.plan_iters = 1;
    rc.tdmpc2_continuous.prefill_episodes = 1;
    rc.tdmpc2_continuous.episodes_per_round = 1;
    rc.tdmpc2_continuous.updates_per_round = 1;
    rc.tdmpc2_continuous.eval_every = 1;
    rc.tdmpc2_continuous.eval_episodes = 1;

    let run = |measure: bool| {
        let config = td_mpc2_continuous_config::tdmpc2_continuous_config(&rc);
        let make_env: Box<dyn Fn(u64) -> crate::Result<ContinuousEnvSelected>> =
            Box::new(|seed| Pendulum::try_new(seed).map(ContinuousEnvSelected::Pendulum));
        let device = backend::device();
        device.seed(config.seed);
        let mut rng = StdRng::seed_from_u64(config.seed);
        let mut env = make_env(config.seed).expect("make_env succeeds");
        let (obs_dim, act_dim) = (env.obs_dim(), env.act_dim());
        let (low, high) = (env.action_low(), env.action_high());
        let mut agent = TdMpc2Continuous::new(&config, obs_dim, act_dim, low, high, &device);
        agent
            .prefill(&mut env, &mut rng, config.prefill_episodes)
            .expect("prefill succeeds");
        if measure {
            let bounds: Vec<_> = agent
                .model
                .action_low()
                .iter()
                .zip(agent.model.action_high().iter())
                .map(|(&lo, &hi)| (lo, hi))
                .collect();
            agent.action_measurements = Some(
                ActionMeasurements::try_new(1, Some(&bounds))
                    .expect("ActionMeasurements::try_new succeeds"),
            );
        }
        let observation = env.reset().expect("reset succeeds");
        let mut stepper = TdMpc2ContinuousStepTrainer {
            agent,
            env,
            rng,
            observation,
            episode_steps: 0,
            cur_obs: Vec::new(),
            cur_act: Vec::new(),
            cur_rew: Vec::new(),
            cur_len: 0,
            episodes_this_round: 0,
            max_episode_steps: config.max_episode_steps,
            eval_episodes: config.eval_episodes,
            eval_seed: config.seed.wrapping_add(7),
            progress: StepTrainerState::new(config.rounds),
            display_envs: Vec::new(),
            display_obs: Vec::new(),
            display_rng: StdRng::seed_from_u64(config.seed),
            make_env,
        };
        let mut updates = Vec::new();
        let mut measurements = Vec::new();
        while !stepper.finished() {
            if let Some(update) = stepper.step().expect("step succeeds") {
                updates.push((update.update_index, update.mean_return, update.loss));
                if let Some(event) = stepper.take_smoothness_event() {
                    measurements.push(event);
                }
            }
        }
        let next_rng = stepper.rng.random::<u64>();
        (
            updates,
            stepper.progress.mean_returns.clone(),
            stepper.agent.replay.clone(),
            next_rng,
            measurements,
        )
    };

    // Finish and drop one trainer before reseeding; Burn initialises some parameters lazily.
    let (measured_updates, measured_returns, measured_replay, measured_rng, event) = run(true);
    let (plain_updates, plain_returns, plain_replay, plain_rng, no_event) = run(false);
    assert_eq!(measured_updates, plain_updates);
    assert_eq!(measured_returns, plain_returns);
    assert_eq!(measured_rng, plain_rng);
    assert_eq!(measured_replay.len(), 2, "prefill and online episodes");
    assert_eq!(measured_replay.len(), plain_replay.len());
    for (actual, baseline) in measured_replay.iter().zip(&plain_replay) {
        assert_eq!(actual.observations, baseline.observations);
        assert_eq!(actual.actions, baseline.actions);
        assert_eq!(actual.rewards, baseline.rewards);
        assert_eq!(actual.len, baseline.len);
        assert_eq!(actual.terminated, baseline.terminated);
    }
    assert!(no_event.is_empty());
    assert_eq!(event.len(), 1);
    let mut aggregate = Aggregate::new(1);
    for interval in &event {
        aggregate.add_event(interval).expect("add_event succeeds");
    }
    let event = aggregate
        .values(MetricEvent::new(1, "train", "action.smoothness"))
        .expect("values succeeds")
        .values()
        .clone();
    // The collector is armed after prefill; only online replay belongs to this interval.
    let actions = measured_replay
        .get(rc.tdmpc2_continuous.prefill_episodes..)
        .expect("online replay follows the prefill episodes");
    assert_eq!(actions.len(), 1, "one online episode was measured");
    let decisions: usize = actions.iter().map(|episode| episode.len).sum();
    assert_eq!(event["decisions"], decisions as f64);
    assert_eq!(event["windows"], 1.0);
    assert_eq!(event["first_differences"], 1.0);
    for dimension in 0..1 {
        let action_dim = actions[0].actions.len() / actions[0].len;
        let diffs: Vec<f64> = actions
            .iter()
            .map(|episode| {
                (f64::from(episode.actions[dimension])
                    - f64::from(episode.actions[action_dim + dimension]))
                .abs()
            })
            .collect();
        let expected_first = diffs.iter().sum::<f64>() / diffs.len() as f64;
        let expected_spectral = diffs.iter().sum::<f64>() / (4 * diffs.len()) as f64;
        assert!((event["dimension.0.mean_abs_first_difference"] - expected_first).abs() < 1e-6);
        assert!((event["dimension.0.spectral_sm"] - expected_spectral).abs() < 1e-6);
    }
}

/// `metrics.jsonl` must carry the greedy real-eval curve, not just its last point (which only
/// survives as `meta.json`'s `final_metric`): the run pays real eval episodes for it, and
/// REINFORCE / PPO / SAC all emit the same `return` key. `eval_every = 2` over 3 rounds
/// evaluates at rounds 0 and 2 only, so this also pins the ALIGNMENT — round 1 must carry `loss`
/// alone rather than a shifted return. Kept SMALL (tiny nets/replay/prefill/plan) — the MPPI
/// planner is heavy.
#[test]
fn run_tdmpc2_continuous_emits_the_eval_return_on_eval_rounds() {
    let _guard = crate::test_rng_guard(); // serialise on the global Flex seed RNG
    let mut rc = RunConfig::default();
    rc.train.algo = "tdmpc2".to_string();
    rc.train.env = "pendulum".to_string();
    rc.run.seed = 5;
    rc.run.steps = 3; // 3 rounds
    rc.train.max_episode_steps = 20;
    rc.tdmpc2_continuous.latent = 8;
    rc.tdmpc2_continuous.hidden = 16;
    rc.tdmpc2_continuous.horizon = 2;
    rc.tdmpc2_continuous.batch_size = 8;
    rc.tdmpc2_continuous.plan_samples = 8;
    rc.tdmpc2_continuous.plan_pi_samples = 2;
    rc.tdmpc2_continuous.plan_elites = 4;
    rc.tdmpc2_continuous.plan_iters = 1;
    rc.tdmpc2_continuous.prefill_episodes = 2;
    rc.tdmpc2_continuous.episodes_per_round = 1;
    rc.tdmpc2_continuous.updates_per_round = 2;
    rc.tdmpc2_continuous.eval_every = 2;
    rc.tdmpc2_continuous.eval_episodes = 1;
    let config = td_mpc2_continuous_config::tdmpc2_continuous_config(&rc);
    let make_env = |seed| Pendulum::try_new(seed);

    let dir = tempfile::tempdir().expect("tempdir");
    let FamilyRun {
        events,
        final_metric,
        ..
    } = trainer::run_tdmpc2_continuous(&config, &make_env, dir.path(), None, 1)
        .expect("run_tdmpc2_continuous succeeds");

    assert_eq!(events.len(), 3, "one event per round");
    for (round, event) in events.iter().enumerate() {
        assert!(
            event.values().contains_key("loss"),
            "round {round} lost its loss"
        );
        let evaluated = round == 0 || round == 2; // `round % 2 == 0 || last round`
        assert_eq!(
            event.values().contains_key("return"),
            evaluated,
            "round {round}: eval-return presence must follow the eval cadence"
        );
    }
    assert_eq!(
        events[2].values()["return"],
        final_metric,
        "the last eval round's return is the run's final_metric"
    );
}

// ---- `tdmpc2_continuous_config` section-mapping guards. ------------------------------------

use crate::{TdMpc2ContinuousSection, validation};

#[test]
fn tdmpc2_continuous_config_maps_the_section() {
    let mut rc = RunConfig::default();
    rc.run.seed = 7;
    rc.run.steps = 9;
    rc.train.gamma = 0.5;
    rc.train.max_episode_steps = 123;
    rc.tdmpc2_continuous = TdMpc2ContinuousSection {
        latent: 16,
        hidden: 32,
        num_q: 3,
        horizon: 4,
        learning_rate: 1e-3,
        policy_lr: 2e-3,
        batch_size: 64,
        grad_clip: 7.5,
        q_ema_tau: 0.9,
        consistency_coef: 2.0,
        reward_coef: 3.0,
        continue_coef: 4.0,
        value_coef: 5.0,
        entropy_coef: 0.02,
        reward_scale: 0.0625,
        continue_pos_weight: 6.0,
        plan_samples: 128,
        plan_pi_samples: 12,
        plan_elites: 16,
        plan_iters: 3,
        plan_temperature: 0.4,
        plan_init_std: 0.6,
        plan_min_std: 0.1,
        explore_std: 0.25,
        prefill_episodes: 7,
        episodes_per_round: 8,
        updates_per_round: 40,
        eval_every: 2,
        eval_episodes: 1,
        replay_capacity_episodes: Some(5),
    };
    let c = td_mpc2_continuous_config::tdmpc2_continuous_config(&rc);
    assert_eq!(c.seed, 7); // from [run]
    assert_eq!(c.rounds, 9); // from run.steps
    assert_eq!(c.gamma, 0.5); // from [train]
    assert_eq!(c.max_episode_steps, 123); // from [train]
    assert_eq!(c.latent, 16);
    assert_eq!(c.hidden, 32);
    assert_eq!(c.num_q, 3);
    assert_eq!(c.horizon, 4);
    assert_eq!(c.learning_rate, 1e-3);
    assert_eq!(c.policy_lr, 2e-3);
    assert_eq!(c.batch_size, 64);
    assert_eq!(c.grad_clip, Some(7.5));
    assert_eq!(c.q_ema_tau, 0.9);
    assert_eq!(c.consistency_coef, 2.0);
    assert_eq!(c.reward_coef, 3.0);
    assert_eq!(c.continue_coef, 4.0);
    assert_eq!(c.value_coef, 5.0);
    assert_eq!(c.entropy_coef, 0.02);
    assert_eq!(c.reward_scale, 0.0625);
    assert_eq!(c.continue_pos_weight, 6.0);
    assert_eq!(c.plan_samples, 128);
    assert_eq!(c.plan_pi_samples, 12);
    assert_eq!(c.plan_elites, 16);
    assert_eq!(c.plan_iters, 3);
    assert_eq!(c.plan_temperature, 0.4);
    assert_eq!(c.plan_init_std, 0.6);
    assert_eq!(c.plan_min_std, 0.1);
    assert_eq!(c.explore_std, 0.25);
    assert_eq!(c.prefill_episodes, 7);
    assert_eq!(c.episodes_per_round, 8);
    assert_eq!(c.updates_per_round, 40);
    assert_eq!(c.eval_every, 2);
    assert_eq!(c.eval_episodes, 1);
    assert_eq!(c.replay_capacity_episodes, Some(5));
}

// Drift guard: an omitted `[tdmpc2_continuous]` section must reproduce
// `TdMpc2ContinuousConfig::default()` (minus the run/[train]-derived fields).
#[test]
fn default_tdmpc2_continuous_section_matches_defaults() {
    let c = td_mpc2_continuous_config::tdmpc2_continuous_config(&RunConfig::default());
    let def = TdMpc2ContinuousConfig::default();
    assert_eq!(c.latent, def.latent);
    assert_eq!(c.hidden, def.hidden);
    assert_eq!(c.num_q, def.num_q);
    assert_eq!(c.horizon, def.horizon);
    assert_eq!(c.learning_rate, def.learning_rate);
    assert_eq!(c.policy_lr, def.policy_lr);
    assert_eq!(c.batch_size, def.batch_size);
    assert_eq!(c.grad_clip, def.grad_clip);
    assert_eq!(c.q_ema_tau, def.q_ema_tau);
    assert_eq!(c.consistency_coef, def.consistency_coef);
    assert_eq!(c.reward_coef, def.reward_coef);
    assert_eq!(c.continue_coef, def.continue_coef);
    assert_eq!(c.value_coef, def.value_coef);
    assert_eq!(c.entropy_coef, def.entropy_coef);
    assert_eq!(c.reward_scale, def.reward_scale);
    assert_eq!(c.continue_pos_weight, def.continue_pos_weight);
    assert_eq!(c.plan_samples, def.plan_samples);
    assert_eq!(c.plan_pi_samples, def.plan_pi_samples);
    assert_eq!(c.plan_elites, def.plan_elites);
    assert_eq!(c.plan_iters, def.plan_iters);
    assert_eq!(c.plan_temperature, def.plan_temperature);
    assert_eq!(c.plan_init_std, def.plan_init_std);
    assert_eq!(c.plan_min_std, def.plan_min_std);
    assert_eq!(c.explore_std, def.explore_std);
    assert_eq!(c.prefill_episodes, def.prefill_episodes);
    assert_eq!(c.episodes_per_round, def.episodes_per_round);
    assert_eq!(c.updates_per_round, def.updates_per_round);
    assert_eq!(c.eval_every, def.eval_every);
    assert_eq!(c.eval_episodes, def.eval_episodes);
    assert_eq!(c.replay_capacity_episodes, def.replay_capacity_episodes);
}

// A config file disables clipping with `grad_clip = 0`: the value survives a TOML round trip,
// maps to `None` and validates, while nonzero values keep the `0.1..=10.0` range.
#[test]
fn zero_tdmpc2_continuous_grad_clip_disables_clipping() {
    let mut rc = RunConfig::default();
    rc.train.algo = "tdmpc2".to_string();
    rc.train.env = "pendulum".to_string();
    rc.tdmpc2_continuous.grad_clip = 0.0;
    let text = rc.to_toml_string().expect("to_toml_string succeeds");
    let reloaded: RunConfig = toml::from_str(&text).expect("from_str succeeds");
    assert_eq!(reloaded.tdmpc2_continuous.grad_clip, 0.0);
    validation::validate_scalar_config(&reloaded).expect("grad_clip = 0 validates");
    let mapped = td_mpc2_continuous_config::tdmpc2_continuous_config(&reloaded);
    assert_eq!(mapped.grad_clip, None);

    rc.tdmpc2_continuous.grad_clip = 0.05;
    let error = validation::validate_scalar_config(&rc).expect_err("0.05 is refused");
    assert!(
        error.to_string().contains("tdmpc2_continuous.grad_clip"),
        "{error}"
    );
}

#[test]
#[cfg(not(feature = "wedge"))]
#[expect(
    clippy::field_reassign_with_default,
    reason = "Test config builders assign selected fields after constructing defaults."
)]
fn tdmpc2_display_factory_failure_returns_the_factory_error() {
    let _guard = crate::test_rng_guard();
    let mut config = TdMpc2ContinuousConfig::default();
    config.latent = 8;
    config.hidden = 16;
    config.num_q = 1;
    config.horizon = 1;
    config.batch_size = 1;
    config.plan_samples = 1;
    config.plan_pi_samples = 0;
    config.plan_elites = 1;
    config.plan_iters = 1;
    config.prefill_episodes = 0;
    config.rounds = 1;
    config.episodes_per_round = 1;
    config.updates_per_round = 1;
    config.eval_every = 1;
    config.eval_episodes = 1;
    config.validate().expect("validate succeeds");

    let device = backend::device();
    device.seed(config.seed);
    let mut env = Pendulum::try_new(0)
        .map(ContinuousEnvSelected::Pendulum)
        .expect("map succeeds");
    let obs_dim = env.obs_dim();
    let act_dim = env.act_dim();
    let low = env.action_low();
    let high = env.action_high();
    let observation = env.reset().expect("reset succeeds");
    let agent = TdMpc2Continuous::new(&config, obs_dim, act_dim, low, high, &device);
    let make_env: Box<dyn Fn(u64) -> crate::Result<ContinuousEnvSelected>> = Box::new(|_| {
        Err(crate::OniroError::Component(
            "synthetic display factory failure".to_string(),
        ))
    });
    let mut stepper = TdMpc2ContinuousStepTrainer {
        agent,
        env,
        rng: StdRng::seed_from_u64(config.seed),
        observation,
        episode_steps: 0,
        cur_obs: Vec::new(),
        cur_act: Vec::new(),
        cur_rew: Vec::new(),
        cur_len: 0,
        episodes_this_round: 0,
        max_episode_steps: config.max_episode_steps,
        eval_episodes: config.eval_episodes,
        eval_seed: config.seed,
        progress: StepTrainerState::new(config.rounds),
        display_envs: Vec::new(),
        display_obs: Vec::new(),
        display_rng: StdRng::seed_from_u64(config.seed),
        make_env,
    };

    let error = stepper
        .display_step(1, 1)
        .expect_err("a display setup failure is an error");
    assert!(
        error
            .to_string()
            .contains("synthetic display factory failure"),
        "display setup failures surface the factory error: {error}"
    );
}
