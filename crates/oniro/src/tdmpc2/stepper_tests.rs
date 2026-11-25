use super::registry;
use super::td_mpc2::TdMpc2;
use super::trainer::TdMpc2StepTrainer;
use crate::algo_env::EnvSelected;
use crate::driver::StepTrainerState;
use crate::toolkit::backend;
use crate::toolkit::env::DiscreteEnv;
use crate::toolkit::smoothness::ActionMeasurements;
use crate::{RunConfig, algo_env};
use rand::rngs::StdRng;

#[test]
fn tdmpc2_stepper_rejects_non_finite_update_loss_and_clears_measurements() {
    use crate::driver::StepTrainer;
    use rand::SeedableRng;
    let _guard = crate::test_rng_guard();
    let mut rc = RunConfig::default();
    rc.train.algo = "tdmpc2".to_string();
    rc.train.env = "cartpole".to_string();
    rc.run.seed = 41;
    rc.run.steps = 1;
    rc.train.max_episode_steps = 2;
    rc.tdmpc2.latent = 8;
    rc.tdmpc2.hidden = 16;
    rc.tdmpc2.horizon = 1;
    rc.tdmpc2.batch_size = 1;
    rc.tdmpc2.prefill_episodes = 1;
    rc.tdmpc2.episodes_per_round = 1;
    rc.tdmpc2.updates_per_round = 1;
    rc.tdmpc2.eval_every = 1;
    rc.tdmpc2.eval_episodes = 1;

    let config = registry::tdmpc2_config(&rc);
    let device = backend::device();
    device.seed(config.seed);
    let make_env: Box<dyn Fn(u64) -> crate::Result<EnvSelected>> =
        Box::new(algo_env::discrete_make_env(&rc).expect("discrete_make_env succeeds"));
    let mut rng = StdRng::seed_from_u64(config.seed);
    let mut env = make_env(config.seed).expect("make_env succeeds");
    let (obs_dim, n_actions) = (env.obs_dim(), env.n_actions());
    let mut agent = TdMpc2::new(&config, obs_dim, n_actions, &device);
    agent
        .prefill(&mut env, &mut rng, config.prefill_episodes)
        .expect("prefill succeeds");
    for episode in &mut agent.replay {
        episode.rewards.fill(f32::NAN);
    }
    agent.action_measurements =
        Some(ActionMeasurements::try_new(1, None).expect("ActionMeasurements::try_new succeeds"));
    // Keep the real update path while skipping an unrelated collection step.
    agent.config.episodes_per_round = 0;
    let observation = env.reset().expect("reset succeeds");
    let eval_env = make_env(config.seed.wrapping_add(7)).expect("make_env succeeds");
    let mut stepper = TdMpc2StepTrainer {
        agent,
        env,
        eval_env,
        rng,
        observation,
        episode_steps: 0,
        max_episode_steps: config.max_episode_steps,
        eval_episodes: config.eval_episodes,
        progress: StepTrainerState::new(config.rounds),
        display_envs: Vec::new(),
        display_obs: Vec::new(),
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
        stepper.agent.losses.is_empty(),
        "failed loss must not be recorded"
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
