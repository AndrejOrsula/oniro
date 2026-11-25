//! Discrete TD-MPC2 **collection**: transition buffering, single-episode advance, and the
//! random-action prefill.
//!
//! This module owns the per-transition buffering seam
//! (`observe_transition` — every collector and the browser stepper funnel through it) and the
//! single-env collection bodies built on it. The parent owns training orchestration and
//! `registry.rs` owns root-config mapping and family dispatch.

use rand::RngExt;
use rand::rngs::StdRng;

use crate::toolkit::env::DiscreteEnv;
use crate::toolkit::replay::EpisodeData;

use super::TdMpc2;
use crate::toolkit::{distributions, replay, transitions};
use std::mem;

impl TdMpc2 {
    /// Buffer one transition (the pre-step `observation`, the action taken from it, its
    /// reward, and whether the episode ends here); on episode end, flush the buffered
    /// steps into `replay` as one [`EpisodeData`] and count the episode toward
    /// `episodes_this_round`. Draws no RNG.
    pub(super) fn observe_transition(
        &mut self,
        observation: &[f32],
        action: usize,
        reward: f32,
        terminated: bool,
        done: bool,
    ) {
        self.cur_obs.extend_from_slice(observation);
        let mut onehot = vec![0.0f32; self.n_actions];
        onehot[action] = 1.0;
        self.cur_act.extend_from_slice(&onehot);
        self.cur_rew.push(reward);
        self.cur_len += 1;
        if done {
            replay::push_replay_capped(
                &mut self.replay,
                EpisodeData {
                    observations: mem::take(&mut self.cur_obs),
                    actions: mem::take(&mut self.cur_act),
                    rewards: mem::take(&mut self.cur_rew),
                    len: self.cur_len,
                    terminated,
                },
                self.config.replay_capacity_episodes,
            );
            self.cur_len = 0;
            self.episodes_this_round += 1;
        }
    }

    /// Advance ONE ε-greedy collection step from `*obs`: explore-act → step env → buffer the
    /// transition ([`Self::observe_transition`] flushes the episode + counts it on done) → advance
    /// `*obs` / `*episode_steps`. Returns whether the episode ended this step. The per-step body
    /// shared by [`Self::collect_one_episode`] (which ENDS the episode when this returns `true`) and
    /// `TdMpc2StepTrainer::step` (which RESETS the persistent env when it returns `true`) — the same
    /// act → step → observe sequence and RNG draw order either way. On a non-terminal step `*obs`
    /// becomes the next observation; on a terminal step it is left unchanged, for the caller to reset
    /// or drop.
    pub(super) fn advance_one<E: DiscreteEnv>(
        &mut self,
        env: &mut E,
        obs: &mut Vec<f32>,
        episode_steps: &mut usize,
        rng: &mut StdRng,
        max_episode_steps: usize,
    ) -> crate::Result<bool> {
        let action = self.explore_action(obs.as_slice(), rng)?;
        let step = match env.step(action) {
            Ok(step) => step,
            Err(error) => {
                self.action_measurements = None;
                return Err(error);
            }
        };
        transitions::count(1);
        *episode_steps += 1;
        let capped = *episode_steps >= max_episode_steps;
        let truncated = step.truncated || capped;
        let done = step.terminated || truncated;
        if let Some(measurements) = self.action_measurements.as_mut()
            && let Err(error) = measurements.record(0, &[action as f32], done)
        {
            self.action_measurements = None;
            return Err(error);
        }
        self.observe_transition(obs.as_slice(), action, step.reward, step.terminated, done);
        if !done {
            *obs = step.observation;
        }
        Ok(done)
    }

    /// One complete episode of ε-greedy collection on a persistent `env` (reset at the start of this
    /// call), driving [`Self::advance_one`] until the episode ends.
    pub(super) fn collect_one_episode<E: DiscreteEnv>(
        &mut self,
        env: &mut E,
        rng: &mut StdRng,
        max_episode_steps: usize,
    ) -> crate::Result<()> {
        let result = (|| {
            if let Some(measurements) = self.action_measurements.as_mut() {
                measurements.flush_lane(0)?;
            }
            let mut obs = env.reset()?;
            let mut episode_steps = 0usize;
            while !self.advance_one(env, &mut obs, &mut episode_steps, rng, max_episode_steps)? {}
            if let Some(measurements) = self.action_measurements.as_mut() {
                measurements.flush_lane(0)?;
            }
            Ok(())
        })();
        if result.is_err() {
            self.action_measurements = None;
        }
        result
    }

    /// Seed the replay buffer with random-action episodes (off-policy prefill). Uses
    /// the SAME env + rng the driver will then use, so the env's internal RNG and the
    /// explicit `StdRng` stay continuous across prefill and the online loop.
    pub(super) fn prefill<E: DiscreteEnv>(
        &mut self,
        env: &mut E,
        rng: &mut StdRng,
        episodes: usize,
    ) -> crate::Result<()> {
        let result = (|| {
            for _ in 0..episodes {
                if let Some(measurements) = self.action_measurements.as_mut() {
                    measurements.flush_lane(0)?;
                }
                let mut obs = env.reset()?;
                let mut observations = Vec::new();
                let mut actions = Vec::new();
                let mut rewards = Vec::new();
                let mut len = 0;
                let mut terminated = false;
                for step_index in 0..self.config.max_episode_steps {
                    let action = rng.random_range(0..self.n_actions);
                    observations.extend_from_slice(&obs);
                    let mut onehot = vec![0.0f32; self.n_actions];
                    onehot[action] = 1.0;
                    actions.extend_from_slice(&onehot);
                    let step = env.step(action)?;
                    transitions::count(1);
                    let capped = step_index + 1 >= self.config.max_episode_steps;
                    let boundary = step.terminated || step.truncated || capped;
                    if let Some(measurements) = self.action_measurements.as_mut() {
                        measurements.record(0, &[action as f32], boundary)?;
                    }
                    rewards.push(step.reward);
                    len += 1;
                    obs = step.observation;
                    if step.terminated || step.truncated {
                        terminated = step.terminated;
                        break;
                    }
                }
                replay::push_replay_capped(
                    &mut self.replay,
                    EpisodeData {
                        observations,
                        actions,
                        rewards,
                        len,
                        terminated,
                    },
                    self.config.replay_capacity_episodes,
                );
                if let Some(measurements) = self.action_measurements.as_mut() {
                    measurements.flush_lane(0)?;
                }
            }
            if let Some(measurements) = self.action_measurements.as_mut() {
                measurements.flush_lane(0)?;
            }
            Ok(())
        })();
        if result.is_err() {
            self.action_measurements = None;
        }
        result
    }
}

pub(super) struct WindowHost {
    pub(super) obs0: Vec<f32>,          // [batch * obs_dim]
    pub(super) act: Vec<Vec<f32>>,      // [L][batch * n_actions]
    pub(super) aidx: Vec<Vec<i32>>,     // [L][batch]
    pub(super) reward: Vec<Vec<f32>>,   // [L][batch]
    pub(super) done: Vec<Vec<f32>>,     // [L][batch]
    pub(super) next_obs: Vec<Vec<f32>>, // [L][batch * obs_dim]
    pub(super) cmask: Vec<Vec<f32>>,    // [L][batch]
    pub(super) valid: Vec<Vec<f32>>,    // [L][batch]
}

/// Sample a batch of length-`horizon` consecutive windows from replay. A window
/// starts at a random step of a random episode and runs forward; steps past the
/// episode end (or past a terminal/truncation boundary) are PADDED with `valid=0`
/// so the rolled-out loss can mask them. `horizon == 1` reduces to single-transition
/// sampling.
pub(super) fn sample_windows(
    replay: &[EpisodeData],
    batch: usize,
    horizon: usize,
    obs_dim: usize,
    n_actions: usize,
    length_weighted: bool,
    rng: &mut StdRng,
) -> WindowHost {
    let mut w = WindowHost {
        obs0: vec![0.0; batch * obs_dim],
        act: vec![vec![0.0; batch * n_actions]; horizon],
        aidx: vec![vec![0; batch]; horizon],
        reward: vec![vec![0.0; batch]; horizon],
        done: vec![vec![0.0; batch]; horizon],
        next_obs: vec![vec![0.0; batch * obs_dim]; horizon],
        cmask: vec![vec![0.0; batch]; horizon],
        valid: vec![vec![0.0; batch]; horizon],
    };
    // Total transition count, for length-weighted episode picking (hoisted: it is
    // invariant across the batch).
    let total: usize = if length_weighted {
        replay.iter().map(|e| e.len).sum()
    } else {
        0
    };
    for b in 0..batch {
        let ep = if length_weighted {
            // Pick a transition uniformly at random, then the episode that contains it —
            // so P(episode) ∝ its length (long swing-up episodes keep their weight).
            let mut pick = rng.random_range(0..total.max(1));
            let mut chosen = &replay[0];
            for e in replay {
                if pick < e.len {
                    chosen = e;
                    break;
                }
                pick -= e.len;
            }
            chosen
        } else {
            &replay[rng.random_range(0..replay.len())]
        };
        let g0 = rng.random_range(0..ep.len);
        w.obs0[b * obs_dim..(b + 1) * obs_dim]
            .copy_from_slice(&ep.observations[g0 * obs_dim..(g0 + 1) * obs_dim]);
        let mut alive = true;
        for t in 0..horizon {
            let g = g0 + t;
            if !alive || g >= ep.len {
                continue; // padding: valid stays 0 (loss masked); aidx 0 keeps gather safe
            }
            w.valid[t][b] = 1.0;
            let a = distributions::argmax(&ep.actions[g * n_actions..(g + 1) * n_actions]);
            w.act[t][b * n_actions + a] = 1.0;
            w.aidx[t][b] = i32::try_from(a).expect("sampled action fits backend Int");
            w.reward[t][b] = ep.rewards[g];
            let terminal = g + 1 == ep.len && ep.terminated;
            w.done[t][b] = if terminal { 1.0 } else { 0.0 };
            if g + 1 < ep.len {
                w.next_obs[t][b * obs_dim..(b + 1) * obs_dim]
                    .copy_from_slice(&ep.observations[(g + 1) * obs_dim..(g + 2) * obs_dim]);
                w.cmask[t][b] = 1.0;
            } else {
                // Episode end with no stored next obs. Placeholder (current obs),
                // excluded from the consistency term (cmask=0). A TERMINATED boundary
                // also zeroes the TD bootstrap (done=1). A TRUNCATED (step-cap) boundary
                // keeps done=0 and still bootstraps — from `enc(current obs)` rather than
                // the unavailable true next obs: a small, deliberate approximation
                // (CartPole's adjacent-state values are near-equal; zeroing would wrongly
                // penalise reaching the cap). Storing the true final obs would remove it.
                w.next_obs[t][b * obs_dim..(b + 1) * obs_dim]
                    .copy_from_slice(&ep.observations[g * obs_dim..(g + 1) * obs_dim]);
                alive = false; // window stops after the episode's last stored step
            }
        }
    }
    w
}

#[cfg(test)]
mod tests {
    use super::super::trainer::TdMpc2StepTrainer;
    use super::super::{TdMpc2, TdMpc2Config};
    use crate::algo_env::EnvSelected;
    use crate::driver::StepTrainerState;
    use crate::toolkit::backend;
    use crate::toolkit::env::{CartPole, DiscreteEnv};
    use crate::toolkit::replay::EpisodeData;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    /// `Some(0)` is refused up front (it would evict every episode before the first
    /// update), and a capped configuration is priced by its WINDOW — the same episode total that is
    /// refused uncapped is admitted once a cap bounds what is resident.
    #[test]
    fn the_cap_is_validated_and_prices_the_budget_by_window() {
        let zero = TdMpc2Config {
            replay_capacity_episodes: Some(0),
            ..TdMpc2Config::default()
        };
        let error = zero.validate().expect_err("a zero cap must be refused");
        assert!(error.to_string().contains("replay_capacity_episodes"));

        // A pixel-scale run whose UNCAPPED total blows the byte budget…
        let runaway = TdMpc2Config {
            rounds: 1_000_000,
            episodes_per_round: 8,
            max_episode_steps: 1_000,
            ..TdMpc2Config::default()
        };
        runaway
            .validate_replay_budget(84 * 84, 4, 1)
            .expect_err("the uncapped runaway must be refused");
        // …is admitted with a cap, because only the window is ever resident.
        let capped = TdMpc2Config {
            replay_capacity_episodes: Some(64),
            ..runaway
        };
        capped
            .validate_replay_budget(84 * 84, 4, 1)
            .expect("the capped window must be admitted");
    }

    #[test]
    fn review_cpu_tdmpc2_vector_replay_budget_includes_final_sweep_and_cap() {
        // One prefill episode plus one requested episode fits. With four lanes, however, the
        // collector retains the whole final sweep: one prefill + (one requested + three tail).
        let config = TdMpc2Config {
            rounds: 1,
            episodes_per_round: 1,
            prefill_episodes: 1,
            max_episode_steps: 10_000,
            replay_capacity_episodes: None,
            ..TdMpc2Config::default()
        };
        assert!(
            config.validate_replay_budget(44_000, 2, 4).is_err(),
            "the admitted byte estimate must include three completed tail episodes from the last four-lane sweep"
        );

        let capped = TdMpc2Config {
            replay_capacity_episodes: Some(2),
            ..config
        };
        capped
            .validate_replay_budget(44_000, 2, 4)
            .expect("the replay cap bounds retained replay despite sweep overshoot");
    }

    #[test]
    fn a_resumed_replay_replaces_the_prefill_in_the_budget() {
        let config = TdMpc2Config {
            rounds: 1,
            episodes_per_round: 1,
            prefill_episodes: 1,
            max_episode_steps: 10_000,
            replay_capacity_episodes: None,
            ..TdMpc2Config::default()
        };
        config
            .validate_replay_budget(44_000, 2, 1)
            .expect("one prefill episode plus one online episode fits");
        assert!(
            config.validate_replay_budget_from(44_000, 2, 1, 4).is_err(),
            "four loaded episodes plus one online episode must be priced, not the one-episode prefill"
        );
        TdMpc2Config {
            replay_capacity_episodes: Some(2),
            ..config
        }
        .validate_replay_budget_from(44_000, 2, 1, 2)
        .expect("the cap still bounds a resumed replay");
    }

    #[test]
    fn review_cpu_tdmpc2_zero_online_episodes_do_not_step_browser_env() {
        use crate::driver::StepTrainer;
        let _guard = crate::test_rng_guard();
        let config = TdMpc2Config {
            episodes_per_round: 0,
            updates_per_round: 1,
            prefill_episodes: 1,
            horizon: 1,
            latent: 8,
            hidden: 16,
            batch_size: 1,
            eval_episodes: 1,
            max_episode_steps: 2,
            ..TdMpc2Config::default()
        };
        config.validate().expect("validate succeeds");
        let device = backend::device();
        device.seed(config.seed);
        let mut env = CartPole::try_new(config.seed).expect("CartPole::try_new succeeds");
        let eval_env =
            CartPole::try_new(config.seed.wrapping_add(7)).expect("CartPole::try_new succeeds");
        let observation = env.reset().expect("reset succeeds");
        let (obs_dim, n_actions) = (env.obs_dim(), env.n_actions());
        config
            .validate_env_shapes(obs_dim, n_actions)
            .expect("validate_env_shapes succeeds");
        let mut agent = TdMpc2::new(&config, obs_dim, n_actions, &device);
        agent.replay.push(EpisodeData {
            observations: vec![0.0; 2 * obs_dim],
            actions: vec![1.0, 0.0, 0.0, 1.0],
            rewards: vec![1.0, 1.0],
            len: 2,
            terminated: false,
        });
        let make_env: Box<dyn Fn(u64) -> crate::Result<EnvSelected>> =
            Box::new(|seed| CartPole::try_new(seed).map(EnvSelected::CartPole));
        let mut stepper = TdMpc2StepTrainer {
            agent,
            env: EnvSelected::CartPole(env),
            eval_env: EnvSelected::CartPole(eval_env),
            rng: StdRng::seed_from_u64(config.seed),
            observation: observation.clone(),
            episode_steps: 0,
            max_episode_steps: config.max_episode_steps,
            eval_episodes: config.eval_episodes,
            progress: StepTrainerState::new(1),
            display_envs: Vec::new(),
            display_obs: Vec::new(),
            make_env,
        };

        assert!(stepper.step().expect("step succeeds").is_some());
        assert_eq!(
            stepper.episode_steps, 0,
            "zero online quota must not step the training env"
        );
        assert_eq!(stepper.observation, observation);
    }
}

#[cfg(test)]
mod action_measurement_tests {
    use super::super::{TdMpc2, TdMpc2Config};
    use crate::round_loop::{LaneSet, RoundUpdate};
    use crate::space::Discrete;
    use crate::toolkit::backend;
    use crate::toolkit::env::{DiscreteEnv, EnvStep};
    use crate::toolkit::lanes::Lanes;
    use crate::toolkit::smoothness::ActionMeasurements;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    #[test]
    fn action_measurement_uses_executed_discrete_labels_at_collector_cap() {
        struct LoggedEnv(Vec<usize>);
        impl DiscreteEnv for LoggedEnv {
            fn obs_dim(&self) -> usize {
                1
            }
            fn n_actions(&self) -> usize {
                2
            }
            fn reset(&mut self) -> crate::Result<Vec<f32>> {
                Ok(vec![0.0])
            }
            fn step(&mut self, action: usize) -> crate::Result<EnvStep> {
                self.0.push(action);
                Ok(EnvStep {
                    observation: vec![0.0],
                    reward: 1.0,
                    terminated: false,
                    truncated: false,
                })
            }
        }

        let _guard = crate::test_rng_guard();
        let device = backend::device();
        let config = TdMpc2Config {
            latent: 8,
            hidden: 16,
            horizon: 1,
            explore_start: 1.0,
            explore_end: 1.0,
            ..TdMpc2Config::default()
        };
        let mut agent = TdMpc2::new(&config, 1, 2, &device);
        agent.action_measurements = Some(
            ActionMeasurements::try_new(1, None).expect("ActionMeasurements::try_new succeeds"),
        );
        let mut env = LoggedEnv(Vec::new());
        let mut obs = vec![0.0];
        let mut steps = 0;
        let mut rng = StdRng::seed_from_u64(41);
        assert!(
            !agent
                .advance_one(&mut env, &mut obs, &mut steps, &mut rng, 2)
                .expect("advance_one succeeds")
        );
        assert!(
            agent
                .advance_one(&mut env, &mut obs, &mut steps, &mut rng, 2)
                .expect("advance_one succeeds")
        );

        let labels: Vec<f64> = env.0.iter().map(|&action| action as f64).collect();
        let difference = (labels[1] - labels[0]).abs();
        let event = agent
            .action_measurements
            .take()
            .expect("the value is present")
            .finish(0)
            .expect("finish succeeds");
        let values = event.values();
        assert_eq!(values["decisions"], 2.0);
        assert_eq!(values["spectral_decisions"], 2.0);
        assert_eq!(values["first_differences"], 1.0);
        assert_eq!(values["third_differences"], 0.0);
        assert_eq!(values["mean_abs_first_difference"], difference);
        assert_eq!(values["spectral_sm"], difference / 4.0);
        assert!(!values.contains_key("saturation_fraction"));
    }

    #[test]
    fn action_measurement_scalar_termination_truncation_and_explicit_reset_are_separate_windows() {
        struct BoundaryEnv {
            terminated: bool,
            truncated: bool,
            resets: usize,
            actions: Vec<usize>,
        }
        impl DiscreteEnv for BoundaryEnv {
            fn obs_dim(&self) -> usize {
                1
            }
            fn n_actions(&self) -> usize {
                2
            }
            fn reset(&mut self) -> crate::Result<Vec<f32>> {
                self.resets += 1;
                Ok(vec![0.0])
            }
            fn step(&mut self, action: usize) -> crate::Result<EnvStep> {
                self.actions.push(action);
                Ok(EnvStep {
                    observation: vec![0.0],
                    reward: 1.0,
                    terminated: self.terminated,
                    truncated: self.truncated,
                })
            }
        }
        let _guard = crate::test_rng_guard();
        for (terminated, truncated) in [(true, false), (false, true)] {
            let device = backend::device();
            let config = TdMpc2Config {
                latent: 8,
                hidden: 16,
                horizon: 1,
                max_episode_steps: 3,
                explore_start: 1.0,
                explore_end: 1.0,
                ..TdMpc2Config::default()
            };
            let mut agent = TdMpc2::new(&config, 1, 2, &device);
            let mut measurements =
                ActionMeasurements::try_new(1, None).expect("ActionMeasurements::try_new succeeds");
            measurements
                .record(0, &[0.0], false)
                .expect("record succeeds"); // partial history abandoned by reset
            agent.action_measurements = Some(measurements);
            let mut env = BoundaryEnv {
                terminated,
                truncated,
                resets: 0,
                actions: Vec::new(),
            };
            let mut rng = StdRng::seed_from_u64(127);
            agent
                .collect_one_episode(&mut env, &mut rng, 3)
                .expect("collect_one_episode succeeds");
            assert_eq!(env.resets, 1);
            assert_eq!(env.actions.len(), 1);
            assert_eq!(agent.replay.len(), 1);
            assert_eq!(agent.replay[0].terminated, terminated);
            let event = agent
                .action_measurements
                .take()
                .expect("the value is present")
                .finish(0)
                .expect("finish succeeds");
            assert_eq!(event.values()["decisions"], 2.0);
            assert_eq!(
                event.values()["windows"],
                2.0,
                "reset and boundary split windows"
            );
            assert_eq!(event.values()["first_differences"], 0.0);
            assert_eq!(event.values()["spectral_decisions"], 0.0);
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "compares prefill measurements with replay and rng"
    )]
    fn action_measurement_covers_random_prefill_boundaries_without_changing_replay_or_rng() {
        use std::cell::RefCell;
        use std::rc::Rc;

        struct PrefillEnv {
            episode: usize,
            step: usize,
            actions: Rc<RefCell<Vec<usize>>>,
        }
        impl DiscreteEnv for PrefillEnv {
            fn obs_dim(&self) -> usize {
                1
            }
            fn n_actions(&self) -> usize {
                2
            }
            fn reset(&mut self) -> crate::Result<Vec<f32>> {
                self.episode += 1;
                self.step = 0;
                Ok(vec![0.0])
            }
            fn step(&mut self, action: usize) -> crate::Result<EnvStep> {
                self.actions.borrow_mut().push(action);
                self.step += 1;
                Ok(EnvStep {
                    observation: vec![0.0],
                    reward: 1.0,
                    terminated: self.episode == 1 && self.step == 2,
                    truncated: self.episode == 2 && self.step == 2,
                })
            }
        }

        let _guard = crate::test_rng_guard();
        let device = backend::device();
        let config = TdMpc2Config {
            latent: 8,
            hidden: 16,
            horizon: 1,
            max_episode_steps: 2,
            ..TdMpc2Config::default()
        };
        // Burn initializes some TD-MPC2 parameters lazily, so run each full seeded pipeline
        // serially (construction, prefill, and update) rather than comparing two live models.
        let run = |enabled: bool| {
            device.seed(config.seed);
            let mut agent = TdMpc2::new(&config, 1, 2, &device);
            if enabled {
                agent.action_measurements = Some(
                    ActionMeasurements::try_new(1, None)
                        .expect("ActionMeasurements::try_new succeeds"),
                );
            }
            let actions = Rc::new(RefCell::new(Vec::new()));
            let mut env = PrefillEnv {
                episode: 0,
                step: 0,
                actions: actions.clone(),
            };
            let mut rng = StdRng::seed_from_u64(97);
            agent
                .prefill(&mut env, &mut rng, 3)
                .expect("prefill succeeds");
            let loss = agent.update(&mut rng).expect("test tensor read succeeds");
            let next_rng = rng.random::<u64>();
            let event = agent.action_measurements.take().map(|measurements| {
                measurements
                    .finish(0)
                    .expect("finish succeeds")
                    .values()
                    .clone()
            });
            let action_log = actions.borrow().clone();
            (action_log, agent.replay, event, loss, next_rng)
        };
        let (measured_actions, measured_replay, event, measured_loss, measured_next_rng) =
            run(true);
        let (plain_actions, plain_replay, no_event, plain_loss, plain_next_rng) = run(false);

        assert_eq!(measured_actions, plain_actions);
        assert!(no_event.is_none());
        assert_eq!(measured_next_rng, plain_next_rng);
        assert_eq!(measured_replay.len(), 3);
        assert_eq!(plain_replay.len(), 3);
        assert!(measured_replay[0].terminated);
        assert!(
            !measured_replay[1].terminated,
            "truncation stays nonterminal in replay"
        );
        assert!(
            !measured_replay[2].terminated,
            "collector cap stays nonterminal in replay"
        );
        for (left, right) in measured_replay.iter().zip(&plain_replay) {
            assert_eq!(left.observations, right.observations);
            assert_eq!(left.actions, right.actions);
            assert_eq!(left.rewards, right.rewards);
            assert_eq!(left.len, right.len);
            assert_eq!(left.terminated, right.terminated);
        }
        assert_eq!(measured_loss, plain_loss);
        let event = event.expect("event is present");
        let expected_difference = measured_actions
            .chunks_exact(2)
            .map(|episode| episode[1].abs_diff(episode[0]) as f64)
            .sum::<f64>()
            / 3.0;
        assert_eq!(event["decisions"], 6.0);
        assert_eq!(event["windows"], 3.0);
        assert_eq!(event["first_differences"], 3.0);
        assert_eq!(event["mean_abs_first_difference"], expected_difference);
        assert_eq!(event["spectral_sm"], expected_difference / 4.0);
        assert_eq!(event["third_differences"], 0.0);
        assert!(!event.contains_key("saturation_fraction"));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "checks measured vector sweeps across caps and failures"
    )]
    fn action_measurement_vector_sweep_counts_overshoot_and_discarded_tails() {
        use std::cell::RefCell;
        use std::rc::Rc;

        struct VectorEnv {
            id: usize,
            step: usize,
            boundary: Boundary,
            actions: Rc<RefCell<Vec<(usize, usize)>>>,
        }
        #[derive(Clone, Copy)]
        enum Boundary {
            Terminate,
            Truncate,
            Never,
        }
        impl DiscreteEnv for VectorEnv {
            fn obs_dim(&self) -> usize {
                1
            }
            fn n_actions(&self) -> usize {
                2
            }
            fn reset(&mut self) -> crate::Result<Vec<f32>> {
                self.step = 0;
                Ok(vec![self.id as f32])
            }
            fn step(&mut self, action: usize) -> crate::Result<EnvStep> {
                self.actions.borrow_mut().push((self.id, action));
                self.step += 1;
                Ok(EnvStep {
                    observation: vec![self.id as f32],
                    reward: 1.0,
                    terminated: matches!(self.boundary, Boundary::Terminate) && self.step >= 2,
                    truncated: matches!(self.boundary, Boundary::Truncate) && self.step >= 2,
                })
            }
        }
        let _guard = crate::test_rng_guard();
        let device = backend::device();
        let config = TdMpc2Config {
            latent: 8,
            hidden: 16,
            horizon: 1,
            max_episode_steps: 4,
            batch_size: 2,
            explore_start: 1.0,
            explore_end: 1.0,
            ..TdMpc2Config::default()
        };
        let run = |enabled: bool| {
            // Keep each complete backend-seeded collection/update run serial because TD-MPC2
            // parameters initialize lazily on the first planner and learner forwards.
            device.seed(config.seed);
            let mut agent = TdMpc2::new(&config, 1, 2, &device);
            if enabled {
                agent.action_measurements = Some(
                    ActionMeasurements::try_new(3, None)
                        .expect("ActionMeasurements::try_new succeeds"),
                );
            }
            let actions = Rc::new(RefCell::new(Vec::new()));
            let envs = vec![
                VectorEnv {
                    id: 0,
                    step: 0,
                    boundary: Boundary::Terminate,
                    actions: actions.clone(),
                },
                VectorEnv {
                    id: 1,
                    step: 0,
                    boundary: Boundary::Truncate,
                    actions: actions.clone(),
                },
                VectorEnv {
                    id: 2,
                    step: 0,
                    boundary: Boundary::Never,
                    actions: actions.clone(),
                },
            ];
            let mut lanes = Lanes::<Discrete>::native(envs, None).expect("native succeeds");
            let rebuild = |_seed: u64| -> crate::Result<Lanes<Discrete>> { unreachable!() };
            let mut lane_set = LaneSet {
                lanes: &mut lanes,
                rebuild: &rebuild,
            };
            let mut rng = StdRng::seed_from_u64(101);
            agent
                .collect_round_vectorized(&mut lane_set, 1, &mut rng)
                .expect("collect_round_vectorized succeeds");
            let first_sweep_actions = actions.borrow().len();
            let first_sweep_replay_episodes = agent.replay.len();
            agent
                .collect_round_vectorized(&mut lane_set, 5, &mut rng)
                .expect("collect_round_vectorized succeeds");
            let executed = actions.borrow().clone();
            let replay = agent.replay.clone();
            let event = agent.action_measurements.take().map(|measurements| {
                measurements
                    .finish(0)
                    .expect("finish succeeds")
                    .values()
                    .clone()
            });
            let loss = agent.update(&mut rng).expect("test tensor read succeeds");
            let next_rng = rng.random::<u64>();
            (
                executed,
                first_sweep_actions,
                first_sweep_replay_episodes,
                replay,
                event,
                loss,
                next_rng,
            )
        };
        let measured = run(true);
        let plain = run(false);
        assert_eq!(
            measured.0.len(),
            18,
            "both calls execute every lane in each sweep"
        );
        assert_eq!(measured.1, 6, "budget-one executes two full sweeps");
        assert_eq!(
            measured.2, 2,
            "the two same-sweep completions overshoot budget one"
        );
        assert_eq!(
            measured.0, plain.0,
            "measurement preserves executed actions and lane order"
        );
        assert!(plain.4.is_none());
        assert_eq!(measured.5, plain.5, "learner update loss is unchanged");
        assert_eq!(measured.6, plain.6, "next RNG draw is unchanged");
        assert_eq!(measured.3.len(), 7);
        assert_eq!(plain.3.len(), 7);
        for (left, right) in measured.3.iter().zip(&plain.3) {
            assert_eq!(left.observations, right.observations);
            assert_eq!(left.actions, right.actions);
            assert_eq!(left.rewards, right.rewards);
            assert_eq!(left.len, right.len);
            assert_eq!(left.terminated, right.terminated);
        }
        assert_eq!(
            measured.3.iter().map(|episode| episode.len).sum::<usize>(),
            16
        );
        assert!(measured.3[0].terminated);
        assert!(
            !measured.3[1].terminated,
            "environment truncation remains nonterminal in replay"
        );
        assert!(
            !measured.3[6].terminated,
            "collector cap remains nonterminal in replay"
        );

        // Rebuild bounded windows independently from the external env's received-action log.
        let mut lane_actions = [Vec::new(), Vec::new(), Vec::new()];
        for (lane, action) in &measured.0 {
            lane_actions[*lane].push(*action as f64);
        }
        let mut windows: Vec<&[f64]> = Vec::new();
        for lane in [&lane_actions[0], &lane_actions[1]] {
            windows.push(&lane[0..2]);
            windows.push(&lane[2..4]);
            windows.push(&lane[4..6]);
        }
        windows.push(&lane_actions[2][0..2]);
        windows.push(&lane_actions[2][2..6]);
        let first_sum = windows
            .iter()
            .map(|window| {
                window
                    .windows(2)
                    .map(|pair| (pair[1] - pair[0]).abs())
                    .sum::<f64>()
            })
            .sum::<f64>();
        let spectral = |window: &[f64]| match window.len() {
            2 => (window[1] - window[0]).abs() / 4.0,
            4 => {
                let x1 = ((window[0] - window[2]).powi(2) + (window[3] - window[1]).powi(2)).sqrt();
                let x2 = (window[0] - window[1] + window[2] - window[3]).abs();
                (x1 + x2) / 12.0
            }
            _ => unreachable!(),
        };
        let spectral_weighted = windows
            .iter()
            .map(|window| spectral(window) * window.len() as f64)
            .sum::<f64>()
            / 18.0;
        let third = (lane_actions[2][5] - 3.0 * lane_actions[2][4] + 3.0 * lane_actions[2][3]
            - lane_actions[2][2])
            .abs();
        let event = measured.4.expect("4 is present");
        assert_eq!(event["decisions"], 18.0);
        assert_eq!(
            event["dimensions"], 1.0,
            "executed labels are scalar, not one-hot rows"
        );
        assert_eq!(event["windows"], 8.0);
        assert_eq!(event["spectral_decisions"], 18.0);
        assert_eq!(event["first_differences"], 10.0);
        assert_eq!(event["third_differences"], 1.0);
        assert_eq!(event["mean_abs_first_difference"], first_sum / 10.0);
        assert!((event["spectral_sm"] - spectral_weighted).abs() < 1e-12);
        assert_eq!(event["mean_abs_third_difference"], third);
        assert_eq!(event["saturation_decisions"], 0.0);
        assert!(!event.contains_key("saturation_fraction"));
    }

    #[test]
    fn action_measurement_vector_refuses_small_lane_capacity_before_reset() {
        use std::cell::Cell;
        use std::rc::Rc;
        struct CountEnv(Rc<Cell<usize>>);
        impl DiscreteEnv for CountEnv {
            fn obs_dim(&self) -> usize {
                1
            }
            fn n_actions(&self) -> usize {
                2
            }
            fn reset(&mut self) -> crate::Result<Vec<f32>> {
                self.0.set(self.0.get() + 1);
                Ok(vec![0.0])
            }
            fn step(&mut self, _: usize) -> crate::Result<EnvStep> {
                panic!("undersized measurement must be refused before stepping")
            }
        }
        let _guard = crate::test_rng_guard();
        let device = backend::device();
        let config = TdMpc2Config {
            latent: 8,
            hidden: 16,
            horizon: 1,
            ..TdMpc2Config::default()
        };
        let mut agent = TdMpc2::new(&config, 1, 2, &device);
        agent.action_measurements = Some(
            ActionMeasurements::try_new(1, None).expect("ActionMeasurements::try_new succeeds"),
        );
        let resets = Rc::new(Cell::new(0));
        let mut lanes = Lanes::<Discrete>::native(
            vec![CountEnv(resets.clone()), CountEnv(resets.clone())],
            None,
        )
        .expect("native succeeds");
        let rebuild = |_seed: u64| -> crate::Result<Lanes<Discrete>> { unreachable!() };
        let mut lane_set = LaneSet {
            lanes: &mut lanes,
            rebuild: &rebuild,
        };
        let mut rng = StdRng::seed_from_u64(103);
        assert!(
            agent
                .collect_round_vectorized(&mut lane_set, 1, &mut rng)
                .is_err()
        );
        assert_eq!(resets.get(), 0);
        assert!(
            agent.action_measurements.is_none(),
            "failed interval is discarded"
        );
    }

    #[test]
    fn action_measurement_zero_episode_vector_interval_flushes_partial_windows() {
        use std::cell::Cell;
        use std::rc::Rc;
        struct CountEnv(Rc<Cell<usize>>);
        impl DiscreteEnv for CountEnv {
            fn obs_dim(&self) -> usize {
                1
            }
            fn n_actions(&self) -> usize {
                2
            }
            fn reset(&mut self) -> crate::Result<Vec<f32>> {
                self.0.set(self.0.get() + 1);
                Ok(vec![0.0])
            }
            fn step(&mut self, _: usize) -> crate::Result<EnvStep> {
                panic!("zero episodes must not step an environment")
            }
        }
        let _guard = crate::test_rng_guard();
        let device = backend::device();
        let config = TdMpc2Config {
            latent: 8,
            hidden: 16,
            horizon: 1,
            ..TdMpc2Config::default()
        };
        let mut agent = TdMpc2::new(&config, 1, 2, &device);
        let mut measurements =
            ActionMeasurements::try_new(2, None).expect("ActionMeasurements::try_new succeeds");
        measurements
            .record(0, &[0.0], false)
            .expect("record succeeds");
        measurements
            .record(0, &[1.0], false)
            .expect("record succeeds");
        agent.action_measurements = Some(measurements);
        let resets = Rc::new(Cell::new(0));
        let mut lanes = Lanes::<Discrete>::native(
            vec![CountEnv(resets.clone()), CountEnv(resets.clone())],
            None,
        )
        .expect("native succeeds");
        let rebuild = |_seed: u64| -> crate::Result<Lanes<Discrete>> { unreachable!() };
        let mut lane_set = LaneSet {
            lanes: &mut lanes,
            rebuild: &rebuild,
        };
        let mut rng = StdRng::seed_from_u64(107);
        agent
            .collect_round_vectorized(&mut lane_set, 0, &mut rng)
            .expect("collect_round_vectorized succeeds");
        assert_eq!(resets.get(), 2);
        let event = agent
            .action_measurements
            .take()
            .expect("the value is present")
            .finish(0)
            .expect("finish succeeds");
        assert_eq!(event.values()["decisions"], 2.0);
        assert_eq!(event.values()["windows"], 1.0);
        assert_eq!(event.values()["mean_abs_first_difference"], 1.0);
    }

    #[test]
    fn action_measurement_step_error_discards_interval() {
        struct FailingEnv;
        impl DiscreteEnv for FailingEnv {
            fn obs_dim(&self) -> usize {
                1
            }
            fn n_actions(&self) -> usize {
                2
            }
            fn reset(&mut self) -> crate::Result<Vec<f32>> {
                Ok(vec![0.0])
            }
            fn step(&mut self, _: usize) -> crate::Result<EnvStep> {
                Err(crate::OniroError::Busy)
            }
        }
        let _guard = crate::test_rng_guard();
        let device = backend::device();
        let config = TdMpc2Config {
            latent: 8,
            hidden: 16,
            horizon: 1,
            ..TdMpc2Config::default()
        };
        let mut agent = TdMpc2::new(&config, 1, 2, &device);
        agent.action_measurements = Some(
            ActionMeasurements::try_new(1, None).expect("ActionMeasurements::try_new succeeds"),
        );
        let mut env = FailingEnv;
        let mut obs = vec![0.0];
        let mut steps = 0;
        let mut rng = StdRng::seed_from_u64(109);
        assert!(matches!(
            agent.advance_one(&mut env, &mut obs, &mut steps, &mut rng, 2),
            Err(crate::OniroError::Busy)
        ));
        assert!(agent.action_measurements.is_none());
        assert_eq!(steps, 0);
    }

    #[test]
    fn action_measurement_reset_error_discards_scalar_interval() {
        struct FailingReset;
        impl DiscreteEnv for FailingReset {
            fn obs_dim(&self) -> usize {
                1
            }
            fn n_actions(&self) -> usize {
                2
            }
            fn reset(&mut self) -> crate::Result<Vec<f32>> {
                Err(crate::OniroError::Busy)
            }
            fn step(&mut self, _: usize) -> crate::Result<EnvStep> {
                panic!("reset failure must precede stepping")
            }
        }
        let _guard = crate::test_rng_guard();
        let device = backend::device();
        let config = TdMpc2Config {
            latent: 8,
            hidden: 16,
            horizon: 1,
            ..TdMpc2Config::default()
        };
        let mut agent = TdMpc2::new(&config, 1, 2, &device);
        agent.action_measurements = Some(
            ActionMeasurements::try_new(1, None).expect("ActionMeasurements::try_new succeeds"),
        );
        let mut env = FailingReset;
        let mut rng = StdRng::seed_from_u64(131);
        assert!(matches!(
            agent.collect_one_episode(&mut env, &mut rng, 2),
            Err(crate::OniroError::Busy)
        ));
        assert!(agent.action_measurements.is_none());
    }
}
