//! Estimate episodic-data memory before training.
//!
//! [`estimate_resources`] runs the same config and family checks as training and uses each
//! family's `replay_budget` to size replay. The CLI reports it with `oniro estimate`.

use serde::Serialize;

#[cfg(feature = "gymnasium")]
use crate::registry;
#[cfg(feature = "gymnasium")]
use crate::toolkit::replay::EpisodicReplayEstimate;
use crate::{Result, RunConfig};

/// The cold-start episodic-data estimate of one run configuration, in bytes.
///
/// It covers exactly two things: the episodic replay the family's validation admits
/// (`replay_episodes`, `replay_bytes`) and the per-lane in-progress episode buffers that admission
/// excludes (`lane_buffer_bytes`: `[run] num_envs` lanes, each one maximum-length episode, priced
/// the same way). `episodic_data_bytes` is their checked sum. Model parameters, optimizer state,
/// device memory, allocator overhead, checkpoint serialization buffers and metrics buffering are
/// not included, so this is a lower bound on a run's resident memory, not its peak RSS.
///
/// Every value is `None` when the run's resolved cell keeps no episodic replay: the on-policy
/// families (REINFORCE, PPO), SAC's fixed transition ring, tabular Q-learning, and every
/// GPU-resident (`tier = "gpu"`) trainer, whose collected data lives in a device ring. The
/// figures are conservative admission estimates (twice the logical `Vec` capacity, 64-byte
/// allocation rounding), not measurements, and they describe a cold start: a resumed run
/// re-admits its loaded replay in place of the prefill.
///
/// The serialized form carries the four keys below, `null` for an absent value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct ResourceEstimate {
    replay_episodes: Option<usize>,
    replay_bytes: Option<u64>,
    lane_buffer_bytes: Option<u64>,
    episodic_data_bytes: Option<u64>,
}

impl ResourceEstimate {
    /// Publish a family's episodic estimate, or the all-`None` estimate for a cell without one.
    #[cfg(feature = "gymnasium")]
    fn from_episodic(estimate: Option<EpisodicReplayEstimate>) -> Result<Self> {
        let Some(estimate) = estimate else {
            return Ok(Self {
                replay_episodes: None,
                replay_bytes: None,
                lane_buffer_bytes: None,
                episodic_data_bytes: None,
            });
        };
        let episodic_data_bytes = estimate
            .replay
            .bytes
            .checked_add(estimate.lane_buffer_bytes)
            .ok_or_else(|| {
                crate::OniroError::InvalidConfig(
                    "resource estimate: replay plus lane-buffer bytes overflow u64".to_string(),
                )
            })?;
        Ok(Self {
            replay_episodes: Some(estimate.replay.episodes),
            replay_bytes: Some(estimate.replay.bytes),
            lane_buffer_bytes: Some(estimate.lane_buffer_bytes),
            episodic_data_bytes: Some(episodic_data_bytes),
        })
    }

    /// Episodes the replay holds at its peak: the prefill plus every online round's episodes
    /// (each vector round's complete final sweep included), clipped to `replay_capacity_episodes`.
    #[must_use]
    pub const fn replay_episodes(&self) -> Option<usize> {
        self.replay_episodes
    }

    /// Estimated bytes of that replay — the figure the family admits against its 16 GiB budget.
    #[must_use]
    pub const fn replay_bytes(&self) -> Option<u64> {
        self.replay_bytes
    }

    /// Estimated bytes of the `[run] num_envs` in-progress episode buffers, which the replay
    /// admission excludes.
    #[must_use]
    pub const fn lane_buffer_bytes(&self) -> Option<u64> {
        self.lane_buffer_bytes
    }

    /// `replay_bytes + lane_buffer_bytes`: episodic data only, never model, optimizer, device or
    /// allocator memory.
    #[must_use]
    pub const fn episodic_data_bytes(&self) -> Option<u64> {
        self.episodic_data_bytes
    }
}

/// Estimate the episodic-data memory a run of `config` will plan for, without running it.
///
/// Validates `config` as [`crate::run_training`] does, then runs the family's pre-training checks
/// in order and probes one environment for its dimensions. It does not train, open a device, take a
/// runtime lease, or write a file. Replay admission returns the same error as a training run.
/// See [`ResourceEstimate`] for what the figures cover.
///
/// API policy: `supported` — `docs/api_policy.md` (`helper:estimate_resources`).
///
/// # Errors
///
/// Returns the run's validation error if the run would refuse `config` before training, including
/// an episodic replay above the byte budget, or an error if the build lacks the `gymnasium`
/// feature.
pub fn estimate_resources(config: &RunConfig) -> Result<ResourceEstimate> {
    config.validate()?;
    #[cfg(feature = "gymnasium")]
    {
        let algo = registry::find_algo(&config.train.algo).ok_or_else(|| {
            crate::OniroError::InvalidConfig(format!("unknown train.algo {:?}", config.train.algo))
        })?;
        ResourceEstimate::from_episodic(algo.episodic_replay_estimate(config)?)
    }
    #[cfg(not(feature = "gymnasium"))]
    {
        Err(crate::OniroError::Component(
            "resource estimation requires the `gymnasium` feature".to_string(),
        ))
    }
}

#[cfg(all(test, feature = "gymnasium"))]
mod tests {
    use super::*;
    use crate::toolkit::replay;

    #[must_use]
    fn config(toml: &str) -> RunConfig {
        RunConfig::from_toml_str(toml).expect("a valid test config")
    }

    #[must_use]
    fn tdmpc2_cartpole(num_envs: usize) -> RunConfig {
        config(&format!(
            "[run]\nsteps = 3\nnum_envs = {num_envs}\ntier = \"cpu\"\n\
             [train]\nalgo = \"tdmpc2\"\nenv = \"cartpole\"\nmax_episode_steps = 200\n"
        ))
    }

    /// Families that keep no `Vec<EpisodeData>` replay publish no numbers rather than invented
    /// ones.
    #[test]
    fn families_without_episodic_replay_estimate_nothing() {
        for (algo, env) in [
            ("reinforce", "cartpole"),
            ("ppo", "cartpole"),
            ("ppo", "pendulum"),
            ("sac", "pendulum"),
            ("q_learning", "taxi"),
        ] {
            let estimate = estimate_resources(&config(&format!(
                "[run]\ntier = \"cpu\"\n[train]\nalgo = \"{algo}\"\nenv = \"{env}\"\n"
            )))
            .expect("estimate_resources succeeds");
            assert_eq!(estimate.replay_episodes(), None, "{algo}/{env}");
            assert_eq!(estimate.replay_bytes(), None, "{algo}/{env}");
            assert_eq!(estimate.lane_buffer_bytes(), None, "{algo}/{env}");
            assert_eq!(estimate.episodic_data_bytes(), None, "{algo}/{env}");
            assert_eq!(
                serde_json::to_value(estimate).expect("to_value succeeds"),
                serde_json::json!({
                    "replay_episodes": null,
                    "replay_bytes": null,
                    "lane_buffer_bytes": null,
                    "episodic_data_bytes": null,
                })
            );
        }
    }

    /// Each lane owns one in-progress episode, priced like one replay episode of the maximum
    /// length, so the lane figure scales with `num_envs`; the sum is checked.
    #[test]
    fn lane_buffers_scale_with_num_envs() {
        let mut previous = 0;
        for num_envs in [1, 2, 4, 8] {
            let estimate = estimate_resources(&tdmpc2_cartpole(num_envs))
                .expect("estimate_resources succeeds");
            let lanes = estimate
                .lane_buffer_bytes()
                .expect("lane_buffer_bytes succeeds");
            let priced = replay::replay_budget(num_envs, 200, 4, 2)
                .expect("replay_budget succeeds")
                .bytes;
            assert_eq!(lanes, priced, "num_envs = {num_envs}");
            assert!(
                lanes > previous,
                "num_envs = {num_envs}: {lanes} <= {previous}"
            );
            previous = lanes;
            assert_eq!(
                estimate.episodic_data_bytes(),
                Some(estimate.replay_bytes().expect("replay_bytes succeeds") + lanes)
            );
        }
    }

    /// An over-budget configuration is refused with the very error the managed run reports; the
    /// TD-MPC2 run reaches its replay admission before anything trains, so the run itself is the
    /// oracle here.
    #[test]
    fn an_over_budget_config_is_refused_with_the_run_error() {
        let _guard = crate::test_rng_guard();
        let root = tempfile::tempdir().expect("tempdir succeeds");
        let config = config(
            "[run]\nsteps = 1000000\ntier = \"cpu\"\n\
             [train]\nalgo = \"tdmpc2\"\nenv = \"cartpole\"\nmax_episode_steps = 100000\n",
        )
        .with_run_root(root.path());
        let estimate = estimate_resources(&config)
            .expect_err("estimate_resources is refused")
            .to_string();
        assert!(estimate.contains("above the"), "{estimate}");
        let run = crate::run_training(&config)
            .expect_err("run_training is refused")
            .to_string();
        assert_eq!(estimate, run);
    }

    /// The root validation runs first, with the run's own error.
    #[test]
    fn root_validation_refuses_before_any_family_work() {
        let mut config = RunConfig::default();
        config.train.algo = "no-such-family".to_string();
        let estimate = estimate_resources(&config)
            .expect_err("estimate_resources is refused")
            .to_string();
        assert_eq!(
            estimate,
            config
                .validate()
                .expect_err("validate is refused")
                .to_string()
        );
    }
}
