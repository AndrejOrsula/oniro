//! Determinism of the normalizing CPU collection path, in its OWN test binary.
//!
//! Weight initialisation draws from the backend's PROCESS-GLOBAL RNG, so two fresh runs are only
//! comparable when nothing else in the process trains between them. The other integration suites
//! solve that with a file-local mutex; this file solves it by being alone — one test, two runs per
//! action space, back to back. (The resume-determinism pins in `scaffold.rs` need no such care:
//! a resumed run overwrites every weight from the checkpoint it loads.)
#![cfg(feature = "gymnasium")]

use oniro::RunConfig;
use std::fs;
use std::path::Path;

/// A small normalizing config (`num_envs = 2` — the vectorized path is the one with a lane pool
/// to hang statistics on).
#[must_use]
fn normalizing_config(root: &Path, slug: &str, timestamp: &str) -> RunConfig {
    let mut config = RunConfig::default()
        .with_run_root(root.to_path_buf())
        .with_slug(slug)
        .with_timestamp(timestamp)
        .with_steps(2);
    config.run.num_envs = 2;
    config.train.normalize_obs = true;
    config.train.normalize_reward = true;
    config
}

/// Determinism of the normalizing CPU path itself: the same config, run twice, is byte-identical.
/// One family per action space (the substrate — lane stepping + the shared statistics — is the
/// same code underneath): PPO on a continuous env and REINFORCE on a discrete one.
#[test]
fn a_normalizing_run_is_reproducible_for_both_action_spaces() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let root = tmp.path().join("runs");

    let mut ppo = normalizing_config(&root, "norm_ppo", "2000-01-08T06-00-00Z");
    ppo.train.algo = "ppo".to_string();
    ppo.train.env = "pendulum".to_string();
    ppo.run.tier = oniro::Tier::Cpu;
    ppo.ppo.hidden = 16;
    ppo.ppo.rollout_steps = 8;
    ppo.ppo.epochs = 1;
    ppo.ppo.minibatches = 1;
    ppo.ppo.eval_episodes = 1;
    ppo.ppo.eval_max_steps = 20;

    let mut reinforce = normalizing_config(&root, "norm_reinforce", "2000-01-08T08-00-00Z");
    reinforce.run.tier = oniro::Tier::Cpu;
    reinforce.train.hidden = 8;
    reinforce.train.episodes_per_update = 2;
    reinforce.train.max_episode_steps = 20;

    for (label, config) in [("ppo", ppo), ("reinforce", reinforce)] {
        let once = |slug: &str| {
            let mut config = config.clone();
            config.run.slug = slug.to_string();
            let result = oniro::run_training(&config).expect("run_training succeeds");
            (
                fs::read_to_string(result.metrics_path()).expect("read_to_string succeeds"),
                fs::read_to_string(result.run_dir().join("checkpoints/norm_state.json"))
                    .expect("read_to_string succeeds"),
            )
        };
        let first = once(&format!("{label}_a"));
        let second = once(&format!("{label}_b"));
        assert_eq!(
            first, second,
            "{label}: a normalizing run must reproduce its metrics AND its statistics exactly"
        );
    }
}
