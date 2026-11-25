//! Browser-free test for the web path: the public `build_step_trainer` REINFORCE trainer must be
//! deterministic (two runs from the same config match — the backend is re-seeded at construction)
//! AND learn (the CartPole mean return climbs), mirroring `tests/reinforce.rs`. Kept to ONE `#[test]`
//! fn so no in-binary parallelism can interleave two runs on Burn's process-global Flex seed RNG.
#![cfg(feature = "gymnasium")]

/// The exact REINFORCE config template the web UI emits (`crate::config::build_run_config`), inlined
/// so this native test is self-contained. `seed` is ALWAYS present (a seedless env panics on wasm).
#[must_use]
fn reinforce_cartpole_toml(seed: u64, steps: usize) -> String {
    format!(
        "[run]\n\
         seed = {seed}\n\
         steps = {steps}\n\
         num_envs = 1\n\
         \n\
         [train]\n\
         algo = \"reinforce\"\n\
         env = \"cartpole\"\n\
         hidden = 64\n\
         learning_rate = 0.01\n\
         gamma = 0.99\n\
         episodes_per_update = 10\n\
         max_episode_steps = 500\n"
    )
}

/// Run a fresh `build_step_trainer` to completion and return its mean-return curve.
#[must_use]
fn run_to_completion(cfg: &oniro::RunConfig) -> Vec<f32> {
    let mut t = oniro::build_step_trainer(cfg).expect("test fixture operation succeeds");
    while !t.finished() {
        t.step().expect("test fixture operation succeeds");
    }
    t.mean_returns().to_vec()
}

#[test]
fn build_step_trainer_reinforce_cartpole_learns_and_is_deterministic() {
    let cfg = oniro::RunConfig::from_toml_str(&reinforce_cartpole_toml(0, 60))
        .expect("RunConfig::from_toml_str succeeds");

    // Determinism: two independent trainers from the SAME config reproduce bit-for-bit, because
    // `build_step_trainer` re-seeds the backend at construction.
    let curve_a = run_to_completion(&cfg);
    let curve_b = run_to_completion(&cfg);
    assert_eq!(
        curve_a, curve_b,
        "two runs from the same config must reproduce exactly\na={curve_a:?}\nb={curve_b:?}"
    );

    // Learning: the CartPole mean return must climb. Mirror `reinforce_cartpole_reward_climbs`:
    // mean of the last 20% beats the first 20% by a clear margin.
    let n = curve_a.len();
    assert!(n > 0, "the run should produce at least one update");
    let window = (n / 5).max(1);
    let early: f32 = curve_a[..window].iter().sum::<f32>() / window as f32;
    let late: f32 = curve_a[n - window..].iter().sum::<f32>() / window as f32;
    assert!(
        late > early + 15.0,
        "REINFORCE should improve the CartPole return: early={early:.1} late={late:.1}\ncurve={curve_a:?}"
    );
}
