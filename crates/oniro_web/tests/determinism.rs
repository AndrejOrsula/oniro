//! Browser trainer determinism tests. Runs with the same seed and config must produce identical
//! mean-return curves. The integration tests build the same TOML as the app because they cannot
//! access its private modules. Every config includes a seed; an unseeded environment calls
//! `from_os_rng`, which panics on WASM.
//!
//! The separate `model_based_link.rs` test builds Dreamer and TD-MPC2 in a release browser.
//!
//! Run these WASM-only tests from this crate with:
//!
//! ```bash
//! cargo install wasm-bindgen-cli --version 0.2.130 --locked
//! cargo test --target wasm32-unknown-unknown
//! ```
//!
//! `.cargo/config.toml` selects `wasm-bindgen-test-runner`, which must match the locked
//! `wasm-bindgen`. CI runs these tests in `browser_crates`; the crate is a separate workspace, so
//! `cargo test --workspace` at the repository root does not include it.

#![cfg(target_arch = "wasm32")]

use wasm_bindgen_test::wasm_bindgen_test;
mod support;

#[must_use]
fn run_to_completion(cfg: &oniro::RunConfig) -> Vec<f32> {
    let mut t = oniro::build_step_trainer(cfg).expect("trainer should build from this config");
    while !t.finished() {
        t.step().expect("trainer should complete one step");
    }
    t.mean_returns().to_vec()
}

#[wasm_bindgen_test]
fn build_step_trainer_is_deterministic_on_wasm() {
    let cfg = oniro::RunConfig::from_toml_str(&support::run_toml("reinforce", "cartpole", 7, 40))
        .expect("REINFORCE CartPole config should parse");
    let curve_a = run_to_completion(&cfg);
    let curve_b = run_to_completion(&cfg);
    assert!(
        !curve_a.is_empty(),
        "the run should produce at least one update"
    );
    assert_eq!(
        curve_a, curve_b,
        "two wasm reinforce runs from the same config must reproduce exactly"
    );
}

#[wasm_bindgen_test]
fn ppo_cartpole_deterministic_on_wasm() {
    let cfg = oniro::RunConfig::from_toml_str(&support::run_toml("ppo", "cartpole", 3, 20))
        .expect("PPO CartPole config should parse");
    let curve_a = run_to_completion(&cfg);
    let curve_b = run_to_completion(&cfg);
    assert!(
        !curve_a.is_empty(),
        "the ppo run should produce at least one update"
    );
    assert_eq!(
        curve_a, curve_b,
        "two wasm ppo runs from the same config must reproduce exactly"
    );
}

#[wasm_bindgen_test]
fn sac_continuous_pendulum_deterministic_on_wasm() {
    // The `sac` family dispatches to continuous SAC on a continuous env.
    let cfg = oniro::RunConfig::from_toml_str(&support::run_toml("sac", "pendulum", 5, 30))
        .expect("SAC Pendulum config should parse");
    let curve_a = run_to_completion(&cfg);
    let curve_b = run_to_completion(&cfg);
    assert!(
        !curve_a.is_empty(),
        "the sac_continuous run should produce at least one update"
    );
    assert_eq!(
        curve_a, curve_b,
        "two wasm sac_continuous runs from the same config must reproduce exactly"
    );
}

// `wasm-bindgen-test` runs in a Web Worker, but wgpu 29 requires the main thread for
// `webgpu::try_init()`. Native tests cover the no-adapter path. The tests above check that enabling
// the `webgpu-probe` feature preserves the CPU (Flex) results.

/// `webgpu-probe` adds only the adapter probe; resident algorithms and the device lifecycle require
/// `wedge`. The browser picker uses `web_enabled`, which should list exactly the five CPU
/// algorithms: the model-free trio plus `dreamer` and `tdmpc2`. This test checks that set.
#[wasm_bindgen_test]
fn web_enabled_algos_are_the_cpu_set() {
    let mut web: Vec<&'static str> = oniro::list_algos()
        .into_iter()
        .filter(|a| a.web_enabled)
        .map(|a| a.name)
        .collect();
    web.sort_unstable();
    assert_eq!(
        web,
        ["dreamer", "ppo", "reinforce", "sac", "tdmpc2"],
        "wedge must not leak resident algos into the web-enabled picker set"
    );
}
