//! Check that Dreamer and TD-MPC2 build and take a first training step in the browser build.
//!
//! A separate integration binary keeps their larger trainers out of the model-free tests' Node/WASM
//! allocator.
#![cfg(target_arch = "wasm32")]

mod support;

use wasm_bindgen_test::wasm_bindgen_test;

wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

#[wasm_bindgen_test]
#[cfg_attr(
    debug_assertions,
    ignore = "the 141 MiB debug module exceeds ChromeDriver's renderer-load deadline; run release"
)]
fn dreamer_tdmpc2_build_on_wasm() {
    for (algo, env) in [
        ("dreamer", "cartpole"),
        ("dreamer", "pendulum"),
        ("tdmpc2", "cartpole"),
        ("tdmpc2", "pendulum"),
    ] {
        let cfg = oniro::RunConfig::from_toml_str(&support::run_toml(algo, env, 1, 2))
            .expect("model-based run config should parse");
        let mut trainer = oniro::build_step_trainer(&cfg)
            .unwrap_or_else(|error| panic!("{algo}/{env} must construct on wasm: {error}"));
        trainer
            .step()
            .unwrap_or_else(|error| panic!("{algo}/{env} first step() must succeed: {error}"));
        drop(trainer);
    }
}
