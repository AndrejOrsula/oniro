//! Browser admission: the CPU page refuses a run whose replay, smoothness windows, memory or
//! numeric bounds it cannot hold, before it constructs a trainer.

use super::super::memory::{
    EnvironmentDimensions, MemoryPreflightError, WASM_MEMORY_BUDGET_BYTES, env_dimensions,
    memory_preflight, memory_preflight_with_smoothness,
};
use super::CpuBackend;
use crate::config;
use oniro_web_ui::memory::SessionMemoryError;
use oniro_web_ui::{MAX_ITERATIONS, MAX_NUM_ENVS, MAX_SHOWN_LANES, PlaygroundBackend, RunSpec};
use wasm_bindgen_test::wasm_bindgen_test;

/// Dreamer and TD-MPC2 keep replay episodes without eviction, so replay grows with training
/// iterations. At the picker's `MAX_ITERATIONS` limit, this run must be refused before construction.
#[wasm_bindgen_test]
fn an_unbounded_episodic_replay_is_refused_before_trainer_construction() {
    let config = config::build_run_config("tdmpc2", "cartpole", 0, MAX_ITERATIONS, 1)
        .expect("maximum picker iteration count must remain a valid config");
    let estimate = memory_preflight(
        &config,
        oniro::ActionKind::Discrete,
        EnvironmentDimensions {
            observation: 4,
            action: 2,
        },
        1,
        Some(u64::MAX),
    )
    .expect("the structural estimate itself fits in u64");
    let mut backend = CpuBackend::new(None);
    backend.start(&RunSpec {
        algo: "tdmpc2".to_string(),
        env: "cartpole".to_string(),
        seed: 0,
        iterations: MAX_ITERATIONS,
        num_envs: 1,
        shown_lanes: 1,
        measure: false,
    });
    let error = backend
        .error()
        .expect("an unbounded episodic replay must be refused, not attempted")
        .to_string();
    assert!(
        error.contains("memory preflight"),
        "the refusal must name the preflight: {error}"
    );
    assert!(
        error.contains(&estimate.estimated_peak_bytes.to_string()),
        "the refusal must report the live PEAK: {error}"
    );
    assert!(
        error.contains(&estimate.reserve_bytes.to_string())
            && error.contains(&estimate.required_bytes.to_string()),
        "the refusal must report the RESERVE and reserved total: {error}"
    );
    assert!(
        error.contains(&WASM_MEMORY_BUDGET_BYTES.to_string()),
        "the refusal must report the session BUDGET: {error}"
    );
    assert!(
        backend.trainer.is_none(),
        "nothing may be constructed once the budget refuses the run"
    );
}

#[wasm_bindgen_test]
fn smoothness_preflight_charges_retained_windows_and_can_refuse_the_budget() {
    let reinforce = config::build_run_config("reinforce", "cartpole", 0, 2, 4)
        .expect("the default browser cell must build a config");
    let env_shape = env_dimensions("cartpole").expect("CartPole dimensions should be registered");
    let bytes_per_lane = 256 * size_of::<f32>() as u64;
    let reinforce_disabled =
        memory_preflight(&reinforce, env_shape.kind, env_shape.dimensions, 1, None)
            .expect("REINFORCE memory estimate should fit");
    let reinforce_enabled = memory_preflight_with_smoothness(
        &reinforce,
        env_shape.kind,
        env_shape.dimensions,
        1,
        None,
        true,
    )
    .expect("REINFORCE smoothness estimate should fit");
    assert_eq!(
        reinforce_enabled.ui_bytes - reinforce_disabled.ui_bytes,
        4 * bytes_per_lane,
        "REINFORCE's browser stepper retains all four configured collection lanes, as the \
             managed run does"
    );
    assert_eq!(
        reinforce_enabled.largest_allocation_bytes,
        reinforce_disabled
            .largest_allocation_bytes
            .max(bytes_per_lane),
        "the largest session allocation includes one lane window only when it dominates"
    );

    let ppo = config::build_run_config("ppo", "cartpole", 0, 2, 4)
        .expect("the PPO browser cell must build a config");
    let ppo_disabled = memory_preflight(&ppo, env_shape.kind, env_shape.dimensions, 1, None)
        .expect("PPO memory estimate should fit");
    let ppo_enabled =
        memory_preflight_with_smoothness(&ppo, env_shape.kind, env_shape.dimensions, 1, None, true)
            .expect("PPO smoothness estimate should fit");
    assert_eq!(
        ppo_enabled.ui_bytes - ppo_disabled.ui_bytes,
        4 * bytes_per_lane,
        "PPO's browser stepper retains all four configured collection lanes"
    );
    assert_eq!(
        ppo_enabled.largest_allocation_bytes,
        ppo_disabled.largest_allocation_bytes.max(bytes_per_lane),
        "the largest session allocation includes one lane window only when it dominates"
    );
    assert_eq!(
        ppo_enabled.required_bytes,
        ppo_enabled.estimated_peak_bytes + ppo_enabled.reserve_bytes,
        "required session budget must equal estimated peak plus reserve"
    );
    assert!(
        matches!(
            memory_preflight_with_smoothness(
                &ppo,
                env_shape.kind,
                env_shape.dimensions,
                1,
                Some(ppo_enabled.required_bytes - 1),
                true,
            ),
            Err(MemoryPreflightError::Ledger(
                SessionMemoryError::OverBudget { .. }
            ))
        ),
        "budget one byte below the requirement must refuse smoothness preflight"
    );
}

/// Check that memory preflight accepts every browser cell at its registry defaults. This also
/// catches a new family or action kind without a cost estimate: it returns `UnsupportedCell`.
#[wasm_bindgen_test]
fn every_offered_cell_is_admitted_at_its_registry_defaults() {
    let backend = CpuBackend::new(None);
    let mut checked = 0;
    for algo in oniro::list_algos() {
        if !algo.web_enabled {
            continue;
        }
        for env in backend.envs_for(algo.name) {
            let iterations = backend.default_iterations(algo.name).max(1);
            let num_envs = backend.default_num_envs(algo.name).max(1);
            let config = config::build_run_config(algo.name, &env.name, 0, iterations, num_envs)
                .unwrap_or_else(|e| {
                    panic!("{} × {} must build a config: {e}", algo.name, env.name)
                });
            let env_shape = env_dimensions(&env.name)
                .unwrap_or_else(|| panic!("{} must be a registered env", env.name));
            let estimate = memory_preflight(
                &config,
                env_shape.kind,
                env_shape.dimensions,
                MAX_SHOWN_LANES,
                None,
            )
            .unwrap_or_else(|error| {
                panic!(
                    "{} × {} is offered by the picker at {iterations} iterations, so \
                                 the budget must admit it: {error}",
                    algo.name, env.name
                )
            });
            assert!(
                estimate.required_bytes > 0 && estimate.required_bytes <= WASM_MEMORY_BUDGET_BYTES,
                "{} × {}: {estimate:?}",
                algo.name,
                env.name
            );
            checked += 1;
        }
    }
    assert!(
        checked >= 7,
        "the sweep must cover every CPU browser cell, saw only {checked}"
    );
}

/// the POLICY total budget (as opposed to the target's hard per-allocation ceiling)
/// refuses before construction and reports the estimate next to the budget. A tiny injected
/// budget crosses the boundary without asking for real gigabytes — the same technique the GPU
/// page's `constrained_memory_is_rejected_before_allocation` uses.
#[wasm_bindgen_test]
fn a_constrained_wasm_memory_budget_is_refused_before_trainer_construction() {
    let spec = RunSpec {
        algo: "reinforce".to_string(),
        env: "cartpole".to_string(),
        seed: 0,
        iterations: 2,
        num_envs: 1,
        shown_lanes: 1,
        measure: false,
    };
    let config = config::build_run_config("reinforce", "cartpole", 0, 2, 1)
        .expect("the default browser cell must build a config");
    let env_shape = env_dimensions("cartpole").expect("cartpole is registered");
    let estimate = memory_preflight(&config, env_shape.kind, env_shape.dimensions, 1, None)
        .expect("reinforce × cartpole fits the real budget");
    assert!(
        matches!(
            memory_preflight(&config, env_shape.kind, env_shape.dimensions, 1, Some(1024)),
            Err(MemoryPreflightError::Ledger(
                SessionMemoryError::OverBudget { .. }
            ))
        ),
        "injected 1024-byte budget must reject this run estimate"
    );

    let mut backend = CpuBackend::new_with_budget(None, Some(1024));
    backend.start(&spec);
    let error = backend
        .error()
        .expect("a run over the memory budget must be refused")
        .to_string();
    assert!(
        error.contains(&estimate.required_bytes.to_string()),
        "the refusal must report the ESTIMATE ({}): {error}",
        estimate.required_bytes
    );
    assert!(
        error.contains("1024"),
        "the refusal must report the requested BUDGET: {error}"
    );
    assert!(
        backend.trainer.is_none(),
        "nothing may be constructed once the budget refuses the run"
    );
    // The same spec starts with the real budget, isolating the injected low-budget refusal.
    let mut admitted = CpuBackend::new(None);
    admitted.start(&spec);
    assert!(
        admitted.error().is_none() && admitted.trainer.is_some(),
        "the shipped budget must still admit the default cell: {:?}",
        admitted.error()
    );
}

/// Check that overflow cannot wrap into a small estimate and admit a run. Every arithmetic step
/// uses `checked_*`; overflow returns `None` and refuses the run. The config is schema-valid, and
/// `MAX_ITERATIONS` with saturated environment widths exercises the largest estimate.
#[wasm_bindgen_test]
fn memory_preflight_fails_closed_on_wrapping_arithmetic() {
    let config = config::build_run_config("tdmpc2", "cartpole", 0, MAX_ITERATIONS, 1024)
        .expect("MAX_ITERATIONS is inside the `[run] steps` schema range");
    assert!(
        matches!(
            memory_preflight(
                &config,
                oniro::ActionKind::Discrete,
                EnvironmentDimensions {
                    observation: usize::MAX,
                    action: usize::MAX,
                },
                usize::MAX,
                None,
            ),
            Err(MemoryPreflightError::Overflow(_)
                | MemoryPreflightError::Ledger(SessionMemoryError::Overflow(_)))
        ),
        "saturated dimensions must fail closed on estimator overflow"
    );
}

#[wasm_bindgen_test]
fn browser_numeric_bounds_fail_closed_before_trainer_construction() {
    let backend = CpuBackend::new(None);
    assert_eq!(
        backend.max_iterations(),
        MAX_ITERATIONS,
        "CPU picker must expose the configured iteration ceiling"
    );
    assert_eq!(
        backend.max_num_envs("ppo"),
        MAX_NUM_ENVS,
        "multi-env family must expose the configured env ceiling"
    );

    let base = RunSpec {
        algo: "reinforce".to_string(),
        env: "cartpole".to_string(),
        seed: 0,
        iterations: 1,
        num_envs: 1,
        shown_lanes: 1,
        measure: false,
    };
    let mut invalid = base.clone();
    invalid.iterations = MAX_ITERATIONS + 1;
    assert!(
        super::cpu_spec_error(&invalid, &backend.roster).is_some(),
        "iterations above the picker limit must be refused"
    );
    invalid = base.clone();
    invalid.num_envs = MAX_NUM_ENVS + 1;
    assert!(
        super::cpu_spec_error(&invalid, &backend.roster).is_some(),
        "num_envs above the picker limit must be refused"
    );
    // A single-env family is capped at its registry width, not at the page's bound.
    invalid = base.clone();
    invalid.algo = "tdmpc2".to_string();
    assert!(
        super::cpu_spec_error(&invalid, &backend.roster).is_none(),
        "tdmpc2 must accept its single-env registry width"
    );
    invalid.num_envs = 2;
    assert!(
        super::cpu_spec_error(&invalid, &backend.roster).is_some(),
        "tdmpc2 must refuse a second environment lane"
    );
    invalid = base;
    invalid.shown_lanes = MAX_SHOWN_LANES + 1;
    assert!(
        super::cpu_spec_error(&invalid, &backend.roster).is_some(),
        "shown lanes above the page limit must be refused"
    );
}
