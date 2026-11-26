use super::CAPTURING_CONSOLE;
use crate::backend::memory::{
    AdapterLimits, EnvironmentDimensions, MemoryPreflightError, RetainedCurveCapacities,
};
use crate::backend::session::TerminalOutcome;
use crate::backend::{GpuBackend, ResidentDispatch, ResidentLaunch, gpu_backend, memory};
use crate::observability;
use eframe::egui;
use oniro_web_ui::memory::SessionMemoryError;
use oniro_web_ui::{
    MAX_ITERATIONS, MAX_NUM_ENVS, MAX_SHOWN_LANES, PlaygroundBackend, RunOptions, RunSpec,
};
use std::cell::Cell;
use std::collections::BTreeSet;
use std::rc::Rc;
use wasm_bindgen_test::wasm_bindgen_test;

#[wasm_bindgen_test]
fn malformed_link_spawns_zero_tasks() {
    let ready = super::test_ready(u64::MAX, u64::MAX);
    let mut backend = GpuBackend::new(Some(ready));
    backend.start(&RunSpec {
        algo: "does-not-exist".to_string(),
        env: "cartpole".to_string(),
        seed: 0,
        iterations: 1,
        num_envs: 1,
        shown_lanes: 1,
        measure: false,
    });
    backend.tick(&egui::Context::default(), 1.0, 1);
    assert!(
        !backend.is_running(),
        "unknown algorithm must not start a run"
    );
    assert!(
        backend
            .error()
            .expect("malformed URL should set an error")
            .contains("unknown browser algorithm"),
        "unknown algorithm must be reported to the UI"
    );
    assert_eq!(
        backend.session.borrow().tasks_spawned,
        0,
        "malformed link must spawn no tasks"
    );
    assert_eq!(
        backend.session.borrow().allocations,
        0,
        "malformed link must allocate no GPU buffers"
    );
}

/// Wasm fixture: the GPU picker is DRIVEN by the registry's resident-browser
/// roster — family set and order, per-family env cells, and both picker defaults — with no
/// backend-local roster/default/dimension table left to drift. The native
/// `capability_matrix.rs` fixture pins the registry data itself; this pins that the backend
/// consumes it verbatim.
#[wasm_bindgen_test]
fn the_gpu_picker_mirrors_the_registry_resident_roster() {
    let backend = GpuBackend::new(Some(super::test_ready(u64::MAX, u64::MAX)));
    let entries = oniro::resident_browser_entries();
    let offered: Vec<String> = backend.algos().into_iter().map(|a| a.name).collect();
    let expected: Vec<&str> = entries.iter().map(|e| e.family).collect();
    assert_eq!(
        offered, expected,
        "the picker roster must equal the registry's resident-browser entries in order"
    );
    for entry in &entries {
        let envs: Vec<String> = backend
            .envs_for(entry.family)
            .into_iter()
            .map(|e| e.name)
            .collect();
        let cells: Vec<&str> = entry.cells.iter().map(|c| c.env).collect();
        assert_eq!(
            envs, cells,
            "{}: env cells must match the registry",
            entry.family
        );
        assert_eq!(
            backend.default_iterations(entry.family),
            entry.default_iterations,
            "{}: default iterations must come from the registry",
            entry.family
        );
        assert_eq!(
            backend.default_num_envs(entry.family),
            entry.cells.first().map_or(0, |c| c.default_num_envs),
            "{}: default num_envs must come from the registry's first cell",
            entry.family
        );
    }
    for env in oniro::list_envs() {
        assert_eq!(
            backend.solved_threshold(env.name),
            env.solved_threshold,
            "{}: the solved bar must come from the registry",
            env.name
        );
    }
}

#[wasm_bindgen_test]
fn typed_dispatch_covers_every_advertised_registry_cell() {
    let advertised: BTreeSet<(&str, &str)> = oniro::resident_browser_entries()
        .iter()
        .flat_map(|entry| entry.cells.iter().map(move |cell| (entry.family, cell.env)))
        .collect();
    let dispatch: BTreeSet<(&str, &str)> = ResidentDispatch::CELLS
        .iter()
        .map(|(_, family, env)| (*family, *env))
        .collect();

    assert_eq!(
        dispatch.len(),
        ResidentDispatch::CELLS.len(),
        "typed dispatch table contains a duplicate cell"
    );
    assert_eq!(
        dispatch, advertised,
        "typed dispatch must cover every advertised cell"
    );
    for (family, env) in advertised {
        ResidentDispatch::resolve(family, env).expect("advertised resident cell should resolve");
    }
}

#[wasm_bindgen_test]
fn dqn_refuses_a_width_that_does_not_tile_the_replay_ring() {
    let msg = gpu_backend::num_envs_error("dqn", 300)
        .expect("300 lanes must be refused (65536 % 300 == 136)");
    assert!(
        msg.contains("300"),
        "the message must name the rejected width: {msg}"
    );
    assert!(msg.contains("256"), "and a width that works: {msg}");
    // The resident ring is a power of two, so every stock divisor stays usable.
    for n in [1, 64, 128, 256, 1024] {
        assert!(
            gpu_backend::num_envs_error("dqn", n).is_none(),
            "{n} lanes must remain usable"
        );
    }
}

#[wasm_bindgen_test]
fn every_cell_refuses_zero_lanes_and_zero_iterations() {
    for entry in oniro::resident_browser_entries() {
        let algo = entry.family;
        for cell in &entry.cells {
            let spec = RunSpec {
                algo: algo.to_string(),
                env: cell.env.to_string(),
                seed: 0,
                iterations: 1,
                num_envs: 1,
                shown_lanes: 1,
                measure: false,
            };
            assert_eq!(
                gpu_backend::gpu_spec_error(&spec),
                None,
                "{algo} on {}: one lane for one iteration must be usable",
                cell.env
            );
            for (broken, knob) in [
                (
                    RunSpec {
                        num_envs: 0,
                        ..spec.clone()
                    },
                    "envs",
                ),
                (
                    RunSpec {
                        iterations: 0,
                        ..spec.clone()
                    },
                    "iterations",
                ),
            ] {
                let error = gpu_backend::gpu_spec_error(&broken).unwrap_or_else(|| {
                    panic!("{algo} on {}: zero {knob} must be refused", cell.env)
                });
                assert!(
                    error.contains(knob),
                    "the message must name the knob: {error}"
                );
            }
        }
    }
}

#[wasm_bindgen_test]
fn review_gpu_ui_bounds_match_resident_admission_limits() {
    let backend = GpuBackend::new(None);
    assert_eq!(
        backend.max_iterations(),
        MAX_ITERATIONS,
        "GPU iteration control must use the resident bound"
    );
    for entry in oniro::resident_browser_entries() {
        assert_eq!(
            backend.max_num_envs(entry.family),
            MAX_NUM_ENVS,
            "{} lane control must use the resident bound",
            entry.family
        );
    }
}

#[wasm_bindgen_test]
fn sac_widths_are_all_usable_at_the_defaults() {
    for n in [1, 2, 64, 255, 256, 1000, MAX_NUM_ENVS] {
        assert!(
            gpu_backend::num_envs_error("sac", n).is_none(),
            "sac: {n} lanes should be usable"
        );
    }
}

#[wasm_bindgen_test]
fn constrained_memory_is_rejected_before_allocation() {
    let spec = RunSpec {
        algo: "dreamer".to_string(),
        env: "cartpole".to_string(),
        seed: 0,
        iterations: 1,
        num_envs: 64,
        shown_lanes: 1,
        measure: false,
    };
    let launch = ResidentDispatch::DreamerCartpole
        .launch(&spec)
        .expect("Dreamer CartPole config should build");
    let estimate = memory::memory_preflight(
        &launch,
        EnvironmentDimensions {
            observation: 4,
            action: 2,
        },
        Some(1024),
        AdapterLimits {
            max_buffer_size: u64::MAX,
            max_storage_buffer_binding_size: u64::MAX,
        },
        RetainedCurveCapacities {
            session: 0,
            backend: 0,
        },
    );
    assert!(
        matches!(
            estimate,
            Err(MemoryPreflightError::Ledger(
                SessionMemoryError::OverBudget { .. }
            ))
        ),
        "constrained memory must be rejected by preflight"
    );
    let ready = super::test_ready(u64::MAX, u64::MAX);
    let mut backend = GpuBackend::new_with_budget(Some(ready), Some(1024));
    backend.start(&spec);
    backend.tick(&egui::Context::default(), 1.0, 1);
    assert!(
        !backend.is_running(),
        "over-budget run must not remain active"
    );
    assert!(
        backend
            .error()
            .expect("memory preflight refusal should be reported")
            .contains("memory preflight"),
        "over-budget run must report its memory preflight refusal"
    );
    assert_eq!(
        backend.session.borrow().allocations,
        0,
        "preflight refusal must precede allocation"
    );
}

#[wasm_bindgen_test]
#[expect(
    clippy::too_many_lines,
    reason = "one scenario checks the opt-in, the bound and admission in sequence"
)]
fn smoothness_memory_is_opt_in_bounded_and_admission_enforced() {
    let spec = RunSpec {
        algo: "dqn".to_string(),
        env: "cartpole".to_string(),
        seed: 9,
        iterations: 2,
        num_envs: 16,
        shown_lanes: 1,
        measure: false,
    };
    let limits = AdapterLimits {
        max_buffer_size: u64::MAX,
        max_storage_buffer_binding_size: u64::MAX,
    };
    let no_retained_curves = RetainedCurveCapacities {
        session: 0,
        backend: 0,
    };
    let cartpole_dims = EnvironmentDimensions {
        observation: 4,
        action: 2,
    };
    let pendulum_dims = EnvironmentDimensions {
        observation: 3,
        action: 1,
    };
    let prepared = memory::prepare_launch(&spec).expect("DQN CartPole launch should prepare");
    assert_eq!(
        prepared.cell.action_kind,
        oniro::ActionKind::Discrete,
        "DQN CartPole actions must be discrete"
    );
    assert_eq!(
        prepared.cell.action_dim, 2,
        "DQN CartPole must expose two actions"
    );
    assert_eq!(
        prepared.measurement_action_width, 1,
        "measurement must read one scalar action per lane"
    );
    let launch = prepared.launch;
    let disabled =
        memory::memory_preflight(&launch, cartpole_dims, None, limits, no_retained_curves)
            .expect("DQN memory estimate should fit");
    let enabled = memory::memory_preflight_with_smoothness(
        &launch,
        cartpole_dims,
        None,
        limits,
        no_retained_curves,
        Some(prepared.measurement_action_width),
    )
    .expect("DQN smoothness estimate should fit");
    assert!(
        enabled.ui_bytes > disabled.ui_bytes,
        "enabling smoothness must charge retained measurement memory"
    );
    assert!(
        enabled.collection_transient_bytes > disabled.collection_transient_bytes,
        "enabling smoothness must charge collection scratch memory"
    );
    // DQN reads S=collect_steps action rows and measurement-only boundary flags: 3A + 2F.
    let expected_readback = 3 * 32 * 16 * 4 + 2 * 32 * 16 * 4;
    assert_eq!(
        enabled.collection_transient_bytes - disabled.collection_transient_bytes,
        expected_readback,
        "DQN smoothness scratch must match its action and flag row shapes"
    );

    let sac_spec = RunSpec {
        algo: "sac".into(),
        ..spec.clone()
    };
    let sac_prepared =
        memory::prepare_launch(&sac_spec).expect("SAC CartPole launch should prepare");
    assert_eq!(
        sac_prepared.cell.action_dim, 2,
        "SAC CartPole must expose two actions"
    );
    assert_eq!(
        sac_prepared.measurement_action_width, 1,
        "measurement must read one scalar action per lane"
    );
    let sac_launch = sac_prepared.launch;
    let sac_disabled =
        memory::memory_preflight(&sac_launch, cartpole_dims, None, limits, no_retained_curves)
            .expect("SAC memory estimate should fit");
    let sac_enabled = memory::memory_preflight_with_smoothness(
        &sac_launch,
        cartpole_dims,
        None,
        limits,
        no_retained_curves,
        Some(sac_prepared.measurement_action_width),
    )
    .expect("SAC smoothness estimate should fit");
    let sac_retained = 16_384 + 63 * 16 * (1 + 1) * 4;
    assert_eq!(
        sac_enabled.ui_bytes - sac_disabled.ui_bytes,
        sac_retained,
        "SAC smoothness charge must include retained history"
    );
    assert_eq!(
        sac_enabled.collection_transient_bytes - sac_disabled.collection_transient_bytes,
        3 * 64 * 16 * 4 + 2 * 64 * 16 * 4,
        "SAC drain uses 64 action and first-flag rows"
    );

    let continuous_spec = RunSpec {
        algo: "tdmpc2".into(),
        env: "pendulum".into(),
        ..spec
    };
    let continuous_prepared =
        memory::prepare_launch(&continuous_spec).expect("TD-MPC2 Pendulum launch should prepare");
    assert_eq!(
        continuous_prepared.cell.action_kind,
        oniro::ActionKind::Continuous,
        "TD-MPC2 Pendulum actions must be continuous"
    );
    assert_eq!(
        continuous_prepared.cell.action_dim, 1,
        "TD-MPC2 Pendulum must expose one action dimension"
    );
    assert_eq!(
        continuous_prepared.measurement_action_width, 1,
        "measurement must read one scalar action per lane"
    );
    let continuous_launch = continuous_prepared.launch;
    let continuous_disabled = memory::memory_preflight(
        &continuous_launch,
        pendulum_dims,
        None,
        limits,
        no_retained_curves,
    )
    .expect("TD-MPC2 memory estimate should fit");
    let continuous_enabled = memory::memory_preflight_with_smoothness(
        &continuous_launch,
        pendulum_dims,
        None,
        limits,
        no_retained_curves,
        Some(continuous_prepared.measurement_action_width),
    )
    .expect("TD-MPC2 smoothness estimate should fit");
    assert_eq!(
        continuous_enabled.collection_transient_bytes
            - continuous_disabled.collection_transient_bytes,
        2 * 16 * 16 * 4,
        "continuous TD-MPC2 reads first-flag rows only; host action clones are retained"
    );

    let ppo_spec = RunSpec {
        algo: "ppo".into(),
        ..spec.clone()
    };
    let ppo_prepared =
        memory::prepare_launch(&ppo_spec).expect("PPO CartPole launch should prepare");
    let ppo_launch = ppo_prepared.launch;
    let ppo_disabled =
        memory::memory_preflight(&ppo_launch, cartpole_dims, None, limits, no_retained_curves)
            .expect("PPO memory estimate should fit");
    let ppo_enabled = memory::memory_preflight_with_smoothness(
        &ppo_launch,
        cartpole_dims,
        None,
        limits,
        no_retained_curves,
        Some(ppo_prepared.measurement_action_width),
    )
    .expect("PPO smoothness estimate should fit");
    assert_eq!(
        ppo_enabled.collection_transient_bytes, ppo_disabled.collection_transient_bytes,
        "PPO already reads action and boundary rows for training"
    );
    assert_eq!(
        disabled,
        memory::memory_preflight_with_smoothness(
            &launch,
            cartpole_dims,
            None,
            limits,
            no_retained_curves,
            None,
        )
        .expect("disabled smoothness estimate should succeed"),
        "disabled measurement must preserve estimates byte-for-byte"
    );
    assert!(
        matches!(
            memory::memory_preflight_with_smoothness(
                &launch,
                cartpole_dims,
                None,
                limits,
                no_retained_curves,
                Some(257),
            ),
            Err(MemoryPreflightError::Overflow(_) | MemoryPreflightError::InvalidDimensions)
        ),
        "action width beyond the supported range must be rejected"
    );
    assert!(
        matches!(
            memory::memory_preflight_with_smoothness(
                &launch,
                cartpole_dims,
                None,
                limits,
                no_retained_curves,
                Some(0),
            ),
            Err(MemoryPreflightError::InvalidDimensions)
        ),
        "zero action width must be rejected"
    );

    let ready = super::test_ready(u64::MAX, u64::MAX);
    let estimate = memory::memory_preflight_with_smoothness(
        &launch,
        cartpole_dims,
        None,
        limits,
        no_retained_curves,
        Some(1),
    )
    .expect("smoothness-enabled estimate should fit");
    let mut backend =
        GpuBackend::new_with_budget(Some(ready), Some(estimate.required_bytes.saturating_sub(1)));
    backend.start_with_options(&spec, RunOptions { smoothness: true });
    backend.tick(&egui::Context::default(), 1.0, 1);
    assert!(
        !backend.is_running(),
        "smoothness memory over budget must prevent the run"
    );
    assert!(
        backend
            .error()
            .expect("measurement memory refusal should be reported")
            .contains("memory preflight"),
        "smoothness memory refusal must be reported"
    );
    assert_eq!(
        backend.session.borrow().allocations,
        0,
        "smoothness preflight refusal must precede allocation"
    );
}

#[wasm_bindgen_test]
fn memory_preflight_rejects_checked_overflow() {
    let spec = RunSpec {
        algo: "dreamer".to_string(),
        env: "cartpole".to_string(),
        seed: 0,
        iterations: 1,
        num_envs: 1,
        shown_lanes: 1,
        measure: false,
    };
    // The launch's run config refuses lanes past `MAX_NUM_ENVS`, so the overflowing lane count
    // goes onto the launched config to reach the preflight's own checked arithmetic.
    let mut launch = ResidentDispatch::DreamerCartpole
        .launch(&spec)
        .expect("Dreamer launch should build before overflow injection");
    let ResidentLaunch::DreamerCartpole(config) = &mut launch else {
        panic!("dispatch built the wrong owned launch")
    };
    config.num_envs = usize::MAX;
    assert!(
        matches!(
            memory::memory_preflight(
                &launch,
                EnvironmentDimensions {
                    observation: usize::MAX,
                    action: usize::MAX,
                },
                None,
                AdapterLimits {
                    max_buffer_size: u64::MAX,
                    max_storage_buffer_binding_size: u64::MAX,
                },
                RetainedCurveCapacities {
                    session: 0,
                    backend: 0,
                },
            ),
            Err(MemoryPreflightError::Overflow(_)
                | MemoryPreflightError::Ledger(SessionMemoryError::Overflow(_)))
        ),
        "overflowing memory dimensions must be rejected by checked preflight arithmetic"
    );
}

#[wasm_bindgen_test]
fn review_restart_releases_or_accounts_for_retained_curve_capacity() {
    let mut backend = GpuBackend::new(None);
    let session = backend.session.clone();
    let prior_generation = session
        .borrow_mut()
        .begin(128)
        .expect("first session begins");
    session.borrow_mut().curve.reserve_exact(128);
    session.borrow_mut().curve.resize(128, 0.0);
    backend.curve.extend_from_slice(&[0.0; 128]);
    assert!(
        session
            .borrow_mut()
            .terminal(prior_generation, TerminalOutcome::Succeeded),
        "prior session must reach its terminal state before restart accounting"
    );
    let prior_capacity = session.borrow().curve.capacity() + backend.curve.capacity();
    let prior_curve_bytes = u64::try_from(prior_capacity)
        .expect("small test capacity fits u64")
        .checked_mul(u64::try_from(size_of::<f32>()).expect("f32 size fits u64"))
        .expect("two old curve allocations fit u64");

    let spec = RunSpec {
        algo: "dreamer".to_string(),
        env: "cartpole".to_string(),
        seed: 0,
        iterations: 1,
        num_envs: 1,
        shown_lanes: 1,
        measure: false,
    };
    let launch = ResidentDispatch::DreamerCartpole
        .launch(&spec)
        .expect("Dreamer restart launch should build");
    let retained_curve_capacities = RetainedCurveCapacities {
        session: session.borrow().curve.capacity(),
        backend: backend.curve.capacity(),
    };
    let estimate = memory::memory_preflight(
        &launch,
        EnvironmentDimensions {
            observation: 4,
            action: 2,
        },
        None,
        AdapterLimits {
            max_buffer_size: u64::MAX,
            max_storage_buffer_binding_size: u64::MAX,
        },
        retained_curve_capacities,
    )
    .expect("small config preflight succeeds");

    session
        .borrow_mut()
        .begin(spec.iterations)
        .expect("replacement begins");
    backend.curve.clear();
    backend.curve.extend_from_slice(&session.borrow().curve);
    assert!(
        (session.borrow().curve.capacity() == 0 && backend.curve.capacity() == 0)
            || estimate.ui_bytes >= prior_curve_bytes,
        "replacement must release old curve capacity before admission or include both old \
             copies ({prior_curve_bytes} bytes) in its UI estimate (estimated {} bytes)",
        estimate.ui_bytes
    );
}

#[wasm_bindgen_test]
fn preflight_reads_the_same_owned_config_the_trainer_receives() {
    let spec = RunSpec {
        algo: "dqn".to_string(),
        env: "cartpole".to_string(),
        seed: 7,
        iterations: 11,
        num_envs: 256,
        shown_lanes: 8,
        measure: false,
    };
    let mut launch = ResidentDispatch::DqnCartpole
        .launch(&spec)
        .expect("DQN CartPole config should build");
    let cartpole_dims = EnvironmentDimensions {
        observation: 4,
        action: 2,
    };
    let limits = AdapterLimits {
        max_buffer_size: u64::MAX,
        max_storage_buffer_binding_size: u64::MAX,
    };
    let no_retained_curves = RetainedCurveCapacities {
        session: 0,
        backend: 0,
    };
    let baseline =
        memory::memory_preflight(&launch, cartpole_dims, None, limits, no_retained_curves)
            .expect("stock DQN launch must fit");
    let ResidentLaunch::DqnCartpole(config) = &mut launch else {
        panic!("dispatch built the wrong owned launch")
    };
    assert_eq!(config.hidden, 64, "launch override must stay explicit");
    assert_eq!(
        baseline.replay_bytes,
        65_536 * 13 * 4,
        "baseline replay charge must reflect the owned DQN replay config"
    );
    config.hidden = 128;
    config.replay_cap /= 2;
    let changed =
        memory::memory_preflight(&launch, cartpole_dims, None, limits, no_retained_curves)
            .expect("mutated proof config must fit");
    assert!(
        changed.model_bytes > baseline.model_bytes,
        "doubling the hidden width must increase model memory"
    );
    assert_eq!(
        changed.replay_bytes,
        baseline.replay_bytes / 2,
        "halving replay capacity must halve its memory charge"
    );
}

#[wasm_bindgen_test]
fn rendering_is_charged_for_every_snapshot_lane() {
    // The page draws all `min(num_envs, MAX_SHOWN_LANES)` snapshot lanes and hides the shared
    // lane-count control, so the requested `shown_lanes` must not shrink the charge.
    let rendering = |num_envs| {
        let spec = RunSpec {
            algo: "dqn".to_string(),
            env: "cartpole".to_string(),
            seed: 0,
            iterations: 1,
            num_envs,
            shown_lanes: 1,
            measure: false,
        };
        let launch = ResidentDispatch::DqnCartpole
            .launch(&spec)
            .expect("DQN snapshot launch should build");
        memory::memory_preflight(
            &launch,
            EnvironmentDimensions {
                observation: 4,
                action: 2,
            },
            None,
            AdapterLimits {
                max_buffer_size: u64::MAX,
                max_storage_buffer_binding_size: u64::MAX,
            },
            RetainedCurveCapacities {
                session: 0,
                backend: 0,
            },
        )
        .expect("stock DQN launch must fit")
        .rendering_transient_bytes
    };
    assert_eq!(
        rendering(64) - rendering(8),
        (64 - 8) * 4 * 2 * 4,
        "each additional rendered snapshot lane must be charged"
    );
    assert_eq!(
        rendering(256),
        rendering(64),
        "snapshots stop at MAX_SHOWN_LANES"
    );
}

#[wasm_bindgen_test]
fn planner_peak_and_safety_reserve_are_included() {
    let discrete_spec = RunSpec {
        algo: "tdmpc2".to_string(),
        env: "cartpole".to_string(),
        seed: 0,
        iterations: 1,
        num_envs: 128,
        shown_lanes: 8,
        measure: false,
    };
    let discrete = ResidentDispatch::TdMpc2Cartpole
        .launch(&discrete_spec)
        .expect("TD-MPC2 CartPole launch should build");
    let limits = AdapterLimits {
        max_buffer_size: u64::MAX,
        max_storage_buffer_binding_size: u64::MAX,
    };
    let no_retained_curves = RetainedCurveCapacities {
        session: 0,
        backend: 0,
    };
    let discrete_estimate = memory::memory_preflight(
        &discrete,
        EnvironmentDimensions {
            observation: 4,
            action: 2,
        },
        None,
        limits,
        no_retained_curves,
    )
    .expect("stock discrete TD-MPC2 launch must fit");
    assert!(
        discrete_estimate.planner_table_bytes > 0,
        "discrete TD-MPC2 must include its planner table"
    );
    assert!(
        discrete_estimate.planner_transient_bytes > discrete_estimate.collection_transient_bytes,
        "discrete TD-MPC2 planner peak must exceed collection scratch"
    );
    assert_eq!(
        discrete_estimate.reserve_bytes,
        discrete_estimate.estimated_peak_bytes.div_ceil(4),
        "safety reserve must equal one quarter of the estimated peak"
    );

    let continuous_spec = RunSpec {
        env: "pendulum".to_string(),
        ..discrete_spec
    };
    let continuous = ResidentDispatch::TdMpc2Pendulum
        .launch(&continuous_spec)
        .expect("TD-MPC2 Pendulum launch should build");
    let continuous_estimate = memory::memory_preflight(
        &continuous,
        EnvironmentDimensions {
            observation: 3,
            action: 1,
        },
        None,
        limits,
        no_retained_curves,
    )
    .expect("stock continuous TD-MPC2 launch must fit");
    assert!(
        continuous_estimate.planner_transient_bytes
            > continuous_estimate.collection_transient_bytes,
        "continuous TD-MPC2 planner peak must exceed collection scratch"
    );
    assert!(
        continuous_estimate.evaluation_transient_bytes
            >= continuous_estimate.planner_transient_bytes
                - continuous_estimate.collection_transient_bytes,
        "evaluation transient must include planner excess above collection"
    );
}

#[wasm_bindgen_test]
fn adapter_per_buffer_limit_is_enforced_before_allocation() {
    let ready = super::test_ready(4096, 2048);
    let mut backend = GpuBackend::new(Some(ready));
    backend.start(&RunSpec {
        algo: "dreamer".to_string(),
        env: "cartpole".to_string(),
        seed: 0,
        iterations: 1,
        num_envs: 64,
        shown_lanes: 1,
        measure: false,
    });
    backend.tick(&egui::Context::default(), 1.0, 1);
    assert!(
        backend
            .error()
            .expect("adapter refusal must surface")
            .contains("single-allocation limit"),
        "adapter per-buffer refusal must identify the single-allocation limit"
    );
    assert_eq!(
        backend.session.borrow().allocations,
        0,
        "adapter refusal must precede allocation"
    );
    assert_eq!(
        backend.session.borrow().tasks_spawned,
        0,
        "adapter refusal must precede task spawn"
    );
}

#[wasm_bindgen_test]
fn oversized_browser_numbers_spawn_nothing() {
    let ready = super::test_ready(u64::MAX, u64::MAX);
    let base = RunSpec {
        algo: "reinforce".to_string(),
        env: "cartpole".to_string(),
        seed: 0,
        iterations: 1,
        num_envs: 1,
        shown_lanes: 1,
        measure: false,
    };
    for spec in [
        RunSpec {
            iterations: MAX_ITERATIONS + 1,
            ..base.clone()
        },
        RunSpec {
            num_envs: MAX_NUM_ENVS + 1,
            ..base.clone()
        },
        RunSpec {
            shown_lanes: MAX_SHOWN_LANES + 1,
            ..base
        },
    ] {
        let mut backend = GpuBackend::new(Some(ready.clone()));
        backend.start(&spec);
        backend.tick(&egui::Context::default(), 1.0, 1);
        assert!(
            backend.error().is_some(),
            "out-of-range browser value must be reported"
        );
        assert_eq!(
            backend.session.borrow().allocations,
            0,
            "out-of-range browser value must allocate nothing"
        );
        assert_eq!(
            backend.session.borrow().tasks_spawned,
            0,
            "out-of-range browser value must spawn no tasks"
        );
    }
}

#[wasm_bindgen_test]
fn core_runtime_contention_spawns_nothing() {
    let lease = oniro::try_acquire_runtime_lease().expect("test owns core runtime");
    let mut backend = GpuBackend::new(Some(super::test_ready(u64::MAX, u64::MAX)));
    backend.start(&RunSpec {
        algo: "reinforce".to_string(),
        env: "cartpole".to_string(),
        seed: 0,
        iterations: 1,
        num_envs: 1,
        shown_lanes: 1,
        measure: false,
    });
    backend.tick(&egui::Context::default(), 1.0, 1);
    assert!(
        backend
            .error()
            .expect("busy refusal must surface")
            .contains("runtime is busy"),
        "core runtime contention must be reported"
    );
    assert_eq!(
        backend.session.borrow().allocations,
        0,
        "busy runtime refusal must allocate nothing"
    );
    assert_eq!(
        backend.session.borrow().tasks_spawned,
        0,
        "busy runtime refusal must spawn no tasks"
    );
    drop(lease);
}

/// Verify core and host lifecycle signals arrive through one console bridge.
///
/// It has to be one test, and it has to be LAST in the module: `log`'s logger slot and
/// `tracing`'s subscriber slot are both write-once per process, `wasm-bindgen-test` runs the
/// whole module in one instance, and installing a capturing console earlier would make every
/// preceding test's output part of this one's evidence.
#[wasm_bindgen_test]
async fn the_gpu_host_observes_core_and_host_signals_through_one_bridge() {
    log::set_logger(&CAPTURING_CONSOLE).expect("this module owns the log facade");
    log::set_max_level(log::LevelFilter::Trace);

    // --- CORE signal, and NO DUPLICATE SUBSCRIBERS, measured rather than assumed. ----------
    // One admission refusal with no bridge, one with the bridge in place: the delta must be
    // exactly one delivery, so the bridge ADDS a path and never doubles an existing one.
    super::provoke_one_admission_refusal();
    let unbridged = super::console_count("oniro::runtime", "run admission refused");

    assert!(
        observability::install_console_bridge(),
        "the binary's bridge must install"
    );
    assert!(
        !observability::install_console_bridge(),
        "a second install must be refused: exactly one subscriber per binary"
    );

    super::provoke_one_admission_refusal();
    assert_eq!(
        super::console_count("oniro::runtime", "run admission refused") - unbridged,
        1,
        "one bridge must deliver each core signal exactly once \
             (unbridged baseline was {unbridged}): {:?}",
        super::console()
    );

    // --- HOST signal: a device-less page refuses before any allocation. ---
    let mut deviceless = GpuBackend::new(None);
    deviceless.start(&super::test_spec(1));
    deviceless.tick(&egui::Context::default(), 1.0, 1);
    assert!(
        super::console_has("oniro_web_gpu::backend", "run refused"),
        "a refused run must reach the console: {:?}",
        super::console()
    );

    // --- HOST signals: launch, restart, cancellation, terminal. ---
    let calls = Rc::new(Cell::new(0));
    let mut backend = GpuBackend::new(Some(super::test_ready(u64::MAX, u64::MAX)))
        .with_resident_dispatcher(super::cancelling_dispatcher(calls));
    backend.start(&super::test_spec(2));
    backend.tick(&egui::Context::default(), 1.0, 1);
    // A second start while the first owner is live is this tier's restart.
    backend.start(&super::test_spec(3));
    super::wait_for_terminal(&backend.session).await;
    backend.tick(&egui::Context::default(), 1.0, 1);
    backend.stop();
    super::wait_for_terminal(&backend.session).await;
    backend.tick(&egui::Context::default(), 1.0, 1);
    backend.reset();

    for needle in [
        // The admitted memory-preflight estimate for `test_spec(2)`, which passes
        // budget.
        "memory preflight admitted",
        "run launched",
        "run restart requested",
        "run cancelled",
        "run terminal",
    ] {
        assert!(
            super::console_has("oniro_web_gpu::backend", needle),
            "the GPU host must report {needle:?} to the console: {:?}",
            super::console()
        );
    }
}
