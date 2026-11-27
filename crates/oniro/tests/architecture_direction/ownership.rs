#[test]
fn action_space_dependencies_point_only_downward() {
    let code = SPACE
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n");
    for family in [
        "crate::ppo",
        "crate::reinforce_continuous",
        "crate::sac",
        "crate::sac_continuous",
        "crate::tdmpc2",
        "crate::tdmpc2_continuous",
    ] {
        assert!(
            !code.contains(family),
            "space.rs must not depend upward on {family}"
        );
    }
}

#[test]
fn smoothness_facade_keeps_event_and_window_owners_separate() {
    for item in [
        "split_evaluation_events(",
        "merge_interval_events(",
        "struct EpisodeRecord",
    ] {
        assert!(
            TOOLKIT_SMOOTHNESS_EVENTS.contains(item),
            "events.rs owns {item}"
        );
        assert!(
            !TOOLKIT_SMOOTHNESS.contains(item),
            "facade does not define {item}"
        );
    }
    for item in [
        "const MAX_DECISIONS: usize = 256;",
        "const MAX_SCALARS:",
        "const MAX_LANES:",
        "const MAX_TOTAL_SCALARS:",
        "fn invalid_window(",
        "fn validate_bounds(",
        "fn measure_window(",
        "fn spectral_smoothness(",
    ] {
        assert!(
            TOOLKIT_SMOOTHNESS_WINDOW.contains(item),
            "window.rs owns {item}"
        );
        assert!(
            !TOOLKIT_SMOOTHNESS.contains(item),
            "facade does not define {item}"
        );
    }
    for item in [
        "pub(crate) use collect::",
        "pub(crate) use events::",
        "pub(crate) use window::",
    ] {
        assert!(TOOLKIT_SMOOTHNESS.contains(item), "facade keeps {item}");
    }
}

#[test]
fn shared_q_ensemble_is_owned_by_the_toolkit() {
    assert!(TOOLKIT_NETS.contains("pub struct QEnsemble"));
    assert!(!TDMPC2_MODEL.contains("pub struct QEnsemble"));
}

#[test]
fn every_tdmpc2_face_uses_the_shared_weighted_objective() {
    for (name, source) in [
        ("cpu discrete", TDMPC2),
        ("cpu continuous", TDMPC2_CONTINUOUS),
        ("resident discrete", RESIDENT_TDMPC2),
        ("resident continuous", RESIDENT_TDMPC2_CONTINUOUS),
    ] {
        assert_eq!(
            source.matches("tdmpc2_weighted_loss(").count(),
            1,
            "{name} must assemble its model loss exactly once through the shared objective"
        );
    }
}

#[test]
fn tdmpc2_registry_adapter_has_its_own_owner() {
    let registry_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/tdmpc2/registry.rs");
    let registry = fs::read_to_string(&registry_path)
        .unwrap_or_else(|error| panic!("expected {} to exist: {error}", registry_path.display()));

    let facade = production(TDMPC2_FACADE);
    let registry = production(&registry);
    for owned in [
        "fn tdmpc2_config(",
        "struct Tdmpc2Algo;",
        "impl Algo for Tdmpc2Algo",
    ] {
        assert_eq!(
            registry.matches(owned).count(),
            1,
            "src/tdmpc2/registry.rs must own `{owned}` exactly once"
        );
        assert!(
            !facade.contains(owned),
            "src/tdmpc2.rs must not retain `{owned}`"
        );
    }

    assert!(
        facade.lines().count() < 300,
        "src/tdmpc2.rs production facade must stay below 300 lines after the ownership split; found {}",
        facade.lines().count()
    );
}

#[test]
fn reinforce_facade_leaves_have_their_own_owners() {
    assert_owned(
        "reinforce.rs",
        REINFORCE,
        "reinforce/trainer.rs",
        REINFORCE_TRAINER,
        &[
            "pub struct ReinforceConfig",
            "pub struct ReinforceOutcome",
            "pub fn train_reinforce<",
            "pub(crate) struct ReinforceGen<",
            "pub(crate) fn reinforce_run_gen<",
        ],
    );
    assert_owned(
        "reinforce.rs",
        REINFORCE,
        "reinforce/managed.rs",
        REINFORCE_MANAGED,
        &[
            "pub fn run_reinforce<",
            "pub fn eval_reinforce<",
            "pub(crate) fn run_reinforce_gen_from<",
        ],
    );
    assert_owned(
        "reinforce.rs",
        REINFORCE,
        "reinforce/registry.rs",
        REINFORCE_REGISTRY,
        &["struct ReinforceAlgo;", "impl Algo for ReinforceAlgo"],
    );
    assert_owned(
        "reinforce.rs",
        REINFORCE,
        "reinforce/collection.rs",
        REINFORCE_COLLECTION,
        &[
            "pub struct PolicySnapshot",
            "impl Policy for PolicySnapshot",
        ],
    );
}

#[test]
fn reinforce_stepper_has_its_own_owner() {
    assert_owned(
        "reinforce.rs",
        REINFORCE,
        "reinforce/reinforce_step_trainer.rs",
        REINFORCE_STEP_TRAINER,
        &[
            "pub(super) struct ReinforceStepTrainer",
            "enum ReinforceCollection",
            "impl StepTrainer for ReinforceStepTrainer",
        ],
    );
}

#[test]
fn ppo_facade_leaves_have_their_own_owners() {
    assert_owned(
        "ppo.rs",
        PPO,
        "ppo/ppo_config.rs",
        PPO_CONFIG,
        &["pub struct PpoConfig", "pub struct PpoOutcome"],
    );
    // The PPO nets are aliases of the shared `AcNet`, owned beside it so the resident tier never
    // imports them through the CPU trainer.
    assert_owned(
        "ppo.rs",
        PPO,
        "space.rs",
        SPACE,
        &[
            "pub(crate) type ActorCritic = ",
            "pub(crate) type ActorCriticC = ",
        ],
    );
    assert_owned(
        "ppo.rs",
        PPO,
        "ppo/trainer.rs",
        PPO_TRAINER,
        &[
            "pub(crate) struct Ppo<",
            "pub(crate) fn ppo_run<",
            "pub(crate) fn ppo_run_measured<",
            "pub(crate) struct PpoPopulationState<",
            "pub fn train_ppo<",
            "pub(crate) fn run_ppo_generic<",
            "pub fn run_ppo<",
            "pub(crate) fn eval_ppo_generic<",
            "pub fn eval_ppo<",
        ],
    );
    assert_owned(
        "ppo.rs",
        PPO,
        "ppo/ppo_step_trainer.rs",
        PPO_STEP_TRAINER,
        &[
            "pub(super) struct PpoStepTrainer",
            "impl StepTrainer for PpoStepTrainer",
        ],
    );
    assert_owned(
        "ppo.rs",
        PPO,
        "ppo/registry.rs",
        PPO_REGISTRY,
        &[
            "pub(crate) fn ppo_config(",
            "struct PpoAlgo;",
            "impl Algo for PpoAlgo",
        ],
    );
}

#[test]
fn sac_facade_leaves_have_their_own_owners() {
    assert_owned(
        "sac_continuous.rs",
        SAC_CONTINUOUS,
        "sac_continuous/sac_config.rs",
        SAC_CONFIG,
        &["pub struct SacConfig", "pub(crate) fn sac_config("],
    );
    assert_owned(
        "sac_continuous.rs",
        SAC_CONTINUOUS,
        "sac_continuous/trainer.rs",
        SAC_TRAINER,
        &[
            "pub struct SacOutcome",
            "pub(crate) struct Sac<",
            "pub(crate) struct SacReplay",
            "pub(crate) struct SacPopulationState<",
            "pub(crate) fn sac_run<",
            "pub(crate) fn run_sac_generic<",
            "pub(crate) fn eval_sac_generic<",
            "pub fn train_sac_continuous<",
            "pub fn run_sac_continuous<",
            "pub fn eval_sac_continuous<",
        ],
    );
    assert_owned(
        "sac_continuous.rs",
        SAC_CONTINUOUS,
        "sac_continuous/sac_continuous_step_trainer.rs",
        SAC_STEP_TRAINER,
        &[
            "pub(super) struct SacContinuousStepTrainer",
            "impl StepTrainer for SacContinuousStepTrainer",
            "pub(crate) fn sac_continuous_step_trainer(",
            "pub(crate) fn sac_continuous_step_trainer_with_policy(",
        ],
    );
}

#[test]
fn dreamer_agent_facade_leaves_have_their_own_owners() {
    assert_owned(
        "world_model/agent.rs",
        DREAMER_FACADE,
        "world_model/agent/dreamer_config.rs",
        DREAMER_CONFIG,
        &[
            "pub struct DreamerConfig",
            "impl Default for DreamerConfig",
            "impl DreamerConfig",
        ],
    );
    assert_owned(
        "world_model/agent.rs",
        DREAMER_FACADE,
        "world_model/agent/dreamer.rs",
        DREAMER_AGENT,
        &[
            "pub(crate) struct Dreamer",
            "pub struct DreamerOutcome",
            "pub struct RunStability",
            "pub fn run_stability(",
            "impl RoundUpdate for Dreamer",
        ],
    );
}

#[test]
fn continuous_dreamer_facade_leaves_have_their_own_owners() {
    assert_owned(
        "world_model/continuous.rs",
        DREAMER_CONTINUOUS_FACADE,
        "world_model/continuous/dreamer_continuous.rs",
        DREAMER_CONTINUOUS_AGENT,
        &[
            "struct DreamerContinuous",
            "impl RoundUpdate for DreamerContinuous",
            "impl<E: ContinuousEnv> RoundLoop<E> for DreamerContinuous",
        ],
    );
    assert_owned(
        "world_model/continuous.rs",
        DREAMER_CONTINUOUS_FACADE,
        "world_model/continuous/behaviour.rs",
        DREAMER_CONTINUOUS_BEHAVIOUR,
        &[
            "fn behaviour_losses_continuous(",
            "fn behaviour_losses_continuous_pathwise(",
            "fn twohot_scalar_ontape(",
            "fn value_scalar_ontape(",
        ],
    );
    assert_owned(
        "world_model/continuous.rs",
        DREAMER_CONTINUOUS_FACADE,
        "world_model/continuous/entry.rs",
        DREAMER_CONTINUOUS_ENTRY,
        &[
            "fn dreamer_continuous_run<",
            "fn dreamer_continuous_run_measured<",
            "fn restore_full_state(",
            "fn run_dreamer_continuous<",
            "fn eval_dreamer_continuous<",
            "fn train_dreamer_continuous<",
            "fn dreamer_continuous_config(",
        ],
    );
    assert_owned(
        "world_model/continuous.rs",
        DREAMER_CONTINUOUS_FACADE,
        "world_model/continuous/continuous_step_face.rs",
        DREAMER_CONTINUOUS_STEP_FACE,
        &[
            "struct ContinuousStepFace",
            "fn dreamer_continuous_step_trainer(",
        ],
    );
    assert_eq!(
        DREAMER_CONTINUOUS_COLLECTION
            .matches("impl DreamerContinuous")
            .count(),
        1
    );
}

#[test]
fn cpu_step_trainers_share_one_progress_state() {
    assert!(DRIVER.contains("pub(crate) struct StepTrainerState"));
    for (name, source) in [
        ("ppo", PPO_STEP_TRAINER),
        ("sac continuous", SAC_STEP_TRAINER),
        ("reinforce", REINFORCE_STEP_TRAINER),
        ("tdmpc2", TDMPC2),
        ("tdmpc2 continuous", TDMPC2_CONTINUOUS),
        ("dreamer", DREAMER_STEPPER),
    ] {
        assert_eq!(
            source
                .matches("delegate_step_trainer_state!(progress);")
                .count(),
            1,
            "the {name} step trainer must take its progress accessors from StepTrainerState"
        );
        for accessor in [
            "fn finished(&self)",
            "fn mean_returns(&self)",
            "fn take_smoothness_event(",
        ] {
            assert!(
                !source.contains(accessor),
                "the {name} step trainer must not re-implement `{accessor}`"
            );
        }
    }
}

#[test]
fn resident_shared_implementations_have_leaf_owners() {
    for (name, owner, items) in [
        (
            "wedge/bridge.rs",
            RESIDENT_BRIDGE,
            &["fn bridge_lease<", "fn action_lease(", "fn wgpu_client("][..],
        ),
        (
            "wedge/device_ring.rs",
            RESIDENT_RING,
            &[
                "struct RingCore {",
                "struct DeviceRing {",
                "struct ContinuousDeviceRing {",
            ][..],
        ),
        (
            "wedge/metrics.rs",
            RESIDENT_METRICS,
            &[
                "static MEASURE:",
                "fn set_measuring(",
                "fn episode_returns_from(",
            ][..],
        ),
        (
            "wedge/checkpoint.rs",
            RESIDENT_CHECKPOINT,
            &["fn save_full_state<", "fn load_full_state<"][..],
        ),
    ] {
        assert_owned("wedge/mod.rs", RESIDENT_SHARED, name, owner, items);
    }
}

#[test]
fn resident_bodies_share_the_eval_cadence_masks_and_policy_loss() {
    let shared = production(RESIDENT_SHARED);
    let training = production(RESIDENT_TRAINING_SUPPORT);
    for (rule, marker) in [
        (
            "alive-prefix boundary",
            "(term_k + first_k).clamp(0.0, 1.0)",
        ),
        ("REINFORCE loss", "log_softmax(logits, 1)"),
    ] {
        assert_eq!(
            training.matches(marker).count(),
            1,
            "wedge/training_support.rs must own the {rule} exactly once"
        );
        assert_eq!(
            shared.matches(marker).count(),
            0,
            "wedge/mod.rs must only re-export the shared {rule}"
        );
    }
    for owner in ["AlivePrefix", "reinforce_policy_loss"] {
        assert!(
            training.contains(owner),
            "wedge/training_support.rs must define {owner}"
        );
        assert!(
            !shared.contains(&format!("{owner} {{")),
            "wedge/mod.rs must not define {owner}"
        );
    }
    assert!(
        shared.contains("pub(crate) use crate::round_loop::eval_due;"),
        "wedge/mod.rs must re-export the model-based eval cadence, `round_loop::eval_due`"
    );
    assert!(
        !training.contains("fn eval_due") && !shared.contains("fn eval_due"),
        "the resident tier must not restate the eval cadence"
    );
}

#[test]
fn resident_dqn_facade_has_config_and_trainer_owners() {
    let dqn_facade = production(RESIDENT_DQN);
    let dqn_config = production(RESIDENT_DQN_CONFIG);
    let dqn_trainer = production(RESIDENT_DQN_TRAINER);
    assert!(
        dqn_facade.contains("mod dqn_config;"),
        "DQN facade declares config leaf"
    );
    assert!(
        dqn_facade.contains("mod trainer;"),
        "DQN facade declares trainer leaf"
    );
    assert!(
        !dqn_facade.contains("for iteration in 0..config.iterations"),
        "DQN facade has no execution body"
    );
    assert_eq!(
        dqn_config.matches("pub struct DqnConfig").count(),
        1,
        "config leaf owns DqnConfig"
    );
    assert_eq!(
        dqn_config
            .matches("fn validate_dqn_resident_config")
            .count(),
        1,
        "config leaf owns validation"
    );
    assert_eq!(
        dqn_trainer
            .matches("for iteration in 0..config.iterations")
            .count(),
        1,
        "trainer leaf owns the one execution body"
    );
}

#[test]
fn managed_run_and_runtime_facades_keep_unique_owners() {
    // The ambient hub and every seam trainers tick live below the run layer;
    // `run/observer.rs` only builds the run's adapters and installs them.
    let hub = [
        "static OBSERVER",
        "struct ObserverHub",
        "fn install_observer_hub(",
        "fn curve_tick(",
        "fn checkpoint_after_events<",
    ];
    assert_owned(
        "run.rs",
        RUN_FACADE,
        "toolkit/progress.rs",
        TOOLKIT_PROGRESS,
        &hub,
    );
    assert_owned(
        "run/observer.rs",
        RUN_OBSERVER,
        "toolkit/progress.rs",
        TOOLKIT_PROGRESS,
        &hub,
    );
    assert_owned(
        "run.rs",
        RUN_FACADE,
        "run/observer.rs",
        RUN_OBSERVER,
        &[
            "struct IterationHookObserver",
            "fn install_run_observers(",
            "fn live_config_for_run(",
        ],
    );
    assert_owned(
        "run.rs",
        RUN_FACADE,
        "run/training.rs",
        RUN_TRAINING,
        &["fn run_training_impl(", "fn run_training_inner("],
    );
    assert_owned(
        "run.rs",
        RUN_FACADE,
        "run/evaluation.rs",
        RUN_EVALUATION,
        &[
            "fn evaluate_impl(",
            "fn policy_export_inputs(",
            "fn evaluate_inner(",
            "fn mean_eval_return(",
        ],
    );
    assert_owned(
        "runtime.rs",
        RUNTIME_FACADE,
        "runtime/runtime_lease.rs",
        RUNTIME_LEASE,
        &["static RUNTIME_LEASED", "pub(crate) struct RuntimeLease;"],
    );
    assert_owned(
        "runtime.rs",
        RUNTIME_FACADE,
        "runtime/leased_step_trainer.rs",
        LEASED_STEP_TRAINER,
        &[
            "pub(crate) struct LeasedStepTrainer",
            "fn step(&mut self)",
            "fn display_step(&mut self",
        ],
    );
}

#[test]
fn resident_families_consume_shared_training_rules() {
    for (name, source, bodies) in [
        ("sac", RESIDENT_SAC, 2),
        ("dqn", RESIDENT_DQN_TRAINER, 1),
        ("pixel", RESIDENT_PIXEL, 1),
        ("tdmpc2", RESIDENT_TDMPC2, 1),
        ("tdmpc2_continuous", RESIDENT_TDMPC2_CONTINUOUS, 1),
        ("dreamer", RESIDENT_DREAMER, 1),
        ("dreamer_continuous", RESIDENT_DREAMER_CONTINUOUS, 1),
    ] {
        let code = production(source);
        let cadence = if name == "dqn" {
            "super::super::eval_due(config.eval_every, iteration, config.iterations)"
        } else if name == "sac" {
            "eval_due(config.eval_every, iteration, config.iterations)"
        } else if name == "tdmpc2_continuous" {
            "wedge::eval_due(config.eval_every, iteration, config.iterations)"
        } else {
            "super::eval_due(config.eval_every, iteration, config.iterations)"
        };
        assert_eq!(
            code.matches(cadence).count(),
            bodies,
            "every resident {name} body must take its eval cadence from the shared `eval_due`"
        );
        for restated in [
            "% config.eval_every == 0",
            "is_multiple_of(config.eval_every)",
        ] {
            assert!(
                !code.contains(restated),
                "resident {name} restates the eval cadence"
            );
        }
    }

    for (name, source) in [
        ("tdmpc2", RESIDENT_TDMPC2),
        ("tdmpc2_continuous", RESIDENT_TDMPC2_CONTINUOUS),
        ("dreamer", RESIDENT_DREAMER),
        ("dreamer_continuous", RESIDENT_DREAMER_CONTINUOUS),
    ] {
        let code = production(source);
        assert_eq!(
            code.matches("AlivePrefix::new(").count(),
            1,
            "the resident {name} update must build its window mask from `wedge::AlivePrefix`"
        );
        assert!(
            !code.contains("(term_k + first_k).clamp("),
            "resident {name} restates the alive-prefix boundary"
        );
    }
    for (name, source, owned) in [
        ("tdmpc2", RESIDENT_TDMPC2, 1),
        ("tdmpc2_continuous", RESIDENT_TDMPC2_CONTINUOUS, 0),
    ] {
        assert_eq!(
            production(source).matches("let cmask = (valid").count(),
            owned,
            "the TD-MPC2 step masks live once, in the discrete resident's `window_step_masks` \
             ({name})"
        );
    }

    for (name, source) in [("reinforce", RESIDENT_REINFORCE), ("pixel", RESIDENT_PIXEL)] {
        let code = production(source);
        assert_eq!(
            code.matches("super::reinforce_policy_loss(").count(),
            1,
            "the resident {name} REINFORCE update must use the shared policy loss"
        );
        assert!(
            !code.contains("log_softmax("),
            "resident {name} restates the REINFORCE loss"
        );
    }
}

#[test]
fn resident_ppo_bodies_live_in_their_action_kind_children() {
    let facade = production(RESIDENT_PPO);
    assert!(
        facade.contains("\nmod continuous;\nmod discrete;\n"),
        "wedge/ppo.rs must declare its private body children"
    );
    for (owner_name, owner, body) in [
        (
            "wedge/ppo/discrete.rs",
            RESIDENT_PPO_DISCRETE,
            "ppo_resident_body",
        ),
        (
            "wedge/ppo/continuous.rs",
            RESIDENT_PPO_CONTINUOUS,
            "ppo_resident_continuous_body",
        ),
    ] {
        let definition = format!("pub(in crate::wedge::ppo) async fn {body}<");
        assert_owned(
            "wedge/ppo.rs",
            RESIDENT_PPO,
            owner_name,
            owner,
            &[definition.as_str()],
        );
        assert!(
            !facade.contains(&format!("async fn {body}<")),
            "wedge/ppo.rs must not keep a second {body}"
        );
        assert_eq!(
            production(RESIDENT_PPO_TRAINER)
                .matches(&format!("{body}::<"))
                .count(),
            2,
            "the native and browser adapters in wedge/ppo/trainer.rs must both delegate to {owner_name}"
        );
        for entry in [
            "RuntimeContext::",
            "pub fn ",
            "pub async fn ",
            "pub(crate) ",
        ] {
            assert!(
                !production(owner).contains(entry),
                "{owner_name} is a private body: entry points and admission stay in \
                 wedge/ppo/trainer.rs (found `{entry}`)"
            );
        }
    }
    for item in [
        "fn validate_resident_discrete_config<",
        "fn validate_resident_continuous_config<",
        "pub fn train_ppo_resident(",
        "pub fn run_ppo_resident(",
        "pub fn eval_ppo_resident(",
        "pub async fn train_ppo_resident_browser(",
        "pub fn train_ppo_resident_continuous<",
        "pub fn run_ppo_resident_continuous<",
        "pub fn eval_ppo_resident_continuous<",
    ] {
        assert_owned(
            "wedge/ppo.rs",
            RESIDENT_PPO,
            "wedge/ppo/trainer.rs",
            RESIDENT_PPO_TRAINER,
            &[item],
        );
    }
}

#[test]
fn cpu_browser_backend_is_a_facade_over_three_private_owners() {
    let facade = production(CPU_BROWSER_BACKEND);
    let parent = production(CPU_BROWSER_FACADE);
    assert!(parent.contains("mod cpu_backend;"));
    assert!(parent.contains("mod display;"));
    assert!(parent.contains("mod memory;"));
    assert!(parent.contains("pub use cpu_backend::CpuBackend;"));
    assert_owned(
        "oniro_web backend.rs",
        CPU_BROWSER_FACADE,
        "oniro_web backend/cpu_backend.rs",
        CPU_BROWSER_BACKEND,
        &[
            "pub struct CpuBackend {",
            "impl PlaygroundBackend for CpuBackend {",
        ],
    );
    assert_owned(
        "oniro_web backend/cpu_backend.rs",
        CPU_BROWSER_BACKEND,
        "oniro_web backend/memory.rs",
        CPU_BROWSER_MEMORY,
        &[
            "pub(super) const WASM_MEMORY_BUDGET_BYTES:",
            "const MAX_SINGLE_ALLOCATION_BYTES:",
            "pub(super) enum MemoryPreflightError {",
            "enum PlannerShape {",
            "struct CostModel {",
            "fn cost_model(",
            "pub(super) fn memory_preflight(",
            "pub(super) fn memory_preflight_with_smoothness(",
            "pub(super) fn env_dimensions(",
        ],
    );
    assert_owned(
        "oniro_web backend/cpu_backend.rs",
        CPU_BROWSER_BACKEND,
        "oniro_web backend/display.rs",
        CPU_BROWSER_DISPLAY,
        &[
            "pub(super) enum DisplayContractError {",
            "pub(super) fn validate_display_rows(",
            "pub(super) fn requested_display_steps(",
            "pub(super) fn advance_display_with_budget(",
        ],
    );
    for delegation in [
        "memory_preflight(",
        "memory_preflight_with_smoothness(",
        "env_dimensions(",
        "requested_display_steps(",
        "advance_display_with_budget(",
    ] {
        assert!(
            facade.contains(delegation),
            "oniro_web backend/cpu_backend.rs must delegate `{delegation}` to its child"
        );
    }
    for kept in [
        "pub struct CpuBackend {",
        "impl PlaygroundBackend for CpuBackend {",
        "fn memory_preflight_error(",
    ] {
        assert_eq!(
            facade.matches(kept).count(),
            1,
            "oniro_web backend/cpu_backend.rs keeps the session `{kept}`"
        );
    }
}

#[test]
fn gpu_browser_backend_is_a_facade_over_three_private_owners() {
    let facade = production(GPU_BROWSER_BACKEND);
    let parent = production(GPU_BROWSER_FACADE);
    assert!(parent.contains("mod gpu_backend;"));
    assert!(parent.contains("mod memory;"));
    assert!(parent.contains("mod session;"));
    assert!(parent.contains("pub use gpu_backend::GpuBackend;"));
    assert_owned(
        "oniro_web_gpu backend.rs",
        GPU_BROWSER_FACADE,
        "oniro_web_gpu backend/gpu_backend.rs",
        GPU_BROWSER_BACKEND,
        &[
            "pub struct GpuBackend {",
            "impl PlaygroundBackend for GpuBackend {",
        ],
    );
    assert_owned(
        "oniro_web_gpu backend/gpu_backend.rs",
        GPU_BROWSER_BACKEND,
        "oniro_web_gpu backend/session.rs",
        GPU_BROWSER_SESSION,
        &[
            "pub(super) enum TerminalOutcome {",
            "type MeasurementReporter =",
            "pub(super) enum TaskTermination {",
            "pub(super) struct TaskSignal {",
            "static ACTIVE_PANIC_SIGNALS:",
            "fn install_task_panic_hook(",
            "pub(super) struct ActiveTask {",
            "enum OwnerState {",
            "pub(super) struct Session {",
            "impl Session {",
            "fn validate_gpu_telemetry(",
            "pub(super) fn admitted_measurement_callback(",
            "fn emit_measurement_record(",
            "pub(super) fn session_hooks(",
            "pub(super) struct TerminalGuard {",
            "impl Drop for TerminalGuard {",
            "pub(super) async fn run_guarded<",
            "pub(super) fn spawn_guarded<",
        ],
    );
    assert_owned(
        "oniro_web_gpu backend/gpu_backend.rs",
        GPU_BROWSER_BACKEND,
        "oniro_web_gpu backend/memory.rs",
        GPU_BROWSER_MEMORY,
        &[
            "pub(super) enum MemoryPreflightError {",
            "pub(super) fn memory_preflight(",
            "pub(super) fn memory_preflight_with_smoothness(",
            "pub(super) struct PreparedLaunch {",
            "pub(super) fn prepare_launch(",
            "pub(super) fn preflight_error(",
        ],
    );
    for delegation in [
        "Session::default()",
        "session_hooks(",
        "spawn_guarded(",
        "TerminalGuard::new(",
        "prepare_launch(",
        "preflight_error(",
    ] {
        assert!(
            facade.contains(delegation),
            "oniro_web_gpu backend/gpu_backend.rs must delegate `{delegation}` to its child"
        );
    }
    for kept in [
        "pub struct GpuBackend {",
        "impl PlaygroundBackend for GpuBackend {",
    ] {
        assert_eq!(
            facade.matches(kept).count(),
            1,
            "oniro_web_gpu backend/gpu_backend.rs keeps `{kept}`"
        );
    }
    // The browser observability tests match the facade's log target, so the moved session
    // signals pin it explicitly instead of inheriting `oniro_web_gpu::backend::session`.
    let session = production(GPU_BROWSER_SESSION);
    assert_eq!(
        session.matches("log::").count(),
        session
            .matches("target: \"oniro_web_gpu::backend\",")
            .count(),
        "every oniro_web_gpu backend/session.rs console signal keeps the facade's log target"
    );
}

/// Module moves must not rename targets consumed by host log indexes and browser observers.
#[test]
fn moved_event_owners_keep_their_host_targets() {
    for (owner, source, logger, target) in [
        ("run/training.rs", RUN_TRAINING, "tracing::", "oniro::run"),
        (
            "run/evaluation.rs",
            RUN_EVALUATION,
            "tracing::",
            "oniro::run",
        ),
        (
            "wedge/dqn/trainer.rs",
            RESIDENT_DQN_TRAINER,
            "log::",
            "oniro::wedge::dqn",
        ),
        (
            "oniro_web backend",
            CPU_BROWSER_BACKEND,
            "log::",
            "oniro_web::backend",
        ),
        (
            "oniro_web_gpu backend",
            GPU_BROWSER_BACKEND,
            "log::",
            "oniro_web_gpu::backend",
        ),
    ] {
        let source = production(source);
        let sites = source.matches(logger).count();
        assert!(sites > 0, "{owner} must retain observable events");
        assert_eq!(
            sites,
            source.matches(&format!("target: \"{target}\",")).count(),
            "every event in {owner} must keep its original host target {target}"
        );
    }
}
