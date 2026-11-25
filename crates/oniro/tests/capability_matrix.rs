//! Cross-surface capability fixture: ONE frozen table of the registry's typed capability
//! data (families, action spaces, tiers, pixel, browser applicability, defaults, dimensions,
//! environments) that every surface — root orchestration, CLI, the CPU and GPU browser backends,
//! the config-schema surface, and Python metadata — is driven by. The browser backends read
//! exactly `list_algos` / `list_envs` / `resident_browser_entries` / the shared combination-reason
//! helpers and keep no tables of their own, so pinning those views here pins every surface at
//! once; the wasm-side legs (`oniro_web`/`oniro_web_gpu` backend tests) assert their pickers
//! consume these views verbatim, and `oniro_py` serializes them verbatim
//! (`tests/python_exports.rs`).
//!
//! Beyond the frozen values, this file keeps the DECLARED data accurate against behavior: the
//! per-family `web_spaces` declaration is swept against what `build_step_trainer` actually
//! accepts, declared env dimensions are compared to the real host envs, declared config-section
//! ownership is compared to the emitted schema surface, and both browser boundaries must return
//! the same structured reason for the same unsupported cause.
#![cfg(feature = "gymnasium")]

#[path = "support/serial.rs"]
mod serial;

#[cfg(feature = "gpu")]
use burn::tensor::{Device, DeviceKind};
use oniro::ActionKind;
use oniro::env::{Acrobot, CartPole, MountainCar, MountainCarContinuous, Pendulum, PointMass};

const D: ActionKind = ActionKind::Discrete;
const C: ActionKind = ActionKind::Continuous;

/// The frozen per-family capability table (sorted by name, exactly as `list_algos` returns it).
struct ExpectedAlgo {
    name: &'static str,
    allowed_environments: Option<&'static [&'static str]>,
    spaces: &'static [ActionKind],
    tiers: &'static [&'static str],
    supports: &'static [(ActionKind, &'static str)],
    pixel_supports: &'static [(ActionKind, &'static str)],
    web_spaces: &'static [ActionKind],
    config_sections: &'static [&'static str],
    config_sections_by_space: &'static [(ActionKind, &'static str)],
    /// `(iterations, default num_envs, max num_envs)` of the CPU browser stepper.
    cpu_defaults: (usize, usize, usize),
    resident_default_iterations: usize,
    /// `(env, kind, default lanes, obs_dim, action_dim)` in canonical order.
    resident_cells: &'static [(&'static str, ActionKind, usize, usize, usize)],
}

const EXPECTED_ALGOS: &[ExpectedAlgo] = &[
    ExpectedAlgo {
        name: "dqn",
        allowed_environments: None,
        spaces: &[D],
        tiers: &["gpu"],
        supports: &[(D, "gpu")],
        pixel_supports: &[(D, "gpu")],
        web_spaces: &[],
        // The family owns its `[dqn]` section.
        config_sections: &["dqn"],
        config_sections_by_space: &[(D, "dqn")],
        cpu_defaults: (0, 0, 0),
        resident_default_iterations: 200,
        resident_cells: &[("cartpole", D, 256, 4, 2)],
    },
    ExpectedAlgo {
        name: "dreamer",
        allowed_environments: None,
        spaces: &[D, C],
        tiers: &["cpu", "gpu"],
        supports: &[(D, "cpu"), (D, "gpu"), (C, "cpu"), (C, "gpu")],
        pixel_supports: &[(D, "cpu")],
        web_spaces: &[D, C],
        config_sections: &["dreamer", "world_model"],
        config_sections_by_space: &[(D, "dreamer"), (C, "dreamer")],
        cpu_defaults: (60, 1, 1),
        resident_default_iterations: 80,
        resident_cells: &[("cartpole", D, 64, 4, 2)],
    },
    ExpectedAlgo {
        name: "ppo",
        allowed_environments: None,
        spaces: &[D, C],
        tiers: &["cpu", "gpu"],
        supports: &[(D, "cpu"), (C, "cpu"), (D, "gpu"), (C, "gpu")],
        pixel_supports: &[],
        web_spaces: &[D],
        config_sections: &["ppo"],
        config_sections_by_space: &[(D, "ppo"), (C, "ppo")],
        cpu_defaults: (300, 4, 1024),
        resident_default_iterations: 120,
        resident_cells: &[("cartpole", D, 256, 4, 2), ("pendulum", C, 256, 3, 1)],
    },
    ExpectedAlgo {
        name: "q_learning",
        allowed_environments: Some(&["taxi"]),
        spaces: &[D],
        tiers: &["cpu"],
        supports: &[(D, "cpu")],
        pixel_supports: &[],
        web_spaces: &[],
        config_sections: &["q_learning"],
        config_sections_by_space: &[(D, "q_learning")],
        cpu_defaults: (0, 0, 0),
        resident_default_iterations: 0,
        resident_cells: &[],
    },
    ExpectedAlgo {
        name: "reinforce",
        allowed_environments: None,
        spaces: &[D, C],
        tiers: &["cpu", "gpu"],
        supports: &[(D, "cpu"), (C, "cpu"), (D, "gpu")],
        pixel_supports: &[(D, "gpu")],
        web_spaces: &[D],
        config_sections: &["reinforce_continuous"],
        config_sections_by_space: &[(C, "reinforce_continuous")],
        cpu_defaults: (200, 1, 10),
        resident_default_iterations: 200,
        resident_cells: &[("cartpole", D, 256, 4, 2)],
    },
    ExpectedAlgo {
        name: "sac",
        allowed_environments: None,
        spaces: &[D, C],
        tiers: &["cpu", "gpu"],
        supports: &[(D, "cpu"), (C, "cpu"), (D, "gpu"), (C, "gpu")],
        pixel_supports: &[],
        web_spaces: &[C],
        config_sections: &["sac"],
        config_sections_by_space: &[(D, "sac"), (C, "sac")],
        cpu_defaults: (5000, 4, 1024),
        resident_default_iterations: 800,
        resident_cells: &[
            ("cartpole", D, 256, 4, 2),
            ("pendulum", C, 256, 3, 1),
            ("mountaincarcontinuous", C, 256, 2, 1),
        ],
    },
    ExpectedAlgo {
        name: "tdmpc2",
        allowed_environments: None,
        spaces: &[D, C],
        tiers: &["cpu", "gpu"],
        supports: &[(D, "cpu"), (C, "cpu"), (D, "gpu"), (C, "gpu")],
        pixel_supports: &[(D, "cpu")],
        web_spaces: &[D, C],
        config_sections: &["tdmpc2", "tdmpc2_continuous"],
        config_sections_by_space: &[(D, "tdmpc2"), (C, "tdmpc2_continuous")],
        cpu_defaults: (100, 1, 1),
        resident_default_iterations: 60,
        resident_cells: &[
            ("cartpole", D, 64, 4, 2),
            ("pendulum", C, 64, 3, 1),
            ("mountaincarcontinuous", C, 64, 2, 1),
        ],
    },
];

/// The frozen env table, in the env table's canonical picker order:
/// `(name, kind, pixel_render, resident_state, (obs_dim, action_dim), solved_threshold)`.
#[expect(
    clippy::type_complexity,
    reason = "Return related values together because callers consume them as one result."
)]
const EXPECTED_ENVS: &[(&str, ActionKind, bool, bool, (usize, usize), Option<f32>)] = &[
    ("cartpole", D, true, true, (4, 2), Some(475.0)),
    ("flappy", D, true, false, (6, 2), None),
    ("mountaincar", D, false, false, (2, 3), Some(-110.0)),
    ("acrobot", D, false, false, (6, 3), Some(-100.0)),
    ("pendulum", C, false, true, (3, 1), Some(-200.0)),
    ("mountaincarcontinuous", C, false, true, (2, 1), Some(90.0)),
    // The third continuous env (2-dim action, per-dimension-differing bounds). resident_state is
    // true (native resident tier) but NO family declares a resident-BROWSER cell for it — browser
    // adoption is deferred. `solved_threshold` is None: no measured solve bar exists yet.
    ("pointmass", C, false, true, (4, 2), None),
    // Native host task, intentionally absent from the CPU browser roster.
    ("taxi", D, false, false, (4, 6), None),
    #[cfg(feature = "gymnasium_rapier")]
    ("lander", D, false, false, (9, 4), None),
    #[cfg(feature = "gymnasium_rapier")]
    ("pusher", C, false, false, (10, 2), None),
];

/// The public algorithm list is SORTED by family name, so every consumer (browser pickers, Python
/// `oniro.algos()`) inherits one deterministic roster order.
#[test]
fn public_algo_inventory_is_sorted_by_name() {
    let names: Vec<&str> = oniro::list_algos().iter().map(|a| a.name).collect();
    assert!(
        names.is_sorted(),
        "list_algos() must be sorted by family name: {names:?}"
    );
}

/// The one frozen family table: every capability/browser/default/dimension field of `list_algos`.
#[test]
fn the_capability_matrix_is_exactly_the_fixture() {
    let algos = oniro::list_algos();
    assert_eq!(
        algos.iter().map(|a| a.name).collect::<Vec<_>>(),
        EXPECTED_ALGOS.iter().map(|e| e.name).collect::<Vec<_>>(),
        "family roster/order drifted"
    );
    for (algo, expected) in algos.iter().zip(EXPECTED_ALGOS) {
        let name = expected.name;
        assert_eq!(
            algo.allowed_environments.as_deref(),
            expected.allowed_environments,
            "{name}: task allowlist"
        );
        assert_eq!(algo.spaces, expected.spaces, "{name}: spaces");
        assert_eq!(algo.tiers, expected.tiers, "{name}: tiers");
        assert_eq!(algo.supports, expected.supports, "{name}: supports pairs");
        assert_eq!(
            algo.pixel_supports, expected.pixel_supports,
            "{name}: exact static pixel support"
        );
        let expected_compiled: Vec<_> = expected
            .supports
            .iter()
            .copied()
            .filter(|(_, tier)| *tier == "cpu" || cfg!(feature = "wedge"))
            .collect();
        assert_eq!(
            algo.compiled_supports, expected_compiled,
            "{name}: executable support in this build"
        );
        let expected_compiled_pixel: Vec<_> = expected
            .pixel_supports
            .iter()
            .copied()
            .filter(|(_, tier)| *tier == "cpu" || cfg!(feature = "wedge"))
            .collect();
        assert_eq!(
            algo.compiled_pixel_supports, expected_compiled_pixel,
            "{name}: executable pixel support in this build"
        );
        assert_eq!(algo.web_spaces, expected.web_spaces, "{name}: web_spaces");
        assert_eq!(
            algo.web_enabled,
            !expected.web_spaces.is_empty(),
            "{name}: web_enabled must derive from web_spaces"
        );
        assert_eq!(
            algo.config_sections, expected.config_sections,
            "{name}: config_sections"
        );
        assert_eq!(
            algo.config_sections_by_space
                .iter()
                .map(|cell| (cell.action_kind, cell.section))
                .collect::<Vec<_>>(),
            expected.config_sections_by_space,
            "{name}: config_sections_by_space"
        );
        assert_eq!(
            (
                algo.browser_cpu_default_iterations,
                algo.browser_cpu_default_num_envs,
                algo.browser_cpu_max_num_envs
            ),
            expected.cpu_defaults,
            "{name}: CPU browser defaults"
        );
        assert_eq!(
            algo.browser_resident_default_iterations, expected.resident_default_iterations,
            "{name}: resident browser default iterations"
        );
        let cells: Vec<(&str, ActionKind, usize, usize, usize)> = algo
            .resident_browser_cells
            .iter()
            .map(|c| {
                (
                    c.env,
                    c.action_kind,
                    c.default_num_envs,
                    c.obs_dim,
                    c.action_dim,
                )
            })
            .collect();
        assert_eq!(cells, expected.resident_cells, "{name}: resident cells");
    }
}

/// The one frozen env table: every field of `list_envs`, in canonical picker order.
#[test]
fn the_env_table_is_exactly_the_fixture() {
    let envs = oniro::list_envs();
    let got: Vec<_> = envs
        .iter()
        .map(|e| {
            (
                e.name,
                e.action_kind,
                e.pixel_render,
                e.resident_state,
                (e.obs_dim, e.action_dim),
                e.solved_threshold,
            )
        })
        .collect();
    assert_eq!(got, EXPECTED_ENVS, "env table drifted");
}

/// Compact native admission stays separate from both browser rosters and resident state support.
#[test]
fn native_offline_tasks_do_not_enter_browser_or_resident_rosters() {
    assert!(oniro::can_run("ppo", "taxi", false));
    let refusal = oniro::cpu_browser_combination_error("ppo", "taxi")
        .expect("Taxi must be refused by the CPU browser");
    assert!(refusal.contains("native/offline-only"), "{refusal}");
    let taxi = oniro::list_envs()
        .into_iter()
        .find(|env| env.name == "taxi")
        .expect("Taxi is listed");
    assert!(!taxi.resident_state);
    assert!(
        oniro::resident_browser_entries()
            .iter()
            .flat_map(|entry| entry.cells.iter())
            .all(|cell| cell.env != "taxi"),
        "Taxi must not gain a resident-browser fallback"
    );
    assert!(!oniro::can_run("dqn", "taxi", false), "no CPU DQN fallback");
}

#[cfg(feature = "gymnasium_rapier")]
#[test]
fn rapier_native_tasks_do_not_enter_browser_or_resident_rosters() {
    for (name, algo) in [("lander", "ppo"), ("pusher", "sac")] {
        assert!(oniro::can_run(algo, name, false), "{algo} × {name}");
        let refusal = oniro::cpu_browser_combination_error(algo, name)
            .expect("Rapier task must be refused by the CPU browser");
        assert!(refusal.contains("native/offline-only"), "{refusal}");
        let env = oniro::list_envs()
            .into_iter()
            .find(|env| env.name == name)
            .expect("Rapier env is listed");
        assert!(!env.resident_state, "{name}");
        assert!(
            oniro::resident_browser_entries()
                .iter()
                .flat_map(|entry| entry.cells.iter())
                .all(|cell| cell.env != name),
            "{name} must not gain a resident-browser fallback"
        );
    }
    assert!(
        !oniro::can_run("dqn", "lander", false),
        "no CPU DQN fallback"
    );
}

#[test]
fn cpu_browser_native_admission_keeps_the_previous_21_cells() {
    let cells = oniro::list_algos()
        .into_iter()
        .filter(|algo| algo.web_enabled)
        .flat_map(|algo| {
            let name = algo.name;
            oniro::list_envs()
                .into_iter()
                .filter(move |env| oniro::cpu_browser_combination_error(name, env.name).is_none())
                .map(move |env| (name, env.name))
        })
        .count();
    assert_eq!(
        cells, 21,
        "native/offline additions changed the prior CPU browser admission set"
    );
}

/// A named probe returning one real env's `(obs_dim, action_dim)`.
type RealDims = (&'static str, Box<dyn Fn() -> (usize, usize)>);

/// Check declared dimensions against the actual environments used by the GPU browser memory
/// preflight. Flappy has six vector features and a separate resident pixel mode.
#[test]
fn declared_dimensions_match_the_real_envs() {
    use oniro::env::{ContinuousEnv, DiscreteEnv};

    let dims = |name: &str| {
        oniro::list_envs()
            .into_iter()
            .find(|e| e.name == name)
            .map(|e| (e.obs_dim, e.action_dim))
            .expect("map succeeds")
    };
    let discrete: [RealDims; 3] = [
        (
            "cartpole",
            Box::new(|| {
                let mut env = CartPole::try_new(0).expect("cartpole builds");
                (env.reset().expect("reset").len(), env.n_actions())
            }),
        ),
        (
            "mountaincar",
            Box::new(|| {
                let mut env = MountainCar::try_new(0).expect("mountaincar builds");
                (env.reset().expect("reset").len(), env.n_actions())
            }),
        ),
        (
            "acrobot",
            Box::new(|| {
                let mut env = Acrobot::try_new(0).expect("acrobot builds");
                (env.reset().expect("reset").len(), env.n_actions())
            }),
        ),
    ];
    for (name, real) in discrete {
        assert_eq!(dims(name), real(), "{name}: declared dims drifted");
    }
    let continuous: [RealDims; 3] = [
        (
            "pendulum",
            Box::new(|| {
                let mut env = Pendulum::try_new(0).expect("pendulum builds");
                (env.reset().expect("reset").len(), env.act_dim())
            }),
        ),
        (
            "mountaincarcontinuous",
            Box::new(|| {
                let mut env = MountainCarContinuous::try_new(0).expect("mcc builds");
                (env.reset().expect("reset").len(), env.act_dim())
            }),
        ),
        (
            "pointmass",
            Box::new(|| {
                let mut env = PointMass::try_new(0).expect("pointmass builds");
                (env.reset().expect("reset").len(), env.act_dim())
            }),
        ),
    ];
    for (name, real) in continuous {
        assert_eq!(dims(name), real(), "{name}: declared dims drifted");
    }
}

/// Config-section ownership: the per-family `config_sections` claims plus the cross-cutting
/// `[run]`/`[smoothing]`/`[train]` sections must be EXACTLY the emitted schema surface, with no
/// section owned by two families — so a family cannot silently gain or lose a schema section (the
/// trait default is an explicit empty claim, not a silent hole).
#[test]
fn config_section_ownership_matches_the_schema_surface() {
    let mut owned: Vec<&str> = vec!["run", "smoothing", "train"];
    for algo in oniro::list_algos() {
        for section in algo.config_sections {
            assert!(
                !owned.contains(&section),
                "config section {section:?} is claimed twice"
            );
            owned.push(section);
        }
    }
    owned.sort_unstable();
    let emitted: Vec<&str> = oniro::config_schemas()
        .iter()
        .map(|section| section.name)
        .collect();
    assert_eq!(
        owned, emitted,
        "family section claims and the emitted schema surface drifted"
    );
}

/// Resident-browser coherence: entries are sorted; every cell's env exists, is a resident STATE
/// env with declared dimensions, and its `(kind, "gpu")` pair is native family capability — the
/// browser roster is a strict subset of the native matrix, never beyond it.
#[test]
fn resident_cells_are_coherent_with_native_capability() {
    let entries = oniro::resident_browser_entries();
    let mut names: Vec<&str> = entries.iter().map(|e| e.family).collect();
    assert!(
        names.is_sorted(),
        "resident entries must be sorted by family: {names:?}"
    );
    names.dedup();
    assert_eq!(names.len(), entries.len(), "duplicate resident family");

    let algos = oniro::list_algos();
    let envs = oniro::list_envs();
    for entry in &entries {
        let family = algos
            .iter()
            .find(|a| a.name == entry.family)
            .unwrap_or_else(|| panic!("unknown family {:?}", entry.family));
        assert!(
            !entry.cells.is_empty(),
            "{}: an offered family needs at least one cell",
            entry.family
        );
        for cell in &entry.cells {
            let env = envs
                .iter()
                .find(|e| e.name == cell.env)
                .unwrap_or_else(|| panic!("{}: unknown cell env {:?}", entry.family, cell.env));
            assert!(
                env.resident_state,
                "{} × {}: resident cells must be resident STATE envs",
                entry.family, cell.env
            );
            assert_eq!(
                cell.action_kind, env.action_kind,
                "{} × {}: cell kind must be the env's kind",
                entry.family, cell.env
            );
            assert_eq!(
                (cell.obs_dim, cell.action_dim),
                (env.obs_dim, env.action_dim),
                "{} × {}: cell dims must be the env's dims",
                entry.family,
                cell.env
            );
            assert!(
                cell.obs_dim > 0 && cell.action_dim > 0,
                "{} × {}: preflight needs nonzero dims",
                entry.family,
                cell.env
            );
            assert!(
                family.supports.contains(&(cell.action_kind, "gpu")),
                "{} × {}: cell exceeds the family's native (kind, gpu) support",
                entry.family,
                cell.env
            );
        }
    }
}

/// Both browser boundaries return the SAME structured reason for the same unsupported cause —
/// unified refusals (the CPU boundary consumes `cpu_browser_combination_error` verbatim,
/// the GPU boundary `resident_browser_combination_error`).
#[test]
fn browser_boundaries_share_one_structured_reason() {
    // Unknown selector: identical on both tiers.
    assert_eq!(
        oniro::cpu_browser_combination_error("nonesuch", "cartpole"),
        Some("unknown browser algorithm \"nonesuch\"".to_string())
    );
    assert_eq!(
        oniro::resident_browser_combination_error("nonesuch", "cartpole"),
        oniro::cpu_browser_combination_error("nonesuch", "cartpole")
    );
    // Unknown env: identical on both tiers.
    assert_eq!(
        oniro::cpu_browser_combination_error("ppo", "nonesuch"),
        Some("unknown browser environment \"nonesuch\"".to_string())
    );
    assert_eq!(
        oniro::resident_browser_combination_error("ppo", "nonesuch"),
        oniro::cpu_browser_combination_error("ppo", "nonesuch")
    );
    // The CPU browser refuses Flappy's native-only vector face explicitly; the GPU browser still
    // refuses PPO because it has no Flappy resident-browser cell. These are different causes.
    let cpu = oniro::cpu_browser_combination_error("ppo", "flappy").expect("refused on CPU");
    let gpu = oniro::resident_browser_combination_error("ppo", "flappy").expect("refused on GPU");
    assert_eq!(
        cpu,
        "environment \"flappy\" is native/offline-only and is not available in the CPU browser tier"
    );
    assert_eq!(
        gpu,
        "unsupported browser capability combination: algorithm \"ppo\" with environment \"flappy\""
    );
}

// ---- Declared web_spaces vs. actual browser-stepper behavior (the anti-drift sweep). ----------

static RUNTIME_GUARD: serial::SerialLock = serial::SerialLock::new();

#[must_use]
fn runtime_guard() -> serial::SerialGuard {
    RUNTIME_GUARD.lock()
}

/// Tiny per-family budgets (mirrors `tests/web_roster.rs`): construction must be real but this
/// sweep trains nothing, so the smallest valid knobs keep it fast.
#[must_use]
fn tiny_budget(algo: &str) -> &'static str {
    match algo {
        "ppo" => {
            "[ppo]\nhidden = 16\nrollout_steps = 32\nepochs = 1\nminibatches = 1\n\
             max_episode_steps = 50\neval_max_steps = 50\n"
        }
        "sac" => {
            "[sac]\nhidden = 16\nbatch_size = 32\nreplay_cap = 2000\nwarmup_steps = 32\n\
             max_episode_steps = 50\neval_max_steps = 50\n"
        }
        "tdmpc2" => {
            "[tdmpc2]\nlatent = 16\nhidden = 32\nbatch_size = 16\nprefill_episodes = 2\n\
             updates_per_round = 2\neval_episodes = 1\n\n\
             [tdmpc2_continuous]\nlatent = 16\nhidden = 32\nbatch_size = 16\nplan_samples = 32\n\
             plan_pi_samples = 8\nplan_elites = 8\nplan_iters = 2\nprefill_episodes = 2\n\
             updates_per_round = 2\neval_episodes = 1\n"
        }
        "dreamer" => {
            "[dreamer]\nimag_batch = 16\nimag_horizon = 4\npretrain_wm_steps = 8\n\
             episodes_per_round = 2\nwm_steps_per_round = 4\nac_steps_per_round = 4\n\
             eval_episodes_real = 2\n\n\
             [world_model]\nbatch_size = 8\nwindow = 10\nwarmup = 3\n\
             snapshot_count = 2\nepisodes_per_snapshot = 3\n\n\
             [world_model.rssm]\nhidden = 32\nfeature = 32\ngroups = 4\nclasses = 4\n"
        }
        _ => "",
    }
}

fn combo_config(algo: &str, env: &str, num_envs: usize) -> oniro::Result<oniro::RunConfig> {
    let discrete = oniro::list_envs()
        .iter()
        .any(|info| info.name == env && info.action_kind == D);
    // `[train]` carries only the sizing keys the family reads; validation refuses the others.
    let mut train = String::new();
    if algo == "reinforce" && discrete {
        train.push_str("hidden = 16\nepisodes_per_update = 2\n");
    }
    if matches!(algo, "reinforce" | "tdmpc2" | "dreamer") {
        train.push_str("max_episode_steps = 50\n");
    }
    let toml = format!(
        "[run]\nseed = 0\nsteps = 3\nnum_envs = {num_envs}\n\n\
         [train]\nalgo = \"{algo}\"\nenv = \"{env}\"\n{train}\n{}",
        tiny_budget(algo)
    );
    // `from_toml_str` already validates through the registry, so a natively-unsupported combo
    // (dqn without the wedge feature) is refused here — a refusal the sweep accepts for an
    // UNDECLARED kind exactly like a stepper decline.
    oniro::RunConfig::from_toml_str(&toml)
}

/// Check that `build_step_trainer` accepts each declared action space and refuses each undeclared
/// one. This covers partial support and families with no stepper (`dqn` is refused at the tier
/// check). A browser stepper change must update `BrowserCaps` too.
#[test]
fn declared_web_spaces_match_step_trainer_behavior() {
    let _guard = runtime_guard();
    for algo in oniro::list_algos() {
        for (kind, env) in [(D, "cartpole"), (C, "pendulum")] {
            let declared = algo.web_spaces.contains(&kind);
            // Two lanes where the stepper trains them, so the sweep also exercises vectorized
            // collection; a single-env family is built at its cap.
            let num_envs = algo.browser_cpu_max_num_envs.clamp(1, 2);
            let config = match combo_config(algo.name, env, num_envs) {
                Ok(config) => config,
                Err(err) => {
                    assert!(
                        !declared,
                        "{} × {env}: web_spaces declares {kind:?} but the config is refused: {err}",
                        algo.name
                    );
                    continue;
                }
            };
            match oniro::build_step_trainer(&config) {
                Ok(_) => assert!(
                    declared,
                    "{} × {env}: builds a browser stepper but web_spaces {:?} does not declare \
                     {kind:?}",
                    algo.name, algo.web_spaces
                ),
                Err(err) => {
                    assert!(
                        !declared,
                        "{} × {env}: web_spaces declares {kind:?} but the stepper is refused: {err}",
                        algo.name
                    );
                    if algo.web_enabled {
                        let message = err.to_string();
                        assert!(
                            message.contains("not yet available in the browser"),
                            "{} × {env}: a half-covered family must decline with the friendly \
                             browser message, got: {message}",
                            algo.name
                        );
                    }
                }
            }
        }
    }
    // Under `gpu` the steppers build on the wgpu backend: drain the device before the process
    // exits (release checklist, "Scope and standing execution rules").
    #[cfg(feature = "gpu")]
    Device::wgpu(DeviceKind::default())
        .sync()
        .expect("drain the wgpu device");
}

/// `browser_cpu_max_num_envs` is the widest `[run] num_envs` a stepper trains as `run_training`
/// of the same config would: one lane more is refused, either by config validation (a family whose
/// cap is the global bound, or CPU REINFORCE with fewer episodes per update than lanes) or by
/// `build_step_trainer` naming the cap, never trained as a different run.
#[test]
fn browser_steppers_refuse_lanes_beyond_the_declared_cap() {
    let _guard = runtime_guard();
    for algo in oniro::list_algos() {
        for (kind, env) in [(D, "cartpole"), (C, "pendulum")] {
            if !algo.web_spaces.contains(&kind) {
                continue;
            }
            let cap = algo.browser_cpu_max_num_envs;
            assert!(
                cap >= algo.browser_cpu_default_num_envs && cap >= 1,
                "{} × {env}: cap {cap} must admit the picker default {}",
                algo.name,
                algo.browser_cpu_default_num_envs
            );
            let mut config = match combo_config(algo.name, env, cap + 1) {
                Ok(config) => config,
                Err(err) => {
                    let message = err.to_string();
                    assert!(
                        message.contains("num_envs"),
                        "{} × {env}: {} lanes may only fail validation on the lane bound, got: \
                         {message}",
                        algo.name,
                        cap + 1
                    );
                    continue;
                }
            };
            // A config admitted at a resident tier reaches the stepper's CPU validation, which
            // refuses REINFORCE lanes beyond its episodes per update; give it one per lane so only
            // the lane cap can refuse.
            if algo.name == "reinforce" {
                config.train.episodes_per_update = cap + 1;
            }
            let message = oniro::build_step_trainer(&config)
                .err()
                .unwrap_or_else(|| {
                    panic!(
                        "{} × {env}: {} lanes exceed the declared cap {cap} but build",
                        algo.name,
                        cap + 1
                    )
                })
                .to_string();
            assert!(
                message.contains("num_envs") && message.contains(&format!("at most {cap}")),
                "{} × {env}: the refusal must name the cap, got: {message}",
                algo.name
            );
        }
    }
}

/// `RunConfig::resolved_tier` (`helper:resolved-tier`) resolves `Auto` exactly as the public
/// capability records imply for every runnable family, environment and observation, and keeps an
/// explicit tier; `compiled_backend` (`helper:compiled-backend`) names the backend this build
/// compiled. `oniro_tuning` relies on both instead of mirroring Oniro's resolution.
#[test]
fn resolved_tier_follows_the_public_capability_records() {
    use oniro::Tier;
    assert_eq!(
        oniro::compiled_backend(),
        if cfg!(feature = "gpu") { "gpu" } else { "cpu" }
    );
    let mut runnable = 0;
    for algo in oniro::list_algos() {
        for env in oniro::list_envs() {
            for pixel in [None, Some(64)] {
                if !oniro::can_run(algo.name, env.name, pixel.is_some()) {
                    continue;
                }
                let mut config = oniro::RunConfig::default();
                config.train.algo = algo.name.to_string();
                config.train.env = env.name.to_string();
                config.train.pixel = pixel;
                let cell = (env.action_kind, "gpu");
                let resident = algo.compiled_supports.contains(&cell)
                    && if pixel.is_some() {
                        env.pixel_render && algo.compiled_pixel_supports.contains(&cell)
                    } else {
                        env.resident_state
                    };
                let expected = if resident || !algo.supports.contains(&(env.action_kind, "cpu")) {
                    Tier::Gpu
                } else {
                    Tier::Cpu
                };
                let label = format!("{} on {} (pixel {pixel:?})", algo.name, env.name);
                let tier = config
                    .resolved_tier()
                    .unwrap_or_else(|error| panic!("{label}: {error}"));
                assert_eq!(tier, expected, "{label}");
                config.run.tier = tier;
                assert_eq!(
                    config.resolved_tier().expect("resolved_tier succeeds"),
                    tier,
                    "{label}: explicit tier"
                );
                runnable += 1;
            }
        }
    }
    assert!(runnable > 0, "no runnable cell was resolved");
}
