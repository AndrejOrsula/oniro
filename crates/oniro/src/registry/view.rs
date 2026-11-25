use super::catalog;
use super::catalog::{Algo, BrowserCaps};
#[cfg(test)]
use super::catalog::{CONTINUOUS, Caps, DISCRETE, Normalizes, validate_algo};
#[cfg(test)]
use crate::environment_metadata::EnvSpec;
use crate::environment_metadata::{self, ENVS, EnvKind};
use crate::{OniroError, Result, RunConfig, Tier};
use std::fmt::Display;
use std::result;

// ---- Public, read-only registry view (for front-ends: the env × algo picker). -----------------
//
// A small stable surface over the crate-private registry lets `oniro_web` enumerate the
// (env × algo) matrix and capabilities without exposing `Algo`/`Caps`/`EnvSpec`.

/// Whether an algorithm/env works in a discrete or continuous action space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ActionKind {
    /// The environment has a finite set of selectable actions.
    Discrete,
    /// The environment has a vector of continuous-valued actions.
    Continuous,
}

impl From<EnvKind> for ActionKind {
    fn from(kind: EnvKind) -> Self {
        match kind {
            EnvKind::Discrete => Self::Discrete,
            EnvKind::Continuous => Self::Continuous,
        }
    }
}

/// One resident (WebGPU-browser) cell of a family.
///
/// The cell is an env whose async `*_browser` resident trainer is parity-locked and offered by the
/// GPU browser, with the picker default and the preflight dimensions for it. Derived from the
/// family's `BrowserCaps` plus the env table — never declared twice.
#[derive(Debug, Clone, serde::Serialize)]
#[non_exhaustive]
pub struct ResidentBrowserCell {
    /// Environment selector accepted by the resident-browser roster.
    pub env: &'static str,
    /// The env's action space — resident cells infer the action kind from the env, exactly like
    /// the root registry.
    pub action_kind: ActionKind,
    /// Default lane count the GPU browser picker seeds for this cell.
    pub default_num_envs: usize,
    /// State-observation width (resident cells are state cells, so the env always has one).
    pub obs_dim: usize,
    /// Action count (discrete env) / action-vector width (continuous env).
    pub action_dim: usize,
}

/// One exact action-space-to-primary-config-section mapping for a registered family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[non_exhaustive]
pub struct ActionConfigMapping {
    /// Action space selecting this primary config section.
    pub action_kind: ActionKind,
    /// TOML section name, without brackets.
    pub section: &'static str,
}

/// Read-only description of a registered algorithm family.
///
/// A family supports one or more action spaces ([`AlgoInfo::spaces`]) and compute tiers
/// ([`AlgoInfo::tiers`]). The environment's action space and `[run] tier` select the trainer.
/// This record also lists browser support, picker defaults and config sections.
#[derive(Debug, Clone, serde::Serialize)]
#[non_exhaustive]
pub struct AlgoInfo {
    /// Canonical family selector used in run configurations.
    pub name: &'static str,
    /// Optional task allowlist for task-specific families; omitted for unrestricted families.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allowed_environments: Option<Vec<&'static str>>,
    /// The action spaces this family supports (unique, derived from its `(kind, tier)` matrix).
    pub spaces: Vec<ActionKind>,
    /// The compute tiers this family supports as lowercase strings (`"cpu"` / `"gpu"`), unique.
    pub tiers: Vec<&'static str>,
    /// The exact `(action space, tier)` pairs this family implements — the un-flattened capability
    /// matrix behind `spaces`/`tiers` (which lose the pairing).
    pub supports: Vec<(ActionKind, &'static str)>,
    /// The subset of [`AlgoInfo::supports`] executable in this compiled binary. CPU cells are
    /// present whenever this registry exists; GPU-resident cells require the `wedge` feature.
    /// `supports` remains the static source capability and must not be interpreted as availability.
    pub compiled_supports: Vec<(ActionKind, &'static str)>,
    /// Exact static `(action space, tier)` cells with a pixel encoder (empty = no pixel encoder).
    /// It distinguishes discrete-only pixel faces from continuous state faces in the same family.
    pub pixel_supports: Vec<(ActionKind, &'static str)>,
    /// The subset of [`AlgoInfo::pixel_supports`] executable in this compiled binary.
    pub compiled_pixel_supports: Vec<(ActionKind, &'static str)>,
    /// Whether this algorithm can be built as a browser `StepTrainer`. DERIVED from `web_spaces`
    /// being non-empty, so the advertisement can never drift from the action-space restriction.
    pub web_enabled: bool,
    /// The action spaces the family's browser stepper actually accepts — the strictly narrower
    /// browser contract a merged family imposes on top of `spaces` (`reinforce`/`ppo` discrete-
    /// only, `sac` continuous-only). Empty = no CPU browser stepper (`dqn`).
    pub web_spaces: Vec<ActionKind>,
    /// The TOML config `[section]`s this family owns in [`crate::config_schemas`] (derived from
    /// the same registry declaration). Non-empty for every current family; empty would mean a
    /// family with no tunable section.
    pub config_sections: Vec<&'static str>,
    /// Exact primary config section for each action space that owns one. A supported family face
    /// may be absent when it has no dedicated section (discrete REINFORCE uses only `[train]`).
    /// Auxiliary sections such as Dreamer's `[world_model]` remain in `config_sections` only.
    pub config_sections_by_space: Vec<ActionConfigMapping>,
    /// Default iteration budget the CPU browser picker seeds (0 when not CPU-browser-runnable).
    pub browser_cpu_default_iterations: usize,
    /// Default collection width the CPU browser picker seeds (0 when not CPU-browser-runnable).
    pub browser_cpu_default_num_envs: usize,
    /// Widest collection the CPU browser stepper trains (1 for a single-env stepper, 0 when not
    /// CPU-browser-runnable); `build_step_trainer` refuses a wider `[run] num_envs`.
    pub browser_cpu_max_num_envs: usize,
    /// Default iteration budget the resident (WebGPU) browser picker seeds (0 when the family has
    /// no resident-browser cell).
    pub browser_resident_default_iterations: usize,
    /// The family's resident-browser cells in canonical picker order (empty = not offered by the
    /// GPU browser). A strict subset of the native `(kind, "gpu")` support in `supports`.
    pub resident_browser_cells: Vec<ResidentBrowserCell>,
}

/// Read-only description of a supported environment.
#[derive(Debug, Clone, Copy, serde::Serialize)]
#[non_exhaustive]
pub struct EnvInfo {
    /// Environment selector used in run configurations.
    pub name: &'static str,
    /// Whether the environment accepts discrete or continuous actions.
    pub action_kind: ActionKind,
    /// Whether the environment can render pixel observations.
    pub pixel_render: bool,
    /// Whether the environment has the state representation used by resident trainers.
    pub resident_state: bool,
    /// State-observation width.
    pub obs_dim: usize,
    /// Action count (discrete) or action-vector width (continuous).
    pub action_dim: usize,
    /// Approximate "solved" mean return (drives the browsers' SOLVED badge); `None` = no bar.
    pub solved_threshold: Option<f32>,
}

/// Build one family's resident-browser cells from its `BrowserCaps` + the env table. A declared
/// cell whose env is unknown resolves to zero dimensions rather than being silently dropped, so
/// the coherence tests in `tests/capability_matrix.rs` (and the preflight's nonzero-dimension
/// check) catch the typo loudly.
#[must_use]
fn resident_cells_info(browser: &BrowserCaps) -> Vec<ResidentBrowserCell> {
    browser
        .resident_cells
        .iter()
        .map(|(env, default_num_envs)| {
            let spec = environment_metadata::env_spec(env);
            let (obs_dim, action_dim) = spec.map_or((0, 0), |s| s.dims);
            ResidentBrowserCell {
                env,
                action_kind: spec.map_or(ActionKind::Discrete, |s| s.kind.into()),
                default_num_envs: *default_num_envs,
                obs_dim,
                action_dim,
            }
        })
        .collect()
}

/// Return each registered algorithm as [`AlgoInfo`], sorted by family name.
#[must_use]
pub fn list_algos() -> Vec<AlgoInfo> {
    catalog::ALGOS
        .iter()
        .map(|algo| {
            let caps = algo.caps();
            let browser = algo.browser_caps();
            // Unique action spaces + tiers across the family's `(kind, tier)` support matrix,
            // preserving first-seen order for a stable, human-readable view.
            let mut spaces: Vec<ActionKind> = Vec::new();
            let mut tiers: Vec<&'static str> = Vec::new();
            let mut supports: Vec<(ActionKind, &'static str)> = Vec::new();
            let mut compiled_supports: Vec<(ActionKind, &'static str)> = Vec::new();
            for (kind, tier) in caps.supports {
                let space: ActionKind = (*kind).into();
                if !spaces.contains(&space) {
                    spaces.push(space);
                }
                let tier_str = match tier {
                    Tier::Cpu => "cpu",
                    Tier::Gpu => "gpu",
                    Tier::Auto => continue,
                };
                supports.push((space, tier_str));
                if catalog::tier_compiled(*tier) {
                    compiled_supports.push((space, tier_str));
                }
                if !tiers.contains(&tier_str) {
                    tiers.push(tier_str);
                }
            }
            let config_sections_by_space = spaces
                .iter()
                .filter_map(|space| {
                    let kind = match space {
                        ActionKind::Discrete => EnvKind::Discrete,
                        ActionKind::Continuous => EnvKind::Continuous,
                    };
                    algo.config_section_for(kind)
                        .map(|section| ActionConfigMapping {
                            action_kind: *space,
                            section,
                        })
                })
                .collect();
            let mut pixel_supports: Vec<(ActionKind, &'static str)> = Vec::new();
            let mut compiled_pixel_supports: Vec<(ActionKind, &'static str)> = Vec::new();
            for (kind, tier) in caps.pixel_supports {
                let tier_str = match tier {
                    Tier::Cpu => "cpu",
                    Tier::Gpu => "gpu",
                    Tier::Auto => continue,
                };
                let cell = ((*kind).into(), tier_str);
                pixel_supports.push(cell);
                if catalog::tier_compiled(*tier) {
                    compiled_pixel_supports.push(cell);
                }
            }
            AlgoInfo {
                name: algo.name(),
                allowed_environments: algo.allowed_environments().map(<[&str]>::to_vec),
                spaces,
                tiers,
                supports,
                compiled_supports,
                pixel_supports,
                compiled_pixel_supports,
                web_enabled: !browser.cpu_spaces.is_empty(),
                web_spaces: browser.cpu_spaces.iter().map(|k| (*k).into()).collect(),
                config_sections: algo.config_schema().into_iter().map(|(n, _)| n).collect(),
                config_sections_by_space,
                browser_cpu_default_iterations: browser.cpu_default_iterations,
                browser_cpu_default_num_envs: browser.cpu_default_num_envs,
                browser_cpu_max_num_envs: browser.cpu_max_num_envs,
                browser_resident_default_iterations: browser.resident_default_iterations,
                resident_browser_cells: resident_cells_info(&browser),
            }
        })
        .collect()
}

/// Every supported environment mapped to its public [`EnvInfo`], in the env table's canonical
/// picker order.
///
/// The order comes from the env table, with cartpole first as the friendly default demo.
#[must_use]
pub fn list_envs() -> Vec<EnvInfo> {
    ENVS.iter()
        .map(|spec| {
            // `every_env_declares_its_dimensions` fails on a zero here.
            let (obs_dim, action_dim) = spec.dims;
            EnvInfo {
                name: spec.name,
                action_kind: spec.kind.into(),
                pixel_render: spec.pixel_render,
                resident_state: spec.resident_state,
                obs_dim,
                action_dim,
                solved_threshold: spec.solved_threshold,
            }
        })
        .collect()
}

// ---- The resident-browser roster + the shared browser combination reasons. --------------------

/// One resident-browser roster entry: a family with resident cells.
///
/// The single assembled view the GPU browser's picker, preflight, and URL validation read.
#[derive(Debug, Clone, serde::Serialize)]
#[non_exhaustive]
pub struct ResidentBrowserEntry {
    /// The algorithm family the picker/URL selects.
    pub family: &'static str,
    /// Default iteration budget the picker seeds.
    pub default_iterations: usize,
    /// The offered cells in canonical env order; the FIRST cell's `default_num_envs` seeds the
    /// picker (defaults are chosen per family, before an env is picked).
    pub cells: Vec<ResidentBrowserCell>,
}

/// Every resident-browser roster entry (each family with at least one resident cell), sorted by
/// family name.
#[must_use]
pub fn resident_browser_entries() -> Vec<ResidentBrowserEntry> {
    catalog::ALGOS
        .iter()
        .filter_map(|algo| {
            let browser = algo.browser_caps();
            let cells = resident_cells_info(&browser);
            (!cells.is_empty()).then(|| ResidentBrowserEntry {
                family: algo.name(),
                default_iterations: browser.resident_default_iterations,
                cells,
            })
        })
        .collect()
}

#[must_use]
fn unknown_browser_algo(algo: &str) -> String {
    format!("unknown browser algorithm {algo:?}")
}

#[must_use]
fn unknown_browser_env(env: &str) -> String {
    format!("unknown browser environment {env:?}")
}

#[must_use]
fn unsupported_browser_combination(algo: &str, env: &str) -> String {
    format!(
        "unsupported browser capability combination: algorithm {algo:?} with environment {env:?}"
    )
}

/// Return why the CPU browser cannot run an `(algo, env)` pair, or `None` if it can.
///
/// It checks the selector before the environment. Use
/// [`crate::resident_browser_selector_error`] when only the selector is known.
#[must_use]
pub fn cpu_browser_combination_error(algo: &str, env: &str) -> Option<String> {
    let Some(algo_impl) = catalog::find_algo(algo) else {
        return Some(unknown_browser_algo(algo));
    };
    let browser = algo_impl.browser_caps();
    if browser.cpu_spaces.is_empty() {
        return Some(format!(
            "algorithm {algo:?} is not available in the CPU browser tier"
        ));
    }
    let Some(spec) = environment_metadata::env_spec(env) else {
        return Some(unknown_browser_env(env));
    };
    if !spec.cpu_browser {
        return Some(format!(
            "environment {env:?} is native/offline-only and is not available in the CPU browser tier"
        ));
    }
    if !can_run(algo, env, false) {
        return Some(unsupported_browser_combination(algo, env));
    }
    // The strictly narrower browser-stepper contract on top of `can_run`'s native matrix: a merged
    // family may ship a browser stepper for only one action space.
    if !browser.cpu_spaces.contains(&spec.kind) {
        let offered: Vec<ActionKind> = browser.cpu_spaces.iter().map(|k| (*k).into()).collect();
        return Some(format!(
            "unsupported browser action-space combination: algorithm {algo:?} supports {offered:?}, \
             environment {env:?} provides {:?}",
            ActionKind::from(spec.kind)
        ));
    }
    None
}

/// Return why `algo` cannot select a resident-browser experiment, or `None` if it can.
///
/// Returns `None` for a family with resident cells. Use
/// [`crate::resident_browser_combination_error`] when an environment is known. The
/// `convention:selector-only-probe` rule in `docs/api_policy.md` requires selector errors to
/// precede environment errors.
#[must_use]
pub fn resident_browser_selector_error(algo: &str) -> Option<String> {
    resident_selector(algo).err()
}

/// Resolve a resident-browser selector to its family.
fn resident_selector(algo: &str) -> result::Result<&'static dyn Algo, String> {
    let algo_impl = catalog::find_algo(algo).ok_or_else(|| unknown_browser_algo(algo))?;
    if algo_impl.browser_caps().resident_cells.is_empty() {
        return Err(format!(
            "algorithm {algo:?} is not available in the resident (WebGPU) browser tier"
        ));
    }
    Ok(algo_impl)
}

/// Return why the resident browser cannot run an `(algo, env)` pair, or `None` if it can.
///
/// It resolves the selector before the environment. Selector errors match
/// [`crate::resident_browser_selector_error`], and shared failure reasons match
/// [`crate::cpu_browser_combination_error`].
#[must_use]
pub fn resident_browser_combination_error(algo: &str, env: &str) -> Option<String> {
    let algo_impl = match resident_selector(algo) {
        Ok(resolved) => resolved,
        Err(reason) => return Some(reason),
    };
    if environment_metadata::env_spec(env).is_none() {
        return Some(unknown_browser_env(env));
    }
    let offered = algo_impl
        .browser_caps()
        .resident_cells
        .iter()
        .any(|(cell, _)| *cell == env);
    if !offered {
        return Some(unsupported_browser_combination(algo, env));
    }
    None
}

/// Whether `algo` × `env` is an offered resident-browser cell whose trainer implements both
/// per-phase timing and observation-export suppression.
#[must_use]
pub fn resident_browser_phase_timing_supported(algo: &str, env: &str) -> bool {
    let Ok(algo_impl) = resident_selector(algo) else {
        return false;
    };
    let offered = algo_impl
        .browser_caps()
        .resident_cells
        .iter()
        .any(|(cell, _)| *cell == env);
    offered && algo_impl.resident_browser_phase_timing_supported(env)
}

/// Which browser page a recipe configures: the CPU page (`oniro_web`) or the GPU-resident page
/// (`oniro_web_gpu`).
///
/// API policy: `unstable` — `docs/api_policy.md` (`hatch:browser-recipes`).
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BrowserPage {
    Cpu,
    Resident,
}

/// The TOML overlay a browser page layers over its picker's `[run]`/`[train]` sections for one
/// `(algo, env)` cell: the family's per-env entry, else its `"*"` entry, else `""` (library
/// defaults). An unknown algo also yields `""`; the pages validate the cell first.
///
/// API policy: `unstable` — `docs/api_policy.md` (`hatch:browser-recipes`).
#[doc(hidden)]
#[must_use]
pub fn browser_recipe(algo: &str, env: &str, page: BrowserPage) -> &'static str {
    let Some(algo_impl) = catalog::find_algo(algo) else {
        return "";
    };
    let browser = algo_impl.browser_caps();
    let recipes = match page {
        BrowserPage::Cpu => browser.cpu_recipes,
        BrowserPage::Resident => browser.resident_recipes,
    };
    let entry = |name: &str| recipes.iter().find(|(cell, _)| *cell == name);
    entry(env)
        .or_else(|| entry("*"))
        .map_or("", |(_, recipe)| recipe)
}

/// The run config a browser page trains one cell with: `seed`, `iterations` (as `run.steps`) and
/// `num_envs` (at least 1) from its picker, plus [`browser_recipe`]. `seed` is always emitted,
/// because an env built without one panics on wasm.
///
/// API policy: `unstable` — `docs/api_policy.md` (`hatch:browser-recipes`).
#[doc(hidden)]
pub fn browser_run_config(
    algo: &str,
    env: &str,
    page: BrowserPage,
    seed: u64,
    iterations: usize,
    num_envs: usize,
) -> Result<RunConfig> {
    fn integer<T: TryInto<i64> + Copy + Display>(name: &str, value: T) -> Result<toml::Value> {
        value.try_into().map(toml::Value::Integer).map_err(|_| {
            OniroError::InvalidConfig(format!(
                "browser {name} {value} exceeds TOML's integer range"
            ))
        })
    }
    // The recipe's tables are the base and the picker's keys are set on top as values, never
    // spliced into TOML text: a recipe cannot override the picker, and a name cannot add keys.
    let mut config: toml::Table = toml::from_str(browser_recipe(algo, env, page))?;
    let picker = [
        ("run", "seed", integer("seed", seed)?),
        ("run", "steps", integer("iterations", iterations)?),
        ("run", "num_envs", integer("num_envs", num_envs.max(1))?),
        ("train", "algo", toml::Value::String(algo.to_owned())),
        ("train", "env", toml::Value::String(env.to_owned())),
    ];
    for (section, key, value) in picker {
        let table = config
            .entry(section)
            .or_insert_with(|| toml::Value::Table(toml::Table::new()));
        let toml::Value::Table(table) = table else {
            return Err(OniroError::InvalidConfig(format!(
                "browser recipe for {algo} on {env} sets `{section}` to a non-table"
            )));
        };
        table.insert(key.to_owned(), value);
    }
    RunConfig::from_toml_str(&toml::to_string(&config)?)
}

/// True iff `(algo, env, pixel)` is a valid combination — same rules as `validate_algo`, so a
/// picker can grey out invalid cells.
///
/// Shares `validate_algo`'s constraint checks via `check_combination`; unknown algo/env or any
/// failed constraint returns `false`.
#[must_use]
pub fn can_run(algo: &str, env: &str, pixel: bool) -> bool {
    runnable_at(algo, env, pixel, Tier::Auto)
}

/// Check [`can_run`] at the requested tier.
///
/// With `Tier::Gpu`, this checks whether the resident tier admits the `(algo, env, pixel)`
/// combination. Each admitted cell has a corresponding trainer in `wedge::exec`.
#[must_use]
pub(crate) fn runnable_at(algo: &str, env: &str, pixel: bool, requested_tier: Tier) -> bool {
    let Some(algo_impl) = catalog::find_algo(algo) else {
        return false;
    };
    let Some(spec) = environment_metadata::env_spec(env) else {
        return false;
    };
    if let Some(allowed) = algo_impl.allowed_environments()
        && !allowed.contains(&env)
    {
        return false;
    }
    let caps = algo_impl.caps();
    // The picker only asks "pixel or not"; use side=1 (a valid frame side) for the pixel case so
    // the `side == 0` guard is not spuriously tripped — that guard is about a malformed config,
    // not about which cells are runnable. `Tier::Auto` resolves the runnable tier per env (matching
    // a default `[run] tier`), so the feature and resident checks match exactly as in `validate_algo`.
    let pixel = pixel.then_some(1);
    // `normalize = false`: the picker asks whether the (algo × env × pixel) CELL is runnable, and
    // `[train] normalize_*` is a knob of a particular RUN, not a property of the cell — a cell
    // greyed out because the run happens to normalize would be wrong for every other config of the
    // same pair. `validate_algo` checks a run's own flags.
    catalog::check_combination(algo, env, &caps, spec, requested_tier, pixel, false).is_ok()
}

#[cfg(test)]
mod tests {
    use super::super::catalog;
    use super::{
        ActionKind, CONTINUOUS, Caps, DISCRETE, can_run, list_algos, list_envs,
        resident_browser_entries, resident_browser_phase_timing_supported,
    };
    use crate::{RunConfig, Tier, environment_metadata};

    /// CPU browser recipes and derived run configs match the preset values pinned below.
    #[test]
    fn cpu_browser_recipes_equal_the_pinned_presets() {
        #[must_use]
        fn pinned_preset(algo: &str, env: &str) -> &'static str {
            match (algo, env) {
                ("ppo", _) => "[ppo]\nlearning_rate = 0.001\n",
                ("sac", "pointmass") => {
                    "[sac]\nlearning_rate = 0.0016876300921681514\nbatch_size = 128\nupdates_per_iter = 4\ntau = 0.0015740878\nalpha_lr = 0.00021968625\n\n[train]\ngamma = 0.98957115\n"
                }
                ("sac", _) => {
                    "[sac]\nlearning_rate = 0.001\nbatch_size = 128\nupdates_per_iter = 4\n"
                }
                ("tdmpc2", "cartpole") => {
                    "[tdmpc2]\nlearning_rate = 0.0001\nhorizon = 3\nlength_weighted_replay = true\n"
                }
                _ => "",
            }
        }
        let mut cells = 0;
        let web_algos = list_algos().into_iter().filter(|algo| algo.web_enabled);
        for algo in web_algos {
            for env in list_envs() {
                if !can_run(algo.name, env.name, false)
                    || !algo.web_spaces.contains(&env.action_kind)
                {
                    continue;
                }
                let preset = pinned_preset(algo.name, env.name);
                assert_eq!(
                    super::browser_recipe(algo.name, env.name, super::BrowserPage::Cpu),
                    preset
                );
                let (seed, steps, num_envs) = (3, algo.browser_cpu_default_iterations, 4);
                // The picker's train keys join a recipe's own `[train]` table when it has one.
                let picked = format!(
                    "[train]\nalgo = \"{}\"\nenv = \"{}\"\n",
                    algo.name, env.name
                );
                let tables = if preset.contains("[train]\n") {
                    preset.replacen("[train]\n", &picked, 1)
                } else {
                    format!("{picked}\n{preset}")
                };
                let pinned = RunConfig::from_toml_str(&format!(
                    "[run]\nseed = {seed}\nsteps = {steps}\nnum_envs = {num_envs}\n\n{tables}"
                ))
                .expect("RunConfig::from_toml_str succeeds");
                let built = super::browser_run_config(
                    algo.name,
                    env.name,
                    super::BrowserPage::Cpu,
                    seed,
                    steps,
                    num_envs,
                )
                .expect("browser_run_config succeeds");
                assert_eq!(built, pinned, "{} on {}", algo.name, env.name);
                cells += 1;
            }
        }
        assert!(cells >= 15, "only {cells} CPU browser cells checked");
    }

    /// Every listed environment has an observation width and at least one action.
    #[test]
    fn every_env_declares_its_dimensions() {
        for env in list_envs() {
            assert!(
                env.obs_dim > 0 && env.action_dim > 0,
                "{} must declare its observation and action dimensions",
                env.name
            );
        }
    }

    /// A browser name is a TOML value, never TOML text: a quote in it cannot add or override keys,
    /// so a spliced name is an unknown environment rather than CartPole with `steps = 9`.
    #[test]
    fn a_browser_name_cannot_splice_keys_into_the_config() {
        let env = "cartpole\"\n[run]\nsteps = 9\n#";
        let err = super::browser_run_config("ppo", env, super::BrowserPage::Cpu, 3, 7, 1)
            .expect_err("browser_run_config is refused")
            .to_string();
        assert!(err.contains("unknown train.env"), "{err}");
    }

    /// `Tier::Auto` keeps pixel requests on a tier with a pixel encoder. TD-MPC2 and Dreamer
    /// support GPU for state observations but pixel observations only on CPU. This regression
    /// requires `--features wedge`; without it, `gpu_ok` is already false.
    #[test]
    fn auto_never_resolves_a_pixel_run_onto_a_tier_without_an_encoder() {
        let cpu_pixel = Caps {
            supports: &[(DISCRETE, Tier::Cpu), (DISCRETE, Tier::Gpu)],
            pixel_supports: &[(DISCRETE, Tier::Cpu)],
            normalizes: super::Normalizes::Always,
            measures: &[],
        };
        let cartpole = environment_metadata::env_spec("cartpole").expect("cartpole is registered");
        assert_eq!(
            catalog::resolve_tier(Tier::Auto, &cpu_pixel, cartpole, Some(64)),
            Tier::Cpu,
            "a CPU-pixel family must resolve a pixel run to Cpu"
        );
        // The guard must NOT leak into the state path: the same family still prefers the resident
        // tier for vector obs wherever the wedge trainers are compiled in.
        assert_eq!(
            catalog::resolve_tier(Tier::Auto, &cpu_pixel, cartpole, None),
            if cfg!(feature = "wedge") {
                Tier::Gpu
            } else {
                Tier::Cpu
            },
            "a state run must still prefer the resident tier"
        );
        // …and the end-to-end answer a front-end picker reads: tdmpc2 pixel-on-cartpole IS runnable.
        assert!(can_run("tdmpc2", "cartpole", true));
        assert!(can_run("dreamer", "cartpole", true));
    }

    #[test]
    fn pixel_support_is_an_exact_action_kind_and_tier_cell() {
        let discrete_pixel = Caps {
            supports: &[(DISCRETE, Tier::Cpu), (CONTINUOUS, Tier::Cpu)],
            pixel_supports: &[(DISCRETE, Tier::Cpu)],
            normalizes: super::Normalizes::Always,
            measures: &[],
        };
        let hypothetical_continuous_renderer = super::EnvSpec {
            name: "continuous-renderer",
            kind: CONTINUOUS,
            cpu_browser: true,
            cpu_pixel: true,
            cpu_normalization: true,
            pixel_render: true,
            resident_state: false,
            dims: (3, 1),
            solved_threshold: None,
        };
        let error = catalog::check_combination(
            "probe",
            hypothetical_continuous_renderer.name,
            &discrete_pixel,
            &hypothetical_continuous_renderer,
            Tier::Cpu,
            Some(16),
            false,
        )
        .expect_err("continuous must not inherit the discrete pixel encoder on the same tier");
        let message = error.to_string();
        assert!(
            message.contains("tier/action-space") && message.contains("Continuous"),
            "the refusal must identify the unsupported exact cell: {message}"
        );
    }

    /// Registry-completeness guard: EXACTLY the 7 algorithm FAMILIES are registered, in name
    /// order. Each family dispatches internally on the env's action space + the resolved compute
    /// tier, so no separate `*_continuous` / `*_resident` variants are registered. Listings follow
    /// the `ALGOS` table without sorting, so this also pins its order. Keep it exact.
    #[test]
    fn registry_lists_exactly_the_seven_families() {
        let expected = [
            "dqn",
            "dreamer",
            "ppo",
            "q_learning",
            "reinforce",
            "sac",
            "tdmpc2",
        ];
        assert_eq!(catalog::algo_names(), expected);
    }

    #[test]
    fn resident_phase_timing_support_is_exact() {
        let mut supported: Vec<_> = resident_browser_entries()
            .into_iter()
            .flat_map(|entry| {
                let name = entry.family;
                entry
                    .cells
                    .into_iter()
                    .filter(move |cell| resident_browser_phase_timing_supported(name, cell.env))
                    .map(move |cell| (name, cell.env))
            })
            .collect();
        supported.sort_unstable();
        assert_eq!(
            supported,
            vec![("dqn", "cartpole"), ("ppo", "cartpole"),],
            "only resident DQN–CartPole and PPO–CartPole implement both measurement behaviors"
        );
        assert!(resident_browser_phase_timing_supported("ppo", "cartpole"));
        assert!(!resident_browser_phase_timing_supported("ppo", "pendulum"));
        assert!(!resident_browser_phase_timing_supported(
            "unknown", "cartpole"
        ));
        assert!(!resident_browser_phase_timing_supported("ppo", "unknown"));
    }

    /// The public read-only registry view (for the web env × algo picker): pure metadata over the
    /// crate-private registry, so no backend RNG is touched and no `test_rng_guard` is needed.
    #[test]
    fn public_registry_view_reflects_the_registry() {
        // list_algos: non-empty and includes REINFORCE, which supports the Discrete space.
        let algos = list_algos();
        assert!(!algos.is_empty(), "list_algos() should be non-empty");
        let reinforce = algos
            .iter()
            .find(|a| a.name == "reinforce")
            .expect("list_algos() should contain \"reinforce\"");
        assert!(
            reinforce.spaces.contains(&ActionKind::Discrete),
            "reinforce should support the Discrete space"
        );
        // `reinforce` overrides `step_trainer`, so it is browser-ready; a frontend can build it.
        assert!(reinforce.web_enabled, "reinforce should be web-enabled");
        // `dqn` is Gpu-only (a resident-only family) and has no `step_trainer` override, so it is
        // NOT web-ready and advertises exactly the Discrete space at the "gpu" tier — a frontend
        // must be able to tell it apart from the browser-buildable, CPU-capable families.
        let dqn = algos
            .iter()
            .find(|a| a.name == "dqn")
            .expect("list_algos() should contain \"dqn\"");
        assert!(!dqn.web_enabled, "dqn should not be web-enabled");
        assert_eq!(dqn.spaces, vec![ActionKind::Discrete]);
        assert_eq!(dqn.tiers, vec!["gpu"]);

        // list_envs: cartpole (discrete) and pendulum (continuous) both present with the right kind.
        let envs = list_envs();
        let cartpole = envs
            .iter()
            .find(|e| e.name == "cartpole")
            .expect("list_envs() should contain \"cartpole\"");
        assert_eq!(cartpole.action_kind, ActionKind::Discrete);
        let pendulum = envs
            .iter()
            .find(|e| e.name == "pendulum")
            .expect("list_envs() should contain \"pendulum\"");
        assert_eq!(pendulum.action_kind, ActionKind::Continuous);

        // `reinforce` supports both discrete and continuous envs; action kind comes from the env.
        assert!(can_run("reinforce", "cartpole", false));
        assert!(can_run("reinforce", "pendulum", false));
        // `dreamer` supports both discrete and continuous envs, including CPU continuous Dreamer.
        assert!(can_run("dreamer", "cartpole", false));
        assert!(can_run("dreamer", "pendulum", false));
        // `dqn` is a discrete-ONLY family (no continuous trainer on any tier), so a picker greys out
        // a continuous env for it — the negative case.
        assert!(!can_run("dqn", "pendulum", false));
    }

    #[test]
    fn q_learning_is_taxi_only_and_other_families_are_unrestricted() {
        assert!(can_run("q_learning", "taxi", false));
        assert!(!can_run("q_learning", "cartpole", false));
        assert!(!can_run("q_learning", "taxi", true));

        let algos = list_algos();
        let q_learning = algos
            .iter()
            .find(|algo| algo.name == "q_learning")
            .expect("q_learning is registered");
        assert_eq!(
            q_learning.allowed_environments.as_deref(),
            Some(["taxi"].as_slice())
        );
        let serialized = serde_json::to_value(q_learning).expect("to_value succeeds");
        assert_eq!(
            serialized["allowed_environments"],
            serde_json::json!(["taxi"])
        );

        let reinforce = algos
            .iter()
            .find(|algo| algo.name == "reinforce")
            .expect("the item is found");
        assert_eq!(reinforce.allowed_environments, None);
        assert!(
            serde_json::to_value(reinforce)
                .expect("to_value succeeds")
                .get("allowed_environments")
                .is_none()
        );

        let mut config = RunConfig::default();
        config.train.algo = "q_learning".to_string();
        config.train.env = "taxi".to_string();
        super::validate_algo(&config).expect("validate_algo succeeds");

        config.run.num_envs = 2;
        assert!(
            super::validate_algo(&config)
                .expect_err("validate_algo is refused")
                .to_string()
                .contains("num_envs = 1")
        );

        config.run.num_envs = 1;
        config.run.tier = Tier::Gpu;
        assert!(
            super::validate_algo(&config)
                .expect_err("validate_algo is refused")
                .to_string()
                .contains("does not support tier")
        );

        config.run.tier = Tier::Cpu;
        config.train.pixel = Some(16);
        assert!(
            super::validate_algo(&config)
                .expect_err("validate_algo is refused")
                .to_string()
                .contains("pixel")
        );

        config.train.pixel = None;
        config.train.normalize_obs = true;
        assert!(
            super::validate_algo(&config)
                .expect_err("validate_algo is refused")
                .to_string()
                .contains("normalize")
        );
    }
}
