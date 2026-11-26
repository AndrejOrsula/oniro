//! Build the playground `RunConfig` from picker values (`algo`, `env`, `seed`, `iterations`,
//! `num_envs`) plus the registry recipe. Serde defaults supply other hyperparameters. Always emit
//! `[run] seed`: an unseeded environment calls `from_os_rng`, which panics on wasm.
//!
//! Recipes live beside each algorithm's browser capabilities in `oniro`. The
//! `cpu_browser_recipes_equal_the_pinned_presets` test checks browser recipes and derived configs
//! against pinned presets. Browser recipes apply only to browser cells.

/// Format `[run]`/`[train]` TOML from the picker knobs plus the cell's CPU-page recipe and parse it
/// into an [`oniro::RunConfig`] ([`oniro::browser_run_config`]). Other hyperparams fall through to
/// their `#[serde(default)]` defaults. `num_envs` is clamped to at least 1. Returns a display-ready
/// message on a config/parse error (never panics).
pub fn build_run_config(
    algo: &str,
    env: &str,
    seed: u64,
    steps: usize,
    num_envs: usize,
) -> Result<oniro::RunConfig, String> {
    oniro::browser_run_config(algo, env, oniro::BrowserPage::Cpu, seed, steps, num_envs)
        .map_err(|e| format!("config error: {e}"))
}
