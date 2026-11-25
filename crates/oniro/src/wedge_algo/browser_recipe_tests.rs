//! Each registry recipe must reproduce the corresponding GPU-resident page launch config exactly.

use super::{ResidentBrowserConfig, resident_browser_config};
use crate::BrowserPage;
use crate::ppo::PpoConfig;
use crate::sac_continuous::SacConfig;
use crate::wedge::{
    DqnConfig, DreamerResidentConfig, ResidentConfig, TdMpc2ResidentConfig,
    TdMpc2ResidentContinuousConfig,
};

/// The literal `oniro_web_gpu`'s `ResidentDispatch::launch` built per cell, as `Debug` text.
#[must_use]
fn launched_literal(family: &str, env: &str, seed: u64, iterations: usize, n: usize) -> String {
    match (family, env) {
        ("reinforce", "cartpole") => format!(
            "{:?}",
            ResidentConfig {
                seed,
                iterations,
                num_envs: n,
                rollout_steps: 64,
                hidden: 64,
                ..Default::default()
            }
        ),
        ("ppo", "cartpole") => format!(
            "{:?}",
            PpoConfig {
                seed,
                hidden: 64,
                iterations,
                epochs: 2,
                ..Default::default()
            }
        ),
        ("ppo", "pendulum") => format!(
            "{:?}",
            PpoConfig {
                seed,
                hidden: 64,
                iterations,
                ..Default::default()
            }
        ),
        ("dqn", "cartpole") => format!(
            "{:?}",
            DqnConfig {
                seed,
                hidden: 64,
                iterations,
                num_envs: n,
                replay_cap: 65_536,
                ..Default::default()
            }
        ),
        ("sac", "cartpole") => format!(
            "{:?}",
            SacConfig {
                seed,
                hidden: 64,
                iterations,
                updates_per_iter: 8,
                eval_every: 100,
                ..Default::default()
            }
        ),
        ("sac", "pendulum" | "mountaincarcontinuous") => format!(
            "{:?}",
            SacConfig {
                seed,
                hidden: 64,
                iterations,
                ..Default::default()
            }
        ),
        ("tdmpc2", "cartpole") => format!(
            "{:?}",
            TdMpc2ResidentConfig {
                seed,
                iterations,
                num_envs: n,
                ..Default::default()
            }
        ),
        ("tdmpc2", "pendulum" | "mountaincarcontinuous") => format!(
            "{:?}",
            TdMpc2ResidentContinuousConfig {
                seed,
                iterations,
                num_envs: n,
                ..Default::default()
            }
        ),
        ("dreamer", "cartpole") => format!(
            "{:?}",
            DreamerResidentConfig {
                seed,
                iterations,
                num_envs: n,
                ..Default::default()
            }
        ),
        _ => panic!("no launched literal for {family} on {env}"),
    }
}

#[must_use]
fn mapped(config: ResidentBrowserConfig) -> String {
    match config {
        ResidentBrowserConfig::Reinforce(c) => format!("{c:?}"),
        ResidentBrowserConfig::Ppo(c) => format!("{c:?}"),
        ResidentBrowserConfig::Sac(c) => format!("{c:?}"),
        ResidentBrowserConfig::Dqn(c) => format!("{c:?}"),
        ResidentBrowserConfig::TdMpc2(c) => format!("{c:?}"),
        ResidentBrowserConfig::TdMpc2Continuous(c) => format!("{c:?}"),
        ResidentBrowserConfig::Dreamer(c) => format!("{c:?}"),
    }
}

#[test]
fn every_resident_recipe_maps_to_the_launched_literal() {
    let mut cells = 0;
    let mut mismatches = Vec::new();
    for entry in crate::resident_browser_entries() {
        for cell in &entry.cells {
            for n in [1, 4, 16, cell.default_num_envs, 256] {
                let (seed, iterations) = (7, entry.default_iterations);
                let config = crate::browser_run_config(
                    entry.family,
                    cell.env,
                    BrowserPage::Resident,
                    seed,
                    iterations,
                    n,
                )
                .expect("browser_run_config succeeds");
                let got = mapped(
                    resident_browser_config(&config).expect("resident_browser_config succeeds"),
                );
                let want = launched_literal(entry.family, cell.env, seed, iterations, n);
                cells += 1;
                if got != want {
                    mismatches.push(format!(
                        "{} {} n={n}:\n  mapped  {got}\n  literal {want}",
                        entry.family, cell.env
                    ));
                }
            }
        }
    }
    assert!(cells >= 55, "only {cells} cells checked");
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
}
