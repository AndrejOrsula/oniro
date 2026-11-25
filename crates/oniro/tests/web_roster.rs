//! Roster guard: every SHIPPED browser combo (a web-enabled algo × a compatible env whose action
//! space the family's browser stepper covers) must build a `StepTrainer` and step to completion
//! without panicking. The public registry advertises which algorithms a frontend may build
//! (`AlgoInfo::web_enabled`); this proves that advertisement holds for the (algo × env) matrix
//! the picker would offer. A web-enabled family that is CPU-runnable on both action spaces but ships
//! a browser stepper for only one (e.g. `ppo` discrete, `sac` continuous) EXPLICITLY declines the
//! other kind — that combo is skipped, not failed. Needs the `gymnasium` feature.
#![cfg(feature = "gymnasium")]

#[path = "support/serial.rs"]
mod serial;

static RUNTIME_GUARD: serial::SerialLock = serial::SerialLock::new();

#[must_use]
fn runtime_guard() -> serial::SerialGuard {
    RUNTIME_GUARD.lock()
}

/// The per-family budget knobs, shrunk to the smallest values that still exercise the contract this
/// file asserts (build → step to completion → at least one update → a non-empty return curve).
///
/// The section defaults are sized for REAL TRAINING, and a roster guard does not need them: Dreamer
/// alone pays a 5-snapshot behavioural curriculum whose REINFORCE runs 80 iterations × 10 episodes
/// of up to `[train] max_episode_steps` = 500 steps, plus `pretrain_wm_steps = 150` over a 128-wide
/// RSSM, and discrete TD-MPC2 plans through `prefill_episodes = 50` × 500 steps before its first
/// round. Measured on a debug `cargo test`, one sweep of the 18 advertised combos at those defaults
/// took **5581 s (93 minutes)** — paid by every push, for a test whose whole claim is that the
/// picker's advertisement is accurate. The same sweep with the budgets below takes **~25 s** and
/// asserts exactly the same thing (verified by probe: all 18 combos still report exactly 3 updates
/// and a non-empty curve). Learning is NOT in scope here and never was — the solve proofs live in
/// the algorithms' own test files and the `model_based_solves` job.
///
/// `[train] hidden` / `episodes_per_update` / `max_episode_steps` (set by [`combo_toml`]) already
/// cover REINFORCE, so it has no arm; the families below own their own copies of those knobs.
#[must_use]
fn tiny_budget(algo: &str) -> &'static str {
    match algo {
        "ppo" => {
            "[ppo]\nhidden = 16\nrollout_steps = 32\nepochs = 1\nminibatches = 1\n\
             max_episode_steps = 50\neval_max_steps = 50\n"
        }
        // `replay_cap >= batch_size` is a `SacConfig::validate` invariant, and `warmup_steps` controls
        // the first update — keep it well under the ~150 collected steps or `updates > 0` fails.
        "sac" => {
            "[sac]\nhidden = 16\nbatch_size = 32\nreplay_cap = 2000\nwarmup_steps = 32\n\
             max_episode_steps = 50\neval_max_steps = 50\n"
        }
        // Both sections: the family spans discrete and continuous envs and the env decides which one
        // the mapper reads. The continuous half additionally shrinks the MPPI planner, which is
        // per-ACTION work (`plan_iters` × `plan_samples` model rollouts on every env step).
        "tdmpc2" => {
            "[tdmpc2]\nlatent = 16\nhidden = 32\nbatch_size = 16\nprefill_episodes = 2\n\
             updates_per_round = 2\neval_episodes = 1\n\n\
             [tdmpc2_continuous]\nlatent = 16\nhidden = 32\nbatch_size = 16\nplan_samples = 32\n\
             plan_pi_samples = 8\nplan_elites = 8\nplan_iters = 2\nprefill_episodes = 2\n\
             updates_per_round = 2\neval_episodes = 1\n"
        }
        // `[world_model]` is the curriculum + RSSM half; its snapshot count and per-snapshot episode
        // budget are what the stepper replays before the first round.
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

/// The build error a family emits when it EXPLICITLY declines one action space in the browser.
///
/// The `for a` tail is load-bearing, not prose: only the per-family `step_trainer` guards produce it
/// (ppo/registry.rs / sac.rs / reinforce/registry.rs, each naming the declined `EnvKind`). The registry TRAIT DEFAULT
/// (registry.rs) produces the shorter "algorithm {name} is not yet available in the browser", which
/// means "this family ships no browser stepper AT ALL" while still advertising `web_enabled` —
/// precisely the dishonest picker entry this roster exists to catch. Matching the bare phrase
/// swallowed that too.
const DECLINED_KIND: &str = "not yet available in the browser for a";

/// A minimal config for one (algo × env) combo: 3 iterations over 2 collection envs (one for a
/// family whose browser stepper trains a single lane, `browser_cpu_max_num_envs`), on tiny nets
/// and short episodes, plus [`tiny_budget`]'s per-family knobs. Shared by every test in this file so
/// the scoped guards below cost the same as the sweep rather than re-running it at the defaults.
#[must_use]
fn combo_toml(algo: &str, env: &str) -> String {
    let num_envs = oniro::list_algos()
        .iter()
        .find(|info| info.name == algo)
        .map_or(2, |info| info.browser_cpu_max_num_envs.clamp(1, 2));
    format!(
        "[run]\nseed = 0\nsteps = 3\nnum_envs = {num_envs}\n\n\
         [train]\nalgo = \"{algo}\"\nenv = \"{env}\"\n{}\n{}",
        train_keys(algo, env),
        tiny_budget(algo)
    )
}

/// The `[train]` sizing keys `algo` reads on `env`; validation refuses the ones it does not.
#[must_use]
fn train_keys(algo: &str, env: &str) -> String {
    let discrete = oniro::list_envs()
        .iter()
        .any(|info| info.name == env && info.action_kind == oniro::ActionKind::Discrete);
    let mut keys = String::new();
    if algo == "reinforce" && discrete {
        keys.push_str("hidden = 16\nepisodes_per_update = 2\n");
    }
    if matches!(algo, "reinforce" | "tdmpc2" | "dreamer") {
        keys.push_str("max_episode_steps = 50\n");
    }
    keys
}

/// Each test holds the binary-local runtime guard for its complete trainer lifetime. This keeps
/// the process-wide native lease and Burn's process-global seed RNG uncontended when Cargo runs
/// these roster tests in parallel.
///
/// Exercises every buildable (web-enabled algo × compatible env): REINFORCE/PPO/TD-MPC2/Dreamer on
/// the discrete envs (cartpole/mountaincar/acrobot) and SAC on the continuous envs
/// (pendulum/mountaincarcontinuous/pointmass) — the (algo, kind) pairs each family's browser
/// stepper covers. Each such combo builds tiny ([`combo_toml`]: seed=0, steps=3, `num_envs<=2` on
/// [`tiny_budget`]'s per-family knobs) and steps to completion, asserting it produces at least one
/// learning update and a non-empty return curve. Combos the family declines in the browser (the
/// other action space) are skipped.
#[test]
fn all_web_enabled_combos_launch_panic_free() {
    let _guard = runtime_guard();
    let mut combos = 0;
    // Per-FAMILY tally, not just a global one: `combos > 0` alone is satisfied by any single
    // surviving family, so a family that keeps a non-empty `BrowserCaps::cpu_spaces` declaration
    // (what `web_enabled` derives from) while LOSING its `step_trainer` override would
    // have every one of its combos skipped and the sweep would still pass on the other four — the
    // declaration and the override live apart, and only behavior ties them together (see also
    // `tests/capability_matrix.rs`, which sweeps the declaration per action space). Each advertised
    // family must contribute at least one built combo.
    let mut per_family: Vec<(&str, usize)> = Vec::new();
    let algorithms = oniro::list_algos();
    let browser_algorithms = algorithms.iter().filter(|a| a.web_enabled);
    for algo in browser_algorithms {
        let mut family_combos = 0;
        for env in oniro::list_envs() {
            if !oniro::can_run(algo.name, env.name, false) {
                continue;
            }
            let cfg = oniro::RunConfig::from_toml_str(&combo_toml(algo.name, env.name))
                .expect("RunConfig::from_toml_str succeeds");
            // A web-enabled FAMILY may be CPU-runnable on BOTH action spaces (so `can_run` is true)
            // yet ship a browser stepper for only ONE of them (e.g. `ppo` has a discrete stepper,
            // `sac` a continuous one) — the merged families kept exactly the pre-merge web coverage.
            // Such a combo returns the [`DECLINED_KIND`] build error: that is the browser
            // declining that specific (algo, kind), not a bug, so skip it. Every combo that DOES
            // build must then run panic-free (the roster's contract).
            let mut t = match oniro::build_step_trainer(&cfg) {
                Ok(t) => t,
                Err(e) => {
                    if e.to_string().contains(DECLINED_KIND) {
                        continue;
                    }
                    panic!(
                        "web-enabled {}×{} failed to build: {e}",
                        algo.name, env.name
                    );
                }
            };

            // Step to completion (only 3 iters); it must run and produce at least one update.
            let mut updates = 0;
            while !t.finished() {
                if t.step().expect("step succeeds").is_some() {
                    updates += 1;
                }
            }
            assert!(
                updates > 0,
                "{}×{} produced no updates",
                algo.name,
                env.name
            );
            assert!(
                !t.mean_returns().is_empty(),
                "{}×{} produced an empty return curve",
                algo.name,
                env.name
            );
            combos += 1;
            family_combos += 1;
        }
        per_family.push((algo.name, family_combos));
    }
    assert!(
        combos > 0,
        "expected at least one web-enabled combo to exercise"
    );
    for (name, built) in &per_family {
        assert!(
            *built > 0,
            "{name} advertises web_enabled but built NO (algo × env) combo — either it lost its \
             `step_trainer` override (the registry default declines every env) or the picker \
             advertisement is dishonest; per-family tally: {per_family:?}"
        );
    }
    eprintln!("web_roster: exercised {combos} web-enabled (algo × env) combos: {per_family:?}");
}

/// Both action spaces ship a TD-MPC2 browser stepper through `round_loop::RoundLoop`, so
/// every `can_run("tdmpc2", env, false)` combo must build and step to completion — none may
/// hit the "not yet available in the browser" skip path anymore. Isolated from
/// [`all_web_enabled_combos_launch_panic_free`]'s full sweep so a regression in an unrelated
/// family can't mask a TD-MPC2 regression by panicking first.
#[test]
fn tdmpc2_web_combos_launch_panic_free() {
    let _guard = runtime_guard();
    let mut combos = 0;
    for env in oniro::list_envs() {
        if !oniro::can_run("tdmpc2", env.name, false) {
            continue;
        }
        let cfg = oniro::RunConfig::from_toml_str(&combo_toml("tdmpc2", env.name))
            .expect("RunConfig::from_toml_str succeeds");
        let mut t = oniro::build_step_trainer(&cfg)
            .unwrap_or_else(|e| panic!("tdmpc2×{} failed to build: {e}", env.name));
        let mut updates = 0;
        while !t.finished() {
            if t.step().expect("step succeeds").is_some() {
                updates += 1;
            }
        }
        assert!(updates > 0, "tdmpc2×{} produced no updates", env.name);
        assert!(
            !t.mean_returns().is_empty(),
            "tdmpc2×{} produced an empty return curve",
            env.name
        );
        combos += 1;
    }
    assert!(
        combos >= 2,
        "expected TD-MPC2 to cover both a discrete and a continuous env"
    );
}

/// Both action spaces ship a Dreamer browser stepper through `round_loop::RoundLoop`, so every
/// `can_run("dreamer", env, false)`
/// combo must BUILD + step to completion; none may hit the "not yet available in the browser" skip
/// path anymore. Isolated from [`all_web_enabled_combos_launch_panic_free`]'s full sweep so a
/// pre-existing gap in an unrelated family can't mask a Dreamer regression by panicking first.
#[test]
fn dreamer_web_combos_launch_panic_free() {
    let _guard = runtime_guard();
    let mut combos = 0;
    for env in oniro::list_envs() {
        if !oniro::can_run("dreamer", env.name, false) {
            continue;
        }
        let cfg = oniro::RunConfig::from_toml_str(&combo_toml("dreamer", env.name))
            .expect("RunConfig::from_toml_str succeeds");
        let mut t = oniro::build_step_trainer(&cfg)
            .unwrap_or_else(|e| panic!("dreamer×{} failed to build: {e}", env.name));
        let mut updates = 0;
        while !t.finished() {
            if t.step().expect("step succeeds").is_some() {
                updates += 1;
            }
        }
        assert!(updates > 0, "dreamer×{} produced no updates", env.name);
        assert!(
            !t.mean_returns().is_empty(),
            "dreamer×{} produced an empty return curve",
            env.name
        );
        combos += 1;
    }
    assert!(
        combos >= 2,
        "expected Dreamer to cover both a discrete and a continuous env in the browser"
    );
}

/// Continuous Dreamer uses `DreamerStepper` over `ContinuousStepFace`; a continuous env (pendulum)
/// must build and step panic-free. This guards continuous kind dispatch in
/// `DreamerAlgo::step_trainer`.
#[test]
fn dreamer_continuous_builds_in_browser() {
    let _guard = runtime_guard();
    assert!(
        oniro::can_run("dreamer", "pendulum", false),
        "pendulum should be CPU-runnable"
    );
    let cfg = oniro::RunConfig::from_toml_str(&combo_toml("dreamer", "pendulum"))
        .expect("RunConfig::from_toml_str succeeds");
    let mut t = oniro::build_step_trainer(&cfg)
        .expect("continuous dreamer now has a browser stepper — must build");
    let mut updates = 0;
    while !t.finished() {
        if t.step().expect("step succeeds").is_some() {
            updates += 1;
        }
    }
    assert!(updates > 0, "dreamer×pendulum produced no updates");
    assert!(
        !t.mean_returns().is_empty(),
        "dreamer×pendulum produced an empty return curve"
    );
}
