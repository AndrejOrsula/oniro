//! The data-driven config validation backed by the algorithm/env registry (`crate::registry`):
//! the algo/env/pixel triple is checked against each algo's declared capabilities, so a
//! mis-paired config fails loudly at `run_training` BEFORE any filesystem work — no hardcoded
//! per-algo `match` lists.
#![cfg(feature = "gymnasium")]

#[path = "support/serial.rs"]
mod serial;

mod test_api {
    use crate::serial;

    pub use ::oniro::{RunConfig, ScheduleShape, Tier, can_run};

    static RUNTIME_GUARD: serial::SerialLock = serial::SerialLock::new();

    #[must_use]
    fn runtime_guard() -> serial::SerialGuard {
        RUNTIME_GUARD.lock()
    }

    pub fn run_training(config: &RunConfig) -> ::oniro::Result<::oniro::RunResult> {
        let _guard = runtime_guard();
        ::oniro::run_training(config)
    }
}

use oniro::RunConfig;
use test_api as oniro;

#[must_use]
fn config(algo: &str, env: &str) -> RunConfig {
    let mut c = RunConfig::default();
    c.train.algo = algo.to_string();
    c.train.env = env.to_string();
    c
}

#[must_use]
fn err_string(config: &RunConfig) -> String {
    format!(
        "{}",
        oniro::run_training(config).expect_err("config should be rejected")
    )
}

#[test]
fn rejects_unknown_algo() {
    assert!(err_string(&config("nope", "cartpole")).contains("unknown train.algo"));
}

#[test]
fn rejects_unknown_env() {
    assert!(err_string(&config("reinforce", "atari")).contains("unknown train.env"));
}

#[test]
fn rejects_algo_on_unsupported_action_space() {
    // `dqn` is a discrete-ONLY family (a GPU-resident value-based trainer, no continuous DQN on any
    // tier); pendulum is Continuous, so the family does not support that action space. (The CPU
    // Reinforce, PPO, SAC, TD-MPC2, and Dreamer infer the action space from the env.
    // Each supports both spaces.
    assert!(err_string(&config("dqn", "pendulum")).contains("does not support a Continuous"));
}

#[test]
fn accepts_family_on_either_action_space() {
    // `sac` covers both discrete and continuous envs:
    // cartpole (Discrete) and pendulum (Continuous) are both runnable on the default (CPU) tier —
    // a pure validation check via the picker (no filesystem work), the space inferred from the env.
    assert!(oniro::can_run("sac", "cartpole", false));
    assert!(oniro::can_run("sac", "pendulum", false));
}

#[test]
fn taxi_is_admitted_for_native_cpu_training_but_refused_by_cpu_browser() {
    assert!(oniro::can_run("ppo", "taxi", false));
    assert!(oniro::can_run("reinforce", "taxi", false));
    assert!(oniro::can_run("q_learning", "taxi", false));
    assert!(!oniro::can_run("q_learning", "cartpole", false));
    assert!(!oniro::can_run("q_learning", "mountaincar", false));
    assert!(!oniro::can_run("dqn", "taxi", false));
    let refusal =
        ::oniro::cpu_browser_combination_error("ppo", "taxi").expect("Taxi is native/offline-only");
    assert!(refusal.contains("native/offline-only"), "{refusal}");
    assert!(
        ::oniro::cpu_browser_combination_error("q_learning", "taxi").is_some(),
        "Taxi Q-learning must remain outside the CPU browser"
    );
}

#[cfg(feature = "gymnasium_rapier")]
#[test]
fn rapier_tasks_are_admitted_for_native_cpu_training_but_refused_by_cpu_browser() {
    assert!(oniro::can_run("ppo", "lander", false));
    assert!(oniro::can_run("sac", "pusher", false));
    assert!(!oniro::can_run("dqn", "lander", false));
    for env in ["lander", "pusher"] {
        let refusal = ::oniro::cpu_browser_combination_error("ppo", env)
            .expect("Rapier task is native/offline-only");
        assert!(refusal.contains("native/offline-only"), "{refusal}");
        let mut resident = config("ppo", env);
        resident.run.tier = oniro::Tier::Gpu;
        let refusal = err_string(&resident);
        assert!(
            refusal.contains("neither a resident state env nor a pixel renderer")
                && !refusal.contains("wedge"),
            "{refusal}"
        );
    }
    let refusal = err_string(&config("dqn", "lander"));
    assert!(
        refusal.contains("neither a resident state env nor a pixel renderer")
            && !refusal.contains("wedge"),
        "{refusal}"
    );
}

#[test]
fn rejects_pixel_on_pixelless_algo() {
    // ppo has no Conv2d encoder on ANY tier — pixel obs are unsupported outright.
    let mut c = config("ppo", "cartpole");
    c.train.pixel = Some(16);
    assert!(err_string(&c).contains("not supported by algo"));
}

#[test]
fn rejects_pixel_on_wrong_tier() {
    // Pixel support is TIER-SPECIFIC: reinforce implements the pixel/conv encoder ONLY in its
    // GPU-resident trainer, so a pixel run pinned to the CPU tier is rejected with a tier-specific
    // message (rather than silently training on the state obs). On a default (non-wedge) build the
    // reinforce family's only pixel tier (Gpu) is not even buildable, so this is the correct error.
    let mut c = config("reinforce", "cartpole");
    c.train.pixel = Some(16);
    c.run.tier = oniro::Tier::Cpu;
    assert!(err_string(&c).contains("only supported on tier"));
}

#[test]
fn rejects_zero_pixel_side() {
    let mut c = config("tdmpc2", "cartpole");
    c.train.pixel = Some(0);
    let error = err_string(&c);
    assert!(
        error.contains("train.pixel must be in [1, 256], got 0"),
        "the shared scalar validator must reject the malformed frame side: {error}"
    );
}

#[test]
fn flappy_native_vector_training_is_admitted_but_cpu_browser_remains_closed() {
    assert!(oniro::can_run("ppo", "flappy", false));
    assert!(oniro::can_run("reinforce", "flappy", false));
    let refusal = ::oniro::cpu_browser_combination_error("ppo", "flappy")
        .expect("Flappy vector training is not offered in the CPU browser");
    assert!(refusal.contains("native/offline-only"), "{refusal}");
    assert!(
        !oniro::can_run("tdmpc2", "flappy", true),
        "Flappy pixels remain unavailable on the CPU path"
    );
    let mut normalized = config("ppo", "flappy");
    normalized.train.normalize_obs = true;
    let refusal = err_string(&normalized);
    assert!(
        refusal.contains("fixed scaling") && refusal.contains("no CPU lane normalization layer"),
        "Flappy's fixed feature scaling must refuse host normalization: {refusal}"
    );
}

// The non-pixel resident path needs a resident STATE env, which Flappy lacks. `dqn` is a
// Gpu-only family, so `Auto` resolves to the Gpu tier for it (no explicit `[run] tier` needed);
// without `[train] pixel` that tier requires a resident STATE env. The refusal holds on every
// build: the `wedge` build check comes after it.
#[test]
fn rejects_flappy_without_pixel_on_resident_algo() {
    let refusal = err_string(&config("dqn", "flappy"));
    assert!(
        refusal.contains("no resident state env") && refusal.contains("set `[train] pixel`"),
        "{refusal}"
    );
    assert_eq!(
        oniro::can_run("dqn", "flappy", true),
        cfg!(feature = "wedge"),
        "the resident pixel path remains wherever `wedge` is compiled"
    );
}

// A resident refusal names the missing piece: an env with neither resident state nor a renderer
// is not told to add `[train] pixel`, and a pixel request is refused for the missing renderer,
// not for the resident state it did not ask for.
#[test]
fn resident_refusals_name_the_missing_state_or_renderer() {
    let refusal = err_string(&config("dqn", "acrobot"));
    assert!(
        refusal.contains("neither a resident state env nor a pixel renderer")
            && !refusal.contains("[train] pixel"),
        "{refusal}"
    );
    let mut pixel = config("dqn", "acrobot");
    pixel.train.pixel = Some(16);
    let refusal = err_string(&pixel);
    assert!(
        refusal
            .contains("train.pixel needs an env with a pixel renderer, but \"acrobot\" has none"),
        "{refusal}"
    );
}

// A combination that no build can run is refused for what it lacks, never told to rebuild with
// `wedge`: on a default build the resident-state refusal must still come first.
#[test]
fn a_resident_request_no_build_can_run_gets_no_rebuild_hint() {
    let mut taxi = config("ppo", "taxi");
    taxi.run.tier = oniro::Tier::Gpu;
    let refusal = err_string(&taxi);
    assert!(
        refusal.contains("neither a resident state env nor a pixel renderer")
            && !refusal.contains("wedge"),
        "{refusal}"
    );
    let mut pixel = config("reinforce", "taxi");
    pixel.run.tier = oniro::Tier::Gpu;
    pixel.train.pixel = Some(16);
    let refusal = err_string(&pixel);
    assert!(
        refusal.contains("has none") && !refusal.contains("wedge"),
        "{refusal}"
    );
    // Validation without training: a combination a `wedge` build can run keeps the hint.
    let mut cartpole = config("ppo", "cartpole");
    cartpole.run.tier = oniro::Tier::Gpu;
    let estimate = ::oniro::estimate_resources(&cartpole);
    if cfg!(feature = "wedge") {
        estimate.expect("a `wedge` build admits a resident PPO CartPole run");
    } else {
        let error = estimate
            .expect_err("a default build cannot run the resident tier")
            .to_string();
        assert!(
            error.contains("needs the \"wedge\" cargo feature, which this build does not include"),
            "{error}"
        );
    }
}

// `[train] max_episode_steps` is algo-INDEPENDENT: it is mapped verbatim into REINFORCE's
// `ReinforceConfig`, `ReinforceContinuousConfig`, both TD-MPC2 configs and the Dreamer curriculum, so 0
// is nonsense for every family and belongs in this shared validation rather than five typed `validate` methods. It is
// checked by the shared scalar validator — not only in the per-algo config or registry — because
// `ResolvedRunPlan` is built before `run_training` claims a run directory: a typo'd config must
// stop without leaving an abandoned `runs/<timestamp>-<slug>-<n>` behind. Continuous REINFORCE
// exercises this shared validation before reaching its matmul.
#[test]
fn rejects_zero_max_episode_steps() {
    let mut c = config("reinforce", "pendulum");
    c.train.max_episode_steps = 0;
    let error = err_string(&c);
    assert!(
        error.contains("train.max_episode_steps must be in [1, 100000], got 0"),
        "the shared scalar validator must reject the zero episode cap: {error}"
    );
}

// ---- `[train] normalize_*`: host-side validation that rejects unsupported settings. ----
//
// Observation/reward normalization is applied by the gymnasium vector wrappers over the CPU lane
// substrate, so it is only meaningful for a run that actually collects there. Every combination
// that does not is REFUSED with a message naming the fix — the wedge tier in particular never
// silently drops the flags.

#[test]
fn rejects_normalization_on_the_resident_tier() {
    // `ppo` supports the Gpu tier, so this is a tier refusal, not a capability one. On a non-wedge
    // build the resolved-tier check still fires first, because it is checked before the trainer is
    // ever built (an explicit `[run] tier = "gpu"` resolves verbatim).
    let mut c = config("ppo", "cartpole");
    c.run.tier = oniro::Tier::Gpu;
    c.train.normalize_obs = true;
    let error = err_string(&c);
    assert!(
        error.contains("only on the CPU tier") && error.contains("[run] tier = \"cpu\""),
        "the refusal must name the fix: {error}"
    );
}

#[test]
fn rejects_a_kl_targeted_learning_rate_on_the_resident_tier() {
    let mut c = config("ppo", "cartpole");
    c.run.tier = oniro::Tier::Gpu;
    c.ppo.kl_target = Some(0.01);
    let error = err_string(&c);
    assert!(
        error.contains("ppo.kl_target") && error.contains("[run] tier = \"cpu\""),
        "the refusal must name the fix: {error}"
    );
}

#[test]
fn rejects_a_learner_schedule_on_the_resident_tier() {
    let mut c = config("ppo", "cartpole");
    c.run.tier = oniro::Tier::Gpu;
    c.ppo.entropy_shape = oniro::ScheduleShape::Cosine;
    let error = err_string(&c);
    assert!(
        error.contains("ppo.entropy_*") && error.contains("[run] tier = \"cpu\""),
        "the refusal must name the fix: {error}"
    );
    let mut c = config("sac", "pendulum");
    c.run.tier = oniro::Tier::Gpu;
    c.sac.lr_warmup = 0.1;
    let error = err_string(&c);
    assert!(
        error.contains("sac.lr_*") && error.contains("[run] tier = \"cpu\""),
        "the refusal must name the fix: {error}"
    );
}

#[test]
fn rejects_normalization_with_pixel_observations() {
    // `tdmpc2` is the CPU-tier pixel family, so this config is otherwise valid — the pixel env is
    // an oniro composite on the NATIVE lane backend, which carries no normalization layers.
    let mut c = config("tdmpc2", "cartpole");
    c.run.tier = oniro::Tier::Cpu;
    c.train.pixel = Some(16);
    c.train.normalize_reward = true;
    let error = err_string(&c);
    assert!(
        error.contains("pixel"),
        "the refusal must name the pixel observation: {error}"
    );
}

#[test]
fn accepts_normalization_on_a_cpu_standard_env() {
    // The positive case. `RunConfig::validate` is crate-private, so the acceptance is proved the
    // way every other test here proves a rejection — through `run_training`, which validates
    // BEFORE claiming a run directory. The knobs are the smallest that still train.
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let mut c = config("reinforce", "cartpole");
    c.run.root = tmp.path().join("runs");
    c.run.tier = oniro::Tier::Cpu;
    c.run.num_envs = 2;
    c.run.steps = 1;
    c.train.hidden = 8;
    c.train.episodes_per_update = 2;
    c.train.max_episode_steps = 20;
    c.train.normalize_obs = true;
    c.train.normalize_reward = true;
    oniro::run_training(&c).expect("cpu + standard env + no pixel + a vectorized family is valid");
}

// The families whose CPU collection does NOT route every sample through the lane substrate refuse
// the flags rather than collecting un-normalized data with them set: the model-based families
// prefill (and, at `num_envs == 1`, collect) from a single persistent env, and REINFORCE's
// `num_envs == 1` path is its single-env episodic loop.
#[test]
fn rejects_normalization_for_a_family_that_collects_outside_the_substrate() {
    let mut c = config("dreamer", "cartpole");
    c.run.tier = oniro::Tier::Cpu;
    c.run.num_envs = 2;
    c.train.normalize_obs = true;
    let error = err_string(&c);
    assert!(
        error.contains("not supported by algo \"dreamer\"") && error.contains("prefill"),
        "the refusal must name the family and the reason: {error}"
    );

    let mut c = config("reinforce", "cartpole");
    c.run.tier = oniro::Tier::Cpu;
    c.run.num_envs = 1;
    c.train.normalize_reward = true;
    let error = err_string(&c);
    assert!(
        error.contains("num_envs") && error.contains("reinforce"),
        "REINFORCE at num_envs = 1 must refuse, naming the knob: {error}"
    );
}

#[test]
fn rejects_a_non_positive_normalize_epsilon() {
    for epsilon in [0.0, -1e-8, f64::NAN] {
        let mut c = config("ppo", "cartpole");
        c.train.normalize_epsilon = epsilon;
        assert!(
            err_string(&c).contains("train.normalize_epsilon"),
            "epsilon {epsilon} must be rejected by name"
        );
    }
}

#[test]
fn discrete_algorithm_refuses_continuous_mountaincar_without_coercion() {
    let config = config("dqn", "mountaincarcontinuous");
    assert!(matches!(
        oniro::run_training(&config),
        Err(::oniro::OniroError::InvalidConfig(message))
            if message.contains("does not support a Continuous")
                && message.contains("mountaincarcontinuous")
    ));
}
