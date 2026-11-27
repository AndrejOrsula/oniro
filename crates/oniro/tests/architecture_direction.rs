//! Check dependency direction and module ownership. Numerical and behavioral tests cover
//! algorithm behavior; these checks ensure shared action-space code does not import an algorithm
//! family and split items have one owner behind their facade.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::{fs, slice};
const SPACE: &str = include_str!("../src/space.rs");
const TOOLKIT_NETS: &str = include_str!("../src/toolkit/nets.rs");
const TOOLKIT_SMOOTHNESS: &str = include_str!("../src/toolkit/smoothness.rs");
const TOOLKIT_SMOOTHNESS_EVENTS: &str = include_str!("../src/toolkit/smoothness/events.rs");
const TOOLKIT_SMOOTHNESS_WINDOW: &str = include_str!("../src/toolkit/smoothness/window.rs");
const TDMPC2_MODEL: &str = concat!(
    include_str!("../src/tdmpc2/model.rs"),
    include_str!("../src/tdmpc2/model/planner.rs"),
);
const TDMPC2_FACADE: &str = include_str!("../src/tdmpc2.rs");
const TDMPC2: &str = concat!(
    include_str!("../src/tdmpc2.rs"),
    include_str!("../src/tdmpc2/td_mpc2_config.rs"),
    include_str!("../src/tdmpc2/td_mpc2.rs"),
    include_str!("../src/tdmpc2/trainer.rs"),
    include_str!("../src/tdmpc2/browser_memory.rs"),
    include_str!("../src/tdmpc2/collection.rs"),
    include_str!("../src/tdmpc2/model.rs"),
    include_str!("../src/tdmpc2/model/planner.rs"),
    include_str!("../src/tdmpc2/registry.rs"),
    include_str!("../src/tdmpc2/population.rs"),
);
const TDMPC2_CONTINUOUS: &str = concat!(
    include_str!("../src/tdmpc2_continuous.rs"),
    include_str!("../src/tdmpc2_continuous/td_mpc2_continuous_config.rs"),
    include_str!("../src/tdmpc2_continuous/td_mpc2_continuous.rs"),
    include_str!("../src/tdmpc2_continuous/trainer.rs"),
    include_str!("../src/tdmpc2_continuous/collection.rs"),
);
const RESIDENT_TDMPC2: &str = include_str!("../src/wedge/tdmpc2.rs");
const RESIDENT_TDMPC2_CONTINUOUS: &str = concat!(
    include_str!("../src/wedge/tdmpc2_continuous.rs"),
    include_str!("../src/wedge/tdmpc2_continuous/training.rs"),
    include_str!("../src/wedge/tdmpc2_continuous/planner.rs"),
);
const DRIVER: &str = include_str!("../src/driver.rs");
const PPO: &str = include_str!("../src/ppo.rs");
const PPO_CONFIG: &str = include_str!("../src/ppo/ppo_config.rs");
const PPO_TRAINER: &str = include_str!("../src/ppo/trainer.rs");
const PPO_STEP_TRAINER: &str = include_str!("../src/ppo/ppo_step_trainer.rs");
const PPO_REGISTRY: &str = include_str!("../src/ppo/registry.rs");
const SAC_CONTINUOUS: &str = include_str!("../src/sac_continuous.rs");
const SAC_CONFIG: &str = include_str!("../src/sac_continuous/sac_config.rs");
const SAC_TRAINER: &str = include_str!("../src/sac_continuous/trainer.rs");
const SAC_STEP_TRAINER: &str = include_str!("../src/sac_continuous/sac_continuous_step_trainer.rs");
const REINFORCE: &str = include_str!("../src/reinforce.rs");
const REINFORCE_TRAINER: &str = include_str!("../src/reinforce/trainer.rs");
const REINFORCE_MANAGED: &str = include_str!("../src/reinforce/managed.rs");
const REINFORCE_REGISTRY: &str = include_str!("../src/reinforce/registry.rs");
const REINFORCE_COLLECTION: &str = include_str!("../src/reinforce/collection.rs");
const REINFORCE_STEP_TRAINER: &str = include_str!("../src/reinforce/reinforce_step_trainer.rs");
const DREAMER_STEPPER: &str = include_str!("../src/world_model/step_trainer.rs");
const DREAMER_FACADE: &str = include_str!("../src/world_model/agent.rs");
const DREAMER_AGENT: &str = include_str!("../src/world_model/agent/dreamer.rs");
const DREAMER_CONFIG: &str = include_str!("../src/world_model/agent/dreamer_config.rs");
const DREAMER_CONTINUOUS_FACADE: &str = include_str!("../src/world_model/continuous.rs");
const DREAMER_CONTINUOUS_AGENT: &str =
    include_str!("../src/world_model/continuous/dreamer_continuous.rs");
const DREAMER_CONTINUOUS_BEHAVIOUR: &str =
    include_str!("../src/world_model/continuous/behaviour.rs");
const DREAMER_CONTINUOUS_ENTRY: &str = include_str!("../src/world_model/continuous/entry.rs");
const DREAMER_CONTINUOUS_STEP_FACE: &str =
    include_str!("../src/world_model/continuous/continuous_step_face.rs");
const DREAMER_CONTINUOUS_COLLECTION: &str =
    include_str!("../src/world_model/continuous/collection.rs");
const RESIDENT_SHARED: &str = include_str!("../src/wedge/mod.rs");
const RESIDENT_BRIDGE: &str = include_str!("../src/wedge/bridge.rs");
const RESIDENT_RING: &str = include_str!("../src/wedge/device_ring.rs");
const RESIDENT_METRICS: &str = include_str!("../src/wedge/metrics.rs");
const RESIDENT_CHECKPOINT: &str = include_str!("../src/wedge/checkpoint.rs");
const RESIDENT_TRAINING_SUPPORT: &str = include_str!("../src/wedge/training_support.rs");
const RESIDENT_SAC: &str = concat!(
    include_str!("../src/wedge/sac.rs"),
    include_str!("../src/wedge/sac/discrete.rs"),
    include_str!("../src/wedge/sac/continuous.rs"),
);
const RESIDENT_DQN: &str = include_str!("../src/wedge/dqn.rs");
const RESIDENT_DQN_CONFIG: &str = include_str!("../src/wedge/dqn/dqn_config.rs");
const RESIDENT_DQN_TRAINER: &str = include_str!("../src/wedge/dqn/trainer.rs");
const RESIDENT_PIXEL: &str = include_str!("../src/wedge/pixel.rs");
const RESIDENT_DREAMER: &str = include_str!("../src/wedge/dreamer.rs");
const RESIDENT_DREAMER_CONTINUOUS: &str = include_str!("../src/wedge/dreamer_continuous.rs");
const RESIDENT_REINFORCE: &str = include_str!("../src/wedge/reinforce.rs");
const RESIDENT_PPO: &str = include_str!("../src/wedge/ppo.rs");
const RESIDENT_PPO_TRAINER: &str = include_str!("../src/wedge/ppo/trainer.rs");
const RESIDENT_PPO_DISCRETE: &str = include_str!("../src/wedge/ppo/discrete.rs");
const RESIDENT_PPO_CONTINUOUS: &str = include_str!("../src/wedge/ppo/continuous.rs");
const RUN_FACADE: &str = include_str!("../src/run.rs");
const RUN_OBSERVER: &str = include_str!("../src/run/observer.rs");
const TOOLKIT_PROGRESS: &str = include_str!("../src/toolkit/progress.rs");
const RUN_TRAINING: &str = include_str!("../src/run/training.rs");
const RUN_EVALUATION: &str = include_str!("../src/run/evaluation.rs");
const RUNTIME_FACADE: &str = include_str!("../src/runtime.rs");
const RUNTIME_LEASE: &str = include_str!("../src/runtime/runtime_lease.rs");
const LEASED_STEP_TRAINER: &str = include_str!("../src/runtime/leased_step_trainer.rs");
const CPU_BROWSER_FACADE: &str = include_str!("../../oniro_web/src/backend.rs");
const CPU_BROWSER_BACKEND: &str = include_str!("../../oniro_web/src/backend/cpu_backend.rs");
const CPU_BROWSER_MEMORY: &str = include_str!("../../oniro_web/src/backend/memory.rs");
const CPU_BROWSER_DISPLAY: &str = include_str!("../../oniro_web/src/backend/display.rs");
const GPU_BROWSER_FACADE: &str = include_str!("../../oniro_web_gpu/src/backend.rs");
const GPU_BROWSER_BACKEND: &str = include_str!("../../oniro_web_gpu/src/backend/gpu_backend.rs");
const GPU_BROWSER_MEMORY: &str = include_str!("../../oniro_web_gpu/src/backend/memory.rs");
const GPU_BROWSER_SESSION: &str = include_str!("../../oniro_web_gpu/src/backend/session.rs");

/// The source before its inline `mod tests`, whose marker strings would otherwise count.
#[must_use]
fn production(source: &str) -> &str {
    source
        .find("\nmod tests {")
        .map_or(source, |end| &source[..end])
}

/// A split item lives once in its owner's production code and is never redefined by the facade
/// it was split out of.
fn assert_owned(facade_name: &str, facade: &str, owner_name: &str, owner: &str, items: &[&str]) {
    let (facade, owner) = (production(facade), production(owner));
    for item in items {
        assert_eq!(
            owner.matches(item).count(),
            1,
            "{owner_name} must own `{item}` exactly once"
        );
        assert!(
            !facade.contains(item),
            "{facade_name} must not redefine `{item}`; it lives in {owner_name}"
        );
    }
}

include!("architecture_direction/ownership.rs");
include!("architecture_direction/layering.rs");
