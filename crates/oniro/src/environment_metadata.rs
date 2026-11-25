//! Registry-independent environment facts needed by configuration parsing and runtime dispatch.
//!
//! This module has no Gymnasium dependency. The feature-light `RunConfig` loader can therefore
//! select the applicable family section by action kind without copying an environment-name table;
//! the runtime registry and every public capability view consume these same rows.

/// Whether an environment consumes discrete or continuous actions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EnvKind {
    Discrete,
    Continuous,
}

/// Static metadata for a supported environment.
#[cfg_attr(
    not(feature = "gymnasium"),
    expect(dead_code, reason = "only the `gymnasium` feature uses this item")
)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "each flag is an independent static capability of the environment table"
)]
pub(crate) struct EnvSpec {
    pub(crate) name: &'static str,
    pub(crate) kind: EnvKind,
    /// Whether the environment is offered by the CPU browser trainer. Native host training may
    /// intentionally support offline-only envs that are too costly or unsuitable for that page.
    pub(crate) cpu_browser: bool,
    /// Whether pixel observations have a CPU host implementation. A resident pixel renderer alone
    /// does not imply one (Flappy is resident-only for pixels).
    pub(crate) cpu_pixel: bool,
    /// Whether CPU lane wrappers can apply host normalization. Fixed-feature composite envs may
    /// already normalize their values and have no normalization layer to opt into.
    pub(crate) cpu_normalization: bool,
    pub(crate) pixel_render: bool,
    pub(crate) resident_state: bool,
    /// Observation width and action count (discrete) or action width (continuous).
    pub(crate) dims: (usize, usize),
    /// Episode return that counts as solved: Gymnasium's `EnvSpec::reward_threshold` where it
    /// declares one, otherwise Oniro's own bar or `None`.
    pub(crate) solved_threshold: Option<f32>,
}

pub(crate) const ENVS: &[EnvSpec] = &[
    EnvSpec {
        name: "cartpole",
        kind: EnvKind::Discrete,
        cpu_browser: true,
        cpu_pixel: true,
        cpu_normalization: true,
        pixel_render: true,
        resident_state: true,
        dims: (4, 2),
        solved_threshold: Some(475.0),
    },
    // Flappy keeps its resident image path and adds a six-feature native vector face. Its CPU
    // browser exclusion remains explicit even when native vector training is enabled.
    EnvSpec {
        name: "flappy",
        kind: EnvKind::Discrete,
        cpu_browser: false,
        cpu_pixel: false,
        cpu_normalization: false,
        pixel_render: true,
        resident_state: false,
        dims: (6, 2),
        solved_threshold: None,
    },
    EnvSpec {
        name: "mountaincar",
        kind: EnvKind::Discrete,
        cpu_browser: true,
        cpu_pixel: false,
        cpu_normalization: true,
        pixel_render: false,
        resident_state: false,
        dims: (2, 3),
        solved_threshold: Some(-110.0),
    },
    EnvSpec {
        name: "acrobot",
        kind: EnvKind::Discrete,
        cpu_browser: true,
        cpu_pixel: false,
        cpu_normalization: true,
        pixel_render: false,
        resident_state: false,
        dims: (6, 3),
        solved_threshold: Some(-100.0),
    },
    EnvSpec {
        name: "pendulum",
        kind: EnvKind::Continuous,
        cpu_browser: true,
        cpu_pixel: false,
        cpu_normalization: true,
        pixel_render: false,
        resident_state: true,
        dims: (3, 1),
        solved_threshold: Some(-200.0),
    },
    EnvSpec {
        name: "mountaincarcontinuous",
        kind: EnvKind::Continuous,
        cpu_browser: true,
        cpu_pixel: false,
        cpu_normalization: true,
        pixel_render: false,
        resident_state: true,
        dims: (2, 1),
        solved_threshold: Some(90.0),
    },
    EnvSpec {
        name: "pointmass",
        kind: EnvKind::Continuous,
        cpu_browser: true,
        cpu_pixel: false,
        cpu_normalization: true,
        pixel_render: false,
        resident_state: true,
        dims: (4, 2),
        // No published/measured solve bar for this Oniro-native env.
        solved_threshold: None,
    },
    // Taxi uses the native host/vector path. Keep it out of the compact CPU browser roster.
    EnvSpec {
        name: "taxi",
        kind: EnvKind::Discrete,
        cpu_browser: false,
        cpu_pixel: false,
        cpu_normalization: true,
        pixel_render: false,
        resident_state: false,
        dims: (4, 6),
        solved_threshold: None,
    },
    #[cfg(feature = "gymnasium_rapier")]
    EnvSpec {
        name: "lander",
        kind: EnvKind::Discrete,
        cpu_browser: false,
        cpu_pixel: false,
        cpu_normalization: true,
        pixel_render: false,
        resident_state: false,
        dims: (9, 4),
        solved_threshold: None,
    },
    #[cfg(feature = "gymnasium_rapier")]
    EnvSpec {
        name: "pusher",
        kind: EnvKind::Continuous,
        cpu_browser: false,
        cpu_pixel: false,
        cpu_normalization: true,
        pixel_render: false,
        resident_state: false,
        dims: (10, 2),
        solved_threshold: None,
    },
];

#[must_use]
pub(crate) fn env_spec(name: &str) -> Option<&'static EnvSpec> {
    ENVS.iter().find(|spec| spec.name == name)
}
