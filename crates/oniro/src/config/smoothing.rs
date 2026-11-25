use oniro_derive::ConfigSchema;
use serde::{Deserialize, Serialize};

/// Optional policy-smoothness measurement settings in `[smoothing]`.
///
/// Measurement is off by default. Serialization omits an all-default section from archived
/// `config.toml`. The registry rejects unsupported algorithm, environment, and tier combinations.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, ConfigSchema)]
// Reject unknown keys, matching this section's `ConfigSchema` (`"additionalProperties": false`).
#[serde(default, deny_unknown_fields)]
pub struct SmoothingSection {
    /// Measure executed collection actions and write `action.smoothness` events at each
    /// measurement interval. This does not change training.
    pub measure: bool,
}

impl SmoothingSection {
    /// True when the section requests no smoothing behavior; serialization omits it.
    #[must_use]
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}
