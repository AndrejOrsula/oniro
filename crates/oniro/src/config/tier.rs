use serde::{Deserialize, Serialize};

/// Compute tier used for training or evaluation: CPU or GPU-resident (`crate::wedge`).
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Serialize,
    Deserialize,
    Default,
    oniro_derive::ConfigSchemaEnum,
)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum Tier {
    /// Use the GPU-resident trainer when built with `--features wedge` and the environment has a
    /// resident-state path; otherwise use the CPU trainer.
    #[default]
    Auto,
    /// Force the CPU trainer.
    Cpu,
    /// Require the GPU-resident trainer. Errors without `--features wedge` or a resident path.
    Gpu,
}
