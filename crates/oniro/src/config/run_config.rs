use serde::{Deserialize, Serialize};
use std::fs::OpenOptions;
use std::path::{Path, PathBuf};

use crate::config::{
    DqnSection, DreamerSection, PpoSection, QLearningSection, ReinforceContinuousSection,
    RunSection, SacSection, SmoothingSection, TdMpc2ContinuousSection, TdMpc2Section, Tier,
    TrainSection, WorldModelSection,
};
use crate::oniro_error::{OniroError, Result};
use crate::validation;
use std::fs;

/// The longest file name the supported Unix filesystems hold: Linux and macOS both cap one path
/// component at 255 bytes.
const MAX_PATH_COMPONENT_BYTES: usize = 255;

/// Bytes of the longest `-<n>` suffix the artifact adapter appends when claiming a sibling of a
/// taken run directory (`-1001`, after [`RunConfig::MAX_RUN_DIR_SIBLINGS`] siblings).
#[cfg(feature = "gymnasium")]
const MAX_RUN_DIR_SUFFIX_BYTES: usize =
    1 + (RunConfig::MAX_RUN_DIR_SIBLINGS + 1).ilog10() as usize + 1;

/// The longest run directory name `<timestamp>-<slug>` a config may ask for: every sibling the
/// artifact adapter can claim for it must still fit one path component.
#[cfg(feature = "gymnasium")]
const MAX_RUN_DIR_NAME_BYTES: usize = MAX_PATH_COMPONENT_BYTES - MAX_RUN_DIR_SUFFIX_BYTES;

/// Validate a path component used in the run directory name.
fn validate_component(name: &str, value: &str) -> Result<()> {
    if value.is_empty()
        || value == "."
        || value == ".."
        || value.contains('/')
        || value.contains('\\')
        || value.contains("..")
        || value.contains('\0')
    {
        return Err(OniroError::InvalidConfig(format!(
            "{name} must be a single safe path component"
        )));
    }
    Ok(())
}

/// Configuration for one run, including `[run]`, `[train]`, and algorithm sections.
///
/// Missing sections and fields use their defaults; optional `q_learning` defaults to `None`.
/// Unknown fields cause an error.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RunConfig {
    /// Run identity, output, tier, seed, length, and schedule (`[run]`).
    pub run: RunSection,
    /// Algorithm, environment, discount and shared network settings (`[train]`).
    pub train: TrainSection,
    /// Dreamer hyperparameters and stabilization toggles (`algo = "dreamer"`). The EMA target
    /// critic is on by default; other stabilization toggles are off.
    pub dreamer: DreamerSection,
    /// TD-MPC2 hyperparameters (`algo = "tdmpc2"`).
    pub tdmpc2: TdMpc2Section,
    /// World-model architecture, KL, training and curriculum for `algo = "dreamer"`.
    pub world_model: WorldModelSection,
    /// Continuous REINFORCE hyperparameters (`algo = "reinforce"` on a continuous environment
    /// such as Pendulum).
    pub reinforce_continuous: ReinforceContinuousSection,
    /// Continuous TD-MPC2 hyperparameters (`algo = "tdmpc2"` on a continuous environment such as
    /// Pendulum).
    pub tdmpc2_continuous: TdMpc2ContinuousSection,
    /// PPO hyperparameters (`algo = "ppo"`, discrete or continuous). `seed` comes from `[run]`,
    /// iterations from `run.steps`, and `gamma` from `[train]`.
    pub ppo: PpoSection,
    /// SAC hyperparameters (`algo = "sac"`, discrete or continuous). `seed` comes from `[run]`,
    /// iterations from `run.steps`, and `gamma` from `[train]`.
    pub sac: SacSection,
    /// GPU-resident DQN hyperparameters (`algo = "dqn"`), available only with `[run] tier = "gpu"`
    /// and `--features wedge`, for vector and `[train] pixel` observations. Defaults match the
    /// resident mapper's fixed values. Iterations come from `run.steps`, `num_envs` and `seed` from
    /// `[run]`, and `hidden`, `learning_rate`, and `gamma` from `[train]`.
    pub dqn: DqnSection,
    /// Cross-family policy-smoothness controls. Off by default; validation rejects unsupported
    /// family/tier combinations. An all-default section is omitted from `config.toml` and from
    /// the evaluation config hash.
    #[serde(skip_serializing_if = "SmoothingSection::is_default")]
    pub smoothing: SmoothingSection,
    /// Optional managed Taxi Q-learning exploration schedule. `None` uses the section defaults
    /// and is omitted from `config.toml` and from the evaluation config hash.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub q_learning: Option<QLearningSection>,
}

impl RunConfig {
    const MAX_INPUT_BYTES: usize = 256 * 1024;
    /// How many `-<n>` siblings (`-2` through `-1001`) the artifact adapter tries once the run
    /// directory a config asks for is taken; [`Self::validate_claimable_run_dir_name`] reserves the
    /// longest one's bytes.
    #[cfg(feature = "gymnasium")]
    pub(crate) const MAX_RUN_DIR_SIBLINGS: usize = 1000;

    /// Parse and validate a run config from TOML text.
    ///
    /// # Errors
    ///
    /// Returns an error if `toml` does not deserialize into a run config, or if the result fails
    /// validation.
    pub fn from_toml_str(toml: &str) -> Result<Self> {
        let config: Self = toml::from_str(toml)?;
        config.validate()?;
        Ok(config)
    }

    /// Read, parse and validate a run config file.
    ///
    /// # Errors
    ///
    /// Returns an error if `path` is not a regular file (a symlink is refused), cannot be opened
    /// or read, exceeds the 256 KiB read limit, is not valid UTF-8, or fails
    /// [`Self::from_toml_str`].
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        use std::io::Read as _;

        let path = path.as_ref();
        let file_type = fs::symlink_metadata(path)?.file_type();
        if !file_type.is_file() {
            let kind = if file_type.is_symlink() {
                "a symlink"
            } else if file_type.is_dir() {
                "a directory"
            } else {
                "a special file"
            };
            return Err(OniroError::InvalidConfig(format!(
                "run config path {} must be a regular file, not {kind}",
                path.display()
            )));
        }

        let mut options = OpenOptions::new();
        options.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC);
        }
        let input = options.open(path)?;
        let metadata = input.metadata()?;
        if !metadata.is_file() {
            return Err(OniroError::InvalidConfig(
                "run config path changed before it could be opened as a regular file".to_string(),
            ));
        }
        let declared = usize::try_from(metadata.len()).unwrap_or(usize::MAX);
        if declared > Self::MAX_INPUT_BYTES {
            return Err(OniroError::InvalidConfig(format!(
                "run config exceeds the {}-byte read limit",
                Self::MAX_INPUT_BYTES
            )));
        }
        let mut bytes = Vec::with_capacity(declared.min(8 * 1024));
        input
            .take(Self::MAX_INPUT_BYTES as u64 + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() > Self::MAX_INPUT_BYTES {
            return Err(OniroError::InvalidConfig(format!(
                "run config exceeds the {}-byte read limit",
                Self::MAX_INPUT_BYTES
            )));
        }
        let text = String::from_utf8(bytes).map_err(|error| {
            OniroError::InvalidConfig(format!("run config is not valid UTF-8: {error}"))
        })?;
        Self::from_toml_str(&text)
    }

    /// Serialize this config as pretty-printed TOML.
    ///
    /// # Errors
    ///
    /// Returns an error if TOML serialization fails.
    pub fn to_toml_string(&self) -> Result<String> {
        Ok(toml::to_string_pretty(self)?)
    }

    /// Set the directory where this run writes its artifacts.
    #[must_use]
    pub fn with_run_root(mut self, root: impl Into<PathBuf>) -> Self {
        self.run.root = root.into();
        self
    }

    /// Set the slug used in the run directory name.
    #[must_use]
    pub fn with_slug(mut self, slug: impl Into<String>) -> Self {
        self.run.slug = slug.into();
        self
    }

    /// Set the timestamp used in the run directory name.
    #[must_use]
    pub fn with_timestamp(mut self, timestamp: impl Into<String>) -> Self {
        self.run.timestamp = timestamp.into();
        self
    }

    /// Set the number of training steps for the run.
    #[must_use]
    pub const fn with_steps(mut self, steps: u64) -> Self {
        self.run.steps = steps;
        self
    }

    /// Pin the compute tier, usually to keep a test on one trainer. With [`Tier::Auto`], a build
    /// using `--features wedge` may route to GPU-resident code instead of the CPU trainer.
    #[must_use]
    pub const fn with_tier(mut self, tier: Tier) -> Self {
        self.run.tier = tier;
        self
    }

    /// Set the seed used by the run.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.run.seed = seed;
        self
    }

    /// The concrete tier a run of this config uses in this build: [`Tier::Auto`] resolved from
    /// the registry's capability records and the compiled features exactly as the run resolves
    /// it, after the same validation. A config the run would refuse is refused here with the
    /// run's error.
    ///
    /// API policy: `supported` — `docs/api_policy.md` (`helper:resolved-tier`).
    ///
    /// # Errors
    ///
    /// Returns the run's validation error if the run would refuse this config.
    pub fn resolved_tier(&self) -> Result<Tier> {
        validation::ResolvedRunPlan::resolve(self).map(|plan| plan.tier)
    }

    pub(crate) fn validate(&self) -> Result<()> {
        validate_component("slug", &self.run.slug)?;
        validate_component("timestamp", &self.run.timestamp)?;
        // A name no filesystem can hold passes the component rules and would fail only when the
        // run claims its directory, after creating `[run] root`. No run directory can exist under
        // such a name, so an archived config never trips this.
        let dir_name_bytes = self.run_dir_name_bytes();
        if dir_name_bytes > MAX_PATH_COMPONENT_BYTES {
            return Err(OniroError::InvalidConfig(format!(
                "the run directory name `<timestamp>-<slug>` is {dir_name_bytes} bytes, above the \
                 {MAX_PATH_COMPONENT_BYTES}-byte file-name limit; shorten `[run] slug` or \
                 `[run] timestamp`"
            )));
        }
        validation::ResolvedRunPlan::resolve(self).map(|_| ())
    }

    /// The stricter name limit for claiming a NEW run directory: every `-<n>` sibling the artifact
    /// adapter can claim must still fit one path component. Only the claim checks it, so an
    /// archived config from a run that claimed a longer name still evaluates and exports.
    #[cfg(feature = "gymnasium")]
    pub(crate) fn validate_claimable_run_dir_name(&self) -> Result<()> {
        let dir_name_bytes = self.run_dir_name_bytes();
        if dir_name_bytes > MAX_RUN_DIR_NAME_BYTES {
            return Err(OniroError::InvalidConfig(format!(
                "the run directory name `<timestamp>-<slug>` is {dir_name_bytes} bytes, above the \
                 {MAX_RUN_DIR_NAME_BYTES}-byte limit for a new run (the \
                 {MAX_PATH_COMPONENT_BYTES}-byte file-name limit less \
                 {MAX_RUN_DIR_SUFFIX_BYTES} bytes for a `-<n>` collision suffix); shorten \
                 `[run] slug` or `[run] timestamp`"
            )));
        }
        Ok(())
    }

    #[must_use]
    const fn run_dir_name_bytes(&self) -> usize {
        self.run.timestamp.len() + 1 + self.run.slug.len()
    }

    /// The run directory this config ASKS for — a candidate, not the run's path. Since nothing
    /// generates `[run] timestamp`, a rerun resolves here again, so the artifact adapter hands out
    /// this path only while it is free and a `-<n>` sibling otherwise; the directory a run actually
    /// wrote is [`crate::RunResult::run_dir`].
    #[cfg(feature = "gymnasium")]
    #[must_use]
    pub(crate) fn run_dir(&self) -> PathBuf {
        self.run
            .root
            .join(format!("{}-{}", self.run.timestamp, self.run.slug))
    }
}
