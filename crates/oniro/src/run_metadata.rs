//! Versioned wire metadata stored beside a completed run's checkpoints.
//!
//! This is deliberately separate from [`crate::RunResult`] and [`crate::EvalReport`], which are
//! domain results rather than persisted formats.

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

#[cfg(not(target_family = "wasm"))]
use cap_primitives::{ambient_authority, fs as cap_fs};

use crate::Tier;
use crate::config::Q_LEARNING_MAX_EPISODE_STEPS;
#[cfg(feature = "gymnasium")]
use crate::registry;
#[cfg(feature = "gymnasium")]
use crate::registry::EnvKind;
#[cfg(feature = "gymnasium")]
use crate::toolkit::obs_layout::ObsLayout;
#[cfg(feature = "wedge")]
use crate::wedge::exec;
#[cfg(test)]
use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;
use std::ffi::OsString;
use std::fmt::Display;
use std::fs::File;
use std::io;
use std::io::BufWriter;
#[cfg(all(feature = "gymnasium", not(target_family = "wasm")))]
use std::io::ErrorKind;
#[cfg(not(target_family = "wasm"))]
use std::path;
use std::path::Component;
#[cfg(not(target_family = "wasm"))]
use std::sync::Arc;

/// Lowercase hexadecimal digits of `bytes`; digest 0.11 outputs do not implement `LowerHex`.
#[must_use]
pub(crate) fn lower_hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(char::from(DIGITS[usize::from(byte >> 4)]));
        out.push(char::from(DIGITS[usize::from(byte & 0x0f)]));
    }
    out
}

#[must_use]
fn sha256_prefixed(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};

    format!("sha256:{}", lower_hex(&Sha256::digest(bytes)))
}

fn validate_sha256(label: &str, digest: &str) -> crate::Result<()> {
    let hex = digest.strip_prefix("sha256:").unwrap_or_default();
    let lowercase_hex = |byte: u8| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte);
    if hex.len() != 64 || !hex.bytes().all(lowercase_hex) {
        return Err(crate::OniroError::ArtifactCompatibility(format!(
            "{label} must be `sha256:` plus 64 lowercase hex digits"
        )));
    }
    Ok(())
}

/// Maximum serialized JSON replay payload a checkpoint writes under the schema-3 artifact
/// contract, the only limit a manifest may record, and the largest `replay.json` any reader
/// accepts.
pub(crate) const MAX_JSON_REPLAY_BYTES: u64 = 1024 * 1024 * 1024;
#[cfg_attr(
    not(feature = "gymnasium"),
    expect(dead_code, reason = "only the `gymnasium` feature uses this item")
)]
pub(crate) const MAX_SMALL_JSON_ARTIFACT_BYTES: u64 = 1024 * 1024;
pub(crate) const MAX_ARTIFACT_FILES: usize = 256;
pub(crate) const MAX_ARTIFACT_FILENAME_BYTES: usize = 255;

pub(crate) fn validate_artifact_filename(file: &str) -> crate::Result<()> {
    let path = Path::new(file);
    if file.is_empty()
        || file.len() > MAX_ARTIFACT_FILENAME_BYTES
        || file.contains('\0')
        || matches!(file, "." | "..")
        || path.is_absolute()
        || path.components().count() != 1
        || file == ArtifactManifest::FILE_NAME
    {
        return Err(crate::OniroError::ArtifactCompatibility(format!(
            "artifact manifest contains invalid required filename {file:?}"
        )));
    }
    Ok(())
}

/// Action-space identity persisted independently from mutable `config.toml`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum ArtifactActionKind {
    Discrete,
    Continuous,
}

/// Immutable identity of the model and environment represented by one checkpoint generation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RunIdentity {
    pub schema_version: u32,
    pub family: String,
    pub environment: String,
    pub action_kind: ArtifactActionKind,
    pub concrete_tier: Tier,
    pub normalize_obs: bool,
    pub normalize_reward: bool,
    pub normalize_epsilon: f64,
    pub architecture_fingerprint: String,
}

impl RunIdentity {
    pub(crate) const SCHEMA_VERSION: u32 = 1;

    #[cfg(feature = "gymnasium")]
    pub(crate) fn from_config(
        config: &crate::RunConfig,
        concrete_tier: Tier,
    ) -> crate::Result<Self> {
        if concrete_tier == Tier::Auto {
            return Err(crate::OniroError::InvalidConfig(
                "run identity requires a concrete Cpu/Gpu tier, not Auto".to_string(),
            ));
        }
        let env = registry::env_spec(&config.train.env).ok_or_else(|| {
            crate::OniroError::InvalidConfig(format!(
                "cannot build run identity for unknown environment {:?}",
                config.train.env
            ))
        })?;
        let action_kind = match env.kind {
            EnvKind::Discrete => ArtifactActionKind::Discrete,
            EnvKind::Continuous => ArtifactActionKind::Continuous,
        };
        let canonical = ArchitectureDescriptor::from_config(config, action_kind)?;
        let canonical = serde_json::to_vec(&canonical)?;
        let fingerprint = sha256_prefixed(&canonical);

        Ok(Self {
            schema_version: Self::SCHEMA_VERSION,
            family: config.train.algo.clone(),
            environment: config.train.env.clone(),
            action_kind,
            concrete_tier,
            normalize_obs: config.train.normalize_obs,
            normalize_reward: config.train.normalize_reward,
            normalize_epsilon: config.train.normalize_epsilon,
            architecture_fingerprint: fingerprint,
        })
    }

    fn validate(&self) -> crate::Result<()> {
        if self.schema_version != Self::SCHEMA_VERSION {
            return Err(crate::OniroError::ArtifactCompatibility(format!(
                "unsupported run identity schema {} (supported: {})",
                self.schema_version,
                Self::SCHEMA_VERSION
            )));
        }
        if self.concrete_tier == Tier::Auto {
            return Err(crate::OniroError::ArtifactCompatibility(
                "run identity records non-concrete tier Auto".to_string(),
            ));
        }
        if self.family.is_empty() || self.environment.is_empty() {
            return Err(crate::OniroError::ArtifactCompatibility(
                "run identity family/environment must be non-empty".to_string(),
            ));
        }
        if !self.normalize_epsilon.is_finite() || self.normalize_epsilon <= 0.0 {
            return Err(crate::OniroError::ArtifactCompatibility(format!(
                "run identity normalize_epsilon must be finite and positive, got {}",
                self.normalize_epsilon
            )));
        }
        validate_sha256(
            "run identity architecture_fingerprint",
            &self.architecture_fingerprint,
        )?;
        Ok(())
    }
}

/// Evaluation inputs bound into a committed generation independently from mutable `config.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct EvaluationSpec {
    pub schema_version: u32,
    /// Digest of the complete evaluation-relevant config after output-only and training-length
    /// fields are normalized and `Tier::Auto` is replaced by the committed concrete tier.
    pub config_sha256: String,
    pub seed: u64,
    pub max_episode_steps: usize,
}

/// Configured upper step ceiling used by a managed checkpoint evaluation for one family.
///
/// PPO, SAC, and DQN own an explicit evaluation-horizon field. The other families use the shared
/// `[train] max_episode_steps` cap for both collection and checkpoint evaluation. Keeping this
/// selector beside [`EvaluationSpec`] makes persisted provenance and runtime dispatch consume one
/// definition.
pub(crate) fn evaluation_step_limit(config: &crate::RunConfig) -> crate::Result<usize> {
    match config.train.algo.as_str() {
        "dqn" => Ok(config.dqn.eval_steps),
        "ppo" => Ok(config.ppo.eval_max_steps),
        "sac" => Ok(config.sac.eval_max_steps),
        "q_learning" => Ok(Q_LEARNING_MAX_EPISODE_STEPS),
        "dreamer" | "reinforce" | "tdmpc2" => Ok(config.train.max_episode_steps),
        family => Err(crate::OniroError::InvalidConfig(format!(
            "unknown algorithm family {family:?} while deriving evaluation provenance"
        ))),
    }
}

#[cfg_attr(
    not(feature = "gymnasium"),
    expect(dead_code, reason = "only the `gymnasium` feature uses this item")
)]
impl EvaluationSpec {
    const SCHEMA_VERSION: u32 = 2;

    pub(crate) fn from_config(
        config: &crate::RunConfig,
        concrete_tier: Tier,
    ) -> crate::Result<Self> {
        if concrete_tier == Tier::Auto {
            return Err(crate::OniroError::InvalidConfig(
                "evaluation specification requires a concrete Cpu/Gpu tier, not Auto".to_string(),
            ));
        }
        let mut canonical = config.clone();
        canonical.run.root = PathBuf::new();
        canonical.run.slug.clear();
        canonical.run.timestamp.clear();
        canonical.run.steps = 0;
        canonical.run.schedule_steps = None;
        canonical.run.schedule_offset = 0;
        canonical.run.tier = concrete_tier;
        let config_sha256 = sha256_prefixed(&serde_json::to_vec(&canonical)?);
        let spec = Self {
            schema_version: Self::SCHEMA_VERSION,
            config_sha256,
            seed: config.run.seed,
            max_episode_steps: evaluation_step_limit(config)?,
        };
        spec.validate()?;
        Ok(spec)
    }

    fn validate(&self) -> crate::Result<()> {
        if self.schema_version != Self::SCHEMA_VERSION {
            return Err(crate::OniroError::ArtifactCompatibility(format!(
                "unsupported evaluation specification schema {} (supported: {})",
                self.schema_version,
                Self::SCHEMA_VERSION
            )));
        }
        validate_sha256("evaluation config_sha256", &self.config_sha256)?;
        if self.max_episode_steps == 0 {
            return Err(crate::OniroError::ArtifactCompatibility(
                "evaluation max_episode_steps must be greater than zero".to_string(),
            ));
        }
        Ok(())
    }

    pub(crate) fn ensure_matches(
        &self,
        config: &crate::RunConfig,
        concrete_tier: Tier,
    ) -> crate::Result<()> {
        let archived = Self::from_config(config, concrete_tier)?;
        if &archived != self {
            return Err(crate::OniroError::ArtifactCompatibility(format!(
                "archived evaluation config differs from the committed specification: expected \
                 seed={}, max_episode_steps={}, config_sha256={}; found seed={}, \
                 max_episode_steps={}, config_sha256={}",
                self.seed,
                self.max_episode_steps,
                self.config_sha256,
                archived.seed,
                archived.max_episode_steps,
                archived.config_sha256
            )));
        }
        Ok(())
    }
}

#[cfg(feature = "gymnasium")]
#[derive(Serialize)]
struct ArchitectureDescriptor {
    schema_version: u32,
    pixel_side: Option<usize>,
    shape: ArchitectureShape,
}

#[cfg(feature = "gymnasium")]
#[derive(Serialize)]
#[serde(tag = "family", rename_all = "snake_case")]
enum ArchitectureShape {
    Reinforce {
        hidden: usize,
    },
    Ppo {
        hidden: usize,
    },
    Sac {
        hidden: usize,
    },
    Dqn {
        hidden: usize,
    },
    QLearning {
        states: usize,
        actions: usize,
    },
    TdMpc2 {
        latent: usize,
        hidden: usize,
        num_q: usize,
    },
    Dreamer {
        rssm_hidden: usize,
        rssm_groups: usize,
        rssm_classes: usize,
        rssm_feature: usize,
        value_bins: usize,
        /// A shape parameter, not a tuning knob — `>= 2` widens the RSSM reward head from one
        /// scalar column to that many two-hot logits. Part of the descriptor because different
        /// `[world_model.rssm] reward_bins` values produce incompatible reward heads that resume
        /// must distinguish at identity rather than failing during weight loading.
        rssm_reward_bins: usize,
    },
}

#[cfg(feature = "gymnasium")]
impl ArchitectureDescriptor {
    const SCHEMA_VERSION: u32 = 1;

    fn from_config(
        config: &crate::RunConfig,
        action_kind: ArtifactActionKind,
    ) -> crate::Result<Self> {
        let shape = match config.train.algo.as_str() {
            "reinforce" => ArchitectureShape::Reinforce {
                hidden: match action_kind {
                    ArtifactActionKind::Discrete => config.train.hidden,
                    ArtifactActionKind::Continuous => config.reinforce_continuous.hidden,
                },
            },
            "ppo" => ArchitectureShape::Ppo {
                hidden: config.ppo.hidden,
            },
            "sac" => ArchitectureShape::Sac {
                hidden: config.sac.hidden,
            },
            "dqn" => ArchitectureShape::Dqn {
                hidden: config.train.hidden,
            },
            "q_learning" => ArchitectureShape::QLearning {
                states: 500,
                actions: 6,
            },
            "tdmpc2" => match action_kind {
                ArtifactActionKind::Discrete => ArchitectureShape::TdMpc2 {
                    latent: config.tdmpc2.latent,
                    hidden: config.tdmpc2.hidden,
                    num_q: config.tdmpc2.num_q,
                },
                ArtifactActionKind::Continuous => ArchitectureShape::TdMpc2 {
                    latent: config.tdmpc2_continuous.latent,
                    hidden: config.tdmpc2_continuous.hidden,
                    num_q: config.tdmpc2_continuous.num_q,
                },
            },
            "dreamer" => ArchitectureShape::Dreamer {
                rssm_hidden: config.world_model.rssm.hidden,
                rssm_groups: config.world_model.rssm.groups,
                rssm_classes: config.world_model.rssm.classes,
                rssm_feature: config.world_model.rssm.feature,
                value_bins: config.dreamer.value_bins,
                rssm_reward_bins: config.world_model.rssm.reward_bins,
            },
            other => {
                return Err(crate::OniroError::InvalidConfig(format!(
                    "cannot fingerprint unknown algorithm family {other:?}"
                )));
            }
        };
        Ok(Self {
            schema_version: Self::SCHEMA_VERSION,
            pixel_side: config.train.pixel,
            shape,
        })
    }
}

/// Replay encoding and hard allocation limit promised by a checkpoint manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ReplayPayloadPolicy {
    pub format: String,
    pub max_bytes: u64,
}

impl Default for ReplayPayloadPolicy {
    fn default() -> Self {
        Self {
            format: "json-v1".to_string(),
            max_bytes: MAX_JSON_REPLAY_BYTES,
        }
    }
}

/// Versioned commit record for one complete checkpoint generation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ArtifactManifest {
    pub schema_version: u32,
    pub generation: u64,
    pub identity: RunIdentity,
    pub evaluation: EvaluationSpec,
    pub required_files: Vec<String>,
    /// SHA-256 for every required file, keyed by its validated single-component filename.
    pub file_sha256: BTreeMap<String, String>,
    pub replay: ReplayPayloadPolicy,
}

#[cfg_attr(
    not(feature = "gymnasium"),
    expect(dead_code, reason = "only the `gymnasium` feature uses this item")
)]
impl ArtifactManifest {
    pub(crate) const SCHEMA_VERSION: u32 = 3;
    pub(crate) const FILE_NAME: &'static str = "manifest.json";

    pub(crate) fn try_new(
        identity: RunIdentity,
        evaluation: EvaluationSpec,
        generation: u64,
        mut required_files: Vec<String>,
    ) -> crate::Result<Self> {
        required_files.sort_unstable();
        required_files.dedup();
        let manifest = Self {
            schema_version: Self::SCHEMA_VERSION,
            generation,
            identity,
            evaluation,
            required_files,
            file_sha256: BTreeMap::new(),
            replay: ReplayPayloadPolicy::default(),
        };
        manifest.validate_draft()?;
        Ok(manifest)
    }

    /// Bind a structurally validated draft to the exact bytes of every required file.
    pub(crate) fn with_file_sha256(
        mut self,
        file_sha256: BTreeMap<String, String>,
    ) -> crate::Result<Self> {
        self.file_sha256 = file_sha256;
        self.validate()?;
        Ok(self)
    }

    pub(crate) fn from_slice(bytes: &[u8]) -> crate::Result<Self> {
        let manifest: Self =
            parse_versioned_json(bytes, "artifact manifest", &[Self::SCHEMA_VERSION])?;
        manifest.validate()?;
        Ok(manifest)
    }

    fn validate_common(&self) -> crate::Result<()> {
        if self.schema_version != Self::SCHEMA_VERSION {
            return Err(crate::OniroError::ArtifactCompatibility(format!(
                "unsupported artifact manifest schema {} (supported: {})",
                self.schema_version,
                Self::SCHEMA_VERSION
            )));
        }
        if self.generation == 0 {
            return Err(crate::OniroError::ArtifactCompatibility(
                "artifact manifest generation must be at least 1".to_string(),
            ));
        }
        self.identity.validate()?;
        self.evaluation.validate()?;
        if self.required_files.is_empty() {
            return Err(crate::OniroError::ArtifactCompatibility(
                "artifact manifest required_files must not be empty".to_string(),
            ));
        }
        if self.required_files.len() > MAX_ARTIFACT_FILES {
            return Err(crate::OniroError::ArtifactCompatibility(format!(
                "artifact manifest lists {} required files, maximum is {MAX_ARTIFACT_FILES}",
                self.required_files.len()
            )));
        }
        if self
            .required_files
            .windows(2)
            .any(|pair| pair[0] >= pair[1])
        {
            return Err(crate::OniroError::ArtifactCompatibility(
                "artifact manifest required_files must be sorted and unique".to_string(),
            ));
        }
        for file in &self.required_files {
            validate_artifact_filename(file)?;
        }
        let supported = ReplayPayloadPolicy::default();
        if self.replay != supported {
            return Err(crate::OniroError::ArtifactCompatibility(format!(
                "unsupported replay policy format {:?}/limit {} (supported: json-v1/{MAX_JSON_REPLAY_BYTES})",
                self.replay.format, self.replay.max_bytes
            )));
        }
        Ok(())
    }

    /// Validate the pre-commit shape. Digests are populated only after `meta.json` is staged.
    pub(crate) fn validate_draft(&self) -> crate::Result<()> {
        self.validate_common()?;
        if !self.file_sha256.is_empty() {
            return Err(crate::OniroError::ArtifactCompatibility(
                "artifact manifest draft must not contain file digests".to_string(),
            ));
        }
        Ok(())
    }

    pub(crate) fn validate(&self) -> crate::Result<()> {
        self.validate_common()?;
        if !self.file_sha256.keys().eq(self.required_files.iter()) {
            return Err(crate::OniroError::ArtifactCompatibility(
                "artifact manifest file_sha256 keys must exactly match required_files".to_string(),
            ));
        }
        for (file, digest) in &self.file_sha256 {
            validate_sha256(&format!("artifact manifest SHA-256 for {file:?}"), digest)?;
        }
        Ok(())
    }
}

fn parse_versioned_json<T: DeserializeOwned>(
    bytes: &[u8],
    kind: &str,
    supported: &[u32],
) -> crate::Result<T> {
    let value: serde_json::Value = serde_json::from_slice(bytes)?;
    require_schema_version(&value, kind, supported)?;
    Ok(serde_json::from_value(value)?)
}

fn require_schema_version(
    value: &serde_json::Value,
    kind: &str,
    supported: &[u32],
) -> crate::Result<u32> {
    let version = value
        .get("schema_version")
        .and_then(serde_json::Value::as_u64)
        .and_then(|version| u32::try_from(version).ok())
        .ok_or_else(|| {
            crate::OniroError::ArtifactCompatibility(format!(
                "{kind} has no valid integer schema_version"
            ))
        })?;
    if !supported.contains(&version) {
        return Err(crate::OniroError::ArtifactCompatibility(format!(
            "unsupported {kind} schema {version} (supported: {supported:?})"
        )));
    }
    Ok(version)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AtomicWritePoint {
    Create,
    PartialWrite,
    Flush,
    FileSync,
    Rename,
}

#[cfg(test)]
#[derive(Clone, Copy)]
struct AtomicWriteFailure {
    point: AtomicWritePoint,
    label: Option<&'static str>,
}

#[cfg(test)]
thread_local! {
    static ATOMIC_WRITE_FAILURE: Cell<Option<AtomicWriteFailure>> =
        const { Cell::new(None) };
}

/// One-shot failure used only by in-module crash-safety tests. Keeping this state thread-local
/// makes the fault deterministic even while unrelated unit tests run in parallel, and taking the
/// point at the start of [`atomic_write`] means the real caller—not a copied test pipeline—is
/// exercised.
#[cfg(test)]
pub(crate) struct AtomicWriteFailureGuard {
    previous: Option<AtomicWriteFailure>,
}

#[cfg(test)]
#[must_use]
pub(crate) fn inject_atomic_write_failure(point: AtomicWritePoint) -> AtomicWriteFailureGuard {
    inject_atomic_write_failure_schedule(point, None)
}

#[cfg(all(test, feature = "gymnasium"))]
#[must_use]
pub(crate) fn inject_atomic_write_failure_for_label(
    point: AtomicWritePoint,
    label: &'static str,
) -> AtomicWriteFailureGuard {
    inject_atomic_write_failure_schedule(point, Some(label))
}

#[cfg(test)]
#[must_use]
fn inject_atomic_write_failure_schedule(
    point: AtomicWritePoint,
    label: Option<&'static str>,
) -> AtomicWriteFailureGuard {
    let previous = ATOMIC_WRITE_FAILURE
        .with(|failure| failure.replace(Some(AtomicWriteFailure { point, label })));
    AtomicWriteFailureGuard { previous }
}

#[cfg(test)]
impl Drop for AtomicWriteFailureGuard {
    fn drop(&mut self) {
        ATOMIC_WRITE_FAILURE.with(|failure| failure.set(self.previous.take()));
    }
}

/// Atomically replace one authoritative artifact with a flushed and synced sibling.
#[cfg(test)]
pub(crate) fn atomic_write(path: &Path, bytes: &[u8], label: &str) -> crate::Result<()> {
    let target = StableWriteTarget::open(path, label)?;
    target.atomic_write(bytes, label)
}

#[cfg_attr(
    not(test),
    expect(
        clippy::missing_const_for_fn,
        reason = "the test build reads a thread-local failure schedule, which is not const"
    )
)]
#[must_use]
fn scheduled_write_failure(label: &str) -> Option<AtomicWritePoint> {
    #[cfg(test)]
    let fail_at = ATOMIC_WRITE_FAILURE.with(|failure| match failure.get() {
        Some(schedule) if schedule.label.is_none_or(|expected| expected == label) => {
            failure.set(None);
            Some(schedule.point)
        }
        _ => None,
    });
    #[cfg(not(test))]
    let fail_at = None;
    #[cfg(not(test))]
    let _ = label;
    fail_at
}

#[cfg(test)]
pub(crate) fn atomic_write_injected(
    path: &Path,
    bytes: &[u8],
    label: &str,
    fail_at: AtomicWritePoint,
) -> crate::Result<()> {
    let _guard = inject_atomic_write_failure(fail_at);
    atomic_write(path, bytes, label)
}

#[cfg(test)]
fn atomic_write_pipeline(
    path: &Path,
    bytes: &[u8],
    label: &str,
    after_phase: impl FnMut(AtomicWritePoint) -> crate::Result<()>,
) -> crate::Result<()> {
    StableWriteTarget::open(path, label)?
        .write_pipeline(label, after_phase, |body| body.write_halves(bytes))
}

/// The write side of a staged body, handed to the producer of
/// [`StableWriteTarget::atomic_write_with`]: a buffered writer over the create-new staging
/// sibling, plus the [`AtomicWritePoint::PartialWrite`] boundary the producer marks once it has
/// written the first half of its body.
pub(crate) struct StagedBody<'a> {
    writer: BufWriter<File>,
    label: &'a str,
    after_phase: &'a mut dyn FnMut(AtomicWritePoint) -> crate::Result<()>,
    midpoint_reached: bool,
}

#[must_use]
fn staging_write_failed(label: &str, error: impl Display) -> crate::OniroError {
    crate::OniroError::Component(format!("{label} staging write failed: {error}"))
}

impl StagedBody<'_> {
    /// The labelled error for a failed write of the staged body.
    #[must_use]
    pub(crate) fn write_failed(&self, error: impl Display) -> crate::OniroError {
        staging_write_failed(self.label, error)
    }

    /// Mark the end of the body's first half: everything written so far reaches the staged file,
    /// then the [`AtomicWritePoint::PartialWrite`] point fires. Only the first mark counts; the
    /// pipeline marks a body that never marks itself once the whole body is written.
    pub(crate) fn midpoint(&mut self) -> crate::Result<()> {
        if self.midpoint_reached {
            return Ok(());
        }
        self.midpoint_reached = true;
        self.writer
            .flush()
            .map_err(|error| self.write_failed(error))?;
        (self.after_phase)(AtomicWritePoint::PartialWrite)
    }

    /// Write `bytes` split at their byte midpoint, the shape every slice body has always had.
    fn write_halves(&mut self, bytes: &[u8]) -> crate::Result<()> {
        let midpoint = bytes.len() / 2;
        self.write_all(&bytes[..midpoint])
            .map_err(|error| self.write_failed(error))?;
        self.midpoint()?;
        self.write_all(&bytes[midpoint..])
            .map_err(|error| self.write_failed(error))
    }
}

impl Write for StagedBody<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.writer.write(buf)
    }

    fn write_all(&mut self, buf: &[u8]) -> io::Result<()> {
        self.writer.write_all(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.writer.flush()
    }
}

impl StableWriteTarget {
    pub(crate) fn atomic_write(&self, bytes: &[u8], label: &str) -> crate::Result<()> {
        self.atomic_write_with(label, |body| body.write_halves(bytes))
    }

    /// [`Self::atomic_write`] with the staged body streamed by `produce` instead of copied from one
    /// slice, under the same guarantees: create-new staging sibling, flush, `sync_all`, rename,
    /// directory sync, and removal of the owned staging file on any failure, `produce`'s included.
    pub(crate) fn atomic_write_with(
        &self,
        label: &str,
        produce: impl FnOnce(&mut StagedBody<'_>) -> crate::Result<()>,
    ) -> crate::Result<()> {
        let fail_at = scheduled_write_failure(label);
        self.write_pipeline(
            label,
            |point| injected_failure(label, fail_at, point),
            produce,
        )
    }

    fn write_pipeline(
        &self,
        label: &str,
        mut after_phase: impl FnMut(AtomicWritePoint) -> crate::Result<()>,
        produce: impl FnOnce(&mut StagedBody<'_>) -> crate::Result<()>,
    ) -> crate::Result<()> {
        let target = self;
        let staged = target.staging_sibling();
        let mut created = false;
        let mut renamed = false;
        let write = (|| {
            let file = staged.create_new(&format!("{label} staging"))?;
            created = true;
            after_phase(AtomicWritePoint::Create)?;

            let mut body = StagedBody {
                writer: BufWriter::new(file),
                label,
                after_phase: &mut after_phase,
                midpoint_reached: false,
            };
            produce(&mut body)?;
            body.midpoint()?;
            // Draining the buffer writes the body's tail, so its failure is a write failure.
            let mut file = body
                .writer
                .into_inner()
                .map_err(|error| staging_write_failed(label, error.error()))?;
            file.flush().map_err(|error| {
                crate::OniroError::Component(format!("{label} staging flush failed: {error}"))
            })?;
            after_phase(AtomicWritePoint::Flush)?;
            file.sync_all().map_err(|error| {
                crate::OniroError::Component(format!("{label} staging sync failed: {error}"))
            })?;
            after_phase(AtomicWritePoint::FileSync)?;
            drop(file);

            target.rename_from(&staged, label)?;
            renamed = true;
            after_phase(AtomicWritePoint::Rename)?;
            target.directory.sync(label)
        })();

        // A failed create-new never grants ownership of another writer's staging name.
        if write.is_err() && created && !renamed {
            staged.remove();
        }
        write
    }
}

#[must_use]
pub(crate) fn staging_path(path: &Path) -> PathBuf {
    let mut staged_name = path.as_os_str().to_os_string();
    staged_name.push("-tmp");
    PathBuf::from(staged_name)
}

include!("run_metadata/storage.rs");
#[cfg(test)]
mod atomic_tests;
#[cfg(all(test, feature = "gymnasium", unix))]
mod claim_authority_design_tests;
#[cfg(all(test, not(feature = "gymnasium")))]
mod minimal_core_tests;
#[cfg(all(test, feature = "gymnasium"))]
mod tests;
