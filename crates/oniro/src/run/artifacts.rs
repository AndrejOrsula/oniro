//! Filesystem adapter for run artifacts: the one concrete, family-neutral checkpoint module.
//!
//! Oniro has one production storage implementation, so this stays a concrete deep module rather
//! than exposing a speculative storage trait. It owns path conventions, claiming, JSONL writes,
//! staged checkpoint-generation commits, manifest assembly, and pre-loader verification of
//! persisted run inputs. Orchestration hands the trainer-reported checkpoint ledger through
//! opaquely; every checkpoint filename, layout, and manifest rule lives behind this module.
//!
//! Native managed operations retain run/staging directory authority. Callers protect setup until
//! first-open and prevent concurrent artifact leaf-entry mutation, including generation names;
//! retained handles then prevent later ambient ancestor replacement from redirecting these writes.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

#[cfg(not(target_family = "wasm"))]
use cap_primitives::fs as cap_fs;
use sha2::{Digest, Sha256};

#[cfg(not(target_family = "wasm"))]
use crate::run_metadata;
use crate::run_metadata::{
    ArtifactManifest, EvaluationSpec, MAX_JSON_REPLAY_BYTES, MAX_SMALL_JSON_ARTIFACT_BYTES,
    RunIdentity, StableWriteTarget, StagedBody, WriteDirectory, lower_hex,
};
use crate::{MetricEvent, RunConfig, RunEvent, RunMeta, RunObserver, RunResult};
#[cfg(not(target_family = "wasm"))]
use std::io;
use std::io::ErrorKind;
use std::{iter, str};

/// How many `-<n>` siblings [`claim_run_dir`] tries before giving up. Config validation owns the
/// count, so the run directory name it admits leaves room for the longest suffix.
const MAX_RUN_DIR_SIBLINGS: usize = RunConfig::MAX_RUN_DIR_SIBLINGS;
const MAX_RUN_CONFIG_BYTES: usize = 256 * 1024;
const MAX_RUN_META_BYTES: usize = 256 * 1024;
const MAX_MANIFEST_BYTES: usize = 256 * 1024;
const MAX_CHECKPOINT_FILE_BYTES: u64 = 1024 * 1024 * 1024;
const MAX_CHECKPOINT_SET_BYTES: u64 = 4 * 1024 * 1024 * 1024;

#[derive(Debug)]
pub(super) struct CheckpointSnapshot {
    root: tempfile::TempDir,
}

impl CheckpointSnapshot {
    fn try_new() -> crate::Result<Self> {
        let root = tempfile::Builder::new()
            .prefix("oniro-verified-")
            .tempdir()?;
        fs::create_dir(root.path().join("checkpoints"))?;
        Ok(Self { root })
    }

    #[must_use]
    pub(super) fn run_dir(&self) -> &Path {
        self.root.path()
    }

    #[must_use]
    pub(super) fn checkpoint_dir(&self) -> PathBuf {
        self.root.path().join("checkpoints")
    }

    /// The actor weights and, when the run normalized observations, the normalization
    /// statistics the policy exporter needs, read from this verified snapshot.
    pub(super) fn read_policy_export_files(
        &self,
        normalize_obs: bool,
    ) -> crate::Result<(Vec<u8>, Option<Vec<u8>>)> {
        let checkpoint_dir = self.checkpoint_dir();
        let policy = fs::read(checkpoint_dir.join("policy.safetensors"))?;
        let norm_state = if normalize_obs {
            Some(fs::read(checkpoint_dir.join("norm_state.json"))?)
        } else {
            None
        };
        Ok((policy, norm_state))
    }
}

/// A committed generation that passed [`RunArtifacts::verify`]: its metadata, recorded identity,
/// generation counter, and the verified private snapshot backend loaders must read from.
#[derive(Debug)]
pub(super) struct VerifiedArtifacts {
    pub(super) meta: RunMeta,
    pub(super) identity: RunIdentity,
    pub(super) evaluation: EvaluationSpec,
    pub(super) generation: u64,
    pub(super) snapshot: CheckpointSnapshot,
}

/// The required-file ledger implied by committed metadata: every trainer-reported checkpoint
/// plus this module's `meta.json` completion marker, in manifest (sorted, unique) order.
#[must_use]
fn expected_required_files(meta: &RunMeta) -> Vec<String> {
    let mut files = meta.checkpoints.clone();
    files.push("meta.json".to_string());
    files.sort_unstable();
    files.dedup();
    files
}

pub(super) fn ensure_identity_matches(
    context: &str,
    expected: &RunIdentity,
    recorded: &RunIdentity,
) -> crate::Result<()> {
    if expected.normalize_obs != recorded.normalize_obs
        || expected.normalize_reward != recorded.normalize_reward
    {
        return Err(crate::OniroError::ArtifactCompatibility(format!(
            "{context}: requested normalize_obs={}/normalize_reward={} but the checkpoint recorded \
             normalize_obs={}/normalize_reward={}; match the recorded flags or start a cold run",
            expected.normalize_obs,
            expected.normalize_reward,
            recorded.normalize_obs,
            recorded.normalize_reward
        )));
    }
    macro_rules! same {
        ($field:ident) => {
            if expected.$field != recorded.$field {
                return Err(crate::OniroError::ArtifactCompatibility(format!(
                    "{context}: run identity field `{}` differs (requested/archived {:?}, recorded {:?})",
                    stringify!($field), expected.$field, recorded.$field
                )));
            }
        };
    }
    same!(schema_version);
    same!(family);
    same!(environment);
    same!(action_kind);
    same!(concrete_tier);
    same!(normalize_epsilon);
    same!(architecture_fingerprint);
    Ok(())
}

fn ensure_meta_matches_identity(meta: &RunMeta, identity: &RunIdentity) -> crate::Result<()> {
    if meta.algo != identity.family
        || meta.env != identity.environment
        || meta.resolved_tier != identity.concrete_tier
        || meta.normalize_obs != identity.normalize_obs
        || meta.normalize_reward != identity.normalize_reward
        || meta.normalize_epsilon != identity.normalize_epsilon
    {
        return Err(crate::OniroError::ArtifactCompatibility(
            "meta.json provenance disagrees with the committed run identity".to_string(),
        ));
    }
    Ok(())
}

/// Open capability for one artifact directory. The final directory component is opened without
/// following symlinks; files are resolved beneath that stable handle and opened nonblocking on
/// Unix. This removes root escapes and check/path/reopen races, plus Unix special-file hangs.
#[cfg(not(target_family = "wasm"))]
#[derive(Debug)]
struct ArtifactDirectory {
    handle: fs::File,
}

#[cfg(not(target_family = "wasm"))]
impl ArtifactDirectory {
    fn from_write_directory(directory: &WriteDirectory) -> crate::Result<Self> {
        Ok(Self {
            handle: directory.clone_handle()?,
        })
    }

    fn open(path: &Path, context: &str) -> crate::Result<Self> {
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let name = path.file_name().ok_or_else(|| {
            crate::OniroError::ArtifactCompatibility(format!(
                "{context} has no directory component"
            ))
        })?;
        let parent = cap_fs::open_ambient_dir(parent, cap_primitives::ambient_authority())
            .map_err(|error| {
                crate::OniroError::ArtifactCompatibility(format!(
                    "{context} parent directory is unavailable: {error}"
                ))
            })?;
        let handle = cap_fs::open_dir_nofollow(&parent, Path::new(name)).map_err(|error| {
            crate::OniroError::ArtifactCompatibility(format!(
                "{context} directory is unavailable or is a symlink: {error}"
            ))
        })?;
        if !handle.metadata()?.is_dir() {
            return Err(crate::OniroError::ArtifactCompatibility(format!(
                "{context} root is not a directory"
            )));
        }
        Ok(Self { handle })
    }

    fn try_open_file(&self, file: &str) -> io::Result<fs::File> {
        let mut options = cap_fs::OpenOptions::new();
        options.read(true);
        #[cfg(unix)]
        options._cap_fs_ext_nonblock(true);
        cap_fs::open(&self.handle, Path::new(file), &options)
    }

    fn ensure_regular(input: fs::File, context: &str, file: &str) -> crate::Result<fs::File> {
        if !input.metadata()?.is_file() {
            return Err(crate::OniroError::ArtifactCompatibility(format!(
                "{context} path {file:?} is not a regular file"
            )));
        }
        Ok(input)
    }

    fn open_regular_file(&self, context: &str, file: &str) -> crate::Result<fs::File> {
        let input = self.try_open_file(file).map_err(|error| {
            crate::OniroError::ArtifactCompatibility(format!(
                "{context} file {file:?} is unavailable: {error}"
            ))
        })?;
        Self::ensure_regular(input, context, file)
    }

    fn open_optional_regular_file(
        &self,
        context: &str,
        file: &str,
    ) -> crate::Result<Option<fs::File>> {
        let input = match self.try_open_file(file) {
            Ok(input) => input,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
            Err(error) => {
                return Err(crate::OniroError::ArtifactCompatibility(format!(
                    "{context} file {file:?} is unavailable: {error}"
                )));
            }
        };
        Self::ensure_regular(input, context, file).map(Some)
    }

    fn open_required_file(&self, context: &str, file: &str) -> crate::Result<fs::File> {
        run_metadata::validate_artifact_filename(file)?;
        let input = self.try_open_file(file).map_err(|error| {
            crate::OniroError::ArtifactCompatibility(format!(
                "{context} is incomplete: required file {file:?} is unavailable: {error}"
            ))
        })?;
        if !input.metadata()?.is_file() {
            return Err(crate::OniroError::ArtifactCompatibility(format!(
                "{context} is incomplete: required path {file:?} is not a regular file"
            )));
        }
        Ok(input)
    }

    fn sync_all(&self) -> crate::Result<()> {
        // `open_dir_nofollow` may hold an O_PATH-style capability that cannot itself be synced.
        // Reopen `.` beneath that stable handle with real read rights, without consulting an
        // ambient pathname again.
        let mut options = cap_fs::OpenOptions::new();
        options.read(true);
        #[cfg(unix)]
        options._cap_fs_ext_nonblock(true);
        cap_fs::open(&self.handle, Path::new("."), &options)?.sync_all()?;
        Ok(())
    }
}

#[cfg(target_family = "wasm")]
#[derive(Debug)]
struct ArtifactDirectory;

#[cfg(target_family = "wasm")]
impl ArtifactDirectory {
    fn from_write_directory(_directory: &WriteDirectory) -> crate::Result<Self> {
        Err(crate::OniroError::ArtifactCompatibility(
            "artifact filesystem verification is unavailable on wasm".into(),
        ))
    }

    fn open(_path: &Path, context: &str) -> crate::Result<Self> {
        Err(crate::OniroError::ArtifactCompatibility(format!(
            "{context} filesystem verification is unavailable on wasm"
        )))
    }

    fn open_regular_file(&self, context: &str, file: &str) -> crate::Result<fs::File> {
        Err(crate::OniroError::ArtifactCompatibility(format!(
            "{context} file {file:?} cannot be opened on wasm"
        )))
    }

    fn open_optional_regular_file(
        &self,
        context: &str,
        file: &str,
    ) -> crate::Result<Option<fs::File>> {
        self.open_regular_file(context, file).map(Some)
    }

    fn open_required_file(&self, context: &str, file: &str) -> crate::Result<fs::File> {
        self.open_regular_file(context, file)
    }

    fn sync_all(&self) -> crate::Result<()> {
        Err(crate::OniroError::ArtifactCompatibility(
            "artifact directory sync is unavailable on wasm".to_string(),
        ))
    }
}

struct RunClaim {
    directory: WriteDirectory,
    staging: Option<WriteDirectory>,
}

pub(super) struct RunArtifacts {
    claim: Option<RunClaim>,
    run_dir: PathBuf,
    config_path: PathBuf,
    metrics_path: PathBuf,
    checkpoint_dir: PathBuf,
    checkpoint_staging: Option<PathBuf>,
    meta_path: PathBuf,
    /// Trainer-reported checkpoint filenames of the generation this value committed, retained so
    /// [`Self::into_result`] can report exact per-file paths without the caller re-supplying the
    /// ledger. Empty until [`Self::commit_generation`] succeeds.
    committed_checkpoints: Vec<String>,
}

impl RunArtifacts {
    /// Claim the configured path before any truncating artifact write, then establish its fixed
    /// layout. The directory itself uses `create_dir`, so concurrent runs cannot claim one name.
    pub(super) fn claim(config: &RunConfig) -> crate::Result<Self> {
        Self::claim_inner(config, || Ok(()))
    }

    fn claim_inner(
        config: &RunConfig,
        after_open: impl FnOnce() -> crate::Result<()>,
    ) -> crate::Result<Self> {
        config.validate_claimable_run_dir_name()?;
        let (run_dir, directory) = claim_run_dir(&config.run_dir())?;
        let mut artifacts = Self::at(run_dir);
        artifacts.claim = Some(RunClaim {
            directory,
            staging: None,
        });
        let setup = (|| {
            let claim = artifacts
                .claim
                .as_mut()
                .expect("claim authority installed above");
            // Setup is trusted until both handles are acquired. Establish staging before writing
            // config so a staging collision cannot leave config in a substituted directory.
            claim.staging = Some(
                claim
                    .directory
                    .create_dir(Path::new(".checkpoints-staging"))?,
            );
            artifacts.checkpoint_staging = Some(artifacts.run_dir.join(".checkpoints-staging"));
            after_open()?;
            claim
                .directory
                .file("config.toml")?
                .atomic_write(config.to_toml_string()?.as_bytes(), "run config")?;
            Ok::<(), crate::OniroError>(())
        })();
        if let Err(error) = setup {
            artifacts.rollback_uncommitted();
            return Err(error);
        }
        Ok(artifacts)
    }

    pub(super) fn at(run_dir: impl Into<PathBuf>) -> Self {
        let run_dir = run_dir.into();
        let config_path = run_dir.join("config.toml");
        let metrics_path = run_dir.join("metrics.jsonl");
        let checkpoint_dir = run_dir.join("checkpoints");
        let meta_path = checkpoint_dir.join("meta.json");
        Self {
            claim: None,
            run_dir,
            config_path,
            metrics_path,
            checkpoint_dir,
            checkpoint_staging: None,
            meta_path,
            committed_checkpoints: Vec::new(),
        }
    }

    #[must_use]
    pub(super) fn run_dir(&self) -> &Path {
        &self.run_dir
    }

    #[cfg(test)]
    #[must_use]
    pub(super) fn checkpoint_dir(&self) -> &Path {
        self.checkpoint_staging
            .as_deref()
            .unwrap_or(&self.checkpoint_dir)
    }

    #[must_use]
    pub(super) fn checkpoint_writer(&self) -> &WriteDirectory {
        self.claim
            .as_ref()
            .and_then(|claim| claim.staging.as_ref())
            .expect("training requires a live claimed staging directory")
    }

    /// The committed generation's completion marker (the path [`RunResult`] reports).
    #[must_use]
    pub(super) fn meta_path(&self) -> &Path {
        &self.meta_path
    }

    #[must_use]
    pub(super) fn metrics_observer(&self) -> MetricsJsonlObserver {
        let claim = self
            .claim
            .as_ref()
            .expect("metrics observer requires a live run claim");
        MetricsJsonlObserver::new(
            self.metrics_path.clone(),
            claim
                .directory
                .file("metrics.jsonl")
                .expect("metrics filename is one leaf"),
        )
    }

    /// Decode archived TOML without applying its mutable tier yet. Evaluation can immediately run
    /// tier-independent scalar validation, then verifies the artifact's recorded concrete
    /// tier, overwrites the request field, and performs full capability validation.
    pub(super) fn load_config_unvalidated(&self) -> crate::Result<RunConfig> {
        let directory = ArtifactDirectory::open(&self.run_dir, "archived run")?;
        let bytes = read_bounded_file(
            directory.open_regular_file("archived run", "config.toml")?,
            MAX_RUN_CONFIG_BYTES,
            "archived run config",
        )?;
        let text = str::from_utf8(&bytes).map_err(|error| {
            crate::OniroError::ArtifactCompatibility(format!(
                "archived run config is not valid UTF-8: {error}"
            ))
        })?;
        Ok(toml::from_str(text)?)
    }

    pub(super) fn load_meta(&self) -> crate::Result<RunMeta> {
        let directory = ArtifactDirectory::open(&self.checkpoint_dir, "checkpoint set")?;
        let bytes = read_bounded_file(
            directory.open_regular_file("checkpoint set", "meta.json")?,
            MAX_RUN_META_BYTES,
            "run metadata",
        )?;
        RunMeta::from_slice(&bytes)
    }

    pub(super) fn load_manifest(&self) -> crate::Result<Option<ArtifactManifest>> {
        let directory = ArtifactDirectory::open(&self.checkpoint_dir, "checkpoint set")?;
        let Some(input) =
            directory.open_optional_regular_file("checkpoint set", ArtifactManifest::FILE_NAME)?
        else {
            return Ok(None);
        };
        let bytes = read_bounded_file(input, MAX_MANIFEST_BYTES, "artifact manifest")?;
        let manifest = ArtifactManifest::from_slice(&bytes)?;
        Ok(Some(manifest))
    }

    fn snapshot_manifest_files(
        &self,
        manifest: &ArtifactManifest,
    ) -> crate::Result<CheckpointSnapshot> {
        manifest.validate()?;
        snapshot_required_files(
            &self.checkpoint_dir,
            manifest.generation,
            &manifest.required_files,
            &manifest.file_sha256,
        )
    }

    /// Verify a committed generation before any family/backend loader runs.
    ///
    /// Metadata without the digest manifest is refused. Without an external trust anchor, such a
    /// generation is indistinguishable from one whose metadata was rewritten to bypass artifact
    /// verification.
    ///
    /// Artifact PREFLIGHT chokepoint — both the resume path and the evaluation path enter here,
    /// before a run directory is claimed or a loader touches a tensor — so the preflight verdict
    /// is reported once, here, rather than at either caller. `run_dir` is the correlation key a
    /// host joins the later commit/failure signals on; it is per-run data, not per-step, so the
    /// field's cardinality is the number of runs.
    pub(super) fn verify(
        &self,
        expected: Option<&RunIdentity>,
    ) -> crate::Result<VerifiedArtifacts> {
        let result = self.verify_inner(expected);
        match &result {
            Ok(verified) => tracing::debug!(
                target: "oniro::artifacts",
                run_dir = %self.run_dir.display(),
                generation = verified.generation,
                "checkpoint preflight passed"
            ),
            Err(error) => tracing::warn!(
                target: "oniro::artifacts",
                run_dir = %self.run_dir.display(),
                error = %error,
                "checkpoint preflight failed"
            ),
        }
        result
    }

    fn verify_inner(&self, expected: Option<&RunIdentity>) -> crate::Result<VerifiedArtifacts> {
        if let Some(manifest) = self.load_manifest()? {
            if let Some(expected) = expected {
                ensure_identity_matches(
                    "checkpoint identity verification failed",
                    expected,
                    &manifest.identity,
                )?;
            }
            let snapshot = self.snapshot_manifest_files(&manifest)?;
            let meta = Self::at(snapshot.run_dir()).load_meta()?;
            if meta.schema_version != RunMeta::SCHEMA_VERSION {
                return Err(crate::OniroError::ArtifactCompatibility(format!(
                    "manifest-backed checkpoint requires run metadata schema {}, found {}",
                    RunMeta::SCHEMA_VERSION,
                    meta.schema_version
                )));
            }
            ensure_meta_matches_identity(&meta, &manifest.identity)?;
            if meta.seed != manifest.evaluation.seed {
                return Err(crate::OniroError::ArtifactCompatibility(format!(
                    "meta.json seed {} disagrees with the committed evaluation seed {}",
                    meta.seed, manifest.evaluation.seed
                )));
            }
            let required = expected_required_files(&meta);
            if manifest.required_files != required {
                return Err(crate::OniroError::ArtifactCompatibility(format!(
                    "manifest required_files {:?} disagree with meta.json checkpoint ledger {:?}",
                    manifest.required_files, required
                )));
            }
            return Ok(VerifiedArtifacts {
                meta,
                identity: manifest.identity,
                evaluation: manifest.evaluation,
                generation: manifest.generation,
                snapshot,
            });
        }

        let meta = self.load_meta()?;
        Err(crate::OniroError::ArtifactCompatibility(format!(
            "run metadata schema {} requires artifact manifest schema {}, but manifest.json is missing",
            meta.schema_version,
            ArtifactManifest::SCHEMA_VERSION
        )))
    }

    /// Commit the run's staged checkpoint generation as the set's authoritative contents.
    ///
    /// The set ledger is owned here: the trainer-reported checkpoint filenames in
    /// `meta.checkpoints` plus this module's own `meta.json` completion marker become the
    /// manifest's required files, so orchestration never assembles a manifest or names a
    /// checkpoint file. The metadata's `artifact_manifest_schema` declaration is likewise a
    /// checkpoint-set rule: this module stamps the schema it actually commits against, so
    /// orchestration never mentions [`ArtifactManifest`] at all.
    pub(super) fn commit_generation(
        &mut self,
        mut meta: RunMeta,
        identity: RunIdentity,
        config: &RunConfig,
        generation: u64,
    ) -> crate::Result<()> {
        meta.artifact_manifest_schema = Some(ArtifactManifest::SCHEMA_VERSION);
        let mut required_files = meta.checkpoints.clone();
        required_files.push("meta.json".to_string());
        let evaluation = EvaluationSpec::from_config(config, identity.concrete_tier)?;
        let manifest = ArtifactManifest::try_new(identity, evaluation, generation, required_files)?;
        // The artifact-set COMMIT chokepoint. `run/training.rs` reports the run-level outcome; this
        // reports the checkpoint-set fact (which generation, how many required files) and, above
        // all, the FAILURE — a commit that dies inside the staging/rename sequence otherwise
        // reaches a host only as a generic run error with no artifact context.
        let required_file_count = manifest.required_files.len();
        if let Err(error) = self.commit_checkpoint(&meta, &manifest) {
            tracing::warn!(
                target: "oniro::artifacts",
                run_dir = %self.run_dir.display(),
                generation = generation,
                error = %error,
                "checkpoint generation commit failed"
            );
            return Err(error);
        }
        tracing::debug!(
            target: "oniro::artifacts",
            run_dir = %self.run_dir.display(),
            generation = generation,
            required_files = required_file_count,
            "checkpoint generation committed"
        );
        self.committed_checkpoints = meta.checkpoints;
        Ok(())
    }

    fn commit_checkpoint(
        &mut self,
        meta: &RunMeta,
        manifest: &ArtifactManifest,
    ) -> crate::Result<()> {
        self.commit_checkpoint_inner(meta, manifest, || Ok(()))
    }

    fn commit_checkpoint_inner(
        &mut self,
        meta: &RunMeta,
        manifest: &ArtifactManifest,
        after_publish: impl FnOnce() -> crate::Result<()>,
    ) -> crate::Result<()> {
        manifest.validate_draft()?;
        if !manifest
            .required_files
            .iter()
            .any(|file| file == "meta.json")
        {
            return Err(crate::OniroError::ArtifactCompatibility(
                "artifact manifest must require meta.json".to_string(),
            ));
        }
        let claim = self.claim.as_ref().ok_or_else(|| {
            crate::OniroError::Component(
                "checkpoint generation is not owned by this run claim".into(),
            )
        })?;
        let stage = claim.staging.as_ref().ok_or_else(|| {
            crate::OniroError::Component("checkpoint staging authority is unavailable".into())
        })?;
        meta.save_to(&stage.file("meta.json")?)?;
        let committed = ArtifactDirectory::from_write_directory(stage)?;
        // One hash pass binds the manifest. Re-hashing before publication would only re-read the
        // set (measured to double commit reads); every load verifies each digest again against
        // its private snapshot (`snapshot_required_files`).
        let manifest = bind_manifest_files(&committed, manifest)?;
        stage
            .file(ArtifactManifest::FILE_NAME)?
            .atomic_write(&serde_json::to_vec_pretty(&manifest)?, "artifact manifest")?;
        reject_transient_files(stage)?;

        let context = format!("checkpoint generation {}", manifest.generation);
        for file in &manifest.required_files {
            committed.open_required_file(&context, file)?.sync_all()?;
        }
        committed
            .open_regular_file(&context, ArtifactManifest::FILE_NAME)?
            .sync_all()?;
        committed.sync_all()?;
        claim
            .directory
            .ensure_entry_matches(Path::new(".checkpoints-staging"), stage)?;
        claim.directory.file("checkpoints")?.rename_from(
            &claim.directory.file(".checkpoints-staging")?,
            "checkpoint generation",
        )?;
        let published_parent = claim.directory.clone();
        // Publication transferred ownership. A subsequent sync error must preserve the complete
        // visible generation, just as the per-file pipeline preserves a successfully renamed file.
        self.claim = None;
        self.checkpoint_staging = None;
        after_publish()?;
        published_parent.sync("checkpoint generation")
    }

    pub(super) fn release_if_empty(&mut self) {
        self.rollback_uncommitted();
    }

    fn rollback_uncommitted(&mut self) {
        let Some(mut claim) = self.claim.take() else {
            return;
        };
        self.checkpoint_staging = None;
        if let Some(stage) = claim.staging.take() {
            let _ = stage.remove_all();
        }
        release_claim_if_empty(claim.directory);
    }

    pub(super) fn into_result(mut self, steps: u64) -> RunResult {
        self.checkpoint_staging = None;
        self.claim = None;
        let checkpoint_file_paths = self
            .committed_checkpoints
            .iter()
            .map(|file| self.checkpoint_dir.join(file))
            .collect();
        RunResult::new(
            self.run_dir.clone(),
            self.config_path.clone(),
            self.metrics_path.clone(),
            self.meta_path.clone(),
            self.checkpoint_dir.clone(),
            checkpoint_file_paths,
            steps,
        )
    }
}

impl Drop for RunArtifacts {
    fn drop(&mut self) {
        self.rollback_uncommitted();
    }
}

/// Persisted JSONL adapter. Partial progress is diagnostic and best-effort; finalized metrics are
/// an authoritative run artifact, so finalization errors propagate.
pub(super) struct MetricsJsonlObserver {
    path: PathBuf,
    target: StableWriteTarget,
    file: Option<fs::File>,
}

impl MetricsJsonlObserver {
    const fn new(path: PathBuf, target: StableWriteTarget) -> Self {
        Self {
            path,
            target,
            file: None,
        }
    }

    #[cfg(test)]
    pub(super) fn for_path(path: PathBuf) -> crate::Result<Self> {
        let target = StableWriteTarget::open(&path, "partial metrics")?;
        Ok(Self::new(path, target))
    }

    fn append(&mut self, event: &MetricEvent) -> crate::Result<()> {
        let mut json = serde_json::to_string(event)?;
        json.push('\n');
        if self.file.is_none() {
            self.file = Some(self.target.create_new("partial metrics")?);
        }
        if let Some(file) = self.file.as_mut() {
            file.write_all(json.as_bytes())?;
        }
        Ok(())
    }

    /// Stream the authoritative JSONL, one `serde_json` line per event, straight into the staged
    /// file rather than through a whole-body buffer. The `PartialWrite` point falls after the first
    /// half of the events.
    fn replace(&mut self, events: &[MetricEvent]) -> crate::Result<()> {
        fn write_lines(body: &mut StagedBody<'_>, events: &[MetricEvent]) -> crate::Result<()> {
            for event in events {
                serde_json::to_writer(&mut *body, event).map_err(|error| {
                    if error.is_io() {
                        body.write_failed(error)
                    } else {
                        error.into()
                    }
                })?;
                body.write_all(b"\n")
                    .map_err(|error| body.write_failed(error))?;
            }
            Ok(())
        }

        // Close the diagnostic append handle before atomically replacing its directory entry.
        self.file.take();
        let (first, second) = events.split_at(events.len() / 2);
        self.target.atomic_write_with("final metrics", |body| {
            write_lines(body, first)?;
            body.midpoint()?;
            write_lines(body, second)
        })
    }
}

impl RunObserver for MetricsJsonlObserver {
    fn observe(&mut self, event: RunEvent<'_>) -> crate::Result<()> {
        match event {
            RunEvent::Progress(metric) | RunEvent::ConfigUpdated(metric) => {
                if let Err(error) = self.append(metric) {
                    tracing::warn!(
                        target: "oniro::artifacts",
                        path = %self.path.display(),
                        error = %error,
                        "partial metrics write failed"
                    );
                }
                Ok(())
            }
            RunEvent::MetricsFinalized(metrics) => self.replace(metrics),
        }
    }
}

/// Resolve and atomically claim a fresh run directory.
///
/// The configured path is tried once, followed by `-2` through `-1001`. `create_dir` is both the
/// existence test and claim; unlike a check followed by creation, it has no collision window.
fn claim_run_dir(base: &Path) -> crate::Result<(PathBuf, WriteDirectory)> {
    let parent_path = base
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let parent = WriteDirectory::create_all(parent_path)?;
    let base_name = base
        .file_name()
        .ok_or_else(|| crate::OniroError::InvalidConfig("run path has no directory name".into()))?;
    let suffixes = iter::once(None).chain((2..=MAX_RUN_DIR_SIBLINGS + 1).map(Some));
    for suffix in suffixes {
        let mut name = base_name.to_os_string();
        if let Some(n) = suffix {
            name.push(format!("-{n}"));
        }
        let directory = match parent.create_dir(Path::new(&name)) {
            Ok(directory) => directory,
            Err(error) if error.kind() == ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error.into()),
        };
        let path = base.with_file_name(name);
        // Persist the new entry in its parent once: commit syncs only the run directory, so a
        // crash could otherwise keep a complete generation whose run directory entry was lost.
        if let Err(error) = parent.sync("run directory claim") {
            // Release the still-empty claim, so the failed run leaves no orphan behind and a
            // retry claims the configured path rather than its `-2` sibling.
            if let Err(cleanup) = directory.remove_empty() {
                tracing::warn!(
                    target: "oniro::artifacts",
                    path = %path.display(),
                    error = %cleanup,
                    "unsynced run directory claim could not be released"
                );
            }
            return Err(error);
        }
        return Ok((path, directory));
    }
    Err(crate::OniroError::InvalidConfig(format!(
        "{} and its first {MAX_RUN_DIR_SIBLINGS} `-<n>` siblings all exist already; change \
         `[run] slug` or `[run] timestamp` to start a new run",
        base.display(),
    )))
}

/// Preserve partial diagnostics and committed content. All lookup and cleanup stays on the
/// retained run capability. Cleanup failure remains secondary to the training error.
fn release_claim_if_empty(directory: WriteDirectory) {
    if !matches!(directory.exists(Path::new("metrics.jsonl")), Ok(false)) {
        return;
    }
    match directory.open_dir(Path::new("checkpoints")) {
        Ok(checkpoints) => {
            if !checkpoints
                .entries()
                .is_ok_and(|entries| entries.is_empty())
            {
                return;
            }
            if checkpoints.remove_empty().is_err() {
                return;
            }
        }
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(_) => return,
    }
    if let Ok(config) = directory.file("config.toml") {
        config.remove();
    }
    // Do not recursively sweep the run root: an unexpected entry or a substituted staging
    // directory must survive. Only the privately retained uncommitted staging tree is recursive.
    let _ = directory.remove_empty();
}

include!("artifacts/tests/setup.rs");
#[cfg(test)]
#[path = "artifacts/tests/artifacts.rs"]
mod tests;
