//! Checkpoint helpers for resume: optimizer records and id-preserving module records (Burn
//! burnpack `.bpk` files), replay-buffer JSON, and borrowed name-keyed safetensors snapshots.
//! Together the full-state records let a
//! resumed run continue with the optimizer momentum and replay data intact (not a cold
//! weight-only warm-start).
//!
//! Why a module gets saved TWICE (safetensors AND a `.bpk` record): the safetensors
//! [`crate::toolkit::save_module_to`] path is name-keyed and portable (it is the
//! inference/interop artifact `eval` reloads), but it drops each parameter's
//! `ParamId`. Burn's optimizer state, however, is keyed by `ParamId`: on resume
//! the reloaded model MUST carry the SAME ids it had when the optimizer record was
//! written, or every momentum lookup misses and the optimizer silently cold-starts.
//! So the resume path reloads model weights from the id-preserving [`save_module_record_to`]
//! `.bpk` (not safetensors), which is what makes the optimizer-moment restore actually
//! take effect. EMA target nets are not optimized, so they stay on the safetensors path.
//!
//! Every save is atomic per file. Root run orchestration adds the stronger set-level contract: all
//! trainer writes land in a private checkpoint staging directory, then `meta.json` and the
//! versioned artifact manifest are written, required files are verified/synced, and the entire
//! directory is renamed to `checkpoints/` as one committed generation. Resume/eval verify that
//! manifest and reject an incomplete set before any Burn loader runs.
//!
//! Direct low-level trainer APIs still accept a caller-owned checkpoint directory and therefore get
//! only these per-file guarantees; they do not fabricate run identity or a manifest. A directory
//! is a root-loadable Oniro run artifact only after `crate::run` commits it.

use std::io::{Read, Write};
use std::path::Path;

use burn::module::Module;
use burn::optim::record::OptimizerRecord;
use burn::store::{ModuleRecord, ModuleSnapshot, SafetensorsStore};
use burn::tensor::Bytes;
use serde::{Deserialize, Serialize};

use crate::run_metadata::{StableWriteTarget, WriteDirectory};
use crate::toolkit::backend::Device;
use crate::toolkit::lanes::NormState;
use crate::toolkit::replay;
use crate::toolkit::replay::{EpisodeData, TransitionReplayRecord, TransitionReplaySnapshot};
use crate::{OniroError, Result, run_metadata};
use burn::module::{ModuleVisitor, Param, Parameter};
use burn::tensor::{Bool, DType, Int, Tensor};
use std::fs::File;
use std::io::ErrorKind;
use std::path::PathBuf;
use std::{io, result};

/// Training-loop progress carried across a resume: the cumulative round reached, so the
/// exploration / entropy schedules continue from where they left off (rather than
/// restarting and re-exploring a converged policy), plus any small scalar training state.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Progress {
    /// Schema version (the [`NormState`] idiom): a missing or unknown version is a refusal at
    /// [`load_progress`], never a silent misinterpretation of someone's resumed run.
    pub schema_version: u32,
    pub round: usize,
    /// Dreamer's advantage-scale (imagined-return spread) EMA; `None` for agents that
    /// don't use it.
    #[serde(default)]
    pub return_range_ema: Option<f32>,
}

/// The current [`Progress::schema_version`].
pub const PROGRESS_SCHEMA_VERSION: u32 = 1;

// Manual, not derived: a derived `Default` would zero `schema_version`, and 0 is not a version
// this crate ever wrote — every fresh `Progress` must carry the CURRENT version.
impl Default for Progress {
    fn default() -> Self {
        Self {
            schema_version: PROGRESS_SCHEMA_VERSION,
            round: 0,
            return_range_ema: None,
        }
    }
}

/// The sibling scratch path an artefact is streamed to before being renamed into place. The suffix
/// deliberately carries NO dot: record files derive their name from the stem with
/// `Path::set_extension`, which REPLACES a dotted suffix — a `.tmp` stem would be written straight
/// to the final `.bpk` name, defeating the staging entirely.
#[cfg(test)]
#[must_use]
pub(crate) fn staging_path(path: &Path) -> PathBuf {
    run_metadata::staging_path(path)
}

/// The record file for a given stem: `<stem>.bpk`, Burn's burnpack extension.
#[must_use]
fn record_path(stem: &Path) -> PathBuf {
    let mut path = stem.to_path_buf();
    path.set_extension("bpk");
    path
}

/// The one normalization artefact: the live statistics of whichever `[train] normalize_*`
/// layers the run carries, next to the family's other checkpoint files.
pub(crate) const NORM_STATE_FILE: &str = "norm_state.json";

pub(crate) fn read_small_json(path: &Path, label: &str) -> Result<Vec<u8>> {
    let limit = run_metadata::MAX_SMALL_JSON_ARTIFACT_BYTES;
    let mut bytes = Vec::with_capacity(
        usize::try_from(limit)
            .expect("small JSON artifact limit fits usize")
            .min(8 * 1024),
    );
    File::open(path)
        .map_err(|error| OniroError::Component(format!("{label} read failed: {error}")))?
        .take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| OniroError::Component(format!("{label} read failed: {error}")))?;
    if u64::try_from(bytes.len()).expect("JSON byte length fits u64") > limit {
        return Err(OniroError::Component(format!(
            "{label} exceeds the {limit}-byte read limit"
        )));
    }
    Ok(bytes)
}

/// Save the run's [`NormState`] as `<dir>/norm_state.json`, staged-and-renamed like every other
/// artefact under `checkpoints/`.
///
/// Written ONLY by a run whose config has a normalize flag on, which is what makes its ABSENCE
/// meaningful: a resume of such a run that cannot find this file refuses rather than silently
/// restarting the statistics from zero (the observation scale the policy was trained against would
/// otherwise change under it mid-run).
pub(crate) fn save_norm_state_to(dir: &WriteDirectory, state: &NormState) -> Result<()> {
    save_norm_state_prefixed_to(dir, state, "")
}

/// [`save_norm_state_to`] under `prefix` (an in-run population member's [`member_prefix`]).
pub(crate) fn save_norm_state_prefixed_to(
    dir: &WriteDirectory,
    state: &NormState,
    prefix: &str,
) -> Result<()> {
    dir.file(format!("{prefix}{NORM_STATE_FILE}"))?
        .atomic_write(&serialize_norm_state(state)?, "normalization state")
}

fn serialize_norm_state(state: &NormState) -> Result<Vec<u8>> {
    state.validate()?;
    serde_json::to_vec(state).map_err(|error| {
        OniroError::Component(format!("normalization state serialize failed: {error}"))
    })
}

/// Load the [`NormState`] written by [`save_norm_state_to`]. A missing or corrupt file is an ERROR
/// — see that function for why it must not fall back to fresh statistics. Also refuses a version
/// mismatch (same constant/message shape as [`crate::toolkit::lanes::Lanes::set_norm_state`]) — a
/// future statistic layout must be a loud refusal at eval-load too, not just on resume.
pub(crate) fn load_norm_state(dir: &Path) -> Result<NormState> {
    load_norm_state_prefixed(dir, "")
}

/// [`load_norm_state`] of the file [`save_norm_state_prefixed_to`] wrote under `prefix`.
pub(crate) fn load_norm_state_prefixed(dir: &Path, prefix: &str) -> Result<NormState> {
    let path = dir.join(format!("{prefix}{NORM_STATE_FILE}"));
    let bytes = read_small_json(&path, "normalization state").map_err(|error| {
        OniroError::Component(format!(
            "normalization state read failed ({}): {error} — this run normalizes \
             (`[train] normalize_obs` / `normalize_reward`), so its checkpoint must carry the \
             statistics; resuming with fresh ones would change the observation scale mid-run",
            path.display()
        ))
    })?;
    let state: NormState = serde_json::from_slice(&bytes).map_err(|error| {
        OniroError::Component(format!(
            "normalization state deserialize failed ({}): {error}",
            path.display()
        ))
    })?;
    state.validate()?;
    Ok(state)
}

/// Save [`Progress`] as JSON.
#[cfg(test)]
pub fn save_progress(progress: Progress, path: &Path) -> Result<()> {
    run_metadata::atomic_write(path, &serialize_progress(progress)?, "progress")
}

pub(crate) fn save_progress_to(progress: Progress, target: &StableWriteTarget) -> Result<()> {
    target.atomic_write(&serialize_progress(progress)?, "progress")
}

fn serialize_progress(progress: Progress) -> Result<Vec<u8>> {
    serde_json::to_vec(&progress)
        .map_err(|error| OniroError::Component(format!("progress serialize failed: {error}")))
}

/// Load [`Progress`] from a JSON file produced by [`save_progress_to`].
///
/// Refuses an unknown `schema_version` instead of best-effort reading it: a version this build
/// does not know means the file was written by a NEWER layout, and continuing a resume on a
/// misread of it corrupts training state silently.
pub fn load_progress(path: &Path) -> Result<Progress> {
    let bytes = read_small_json(path, "progress")?;
    let progress: Progress = serde_json::from_slice(&bytes)
        .map_err(|error| OniroError::Component(format!("progress deserialize failed: {error}")))?;
    if progress.schema_version != PROGRESS_SCHEMA_VERSION {
        return Err(OniroError::ArtifactCompatibility(format!(
            "progress schema version {} is not supported (expected {PROGRESS_SCHEMA_VERSION}); \
             this file was written by a newer oniro",
            progress.schema_version
        )));
    }
    Ok(progress)
}

/// Save an optimizer record (`ModuleOptimizer::to_record()`) to `stem.bpk`. The in-memory
/// burnpack bytes feed the shared capability-relative atomic writer, so a raced path cannot be
/// followed and the previous complete artifact survives a failed write.
#[cfg(test)]
pub fn save_record(record: OptimizerRecord, stem: &Path) -> Result<()> {
    run_metadata::atomic_write(&record_path(stem), &serialize_record(record)?, "record")
}

/// The retained target names the complete `.bpk` filename, unlike the public stem adapter.
pub(crate) fn save_record_to(record: OptimizerRecord, target: &StableWriteTarget) -> Result<()> {
    target.atomic_write(&serialize_record(record)?, "record")
}

fn serialize_record(record: OptimizerRecord) -> Result<Vec<u8>> {
    record
        .into_bytes()
        .map(|bytes| bytes.to_vec())
        .map_err(|error| OniroError::Component(format!("record save failed: {error}")))
}

/// The largest `.bpk` record [`load_record`] and [`load_module_record`] read. It equals the
/// per-file limit a run's checkpoint verification applies to every non-JSON checkpoint file, so
/// no record a committed checkpoint set holds is refused here.
pub(crate) const MAX_RECORD_BYTES: u64 = 1024 * 1024 * 1024;

fn read_record_bytes(stem: &Path) -> Result<Bytes> {
    let path = record_path(stem);
    let failed = |error: io::Error| OniroError::Component(format!("record load failed: {error}"));
    let oversize = || {
        OniroError::Component(format!(
            "record load failed: {} exceeds the {MAX_RECORD_BYTES}-byte read limit",
            path.display()
        ))
    };
    let file = File::open(&path).map_err(failed)?;
    // Refuse a declared oversize before allocating for it; the capped read below also catches a
    // file that grows after this check.
    let declared = file.metadata().map_err(failed)?.len();
    if declared > MAX_RECORD_BYTES {
        return Err(oversize());
    }
    let mut bytes = Vec::with_capacity(usize::try_from(declared).unwrap_or_default());
    file.take(MAX_RECORD_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(failed)?;
    if u64::try_from(bytes.len()).expect("record byte length fits u64") > MAX_RECORD_BYTES {
        return Err(oversize());
    }
    Ok(Bytes::from_bytes_vec(bytes))
}

/// Load an optimizer record from `stem.bpk` (pass it into `ModuleOptimizer::load_record`).
pub fn load_record(stem: &Path) -> Result<OptimizerRecord> {
    OptimizerRecord::from_bytes(read_record_bytes(stem)?)
        .map_err(|error| OniroError::Component(format!("record load failed: {error}")))
}

/// Save a module's parameters AS A BURN RECORD (id-preserving) to `stem.bpk`.
///
/// Unlike the name-keyed safetensors path ([`crate::toolkit::save_module_to`]), a Burn
/// `ModuleRecord` persists each parameter's `ParamId`. That is essential for resume: pair
/// with [`load_module_record`] so the reloaded model carries the same ids the
/// optimizer record is keyed by (see the module header). Consumes the module (Burn's
/// `Module::into_record` takes `self`).
#[cfg(test)]
pub fn save_module_record<M>(module: M, stem: &Path) -> Result<()>
where
    M: Module,
{
    run_metadata::atomic_write(&record_path(stem), &serialize_module(module)?, "record")
}

pub(crate) fn save_module_record_to<M>(module: M, target: &StableWriteTarget) -> Result<()>
where
    M: Module,
{
    target.atomic_write(&serialize_module(module)?, "record")
}

fn serialize_module<M: Module>(module: M) -> Result<Vec<u8>> {
    module
        .into_record()
        .into_bytes()
        .map(|bytes| bytes.to_vec())
        .map_err(|error| OniroError::Component(format!("record save failed: {error}")))
}

/// Load a module's parameters from `stem.bpk` written by [`save_module_record_to`],
/// restoring the tensor data AND the original `ParamId`s. Returns the module with the
/// record applied; the parameters stay on the module's own device.
pub fn load_module_record<M>(module: M, stem: &Path) -> Result<M>
where
    M: Module,
{
    let record = ModuleRecord::from_bytes(read_record_bytes(stem)?)
        .map_err(|error| OniroError::Component(format!("record load failed: {error}")))?;
    module
        .try_load_record(record)
        .map_err(|error| OniroError::Component(format!("record load failed: {error}")))
}

struct CappedBuffer {
    bytes: Vec<u8>,
    limit: usize,
}

impl Write for CappedBuffer {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let next = self
            .bytes
            .len()
            .checked_add(bytes.len())
            .ok_or_else(|| io::Error::new(ErrorKind::FileTooLarge, "replay size overflow"))?;
        if next > self.limit {
            return Err(io::Error::new(
                ErrorKind::FileTooLarge,
                format!(
                    "JSON replay exceeds the declared {} byte limit; image replay needs a future compact format",
                    self.limit
                ),
            ));
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn write_replay_capped(
    replay: &[EpisodeData],
    limit: usize,
) -> result::Result<Vec<u8>, serde_json::Error> {
    let mut output = CappedBuffer {
        bytes: Vec::new(),
        limit,
    };
    serde_json::to_writer(&mut output, replay)?;
    Ok(output.bytes)
}

#[cfg(test)]
fn serialize_replay_capped(replay: &[EpisodeData], limit: usize) -> Result<Vec<u8>> {
    write_replay_capped(replay, limit)
        .map_err(|error| OniroError::Component(format!("replay serialize failed: {error}")))
}

/// Serialize a replay buffer to bounded JSON at `path`.
///
/// The writer stops at the schema-1 manifest limit while serialization is in progress, so a large
/// image replay cannot first allocate an unbounded intermediate `Vec` and only then be rejected.
/// Image payloads that do not fit must wait for a versioned compact replay format.
#[cfg(test)]
pub fn save_replay(replay: &[EpisodeData], path: &Path) -> Result<()> {
    save_replay_capped_to(replay, path, json_replay_limit()?)
}

/// [`save_replay`] against an explicit `limit`.
#[cfg(test)]
fn save_replay_capped_to(replay: &[EpisodeData], path: &Path, limit: usize) -> Result<()> {
    replay::validate_replay_structure(replay)?;
    run_metadata::atomic_write(path, &serialize_replay_capped(replay, limit)?, "replay")
}

/// Save `replay` as the checkpoint's `replay.json` when its JSON fits
/// [`crate::run_metadata::MAX_JSON_REPLAY_BYTES`]; returns whether it was written.
///
/// A replay over the limit (an image replay, typically) is not written, so the trained weights
/// still commit as a weights-only checkpoint: evaluation needs no replay, and resume refuses the
/// missing `replay.json` ([`load_replay`]). The size is known only while serializing, so this
/// check cannot move to admission without refusing every default image cell whose worst case
/// exceeds the limit. Callers list `replay.json` among the run's artefacts only when written.
pub(crate) fn save_replay_if_within_limit(
    replay: &[EpisodeData],
    target: &StableWriteTarget,
) -> Result<bool> {
    save_replay_within(replay, target, json_replay_limit()?)
}

/// [`save_replay_if_within_limit`] against an explicit `limit`, so tests can exercise the skip
/// without building a replay over the production limit.
fn save_replay_within(
    replay: &[EpisodeData],
    target: &StableWriteTarget,
    limit: usize,
) -> Result<bool> {
    if let Some(bytes) = serialize_replay_within_limit(replay, limit)? {
        target.atomic_write(&bytes, "replay")?;
        Ok(true)
    } else {
        tracing::warn!(
            target: "oniro::replay",
            limit_bytes = limit,
            episodes = replay.len(),
            "replay exceeds the JSON replay limit; the checkpoint is weights-only and cannot be resumed"
        );
        Ok(false)
    }
}

/// Serialize a structurally valid replay to bounded JSON, or `None` when it exceeds the limit.
fn serialize_replay_within_limit(replay: &[EpisodeData], limit: usize) -> Result<Option<Vec<u8>>> {
    replay::validate_replay_structure(replay)?;
    match write_replay_capped(replay, limit) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(error) if error.io_error_kind() == Some(ErrorKind::FileTooLarge) => Ok(None),
        Err(error) => Err(OniroError::Component(format!(
            "replay serialize failed: {error}"
        ))),
    }
}

/// Save SAC's transition replay as the checkpoint's `replay.json` when its JSON fits
/// [`crate::run_metadata::MAX_JSON_REPLAY_BYTES`]; returns whether it was written. Unlike the
/// episode replays, a SAC checkpoint without it still resumes: the warmup refills the ring.
pub(crate) fn save_transition_replay_if_within_limit(
    snapshot: &TransitionReplaySnapshot<'_>,
    target: &StableWriteTarget,
) -> Result<bool> {
    save_transition_replay_within(snapshot, target, json_replay_limit()?)
}

fn save_transition_replay_within(
    snapshot: &TransitionReplaySnapshot<'_>,
    target: &StableWriteTarget,
    limit: usize,
) -> Result<bool> {
    let mut output = CappedBuffer {
        bytes: Vec::new(),
        limit,
    };
    match serde_json::to_writer(&mut output, snapshot) {
        Ok(()) => {
            target.atomic_write(&output.bytes, "replay")?;
            Ok(true)
        }
        Err(error) if error.io_error_kind() == Some(ErrorKind::FileTooLarge) => {
            tracing::warn!(
                target: "oniro::replay",
                limit_bytes = limit,
                "SAC replay exceeds the JSON replay limit; a resume refills it from warmup"
            );
            Ok(false)
        }
        Err(error) => Err(OniroError::Component(format!(
            "replay serialize failed: {error}"
        ))),
    }
}

/// Load SAC's `replay.json`, or `None` when the checkpoint has none (written before SAC persisted
/// its replay, or over the JSON limit).
pub(crate) fn load_transition_replay(path: &Path) -> Result<Option<TransitionReplayRecord>> {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(OniroError::Component(format!(
                "replay read failed: {error}"
            )));
        }
    };
    let cap = run_metadata::MAX_JSON_REPLAY_BYTES;
    let mut bytes = Vec::new();
    file.take(cap + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| OniroError::Component(format!("replay read failed: {error}")))?;
    if bytes.len() as u64 > cap {
        return Err(OniroError::ArtifactCompatibility(format!(
            "JSON replay exceeds the declared {cap} byte limit"
        )));
    }
    serde_json::from_slice(&bytes)
        .map(Some)
        .map_err(|error| OniroError::Component(format!("replay deserialize failed: {error}")))
}

fn json_replay_limit() -> Result<usize> {
    usize::try_from(run_metadata::MAX_JSON_REPLAY_BYTES).map_err(|_| {
        OniroError::Component("JSON replay limit is not representable on this target".to_string())
    })
}

/// Load a replay buffer from a JSON file produced by [`save_replay_if_within_limit`].
///
/// A missing file is refused with the reason a committed checkpoint can lack it: its replay
/// exceeded the JSON limit, so the checkpoint holds weights only.
pub fn load_replay(path: &Path) -> Result<Vec<EpisodeData>> {
    let file = File::open(path).map_err(|error| {
        if error.kind() == ErrorKind::NotFound {
            OniroError::ArtifactCompatibility(format!(
                "checkpoint has no {}: a replay larger than the {} byte JSON limit is not saved, \
                 so the checkpoint can be evaluated but not resumed",
                path.file_name().map_or_else(
                    || path.display().to_string(),
                    |name| name.to_string_lossy().into_owned()
                ),
                run_metadata::MAX_JSON_REPLAY_BYTES
            ))
        } else {
            OniroError::Component(format!("replay read failed: {error}"))
        }
    })?;
    let cap = run_metadata::MAX_JSON_REPLAY_BYTES;
    let mut bytes = Vec::new();
    file.take(cap + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| OniroError::Component(format!("replay read failed: {error}")))?;
    if bytes.len() as u64 > cap {
        return Err(OniroError::ArtifactCompatibility(format!(
            "JSON replay exceeds the declared {cap} byte limit"
        )));
    }
    let replay: Vec<EpisodeData> = serde_json::from_slice(&bytes)
        .map_err(|error| OniroError::Component(format!("replay deserialize failed: {error}")))?;
    replay::validate_replay_structure(&replay)?;
    Ok(replay)
}

/// `population.json`: the in-run population a checkpoint carries. Each
/// member's learner (and normalization state, where it owns one) is saved under [`member_prefix`];
/// the top-level artefacts are the deployed member's, so evaluation and a plain resume read that
/// member alone.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PopulationRecord {
    pub(crate) schema_version: u32,
    /// The population size.
    pub(crate) members: usize,
    /// The member saved as the top-level learner.
    pub(crate) deployed: usize,
    /// The member the next completed episode's lane passes to (SAC); `0` for a family whose
    /// members keep fixed lanes.
    pub(crate) next_member: usize,
    /// The environment transitions the population has collected, which a resumed run continues
    /// its members' reported progress from.
    pub(crate) transitions: u64,
    /// The population controller's opaque snapshot.
    pub(crate) controller: serde_json::Value,
}

impl PopulationRecord {
    pub(crate) const fn new(
        members: usize,
        deployed: usize,
        next_member: usize,
        transitions: u64,
        controller: serde_json::Value,
    ) -> Self {
        Self {
            schema_version: POPULATION_SCHEMA_VERSION,
            members,
            deployed,
            next_member,
            transitions,
            controller,
        }
    }
}

/// The file name of [`PopulationRecord`].
pub(crate) const POPULATION_FILE: &str = "population.json";

/// The current [`PopulationRecord::schema_version`].
const POPULATION_SCHEMA_VERSION: u32 = 1;

/// The artefact-name prefix of member `member`'s files. No dot: burn's record paths would read
/// one as an extension.
#[must_use]
pub(crate) fn member_prefix(member: usize) -> String {
    format!("member{member}_")
}

pub(crate) fn save_population_to(record: &PopulationRecord, dir: &WriteDirectory) -> Result<()> {
    let json = serde_json::to_vec(record).map_err(|error| {
        OniroError::Component(format!("population record serialize failed: {error}"))
    })?;
    dir.file(POPULATION_FILE)?
        .atomic_write(&json, "population record")
}

/// The [`PopulationRecord`] in checkpoint directory `dir`, if it carries one.
pub(crate) fn load_population(dir: &Path) -> Result<Option<PopulationRecord>> {
    let path = dir.join(POPULATION_FILE);
    if !path.is_file() {
        return Ok(None);
    }
    let bytes = read_small_json(&path, "population record")?;
    let record: PopulationRecord = serde_json::from_slice(&bytes).map_err(|error| {
        OniroError::ArtifactCompatibility(format!("population record deserialize failed: {error}"))
    })?;
    if record.schema_version != POPULATION_SCHEMA_VERSION {
        return Err(OniroError::ArtifactCompatibility(format!(
            "population record schema version {} is not supported (expected \
             {POPULATION_SCHEMA_VERSION})",
            record.schema_version
        )));
    }
    if record.members == 0
        || record.deployed >= record.members
        || record.next_member >= record.members
    {
        return Err(OniroError::ArtifactCompatibility(format!(
            "population record names member {} or {} of {}",
            record.deployed, record.next_member, record.members
        )));
    }
    Ok(Some(record))
}

/// Save a Burn module's parameters to a safetensors file (overwriting). The
/// blanket [`ModuleSnapshot`] impl covers every module, so this works
/// for `PolicyNet` / `Rssm` / `Actor` on the autodiff backend (raw f32 tensor
/// data; backend-independent on reload).
///
/// Written through the same capability-relative create-new/stage/rename commit the `.bpk`
/// artifacts use. Serialization first targets Burn's memory store; the shared writer then prevents
/// a raced parent or staging symlink from redirecting bytes outside the checkpoint tree.
#[cfg(test)]
pub fn save_module<M>(module: &M, path: &Path) -> Result<()>
where
    M: ModuleSnapshot,
{
    let bytes = serialize_safetensors_module(module)?;
    run_metadata::atomic_write(path, &bytes, "checkpoint")
}

/// Managed variant: the supplied file target carries the original directory authority.
pub(crate) fn save_module_to<M>(module: &M, target: &StableWriteTarget) -> Result<()>
where
    M: ModuleSnapshot,
{
    target.atomic_write(&serialize_safetensors_module(module)?, "checkpoint")
}

fn serialize_safetensors_module<M>(module: &M) -> Result<Vec<u8>>
where
    M: ModuleSnapshot,
{
    let mut store = SafetensorsStore::from_bytes(None);
    module
        .save_into(&mut store)
        .map_err(|error| OniroError::Component(format!("checkpoint save failed: {error:?}")))?;
    store.get_bytes().map_err(|error| {
        OniroError::Component(format!("checkpoint serialization failed: {error:?}"))
    })
}

/// Load a Burn module's parameters from a safetensors file produced by
/// [`crate::toolkit::save_module_to`], applying them IN PLACE by name (`full_path()`). `module` must
/// be freshly constructed with the SAME shape/config as the one that was saved —
/// the keys are name-based, so a same-config module loads cleanly across backends.
///
/// Errors if the load is incomplete: any tensor the module expects but the file
/// lacks (`missing`), any stored tensor whose dtype differs from the parameter it would replace, or
/// any apply error (shape mismatch). Without this check a mismatched module would silently keep its
/// random-initialised weights for the unmatched tensors.
#[expect(
    clippy::unnecessary_debug_formatting,
    reason = "the quoted Debug form of the path is the established error message text"
)]
pub fn load_module<M>(module: &mut M, path: &Path) -> Result<()>
where
    M: ModuleSnapshot,
{
    let mut store = SafetensorsStore::from_file(path);
    refuse_foreign_dtypes(module, &mut store)?;
    let result = module
        .load_from(&mut store)
        .map_err(|error| OniroError::Component(format!("checkpoint load failed: {error:?}")))?;
    if !result.missing.is_empty() || !result.errors.is_empty() {
        return Err(OniroError::Component(format!(
            "checkpoint load incomplete for {path:?}: {} tensor(s) missing in file, {} apply error(s)",
            result.missing.len(),
            result.errors.len(),
        )));
    }
    Ok(())
}

/// Refuse a stored tensor whose dtype differs from the module parameter it would replace. The
/// safetensors parser checks only the layout, so a resealed file can relabel an `F32` tensor as
/// `I32` at the same width; Burn's applier would then build the float parameter from integer data
/// and panic instead of reporting an error. Oniro's modules carry no Burn parameter mappers, so a
/// stored tensor's dtype is its parameter's own; a save mapper that changed the dtype would be
/// refused here.
fn refuse_foreign_dtypes<M>(module: &M, store: &mut SafetensorsStore) -> Result<()>
where
    M: ModuleSnapshot,
{
    use burn::store::ModuleStore as _;
    let stored = store
        .get_all_tensors()
        .map_err(|error| OniroError::Component(format!("checkpoint load failed: {error:?}")))?;
    let mut expected = ParamDtypes::default();
    Module::visit(module, &mut expected);
    for (path, dtype) in expected.dtypes {
        if let Some(found) = stored.get(&path)
            && found.dtype != dtype
        {
            return Err(OniroError::Component(format!(
                "checkpoint tensor {path:?} is {:?}, but the module expects {dtype:?}",
                found.dtype
            )));
        }
    }
    Ok(())
}

/// Each parameter's dtype by the path Burn's snapshot store keys it under. Burn's snapshot
/// collector would give the same map, but it reads every parameter's value, which runs a lazy
/// parameter's initializer and draws from the backend's seeded RNG; an uninitialized parameter is
/// read here using its lazy device's default dtype for its kind, as Oniro's initializers do.
#[derive(Default)]
struct ParamDtypes {
    path: Vec<String>,
    dtypes: Vec<(String, DType)>,
}

impl ParamDtypes {
    fn record<T>(
        &mut self,
        param: &Param<T>,
        dtype: impl Fn(&T) -> DType,
        lazy_dtype: impl FnOnce(&Device) -> DType,
    ) where
        T: Parameter,
    {
        let dtype = if param.is_initialized() {
            dtype(&param.val())
        } else {
            lazy_dtype(&param.lazy_device())
        };
        self.dtypes.push((self.path.join("."), dtype));
    }
}

impl ModuleVisitor for ParamDtypes {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.to_owned());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.pop();
    }

    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        self.record(param, Tensor::dtype, |device| {
            device.settings().float_dtype.into()
        });
    }

    fn visit_int<const D: usize>(&mut self, param: &Param<Tensor<D, Int>>) {
        self.record(param, Tensor::dtype, |device| {
            device.settings().int_dtype.into()
        });
    }

    fn visit_bool<const D: usize>(&mut self, param: &Param<Tensor<D, Bool>>) {
        self.record(param, Tensor::dtype, |device| {
            device.settings().bool_dtype.into()
        });
    }
}

/// Load a Burn module's parameters from in-memory safetensors bytes, applying them IN PLACE by
/// name (`full_path()`). `module` must be freshly constructed with the SAME shape/config as the
/// one that was saved. This form also works on targets where loading from a filesystem path is
/// unavailable, such as `wasm32`.
///
/// Errors if the load is incomplete: any tensor the module expects but the bytes lack (`missing`),
/// any stored tensor whose dtype differs from the parameter it would replace, or any apply error
/// (shape mismatch).
pub fn load_module_from_bytes<M>(module: &mut M, bytes: &[u8]) -> Result<()>
where
    M: ModuleSnapshot,
{
    let mut store = SafetensorsStore::from_bytes(Some(bytes.to_vec()));
    refuse_foreign_dtypes(module, &mut store)?;
    let result = module
        .load_from(&mut store)
        .map_err(|error| OniroError::Component(format!("checkpoint load failed: {error:?}")))?;
    if !result.missing.is_empty() || !result.errors.is_empty() {
        return Err(OniroError::Component(format!(
            "checkpoint load from bytes incomplete: {} tensor(s) missing in file, {} apply error(s)",
            result.missing.len(),
            result.errors.len(),
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::run_metadata;
    use crate::run_metadata::WriteDirectory;
    use crate::toolkit::nets::Mlp;
    use crate::toolkit::{backend, load_module, load_module_from_bytes, save_module};
    use burn::tensor::{Distribution, Tensor};
    use std::fs::File;
    use std::{fs, str};

    #[must_use]
    fn progress(round: usize) -> Progress {
        Progress {
            round,
            ..Progress::default()
        }
    }

    /// A `progress.json` without a version field, or with a version this build does not know, is
    /// refused, not best-effort read.
    #[test]
    fn progress_versioning_refuses_absence_and_the_future() {
        let dir = tempfile::tempdir().expect("tempdir succeeds");
        let path = dir.path().join("progress.json");

        fs::write(&path, br#"{"round":7,"return_range_ema":null}"#).expect("write succeeds");
        let error = load_progress(&path).expect_err("a file without a version must be refused");
        assert!(
            error.to_string().contains("schema_version"),
            "the refusal must name the missing field, got: {error}"
        );

        // A fresh save writes the version explicitly and round-trips.
        save_progress(progress(9), &path).expect("save_progress succeeds");
        let text = fs::read_to_string(&path).expect("read_to_string succeeds");
        assert!(
            text.contains("\"schema_version\":1"),
            "a fresh progress.json must carry its version explicitly, got: {text}"
        );
        assert_eq!(
            load_progress(&path).expect("load_progress succeeds").round,
            9
        );

        // The future is a refusal with the version named, never a misread.
        fs::write(&path, br#"{"schema_version":99,"round":1}"#).expect("write succeeds");
        let error = load_progress(&path).expect_err("an unknown version must be refused");
        assert!(
            error.to_string().contains("99"),
            "the refusal must name the offending version, got: {error}"
        );
    }

    #[must_use]
    fn one_episode() -> Vec<EpisodeData> {
        vec![EpisodeData {
            observations: vec![0.0],
            actions: vec![1.0],
            rewards: vec![1.0],
            len: 1,
            terminated: true,
        }]
    }

    /// A 64 MiB cap the replay tests pass explicitly, well below the checkpoint limit.
    const SMALL_LIMIT: usize = 64 * 1024 * 1024;

    #[must_use]
    fn large_image_episode() -> EpisodeData {
        // 96×96 RGB frames over 300 steps are deliberately larger than `SMALL_LIMIT` as decimal
        // f32 values. The fixture is still cheap to construct, while its shape makes accidentally
        // routing image replay through an unbounded `to_vec` obvious.
        const IMAGE_WIDTH: usize = 96 * 96 * 3;
        const STEPS: usize = 300;
        EpisodeData {
            observations: vec![0.123456; IMAGE_WIDTH * STEPS],
            actions: vec![1.0; STEPS],
            rewards: vec![1.0; STEPS],
            len: STEPS,
            terminated: false,
        }
    }

    #[test]
    fn replay_serialization_stops_at_the_manifest_limit() {
        let replay = one_episode();
        let exact =
            serialize_replay_capped(&replay, usize::MAX).expect("serialize_replay_capped succeeds");
        assert_eq!(
            serialize_replay_capped(&replay, exact.len())
                .expect("serialize_replay_capped succeeds"),
            exact
        );
        let error = serialize_replay_capped(&replay, exact.len() - 1)
            .expect_err("serialize_replay_capped is refused");
        assert!(error.to_string().contains("exceeds the declared"));
    }

    #[test]
    fn large_image_replay_is_capped_during_serialization_and_preserves_prior_replay() {
        let dir = tempfile::tempdir().expect("tempdir succeeds");
        let path = dir.path().join("replay.json");
        let previous = one_episode();
        save_replay(&previous, &path).expect("seed a valid replay checkpoint");

        let error = save_replay_capped_to(&[large_image_episode()], &path, SMALL_LIMIT)
            .expect_err("an oversized image-shaped JSON replay must be rejected");
        assert!(
            error
                .to_string()
                .contains("JSON replay exceeds the declared"),
            "oversized replay must fail at the bounded writer, not after an unbounded JSON buffer: {error}"
        );
        let surviving = load_replay(&path).expect("the previous replay must remain readable");
        assert_eq!(surviving.len(), previous.len());
        assert_eq!(surviving[0].len, previous[0].len);
        assert!(
            !staging_path(&path).exists(),
            "a rejected streaming serialization must not leave a staging file"
        );
    }

    /// A replay over the JSON limit must not fail the checkpoint (the trained weights would be
    /// rolled back with it): it is skipped, and resume then refuses the weights-only checkpoint
    /// with the reason rather than a bare missing-file error.
    #[test]
    fn a_replay_over_the_json_limit_is_skipped_and_resume_names_why() {
        let dir = tempfile::tempdir().expect("tempdir succeeds");
        let checkpoint =
            WriteDirectory::open(dir.path(), "replay test").expect("WriteDirectory::open succeeds");
        let path = dir.path().join("replay.json");

        let saved = save_replay_within(
            &[large_image_episode()],
            &checkpoint.file("replay.json").expect("file succeeds"),
            SMALL_LIMIT,
        )
        .expect("an oversized replay is skipped, not an error");
        assert!(!saved);
        assert!(!path.exists() && !staging_path(&path).exists());
        let error = load_replay(&path).expect_err("a weights-only checkpoint cannot be resumed");
        assert!(
            matches!(&error, OniroError::ArtifactCompatibility(message)
                if message.contains("can be evaluated but not resumed")),
            "{error}"
        );

        let saved = save_replay_if_within_limit(
            &one_episode(),
            &checkpoint.file("replay.json").expect("file succeeds"),
        )
        .expect("save_replay_if_within_limit succeeds");
        assert!(saved);
        assert_eq!(load_replay(&path).expect("load_replay succeeds").len(), 1);
    }

    /// The crash-safety property, with the crash simulated by making the WRITE fail (a directory
    /// squatting on the staging path): the previous checkpoint must still be there afterwards.
    /// Writing straight to the final path — what this did before — destroys it instead, and a
    /// `--resume` then reads a truncated or missing artefact.
    #[test]
    fn a_failed_save_leaves_the_previous_artefact_intact() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("progress.json");
        save_progress(progress(7), &path).expect("seed the previous checkpoint");
        fs::create_dir(staging_path(&path)).expect("block the staging write");

        let result = save_progress(progress(9), &path);
        assert!(result.is_err(), "a blocked write must surface as an error");
        assert_eq!(
            load_progress(&path)
                .expect("previous checkpoint still readable")
                .round,
            7,
            "the previous checkpoint must survive a failed save"
        );
    }

    /// Invariant (2) of the module header's SET-level contract: an artefact a crash left unwritten
    /// is REFUSED, never silently defaulted. Per-artefact atomicity cannot catch a set that is
    /// missing its tail, so the whole "incomplete, never incoherent" guarantee rests on the loaders
    /// erroring. [`Progress`] is where that is easiest to break — it derives `Default`, so a
    /// "graceful" loader returning `Progress::default()` for an absent `progress.json` (the
    /// artefact the trainers write LAST) would resume trained weights from round 0 and re-run the
    /// whole exploration schedule, silently. The artefacts that DID land stay readable: the set is
    /// incomplete, not corrupt.
    #[test]
    fn a_missing_artefact_is_refused_not_defaulted() {
        let dir = tempfile::tempdir().expect("tempdir");
        save_replay(&one_episode(), &dir.path().join("replay.json"))
            .expect("save the artefact that landed");
        assert!(
            load_progress(&dir.path().join("progress.json")).is_err(),
            "a missing artefact must fail the resume, not read as Progress::default()"
        );
        assert!(
            load_replay(&dir.path().join("replay.json")).is_ok(),
            "the artefacts written before the crash must still load"
        );
    }

    #[test]
    fn an_empty_checkpoint_replay_is_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("replay.json");
        fs::write(&path, b"[]").expect("write empty replay fixture");
        assert!(matches!(
            load_replay(&path),
            Err(OniroError::Replay(message)) if message.contains("at least one episode")
        ));
    }

    /// [`load_norm_state`] must refuse a future statistic layout, not silently misinterpret it —
    /// the same guard [`crate::toolkit::lanes::Lanes::set_norm_state`] applies on resume, now also
    /// enforced at eval-load. Hand-write a `version: 2` blob (no writer for it exists yet) to pin
    /// the refusal.
    #[test]
    fn load_norm_state_refuses_a_future_version() {
        let dir = tempfile::tempdir().expect("tempdir");
        fs::write(
            dir.path().join(NORM_STATE_FILE),
            br#"{"version":2,"obs":null,"reward":null}"#,
        )
        .expect("write a hand-rolled v2 norm_state.json");
        match load_norm_state(dir.path()) {
            Err(OniroError::InvalidConfig(msg)) => assert!(
                msg.contains("normalization state version 2"),
                "expected a version-mismatch message, got {msg:?}"
            ),
            other => panic!("expected InvalidConfig for an unsupported version, got {other:?}"),
        }
    }

    #[test]
    fn load_norm_state_refuses_invalid_moments() {
        let dir = tempfile::tempdir().expect("tempdir");
        fs::write(
            dir.path().join(NORM_STATE_FILE),
            br#"{"version":1,"obs":{"mean":[0.0],"m2":[-1.0],"count":1},"reward":null}"#,
        )
        .expect("write invalid normalization state");
        assert!(matches!(
            load_norm_state(dir.path()),
            Err(OniroError::InvalidConfig(message)) if message.contains("m2 >= 0")
        ));
    }

    #[test]
    fn small_json_loaders_reject_oversized_inputs_before_deserialization() {
        let dir = tempfile::tempdir().expect("tempdir");
        let limit = run_metadata::MAX_SMALL_JSON_ARTIFACT_BYTES;

        let progress_path = dir.path().join("progress.json");
        File::create(&progress_path)
            .expect("File::create succeeds")
            .set_len(limit + 1)
            .expect("set_len succeeds");
        let progress_error = load_progress(&progress_path).expect_err("load_progress is refused");
        assert!(progress_error.to_string().contains("read limit"));

        let norm_path = dir.path().join(NORM_STATE_FILE);
        File::create(&norm_path)
            .expect("File::create succeeds")
            .set_len(limit + 1)
            .expect("set_len succeeds");
        let norm_error = load_norm_state(dir.path()).expect_err("load_norm_state is refused");
        assert!(norm_error.to_string().contains("read limit"));
    }

    /// The happy path lands on the canonical name and leaves no staging litter behind.
    #[test]
    fn a_successful_save_commits_to_the_canonical_name() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("replay.json");
        let replay = one_episode();
        save_replay(&replay, &path).expect("save");
        assert_eq!(load_replay(&path).expect("load").len(), 1);
        assert!(
            !staging_path(&path).exists(),
            "the staging file must not outlive the save"
        );
    }

    /// The subtle half of the staging scheme: [`record_path`] derives its file from the stem with
    /// `set_extension`, which REPLACES a dotted suffix — a `.tmp` stem would be written directly
    /// to the final `.bpk`, silently skipping the staging. The dotless `-tmp` survives it.
    #[test]
    fn the_staging_stem_survives_the_recorders_extension_rewrite() {
        let stem = Path::new("/runs/r/checkpoints/critic_state");
        assert_eq!(
            record_path(stem),
            Path::new("/runs/r/checkpoints/critic_state.bpk")
        );
        assert_eq!(
            record_path(&staging_path(stem)),
            Path::new("/runs/r/checkpoints/critic_state-tmp.bpk"),
            "the staged record must NOT collide with the canonical one"
        );
        let mut dotted = stem.as_os_str().to_os_string();
        dotted.push(".tmp");
        assert_eq!(
            record_path(Path::new(&dotted)),
            record_path(stem),
            "a dotted staging suffix WOULD have collided — that is why the suffix is `-tmp`"
        );
    }

    /// The safetensors half of the checkpoint set gets the same guarantee — it is 4 of the Dreamer
    /// run's 12 artefacts, including the world model itself. Same crash simulation, and the
    /// discriminator is the SHAPE: a save that reached the canonical name would replace the 3→4→2
    /// weights with 5→6→7 ones, which `load_module` then rejects for the original module.
    #[test]
    fn a_failed_module_save_leaves_the_previous_weights_intact() {
        let _guard = crate::test_rng_guard(); // Mlp::new draws the global Flex seed RNG
        let device = backend::cpu_device();
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("world_model.safetensors");

        let previous = Mlp::try_new_compat(3, 4, 2, &device).expect("validated network dimensions");
        save_module::<_>(&previous, &path).expect("seed the previous checkpoint");
        fs::create_dir(staging_path(&path)).expect("block the staging write");

        let replacement =
            Mlp::try_new_compat(5, 6, 7, &device).expect("validated network dimensions");
        assert!(
            save_module::<_>(&replacement, &path).is_err(),
            "a blocked write must surface as an error"
        );
        let mut reloaded =
            Mlp::try_new_compat(3, 4, 2, &device).expect("validated network dimensions");
        load_module::<_>(&mut reloaded, &path)
            .expect("the previous weights must survive a failed save");
    }

    #[test]
    fn module_weights_round_trip_through_bytes() {
        let _guard = crate::test_rng_guard();
        let device = backend::cpu_device();
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("weights.safetensors");

        let saved = Mlp::try_new_compat(3, 4, 2, &device).expect("validated network dimensions");
        let input = Tensor::<2>::from_floats([[0.2, -0.4, 0.7]], &device);
        let expected = saved
            .forward(input.clone())
            .into_data()
            .try_to_vec::<f32>()
            .expect("expected output");
        save_module::<_>(&saved, &path).expect("save weights");
        let bytes = fs::read(path).expect("read weights");

        let mut reloaded =
            Mlp::try_new_compat(3, 4, 2, &device).expect("validated network dimensions");
        load_module_from_bytes::<_>(&mut reloaded, &bytes).expect("load weights from bytes");
        let actual = reloaded
            .forward(input)
            .into_data()
            .try_to_vec::<f32>()
            .expect("actual output");
        assert_eq!(actual, expected);
    }

    /// A resealed checkpoint can relabel a weight's dtype and keep a valid safetensors layout, since
    /// `F32` and `I32` are both 32 bits wide, so the parser accepts it. Burn would then build a
    /// float parameter from integer data and panic; both load forms must refuse it as an error.
    #[test]
    fn a_checkpoint_tensor_with_a_foreign_dtype_is_refused_not_panicked_on() {
        let _guard = crate::test_rng_guard(); // Mlp::new draws the global Flex seed RNG
        let device = backend::cpu_device();
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("weights.safetensors");
        save_module::<_>(
            &Mlp::try_new_compat(3, 4, 2, &device).expect("validated network dimensions"),
            &path,
        )
        .expect("save weights");
        let bytes = fs::read(&path).expect("read weights");
        let header_len = usize::try_from(u64::from_le_bytes(
            bytes[..8].try_into().expect("eight length bytes"),
        ))
        .expect("header length");
        let header = str::from_utf8(&bytes[8..8 + header_len]).expect("utf-8 header");
        let relabeled = [
            &bytes[..8],
            header.replacen("\"F32\"", "\"I32\"", 1).as_bytes(),
            &bytes[8 + header_len..],
        ]
        .concat();
        assert_ne!(relabeled, bytes, "the fixture must relabel one tensor");

        let mut from_bytes =
            Mlp::try_new_compat(3, 4, 2, &device).expect("validated network dimensions");
        let error = load_module_from_bytes::<_>(&mut from_bytes, &relabeled)
            .expect_err("an I32 weight must not load into an f32 module");
        assert!(error.to_string().contains("I32"), "{error}");

        fs::write(&path, &relabeled).expect("write the relabeled checkpoint");
        let mut from_file =
            Mlp::try_new_compat(3, 4, 2, &device).expect("validated network dimensions");
        let error = load_module::<_>(&mut from_file, &path)
            .expect_err("an I32 weight must not load into an f32 module");
        assert!(error.to_string().contains("I32"), "{error}");
    }

    /// A load must not run a lazy parameter's initializer: it draws from the backend's seeded RNG,
    /// so every later draw would shift. A draw after either Oniro load equals one after Burn's own.
    #[test]
    fn loading_weights_leaves_the_seeded_rng_untouched() {
        use burn::store::{ModuleSnapshot as _, SafetensorsStore};
        let _guard = crate::test_rng_guard(); // seeds and draws the global Flex RNG
        let device = backend::cpu_device();
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("weights.safetensors");
        save_module::<_>(
            &Mlp::try_new_compat(3, 4, 2, &device).expect("validated network dimensions"),
            &path,
        )
        .expect("save weights");
        let bytes = fs::read(&path).expect("read weights");
        let draw_after = |load: &dyn Fn(&mut Mlp)| {
            device.seed(7);
            let mut module =
                Mlp::try_new_compat(3, 4, 2, &device).expect("validated network dimensions");
            load(&mut module);
            Tensor::<1>::random([8], Distribution::Default, &device)
                .into_data()
                .try_to_vec::<f32>()
                .expect("draw")
        };

        let after_burn = draw_after(&|module| {
            let mut store = SafetensorsStore::from_bytes(Some(bytes.clone()));
            module.load_from(&mut store).expect("Burn's own load");
        });
        let after_bytes = draw_after(&|module| {
            load_module_from_bytes::<_>(module, &bytes).expect("load from bytes");
        });
        let after_file = draw_after(&|module| {
            load_module::<_>(module, &path).expect("load from file");
        });
        assert_eq!(after_bytes, after_burn);
        assert_eq!(after_file, after_burn);
    }

    /// End to end for the record path: the staged `.bpk` really is renamed onto the canonical stem
    /// and still loads (so the extension mirroring above matches what the loader actually reads).
    #[test]
    fn save_record_commits_a_loadable_bpk_under_the_canonical_stem() {
        let _guard = crate::test_rng_guard(); // Mlp::new draws the global Flex seed RNG
        let device = backend::cpu_device();
        let dir = tempfile::tempdir().expect("tempdir");
        let stem = dir.path().join("critic_state");

        let saved = Mlp::try_new_compat(3, 4, 2, &device).expect("validated network dimensions");
        save_module_record(saved, &stem).expect("save");
        assert!(
            record_path(&stem).exists(),
            "the artefact must land on <stem>.bpk"
        );
        assert!(
            !record_path(&staging_path(&stem)).exists(),
            "the staged record must not outlive the save"
        );

        let fresh = Mlp::try_new_compat(3, 4, 2, &device).expect("validated network dimensions");
        load_module_record(fresh, &stem).expect("load");
    }

    /// Both record loaders refuse a record above [`MAX_RECORD_BYTES`] from its declared size,
    /// before reading it.
    #[test]
    fn record_loaders_reject_oversized_records_before_reading_them() {
        let dir = tempfile::tempdir().expect("tempdir");
        let stem = dir.path().join("policy_optim");
        File::create(record_path(&stem))
            .expect("File::create succeeds")
            .set_len(MAX_RECORD_BYTES + 1)
            .expect("set_len succeeds");
        let record_error = load_record(&stem).expect_err("load_record is refused");
        assert!(
            matches!(&record_error, OniroError::Component(message) if message.contains("read limit")),
            "{record_error:?}"
        );

        let device = backend::cpu_device();
        let module_error = {
            let _guard = crate::test_rng_guard(); // Mlp::new draws the global Flex seed RNG
            load_module_record(
                Mlp::try_new_compat(3, 4, 2, &device).expect("validated network dimensions"),
                &stem,
            )
            .expect_err("load_module_record is refused")
        };
        assert!(
            matches!(&module_error, OniroError::Component(message) if message.contains("read limit")),
            "{module_error:?}"
        );
    }

    /// Burn 0.22 keys optimizer state by `ParamId` inside a burnpack record. A stepped Adam saved
    /// beside its id-preserving module record resumes bit for bit: the next step from the
    /// restored pair equals the next step of the uninterrupted pair, while a cold optimizer on the
    /// same restored weights takes a different step (the moments are what the record carries).
    #[test]
    fn optimizer_moments_survive_the_bpk_round_trip() {
        use burn::optim::{AdamConfig, GradientsParams, ModuleOptimizer};

        let _guard = crate::test_rng_guard(); // Mlp::new draws the global Flex seed RNG
        let device = backend::cpu_device().autodiff();
        device.seed(7);
        let dir = tempfile::tempdir().expect("tempdir");
        let input = Tensor::<2>::from_floats([[0.2, -0.4, 0.7]], &device);
        let step = |model: Mlp, optim: &mut ModuleOptimizer| {
            let loss = model.forward(input.clone()).powi_scalar(2).mean();
            let grads = GradientsParams::from_grads(loss.backward(), &model);
            optim.step(1.0e-2, model, grads)
        };
        let output = |model: &Mlp| {
            model
                .forward(input.clone())
                .into_data()
                .try_to_vec::<f32>()
                .expect("output")
        };

        let mut optim = AdamConfig::new().init();
        let model = step(
            Mlp::try_new_compat(3, 4, 2, &device).expect("validated network dimensions"),
            &mut optim,
        );
        save_module_record(model.clone(), &dir.path().join("state")).expect("save module");
        save_record(optim.to_record(), &dir.path().join("optim")).expect("save optimizer");
        let expected = output(&step(model, &mut optim));

        let restored = || {
            load_module_record(
                Mlp::try_new_compat(3, 4, 2, &device).expect("validated network dimensions"),
                &dir.path().join("state"),
            )
            .expect("load module")
        };
        let mut resumed = AdamConfig::new()
            .init()
            .load_record(load_record(&dir.path().join("optim")).expect("load optimizer"));
        assert_eq!(output(&step(restored(), &mut resumed)), expected);

        let mut cold = AdamConfig::new().init();
        assert_ne!(
            output(&step(restored(), &mut cold)),
            expected,
            "a cold optimizer must take a different step, or the test cannot see the moments"
        );
    }
}
