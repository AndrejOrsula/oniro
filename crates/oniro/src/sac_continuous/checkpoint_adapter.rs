//! The SAC **family checkpoint adapter**: the serde wire contract of `sac_state.json` and the
//! artefact set a SAC checkpoint consists of.
//!
//! Deliberately NOT part of [`super::learner`], and that is a recorded boundary, not an accident:
//! `tests/sac_learner.rs` pins that this data is the WIRE CONTRACT the GPU-resident SAC trainers
//! share — they write the same `sac_state.json` and run the same `require_artefacts` pre-flight —
//! whereas the learner owns the mutable state and the one WRITING/READING site of it
//! (`save_state`/`load_state`). The adapter therefore holds: what the file IS (shape + schema
//! version), how it is atomically written and refused, and which files make a complete set — and
//! nothing that touches nets, optimisers, or the temperature's value.

use std::path::Path;

#[cfg(test)]
use crate::run_metadata;
use crate::run_metadata::StableWriteTarget;
use crate::toolkit::checkpoint;

/// The host scalars a SAC checkpoint carries beyond the module weights: the auto-tuned
/// temperature. `log_alpha` is a plain `f32` on the trainer (α is constant w.r.t. the nets, so no
/// in-graph parameter is needed — see the family module header), which means no module record can
/// hold it; it gets its own tiny JSON, mirroring [`crate::toolkit::checkpoint::Progress`].
///
/// `pub(crate)` so the GPU-resident SAC trainers (`crate::wedge`) write the SAME `sac_state.json`
/// as this CPU one rather than inventing a second temperature format for the same field.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub(crate) struct SacScalars {
    /// Schema version: a future incompatible layout is a refusal at [`load_scalars`], never a
    /// silent misread of a resumed run's temperature. A file without this field deserializes to
    /// version 1 via the serde default.
    #[serde(default = "sac_state_schema_default")]
    pub(crate) schema_version: u32,
    /// `log α` at the end of the saved run, so a resume continues from the TUNED temperature rather
    /// than snapping back to `init_alpha` and re-tuning from scratch.
    pub(crate) log_alpha: f32,
}

/// The current [`SacScalars::schema_version`].
pub(crate) const SAC_STATE_SCHEMA_VERSION: u32 = 1;

#[must_use]
const fn sac_state_schema_default() -> u32 {
    SAC_STATE_SCHEMA_VERSION
}

/// Save [`SacScalars`] as JSON through the shared capability-relative atomic writer.
///
/// The staging is not decoration: `SacLearner::load_state` treats a missing or undecodable
/// `sac_state.json` as a HARD error, so a kill / ENOSPC part-way through a bare `fs::write` would
/// leave a truncated file under the canonical name and permanently break `--resume` for that run
/// dir. The shared writer keeps the per-artefact atomicity and no-follow guarantee the
/// [`crate::toolkit::checkpoint`] header promises for every other artefact in the set.
#[cfg(test)]
pub(crate) fn save_scalars(scalars: SacScalars, path: &Path) -> crate::Result<()> {
    let json = serialize_scalars(scalars)?;
    run_metadata::atomic_write(path, &json, "sac scalars")
}

pub(crate) fn save_scalars_to(
    scalars: SacScalars,
    target: &StableWriteTarget,
) -> crate::Result<()> {
    target.atomic_write(&serialize_scalars(scalars)?, "sac scalars")
}

fn serialize_scalars(scalars: SacScalars) -> crate::Result<Vec<u8>> {
    serde_json::to_vec(&scalars).map_err(|error| {
        crate::OniroError::Component(format!("sac scalars serialize failed: {error}"))
    })
}

/// Load [`SacScalars`] from a JSON file produced by the family scalar writers.
///
/// Refuses an unknown `schema_version`: a version this build does not know means a NEWER layout
/// wrote the file, and resuming on a misread temperature corrupts training silently.
pub(crate) fn load_scalars(path: &Path) -> crate::Result<SacScalars> {
    let bytes = checkpoint::read_small_json(path, "sac scalars")?;
    let scalars: SacScalars = serde_json::from_slice(&bytes).map_err(|error| {
        crate::OniroError::Component(format!("sac scalars deserialize failed: {error}"))
    })?;
    if scalars.schema_version != SAC_STATE_SCHEMA_VERSION {
        return Err(crate::OniroError::ArtifactCompatibility(format!(
            "sac state schema version {} is not supported (expected {SAC_STATE_SCHEMA_VERSION}); \
             this file was written by a newer oniro",
            scalars.schema_version
        )));
    }
    if !scalars.log_alpha.exp().is_finite() {
        return Err(crate::OniroError::ArtifactCompatibility(format!(
            "sac log_alpha {} gives a non-finite temperature",
            scalars.log_alpha
        )));
    }
    Ok(scalars)
}

/// The files a SAC checkpoint consists of, in the order `SacLearner::save_state` writes them —
/// the one list, so the manifest it reports and the set `SacLearner::load_state` insists on can
/// never drift apart.
pub(crate) const CHECKPOINT_ARTEFACTS: [&str; 7] = [
    "policy.safetensors",
    "policy_state.bpk",
    "policy_optim.bpk",
    "critic_state.bpk",
    "critic_optim.bpk",
    "target_q.safetensors",
    "sac_state.json",
];

/// Reject an INCOMPLETE checkpoint dir up front, naming the file that is missing.
///
/// `SacLearner::load_state` requires every artefact (a half-restored learner is worse than a refused
/// resume), but the loaders themselves diagnose badly: Burn's record loader surfaces only
/// `record load failed: FileNotFound(...)` with NO path or artefact name. Checked here, before the
/// first loader runs, so the message names the missing file and lists the full set.
///
/// `pub(crate)` because the GPU-resident SAC trainers share this checkpoint layout and want the same
/// pre-flight (see `crate::wedge`).
#[cfg(any(test, feature = "wedge"))]
pub(crate) fn require_artefacts(ck: &Path) -> crate::Result<()> {
    require_artefacts_prefixed(ck, "")
}

/// `require_artefacts` for the artefacts an in-run population member wrote under `prefix`.
pub(crate) fn require_artefacts_prefixed(ck: &Path, prefix: &str) -> crate::Result<()> {
    for name in CHECKPOINT_ARTEFACTS {
        let name = format!("{prefix}{name}");
        if !ck.join(&name).is_file() {
            return Err(crate::OniroError::InvalidConfig(format!(
                "SAC checkpoint {} is missing `{name}`: resume needs all {} artefacts \
                 ({}); rerun without --resume to start fresh.",
                ck.display(),
                CHECKPOINT_ARTEFACTS.len(),
                CHECKPOINT_ARTEFACTS.join(", "),
            )));
        }
    }
    Ok(())
}
