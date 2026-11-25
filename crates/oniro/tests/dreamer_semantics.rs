//! Dreamer semantic and config boundaries, from the outside.
//!
//! Three parts are observable through the public surface and pinned here:
//!
//!   * **the exposed recipe** — `[world_model.rssm] unimix / reward_bins / reward_symlog_range`
//!     round-trip TOML -> `RunConfig` -> the schema a front-end renders, with their defaults
//!     unchanged; exact default-run metrics are checked by `tests/model_based_golden.rs` and the
//!     continuous Dreamer traces in `src/world_model/continuous.rs`;
//!   * **the checkpoint-shape contract** — `reward_bins >= 2` widens the reward head from one
//!     scalar column to `reward_bins` logits, so a checkpoint written at one setting must never
//!     load into the other. That is a typed, legible refusal at the Dreamer resume boundary
//!     instead of a tensor-count arithmetic error;
//!   * **the tier contract** — the GPU-resident CONTINUOUS Dreamer is a DISTINCT EXPERIMENTAL
//!     capability, not a CPU-equivalent implementation. A source check preserves this distinction.
//!
//! Replay-prefix imagination roots are checked beside the agent, against the deployed recurrent
//! trajectory, in `oniro::world_model`'s
//! `imagination_roots_match_the_deployed_recurrent_trajectory`.
#![cfg(feature = "gymnasium")]

#[path = "support/serial.rs"]
mod serial;

use std::path::{Path, PathBuf};

use oniro::{OniroError, RunConfig, Tier};
use std::fs;

// burn's Flex backend keeps a process-global init RNG; serialize the trainings.
static TRAIN_GUARD: serial::SerialLock = serial::SerialLock::new();

#[must_use]
fn train_guard() -> serial::SerialGuard {
    TRAIN_GUARD.lock()
}

#[must_use]
fn read_source(relative: &str) -> String {
    let path: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR")).join(relative);
    fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("expected {relative} to exist: {error}"))
}

// --- the exposed recipe -------------------------------------------------------------------------

/// The three recipe keys parse, land, and reach the schema `config_schemas()` publishes —
/// the exact surface a front-end (and `oniro_py`'s pydantic models) renders.
#[test]
fn the_dreamer_recipe_is_reachable_from_toml_and_published_in_the_schema() {
    let config = RunConfig::from_toml_str(
        "[train]\nalgo = \"dreamer\"\nenv = \"pendulum\"\n\
         [dreamer]\nimag_root_prefix = 4\n\
         [world_model.rssm]\nunimix = 0.01\nreward_bins = 41\nreward_symlog_range = 5.5\n",
    )
    .expect("the Dreamer recipe keys must parse");
    assert_eq!(config.world_model.rssm.unimix, 0.01);
    assert_eq!(config.world_model.rssm.reward_bins, 41);
    assert_eq!(config.world_model.rssm.reward_symlog_range, 5.5);
    assert_eq!(config.dreamer.imag_root_prefix, 4);

    let schemas = oniro::config_schemas();
    let world_model = &schemas
        .iter()
        .find(|section| section.name == "world_model")
        .expect("the dreamer family publishes a [world_model] schema")
        .schema;
    let rssm = &world_model["properties"]["rssm"]["properties"];
    for field in ["unimix", "reward_bins", "reward_symlog_range"] {
        assert!(
            rssm[field].is_object(),
            "world_model.rssm.{field} must be published in the rendered schema"
        );
    }
    // Defaults are the shipped recipe-OFF values: exposure is additive.
    assert_eq!(rssm["unimix"]["default"].as_f64(), Some(0.0));
    assert_eq!(rssm["reward_bins"]["default"].as_u64(), Some(0));
    assert_eq!(rssm["reward_symlog_range"]["default"].as_f64(), Some(6.0));

    let dreamer = &schemas
        .iter()
        .find(|section| section.name == "dreamer")
        .expect("the dreamer family publishes a [dreamer] schema")
        .schema;
    assert!(
        dreamer["properties"]["imag_root_prefix"].is_object(),
        "the imagination-root depth knob must be published too"
    );
}

// --- the checkpoint-shape migration ---------------------------------------------------------

/// A tiny CPU CONTINUOUS Dreamer run — the ONE (space, tier) combination that implements the
/// two-hot reward head, so the only place a reward-head width migration can be exercised end to
/// end. Deliberately minimal: this pins a refusal, not learning.
#[must_use]
fn tiny_continuous_dreamer(root: &Path, slug: &str, reward_bins: usize) -> RunConfig {
    let mut config = RunConfig::default()
        .with_run_root(root.to_path_buf())
        .with_slug(slug.to_string())
        .with_timestamp("2000-01-12T00-00-00Z".to_string())
        .with_steps(1)
        .with_tier(Tier::Cpu);
    config.run.seed = 3;
    config.train.algo = "dreamer".to_string();
    config.train.env = "pendulum".to_string();
    config.train.max_episode_steps = 12;
    config.dreamer.pretrain_wm_steps = 1;
    config.dreamer.episodes_per_round = 1;
    config.dreamer.wm_steps_per_round = 1;
    config.dreamer.ac_steps_per_round = 1;
    config.dreamer.imag_batch = 4;
    config.dreamer.imag_horizon = 2;
    config.dreamer.imag_root_prefix = 3;
    config.dreamer.eval_every = 1;
    config.dreamer.eval_episodes_real = 1;
    config.world_model.batch_size = 4;
    config.world_model.window = 4;
    config.world_model.warmup = 1;
    config.world_model.snapshot_count = 1;
    config.world_model.episodes_per_snapshot = 1;
    config.world_model.rssm.hidden = 16;
    config.world_model.rssm.groups = 2;
    config.world_model.rssm.classes = 4;
    config.world_model.rssm.feature = 16;
    config.world_model.rssm.reward_bins = reward_bins;
    config
}

/// `world_model.rssm.reward_bins` is a shape parameter: `0`/`1` builds a one-column
/// scalar-MSE reward head; `>= 2` builds a `reward_bins`-wide symlog two-hot categorical head.
/// A checkpoint carries the head it was written with, so resuming across that boundary
/// must fail — in BOTH directions — with an error that says which knob did it.
///
/// `ArchitectureShape::Dreamer`'s `rssm_reward_bins` ensures the refusal lands at the
/// IDENTITY check, before the ancestor's weights are opened at all.
#[test]
fn a_reward_head_width_change_cannot_be_resumed_into() {
    let _guard = train_guard();
    let root = tempfile::tempdir().expect("tempdir");

    let scalar = oniro::run_training(&tiny_continuous_dreamer(root.path(), "scalar_head", 0))
        .expect("the scalar-head continuous Dreamer trains");
    let two_hot = oniro::run_training(&tiny_continuous_dreamer(root.path(), "two_hot_head", 41))
        .expect("the two-hot-head continuous Dreamer trains");

    let widened = tiny_continuous_dreamer(root.path(), "widened", 41);
    let narrowed = tiny_continuous_dreamer(root.path(), "narrowed", 0);
    for (label, config, ancestor) in [
        ("scalar -> two-hot", widened, scalar.run_dir()),
        ("two-hot -> scalar", narrowed, two_hot.run_dir()),
    ] {
        let Err(error) = oniro::run_training_resume(&config, ancestor) else {
            panic!("{label}: a reward-head width change must not resume silently");
        };
        let message = error.to_string();
        assert!(
            matches!(error, OniroError::ArtifactCompatibility(_)),
            "{label}: the refusal must be typed as an artifact-compatibility failure, got \
             {error:?}"
        );
        // Two layers can refuse this, and which one fires is itself the contract. Because
        // `rssm_reward_bins` is in the architecture descriptor, the run-identity check fires
        // FIRST — before the ancestor is opened, let alone a tensor loaded — so the message names
        // the fingerprint. The Dreamer loader's own reward-head diagnosis
        // (`load_world_model_checkpoint`, pinned by `world_model`'s
        // `a_reward_head_mismatch_names_the_knob_that_moved_it`) stays as the second layer for the
        // typed-API entry points that never build a `RunIdentity`.
        assert!(
            message.contains("architecture_fingerprint"),
            "{label}: with reward_bins in the descriptor the identity check must catch this \
             before any weight load: {message}"
        );
    }
}

/// Identity-layer check: two Dreamer configs differing ONLY in `world_model.rssm.reward_bins`
/// must get DIFFERENT architecture fingerprints.
///
/// `RunIdentity`'s architecture descriptor is shape-only by contract, and `reward_bins` is a
/// shape — `>= 2` widens the RSSM reward head from one scalar column to that many two-hot logits.
/// Without the field in the descriptor, differing configs would fingerprint identically and
/// `RunArtifacts::verify` would admit the ancestor, surfacing only inside the weight load.
///
/// Read through the checkpoint set's committed `manifest.json` rather than the crate-private
/// `RunIdentity::from_config`, so this asserts the fingerprint that is actually PERSISTED and
/// compared on resume, not one recomputed in the test.
#[test]
fn reward_head_width_changes_the_architecture_fingerprint() {
    let _guard = train_guard();
    let root = tempfile::tempdir().expect("tempdir");
    let fingerprint = |slug: &str, reward_bins: usize| -> String {
        let result = oniro::run_training(&tiny_continuous_dreamer(root.path(), slug, reward_bins))
            .expect("the continuous Dreamer trains");
        let manifest: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(result.checkpoint_set_dir().join("manifest.json"))
                .expect("the committed generation writes a manifest"),
        )
        .expect("manifest.json parses");
        manifest["identity"]["architecture_fingerprint"]
            .as_str()
            .expect("the run identity records an architecture fingerprint")
            .to_string()
    };
    let scalar = fingerprint("fp_scalar", 0);
    let two_hot = fingerprint("fp_two_hot", 41);
    assert!(
        scalar.starts_with("sha256:") && two_hot.starts_with("sha256:"),
        "fingerprints stay `sha256:`-prefixed: {scalar} / {two_hot}"
    );
    assert_ne!(
        scalar, two_hot,
        "reward_bins moves the reward head's width, so it must move the architecture \
         fingerprint — otherwise a resume across that boundary is admitted at the identity check \
         and only fails deep inside the weight load"
    );
    // The dual: identical configs must still agree, or the assertion above is trivially satisfied.
    assert_eq!(
        fingerprint("fp_scalar_again", 0),
        scalar,
        "two identical Dreamer configs must fingerprint identically"
    );
}

/// The dual guard: a resume that does NOT move the reward head must still work. Without it the
/// test above is satisfied by refusing every Dreamer resume.
#[test]
fn an_unchanged_reward_head_still_resumes() {
    let _guard = train_guard();
    let root = tempfile::tempdir().expect("tempdir");
    let first = oniro::run_training(&tiny_continuous_dreamer(root.path(), "resume_base", 41))
        .expect("the two-hot-head continuous Dreamer trains");
    let resumed = oniro::run_training_resume(
        &tiny_continuous_dreamer(root.path(), "resume_child", 41),
        first.run_dir(),
    )
    .expect("an unchanged reward-head width must resume");
    assert!(
        resumed.steps() > 0 && resumed.run_metadata_path().exists(),
        "the resumed run must complete and commit its checkpoint set"
    );
}

// --- wire / domain separation ------------------------------------------------------------------

/// The TOML WIRE structs stay separate from the learner/DOMAIN structs. `RssmSection` is
/// serde/schema data with `deny_unknown_fields`; `RssmConfig` is the trainer's typed config,
/// carrying env-derived runtime shapes (`obs_dim`, `n_actions`, `pixel`) that no TOML key sets.
/// One mapper (`world_model::registry::dreamer_config`, plus the resident mapper) crosses
/// between them.
#[test]
fn the_rssm_wire_struct_and_the_learner_struct_stay_separate() {
    let wire = read_source("src/config/world_model.rs");
    let domain = read_source("src/toolkit/rssm.rs");

    assert!(
        wire.contains("pub struct RssmSection"),
        "the wire struct must stay in the config module"
    );
    for absent in ["pub obs_dim", "pub n_actions", "pub pixel"] {
        assert!(
            !wire.contains(absent),
            "RssmSection must not carry the env-derived runtime shape {absent:?}; those come from \
             the environment at construction, not from TOML"
        );
    }
    assert!(
        !domain.contains("Deserialize") && !domain.contains("ConfigSchema"),
        "RssmConfig is the learner's domain struct — it must not become a serde/schema wire type; \
         `RssmSection` is the wire side and one mapper crosses between them"
    );
    // Every recipe field exists on BOTH sides, which is what makes the mapper (not a derive) the
    // crossing point.
    for field in ["unimix", "reward_bins", "reward_symlog_range"] {
        assert!(
            wire.contains(field) && domain.contains(field),
            "{field} must exist on both the wire and the domain struct"
        );
    }
}

// --- the continuous-resident tier contract -------------------------------------------------------

/// The GPU-resident CONTINUOUS Dreamer is a DISTINCT EXPERIMENTAL CAPABILITY, not a
/// CPU-parity port.
///
/// `unimix` reaches every latent read there, and the imagination-root depth knob is shared
/// with the CPU tier. The remaining differences are declared:
///
///   * raw (un-symlogged) observations, where the CPU tier symlog-compresses every ingested
///     observation, so the two tiers fit the same world model on differently-scaled inputs;
///   * a force-pinned scalar critic and per-batch advantage z-norm (no two-hot value head, no
///     return-EMA advantage), whatever `[dreamer]` asks for;
///   * a score-function imagination actor only — `pathwise` is never dispatched on;
///   * no two-hot reward head: `reward_bins >= 2` is REFUSED there by name, because the two-hot
///     reward loss reads its targets back to the host once per world-model step;
///   * a constant entropy coefficient, where the CPU tier decays it across the run.
///
/// The declaration lives in the trainer's own module docs, so this test's job is to make deleting
/// it a failing test rather than a silent promotion to "parity". It also scans for the parity claim
/// itself: while these semantics differ, no Dreamer source may call this tier a CPU-parity port.
#[test]
fn the_resident_continuous_dreamer_is_declared_experimental_not_cpu_parity() {
    let resident = read_source("src/wedge/dreamer_continuous.rs");
    assert!(
        resident.contains("WHERE THIS IS NOT A LIKE-FOR-LIKE PORT"),
        "the resident continuous Dreamer's divergence declaration is gone; the \
         architecture limits DECLARE these gaps rather than close them, so removing the \
         declaration requires deciding again"
    );
    for (phrase, gap) in [
        ("Observations are raw", "the un-symlogged observation gap"),
        (
            "score-function ONLY",
            "the missing pathwise imagination actor",
        ),
        ("value_bins 0", "the force-pinned scalar critic"),
        (
            "adv_return_ema false",
            "the force-pinned per-batch advantage z-norm",
        ),
        (
            "reward_bins >= 2` is REFUSED",
            "the refused two-hot reward head",
        ),
        (
            "entropy coefficient is CONSTANT",
            "the missing entropy decay",
        ),
    ] {
        assert!(
            resident.contains(phrase),
            "the declaration no longer names {gap} (expected {phrase:?})"
        );
    }

    for relative in [
        "src/wedge/dreamer_continuous.rs",
        "src/wedge/dreamer.rs",
        "src/world_model/continuous.rs",
        "src/world_model/continuous/dreamer_continuous.rs",
        "src/world_model/continuous/behaviour.rs",
        "src/world_model/continuous/entry.rs",
        "src/world_model/continuous/continuous_step_face.rs",
        "src/world_model/continuous/collection.rs",
    ] {
        let source = read_source(relative);
        for claim in ["feature parity", "CPU parity", "like-for-like port of"] {
            assert!(
                !source.contains(claim),
                "{relative} claims {claim:?} for a Dreamer tier whose semantics differ; the \
                 project policy forbids calling the resident continuous Dreamer CPU parity"
            );
        }
    }
}
