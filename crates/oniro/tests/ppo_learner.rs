//! The PPO learner owns update state behind a narrow interface. The trainer keeps
//! collection, evaluation, browser stepping, and registry mapping responsibilities.
//!
//! These checks protect that boundary. The trace tests compare learning behavior; this file checks
//! that learner state, update logic, and checkpoint names stay in the learner.
//! The resident PPO learner remains separate; both CPU and resident learners share one
//! minibatch-splitting rule.

use std::fs;
use std::path::{Path, PathBuf};

const PPO: &str = "src/ppo.rs";
const PPO_CONFIG: &str = "src/ppo/ppo_config.rs";
const PPO_TRAINER: &str = "src/ppo/trainer.rs";
const PPO_STEP_TRAINER: &str = "src/ppo/ppo_step_trainer.rs";
const PPO_REGISTRY: &str = "src/ppo/registry.rs";
const LEARNER: &str = "src/ppo/learner.rs";
const CONTINUOUS: &str = "src/ppo_continuous.rs";

#[must_use]
fn source_path(relative: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(relative)
}

#[must_use]
fn read_source(relative: &str) -> String {
    fs::read_to_string(source_path(relative))
        .unwrap_or_else(|error| panic!("expected {relative} to exist: {error}"))
}

/// Everything before the file's `#[cfg(test)] mod tests` marker (the whole file when it carries no
/// unit tests). Unit tests may legitimately build a bespoke learner or name a scalar knob;
/// production code is what these boundary rules govern.
#[must_use]
fn production_section(relative: &str) -> String {
    let source = read_source(relative);
    match source.find("#[cfg(test)]\nmod tests") {
        Some(index) => source[..index].to_string(),
        None => source,
    }
}

#[must_use]
fn ppo_all_production() -> String {
    [PPO, PPO_CONFIG, PPO_TRAINER, PPO_STEP_TRAINER, PPO_REGISTRY]
        .into_iter()
        .map(production_section)
        .collect::<Vec<_>>()
        .join("\n")
}

/// The CPU trainer production sections. The loss adapter belongs in `space::ppo_loss`, so pin its
/// absence across every PPO implementation owner.
#[must_use]
fn ppo_trainer_section() -> String {
    let production = ppo_all_production();
    assert!(
        !production.contains("pub(crate) fn ppo_discrete_loss"),
        "the discrete loss adapter belongs to space::ppo_loss and must stay removed"
    );
    production
}

/// The learner-state vocabulary: the optimizer adaptor and its construction, the gradient
/// computation, the advantage estimator and its normalization, the module weight I/O, and the two
/// record-persistence pairs that serialize exactly those parameters and moments.
const LEARNER_STATE_VOCABULARY: &[(&str, &str)] = &[
    ("ModuleOptimizer", "the optimizer state type"),
    ("AdamConfig", "optimizer construction"),
    ("GradientsParams", "the policy-gradient computation"),
    ("gae(", "the GAE advantage estimator the update consumes"),
    ("normalize_in_place", "the update's advantage normalization"),
    ("save_module_to(", "portable policy-weight persistence"),
    ("load_module::", "portable policy-weight restore"),
    ("save_module_record", "id-preserving net-record persistence"),
    ("load_module_record", "id-preserving net-record restore"),
    ("checkpoint::save_record", "optimizer-moment persistence"),
    ("checkpoint::load_record", "optimizer-moment restore"),
];

/// PPO learner state lives in `src/ppo/learner.rs`; collection, evaluation, the browser stepper,
/// and registry mapping remain outside that module.
#[test]
fn ppo_learner_state_lives_in_its_own_module() {
    let learner = read_source(LEARNER);
    assert!(
        learner.contains("struct PpoLearner<S: ActionSpace>"),
        "{LEARNER} must define the mutable PPO learner-state type"
    );
    assert!(
        learner.contains("struct PpoHyper"),
        "{LEARNER} must define the immutable PPO hyper-parameter record"
    );

    let ppo = ppo_all_production();
    for (token, meaning) in LEARNER_STATE_VOCABULARY {
        assert!(
            learner.contains(token),
            "{LEARNER} must own {meaning} (`{token}`) — the learner-state split moved it there"
        );
        assert!(
            !ppo.contains(token),
            "PPO implementation owners must not carry {meaning} (`{token}`): PPO learner state \
             belongs to {LEARNER}; the trainer, stepper and registry own the surrounding behavior"
        );
    }
}

/// The representative-correctness-fix bar: the PPO parameter update — the line that consumes the
/// gradients — exists at exactly ONE implementation site for the whole CPU family (discrete and
/// continuous, the generic run, the checkpointing run, and the browser stepper all reach it). A fix
/// to the clipped-surrogate update therefore changes one place. The K-epoch minibatch SCHEDULE that
/// drives it (`minibatch_size`) likewise has one definition, shared with the resident trainers.
#[test]
fn the_ppo_parameter_update_has_one_implementation_site() {
    const UPDATE: &str = "self.optim.step(";
    let sites: Vec<&str> = [
        PPO,
        PPO_CONFIG,
        PPO_TRAINER,
        PPO_STEP_TRAINER,
        PPO_REGISTRY,
        LEARNER,
        CONTINUOUS,
    ]
    .into_iter()
    .filter(|relative| production_section(relative).contains(UPDATE))
    .collect();
    assert_eq!(
        sites,
        vec![LEARNER],
        "the PPO optimizer step must exist once, in {LEARNER}; found it in {sites:?}"
    );
    assert_eq!(
        production_section(LEARNER).matches(UPDATE).count(),
        1,
        "{LEARNER} must hold exactly one PPO parameter-update site"
    );
    for definition in ["fn minibatch_size", "fn normalize_ppo_advantages"] {
        assert!(
            production_section(LEARNER).contains(definition),
            "{LEARNER} must define the update rule's `{definition}`"
        );
        assert!(
            !ppo_all_production().contains(definition),
            "{PPO} must not define `{definition}` — it is part of the PPO update rule, which lives \
             in {LEARNER} (re-exporting the name for the resident trainers is fine; defining it \
             twice is not)"
        );
    }
}

/// `PpoConfig` is a public sixteen-field struct. The learner takes one immutable `PpoHyper` record
/// built at a single mapping point; the trainer keeps only the collection and evaluation knobs it
/// reads.
///
/// `rollout_steps`, `max_episode_steps` and `eval_max_steps` are deliberately absent from the
/// forbidden list: they remain fields of the collection-and-evaluation trainer, outside the learner
/// record.
#[test]
fn ppo_learner_knobs_travel_as_one_immutable_record() {
    let ppo = ppo_trainer_section();
    for scalar in [
        "\n    hidden: usize,",
        "\n    learning_rate: f64,",
        "\n    gamma: f32,",
        "\n    gae_lambda: f32,",
        "\n    clip: f32,",
        "\n    value_coef: f32,",
        "\n    entropy_coef: f32,",
        "\n    epochs: usize,",
        "\n    minibatches: usize,",
    ] {
        let shown = scalar.trim();
        assert!(
            !ppo.contains(scalar),
            "{PPO} still spells `{shown}` as a positional parameter or a duplicated field — the \
             PPO learner knobs travel as one `PpoHyper` record"
        );
    }
    assert!(
        !ppo.contains("config: PpoConfig,"),
        "{PPO} must not keep a whole-`PpoConfig` clone inside the trainer: the learner takes the \
         nine knobs it reads as one `PpoHyper`, and the trainer keeps only the collection and \
         evaluation knobs it reads itself"
    );
    assert!(
        !production_section(LEARNER).contains("PpoConfig"),
        "{LEARNER} must never see the public `PpoConfig`: its contract is the narrow `PpoHyper` \
         record"
    );
    // A record LITERAL opens its own line (`PpoHyper {`); the mapper's own return type mentions the
    // name on an `fn` line, which is not a construction.
    let constructions = ppo
        .lines()
        .filter(|line| {
            let line = line.trim();
            line.ends_with("PpoHyper {") && !line.contains("fn ")
        })
        .count();
    assert_eq!(
        constructions, 1,
        "{PPO} must build the PPO hyper-parameter record at exactly one mapping point, not once \
         per call site"
    );
}

/// The learner's OWN serialisation — the portable weights, the id-preserving net record and the
/// Adam moments, i.e. exactly the state `PpoLearner` holds — is one implementation. Before this
/// slice those three filenames were spelled at THREE sites in `src/ppo.rs` (the resume block in
/// `ppo_run`, the save block in `run_ppo_generic`, the warm-load in `eval_ppo_generic`), each
/// reaching into the trainer's private `net` / `optim` fields from outside the type.
///
/// The family checkpoint adapter remains in `src/ppo/trainer.rs`: it owns which artefacts a run reports,
/// the normalisation statistics, and the manifest ledger.
#[test]
fn the_ppo_learner_owns_its_own_checkpoint_filenames() {
    let ppo = ppo_all_production();
    let learner = production_section(LEARNER);
    // The QUOTED forms — the string literals that build the paths and the reported ledger. Prose
    // may still name `policy.safetensors` (the public `eval_ppo` doc tells a caller which file it
    // needs on disk); what must not survive here is a second implementation of the layout.
    for artefact in ["\"policy.safetensors\"", "\"policy_state", "\"policy_optim"] {
        assert!(
            learner.contains(artefact),
            "{LEARNER} must name its own {artefact} artefact"
        );
        assert!(
            !ppo.contains(artefact),
            "{PPO} still spells the learner artefact {artefact}: saving, resuming and warm-loading \
             the PPO parameters and Adam moments is the learner's own serialisation and must have \
             one implementation site"
        );
    }
    for poke in ["agent.net", "self.net", "agent.optim", "self.optim"] {
        assert!(
            !ppo.contains(poke),
            "{PPO} still reaches into the learner's private state as `{poke}` — the learner exposes \
             a narrow method interface instead of public fields"
        );
    }
}
