//! SAC learner-state regression: the learner state lives in its own module behind a
//! narrow interface. The update rule receives run-fixed knobs through one immutable record built
//! at a single mapping point, not through the public [`oniro::sac_continuous::SacConfig`].
//!
//! The learner split does not change behavior, so the regression test is a STRUCTURAL pin, not a
//! behavioural one: the learning curves — including the final auto-tuned temperature — are frozen by
//! `tests/sac_golden.rs` (four byte-exact trace comparisons) and must not change. Regressions
//! silently is the BOUNDARY: optimizer / gradient / record state creeping back into the modules
//! that own collection, evaluation, the browser stepper and the registry mapping; an external site
//! reaching into the learner's private nets, optimisers or temperature; or a future knob being
//! bolted onto the trainer as yet another scalar
//! field. These assertions scan the production sections of the family's sources so that cannot
//! happen quietly.
//!
//! SAC's family has a third consumer that never collects or evaluates: the real-time online-learning
//! entry (`src/realtime.rs`) builds a learner on a spawned thread, drains a channel-fed replay
//! through it, and publishes actor snapshots. `SacD` — the family's discrete alias — names
//! the LEARNER, and every CPU source outside that learner is scanned here.
//!
//! This regression covers learner state. Collection (`Sac::collect_iter` and its three knobs),
//! evaluation (`Sac::evaluate`, `eval_max_steps`), the family checkpoint adapter (`SacScalars`,
//! `save_scalars`, `load_scalars`, `CHECKPOINT_ARTEFACTS`, and `require_artefacts`), browser stepper,
//! registry mapping (`sac_config`, `SacAlgo`), and shared replay planner remain separate. The pure
//! SAC objectives live in `toolkit::objectives`. GPU-resident SAC trainers in `src/wedge/sac/discrete.rs`
//! and `src/wedge/sac/continuous.rs` keep their own on-device learner state.

use std::fs;
use std::path::{Path, PathBuf};

const SAC: &str = "src/sac.rs";
const SAC_CONTINUOUS: &str = "src/sac_continuous.rs";
const SAC_CONFIG: &str = "src/sac_continuous/sac_config.rs";
const SAC_TRAINER: &str = "src/sac_continuous/trainer.rs";
const SAC_STEPPER: &str = "src/sac_continuous/sac_continuous_step_trainer.rs";
const SAC_COLLECTION: &str = "src/sac_continuous/collection.rs";
const SAC_CHECKPOINT: &str = "src/sac_continuous/checkpoint_adapter.rs";
const LEARNER: &str = "src/sac_continuous/learner.rs";
const REALTIME: &str = "src/realtime.rs";

/// Every CPU source of the `sac` family EXCEPT the learner module itself.
const FAMILY_WITHOUT_LEARNER: [&str; 8] = [
    SAC,
    SAC_CONTINUOUS,
    SAC_CONFIG,
    SAC_TRAINER,
    SAC_STEPPER,
    SAC_COLLECTION,
    SAC_CHECKPOINT,
    REALTIME,
];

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

/// The production trainer surface. Backend-generic SAC objectives live in
/// `toolkit::objectives`.
#[must_use]
fn sac_trainer_section() -> String {
    [SAC_CONFIG, SAC_TRAINER, SAC_STEPPER]
        .into_iter()
        .map(production_section)
        .collect::<Vec<_>>()
        .join("\n")
}

/// The learner-state vocabulary: the optimizer adaptors and their construction, the gradient
/// computation, the portable module weight I/O, and the two record-persistence pairs that serialize
/// exactly those parameters and moments.
///
/// `checkpoint::save_record` / `checkpoint::load_record` are spelled in full so they cannot be
/// confused with the normalization-state calls (`checkpoint::save_norm_state_to` /
/// `checkpoint::load_norm_state`), which belong to the family checkpoint adapter and deliberately
/// stay in the parent module.
const LEARNER_STATE_VOCABULARY: &[(&str, &str)] = &[
    ("ModuleOptimizer", "the optimizer state type"),
    ("AdamConfig", "optimizer construction"),
    ("GradientsParams", "the policy-gradient computation"),
    (
        "save_module_to(",
        "portable actor / target-critic persistence",
    ),
    ("load_module::", "portable actor / target-critic restore"),
    (
        "save_module_record",
        "id-preserving actor/critic-record persistence",
    ),
    (
        "load_module_record",
        "id-preserving actor/critic-record restore",
    ),
    ("checkpoint::save_record", "optimizer-moment persistence"),
    ("checkpoint::load_record", "optimizer-moment restore"),
];

/// Learner state lives in `src/sac_continuous/learner.rs`; collection, evaluation, the browser
/// stepper, checkpoint adapter, registry mapping, and real-time online-learning entry remain in
/// the family's other CPU sources.
#[test]
fn sac_learner_state_lives_in_its_own_module() {
    let learner = read_source(LEARNER);
    assert!(
        learner.contains("struct SacLearner<S: SacSpace>"),
        "{LEARNER} must define the mutable SAC learner-state type"
    );
    assert!(
        learner.contains("struct SacHyper"),
        "{LEARNER} must define the immutable SAC hyper-parameter record"
    );

    for (token, meaning) in LEARNER_STATE_VOCABULARY {
        assert!(
            learner.contains(token),
            "{LEARNER} must own {meaning} (`{token}`) — the learner-state split moved it there"
        );
        for relative in FAMILY_WITHOUT_LEARNER {
            assert!(
                !production_section(relative).contains(token),
                "{relative} must not carry {meaning} (`{token}`): SAC learner state belongs to \
                 {LEARNER}, and these modules keep only collection, evaluation, the browser \
                 stepper, the family checkpoint adapter, the registry mapping, and the real-time \
                 online-learning entry"
            );
        }
    }
}

/// The representative-correctness-fix bar, in SAC's own shape. SAC's update is not one optimizer
/// step but a four-part schedule — critic, actor, entropy TEMPERATURE, Polyak target. Each part
/// must have exactly ONE implementation site, and all
/// four must be in the learner, so a fix to any of them changes one place for the whole family:
/// discrete CPU, continuous CPU, the vectorized collectors, the browser stepper, and the real-time
/// online learner all reach this type.
#[test]
fn the_sac_update_schedule_has_one_implementation_site_per_part() {
    let learner = production_section(LEARNER);
    for (token, part, sites) in [
        (
            "step(self.learning_rate()",
            "the critic and actor Adam steps",
            2usize,
        ),
        (
            "self.hyper.learning_rate",
            "the scheduled Adam step size",
            1,
        ),
        (
            "self.hyper.alpha_lr",
            "the auto-tuned entropy-temperature update",
            1,
        ),
        ("self.hyper.tau", "the Polyak target update", 1),
        ("self.hyper.gamma", "the soft twin-Q target discount", 1),
    ] {
        assert_eq!(
            learner.matches(token).count(),
            sites,
            "{LEARNER} must hold exactly {sites} implementation site(s) of {part} (`{token}`)"
        );
        for relative in FAMILY_WITHOUT_LEARNER {
            assert!(
                !production_section(relative).contains(token),
                "{relative} must not re-implement {part} (`{token}`) — the SAC update schedule \
                 lives in {LEARNER}"
            );
        }
    }
    assert_eq!(learner.matches("fn try_update(").count(), 1);
    assert_eq!(
        learner.matches("fn try_update_interruptible(").count(),
        1,
        "{LEARNER} must hold exactly one interruptible SAC update body"
    );
}

/// `SacConfig` is a public eighteen-field struct. The learner takes one immutable `SacHyper` record
/// built at a single mapping point, while the trainer retains collection and evaluation fields.
///
/// `reward_scale`, `warmup_steps`, `max_episode_steps` and `eval_max_steps` are deliberately absent
/// from the forbidden list: they remain fields of the collection-and-evaluation trainer, outside
/// the learner record.
#[test]
fn sac_learner_knobs_travel_as_one_immutable_record() {
    let sac_continuous = sac_trainer_section();
    // The four-space-indented, non-`pub` spellings: a trainer field or a positional parameter. The
    // public `SacConfig` declares the same names as `pub hidden: usize,` and the `[sac]` mapper
    // spells them at a deeper indent, so neither is matched here.
    for scalar in [
        "\n    hidden: usize,",
        "\n    learning_rate: f64,",
        "\n    alpha_lr: f32,",
        "\n    gamma: f32,",
        "\n    tau: f32,",
        "\n    batch_size: usize,",
        "\n    init_alpha: f32,",
        "\n    target_entropy: Option<f32>,",
    ] {
        let shown = scalar.trim();
        assert!(
            !sac_continuous.contains(scalar),
            "{SAC_CONTINUOUS} still spells `{shown}` as a positional parameter or a duplicated \
             field — the SAC learner knobs travel as one `SacHyper` record"
        );
    }
    assert!(
        !sac_continuous.contains("config: SacConfig,"),
        "{SAC_CONTINUOUS} must not keep a whole-`SacConfig` clone inside the trainer: the learner \
         takes the eight knobs it reads as one `SacHyper`, and the trainer keeps only the \
         collection and evaluation knobs it reads itself"
    );
    assert!(
        !production_section(LEARNER).contains("SacConfig"),
        "{LEARNER} must never see the public `SacConfig`: its contract is the narrow `SacHyper` \
         record"
    );
    // A record LITERAL opens its own line (`SacHyper {`); the mapper's own return type mentions the
    // name on an `fn` line, which is not a construction.
    let constructions = sac_continuous
        .lines()
        .filter(|line| {
            let line = line.trim();
            line.ends_with("SacHyper {") && !line.contains("fn ")
        })
        .count();
    assert_eq!(
        constructions, 1,
        "{SAC_CONTINUOUS} must build the SAC hyper-parameter record at exactly one mapping point, \
         not once per call site"
    );
    // The family's THIRD consumer reaches the same mapper rather than re-spelling the knobs.
    assert!(
        production_section(REALTIME).contains(".hyper()"),
        "{REALTIME} must build its learner through the family's single hyper mapper"
    );
}

/// Sites outside the learner use its narrow interface to save, restore, evaluate, and step
/// policies; they do not reach into private learner state.
///
/// PPO's equivalent test also pinned the learner's checkpoint FILENAMES to one site. That does not
/// transfer to SAC: `CHECKPOINT_ARTEFACTS` is the artefact list the GPU-resident SAC trainers share
/// (they write the same `sac_state.json` and run the same `require_artefacts` pre-flight), so it is
/// checkpoint-ADAPTER data and stays in the parent by design. What must not be duplicated is the
/// learner's own WRITING and READING of that state, which the vocabulary test above pins.
#[test]
fn the_sac_learner_state_has_no_external_reach_ins() {
    for relative in FAMILY_WITHOUT_LEARNER {
        let production = production_section(relative);
        // `agent.actor.` carries the trailing dot deliberately: `agent.actor_snapshot()` is a
        // legitimate call on the learner's narrow interface (the real-time loop publishes those
        // snapshots), whereas `agent.actor.as_mut()` is a reach-in.
        for poke in [
            "agent.actor.",
            "agent.actor_optim",
            "agent.q",
            "agent.cfg",
            "agent.log_alpha",
            ".trainer.log_alpha",
            ".trainer.config",
            "self.log_alpha",
            "self.actor_optim",
            "self.q_optim",
        ] {
            assert!(
                !production.contains(poke),
                "{relative} still reaches into the learner's private state as `{poke}` — the \
                 learner exposes a narrow method interface instead of public fields"
            );
        }
    }
}
