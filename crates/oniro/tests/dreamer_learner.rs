//! Check that Dreamer's learner state stays behind its narrow, trait-free module interface. The
//! CPU faces do not keep a full [`oniro::world_model::DreamerConfig`] clone.
//!
//! Optimizer, gradient, and record state belong to the learner, not collection, evaluation, browser
//! stepping, or registry mapping.
//! Training behavior is checked by `tests/model_based_golden.rs` and the `GOLDEN_DC*` /
//! `GOLDEN_DC2*` traces in `src/world_model/continuous.rs`; keep these expected values unchanged
//! when splitting modules.
//!
//! Dreamer's learner contains an RSSM world model with its own Adam, an actor with its own Adam,
//! a critic with a Polyak EMA target and a third Adam, and a two-hot value codec — with two faces
//! (discrete `Actor`, continuous `GaussianPolicy`). The learner is generic over the actor type,
//! with only burn's own module bounds and no custom trait, so both faces share one implementation.
//!
//! This regression covers the learner boundary. Collection (single-env and vectorized collectors,
//! prefill and behavioural-curriculum bootstrap, and per-episode buffers), evaluation, replay,
//! per-run diagnostic traces and `round_metrics`, the family checkpoint adapter (`replay.json` /
//! `progress.json` and its artefact ledger), and registry mapping remain separate. The two
//! GPU-resident Dreamer trainers in `src/wedge/dreamer*.rs` keep their own on-device learners.

use std::fs;
use std::path::{Path, PathBuf};

const AGENT: &str = "src/world_model/agent.rs";
const DREAMER: &str = "src/world_model/agent/dreamer.rs";
const DREAMER_CONFIG: &str = "src/world_model/agent/dreamer_config.rs";
const AGENT_COLLECTION: &str = "src/world_model/agent/collection.rs";
const BEHAVIOUR: &str = "src/world_model/behaviour.rs";
const CONTINUOUS: &str = "src/world_model/continuous.rs";
const CONTINUOUS_COLLECTION: &str = "src/world_model/continuous/collection.rs";
const CONTINUOUS_AGENT: &str = "src/world_model/continuous/dreamer_continuous.rs";
const CONTINUOUS_BEHAVIOUR: &str = "src/world_model/continuous/behaviour.rs";
const CONTINUOUS_ENTRY: &str = "src/world_model/continuous/entry.rs";
const CONTINUOUS_STEP_FACE: &str = "src/world_model/continuous/continuous_step_face.rs";
const ENTRY: &str = "src/world_model/entry.rs";
const LEARNER: &str = "src/world_model/learner.rs";
const REGISTRY: &str = "src/world_model/registry.rs";
const STEP_TRAINER: &str = "src/world_model/step_trainer.rs";

/// Every CPU source of the `dreamer` family EXCEPT the learner module itself and the standalone
/// open-loop diagnostic.
///
/// `src/world_model/diagnostic.rs` is deliberately absent: it owns `train_world_model_cartpole`,
/// a fixed-CartPole trainer that builds its OWN model and optimizer and never constructs a
/// `Dreamer` at all, plus `wm_update` — the family's world-model update RULE, a free function that
/// takes the model and its optimizer by value and hands them back. That rule is the Dreamer
/// equivalent of `space::ppo_loss`: an objective, not learner state, with one implementation site.
const FAMILY_WITHOUT_LEARNER: [&str; 14] = [
    AGENT,
    DREAMER,
    DREAMER_CONFIG,
    AGENT_COLLECTION,
    BEHAVIOUR,
    CONTINUOUS,
    CONTINUOUS_COLLECTION,
    CONTINUOUS_AGENT,
    CONTINUOUS_BEHAVIOUR,
    CONTINUOUS_ENTRY,
    CONTINUOUS_STEP_FACE,
    ENTRY,
    REGISTRY,
    STEP_TRAINER,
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

/// Everything before the file's first test-only module (the whole file when it carries no
/// unit tests). Unit tests may legitimately build a bespoke learner, poke at a net or name a scalar
/// knob; production code is what these boundary rules govern.
#[must_use]
fn production_section(relative: &str) -> String {
    let source = read_source(relative);
    match source.find("#[cfg(test)]\nmod ") {
        Some(index) => source[..index].to_string(),
        None => source,
    }
}

/// The production section of `src/world_model/entry.rs` MINUS `load_world_model_checkpoint`.
///
/// That helper produces the typed, legible refusal when a Dreamer world-model checkpoint
/// disagrees with the configured RSSM shape. It is a pure error-mapping wrapper around
/// `load_module` (it owns no state, holds no optimizer and is shared by both faces and by both
/// restore paths), so carving it out keeps the learner-state rule below from mis-firing on the
/// one `load_module::` call that is not learner persistence.
#[must_use]
fn entry_trainer_section() -> String {
    let production = production_section(ENTRY);
    let start = production
        .find("pub(crate) fn load_world_model_checkpoint")
        .expect("src/world_model/entry.rs must still define the typed refusal");
    let end = production[start..]
        .find("\n/// Online Dreamer-style behaviour learning")
        .map(|offset| start + offset)
        .expect("the typed refusal must still precede the training entry points");
    let mut trimmed = production[..start].to_string();
    trimmed.push_str(&production[end..]);
    trimmed
}

/// The learner-state vocabulary: the optimizer adaptors and their construction, the gradient
/// computation, the portable module weight I/O, and the two record-persistence pairs that serialize
/// exactly those parameters and moments.
///
/// `checkpoint::save_record` / `checkpoint::load_record` are spelled in full so they cannot be
/// confused with `checkpoint::save_replay` / `checkpoint::load_replay` and
/// `checkpoint::save_progress` / `checkpoint::load_progress`, which belong to the family checkpoint
/// adapter and deliberately stay in the parent modules.
const LEARNER_STATE_VOCABULARY: &[(&str, &str)] = &[
    ("ModuleOptimizer", "the optimizer state type"),
    ("AdamConfig", "optimizer construction"),
    ("GradientsParams", "the gradient computation"),
    (
        "save_module_to(",
        "portable world-model / actor / critic persistence",
    ),
    (
        "load_module::",
        "portable world-model / actor / critic restore",
    ),
    ("save_module_record", "id-preserving record persistence"),
    ("load_module_record", "id-preserving record restore"),
    ("checkpoint::save_record", "optimizer-moment persistence"),
    ("checkpoint::load_record", "optimizer-moment restore"),
];

/// LEARNER STATE lives in `src/world_model/learner.rs`. Every token of the learner-state
/// vocabulary must appear in the learner module and NOWHERE in the family's other CPU sources,
/// which keep acting, collection, evaluation, the browser stepper, the family checkpoint
/// adapter and the registry mapping.
#[test]
fn dreamer_learner_state_lives_in_its_own_module() {
    let learner = read_source(LEARNER);
    assert!(
        learner.contains("struct DreamerLearner<A: Module>"),
        "{LEARNER} must define the mutable Dreamer learner-state type, generic over the ACTOR so \
         the discrete and continuous faces share one implementation of every update part"
    );
    assert!(
        learner.contains("struct DreamerHyper"),
        "{LEARNER} must define the immutable Dreamer hyper-parameter record"
    );
    // A DECLARATION, not a mention: the prose above and the `Module` bound both name
    // traits — what may not appear is a custom trait.
    let declared: Vec<&str> = learner
        .lines()
        .map(str::trim)
        .filter(|line| {
            line.starts_with("trait ")
                || line.starts_with("pub trait ")
                || line.starts_with("pub(crate) trait ")
                || line.starts_with("pub(super) trait ")
        })
        .collect();
    assert!(
        declared.is_empty(),
        "{LEARNER} must declare NO trait: the learner is generic over burn's OWN module bounds, \
         and learner modules declare data contracts before execution traits — found {declared:?}"
    );

    for (token, meaning) in LEARNER_STATE_VOCABULARY {
        assert!(
            learner.contains(token),
            "{LEARNER} must own {meaning} (`{token}`)"
        );
        for relative in FAMILY_WITHOUT_LEARNER {
            let production = if relative == ENTRY {
                entry_trainer_section()
            } else {
                production_section(relative)
            };
            assert!(
                !production.contains(token),
                "{relative} must not carry {meaning} (`{token}`): Dreamer learner state belongs to \
                 {LEARNER}, and these modules keep only acting, collection, evaluation, the browser \
                 stepper, the family checkpoint adapter and the registry mapping"
            );
        }
    }
}

/// Dreamer's round is not one
/// optimizer step but FIVE parts — the world-model Adam step, the critic Adam step, the actor Adam
/// step, the Polyak EMA of the target critic, and the entropy/advantage schedule that scales the
/// actor objective. Each has exactly one implementation site in the learner, shared by both faces.
#[test]
fn the_dreamer_update_schedule_has_one_implementation_site_per_part() {
    let learner = production_section(LEARNER);
    for (token, part, sites) in [
        ("self.hyper.critic_lr", "the critic Adam step", 1usize),
        ("self.hyper.actor_lr", "the actor Adam step", 1),
        (
            "self.hyper.critic_ema_tau",
            "the Polyak target-critic update",
            1,
        ),
        (
            "self.hyper.imag_root_prefix",
            "the imagination-root draw depth",
            1,
        ),
        ("self.hyper.imag_batch", "the imagination batch width", 1),
    ] {
        assert_eq!(
            learner.matches(token).count(),
            sites,
            "{LEARNER} must hold exactly {sites} implementation site(s) of {part} (`{token}`)"
        );
        for relative in FAMILY_WITHOUT_LEARNER {
            assert!(
                !production_section(relative).contains(token),
                "{relative} must not re-implement {part} (`{token}`) — the Dreamer update schedule \
                 lives in {LEARNER}"
            );
        }
    }
    for (token, part) in [
        ("fn entropy_coef", "the linear entropy-coefficient schedule"),
        (
            "fn apply_behaviour_step",
            "the critic/actor/Polyak behaviour step",
        ),
        ("fn update_world_model", "the world-model update"),
        ("fn imagination_roots", "the imagination-root draw"),
        ("fn save_state", "the learner's own persistence"),
        ("fn load_state", "the learner's own full-state restore"),
        (
            "fn load_inference",
            "the learner's own checkpoint-eval warm load",
        ),
    ] {
        assert_eq!(
            learner.matches(token).count(),
            1,
            "{LEARNER} must hold exactly one body of {part} (`{token}`)"
        );
    }
    // The schedule's own local (`entropy_end`, the decay target it resolves) must exist exactly
    // once, in the learner. The faces may still DECLARE and MAP `entropy_coef_end` — that is the
    // public config's field and the one mapper — but neither may resolve or apply it again.
    assert_eq!(
        learner.matches("entropy_end").count(),
        2,
        "{LEARNER} must resolve the entropy-decay target exactly once (its binding and its use)"
    );
    for relative in FAMILY_WITHOUT_LEARNER {
        assert!(
            !production_section(relative).contains("entropy_end"),
            "{relative} must not re-implement the entropy schedule — it lives in {LEARNER}"
        );
    }
}

/// `DreamerConfig` nests `WorldModelConfig`, `ReinforceConfig`, and `RssmConfig`. The learner receives
/// only the immutable `DreamerHyper` record, so collection, evaluation, and browser code cannot
/// read learner-only settings. The shared record also keeps imagination-loss interfaces compact.
///
/// The learner takes one immutable `DreamerHyper` record, built at a single mapping point next to
/// the config it maps, and never names the public config.
#[test]
fn dreamer_learner_knobs_travel_as_one_immutable_record() {
    assert!(
        !production_section(LEARNER).contains("DreamerConfig"),
        "{LEARNER} must never see the public `DreamerConfig`: its contract is the narrow \
         `DreamerHyper` record"
    );
    for relative in [DREAMER, CONTINUOUS_AGENT] {
        let production = production_section(relative);
        assert!(
            !production.contains("config: DreamerConfig,"),
            "{relative} must not keep a whole-`DreamerConfig` clone inside the trainer: the learner \
             takes the knobs it reads as one `DreamerHyper`, and the trainer keeps only the \
             collection, evaluation and run-loop knobs it reads itself"
        );
        assert!(
            !production.contains("self.config."),
            "{relative} must not read knobs off a kept config clone (`self.config.`) — the learner \
             owns its record and the trainer owns its own named knobs"
        );
    }
    // The imagination losses take the record, not the config. The discrete objectives and the
    // host finish every score-function objective shares stay in `behaviour.rs`; continuous
    // objectives have their own leaf beside the continuous agent. The faces' entry points still
    // take the public config, which is correct — they are the family's API — so this pins the
    // objective signatures specifically.
    for (relative, objectives) in [(BEHAVIOUR, 3usize), (CONTINUOUS_BEHAVIOUR, 3)] {
        let production = production_section(relative);
        assert_eq!(
            production.matches("hyper: &DreamerHyper,").count(),
            objectives,
            "{relative} must hand each of its {objectives} imagination objectives one immutable \
             `DreamerHyper`"
        );
        assert!(
            !production.contains("    twohot: Option<&Twohot>,\n    config:"),
            "{relative} must hand the imagination losses the record, not the whole public config"
        );
    }
    // A record LITERAL opens its own line (`DreamerHyper {`); the mapper's own return type mentions
    // the name on an `fn` line, which is not a construction.
    let constructions = format!(
        "{}{}",
        production_section(DREAMER),
        production_section(DREAMER_CONFIG)
    )
    .lines()
    .filter(|line| {
        let line = line.trim();
        line.ends_with("DreamerHyper {") && !line.contains("fn ")
    })
    .count();
    assert_eq!(
        constructions, 1,
        "{DREAMER_CONFIG} must build the Dreamer hyper-parameter record at exactly one mapping point, next \
         to the `DreamerConfig` it maps — not once per call site and not once per face"
    );
}

/// Sites outside the learner use its narrow interface to save, restore, and evaluate checkpointed
/// state; they do not reach into its private model or actor fields.
#[test]
fn the_dreamer_learner_state_has_no_external_reach_ins() {
    for relative in FAMILY_WITHOUT_LEARNER {
        let production = if relative == ENTRY {
            entry_trainer_section()
        } else {
            production_section(relative)
        };
        // The `.`-suffixed spellings are deliberate: `DreamerConfig::validate` names the same knobs
        // as VALIDATION STRINGS (`"dreamer.actor_lr"`, `"dreamer.rounds"`, …), and those are schema
        // metadata, not field reads. A field access is always followed by a member or a call.
        let reach_ins = [
            "dreamer.model.",
            "dreamer.actor.",
            "dreamer.critic.",
            "dreamer.target_critic",
            "dreamer.wm_optim",
            "dreamer.actor_optim",
            "dreamer.critic_optim",
            "dreamer.round =",
            "dreamer.return_range_ema",
            "self.wm_optim",
            "self.actor_optim",
            "self.critic_optim",
            "self.twohot",
            "self.return_range_ema",
            "self.model.take()",
            "self.actor.take()",
            "self.critic.take()",
            "self.target_critic.take()",
        ];
        for poke in reach_ins {
            assert!(
                !production.contains(poke),
                "{relative} still reaches into the learner's private state as `{poke}` — the \
                 learner exposes a narrow method interface instead of public fields"
            );
        }
    }
}
