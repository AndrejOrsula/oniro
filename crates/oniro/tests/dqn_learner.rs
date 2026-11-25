//! Module-depth regression: the DQN **learner state** lives in its own module behind a
//! narrow, trait-free interface, and the family's TWO resident faces share it instead of carrying a
//! copy each.
//!
//! **This family's duplication axis is VECTOR-against-PIXEL.** Every other family in the crate
//! duplicates CPU-against-resident, and DQN has no CPU module (`src/dqn.rs` does not exist).
//! What DQN has instead is two RESIDENT trainers: the state-vector one in `src/wedge/dqn/trainer.rs`
//! (`PolicyNet`) and the pixel one in `src/wedge/pixel.rs` (`PixelNet`), each with a
//! `TransitionReplay` of its observation rank. Both share the learner state, Double-DQN target,
//! Huber loss, Adam step, and target-net sync.
//!
//! This suite provides a structural pin on the module boundary: optimiser, gradient, and checkpoint
//! state stay within the learner module, rather than leaking into either trainer or reaching into
//! private nets. Behaviour remains covered by the resident DQN suites and adapter-parity tests;
//! this suite does not recapture the sealed `dqn_discrete.json` and `dqn_pixel.json` A/B baselines.
//!
//! `src/wedge/pixel.rs` is a MIXED-FAMILY file — it also hosts the pixel REINFORCE trainer, which
//! legitimately owns its own optimiser, and the shared pixel evaluator. Every rule below therefore
//! reads the file's DQN REGION, and one test reads the COMPLEMENT of that region to pin that DQN
//! rules do not constrain the neighbouring algorithm.
//!
//! This regression covers learner state. Collection (both rollouts, frame stack, bridge reads and
//! pushes), evaluation (`exec::greedy_mean_return` and `greedy_episode_returns_pixel`, the latter
//! shared with REINFORCE), the device replays and their `done` derivations, the family checkpoint
//! adapter, registry mapping, and typed resident dispatch in `src/wedge/exec.rs` remain separate.

use std::fs;
use std::path::{Path, PathBuf};

const DQN: &str = "src/wedge/dqn/trainer.rs";
const DQN_CONFIG: &str = "src/wedge/dqn/dqn_config.rs";
const PIXEL: &str = "src/wedge/pixel.rs";
const LEARNER: &str = "src/wedge/dqn/learner.rs";

/// Where the DQN region of the mixed pixel file begins. The region runs from the pixel trainer's
/// own rustdoc to the end of the file's production code, so it covers `train_dqn_resident_pixel`,
/// its checkpointing sibling, the two admitted seams and the implementation — and nothing
/// belonging to REINFORCE or the shared evaluator, which precede it.
const PIXEL_DQN_START: &str = "/// Off-policy DQN over PIXEL observations rendered on-device";

#[must_use]
fn source_path(relative: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(relative)
}

#[must_use]
fn read_source(relative: &str) -> String {
    fs::read_to_string(source_path(relative))
        .unwrap_or_else(|error| panic!("expected {relative} to exist: {error}"))
}

/// Everything before the file's unit-test module (the whole file when it carries none). Unit tests
/// may legitimately name a scalar knob or build a bespoke net; production code is what these
/// boundary rules govern.
#[must_use]
fn production_section(relative: &str) -> String {
    let source = read_source(relative);
    match source.find("\nmod tests {") {
        Some(index) => source[..index].to_string(),
        None => source,
    }
}

/// The two halves of `src/wedge/pixel.rs`: `(dqn_region, everything_else)`.
#[must_use]
fn pixel_split() -> (String, String) {
    let production = production_section(PIXEL);
    let start = production.find(PIXEL_DQN_START).unwrap_or_else(|| {
        panic!("{PIXEL} must still open its DQN region with {PIXEL_DQN_START:?}")
    });
    (
        production[start..].to_string(),
        production[..start].to_string(),
    )
}

#[must_use]
fn pixel_dqn_section() -> String {
    pixel_split().0
}

/// The learner-state vocabulary: the optimiser adaptor and its construction, the gradient
/// computation, and the two full-state checkpoint helpers that serialise exactly those parameters
/// and moments.
///
/// `save_full_state` / `load_full_state` are the pair `src/wedge/checkpoint.rs` owns and the
/// `src/wedge/mod.rs` facade exposes; the REINFORCE pixel trainer next door still uses its own,
/// which is why these are checked against the DQN region rather than the whole mixed file.
const LEARNER_STATE_VOCABULARY: &[(&str, &str)] = &[
    ("ModuleOptimizer", "the optimiser state type"),
    ("AdamConfig", "optimiser construction"),
    ("GradientsParams", "the gradient computation"),
    (".backward()", "the gradient computation"),
    ("optim.step(", "the Adam parameter step"),
    ("load_full_state", "the warm full-state resume"),
    ("save_full_state", "the end-of-run full-state save"),
];

/// LEARNER STATE lives in `src/wedge/dqn/learner.rs` rather than either resident face.
/// Every token of the learner-state vocabulary must appear in the learner module and in
/// NEITHER face, which keep collection, evaluation, the adapters and the registry mapping.
#[test]
fn dqn_learner_state_lives_in_its_own_module() {
    let learner = production_section(LEARNER);
    assert!(
        learner.contains("struct DqnLearner<N: Module>"),
        "{LEARNER} must define the mutable DQN learner-state type, generic over the NET so the \
         state-vector and pixel faces share one implementation of every update part"
    );
    assert!(
        learner.contains("struct DqnHyper"),
        "{LEARNER} must define the immutable DQN hyper-parameter record"
    );
    // A DECLARATION, not a mention: the prose above and the `Module` bound both name
    // traits — what may not appear is a custom trait. A `QNet` trait is avoided because
    // it would have to be implemented for `PixelNet`, a type the REINFORCE pixel trainer also owns.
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
        "{LEARNER} must declare NO trait: the learner is generic over burn's OWN module bounds, and \
         learner modules declare data contracts before execution traits — found {declared:?}"
    );

    let dqn = production_section(DQN);
    let pixel_dqn = pixel_dqn_section();
    for (token, meaning) in LEARNER_STATE_VOCABULARY {
        assert!(
            learner.contains(token),
            "{LEARNER} must own {meaning} (`{token}`) — the learner-state split moved it there"
        );
        assert!(
            !dqn.contains(token),
            "{DQN} must not carry {meaning} (`{token}`): DQN learner state belongs to {LEARNER}, \
             and this file keeps only collection, evaluation, the two adapters and the typed \
             dispatch"
        );
        assert!(
            !pixel_dqn.contains(token),
            "{PIXEL}'s DQN region must not carry {meaning} (`{token}`): the pixel face reaches the \
             same {LEARNER} the state-vector face does"
        );
    }
}

/// The per-iteration algorithm has one implementation site in the learner: the ε schedule, the
/// ε-greedy and replay-index draws, the Double-DQN target, the Huber loss, the Adam
/// step, and the hard target sync. Keeping both faces on this implementation prevents drift.
#[test]
fn the_dqn_update_has_one_implementation_site_per_part() {
    let learner = production_section(LEARNER);
    let dqn = production_section(DQN);
    let pixel_dqn = pixel_dqn_section();
    // Each fragment below is SPELLING-INDEPENDENT: it is arithmetic the part cannot be written
    // without, so re-deriving ε off a config, or re-typing the Huber threshold against a local net,
    // trips it no matter what the surrounding identifiers are called.
    for (token, part) in [
        ("(EPS_FLOOR - ", "the linear ε-decay schedule"),
        (
            "greedy.mask_where(coin, explore_pick)",
            "the ε-greedy exploration draw",
        ),
        ("rng.random_range(0..filled)", "the replay-index draw"),
        (
            ".gather(1, next_action)",
            "the Double-DQN target evaluation",
        ),
        ("self.hyper.gamma", "the discounted TD target"),
        ("add_scalar(1.0)", "the (1 - done) bootstrap mask"),
        ("greater_elem(1.0)", "the Huber (smooth-L1) threshold"),
        (
            "self.optim.step(self.hyper.learning_rate",
            "the Adam parameter step",
        ),
        (
            "(iteration + 1).is_multiple_of(self.hyper.target_update_every)",
            "the hard target-network sync",
        ),
    ] {
        assert_eq!(
            learner.matches(token).count(),
            1,
            "{LEARNER} must hold exactly one implementation site of {part} (`{token}`)"
        );
        assert!(
            !dqn.contains(token),
            "{DQN} must not re-implement {part} (`{token}`) — it lives in {LEARNER}"
        );
        assert!(
            !pixel_dqn.contains(token),
            "{PIXEL}'s DQN region must not re-implement {part} (`{token}`) — it lives in {LEARNER}"
        );
    }
    // The exploration draw needs TWO device draws (the action pick and the coin), so it is banned
    // from the faces rather than counted in the learner.
    for (face, source) in [(DQN, &dqn), (PIXEL, &pixel_dqn)] {
        assert!(
            !source.contains("Distribution::Uniform"),
            "the {face} resident face must not re-implement the exploration draw — it belongs to \
             `learner::epsilon_greedy_actions`, which both faces reach"
        );
    }

    // Each named part has exactly one BODY, so a second one cannot be smuggled in beside it.
    for (token, part) in [
        ("fn epsilon_at", "the ε schedule"),
        ("fn epsilon_greedy_actions", "the exploration policy"),
        ("fn run_updates", "the per-iteration update schedule"),
        ("fn update_step", "the Double-DQN + Huber + Adam TD step"),
        ("fn sync_target_if_due", "the target-network sync"),
        ("fn save", "the learner's own persistence"),
        ("fn online_valid", "the online net's inference read"),
    ] {
        assert_eq!(
            learner.matches(token).count(),
            1,
            "{LEARNER} must hold exactly one body of {part} (`{token}`)"
        );
    }

    // ...and BOTH faces reach every one of them. This is the half that makes it a de-duplication
    // rather than a relocation: a learner with one consumer would satisfy every rule
    // above and remove no duplication at all.
    for (face, source) in [(DQN, &dqn), (PIXEL, &pixel_dqn)] {
        for reach in [
            "DqnLearner::try_new(",
            "learner.epsilon_at(iteration)",
            "epsilon_greedy_actions(",
            "learner.run_updates(",
            "learner.sync_target_if_due(iteration)",
            "learner.online_valid()",
            "let saved = learner",
            ".save(ckpt_dir)",
        ] {
            assert!(
                source.contains(reach),
                "the {face} resident face must reach the shared learner as `{reach}` — both faces \
                 must consume it, or nothing was de-duplicated"
            );
        }
    }
    // The two faces differ ONLY in the net type and the observation rank.
    assert!(
        dqn.contains("DqnLearner<PolicyNet>"),
        "the state-vector face's learner must be the `PolicyNet` instantiation"
    );
    assert!(
        pixel_dqn.contains("DqnLearner<PixelNet>"),
        "the pixel face's learner must be the `PixelNet` instantiation of the SAME type"
    );
}

/// `DqnConfig` is a public fifteen-field struct. The learner takes one immutable `DqnHyper` record,
/// built at a single mapping point; it does not read the public config directly.
#[test]
fn dqn_learner_knobs_travel_as_one_immutable_record() {
    // A record LITERAL opens its own line (`DqnHyper {`); the mapper's own return type mentions the
    // name on an `fn` line, and the learner's own definition on a `struct` line, neither of which
    // is a construction.
    #[must_use]
    fn constructions(source: &str) -> usize {
        source
            .lines()
            .filter(|line| {
                let line = line.trim();
                line.ends_with("DqnHyper {") && !line.contains("fn ") && !line.contains("struct ")
            })
            .count()
    }

    let learner = production_section(LEARNER);
    assert!(
        !learner.contains("DqnConfig"),
        "{LEARNER} must never see the public `DqnConfig`: its contract is the narrow `DqnHyper` \
         record"
    );
    assert!(
        learner.contains("#[derive(Clone, Copy, Debug)]"),
        "{LEARNER}'s knob record must be an immutable `Copy` value, like every other family's learner"
    );

    let facade = production_section("src/wedge/dqn.rs");
    let config = production_section(DQN_CONFIG);
    assert!(
        config.contains("pub struct DqnConfig"),
        "{DQN_CONFIG} must own DqnConfig"
    );
    assert!(
        !facade.contains("pub struct DqnConfig"),
        "the facade must only re-export DqnConfig"
    );
    assert!(
        config.contains("pub(in crate::wedge) const fn hyper"),
        "the pixel face keeps the original wedge-scoped mapper reach"
    );
    assert!(
        !facade.contains("DqnHyper {"),
        "the facade must not define the hyper mapper"
    );
    assert_eq!(
        constructions(&production_section(DQN_CONFIG)),
        1,
        "{DQN} must build the DQN hyper-parameter record at exactly one mapping point, next to the \
         `DqnConfig` it maps — not once per call site and not once per face"
    );
    assert_eq!(
        constructions(&pixel_dqn_section()),
        0,
        "{PIXEL}'s DQN region must reach the state-vector face's ONE mapper, not build a second \
         record of its own"
    );
    for (face, source) in [(DQN, production_section(DQN)), (PIXEL, pixel_dqn_section())] {
        assert!(
            source.contains("config.hyper()"),
            "the {face} resident face must map its public config onto the record through the one \
             `DqnConfig::hyper` mapper"
        );
    }
    // The learner reads these knobs through its immutable hyperparameter record.
    for (face, source) in [
        (DQN_CONFIG, production_section(DQN_CONFIG)),
        (PIXEL, pixel_dqn_section()),
    ] {
        for knob in [
            "config.gamma",
            "config.learning_rate",
            "config.batch_size",
            "config.updates_per_iter",
            "config.target_update_every",
            "config.epsilon",
        ] {
            assert_eq!(
                source.matches(knob).count(),
                usize::from(face == DQN_CONFIG),
                "the {face} resident face may name `{knob}` only where it VALIDATES it (the \
                 state-vector config leaf owns the family guard); the update rule reads it off `DqnHyper`"
            );
        }
    }
}

/// Both resident faces access the online net, target net, and Adam moments through the learner
/// interface for construction, resume, update, clone, and save.
#[test]
fn the_dqn_learner_state_has_no_external_reach_ins() {
    let dqn = production_section(DQN);
    let pixel_dqn = pixel_dqn_section();
    for (face, source) in [(DQN, &dqn), (PIXEL, &pixel_dqn)] {
        for poke in [
            "let mut qnet",
            "let mut optim",
            "let mut target",
            "qnet.valid()",
            "target.valid()",
            "qnet.clone()",
            "optim.to_record()",
            "learner.qnet",
            "learner.optim",
            "learner.target",
            "learner.hyper",
        ] {
            assert!(
                !source.contains(poke),
                "the {face} resident face still reaches DQN learner state as `{poke}` — the \
                 learner exposes a narrow method interface instead of bare locals or public fields"
            );
        }
    }
    // The learner's own fields stay private: no `pub` field may leak the nets or the moments.
    let learner = production_section(LEARNER);
    for leak in [
        "pub(crate) qnet:",
        "pub(crate) target:",
        "pub(crate) optim:",
        "pub qnet:",
        "pub target:",
        "pub optim:",
    ] {
        assert!(
            !learner.contains(leak),
            "{LEARNER} must not expose `{leak}`: the nets and the Adam moments are private state"
        );
    }
}

/// Scope pin: `src/wedge/pixel.rs` is shared with the pixel REINFORCE trainer and the pixel
/// evaluator. REINFORCE must own its OWN optimiser and persistence — routing it through
/// `DqnLearner` is forbidden.
///
/// It also pins the shared types: `PixelNet` and `FrameStack` are used by REINFORCE and by the
/// evaluator, so both stay in `pixel.rs`.
#[test]
fn the_pixel_reinforce_neighbours_keep_their_own_learner() {
    let (dqn_region, rest) = pixel_split();
    for (token, what) in [
        ("AdamConfig", "its own optimiser construction"),
        ("GradientsParams", "its own gradient computation"),
        ("save_full_state", "its own end-of-run save"),
        ("load_full_state", "its own warm resume"),
    ] {
        assert!(
            rest.contains(token),
            "{PIXEL}'s non-DQN neighbours must keep {what} (`{token}`) — the split's scope was the \
             DQN functions only"
        );
    }
    assert!(
        rest.contains("fn train_reinforce_resident_pixel_impl"),
        "{PIXEL} must still own the pixel REINFORCE trainer outside the DQN region"
    );
    // The `use` line naming the shared learner sits above the region and is expected; what must not
    // appear outside the region is an INSTANTIATION or a construction of one.
    for reach in ["DqnLearner<", "DqnLearner::try_new("] {
        assert!(
            !rest.contains(reach),
            "{PIXEL}'s non-DQN neighbours must not reach the DQN learner as `{reach}`: \
             REINFORCE-from-pixels is a different family and a different slice's call"
        );
    }
    // Both shared types stay put, and the DQN region only USES them.
    for (token, sharers) in [
        ("struct PixelNet", "REINFORCE and the evaluator"),
        ("struct FrameStack", "REINFORCE and the evaluator"),
    ] {
        assert!(
            rest.contains(token),
            "`{token}` must stay in {PIXEL} — it is shared with {sharers}"
        );
        assert!(
            !dqn_region.contains(token),
            "the DQN region must not redefine `{token}`"
        );
    }
}
