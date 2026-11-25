//! REINFORCE learner-state regression: learner state lives in its own
//! module behind a narrow interface, and every construction site threads ONE immutable
//! hyper-parameter record instead of a five-scalar argument train.
//!
//! The learner split does not change behavior, so the regression test is a STRUCTURAL pin, not a
//! behavioral one: `tests/reinforce_golden.rs` compares learning curves byte for byte, and
//! must not move at all. What could regress silently is the BOUNDARY — optimizer/gradient/record
//! state creeping back into the collection-and-orchestration module, or a future knob being added
//! as yet another positional parameter on the three run-generic orchestrators. These assertions
//! scan the production sections of the family's sources so that cannot happen quietly.
//!
//! This regression covers learner state. Collection lives in `src/reinforce/collection.rs`;
//! `EpisodeGen` and evaluation live in `src/reinforce/trainer.rs`. The family checkpoint adapter owns
//! checkpoint filenames, norm-state, and the ledger assembled by `run_reinforce_from`; registry
//! mapping remains in `ReinforceAlgo`.

use std::fs;
use std::path::{Path, PathBuf};

const TRAIN: &str = "src/reinforce/trainer.rs";
const REINFORCE_PARENT: &[&str] = &[
    "src/reinforce.rs",
    TRAIN,
    "src/reinforce/managed.rs",
    "src/reinforce/reinforce_step_trainer.rs",
    "src/reinforce/registry.rs",
];
const LEARNER: &str = "src/reinforce/learner.rs";
const CONTINUOUS: &str = "src/reinforce_continuous.rs";

#[must_use]
fn source_path(relative: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(relative)
}

#[must_use]
fn read_source(relative: &str) -> String {
    fs::read_to_string(source_path(relative))
        .unwrap_or_else(|error| panic!("expected {relative} to exist: {error}"))
}

/// Everything before the file's `#[cfg(test)] mod tests` marker (the whole file when it carries
/// no unit tests). Unit tests may legitimately build a bespoke learner or name a scalar knob;
/// production code is what these boundary rules govern.
#[must_use]
fn production_section(relative: &str) -> String {
    let source = read_source(relative);
    match source.find("#[cfg(test)]\nmod tests") {
        Some(index) => source[..index].to_string(),
        None => source,
    }
}

/// The original `reinforce.rs` boundary, reassembled from the facade and its moved production owners.
/// Keep the learner outside this aggregate: its vocabulary is explicitly allowed there.
#[must_use]
fn reinforce_parent_production() -> String {
    REINFORCE_PARENT
        .iter()
        .map(|relative| production_section(relative))
        .collect::<Vec<_>>()
        .join("\n")
}

/// The learner-state vocabulary: the optimizer adaptor and its construction, the gradient
/// computation, the update's return normalization, and the two record-persistence pairs that
/// serialize exactly those parameters and moments.
const LEARNER_STATE_VOCABULARY: &[(&str, &str)] = &[
    ("ModuleOptimizer", "the optimizer state type"),
    ("AdamConfig", "optimizer construction"),
    ("GradientsParams", "the policy-gradient computation"),
    (
        "normalize_in_place",
        "the update's per-batch return normalization",
    ),
    (
        "save_module_record",
        "id-preserving policy-record persistence",
    ),
    ("load_module_record", "id-preserving policy-record restore"),
    ("checkpoint::save_record", "optimizer-moment persistence"),
    ("checkpoint::load_record", "optimizer-moment restore"),
];

/// Learner state lives in `src/reinforce/learner.rs`; collection, evaluation, the browser stepper, the
/// snapshot curriculum, and registry mapping remain outside that module.
#[test]
fn reinforce_learner_state_lives_in_its_own_module() {
    let learner = read_source(LEARNER);
    assert!(
        learner.contains("struct ReinforceLearner<S: ActionSpace>"),
        "{LEARNER} must define the mutable REINFORCE learner-state type"
    );
    assert!(
        learner.contains("struct ReinforceHyper"),
        "{LEARNER} must define the immutable REINFORCE hyper-parameter record"
    );

    let train = reinforce_parent_production();
    for (token, meaning) in LEARNER_STATE_VOCABULARY {
        assert!(
            learner.contains(token),
            "{LEARNER} must own {meaning} (`{token}`) — the learner-state split moved it there"
        );
        assert!(
            !train.contains(token),
            "the REINFORCE parent production modules must not carry {meaning} (`{token}`): \
             REINFORCE learner state belongs to \
             {LEARNER}, and this module keeps only collection, evaluation, the browser stepper, \
             the snapshot curriculum, and the registry mapping"
        );
    }
}

/// The representative-correctness-fix bar: the REINFORCE parameter update — the one line that
/// consumes the gradients — exists at exactly ONE implementation site for the whole family
/// (discrete CPU, continuous CPU, single-env, both vectorized collectors, and the browser
/// stepper all reach it). A fix to the update rule therefore changes one place.
#[test]
fn the_reinforce_parameter_update_has_one_implementation_site() {
    const UPDATE: &str = "self.optim.step(";
    let sites: Vec<&str> = [
        "src/reinforce.rs",
        TRAIN,
        "src/reinforce/managed.rs",
        "src/reinforce/reinforce_step_trainer.rs",
        "src/reinforce/registry.rs",
        LEARNER,
        CONTINUOUS,
    ]
    .into_iter()
    .filter(|relative| production_section(relative).contains(UPDATE))
    .collect();
    assert_eq!(
        sites,
        vec![LEARNER],
        "the REINFORCE optimizer step must exist once, in {LEARNER}; found it in {sites:?}"
    );
    assert_eq!(
        production_section(LEARNER).matches(UPDATE).count(),
        1,
        "{LEARNER} must hold exactly one REINFORCE parameter-update site"
    );
}

/// REINFORCE construction and each run-generic orchestrator carry one `ReinforceHyper` containing
/// `hidden`, `gamma`, `learning_rate`, `max_episode_steps`, and `entropy_coef`, grouped into run
/// options where the orchestration needs additional controls.
///
/// `max_episode_steps: usize` is deliberately absent from the forbidden list: it remains a field of
/// the collection trainer because it is the collector's episode-step cap, which the env never
/// reports.
#[test]
fn reinforce_construction_threads_one_immutable_record() {
    let train = reinforce_parent_production();
    for scalar in [
        "\n    hidden: usize,",
        "\n    gamma: f32,",
        "\n    learning_rate: f64,",
        "\n    entropy_coef: f32,",
    ] {
        let shown = scalar.trim();
        assert!(
            !train.contains(scalar),
            "{TRAIN} still spells `{shown}` as a positional parameter or a duplicated field — \
             the REINFORCE hyper-parameters travel as one `&ReinforceHyper` record"
        );
    }
    for options_type in ["ReinforceRunOptions", "ReinforceVectorizedOptions"] {
        assert!(
            train.contains(options_type),
            "the REINFORCE run-generic orchestrators across the parent production modules must \
             group immutable hyper-parameters in {options_type}"
        );
    }
    assert!(
        train.contains("hyper: &ReinforceHyper") && train.contains("hyper: &'a ReinforceHyper"),
        "REINFORCE construction and run options must retain the immutable hyper-parameter record"
    );
}

/// One record means one mapping point per typed family config: `ReinforceConfig` (discrete) and
/// `ReinforceContinuousConfig` (continuous) each build a `ReinforceHyper` exactly once, instead of
/// re-spelling the same five fields at each of their call sites.
#[test]
fn each_reinforce_config_builds_the_record_exactly_once() {
    for relative in [TRAIN, CONTINUOUS] {
        // A record LITERAL opens its own line (`ReinforceHyper {` / `crate::reinforce::ReinforceHyper
        // {`); the mapper's own return type mentions the name on an `fn` line, which is not a
        // construction.
        let source = if relative == TRAIN {
            reinforce_parent_production()
        } else {
            production_section(relative)
        };
        let constructions = source
            .lines()
            .filter(|line| {
                let line = line.trim();
                line.ends_with("ReinforceHyper {") && !line.contains("fn ")
            })
            .count();
        assert_eq!(
            constructions, 1,
            "{relative} must build the REINFORCE hyper-parameter record at exactly one mapping \
             point, not once per call site"
        );
    }
}
