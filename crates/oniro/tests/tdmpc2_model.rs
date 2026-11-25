//! TD-MPC2 model-boundary regression. Model types and checkpoint state live in
//! `src/tdmpc2/model.rs`; CPU trainers keep collection, objectives, evaluation, and orchestration.
//! Trace comparisons cover numerical behavior. These checks protect ownership and prevent
//! trainer code or external callers from reaching model parameters directly.

use std::fs;
use std::path::{Path, PathBuf};

const MODEL: &str = "src/tdmpc2/model.rs";
/// The model layer's leaf modules: `MODEL` itself only declares and re-exports them.
const MODEL_LEAVES: [&str; 2] = ["src/tdmpc2/model/latent.rs", "src/tdmpc2/model/planner.rs"];
/// The model layer unit tests keep a single-env planner oracle for comparison.
const MODEL_TESTS: &str = "src/tdmpc2/model/latent/tests.rs";
const DISCRETE: &str = "src/tdmpc2.rs";
const CONTINUOUS: &str = "src/tdmpc2_continuous.rs";

/// Both CPU trainers of the `tdmpc2` family — everything except the model module itself.
const FAMILY_WITHOUT_MODEL: [&str; 2] = [DISCRETE, CONTINUOUS];

#[must_use]
fn source_path(relative: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(relative)
}

#[must_use]
fn read_source(relative: &str) -> String {
    if relative == MODEL {
        let production = |path: &str| {
            let source = fs::read_to_string(source_path(path))
                .unwrap_or_else(|error| panic!("expected {path} to exist: {error}"));
            source
                .find("#[cfg(test)]\nmod ")
                .map_or(source.as_str(), |index| &source[..index])
                .to_owned()
        };
        return [MODEL, MODEL_LEAVES[0], MODEL_LEAVES[1]]
            .map(production)
            .join("\n");
    }
    fs::read_to_string(source_path(relative))
        .unwrap_or_else(|error| panic!("expected {relative} to exist: {error}"))
}

/// Everything before its first named `#[cfg(test)] mod ...` marker (the whole file when it carries
/// no unit-test module). Unit tests may legitimately build a bespoke net, poke at a parameter or —
/// as the model module's own tests do — keep a single-env MPPI planner as an oracle. These boundary
/// rules apply to production code.
#[must_use]
fn production_section(relative: &str) -> String {
    let production = |source: String| match source.find("#[cfg(test)]\nmod ") {
        Some(index) => source[..index].to_string(),
        None => source,
    };
    let owners: &[&str] = if relative == DISCRETE {
        &[
            DISCRETE,
            "src/tdmpc2/td_mpc2_config.rs",
            "src/tdmpc2/td_mpc2.rs",
            "src/tdmpc2/trainer.rs",
            "src/tdmpc2/browser_memory.rs",
            "src/tdmpc2/collection.rs",
            "src/tdmpc2/registry.rs",
            "src/tdmpc2/population.rs",
        ]
    } else if relative == CONTINUOUS {
        &[
            CONTINUOUS,
            "src/tdmpc2_continuous/td_mpc2_continuous_config.rs",
            "src/tdmpc2_continuous/td_mpc2_continuous.rs",
            "src/tdmpc2_continuous/trainer.rs",
            "src/tdmpc2_continuous/collection.rs",
        ]
    } else {
        return production(read_source(relative));
    };
    owners
        .iter()
        .map(|owner| production(read_source(owner)))
        .collect::<Vec<_>>()
        .join("\n")
}

/// The production section with `///` / `//!` doc lines stripped. The model module's own docs must
/// be free to NAME the public configs and the word "trait" while explaining why it takes neither;
/// what the rules below govern is code.
#[must_use]
fn production_code(relative: &str) -> String {
    production_section(relative)
        .lines()
        .filter(|line| {
            let trimmed = line.trim_start();
            !trimmed.starts_with("///") && !trimmed.starts_with("//!")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// The model-layer vocabulary: net construction, the non-autodiff inference snapshot, the optimiser
/// adaptors, the gradient computation, and the portable / id-preserving / optimiser-moment
/// persistence of exactly those parameters.
///
/// `checkpoint::save_replay` / `save_progress` are deliberately ABSENT: they persist collection
/// state in the family checkpoint adapter, while this model layer persists parameters.
const MODEL_LAYER_VOCABULARY: &[(&str, &str)] = &[
    ("LatentModel::new", "latent world-model construction"),
    ("QEnsemble::new", "the per-action Q-ensemble construction"),
    ("QSAEnsemble::new", "the Q(z, a) ensemble construction"),
    ("TanhGaussianPolicy::new", "policy-prior construction"),
    ("adam_config(", "optimiser construction"),
    ("ModuleOptimizer", "the optimiser state type"),
    ("GradientsParams", "the gradient computation"),
    (".valid()", "the non-autodiff inference snapshot"),
    ("soft_update(", "the Polyak EMA of the target ensemble"),
    ("save_module_to(", "portable model / Q / policy persistence"),
    ("load_module::", "portable model / Q / policy restore"),
    ("save_module_record", "id-preserving record persistence"),
    ("load_module_record", "id-preserving record restore"),
    ("checkpoint::save_record", "optimiser-moment persistence"),
    ("checkpoint::load_record", "optimiser-moment restore"),
];

/// The model layer lives in `src/tdmpc2/model.rs`, outside the CPU trainer modules.
#[test]
fn tdmpc2_model_layer_lives_in_its_own_module() {
    let model = read_source(MODEL);
    for declaration in [
        "pub(crate) struct TdMpc2Model",
        "pub(crate) struct TdMpc2ContinuousModel",
        "pub(crate) struct TdMpc2ModelSpec",
        "pub(crate) struct TdMpc2ContinuousModelSpec",
    ] {
        assert!(
            model.contains(declaration),
            "{MODEL} must define `{declaration}` — the two parameter sets that own the family's \
             `#[derive(Module)]` aggregates, and the two immutable knob records"
        );
    }
    // The two `#[derive(Module)]` aggregates are plain bundles of toolkit nets, owned beside their
    // parts so the GPU-resident tier names them without importing a CPU trainer module; the
    // model module re-exports them at the family paths.
    let nets = read_source("src/toolkit/nets.rs");
    for declaration in ["pub struct TdMpc2Nets", "pub struct ContinuousNets"] {
        assert!(
            nets.contains(declaration) && !model.contains(declaration),
            "src/toolkit/nets.rs, not {MODEL}, must define `{declaration}`"
        );
    }
    assert!(
        model.contains("pub use crate::toolkit::nets::{ContinuousNets, TdMpc2Nets};"),
        "{MODEL} must re-export the two aggregates at their family paths"
    );
    // A declaration, not a mention: Burn's own `Module` / `Module` bounds appear throughout.
    // What may not appear is a trait defined in this module.
    let declared: Vec<&str> = model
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
        "{MODEL} must declare NO trait: the two parameter sets are concrete and what they share is \
         shared as free functions under burn's OWN module bounds — found {declared:?}"
    );

    for (token, meaning) in MODEL_LAYER_VOCABULARY {
        assert!(
            model.contains(token),
            "{MODEL} must own {meaning} (`{token}`)"
        );
        for relative in FAMILY_WITHOUT_MODEL {
            assert!(
                !production_section(relative).contains(token),
                "{relative} still carries {meaning} (`{token}`): the TD-MPC2 parameters belong to \
                 {MODEL}, and the trainers keep only the objective, collection, evaluation, the \
                 browser stepper and the family checkpoint adapter"
            );
        }
    }
}

/// TD-MPC2's forward
/// surface is not one thing but several — the enumerated greedy plan, the MPPI search, the Polyak
/// EMA, the Adam steps, and the three checkpoint entries each have one implementation site in the
/// model module, shared by both faces.
///
/// The MPPI pin is the load-bearing one: the policy-prior rollout, candidate draw, on-device
/// scoring, finite-score sanitisation, elite sort and softmax refit must exist once, in
/// `plan_batch`, rather than as single-env and batched copies differing only in
/// env-major indexing. The discrete face uses `enumerated_plan_batch` and the
/// GPU-resident continuous face uses `plan_batch_resident_on`; each has one site.
/// The CPU continuous face must not reintroduce a second copy.
#[test]
fn the_tdmpc2_model_forward_surface_has_one_implementation_site_per_part() {
    let model = production_section(MODEL);
    for (token, part, sites) in [
        (
            "spec.plan_min_std",
            "the MPPI std floor — i.e. the MPPI refit, i.e. the MPPI planner",
            1usize,
        ),
        ("spec.plan_iters", "the MPPI refinement loop", 1),
        ("spec.plan_elites", "the MPPI elite selection", 1),
        (
            "enumerated_plan_batch(",
            "the enumerated greedy-plan search (its definition and its one call)",
            2,
        ),
        ("fn plan_batch", "the batched MPPI body", 1),
        ("fn save_common", "the shared checkpoint save engine", 1),
        (
            "fn resume_common",
            "the shared checkpoint restore engine",
            1,
        ),
        (
            "spec.q_ema_tau",
            "the Polyak EMA rate (once per face — the two faces' targets are different types)",
            2,
        ),
        (
            "fn plan_from_obs",
            "the plan-from-observations entry (once per face)",
            2,
        ),
        ("fn optimise(", "the parameter Adam step (once per face)", 2),
        (
            "fn polyak_target(",
            "the target-ensemble EMA (once per face)",
            2,
        ),
        ("fn save(", "the checkpoint save entry (once per face)", 2),
        (
            "fn resume(",
            "the full-state restore entry (once per face)",
            2,
        ),
        (
            "fn load_inference(",
            "the checkpoint-eval warm load (once per face)",
            2,
        ),
        (
            "fn optimise_policy(",
            "the continuous policy-prior Adam step",
            1,
        ),
    ] {
        assert_eq!(
            model.matches(token).count(),
            sites,
            "{MODEL} must hold exactly {sites} implementation site(s) of {part} (`{token}`)"
        );
        for relative in FAMILY_WITHOUT_MODEL {
            assert!(
                !production_section(relative).contains(token),
                "{relative} must not re-implement {part} (`{token}`) — the TD-MPC2 forward surface \
                 lives in {MODEL}"
            );
        }
    }
    // Every gradient tape in the family is closed inside the model module: two model+value steps
    // and the continuous policy-prior step. `backward()` outside it would mean a caller had been
    // handed the net bundle again.
    assert_eq!(
        production_section(MODEL).matches(".backward()").count(),
        3,
        "{MODEL} must close exactly three gradient tapes (discrete model+value, continuous \
         model+value, continuous policy prior)"
    );
    for relative in FAMILY_WITHOUT_MODEL {
        assert!(
            !production_section(relative).contains(".backward()"),
            "{relative} must not run a backward pass: it builds the objective and hands the loss \
             tensor to the model, which owns the parameters the gradients are keyed by"
        );
    }
}

/// The model takes one immutable `Copy` record built at a single mapping point next to the config;
/// it cannot read collector-only fields such as `rounds`, and the collector cannot read model-only
/// fields such as `q_ema_tau`.
#[test]
fn tdmpc2_model_knobs_travel_as_one_immutable_record() {
    let model = production_code(MODEL);
    for config in ["TdMpc2Config", "TdMpc2ContinuousConfig"] {
        assert!(
            !model.contains(config),
            "{MODEL} must never see the public `{config}` in code: its contract is the narrow \
             `*ModelSpec` record"
        );
    }
    for (relative, spec) in [
        ("src/tdmpc2/td_mpc2_config.rs", "TdMpc2ModelSpec {"),
        (
            "src/tdmpc2_continuous/td_mpc2_continuous_config.rs",
            "TdMpc2ContinuousModelSpec {",
        ),
    ] {
        // A record LITERAL opens its own line; the mapper's own return type mentions the name on an
        // `fn` line, which is not a construction.
        let constructions = production_section(relative)
            .lines()
            .filter(|line| {
                let line = line.trim();
                line.ends_with(spec) && !line.contains("fn ")
            })
            .count();
        assert_eq!(
            constructions, 1,
            "{relative} must build the model knob record at exactly one mapping point, next to the \
             config it maps — not once per call site and not once per entry point"
        );
    }
    // The immutable knob records are cheap enough to pass by value.
    let model_source = read_source(MODEL);
    assert_eq!(
        model_source
            .matches("#[derive(Clone, Copy, Debug)]")
            .count(),
        2,
        "{MODEL} must declare both knob records as immutable `Copy` values"
    );
}

/// Sites outside the model use its narrow interface to access parameters for resume, save, and
/// evaluation; they do not reach into model internals.
#[test]
fn the_tdmpc2_model_state_has_no_external_reach_ins() {
    for relative in FAMILY_WITHOUT_MODEL {
        let production = production_section(relative);
        // Code spellings only: call-site comments may name model concepts without reaching in.
        for poke in [
            "agent.nets.",
            "&mut agent.nets",
            "agent.target_q",
            "agent.optim",
            "agent.policy.",
            "&mut agent.policy",
            "agent.pi_optim",
            "self.nets.",
            "self.target_q",
            "self.optim.",
            "self.pi_optim",
            "self.policy.",
            "self.plan_actions",
            "self.plan_onehots",
            "self.action_mid",
            "self.action_half",
            "self.action_low[",
            "self.action_high[",
            "nets.model.",
            "nets.q.",
        ] {
            assert!(
                !production.contains(poke),
                "{relative} still reaches into the model's private state as `{poke}` — the model \
                 exposes a narrow method interface instead of reachable fields"
            );
        }
    }
    // Nor may the resident tier be involved: the types and shared enumerated core are re-exported
    // from their original paths. Those re-exports are the contract.
    let discrete = production_section(DISCRETE);
    for reexport in [
        "pub use crate::toolkit::nets::{LatentModel, PixelShape, QEnsemble};",
        "pub use model::TdMpc2Nets;",
        "pub(crate) use model::enumerated_plan_batch;",
    ] {
        assert!(
            discrete.contains(reexport),
            "{DISCRETE} must keep `{reexport}` so the GPU-resident twin's existing paths resolve \
             unchanged"
        );
    }
    assert!(
        production_section(CONTINUOUS).contains("pub use crate::tdmpc2::model::ContinuousNets;"),
        "{CONTINUOUS} must keep the ContinuousNets model re-export so the GPU-resident twin's \
         existing path resolves unchanged"
    );
}

/// Keep the planner oracles and their equivalence checks from accidental deletion.
#[test]
fn the_planner_oracles_and_their_equivalence_tests_still_exist() {
    const WEDGE_CONTINUOUS: &str = "src/wedge/tdmpc2_continuous/wedge_tests.rs";
    for (file, needles) in [
        (
            MODEL,
            [
                "fn single_env_plan_oracle",
                "fn plan_batch_matches_plan_at_n1",
            ],
        ),
        (
            WEDGE_CONTINUOUS,
            [
                "fn sync_plan_batch_resident_oracle",
                "fn the_shared_planner_reproduces_the_sync_planner",
            ],
        ),
    ] {
        let source = if file == MODEL {
            fs::read_to_string(source_path(MODEL_TESTS))
                .unwrap_or_else(|error| panic!("expected {MODEL_TESTS} to exist: {error}"))
        } else {
            read_source(file)
        };
        for needle in needles {
            assert!(
                source.contains(needle),
                "{file} lost `{needle}`: the planner oracle and its equivalence test are \
                 load-bearing test infrastructure — without them the shared planner's \
                 equivalence is an assumption, not a proof. If the comparison is removed \
                 deliberately, replace the equivalence evidence and update this pin in the same \
                 change."
            );
        }
    }
}
