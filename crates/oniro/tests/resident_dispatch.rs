//! Resident dispatch resolves each `[train] env` selector through typed tables for every tier.
//! These tables are the only mapping from environment names to resident environment types.
//!
//! Structural tests pin the table boundary and keep family dispatch, advertised rows, and
//! user-visible refusals aligned. Trace comparisons and resident tests cover trainer behavior.
//! Browser dispatch and registry capability rows are outside this test's boundary.

use std::fs;
use std::path::{Path, PathBuf};

const ALGO: &str = "src/wedge_algo.rs";
const EXEC: &str = "src/wedge/exec.rs";

/// Every family module that reaches the DISCRETE table (the production rows).
const DISCRETE_CONSUMERS: &[&str] = &[
    "src/wedge/reinforce.rs",
    "src/wedge/ppo/trainer.rs",
    "src/wedge/sac/discrete.rs",
    "src/wedge/dqn/trainer.rs",
    "src/wedge/dreamer.rs",
    "src/wedge/tdmpc2.rs",
];

/// The five `[train] env` selectors with a resident row, as a user writes them in TOML.
const SELECTORS: &[&str] = &[
    "cartpole",
    "flappy",
    "pendulum",
    "mountaincarcontinuous",
    "pointmass",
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

/// Everything before the file's unit-test module. Unit tests legitimately spell a full refusal
/// string or name a concrete env type to check the table against it; production code is what these
/// boundary rules govern.
#[must_use]
fn production_section(relative: &str) -> String {
    let source = read_source(relative);
    match source.find("\nmod tests {") {
        Some(index) => source[..index].to_string(),
        None => source,
    }
}

#[must_use]
fn count(haystack: &str, needle: &str) -> usize {
    haystack.matches(needle).count()
}

/// The body of one `pub(crate) static <NAME>: &[…] = &[ … ];` table, so a rule can read ONE table
/// rather than the whole file (all three tables live in `exec.rs`, and `cartpole` is legitimately a
/// row of two of them).
#[must_use]
fn table_body(source: &str, table: &str) -> String {
    let declaration = format!("pub(crate) static {table}");
    let start = source
        .find(&declaration)
        .unwrap_or_else(|| panic!("{EXEC} must still declare the {table} dispatch table"));
    let end = source[start..].find("];").map_or_else(
        || panic!("{table} must still be a `&[…]` literal of rows"),
        |offset| start + offset,
    );
    source[start..end].to_string()
}

/// The row selectors of one table, in declaration order — which is also the order its refusal
/// advertises them in.
#[must_use]
fn table_selectors(source: &str, table: &str) -> Vec<String> {
    let body = table_body(source, table);
    body.match_indices("name: \"")
        .map(|(index, marker)| {
            let rest = &body[index + marker.len()..];
            let end = rest
                .find('"')
                .expect("a row selector must be a closed string literal");
            rest[..end].to_string()
        })
        .collect()
}

/// RULE 1 — registry dispatch does not match on an env name.
///
/// The TOML selectors identify supported envs, so a second dispatch shape could drift from the
/// shared registry. Markers use the selectors themselves, so helper names cannot evade the rule.
#[test]
fn the_registry_glue_matches_on_no_env_selector() {
    let algo = production_section(ALGO);
    assert_eq!(
        count(&algo, "match env {"),
        0,
        "{ALGO} must not dispatch a `[train] env` name with a match — the tables in {EXEC} do that"
    );
    for selector in SELECTORS {
        let arm = format!("\"{selector}\" =>");
        assert_eq!(
            count(&algo, &arm),
            0,
            "{ALGO} must carry no `{arm}` dispatch arm: an env is a table ROW, not an arm in six \
             families' entry points"
        );
    }
}

/// RULE 2 — the registry glue names no concrete resident env TYPE.
///
/// Monomorphization is kept (each table column is a compile-time instantiation of one generic
/// body), but it happens in ONE place. A trainer entry reached with a hardwired
/// `::<WgpuResident…>` turbofish here would be a dispatch the tables cannot see and the refusal
/// roster cannot describe.
#[test]
fn the_registry_glue_names_no_concrete_resident_env_type() {
    let algo = production_section(ALGO);
    assert_eq!(
        count(&algo, "WgpuResident"),
        0,
        "{ALGO} must reach every resident env type through a table column in {EXEC}, never by \
         naming the type"
    );
    assert_eq!(
        count(&algo, "gymnasium::envs::"),
        0,
        "{ALGO} must import no env types: the eleven dispatch blocks each carried their own \
         `use gymnasium::envs::{{…}}` roster of the very types the tables now hold"
    );
}

/// RULE 3 — one row per selector per tier, and the rows are the roster.
///
/// A duplicated row would make dispatch depend on declaration order; a missing one would silently
/// drop a shipped env. `cartpole` is deliberately a row of TWO tables (a state-obs discrete env and
/// a pixel-render env are different surfaces of the same environment), which is why this reads one
/// table at a time instead of counting selectors file-wide.
#[test]
fn each_tier_holds_exactly_one_row_per_shipped_env() {
    let exec = production_section(EXEC);
    for (table, expected) in [
        ("RESIDENT_DISCRETE_ENVS", vec!["cartpole"]),
        ("RESIDENT_PIXEL_ENVS", vec!["cartpole", "flappy"]),
        (
            "RESIDENT_CONTINUOUS_ENVS",
            vec!["pendulum", "mountaincarcontinuous", "pointmass"],
        ),
    ] {
        let selectors = table_selectors(&exec, table);
        assert_eq!(
            selectors, expected,
            "{table} must hold exactly these rows, in this order — the order is the roster its \
             refusal advertises"
        );
        let mut sorted = selectors.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(
            sorted.len(),
            selectors.len(),
            "a duplicate row in {table} would make dispatch order-dependent"
        );
    }
}

/// RULE 4 — there is ONE unknown-selector refusal, and it renders its roster from the rows.
///
/// The refusal renders its roster from registry rows. Pinning the user-visible text catches a
/// reintroduced hardwired roster, regardless of helper name.
#[test]
fn the_unknown_selector_refusal_is_rendered_from_the_rows() {
    let algo = production_section(ALGO);
    assert_eq!(
        count(&algo, "has no resident"),
        0,
        "{ALGO} must construct no env refusal of its own — resolution and its refusal belong to \
         the tables"
    );

    let exec = production_section(EXEC);
    assert_eq!(
        count(&exec, "has no resident"),
        1,
        "all three tiers must share ONE refusal constructor in {EXEC}"
    );
    for roster in [
        "cartpole, flappy",
        "pendulum, mountaincarcontinuous",
        "pendulum, mountaincarcontinuous, pointmass",
    ] {
        assert_eq!(
            count(&exec, roster),
            0,
            "the refusal roster {roster:?} must be JOINED from the table's rows, never written out \
             — a hardwired roster is what let the old pixel/continuous refusals drift"
        );
    }
    assert!(
        count(&exec, ".join(\", \")") == 1 && count(&exec, "roster") >= 3,
        "the one refusal must build its roster by joining the rows it was handed"
    );
}

/// RULE 5 — every managed resident eval takes its horizon from the persisted family selector.
///
/// The configured family horizon is part of `EvaluationSpec`; multiplying the requested episode
/// count by a hardcoded number or an environment cap would make runtime conditions disagree with
/// that provenance. Raw evaluators still accept an explicit fixed horizon, while every managed
/// adapter reaches the one selector.
#[test]
fn managed_eval_horizons_share_the_provenance_selector() {
    let algo = format!(
        "{}\n{}",
        production_section(ALGO),
        production_section("src/wedge_algo/validation.rs")
    );
    assert_eq!(
        count(&algo, "resident_eval_horizon("),
        0,
        "managed evaluation must not derive a horizon from episodes or an env-table constant"
    );
    assert_eq!(
        count(&algo, "resident_managed_eval_steps(config, episodes)"),
        2,
        "one root validation reach and the one shared eval adapter (`resident_eval`) must derive \
         the provenance-bound horizon"
    );
    assert_eq!(
        count(&algo, "\n    resident_eval(\n"),
        10,
        "all ten managed resident eval adapters (six families, discrete and continuous where \
         shipped) must execute through the shared eval adapter"
    );

    let exec = production_section(EXEC);
    assert_eq!(
        count(&exec, "max_episode_steps: Wgpu"),
        0,
        "the continuous dispatch table must not retain horizon metadata no managed adapter reads"
    );
}

/// RULE 6 — every column has exactly one dispatch site.
///
/// The tables are only a seam if each family reaches them once. Two sites for one column is the
/// duplication coming back under a new spelling; zero is a column no run can reach, which the
/// compiler would only notice as dead code if nothing else named it.
#[test]
fn every_table_column_has_exactly_one_dispatch_site() {
    let algo = production_section(ALGO);
    assert_eq!(
        count(&algo, "resident_pixel_env("),
        3,
        "the pixel tier dispatches exactly three times: reinforce train, dqn train, shared eval"
    );
    assert_eq!(
        count(&algo, "resident_continuous_env("),
        8,
        "the continuous tier dispatches exactly eight times: train + eval for sac, ppo, dreamer \
         and tdmpc2"
    );
    // Matched as a FIELD reach (`.column)`) rather than a bare name: several of this module's own
    // entry points are called `<family>_eval_resident_<tier>`, which contains the column name.
    for column in [
        "reinforce_run",
        "dqn_run",
        "sac_run",
        "sac_eval",
        "ppo_run",
        "ppo_eval",
        "dreamer_run",
        "dreamer_eval",
        "tdmpc2_run",
        "tdmpc2_eval",
    ] {
        let reach = format!(".{column})");
        assert_eq!(
            count(&algo, &reach),
            1,
            "column {column} must be reached from exactly one dispatch site in {ALGO}"
        );
    }
}

/// RULE 7 — the DISCRETE tier keeps its own table, its shape metadata and its six consumers.
///
/// The discrete rows carry `obs_dim`/`n_actions` (the two consts a misrouted discrete trainer
/// would get wrong) and its refusal is the only one that annotates its roster with them, so this
/// pins the separation rather than assuming it.
#[test]
fn the_discrete_tier_keeps_its_own_table_and_shape_metadata() {
    let exec = production_section(EXEC);
    assert!(
        exec.contains("obs_dim: WgpuResidentCartPole::OBS_DIM")
            && exec.contains("n_actions: WgpuResidentCartPole::N_ACTIONS"),
        "the discrete row must keep the validated shape metadata the other two tiers do not carry"
    );
    assert_eq!(
        count(&exec, "(obs {}, actions {})"),
        1,
        "the discrete refusal must keep annotating its roster with each row's shape"
    );
    for family in DISCRETE_CONSUMERS {
        let source = production_section(family);
        assert!(
            source.contains("resident_discrete_env("),
            "{family} must still resolve its env-less discrete entry through the discrete table"
        );
    }
}
