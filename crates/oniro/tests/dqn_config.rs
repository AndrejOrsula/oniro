//! The `[dqn]` config section contracts.
//!
//! Pins strict parsing, exact round-trip, schema presence without the `wedge` feature,
//! applicability-aware typed out-of-range/invariant errors naming the field, and default-config
//! serialization for the nine DQN-specific knobs (`collect_steps`, `batch_size`,
//! `updates_per_iter`, `replay_cap`, `target_update_every`, `epsilon`, `eval_every`, `eval_steps`,
//! `eval_num_envs`).
//!
//! `src/wedge_algo/tests.rs` checks that all nine fields reach `wedge::DqnConfig` with matching
//! defaults; that mapper is crate-private and requires `wedge`. `tests/wedge_run.rs` checks how the
//! section changes resident training for state vectors and pixels.
//!
//! Parsing, validation, and per-section schema checks also run with `--no-default-features`. Only
//! `config_schemas()` requires the `gymnasium` registry.

use oniro::{DqnSection, OniroError, RunConfig};

/// A strict-TOML `[dqn]` table must load into `RunConfig`.
#[test]
fn a_dqn_table_parses_under_strict_toml() {
    let config = RunConfig::from_toml_str("[dqn]\ncollect_steps = 16\n")
        .expect("a `[dqn]` table is a real config section and must parse under strict TOML");
    assert_eq!(config.dqn.collect_steps, 16);
}

/// An omitted `[dqn]` section is exactly the section default — the compatibility contract for
/// empty configs and archived `config.toml`.
#[test]
fn an_omitted_dqn_section_is_the_default() {
    let config = RunConfig::from_toml_str("").expect("an empty config is the default");
    assert_eq!(config.dqn, DqnSection::default());
    assert_eq!(RunConfig::default().dqn, DqnSection::default());
    assert_eq!(
        config.dqn.replay_cap, None,
        "the default replay capacity is the mapper's auto `num_envs × 128`, expressed as None"
    );
}

/// All nine knobs round-trip TOML → struct → TOML → struct exactly, and land on `config.dqn`.
#[test]
fn dqn_overrides_round_trip_exactly() {
    let toml = "[run]\nnum_envs = 4\n\n[dqn]\ncollect_steps = 7\nbatch_size = 24\n\
                updates_per_iter = 5\nreplay_cap = 1200\ntarget_update_every = 3\n\
                epsilon = 0.25\neval_every = 2\neval_steps = 96\neval_num_envs = 16\n";
    let config = RunConfig::from_toml_str(toml).expect("a fully-specified [dqn] section parses");
    let expected = DqnSection {
        collect_steps: 7,
        batch_size: 24,
        updates_per_iter: 5,
        replay_cap: Some(1200),
        target_update_every: 3,
        epsilon: 0.25,
        eval_every: 2,
        eval_steps: 96,
        eval_num_envs: 16,
    };
    assert_eq!(config.dqn, expected);

    let reparsed = RunConfig::from_toml_str(&config.to_toml_string().expect("serializes"))
        .expect("the archived form reparses");
    assert_eq!(
        reparsed.dqn, expected,
        "[dqn] must survive the archive round-trip"
    );
    assert_eq!(reparsed, config);
}

/// The default config ARCHIVES its `[dqn]` section (the run's `config.toml` records what applied),
/// and an unset auto replay capacity stays unset rather than being frozen to one width's number.
#[test]
fn the_default_config_serializes_a_dqn_section_with_auto_replay_cap_unset() {
    let toml = RunConfig::default().to_toml_string().expect("serializes");
    let dqn_table = toml
        .split("[dqn]")
        .nth(1)
        .expect("default config must archive a [dqn] table");
    // Scoped to the [dqn] table (the last section; `[sac]` legitimately archives its OWN
    // replay_cap above it).
    assert!(
        !dqn_table.contains("replay_cap"),
        "dqn replay_cap = None (auto) must stay OMITTED so the archived config keeps meaning \
         `num_envs × 128` at whatever width a rerun uses: [dqn]{dqn_table}"
    );
}

/// A typo'd `[dqn]` key is a strict-TOML ERROR, exactly like every other section — never a silent
/// drop that trains at the default while the archive records the request.
#[test]
fn a_misspelled_dqn_key_is_rejected() {
    let err = RunConfig::from_toml_str("[dqn]\nbatchsize = 32\n")
        .expect_err("an unknown [dqn] key must be rejected");
    assert!(
        matches!(err, OniroError::TomlDecode(_)),
        "expected a TOML decode error, got: {err}"
    );
}

/// Out-of-range `[dqn]` values are TYPED `InvalidConfig` errors naming the exact field, enforced
/// at config ingress (`validation::validate_scalar_config`) before any device or artifact work —
/// one probe per knob, each mirroring the resident trainers' own bounds.
#[test]
fn out_of_range_dqn_values_are_typed_errors_naming_the_field() {
    for (toml, field) in [
        ("[dqn]\ncollect_steps = 0\n", "dqn.collect_steps"),
        ("[dqn]\ncollect_steps = 4096\n", "dqn.collect_steps"),
        ("[dqn]\nbatch_size = 0\n", "dqn.batch_size"),
        ("[dqn]\nbatch_size = 4096\n", "dqn.batch_size"),
        ("[dqn]\nupdates_per_iter = 0\n", "dqn.updates_per_iter"),
        ("[dqn]\nupdates_per_iter = 65\n", "dqn.updates_per_iter"),
        ("[dqn]\nreplay_cap = 0\n", "dqn.replay_cap"),
        ("[dqn]\nreplay_cap = 2000000\n", "dqn.replay_cap"),
        (
            "[dqn]\ntarget_update_every = 0\n",
            "dqn.target_update_every",
        ),
        ("[dqn]\nepsilon = 1.5\n", "dqn.epsilon"),
        ("[dqn]\nepsilon = -0.1\n", "dqn.epsilon"),
        ("[dqn]\nepsilon = nan\n", "dqn.epsilon"),
        ("[dqn]\neval_every = 0\n", "dqn.eval_every"),
        ("[dqn]\neval_steps = 0\n", "dqn.eval_steps"),
        ("[dqn]\neval_steps = 200000\n", "dqn.eval_steps"),
        ("[dqn]\neval_num_envs = 0\n", "dqn.eval_num_envs"),
        ("[dqn]\neval_num_envs = 2048\n", "dqn.eval_num_envs"),
    ] {
        let selected = format!("[train]\nalgo = \"dqn\"\n\n{toml}");
        let err = RunConfig::from_toml_str(&selected)
            .expect_err(&format!("out-of-range value must be refused: {toml:?}"));
        assert!(
            matches!(err, OniroError::InvalidConfig(_)),
            "{toml:?}: expected InvalidConfig, got: {err}"
        );
        assert!(
            err.to_string().contains(field),
            "{toml:?}: the error must name {field:?}, got: {err}"
        );
    }
}

/// The resident DQN push path's HARD invariant, enforced by name at ingress: an explicit
/// `replay_cap` must be a multiple of `run.num_envs` (the trainer refuses off-multiples rather
/// than flooring them, so the config surface must too), and `batch_size` must fit the effective
/// capacity — including the auto `num_envs × 128` one.
#[test]
fn replay_cap_invariants_are_enforced_at_ingress() {
    // Off-multiple explicit capacity: refused by name.
    let err = RunConfig::from_toml_str(
        "[run]\nnum_envs = 4\n\n[train]\nalgo = \"dqn\"\n\n[dqn]\nreplay_cap = 130\n",
    )
    .expect_err("130 is not a multiple of 4 lanes");
    assert!(
        matches!(err, OniroError::InvalidConfig(_)),
        "expected InvalidConfig, got: {err}"
    );
    assert!(
        err.to_string().contains("dqn.replay_cap")
            && err.to_string().contains("multiple of run.num_envs"),
        "the error must name the field and the invariant, got: {err}"
    );

    // A batch larger than the AUTO capacity (num_envs × 128 = 128 at the default width 1) is
    // refused by name — the trainer could never sample it.
    let err = RunConfig::from_toml_str("[train]\nalgo = \"dqn\"\n\n[dqn]\nbatch_size = 256\n")
        .expect_err("batch 256 cannot fit the auto capacity 128 at num_envs = 1");
    assert!(
        err.to_string().contains("dqn.batch_size"),
        "the error must name dqn.batch_size, got: {err}"
    );
    // Positive DQN admission additionally requires a build that can dispatch DQN. The no-Gymnasium
    // config-only build validates sections without runtime capabilities; `wedge` is the executable
    // build. The default Gymnasium-without-wedge build must instead refuse the unavailable tier.
    #[cfg(any(feature = "wedge", not(feature = "gymnasium")))]
    {
        let ok = RunConfig::from_toml_str(
            "[run]\nnum_envs = 4\n\n[train]\nalgo = \"dqn\"\n\n[dqn]\nreplay_cap = 512\n",
        )
        .expect("512 is a multiple of 4 lanes");
        assert_eq!(ok.dqn.replay_cap, Some(512));

        RunConfig::from_toml_str(
            "[train]\nalgo = \"dqn\"\n\n[dqn]\nbatch_size = 256\nreplay_cap = 256\n",
        )
        .expect("batch 256 fits an explicit capacity of 256");
    }
}

/// `config_schemas()` requires `gymnasium`, not `wedge`. It must describe all nine `[dqn]` fields
/// with their bounds and defaults, even though running DQN requires `--features wedge`.
#[cfg(feature = "gymnasium")]
#[test]
fn the_dqn_schema_is_published_without_wedge() {
    let schemas = oniro::config_schemas();
    let schema = &schemas
        .iter()
        .find(|section| section.name == "dqn")
        .expect("config_schemas() must list the dqn section on a default (non-wedge) build")
        .schema;

    let props = schema["properties"]
        .as_object()
        .expect("dqn schema has properties");
    let mut names: Vec<&str> = props.keys().map(String::as_str).collect();
    names.sort_unstable();
    assert_eq!(
        names,
        [
            "batch_size",
            "collect_steps",
            "epsilon",
            "eval_every",
            "eval_num_envs",
            "eval_steps",
            "replay_cap",
            "target_update_every",
            "updates_per_iter",
        ],
        "the section exposes exactly the nine DQN knobs"
    );

    // Bounds mirror the resident validators, per field.
    for (field, min, max) in [
        ("collect_steps", 1.0, 2048.0),
        ("batch_size", 1.0, 2048.0),
        ("updates_per_iter", 1.0, 64.0),
        ("replay_cap", 1.0, 1_000_000.0),
        ("target_update_every", 1.0, 1_000_000.0),
        ("epsilon", 0.0, 1.0),
        ("eval_every", 1.0, 1_000_000.0),
        ("eval_steps", 1.0, 100_000.0),
        ("eval_num_envs", 1.0, 1024.0),
    ] {
        assert_eq!(
            props[field]["minimum"].as_f64(),
            Some(min),
            "dqn.{field}: minimum"
        );
        assert_eq!(
            props[field]["maximum"].as_f64(),
            Some(max),
            "dqn.{field}: maximum"
        );
    }

    // Defaults come from the Rust `Default` (spot the two shapes: a scalar and the nullable
    // auto-capacity field).
    assert_eq!(props["collect_steps"]["default"].as_u64(), Some(32));
    assert_eq!(props["epsilon"]["default"].as_f64(), Some(1.0));
    assert_eq!(
        props["replay_cap"]["type"],
        serde_json::json!(["integer", "null"]),
        "replay_cap is the overridable-with-auto-default field, so it must be nullable"
    );
    assert_eq!(props["replay_cap"]["default"], serde_json::Value::Null);

    // …and the registry declares the ownership the schema shows (the capability fixture pins the
    // whole matrix; this is the co-located half).
    let dqn = oniro::list_algos()
        .into_iter()
        .find(|a| a.name == "dqn")
        .expect("dqn is registered");
    assert_eq!(dqn.config_sections, ["dqn"]);
}
