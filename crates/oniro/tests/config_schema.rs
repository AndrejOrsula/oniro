//! Guards the `#[derive(ConfigSchema)]` / `#[param(...)]` schema derive: asserts each algo
//! config section's `json_schema()` emits the JSON Schema shape its downstream consumer relies on
//! (the Python bindings, which build a pydantic model per section from it). One block
//! per interesting case — plus the loader-side half of the contract, that a key the schema forbids
//! is actually rejected by `RunConfig::from_toml_str`.

use oniro::{
    DqnSection, DreamerSection, PpoSection, ReinforceContinuousSection, RssmSection, RunSection,
    SacSection, SmoothingSection, TdMpc2ContinuousSection, TdMpc2Section, TrainSection,
    WorldModelSection,
};
use std::fs;
use std::path::Path;

#[derive(Default, serde::Serialize, oniro_derive::ConfigSchema)]
struct RangeFixture {
    #[param(range(0..4))]
    half_integer: usize,
    #[param(range(-1.0..1.0))]
    half_float: f64,
    #[param(range(0..=4))]
    closed: usize,
    #[param(range(..4))]
    optional: Option<usize>,
    #[param(range(2..))]
    lower_only: usize,
    #[param(range(..))]
    unbounded: f64,
    #[param(range(0..4), max = 5)]
    explicit_override: usize,
    #[param(max = 5, range(0..4))]
    range_override: usize,
    #[param(range(0..4), range(..=6))]
    closed_override: usize,
    #[param(min = -2, max = 7, range(..))]
    preserved_endpoints: i32,
}

#[test]
fn derive_range_limits_preserve_exclusivity_and_endpoint_precedence() {
    let schema = RangeFixture::json_schema();
    let props = &schema["properties"];
    for (name, limit) in [
        ("half_integer", 4.0),
        ("half_float", 1.0),
        ("optional", 4.0),
        ("range_override", 4.0),
    ] {
        assert_eq!(
            props[name]["exclusiveMaximum"].as_f64(),
            Some(limit),
            "{name}"
        );
        assert!(props[name].get("maximum").is_none(), "{name}");
    }
    for (name, limit) in [
        ("closed", 4),
        ("explicit_override", 5),
        ("closed_override", 6),
        ("preserved_endpoints", 7),
    ] {
        assert_eq!(props[name]["maximum"], limit, "{name}");
        assert!(props[name].get("exclusiveMaximum").is_none(), "{name}");
    }
    assert_eq!(props["half_float"]["minimum"], -1.0);
    assert_eq!(props["closed_override"]["minimum"], 0);
    assert_eq!(props["preserved_endpoints"]["minimum"], -2);
    assert_eq!(
        props["optional"]["type"],
        serde_json::json!(["integer", "null"])
    );
    assert!(props["optional"]["default"].is_null());
    assert_eq!(
        props["optional"]["minimum"], 0,
        "an unsigned field is bounded below by its type"
    );
    assert_eq!(props["lower_only"]["minimum"], 2);
    for name in ["lower_only", "unbounded"] {
        assert!(props[name].get("maximum").is_none());
        assert!(props[name].get("exclusiveMaximum").is_none());
    }
    assert!(props["unbounded"].get("minimum").is_none());
}

/// Every emitted schema must be a strict draft-2020-12 object with non-empty properties, and every
/// property must carry a `type` and a `description`.
fn assert_valid_schema(s: &serde_json::Value, title: &str) {
    assert_eq!(
        s["$schema"], "https://json-schema.org/draft/2020-12/schema",
        "{title}: schema must declare draft 2020-12"
    );
    assert_eq!(
        s["type"], "object",
        "{title}: schema must describe an object"
    );
    assert_eq!(
        s["title"], title,
        "{title}: schema title must match its section"
    );
    assert_eq!(
        s["additionalProperties"], false,
        "{title}: schema must reject additional properties"
    );
    let props = s["properties"]
        .as_object()
        .unwrap_or_else(|| panic!("{title}: no properties object"));
    assert!(!props.is_empty(), "{title}: empty properties");
    for (name, prop) in props {
        assert!(prop.get("type").is_some(), "{title}.{name}: missing type");
        assert!(
            prop["description"].as_str().is_some(),
            "{title}.{name}: missing description"
        );
        // A UI step, when present, is the x-step hint — never JSON-Schema multipleOf (which would
        // reject valid non-multiple floats under pydantic validation).
        assert!(
            prop.get("multipleOf").is_none(),
            "{title}.{name}: leaked multipleOf"
        );
    }
}

#[test]
fn all_sections_emit_valid_schemas() {
    assert_valid_schema(&DqnSection::json_schema(), "DqnSection");
    assert_valid_schema(&PpoSection::json_schema(), "PpoSection");
    assert_valid_schema(&SacSection::json_schema(), "SacSection");
    assert_valid_schema(&SmoothingSection::json_schema(), "SmoothingSection");
    assert_valid_schema(
        &ReinforceContinuousSection::json_schema(),
        "ReinforceContinuousSection",
    );
    assert_valid_schema(&TdMpc2Section::json_schema(), "TdMpc2Section");
    assert_valid_schema(
        &TdMpc2ContinuousSection::json_schema(),
        "TdMpc2ContinuousSection",
    );
    assert_valid_schema(&DreamerSection::json_schema(), "DreamerSection");
    assert_valid_schema(&WorldModelSection::json_schema(), "WorldModelSection");
    assert_valid_schema(&RssmSection::json_schema(), "RssmSection");
    assert_valid_schema(&RunSection::json_schema(), "RunSection");
    assert_valid_schema(&TrainSection::json_schema(), "TrainSection");
}

#[test]
fn shared_schema_limits_explain_family_specific_runtime_bounds() {
    let run_steps = RunSection::json_schema()["properties"]["steps"].clone();
    assert_eq!(run_steps["maximum"].as_u64(), Some(2_000_000));
    let steps_description = run_steps["description"]
        .as_str()
        .expect("the value is a string");
    assert!(
        steps_description.contains("q_learning"),
        "{steps_description}"
    );
    assert!(
        steps_description.contains("1,000,000 runtime limit"),
        "{steps_description}"
    );

    let learning_rate = TrainSection::json_schema()["properties"]["learning_rate"].clone();
    assert_eq!(learning_rate["maximum"].as_f64(), Some(0.1));
    let rate_description = learning_rate["description"]
        .as_str()
        .expect("the value is a string");
    assert!(
        rate_description.contains("q_learning"),
        "{rate_description}"
    );
    assert!(
        rate_description.contains("0.01 runtime limit"),
        "{rate_description}"
    );
}

/// The schema minimum matches what validation accepts: a zero actor-critic budget is refused at
/// resolve time, so an editor or tuner offering it would only produce rejected configs.
#[test]
fn dreamer_actor_critic_budget_schema_starts_at_one() {
    let field = DreamerSection::json_schema()["properties"]["ac_steps_per_round"].clone();
    assert_eq!(field["minimum"].as_u64(), Some(1), "{field}");
    assert_eq!(field["maximum"].as_u64(), Some(500), "{field}");
}

/// The `(algo, env)` faces whose runtime validation the bound probe below runs, with the faces
/// that read each section. `[run]`, `[smoothing]` and `[train]` are read by every face.
#[cfg(feature = "gymnasium")]
#[must_use]
fn section_readers(section: &str) -> Vec<(&'static str, &'static str)> {
    const FACES: &[(&str, &str)] = &[
        ("reinforce", "cartpole"),
        ("reinforce", "pendulum"),
        ("ppo", "cartpole"),
        ("ppo", "pendulum"),
        ("sac", "cartpole"),
        ("sac", "pendulum"),
        ("dreamer", "cartpole"),
        ("dreamer", "pendulum"),
        ("tdmpc2", "cartpole"),
        ("tdmpc2", "pendulum"),
        ("dqn", "cartpole"),
        ("q_learning", "taxi"),
    ];
    FACES
        .iter()
        .copied()
        .filter(|&(algo, env)| {
            let continuous = env == "pendulum";
            match section {
                "dqn" | "ppo" | "sac" | "q_learning" => algo == section,
                "dreamer" | "world_model" => algo == "dreamer",
                "reinforce_continuous" => algo == "reinforce" && continuous,
                "tdmpc2" => algo == "tdmpc2" && !continuous,
                "tdmpc2_continuous" => algo == "tdmpc2" && continuous,
                _ => true,
            }
        })
        .collect()
}

/// A valid config for one face, on the CPU tier except for `dqn`, which runs only on the resident
/// tier.
#[cfg(feature = "gymnasium")]
#[must_use]
fn face_config(algo: &str, env: &str) -> oniro::RunConfig {
    let mut config = oniro::RunConfig::default();
    algo.clone_into(&mut config.train.algo);
    env.clone_into(&mut config.train.env);
    config.run.tier = if algo == "dqn" {
        oniro::Tier::Gpu
    } else {
        oniro::Tier::Cpu
    };
    if algo == "q_learning" {
        config.q_learning = Some(oniro::QLearningSection::default());
    }
    config
}

/// One published range endpoint: the field's dotted path, the endpoint, whether it is the minimum,
/// and the nearest value outside it.
#[cfg(feature = "gymnasium")]
struct Bound {
    path: String,
    at: serde_json::Value,
    is_minimum: bool,
    outside: serde_json::Value,
}

/// Collect every bounded numeric leaf of a section schema, descending into nested sections.
#[cfg(feature = "gymnasium")]
fn bounded_leaves(path: &str, schema: &serde_json::Value, out: &mut Vec<Bound>) {
    let properties = schema["properties"]
        .as_object()
        .unwrap_or_else(|| panic!("{path}: no properties"));
    for (name, property) in properties {
        let path = format!("{path}.{name}");
        if property.get("properties").is_some() {
            bounded_leaves(&path, property, out);
            continue;
        }
        assert!(
            property.get("exclusiveMaximum").is_none(),
            "{path}: extend the probe for exclusive bounds"
        );
        let types = match &property["type"] {
            serde_json::Value::Array(types) => types.clone(),
            single => vec![single.clone()],
        };
        let integer = types.iter().any(|kind| kind == "integer");
        for (key, is_minimum) in [("minimum", true), ("maximum", false)] {
            let Some(at) = property.get(key) else {
                continue;
            };
            let outside = if integer {
                let at = at
                    .as_i64()
                    .unwrap_or_else(|| panic!("{path}: integer {key}"));
                serde_json::json!(if is_minimum { at - 1 } else { at + 1 })
            } else {
                let at = at
                    .as_f64()
                    .unwrap_or_else(|| panic!("{path}: numeric {key}"));
                let step = at.abs().max(1.0e-6) * 1.0e-3;
                serde_json::json!(if is_minimum { at - step } else { at + step })
            };
            out.push(Bound {
                path: path.clone(),
                at: at.clone(),
                is_minimum,
                outside,
            });
        }
    }
}

/// `config` with the field at dotted `path` set to `value`, or `None` when the field's type cannot
/// hold it (such as a negative value for an unsigned field).
#[cfg(feature = "gymnasium")]
#[must_use]
fn with_value(
    config: &oniro::RunConfig,
    path: &str,
    value: serde_json::Value,
) -> Option<oniro::RunConfig> {
    let mut json = serde_json::to_value(config).expect("a run config serializes");
    let mut slot = &mut json;
    let mut segments = path.split('.').peekable();
    while let Some(segment) = segments.next() {
        let object = slot.as_object_mut().expect("config tables are objects");
        if segments.peek().is_none() {
            object.insert(segment.to_owned(), value);
            break;
        }
        slot = object
            .entry(segment)
            .or_insert_with(|| serde_json::json!({}));
    }
    serde_json::from_value(json).ok()
}

/// Every published range bound is a runtime bound, so editors, tuners and Python models cannot
/// offer values validation refuses, nor refuse values it accepts. Each endpoint passes the field's
/// own range check for at least one face that reads the section, and the nearest value outside it
/// is refused by every such face with an error naming the field. Shared fields publish the widest
/// family limit; their descriptions state the narrower ones.
#[cfg(feature = "gymnasium")]
#[test]
fn every_schema_range_bound_matches_runtime_validation() {
    let range_refusal = |path: &str, error: &oniro::OniroError| {
        matches!(error, oniro::OniroError::InvalidConfig(message)
            if message.contains(&format!("{path} must be in ["))
                || message.contains(&format!("{path} must be finite and in [")))
    };
    let mut probed = 0;
    for section in oniro::config_schemas() {
        let readers = section_readers(section.name);
        for (algo, env) in &readers {
            let resolved = face_config(algo, env).resolved_tier();
            if *algo != "dqn" || cfg!(feature = "wedge") {
                resolved.unwrap_or_else(|error| panic!("{algo} on {env} must resolve: {error}"));
            }
        }
        let mut leaves = Vec::new();
        bounded_leaves(section.name, &section.schema, &mut leaves);
        for Bound {
            path,
            at,
            is_minimum,
            outside,
        } in leaves
        {
            let side = if is_minimum { "minimum" } else { "maximum" };
            let accepted_somewhere = readers.iter().any(|(algo, env)| {
                let config = with_value(&face_config(algo, env), &path, at.clone())
                    .unwrap_or_else(|| panic!("{path} = {at} must deserialize"));
                config
                    .resolved_tier()
                    .map_or_else(|error| !range_refusal(&path, &error), |_| true)
            });
            assert!(
                accepted_somewhere,
                "{path} = {at}: the schema {side} fails runtime validation for every reader"
            );
            for (algo, env) in &readers {
                let Some(config) = with_value(&face_config(algo, env), &path, outside.clone())
                else {
                    continue;
                };
                let Err(error) = config.resolved_tier() else {
                    panic!(
                        "{path} = {outside} is past the schema {side}; {algo} on {env} accepts it"
                    );
                };
                let named = matches!(
                    &error,
                    oniro::OniroError::InvalidConfig(message) if message.contains(&path)
                );
                assert!(
                    named,
                    "{path} = {outside} on {algo}/{env} must be refused by name, got {error}"
                );
            }
            probed += 1;
        }
    }
    assert!(probed > 200, "only {probed} schema bounds were probed");
}

#[test]
fn ppo_section_scalar_shapes() {
    let s = PpoSection::json_schema();
    let props = &s["properties"];

    // Integer field: type + default (from Default) + range + UI step, all wired.
    assert_eq!(props["hidden"]["type"], "integer");
    assert_eq!(props["hidden"]["default"].as_u64(), Some(64));
    assert_eq!(props["hidden"]["minimum"].as_u64(), Some(8));
    assert_eq!(props["hidden"]["maximum"].as_u64(), Some(512));
    assert_eq!(props["hidden"]["x-step"].as_u64(), Some(8));

    // Float field: "number" + a CLEAN f32/f64 default (no 0.2000000003 widening) + float step.
    assert_eq!(props["clip"]["type"], "number");
    assert_eq!(props["clip"]["default"].as_f64(), Some(0.2));
    assert_eq!(props["learning_rate"]["type"], "number");
    assert_eq!(props["learning_rate"]["default"].as_f64(), Some(3e-4));
    assert_eq!(props["learning_rate"]["x-step"].as_f64(), Some(1e-5));
}

#[test]
fn sac_option_f32_is_nullable() {
    // SacSection::target_entropy is Option<f32> (None default) → nullable "number", default null,
    // with its #[param(range)] still emitted.
    let s = SacSection::json_schema();
    let target_entropy = &s["properties"]["target_entropy"];
    assert_eq!(
        target_entropy["type"],
        serde_json::json!(["number", "null"])
    );
    assert_eq!(target_entropy["default"], serde_json::Value::Null);
    assert_eq!(target_entropy["minimum"].as_f64(), Some(-20.0));
    assert_eq!(target_entropy["maximum"].as_f64(), Some(5.0));
}

#[test]
fn rust_enum_variants_are_published_as_schema_values() {
    let tier = &RunSection::json_schema()["properties"]["tier"];
    assert_eq!(tier["type"], "string");
    assert_eq!(tier["default"], "auto");
    assert_eq!(tier["enum"], serde_json::json!(["auto", "cpu", "gpu"]));
}

#[test]
fn world_model_nests_rssm() {
    // The nested sub-config is emitted as its own object schema (recursion).
    let s = WorldModelSection::json_schema();
    let rssm = &s["properties"]["rssm"];
    assert_eq!(rssm["type"], "object");
    assert_eq!(rssm["title"], "RssmSection");
    assert!(
        rssm["properties"]
            .as_object()
            .is_some_and(|p| !p.is_empty()),
        "nested rssm has no properties"
    );
}

#[test]
fn nested_sections_carry_the_parent_default_like_leaves() {
    // A nested section's `default` is an object of exactly its leaves' `default`s, `f32` leaves as
    // cleanly as at the leaf, and it serializes back to the parent default's value of the field.
    let s = WorldModelSection::json_schema();
    let rssm = &s["properties"]["rssm"];
    let default = rssm["default"].as_object().expect("nested rssm default");
    let leaves = rssm["properties"]
        .as_object()
        .expect("the value is an object");
    assert_eq!(
        default.keys().collect::<Vec<_>>(),
        leaves.keys().collect::<Vec<_>>()
    );
    for (name, leaf) in leaves {
        assert_eq!(default[name], leaf["default"], "{name}");
    }
    assert_eq!(default["reward_symlog_range"].as_f64(), Some(6.0));
    let section: RssmSection =
        serde_json::from_value(rssm["default"].clone()).expect("nested default deserializes");
    assert_eq!(section, WorldModelSection::default().rssm);
}

/// `config_schemas()` combines registry schemas and requires `gymnasium`. The per-section
/// `json_schema()` checks above run without features.
#[cfg(feature = "gymnasium")]
#[test]
fn config_schemas_expose_every_section_as_json() {
    // The `oniro::config_schemas()` surface (what oniro_py hands Python): one entry per config
    // [section], each a valid object schema, all serializing to one JSON blob.
    let schemas = oniro::config_schemas();
    let names: Vec<&str> = schemas.iter().map(|section| section.name).collect();
    // Registry-derived + sorted by section name (registry iteration order is unspecified), in
    // deterministic alphabetical order — every family owns a section.
    assert_eq!(
        names,
        [
            "dqn",
            "dreamer",
            "ppo",
            "q_learning",
            "reinforce_continuous",
            "run",
            "sac",
            "smoothing",
            "tdmpc2",
            "tdmpc2_continuous",
            "train",
            "world_model"
        ]
    );
    for section in &schemas {
        let (name, schema) = (section.name, &section.schema);
        assert_eq!(schema["type"], "object", "{name}: not an object schema");
        assert!(
            schema["properties"]
                .as_object()
                .is_some_and(|p| !p.is_empty()),
            "{name}: empty properties"
        );
    }
    let map: serde_json::Map<String, serde_json::Value> = schemas
        .into_iter()
        .map(|section| (section.name.to_string(), section.schema))
        .collect();
    let json = serde_json::to_string(&serde_json::Value::Object(map)).expect("schemas serialize");
    assert!(json.contains("\"ppo\"") && json.contains("\"x-step\""));
}

/// The registry view and trainers require the `gymnasium` feature.
#[cfg(feature = "gymnasium")]
#[test]
fn list_algos_serializes_with_spaces_and_tiers() {
    // The registry view is serde-serializable for oniro_py. Seven families, each carrying its
    // action `spaces` + compute `tiers`.
    let algos = oniro::list_algos();
    assert_eq!(algos.len(), 7, "expected the 7 families");
    let json = serde_json::to_string(&algos).expect("AlgoInfo serializes");
    assert!(json.contains("\"name\":\"sac\""), "sac family present");
    assert!(json.contains("\"spaces\""), "spaces field present");
    assert!(json.contains("\"tiers\""), "tiers field present");
}

/// The OTHER half of `additionalProperties: false`: the loader must be as strict as the schema it
/// publishes. `RunConfig::from_toml_str` is the single entry every front-end goes through. Every
/// section carries `serde(deny_unknown_fields)`, so a misspelled key errors instead of being
/// dropped — a silent drop would train at the default AND archive that default in the run's
/// `config.toml`, making the never-applied key look like the user misremembering.
#[test]
fn a_misspelled_config_key_is_rejected_rather_than_silently_dropped() {
    // The correctly-spelled key still parses and lands (strictness must not reject a valid config).
    let ok = oniro::RunConfig::from_toml_str("[ppo]\nhidden = 512\n").expect("a valid key parses");
    assert_eq!(ok.ppo.hidden, 512);

    for toml in [
        "[ppo]\nhiden = 512\n",           // typo INSIDE an algo section
        "[train]\ngama = 0.9\n",          // typo in [train]
        "[train]\nnormalize_ob = true\n", // typo in a [train] BOOL toggle (a dropped `true`
        // would look like the normalizer silently doing nothing)
        "[run]\nnum_env = 4\n",             // typo in [run]
        "[world_model.rssm]\nhiden = 64\n", // typo in a NESTED section
        "[tdmpc2_cotinuous]\nlatent = 8\n", // typo in the section NAME itself
    ] {
        let err = oniro::RunConfig::from_toml_str(toml)
            .expect_err(&format!("an unknown key must be rejected: {toml:?}"));
        assert!(
            matches!(err, oniro::OniroError::TomlDecode(_)),
            "expected a TOML decode error for {toml:?}, got: {err}"
        );
    }
}

/// The episodic replay FIFO cap is a `RunConfig` key on the three sections whose
/// CPU trainers keep an episodic replay. It parses and lands, `0` (evict every episode) is refused
/// by validation rather than at allocation, and an omitted cap is never archived, so every
/// existing `config.toml` and evaluation config hash stays byte-exact.
#[test]
fn replay_capacity_episodes_is_a_validated_config_key() {
    for (algo, env, section) in [
        ("tdmpc2", "cartpole", "tdmpc2"),
        ("tdmpc2", "pendulum", "tdmpc2_continuous"),
        ("dreamer", "cartpole", "dreamer"),
    ] {
        let toml = |cap: usize| {
            format!(
                "[train]\nalgo = \"{algo}\"\nenv = \"{env}\"\n[{section}]\n\
                 replay_capacity_episodes = {cap}\n"
            )
        };
        let config = oniro::RunConfig::from_toml_str(&toml(3))
            .unwrap_or_else(|err| panic!("{section}: a valid cap must parse: {err}"));
        let cap = match section {
            "tdmpc2" => config.tdmpc2.replay_capacity_episodes,
            "tdmpc2_continuous" => config.tdmpc2_continuous.replay_capacity_episodes,
            _ => config.dreamer.replay_capacity_episodes,
        };
        assert_eq!(cap, Some(3), "{section}: the cap must land");
        let archived = config.to_toml_string().expect("config serializes");
        assert!(
            archived.contains("replay_capacity_episodes = 3"),
            "{section}: a set cap must be archived: {archived}"
        );

        let err = oniro::RunConfig::from_toml_str(&toml(0))
            .expect_err(&format!("{section}: a zero cap must be refused"));
        assert!(
            matches!(&err, oniro::OniroError::InvalidConfig(m)
                if m.contains(&format!("{section}.replay_capacity_episodes"))),
            "{section}: expected an InvalidConfig naming the field, got: {err}"
        );
    }
    let archived = oniro::RunConfig::default()
        .to_toml_string()
        .expect("config serializes");
    assert!(
        !archived.contains("replay_capacity_episodes"),
        "an omitted cap must not be archived: {archived}"
    );
}

#[test]
fn bool_toggle_has_no_range() {
    // A bool toggle gets type/default/description but no numeric range (nothing to slide).
    let s = DreamerSection::json_schema();
    let b = &s["properties"]["adv_return_ema"];
    assert_eq!(b["type"], "boolean");
    assert!(b["default"].is_boolean());
    assert!(b.get("minimum").is_none());
    assert!(b.get("x-step").is_none());
}

/// Non-path field types fall back to the non-nullable `"string"` JSON Schema type.
#[test]
fn non_path_field_schema_type_is_non_nullable_string() {
    #[derive(Default, serde::Serialize, oniro_derive::ConfigSchema)]
    struct NonPathFixture {
        pair: [f32; 2],
    }

    let schema = NonPathFixture::json_schema();
    assert_eq!(
        schema["properties"]["pair"]["type"], "string",
        "non-path field type should emit a non-nullable string schema type"
    );
}

/// The `serde(default)` half of the config contract, pinned by source scan rather than by example.
///
/// `RunConfig`'s own `serde(default)` makes an OMITTED section default; it does nothing for a
/// section that is PRESENT but partial. Filling those fields is each `*Section`'s own
/// `#[serde(default, deny_unknown_fields)]`, and a partial section is the normal shape here — every
/// front-end writes only the keys it means to override.
///
/// It is also a CROSS-REPOSITORY invariant. The `atune` tuner reaches Oniro through
/// `atune_oniro`'s search-space overlay, whose keys are dotted `RunConfig` paths
/// (`"ppo.learning_rate" = "loguniform(1e-5, 1e-2)"`) and which works "on oniro configs unchanged"
/// *because* every level defaults. A new section added without the attribute would make its own
/// table mandatory the moment any one of its keys is tuned — every trial config would fail to parse
/// — while Oniro's tests passed because no local test wrote a partial section
/// for that family. This test checks the shared config boundary.
#[test]
fn every_config_section_defaults_its_omitted_fields() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    let mut stack = vec![src];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).expect("readable source directory") {
            let path = entry.expect("readable directory entry").path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|e| e == "rs") {
                files.push(path);
            }
        }
    }
    assert!(!files.is_empty(), "the source scan must find Rust sources");

    let mut found = Vec::new();
    for file in &files {
        let text = fs::read_to_string(file).expect("readable source file");
        let lines: Vec<&str> = text.lines().collect();
        for (index, line) in lines.iter().enumerate() {
            let trimmed = line.trim_start();
            let Some(rest) = trimmed.strip_prefix("pub struct ") else {
                continue;
            };
            let name: String = rest
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            if !name.ends_with("Section") {
                continue;
            }
            // Walk back over the struct's attribute/doc block.
            let attributes = lines[..index]
                .iter()
                .rev()
                .take_while(|l| {
                    let l = l.trim_start();
                    l.starts_with('#') || l.starts_with("///") || l.starts_with("//")
                })
                .fold(String::new(), |mut acc, l| {
                    acc.push_str(l);
                    acc.push('\n');
                    acc
                });
            assert!(
                attributes.contains("#[serde(default, deny_unknown_fields)]"),
                "{name} ({}) must carry #[serde(default, deny_unknown_fields)]: without \
                 `default` a PRESENT-but-partial `[{}]` table stops parsing, which breaks every \
                 front-end that writes only the keys it overrides — including atune's dotted-path \
                 search-space overlay",
                file.display(),
                name.trim_end_matches("Section").to_lowercase(),
            );
            found.push(name);
        }
    }

    // A completeness floor: the scan must actually reach the sections, not silently match nothing.
    found.sort();
    assert!(
        found.len() >= 11,
        "expected at least the eleven known config sections, scanned: {found:?}"
    );
    for expected in ["PpoSection", "RunSection", "SacSection", "TrainSection"] {
        assert!(
            found.iter().any(|f| f == expected),
            "the scan must reach {expected}; scanned: {found:?}"
        );
    }
}
