//! Search spaces: a TOML `[space]` overlay over Oniro's [`RunConfig`](oniro::RunConfig).
//!
//! The overlay names the dotted config keys to tune and gives each an atune
//! [string-DSL](atune::space::dsl) distribution:
//!
//! ```toml
//! [space]
//! "train.algo"        = "choice(ppo)"             # a fixed string override
//! "ppo.learning_rate" = "loguniform(1e-5, 1e-2)"
//! "ppo.clip"          = "uniform(0.1, 0.3)"
//! "ppo.epochs"        = "int(1, 20)"
//! ```
//!
//! A top-level table without a `[space]` header is accepted as the same mapping. A table is
//! unordered, so the schema orders parameters by sorted key, which keeps sampling deterministic.
//! Specs may carry the growth forms `open`, `open=up|down`, `limit=<range>` and
//! `around(center, times=<n>|plus=<n>)`; the returned [`SpacePolicy`] registers them with the
//! study. A fixed number or bool is a one-point DSL value (`"128"`); a fixed string is a
//! single-element `choice(...)`.
//!
//! The tuner links Oniro, so [`OverlaySpace::validate_against`] proves every key exists in
//! [`RunConfig`](oniro::RunConfig) and accepts a value of the declared kind *before* the
//! invocation creates anything on disk.

use crate::config;
use crate::config::BaseConfig;
use crate::error::{Result, TuneError};
use atune::space::{Distribution, ParamValue, SpacePolicy, SpaceSchema, dsl};
use std::collections::BTreeMap;

/// A parsed search-space overlay: the schema, its growth policy and the source text.
#[derive(Debug, Clone)]
pub struct OverlaySpace {
    schema: SpaceSchema,
    policy: SpacePolicy,
    keys: Vec<String>,
    source: String,
}

impl OverlaySpace {
    /// The lowered schema; each parameter name is a dotted config key.
    #[must_use]
    pub const fn schema(&self) -> &SpaceSchema {
        &self.schema
    }

    /// The growth policy the overlay declared; empty when every spec is closed.
    #[must_use]
    pub const fn policy(&self) -> &SpacePolicy {
        &self.policy
    }

    /// The dotted config keys, in sorted order (also the schema's parameter names).
    #[must_use]
    pub fn keys(&self) -> &[String] {
        &self.keys
    }

    /// The overlay text this space was parsed from, persisted with the invocation for resume.
    #[must_use]
    pub fn source(&self) -> &str {
        &self.source
    }

    /// The single-valued parameters (a one-element `choice(...)` or a one-point value), rendered
    /// as written: the fixed overrides every trial and the held-out baseline share.
    #[must_use]
    pub fn fixed_overrides(&self) -> BTreeMap<String, String> {
        (&self.schema)
            .into_iter()
            .filter(|spec| spec.distribution().is_single_valued())
            .filter_map(|spec| {
                representative(spec.distribution()).map(|value| (spec.name().to_owned(), value))
            })
            .collect()
    }

    /// The base config with only the fixed overrides applied, validated by Oniro.
    pub(crate) fn fixed_config(&self, base: &BaseConfig) -> Result<oniro::RunConfig> {
        base.validated(&self.fixed_overrides())
    }

    /// Proves that every key names a [`RunConfig`](oniro::RunConfig) field that accepts a value of
    /// its distribution's kind.
    ///
    /// Each parameter is applied alone to `base` at a representative point of its support (the
    /// lower bound, the first choice, `false`) and the result is deserialized with Oniro's strict
    /// serde surface (`deny_unknown_fields`). Oniro's semantic validation (ranges, family
    /// compatibility) is deliberately *not* applied here: a sampled point outside it fails only
    /// that trial, while a misspelled key would fail every trial.
    ///
    /// # Errors
    ///
    /// Returns [`TuneError::Space`] naming the first key whose probe value cannot be overlaid on
    /// `base` or is not accepted by Oniro's config surface.
    pub fn validate_against(&self, base: &BaseConfig) -> Result<()> {
        for spec in &self.schema {
            for rendered in probes(spec.distribution()) {
                Self::validate_point(base, spec.name(), rendered)?;
            }
        }
        Ok(())
    }

    fn validate_point(base: &BaseConfig, name: &str, rendered: String) -> Result<()> {
        let overlay = BTreeMap::from([(name.to_owned(), rendered)]);
        let text = base
            .overlaid(&overlay)
            .and_then(|table| config::render(&table))
            .map_err(|error| TuneError::Space(format!("`{name}`: {error}")))?;
        toml::from_str::<oniro::RunConfig>(&text).map_err(|error| {
            TuneError::Space(format!(
                "`{name}` is not an accepted Oniro config key for this value kind: {}",
                error.message()
            ))
        })?;
        Ok(())
    }
}

/// The points a key is validated at: the representative value and, for a continuous float range,
/// an interior non-integral point, so a float distribution declared on an integer key is refused
/// up front even when its bounds render as whole numbers.
#[must_use]
fn probes(distribution: &Distribution) -> Vec<String> {
    let mut points: Vec<String> = representative(distribution).into_iter().collect();
    if let Distribution::Float {
        low,
        high,
        step: None,
        ..
    } = distribution
    {
        // A golden-section point that lands on a whole number falls back to the next float above
        // the lower bound, or above -2^52 (below which every float is whole): that float is
        // fractional and inside the bounds whenever they hold any fractional value.
        let interior = low + (high - low) * 0.381_966;
        let point = if interior.fract() == 0.0 {
            low.max(-(2f64.powi(52))).next_up()
        } else {
            interior
        };
        if point.fract() != 0.0
            && point <= *high
            && let Ok(rendered) = render_param("", distribution, ParamValue::F64(point))
        {
            points.push(rendered);
        }
    }
    points
}

/// A representative rendered value for key validation; `None` for an empty categorical or a
/// distribution kind this tuner cannot render.
#[must_use]
fn representative(distribution: &Distribution) -> Option<String> {
    let value = match distribution {
        Distribution::Float { low, .. } => ParamValue::F64(*low),
        Distribution::Int { low, .. } => ParamValue::I64(*low),
        Distribution::Bool => ParamValue::Bool(false),
        Distribution::Cat { .. } => ParamValue::Cat(0),
        #[expect(unreachable_patterns, reason = "upstream enums may gain variants")]
        _ => return None,
    };
    render_param("", distribution, value).ok()
}

/// The `[run]` keys the tuner writes for every run (seed per replicate, location and name per
/// operation, and a resumed chain's schedule span); a space that set them would add a dimension
/// with no effect.
pub const TUNER_OWNED_KEYS: [&str; 6] = [
    "run.seed",
    "run.root",
    "run.timestamp",
    "run.slug",
    "run.schedule_steps",
    "run.schedule_offset",
];

/// Parses a TOML overlay into an [`OverlaySpace`].
///
/// # Errors
///
/// [`TuneError::Space`] if the text is not TOML, `space` is not a table, the table is empty, a
/// value is not a string, a spec does not parse, a key is empty or duplicated, or a key is one the
/// tuner owns ([`TUNER_OWNED_KEYS`]);
/// [`TuneError::ResourceCap`] if the text exceeds [`MAX_CONFIG_BYTES`](crate::config::MAX_CONFIG_BYTES).
pub fn parse_overlay(overlay_toml: &str) -> Result<OverlaySpace> {
    config::check_size("the space overlay", overlay_toml.len())?;
    let doc: toml::Table = toml::from_str(overlay_toml)
        .map_err(|error| TuneError::Space(format!("not valid TOML: {}", error.message())))?;
    let table = match doc.get("space") {
        Some(toml::Value::Table(table)) => table,
        Some(_) => {
            return Err(TuneError::Space(
                "the `space` key must be a table of dotted-key = \"spec\" entries".to_owned(),
            ));
        }
        None => &doc,
    };
    if table.is_empty() {
        return Err(TuneError::Space(
            "the overlay declares no parameters: add at least one `\"section.key\" = \"spec\"` \
             entry (optionally under a `[space]` table)"
                .to_owned(),
        ));
    }
    let mut entries = Vec::with_capacity(table.len());
    for (key, value) in table {
        let toml::Value::String(spec) = value else {
            return Err(TuneError::Space(format!(
                "the spec for `{key}` must be a string such as \"loguniform(1e-5, 1e-2)\", got \
                 {value}"
            )));
        };
        if key.split('.').any(str::is_empty) {
            return Err(TuneError::Space(format!(
                "`{key}` is not a dotted config key (it has an empty segment)"
            )));
        }
        if TUNER_OWNED_KEYS.contains(&key.as_str()) {
            return Err(TuneError::Space(format!(
                "`{key}` is set by the tuner for every run (seeds come from the seed protocol, \
                 run names from the invocation, schedule spans from the trial shape): remove it \
                 from the space"
            )));
        }
        entries.push((key.as_str(), spec.as_str()));
    }
    let dsl::GrowingSchema { schema, policy, .. } = dsl::parse_schema_growing(
        entries
            .into_iter()
            .map(|(key, spec)| (key.to_owned(), spec)),
    )
    .map_err(|error| TuneError::Space(error.to_string()))?;
    let keys = schema.names().map(str::to_owned).collect();
    Ok(OverlaySpace {
        schema,
        policy,
        keys,
        source: overlay_toml.to_owned(),
    })
}

/// Renders one sampled value as the string written at its dotted key.
///
/// Floats use Rust's shortest round-trip form, integers and bools their literal form, and a
/// categorical its label. The materializer then coerces the string to the base config's type.
///
/// # Errors
///
/// [`TuneError::Config`] if a categorical index has no label, a categorical value meets a
/// non-categorical distribution, or the value is of a kind this tuner cannot render.
pub fn render_param(name: &str, distribution: &Distribution, value: ParamValue) -> Result<String> {
    match value {
        ParamValue::F64(value) => Ok(format!("{value}")),
        ParamValue::I64(value) => Ok(value.to_string()),
        ParamValue::Bool(value) => Ok(value.to_string()),
        ParamValue::Cat(index) => match distribution {
            Distribution::Cat { choices } => {
                choices.label(index).map(str::to_owned).ok_or_else(|| {
                    TuneError::Config(format!(
                        "`{name}`: categorical index {index} has no label in {distribution:?}"
                    ))
                })
            }
            other => Err(TuneError::Config(format!(
                "`{name}`: a categorical value was sampled for a {other:?} distribution"
            ))),
        },
        #[expect(
            unreachable_patterns,
            reason = "new variants may appear; reject value kinds this tuner cannot write"
        )]
        other => Err(TuneError::Config(format!(
            "`{name}`: cannot render the sampled value {other:?}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::{parse_overlay, render_param};
    use crate::config::BaseConfig;
    use atune::space::{ParamValue, dsl};

    #[test]
    fn a_space_table_lowers_to_a_schema_in_sorted_key_order() {
        let space = parse_overlay(
            r#"
            [space]
            "ppo.learning_rate" = "loguniform(1e-5, 1e-2)"
            "ppo.clip"          = "uniform(0.05, 0.3)"
            "ppo.epochs"        = "int(1, 20)"
        "#,
        )
        .expect("parse_overlay succeeds");
        assert_eq!(
            space.keys(),
            ["ppo.clip", "ppo.epochs", "ppo.learning_rate"]
        );
        assert!(space.schema().contains("ppo.learning_rate"));
    }

    #[test]
    fn a_bare_table_and_fixed_choices_parse() {
        let space = parse_overlay(r#""train.learning_rate" = "loguniform(1e-5, 1e-2)""#)
            .expect("parse_overlay succeeds");
        assert_eq!(space.keys(), ["train.learning_rate"]);
        assert_eq!(
            parse_overlay(r#""train.algo" = "choice(ppo)""#)
                .expect("parse_overlay succeeds")
                .keys(),
            ["train.algo"]
        );
        parse_overlay(r#""train.algo" = "ppo""#).expect_err("parse_overlay is refused");
    }

    #[test]
    fn malformed_overlays_are_rejected_naming_the_key() {
        let error = parse_overlay("[space]\n\"ppo.clip\" = \"loguniform(-1, 1)\"")
            .expect_err("parse_overlay is refused")
            .to_string();
        assert!(error.contains("ppo.clip"), "{error}");
        parse_overlay("[space]\n\"a.b\" = 3").expect_err("parse_overlay is refused");
        parse_overlay("[space]").expect_err("parse_overlay is refused");
        parse_overlay("not = = toml").expect_err("parse_overlay is refused");
        parse_overlay("space = 3").expect_err("parse_overlay is refused");
        parse_overlay("\"ppo..clip\" = \"uniform(0, 1)\"").expect_err("parse_overlay is refused");
        for key in super::TUNER_OWNED_KEYS {
            let error = parse_overlay(&format!("\"{key}\" = \"choice(1)\""))
                .expect_err("parse_overlay is refused")
                .to_string();
            assert!(error.contains(key), "{error}");
        }
        let error = parse_overlay("\"ppo.lr\" = \"loguniform(1e-5, 1e-2, open=sideways)\"")
            .expect_err("parse_overlay is refused")
            .to_string();
        assert!(error.contains("ppo.lr"), "{error}");
    }

    #[test]
    fn growth_forms_ride_the_policy() {
        let space = parse_overlay(
            r#"
            [space]
            "ppo.learning_rate" = "loguniform(1e-5, 1e-2, open=up, limit=..=1.0)"
            "train.hidden"      = "int(64, 256, open=up, limit=..=512)"
            "train.gamma"       = "around(0.99, plus=0.009)"
        "#,
        )
        .expect("parse_overlay succeeds");
        assert_eq!(space.keys().len(), 3);
        assert!(!space.policy().is_empty());
    }

    #[test]
    fn keys_are_validated_against_the_real_run_config_before_any_trial() {
        let base = BaseConfig::default_config().expect("BaseConfig::default_config succeeds");
        let good = parse_overlay(
            r#"
            [space]
            "train.algo"        = "choice(ppo)"
            "ppo.learning_rate" = "loguniform(1e-5, 1e-2)"
            "ppo.epochs"        = "int(1, 20)"
            "train.hidden"      = "choice(64, 128)"
            "train.pixel"       = "int(16, 32)"
            "train.normalize_obs" = "choice(true, false)"
        "#,
        )
        .expect("parse_overlay succeeds");
        good.validate_against(&base)
            .expect("validate_against succeeds");

        let typo = parse_overlay(r#""ppo.learnin_rate" = "loguniform(1e-5, 1e-2)""#)
            .expect("parse_overlay succeeds");
        let error = typo
            .validate_against(&base)
            .expect_err("validate_against is refused")
            .to_string();
        assert!(error.contains("ppo.learnin_rate"), "{error}");

        let section =
            parse_overlay(r#""nope.x" = "uniform(0, 1)""#).expect("parse_overlay succeeds");
        assert!(section.validate_against(&base).is_err());

        let kind =
            parse_overlay(r#""ppo.epochs" = "uniform(0.5, 1.5)""#).expect("parse_overlay succeeds");
        let error = kind
            .validate_against(&base)
            .expect_err("validate_against is refused")
            .to_string();
        assert!(error.contains("ppo.epochs"), "{error}");
        // Bounds whose golden-section point is whole still meet a fractional probe, whether the
        // range is wide (1 + 500000 * 0.381966 = 190984) or narrower than any half unit.
        for range in ["uniform(1, 500001)", "uniform(1, 1.0000000000000002)"] {
            let whole = parse_overlay(&format!(r#""ppo.epochs" = "{range}""#))
                .expect("parse_overlay succeeds");
            let error = whole
                .validate_against(&base)
                .expect_err("validate_against is refused")
                .to_string();
            assert!(error.contains("ppo.epochs"), "{range}: {error}");
        }
        // The same probes leave a float key's whole-number bounds accepted.
        parse_overlay(r#""ppo.clip" = "uniform(1, 500001)""#)
            .expect("parse_overlay succeeds")
            .validate_against(&base)
            .expect("validate_against succeeds");
    }

    #[test]
    fn rendering_uses_labels_and_round_trip_numbers() {
        let cat = dsl::parse("choice(64, 128)").expect("the text parses");
        assert_eq!(
            render_param("h", &cat, ParamValue::Cat(1)).expect("render_param succeeds"),
            "128"
        );
        render_param("h", &cat, ParamValue::Cat(9)).expect_err("render_param is refused");
        let float = dsl::parse("uniform(0, 1)").expect("the text parses");
        render_param("x", &float, ParamValue::Cat(0)).expect_err("render_param is refused");
        assert_eq!(
            render_param("x", &float, ParamValue::F64(0.25)).expect("render_param succeeds"),
            "0.25"
        );
        assert_eq!(
            render_param("x", &float, ParamValue::I64(-3)).expect("render_param succeeds"),
            "-3"
        );
        assert_eq!(
            render_param("x", &float, ParamValue::Bool(true)).expect("render_param succeeds"),
            "true"
        );
    }
}
