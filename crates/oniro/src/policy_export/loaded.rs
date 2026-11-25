use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::run_metadata;
use crate::{OniroError, Result, RunConfig};

/// An owned tensor to encode into a policy export.
#[derive(Debug)]
struct ExportTensor {
    /// Tensor dimensions in weight-layout order.
    shape: Vec<usize>,
    /// Raw little-endian F32 payload.
    bytes: Vec<u8>,
}

/// A validated policy tensor borrowing its payload from the weights file.
struct PolicyTensorRef<'a> {
    /// Tensor dimensions in weight-layout order.
    shape: Vec<usize>,
    /// Raw little-endian F32 payload.
    data: &'a [u8],
}

#[derive(Clone, Debug)]
struct PolicyLayers {
    fc1_weight: Vec<f32>,
    fc1_bias: Vec<f32>,
    fc2_weight: Vec<f32>,
    fc2_bias: Vec<f32>,
}

static EXPORT_TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);
const EXPORT_TEMP_ATTEMPTS: usize = 32;

std::thread_local! {
    static POLICY_TENSOR_PARSE_COUNT: Cell<usize> = const { Cell::new(0) };
}

/// Cost of one actor inference, excluding observation normalization.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub struct PolicyCost {
    /// Number of weights and biases.
    pub parameters: usize,
    /// Number of multiply-add operations.
    pub multiply_adds: usize,
    /// Raw F32 tensor payload size.
    pub bytes: usize,
}

/// Export settings. `name` defaults to the source run directory name.
#[derive(Clone, Debug, Default)]
pub struct ExportOptions {
    /// Artifact filename stem. Must be a single safe filename component.
    pub name: Option<String>,
    /// Optional truthful provenance note included in the manifest.
    pub note: Option<String>,
    /// Return measured during held-out evaluation. Required for Taxi Q-learning exports.
    pub held_out_return: Option<f64>,
    /// One or more seeds used for held-out evaluation. Required for Taxi Q-learning exports.
    pub eval_seeds: Option<Vec<u64>>,
    /// Caller-supplied solve threshold, overriding the environment's registered threshold; an
    /// export from an environment without one, Taxi included, requires it.
    pub solve_bar: Option<f64>,
    /// Full Oniro commit used to produce the policy, validated when supplied. The manifest always
    /// records the exporting Oniro version.
    pub oniro_commit: Option<String>,
    /// Full Gymnasium-RS commit used to produce the policy, validated when supplied.
    pub gymnasium_commit: Option<String>,
    /// SHA-256 of the held-out evaluation report, validated when supplied.
    pub report_sha256: Option<String>,
}

/// Files and computed actor cost written by [`export_policy`].
#[derive(Clone, Debug)]
pub struct ExportedPolicy {
    manifest_path: PathBuf,
    weights_path: PathBuf,
    cost: PolicyCost,
}

/// Loaded actor-only policy for deterministic CPU inference and learner warm starts.
///
/// The `oniro.policy/0-draft` format is experimental. Use [`LoadedPolicy::from_bytes`] to validate
/// both byte strings before acting or passing actor weights to a compatible learner.
#[derive(Clone, Debug)]
pub struct LoadedPolicy {
    env_id: String,
    env_options: BTreeMap<String, String>,
    family: String,
    input: usize,
    hidden: usize,
    output: usize,
    continuous: bool,
    preprocessing: Option<PolicyPreprocessing>,
    hidden_activation: PolicyActivation,
    /// Validated actor tensors in the manifest's `in_out` layout.
    layers: PolicyLayers,
    /// Tensor names mapped to the learner module's namespace.
    learner_weights: Vec<u8>,
    obs_mean: Vec<f32>,
    obs_std: Vec<f32>,
    obs_clip: Option<f32>,
    action_low: Vec<f32>,
    action_high: Vec<f32>,
    provenance: PolicyProvenance,
}

/// Optional provenance carried by an exported policy.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PolicyProvenance {
    /// Oniro package version that wrote the manifest, when recorded.
    pub oniro_version: Option<String>,
    /// Full Oniro commit recorded for the policy, when supplied by its exporter.
    pub oniro_commit: Option<String>,
    /// Full Gymnasium-RS commit recorded for the policy, when supplied by its exporter.
    pub gymnasium_commit: Option<String>,
    /// SHA-256 digest of the held-out evaluation report, when recorded.
    pub report_sha256: Option<String>,
}

/// Input preprocessing required before an exported actor can consume an observation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PolicyPreprocessing {
    /// Apply `gymnasium.flappy_pixels_v1` to each 256-value Flappy frame, then pass its six
    /// features to [`LoadedPolicy::act`].
    FlappyPixelsV1,
    /// Encode each four-value Taxi state with `gymnasium.taxi_one_hot_v1`, then pass 500 values.
    TaxiOneHotV1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PolicyActivation {
    None,
    Relu,
}

/// Compatibility details required to warm-start a CPU actor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct PolicyShape {
    /// Number of model-ready observation values consumed by the actor.
    pub input: usize,
    /// Number of units in the actor's hidden layer.
    pub hidden: usize,
    /// Number of actor outputs (action count for discrete actors; twice the action width for continuous actors).
    pub output: usize,
}

impl LoadedPolicy {
    fn validate_config_options(&self, config: &RunConfig) -> Result<()> {
        if self.env_options != policy_env_route(&config.train.env)?.options() {
            return Err(OniroError::ArtifactCompatibility(
                "policy environment options do not match the configured environment".into(),
            ));
        }
        Ok(())
    }

    /// Validate an exported draft policy and prepare its actor for inference.
    ///
    /// # Errors
    ///
    /// Returns an error if the manifest or weights fail validation: an unknown schema, a noncanonical environment/family pair, modified weights, an unsupported layer
    /// layout, or malformed or shape-incompatible safetensors.
    pub fn from_bytes(manifest_bytes: &[u8], weights: &[u8]) -> Result<Self> {
        validate_policy_bytes(manifest_bytes, weights)
    }

    /// Canonical environment ID associated with this policy.
    #[must_use]
    pub fn env_id(&self) -> &str {
        &self.env_id
    }
    /// Complete environment row options of the policy's route.
    #[must_use]
    pub const fn env_options(&self) -> &BTreeMap<String, String> {
        &self.env_options
    }
    /// Algorithm family that produced the policy, such as `reinforce` or `sac`.
    #[must_use]
    pub fn family(&self) -> &str {
        &self.family
    }
    /// Width of the model-ready values consumed by [`LoadedPolicy::act`]. Apply
    /// [`LoadedPolicy::preprocessing`] first when this differs from [`LoadedPolicy::raw_input_width`].
    #[must_use]
    pub const fn input_width(&self) -> usize {
        self.input
    }
    /// Raw observation width before the declared preprocessing, when the policy uses an adapter.
    #[must_use]
    pub const fn raw_input_width(&self) -> Option<usize> {
        match self.preprocessing {
            Some(PolicyPreprocessing::FlappyPixelsV1) => Some(256),
            Some(PolicyPreprocessing::TaxiOneHotV1) => Some(4),
            None => None,
        }
    }
    /// Preprocessing required before calling [`LoadedPolicy::act`].
    #[must_use]
    pub const fn preprocessing(&self) -> Option<PolicyPreprocessing> {
        self.preprocessing
    }
    /// Width of the actor's hidden layer.
    #[must_use]
    pub const fn hidden_width(&self) -> usize {
        self.hidden
    }
    /// Width of the actor output layer.
    #[must_use]
    pub const fn output_width(&self) -> usize {
        self.output
    }
    /// Optional build and evaluation provenance stored in the manifest.
    #[must_use]
    pub const fn provenance(&self) -> &PolicyProvenance {
        &self.provenance
    }

    #[must_use]
    pub(crate) fn has_identity_observation_normalization(&self) -> bool {
        self.obs_clip.is_none()
            && self.obs_mean.iter().all(|value| *value == 0.0)
            && self.obs_std.iter().all(|value| *value == 1.0)
    }

    /// Return the actor weights after checking family, environment and all layer dimensions.
    /// The returned bytes use the selected family's learner module names and are suitable for
    /// `toolkit::load_module_from_bytes` on a matching actor.
    ///
    /// # Errors
    ///
    /// Returns an error if the policy uses Taxi one-hot preprocessing, if its preprocessing does
    /// not fit `env_id` and the input width, or if its family, environment or layer shape differs
    /// from the requested one.
    pub fn warm_start_weights(
        &self,
        family: &str,
        env_id: &str,
        shape: PolicyShape,
    ) -> Result<&[u8]> {
        if self.preprocessing == Some(PolicyPreprocessing::TaxiOneHotV1) {
            return Err(OniroError::ArtifactCompatibility(
                "Taxi q_learning policies cannot warm-start the current learner modules".into(),
            ));
        }
        self.validate_preprocessing_target(env_id, shape.input)?;
        for (field, expected, actual) in [
            ("family", self.family.as_str(), family),
            ("env_id", self.env_id.as_str(), env_id),
        ] {
            if expected != actual {
                return Err(OniroError::ArtifactCompatibility(format!(
                    "policy warm-start {field} mismatch: expected {expected:?}, got {actual:?}"
                )));
            }
        }
        let actual = PolicyShape {
            input: self.input,
            hidden: self.hidden,
            output: self.output,
        };
        if shape != actual {
            return Err(OniroError::ArtifactCompatibility(format!(
                "policy warm-start shape mismatch: expected {actual:?}, got {shape:?}"
            )));
        }
        Ok(&self.learner_weights)
    }

    /// Check this actor against the configured CPU learner before applying its weights.
    ///
    /// # Errors
    ///
    /// Returns an error if the configured environment has no policy ID, if the configured run has
    /// no exportable vector MLP actor, or if the policy does not match it (see
    /// [`Self::warm_start_weights`]).
    pub fn warm_start_for_config(&self, config: &RunConfig) -> Result<&[u8]> {
        self.validate_config_options(config)?;
        let env_id = canonical_policy_env_id(&config.train.env)?;
        let shape = dimensions(config)?;
        self.validate_preprocessing_target(env_id, shape.input)?;
        self.warm_start_weights(&config.train.algo, env_id, shape)
    }

    /// Check this actor against the configured cell before watching it. Watching runs the artifact's
    /// own MLP, so only family, environment and input/output widths must match; the configured
    /// learner's hidden width is irrelevant.
    ///
    /// # Errors
    ///
    /// Returns an error if the policy uses Taxi one-hot preprocessing, if the configured
    /// environment has no policy ID or the configured run has no exportable vector MLP actor, or
    /// if the policy's preprocessing, family, environment or input/output widths do not match.
    pub fn watch_for_config(&self, config: &RunConfig) -> Result<()> {
        if self.preprocessing == Some(PolicyPreprocessing::TaxiOneHotV1) {
            return Err(OniroError::ArtifactCompatibility(
                "Taxi one-hot policies are not supported by the current watch adapter".into(),
            ));
        }
        self.validate_config_options(config)?;
        let env_id = canonical_policy_env_id(&config.train.env)?;
        let PolicyShape { input, output, .. } = dimensions(config)?;
        self.validate_preprocessing_target(env_id, input)?;
        for (field, expected, actual) in [
            ("family", self.family.as_str(), config.train.algo.as_str()),
            ("env_id", self.env_id.as_str(), env_id),
        ] {
            if expected != actual {
                return Err(OniroError::ArtifactCompatibility(format!(
                    "policy watch {field} mismatch: expected {expected:?}, got {actual:?}"
                )));
            }
        }
        if (self.input, self.output) != (input, output) {
            return Err(OniroError::ArtifactCompatibility(format!(
                "policy watch shape mismatch: expected input {} and output {}, got {input} and {output}",
                self.input, self.output
            )));
        }
        Ok(())
    }

    fn validate_preprocessing_target(&self, env_id: &str, model_input: usize) -> Result<()> {
        match self.preprocessing {
            None => Ok(()),
            Some(PolicyPreprocessing::FlappyPixelsV1)
                if env_id == "rs/classic_control/flappy" && model_input == 6 =>
            {
                Ok(())
            }
            Some(PolicyPreprocessing::FlappyPixelsV1) => Err(OniroError::ArtifactCompatibility(
                "Flappy pixel preprocessing requires the Flappy environment with 6 model features"
                    .into(),
            )),
            Some(PolicyPreprocessing::TaxiOneHotV1)
                if env_id == "rs/toy_text/taxi" && model_input == 500 =>
            {
                Ok(())
            }
            Some(PolicyPreprocessing::TaxiOneHotV1) => Err(OniroError::ArtifactCompatibility(
                "Taxi one-hot preprocessing requires Taxi with 500 model features".into(),
            )),
        }
    }

    /// Run deterministic greedy actor inference on model-ready values. Apply the declared
    /// preprocessing before this call; raw Flappy pixels and Taxi state vectors are not accepted.
    /// Discrete actions return one action index; continuous actions return the tanh-transformed
    /// actor mean rescaled to the environment's action bounds.
    ///
    /// # Errors
    ///
    /// Returns an error if the observation width differs from the policy input, if it holds a
    /// non-finite value or (for Taxi) is not a one-hot state, if an actor tensor is malformed or
    /// missing, or if inference produces a non-finite value.
    pub fn act(&self, observation: &[f32]) -> Result<Vec<f32>> {
        if observation.len() != self.input {
            return Err(OniroError::ArtifactCompatibility(format!(
                "policy observation width mismatch: expected {}, got {}",
                self.input,
                observation.len()
            )));
        }
        if observation.iter().any(|x| !x.is_finite()) {
            return Err(OniroError::ArtifactCompatibility(
                "policy observation contains a non-finite value".into(),
            ));
        }
        if self.preprocessing == Some(PolicyPreprocessing::TaxiOneHotV1)
            && (observation.iter().filter(|&&value| value == 1.0).count() != 1
                || observation
                    .iter()
                    .any(|&value| value != 0.0 && value != 1.0))
        {
            return Err(OniroError::ArtifactCompatibility(
                "Taxi model input must be a 500-value one-hot state".into(),
            ));
        }
        let input = observation
            .iter()
            .enumerate()
            .map(|(i, x)| {
                let normalized = (*x - self.obs_mean[i]) / self.obs_std[i];
                self.obs_clip
                    .map_or(normalized, |clip| normalized.clamp(-clip, clip))
            })
            .collect::<Vec<_>>();
        let layers = &self.layers;
        let hidden = (0..self.hidden)
            .map(|h| {
                let sum = input
                    .iter()
                    .enumerate()
                    .fold(layers.fc1_bias[h], |sum, (i, value)| {
                        sum + value * layers.fc1_weight[i * self.hidden + h]
                    });
                match self.hidden_activation {
                    PolicyActivation::None => sum,
                    PolicyActivation::Relu => sum.max(0.0),
                }
            })
            .collect::<Vec<_>>();
        let mut logits = (0..self.output)
            .map(|o| {
                hidden
                    .iter()
                    .enumerate()
                    .fold(layers.fc2_bias[o], |sum, (h, value)| {
                        sum + value * layers.fc2_weight[h * self.output + o]
                    })
            })
            .collect::<Vec<_>>();
        if logits.iter().any(|x| !x.is_finite()) {
            return Err(OniroError::ArtifactCompatibility(
                "policy inference produced a non-finite value".into(),
            ));
        }
        if self.continuous {
            let action_width = self.output / 2;
            logits.truncate(action_width);
            for (i, x) in logits.iter_mut().enumerate() {
                let half = 0.5 * (self.action_high[i] - self.action_low[i]);
                let mid = 0.5 * (self.action_high[i] + self.action_low[i]);
                *x = mid + half * x.tanh();
            }
            Ok(logits)
        } else {
            let index = if self.family == "sac" {
                // Match categorical SAC's strict first-maximum rule, including signed-zero ties.
                logits
                    .iter()
                    .enumerate()
                    .skip(1)
                    .fold(
                        0,
                        |best, (index, value)| {
                            if *value > logits[best] { index } else { best }
                        },
                    )
            } else {
                logits
                    .iter()
                    .enumerate()
                    .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
                    .map_or(0, |(i, _)| i)
            };
            Ok(vec![index as f32])
        }
    }
}

fn loaded_policy_route(env_id: &str, options: Option<&Value>) -> Result<&'static PolicyEnvRoute> {
    let options: Option<BTreeMap<String, String>> = options
        .map(|value| serde_json::from_value(value.clone()))
        .transpose()
        .map_err(|_| {
            OniroError::ArtifactCompatibility("policy env_options must be a string map".into())
        })?;
    let mut routes = POLICY_ENV_ROUTES.iter().filter(|route| route.id == env_id);
    let route = match &options {
        Some(options) => routes.find(|route| route.options() == *options),
        // Without recorded options, the identity alone must name one route.
        None => routes.next().filter(|_| routes.next().is_none()),
    };
    route.ok_or_else(|| {
        OniroError::ArtifactCompatibility("unsupported policy environment identity".into())
    })
}

/// Validate an exported draft policy before loading its actor weights.
///
/// Refuses unknown schemas, noncanonical environment/family pairs, modified weights, unsupported
/// layer layouts, and malformed or shape-incompatible safetensors. No filesystem access occurs.
#[expect(
    clippy::too_many_lines,
    reason = "validates policy schema preprocessing tensors and provenance"
)]
fn validate_policy_bytes(manifest_bytes: &[u8], weights: &[u8]) -> Result<LoadedPolicy> {
    let manifest: Value = serde_json::from_slice(manifest_bytes)?;
    let object = manifest.as_object().ok_or_else(|| {
        OniroError::ArtifactCompatibility("policy manifest must be a JSON object".into())
    })?;
    let schema = object
        .get("schema")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            OniroError::ArtifactCompatibility("policy manifest schema is missing".into())
        })?;
    if !matches!(
        schema,
        "oniro.policy/0-draft" | "oniro.policy/1-draft" | "oniro.policy/2-draft"
    ) {
        return Err(OniroError::ArtifactCompatibility(
            "unsupported policy manifest schema".into(),
        ));
    }
    if object.get("weight_layout").and_then(Value::as_str) != Some("in_out") {
        return Err(OniroError::ArtifactCompatibility(
            "unsupported policy weight layout".into(),
        ));
    }
    let weights_name = object
        .get("weights")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            OniroError::ArtifactCompatibility("policy weights filename is missing".into())
        })?;
    if weights_name.is_empty()
        || weights_name == "."
        || weights_name == ".."
        || weights_name.contains('/')
        || weights_name.contains('\\')
        || !weights_name.ends_with(".safetensors")
    {
        return Err(OniroError::ArtifactCompatibility(
            "policy weights must name one .safetensors file".into(),
        ));
    }
    let env_id = object
        .get("env_id")
        .and_then(Value::as_str)
        .ok_or_else(|| OniroError::ArtifactCompatibility("policy env_id is missing".into()))?;
    let family = object
        .get("family")
        .and_then(Value::as_str)
        .ok_or_else(|| OniroError::ArtifactCompatibility("policy family is missing".into()))?;
    let route = loaded_policy_route(env_id, object.get("env_options"))?;
    let env = route.slug;
    let env_id = route.id;
    let (input, expected_output) = if schema == "oniro.policy/2-draft" {
        if env_id != "rs/toy_text/taxi" || family != "q_learning" {
            return Err(OniroError::ArtifactCompatibility(
                "oniro.policy/2-draft is reserved for Taxi q_learning policies".into(),
            ));
        }
        (500, 6)
    } else {
        let config = RunConfig {
            train: crate::TrainSection {
                algo: family.into(),
                env: env.into(),
                ..Default::default()
            },
            ..Default::default()
        };
        let PolicyShape { input, output, .. } = dimensions(&config)?;
        (input, output)
    };
    let preprocessing = match (schema, env_id) {
        ("oniro.policy/0-draft", "rs/classic_control/flappy") => {
            return Err(OniroError::ArtifactCompatibility(
                "Flappy policies require oniro.policy/1-draft preprocessing metadata".into(),
            ));
        }
        ("oniro.policy/0-draft", _) => {
            if object
                .get("preprocessing")
                .is_some_and(|value| !value.is_null())
            {
                return Err(OniroError::ArtifactCompatibility(
                    "oniro.policy/0-draft cannot declare preprocessing".into(),
                ));
            }
            None
        }
        ("oniro.policy/1-draft", "rs/classic_control/flappy") => {
            let spec = environment_metadata::env_spec(env).ok_or_else(|| {
                OniroError::ArtifactCompatibility("Flappy environment metadata is missing".into())
            })?;
            if spec.kind != EnvKind::Discrete || (input, expected_output) != (6, 2) {
                return Err(OniroError::ArtifactCompatibility(
                    "Flappy v1 policies require a discrete environment with dimensions 6/2".into(),
                ));
            }
            if object.get("preprocessing")
                != Some(&json!({
                    "id":"gymnasium.flappy_pixels_v1",
                    "raw_input":256,
                    "model_input":6
                }))
            {
                return Err(OniroError::ArtifactCompatibility(
                    "Flappy v1 preprocessing must be gymnasium.flappy_pixels_v1 (256 to 6)".into(),
                ));
            }
            Some(PolicyPreprocessing::FlappyPixelsV1)
        }
        ("oniro.policy/1-draft", _) => {
            return Err(OniroError::ArtifactCompatibility(
                "oniro.policy/1-draft is reserved for Flappy policies".into(),
            ));
        }
        ("oniro.policy/2-draft", "rs/toy_text/taxi") => {
            let spec = environment_metadata::env_spec(env).ok_or_else(|| {
                OniroError::ArtifactCompatibility("Taxi environment metadata is missing".into())
            })?;
            if spec.kind != EnvKind::Discrete
                || (input, expected_output) != (500, 6)
                || object.get("preprocessing")
                    != Some(&json!({
                        "id":"gymnasium.taxi_one_hot_v1",
                        "raw_input":4,
                        "model_input":500
                    }))
            {
                return Err(OniroError::ArtifactCompatibility(
                    "Taxi v2 policies require gymnasium.taxi_one_hot_v1 (4 to 500)".into(),
                ));
            }
            Some(PolicyPreprocessing::TaxiOneHotV1)
        }
        ("oniro.policy/2-draft", _) => {
            return Err(OniroError::ArtifactCompatibility(
                "oniro.policy/2-draft is reserved for Taxi policies".into(),
            ));
        }
        _ => unreachable!("schema was checked above"),
    };
    let expected_action_rule = if environment_metadata::env_spec(env)
        .is_some_and(|spec| spec.kind == EnvKind::Continuous)
    {
        "tanh_mean"
    } else {
        "argmax"
    };
    if object.get("action_rule").and_then(Value::as_str)
        != Some(if schema == "oniro.policy/2-draft" {
            "argmax"
        } else {
            expected_action_rule
        })
    {
        return Err(OniroError::ArtifactCompatibility(
            "policy action rule does not match its environment".into(),
        ));
    }
    if schema == "oniro.policy/2-draft"
        && object
            .get("obs_norm")
            .is_some_and(|normalization| !normalization.is_null())
    {
        return Err(OniroError::ArtifactCompatibility(
            "Taxi v2 policy requires raw unnormalized observations".into(),
        ));
    }
    if object.get("weights_sha256").and_then(Value::as_str)
        != Some(run_metadata::lower_hex(&Sha256::digest(weights)).as_str())
    {
        return Err(OniroError::ArtifactCompatibility(
            "policy weights SHA-256 mismatch".into(),
        ));
    }
    let layers = object.get("layers").and_then(Value::as_array);
    let expected_layers = if schema == "oniro.policy/2-draft" {
        vec![
            json!({"weight":"fc1.weight","bias":"fc1.bias","activation":"none"}),
            json!({"weight":"fc2.weight","bias":"fc2.bias","activation":"none"}),
        ]
    } else {
        vec![
            json!({"weight":"fc1.weight","bias":"fc1.bias","activation":"relu"}),
            json!({"weight":"fc2.weight","bias":"fc2.bias","activation":"none"}),
        ]
    };
    if layers != Some(&expected_layers) {
        return Err(OniroError::ArtifactCompatibility(
            "unsupported policy actor layers".into(),
        ));
    }
    if schema == "oniro.policy/2-draft"
        && object.get("cost")
            != Some(&json!({
                "parameters":3048,
                "multiply_adds":3036,
                "bytes":12192
            }))
    {
        return Err(OniroError::ArtifactCompatibility(
            "Taxi v2 policy cost must be 3048 parameters, 3036 multiply-adds, and 12192 bytes"
                .into(),
        ));
    }
    let hidden_activation = if schema == "oniro.policy/2-draft" {
        PolicyActivation::None
    } else {
        PolicyActivation::Relu
    };
    let tensors = parse_policy_tensor_refs(weights, input, expected_output)?;
    if schema == "oniro.policy/2-draft" {
        let exact_shapes = [
            ("fc1.weight", &[500, 6][..]),
            ("fc1.bias", &[6][..]),
            ("fc2.weight", &[6, 6][..]),
            ("fc2.bias", &[6][..]),
        ];
        for (name, shape) in exact_shapes {
            if tensors.get(name).map(|tensor| tensor.shape.as_slice()) != Some(shape) {
                return Err(OniroError::ArtifactCompatibility(format!(
                    "Taxi v2 tensor {name:?} must have shape {shape:?}"
                )));
            }
        }
        for name in ["fc1.bias", "fc2.bias"] {
            let bytes = tensors[name].data;
            if bytes
                .chunks_exact(4)
                .any(|word| f32::from_le_bytes(word.try_into().expect("four bytes")) != 0.0)
            {
                return Err(OniroError::ArtifactCompatibility(format!(
                    "Taxi v2 tensor {name:?} must be zero initialized"
                )));
            }
        }
        let identity_bytes = tensors["fc2.weight"].data;
        for (index, word) in identity_bytes.chunks_exact(4).enumerate() {
            let actual = f32::from_le_bytes(word.try_into().expect("four bytes"));
            let expected = if index / 6 == index % 6 { 1.0 } else { 0.0 };
            if actual != expected {
                return Err(OniroError::ArtifactCompatibility(
                    "Taxi v2 fc2.weight must be the 6x6 identity matrix".into(),
                ));
            }
        }
    }
    let learner_weights = if family == "sac" && expected_action_rule == "tanh_mean" {
        encode_safetensors_refs(&tensors, "net.")?
    } else {
        weights.to_vec()
    };
    let hidden = tensors
        .get("fc1.bias")
        .and_then(|tensor| tensor.shape.first())
        .copied()
        .ok_or_else(|| {
            OniroError::ArtifactCompatibility("policy hidden width is missing".into())
        })?;
    let decode = |name: &str| {
        tensors[name]
            .data
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
            .collect::<Vec<_>>()
    };
    let layers = PolicyLayers {
        fc1_weight: decode("fc1.weight"),
        fc1_bias: decode("fc1.bias"),
        fc2_weight: decode("fc2.weight"),
        fc2_bias: decode("fc2.bias"),
    };
    let identity_norm = Value::Null;
    let norm_value = object.get("obs_norm").unwrap_or(&identity_norm);
    let (obs_mean, obs_std, obs_clip) = if norm_value.is_null() {
        (vec![0.0; input], vec![1.0; input], None)
    } else {
        let norm = norm_value.as_object().ok_or_else(|| {
            OniroError::ArtifactCompatibility("policy obs_norm is invalid".into())
        })?;
        let mean = norm.get("mean").and_then(Value::as_array).ok_or_else(|| {
            OniroError::ArtifactCompatibility("policy normalization mean is missing".into())
        })?;
        let std = norm.get("std").and_then(Value::as_array).ok_or_else(|| {
            OniroError::ArtifactCompatibility("policy normalization std is missing".into())
        })?;
        if mean.len() != input || std.len() != input {
            return Err(OniroError::ArtifactCompatibility(
                "policy normalization width mismatch".into(),
            ));
        }
        let to_norm = |values: &[Value]| -> Result<Vec<f32>> {
            values
                .iter()
                .map(|v| {
                    v.as_f64()
                        .filter(|n| n.is_finite())
                        .map(|n| n as f32)
                        .filter(|n| n.is_finite())
                        .ok_or_else(|| {
                            OniroError::ArtifactCompatibility(
                                "policy normalization value is invalid".into(),
                            )
                        })
                })
                .collect()
        };
        let obs_mean = to_norm(mean)?;
        let obs_std = to_norm(std)?;
        if obs_std.iter().any(|x| *x <= 0.0) {
            return Err(OniroError::ArtifactCompatibility(
                "policy normalization standard deviation must be positive".into(),
            ));
        }
        let obs_clip = match norm.get("clip") {
            None | Some(Value::Null) => None,
            Some(value) => Some(
                value
                    .as_f64()
                    .filter(|x| x.is_finite() && *x > 0.0)
                    .map(|x| x as f32)
                    .filter(|x| x.is_finite())
                    .ok_or_else(|| {
                        OniroError::ArtifactCompatibility(
                            "policy normalization clip is invalid".into(),
                        )
                    })?,
            ),
        };
        (obs_mean, obs_std, obs_clip)
    };
    let (action_low, action_high) = if expected_action_rule == "tanh_mean" {
        let env_config = RunConfig {
            train: crate::TrainSection {
                algo: family.into(),
                env: env.into(),
                ..Default::default()
            },
            ..Default::default()
        };
        let make_env = algo_env::continuous_make_env(&env_config)?;
        let env = make_env(0)?;
        let low = ContinuousEnv::action_low(&env);
        let high = ContinuousEnv::action_high(&env);
        if low.len() != expected_output / 2
            || high.len() != expected_output / 2
            || low.iter().chain(&high).any(|x| !x.is_finite())
            || low.iter().zip(&high).any(|(low, high)| low >= high)
        {
            return Err(OniroError::ArtifactCompatibility(
                "policy environment action bounds are invalid".into(),
            ));
        }
        (low, high)
    } else {
        (Vec::new(), Vec::new())
    };
    let provenance_object = match object.get("provenance") {
        None | Some(Value::Null) => None,
        Some(Value::Object(provenance)) => Some(provenance),
        Some(_) => {
            return Err(OniroError::ArtifactCompatibility(
                "policy provenance must be an object".into(),
            ));
        }
    };
    let provenance_string = |key: &str| -> Result<Option<String>> {
        match provenance_object.and_then(|p| p.get(key)) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(value)) => Ok(Some(value.clone())),
            _ => Err(OniroError::ArtifactCompatibility(format!(
                "policy provenance {key} is invalid"
            ))),
        }
    };
    Ok(LoadedPolicy {
        env_id: env_id.into(),
        env_options: route.options(),
        family: family.into(),
        input,
        hidden,
        output: expected_output,
        continuous: expected_action_rule == "tanh_mean",
        preprocessing,
        hidden_activation,
        layers,
        learner_weights,
        obs_mean,
        obs_std,
        obs_clip,
        action_low,
        action_high,
        provenance: PolicyProvenance {
            oniro_version: provenance_string("oniro_version")?,
            oniro_commit: provenance_string("oniro_commit")?,
            gymnasium_commit: provenance_string("gymnasium_commit")?,
            report_sha256: provenance_string("report_sha256")?,
        },
    })
}

#[expect(
    clippy::too_many_lines,
    reason = "checks safetensors headers shapes offsets and payloads"
)]
fn parse_policy_tensor_refs(
    bytes: &[u8],
    input: usize,
    output: usize,
) -> Result<BTreeMap<String, PolicyTensorRef<'_>>> {
    #[cfg(test)]
    POLICY_TENSOR_PARSE_COUNT.with(|count| count.set(count.get() + 1));

    let header_len = usize::try_from(u64::from_le_bytes(
        bytes
            .get(..8)
            .ok_or_else(|| OniroError::Component("truncated safetensors".into()))?
            .try_into()
            .expect("eight bytes"),
    ))
    .map_err(|_| OniroError::Component("safetensors header too large".into()))?;
    let start = 8usize
        .checked_add(header_len)
        .ok_or_else(|| OniroError::Component("safetensors header overflow".into()))?;
    let header: Value = serde_json::from_slice(
        bytes
            .get(8..start)
            .ok_or_else(|| OniroError::Component("truncated safetensors header".into()))?,
    )?;
    let payload = bytes
        .get(start..)
        .ok_or_else(|| OniroError::Component("truncated safetensors payload".into()))?;
    let mut ranges = Vec::new();
    let mut tensors = BTreeMap::new();
    let mut actor_hidden = None;
    for name in ["fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"] {
        let descriptor = header.get(name).ok_or_else(|| {
            OniroError::ArtifactCompatibility(format!("policy tensor {name:?} is missing"))
        })?;
        if descriptor.get("dtype").and_then(Value::as_str) != Some("F32") {
            return Err(OniroError::ArtifactCompatibility(format!(
                "policy tensor {name:?} must be F32"
            )));
        }
        let dimensions = descriptor
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                OniroError::ArtifactCompatibility(format!(
                    "policy tensor {name:?} shape is missing"
                ))
            })?
            .iter()
            .map(|v| {
                v.as_u64()
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| {
                        OniroError::ArtifactCompatibility("invalid policy tensor dimension".into())
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        if dimensions.contains(&0) {
            return Err(OniroError::ArtifactCompatibility(
                "policy tensor dimensions must be nonzero".into(),
            ));
        }
        let hidden = match name {
            "fc1.weight" => dimensions.get(1).copied(),
            "fc1.bias" | "fc2.weight" => dimensions.first().copied(),
            _ => None,
        };
        if let Some(hidden) = hidden {
            if actor_hidden.is_some_and(|previous| previous != hidden) {
                return Err(OniroError::ArtifactCompatibility(
                    "policy actor hidden dimensions disagree".into(),
                ));
            }
            actor_hidden = Some(hidden);
        }
        let hidden = actor_hidden.unwrap_or(0);
        let expected_shape = match name {
            "fc1.weight" => vec![input, hidden],
            "fc1.bias" => vec![hidden],
            "fc2.weight" => vec![hidden, output],
            "fc2.bias" => vec![output],
            _ => unreachable!(),
        };
        if dimensions != expected_shape {
            return Err(OniroError::ArtifactCompatibility(format!(
                "policy tensor {name:?} shape mismatch"
            )));
        }
        let offsets = descriptor
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or_else(|| OniroError::Component("invalid safetensors offsets".into()))?;
        let a = offsets
            .first()
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| OniroError::Component("invalid safetensors start offset".into()))?;
        let b = offsets
            .get(1)
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| OniroError::Component("invalid safetensors end offset".into()))?;
        let count = expected_shape
            .iter()
            .try_fold(1usize, |n, d| n.checked_mul(*d))
            .ok_or_else(|| OniroError::Component("policy tensor size overflow".into()))?;
        if b.checked_sub(a) != count.checked_mul(4) {
            return Err(OniroError::Component(
                "policy tensor byte length mismatch".into(),
            ));
        }
        let data = payload
            .get(a..b)
            .ok_or_else(|| OniroError::Component("policy tensor range is invalid".into()))?;
        for bytes in data.chunks_exact(4) {
            let value = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            if !value.is_finite() {
                return Err(OniroError::ArtifactCompatibility(format!(
                    "policy tensor {name:?} contains a non-finite value"
                )));
            }
        }
        ranges.push((a, b));
        tensors.insert(
            name.to_owned(),
            PolicyTensorRef {
                shape: expected_shape,
                data,
            },
        );
    }
    if header.as_object().is_none_or(|o| o.len() != 4) {
        return Err(OniroError::ArtifactCompatibility(
            "unexpected policy tensor entries".into(),
        ));
    }
    ranges.sort_unstable();
    let mut end = 0usize;
    for (a, b) in ranges {
        if a != end {
            return Err(OniroError::Component(
                "overlapping or noncontiguous policy tensor ranges".into(),
            ));
        }
        end = b;
    }
    if end != payload.len() {
        return Err(OniroError::Component(
            "unexpected trailing policy tensor bytes".into(),
        ));
    }
    // Keys match Burn's module names: fc1.weight, fc1.bias, ...
    Ok(tensors)
}
