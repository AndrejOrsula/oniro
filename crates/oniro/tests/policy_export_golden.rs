//! Expected actor-only policy export files. The source runs are completed, deterministic,
//! seeded untrained checkpoints; no environment or optimizer is run here.
#![cfg(feature = "gymnasium")]

#[path = "support/serial.rs"]
mod serial;

use std::collections::BTreeMap;
use std::path::Path;

use burn::nn::{Linear, LinearConfig};
use burn::store::SafetensorsStore;
use burn::tensor::{Device, Tensor, TensorData, activation};
use gymnasium::envs::{FlappyConfig, FlappyEnv, FlappyFeaturesV1};
use oniro::policy_export;
use oniro::policy_export::{ExportOptions, LoadedPolicy, PolicyPreprocessing};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::{env, fs};

#[cfg_attr(
    not(feature = "wedge"),
    expect(
        dead_code,
        reason = "only the `wedge` feature constructs `Family::Dqn`"
    )
)]
#[derive(Clone, Copy)]
enum Family {
    Ppo,
    Reinforce,
    Dqn,
    Sac,
    SacDiscrete,
}

impl Family {
    #[must_use]
    const fn id(self) -> &'static str {
        match self {
            Self::Ppo => "ppo_discrete",
            Self::Reinforce => "reinforce_discrete",
            Self::Dqn => "dqn",
            Self::Sac => "sac_continuous",
            Self::SacDiscrete => "sac_discrete",
        }
    }

    #[must_use]
    const fn algo(self) -> &'static str {
        match self {
            Self::Ppo => "ppo",
            Self::Reinforce => "reinforce",
            Self::Dqn => "dqn",
            Self::Sac | Self::SacDiscrete => "sac",
        }
    }

    #[must_use]
    const fn env(self) -> &'static str {
        if matches!(self, Self::Sac) {
            "pendulum"
        } else {
            "cartpole"
        }
    }

    #[must_use]
    const fn input(self) -> usize {
        if matches!(self, Self::Sac) { 3 } else { 4 }
    }

    #[must_use]
    const fn output() -> usize {
        2
    }

    #[must_use]
    const fn hidden(self) -> usize {
        if matches!(self, Self::Sac) { 16 } else { 8 }
    }

    #[must_use]
    const fn seed(self) -> u64 {
        match self {
            Self::Ppo => 2701,
            Self::Reinforce => 2702,
            Self::Dqn => 2703,
            Self::Sac => 2704,
            Self::SacDiscrete => 2705,
        }
    }
}

#[derive(Deserialize)]
struct Golden {
    provenance_note: String,
    weights_sha256: String,
    observation: Vec<f32>,
    actor_output: Vec<f32>,
    greedy_actions: Vec<f32>,
    cost: GoldenCost,
}

#[derive(Deserialize)]
struct GoldenCost {
    parameters: usize,
    multiply_adds: usize,
    bytes: usize,
}

#[derive(burn::module::Module, Debug)]
struct CheckpointActor {
    fc1: Linear,
    fc2: Linear,
}
impl CheckpointActor {
    fn new(input: usize, hidden: usize, output: usize, device: &Device) -> Self {
        Self {
            fc1: LinearConfig::new(input, hidden).init(device),
            fc2: LinearConfig::new(hidden, output).init(device),
        }
    }
    #[must_use]
    fn forward(&self, input: Tensor<2>) -> Tensor<2> {
        self.fc2.forward(activation::relu(self.fc1.forward(input)))
    }
}

static FIXTURE_GUARD: serial::SerialLock = serial::SerialLock::new();

#[must_use]
fn fixture_dir(family: Family) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/policy_export")
        .join(family.id())
}

#[derive(serde::Serialize)]
struct ArchitectureDescriptor {
    schema_version: u32,
    pixel_side: Option<usize>,
    shape: ArchitectureShape,
}

#[derive(serde::Serialize)]
#[serde(tag = "family", rename_all = "snake_case")]
enum ArchitectureShape {
    Ppo { hidden: usize },
    Reinforce { hidden: usize },
    Dqn { hidden: usize },
    Sac { hidden: usize },
}

#[must_use]
fn lower_hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(char::from(DIGITS[usize::from(byte >> 4)]));
        out.push(char::from(DIGITS[usize::from(byte & 0x0f)]));
    }
    out
}

#[must_use]
fn digest(bytes: &[u8]) -> String {
    format!("sha256:{}", lower_hex(&Sha256::digest(bytes)))
}

/// The `obs_layout_fingerprint` a run records for a `width`-wide vector observation.
#[must_use]
fn state_layout_fingerprint(width: usize) -> String {
    digest(
        format!(r#"{{"schema_version":1,"components":[{{"kind":"state","dim":{width}}}]}}"#)
            .as_bytes(),
    )
}

/// An export manifest without its `oniro_version`, which must name this build, so the checked-in
/// manifests do not change with the package version.
#[must_use]
fn without_version(manifest: &[u8]) -> Vec<u8> {
    let mut manifest: Value = serde_json::from_slice(manifest).expect("from_slice succeeds");
    let version = manifest["provenance"]
        .as_object_mut()
        .expect("provenance is an object")
        .remove("oniro_version");
    assert_eq!(
        version,
        Some(Value::from(env!("CARGO_PKG_VERSION"))),
        "the manifest records the exporting package version"
    );
    serde_json::to_vec_pretty(&manifest).expect("to_vec_pretty succeeds")
}

#[must_use]
fn seeded_values(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let unit = ((state >> 40) as f32) / 16_777_215.0;
            (unit * 2.0 - 1.0) * 0.25
        })
        .collect()
}

fn add_tensor(
    tensors: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
    name: &str,
    shape: Vec<usize>,
    seed: u64,
) {
    let count: usize = shape.iter().product();
    let data: Vec<u8> = seeded_values(seed, count)
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    tensors.insert(name.to_owned(), (shape, data));
}

fn add_mlp(
    tensors: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
    prefix: &str,
    input: usize,
    hidden: usize,
    output: usize,
    seed: u64,
) {
    add_tensor(
        tensors,
        &format!("{prefix}fc1.weight"),
        vec![input, hidden],
        seed,
    );
    add_tensor(
        tensors,
        &format!("{prefix}fc1.bias"),
        vec![hidden],
        seed + 1,
    );
    add_tensor(
        tensors,
        &format!("{prefix}fc2.weight"),
        vec![hidden, output],
        seed + 2,
    );
    add_tensor(
        tensors,
        &format!("{prefix}fc2.bias"),
        vec![output],
        seed + 3,
    );
}

#[must_use]
fn encode_tensors(tensors: BTreeMap<String, (Vec<usize>, Vec<u8>)>) -> Vec<u8> {
    let mut offset = 0usize;
    let mut header = serde_json::Map::new();
    for (name, (shape, data)) in &tensors {
        let end = offset + data.len();
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype":"F32", "shape":shape, "data_offsets":[offset, end]
            }),
        );
        offset = end;
    }
    let mut header = serde_json::to_vec(&Value::Object(header))
        .expect("policy export fixture setup and decoding succeed");
    while !header.len().is_multiple_of(8) {
        header.push(b' ');
    }
    let mut bytes = Vec::with_capacity(8 + header.len() + offset);
    bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&header);
    for (_, (_, data)) in tensors {
        bytes.extend_from_slice(&data);
    }
    bytes
}

fn write_manifest(
    run_dir: &Path,
    family: Family,
    config: &oniro::RunConfig,
    meta: &[u8],
    policy: &[u8],
) {
    let tier = if matches!(family, Family::Dqn) {
        oniro::Tier::Gpu
    } else {
        oniro::Tier::Cpu
    };
    let action_kind = if matches!(family, Family::Sac) {
        "continuous"
    } else {
        "discrete"
    };
    let shape = match family {
        Family::Ppo => ArchitectureShape::Ppo {
            hidden: config.ppo.hidden,
        },
        Family::Reinforce => ArchitectureShape::Reinforce {
            hidden: config.train.hidden,
        },
        Family::Dqn => ArchitectureShape::Dqn {
            hidden: config.train.hidden,
        },
        Family::Sac | Family::SacDiscrete => ArchitectureShape::Sac {
            hidden: config.sac.hidden,
        },
    };
    let architecture = serde_json::to_vec(&ArchitectureDescriptor {
        schema_version: 1,
        pixel_side: config.train.pixel,
        shape,
    })
    .expect("policy export fixture setup and decoding succeed");
    let mut evaluation_config = config.clone();
    evaluation_config.run.root = PathBuf::default();
    evaluation_config.run.slug.clear();
    evaluation_config.run.timestamp.clear();
    evaluation_config.run.steps = 0;
    evaluation_config.run.schedule_steps = None;
    evaluation_config.run.schedule_offset = 0;
    evaluation_config.run.tier = tier;
    let evaluation_steps = match family {
        Family::Dqn => config.dqn.eval_steps,
        Family::Ppo => config.ppo.eval_max_steps,
        Family::Sac | Family::SacDiscrete => config.sac.eval_max_steps,
        Family::Reinforce => config.train.max_episode_steps,
    };
    let manifest = serde_json::json!({
        "schema_version": 3,
        "generation": 1,
        "identity": {
            "schema_version": 1,
            "family": family.algo(),
            "environment": config.train.env,
            "action_kind": action_kind,
            "concrete_tier": if matches!(tier, oniro::Tier::Gpu) { "gpu" } else { "cpu" },
            "normalize_obs": config.train.normalize_obs,
            "normalize_reward": config.train.normalize_reward,
            "normalize_epsilon": config.train.normalize_epsilon,
            "architecture_fingerprint": digest(&architecture),
        },
        "evaluation": {
            "schema_version": 2,
            "config_sha256": digest(&serde_json::to_vec(&evaluation_config).expect("policy export fixture setup and decoding succeed")),
            "seed": config.run.seed,
            "max_episode_steps": evaluation_steps,
        },
        "required_files": ["meta.json", "policy.safetensors"],
        "file_sha256": {
            "meta.json": digest(meta),
            "policy.safetensors": digest(policy),
        },
        "replay": {"format":"json-v1", "max_bytes": 1_073_741_824},
    });
    fs::write(
        run_dir.join("checkpoints/manifest.json"),
        serde_json::to_vec_pretty(&manifest)
            .expect("policy export fixture setup and decoding succeed"),
    )
    .expect("policy export fixture setup and decoding succeed");
}

#[must_use]
fn families() -> Vec<Family> {
    let families = vec![
        Family::Ppo,
        Family::Reinforce,
        Family::Sac,
        Family::SacDiscrete,
    ];
    #[cfg(feature = "wedge")]
    let families = {
        let mut families = families;
        families.push(Family::Dqn);
        families
    };
    families
}

#[must_use]
fn checkpoint(family: Family) -> Vec<u8> {
    let mut tensors = BTreeMap::new();
    match family {
        Family::Ppo => {
            add_mlp(
                &mut tensors,
                "actor.",
                family.input(),
                family.hidden(),
                Family::output(),
                family.seed(),
            );
            add_mlp(
                &mut tensors,
                "critic.net.",
                family.input(),
                family.hidden(),
                1,
                family.seed() + 8,
            );
        }
        Family::Reinforce | Family::Dqn | Family::SacDiscrete => {
            add_mlp(
                &mut tensors,
                "",
                family.input(),
                family.hidden(),
                Family::output(),
                family.seed(),
            );
        }
        Family::Sac => {
            add_mlp(
                &mut tensors,
                "net.",
                family.input(),
                family.hidden(),
                Family::output(),
                family.seed(),
            );
        }
    }
    encode_tensors(tensors)
}

#[must_use]
fn observation(family: Family) -> Vec<f32> {
    if matches!(family, Family::Sac) {
        vec![0.25, -0.5, 0.75]
    } else {
        vec![0.25, -0.5, 0.75, 1.0]
    }
}

#[must_use]
fn independent_forward(
    bytes: &[u8],
    observation: &[f32],
    hidden: usize,
    output: usize,
) -> Vec<f32> {
    let header_len = u64::from_le_bytes(
        bytes[..8]
            .try_into()
            .expect("policy export fixture setup and decoding succeed"),
    ) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + header_len])
        .expect("policy export fixture setup and decoding succeed");
    let payload = &bytes[8 + header_len..];
    let tensor = |name: &str| {
        let descriptor = &header[name];
        let offsets = descriptor["data_offsets"]
            .as_array()
            .expect("policy export fixture setup and decoding succeed");
        let start = offsets
            .first()
            .expect("policy export fixture setup and decoding succeed")
            .as_u64()
            .expect("policy export fixture setup and decoding succeed")
            as usize;
        let end = offsets
            .get(1)
            .expect("policy export fixture setup and decoding succeed")
            .as_u64()
            .expect("policy export fixture setup and decoding succeed") as usize;
        payload[start..end]
            .chunks_exact(4)
            .map(|chunk| {
                f32::from_le_bytes(
                    chunk
                        .try_into()
                        .expect("policy export fixture setup and decoding succeed"),
                )
            })
            .collect::<Vec<_>>()
    };
    let w1 = tensor("fc1.weight");
    let b1 = tensor("fc1.bias");
    let w2 = tensor("fc2.weight");
    let b2 = tensor("fc2.bias");
    let mut activation = vec![0.0; hidden];
    for h in 0..hidden {
        activation[h] = (b1[h]
            + observation
                .iter()
                .enumerate()
                .map(|(i, x)| x * w1[i * hidden + h])
                .sum::<f32>())
        .max(0.0);
    }
    (0..output)
        .map(|o| {
            b2[o]
                + activation
                    .iter()
                    .enumerate()
                    .map(|(h, x)| x * w2[h * output + o])
                    .sum::<f32>()
        })
        .collect()
}

#[must_use]
fn burn_forward(bytes: &[u8], family: Family, observation: &[f32], device: &Device) -> Vec<f32> {
    let header_len = u64::from_le_bytes(
        bytes[..8]
            .try_into()
            .expect("policy export fixture setup and decoding succeed"),
    ) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + header_len])
        .expect("policy export fixture setup and decoding succeed");
    let payload = &bytes[8 + header_len..];
    let tensor = |name: &str, rows: usize, cols: usize| {
        let offsets = header[name]["data_offsets"]
            .as_array()
            .expect("policy export fixture setup and decoding succeed");
        let start = offsets
            .first()
            .expect("policy export fixture setup and decoding succeed")
            .as_u64()
            .expect("policy export fixture setup and decoding succeed")
            as usize;
        let end = offsets
            .get(1)
            .expect("policy export fixture setup and decoding succeed")
            .as_u64()
            .expect("policy export fixture setup and decoding succeed") as usize;
        let values: Vec<f32> = payload[start..end]
            .chunks_exact(4)
            .map(|chunk| {
                f32::from_le_bytes(
                    chunk
                        .try_into()
                        .expect("policy export fixture setup and decoding succeed"),
                )
            })
            .collect();
        Tensor::<2>::from_data(TensorData::new(values, [rows, cols]), device)
    };
    let input = Tensor::<2>::from_data(
        TensorData::new(observation.to_vec(), [1, family.input()]),
        device,
    );
    let w1 = tensor("fc1.weight", family.input(), family.hidden());
    let b1 = tensor("fc1.bias", 1, family.hidden());
    let w2 = tensor("fc2.weight", family.hidden(), Family::output());
    let b2 = tensor("fc2.bias", 1, Family::output());
    let hidden = activation::relu(input.matmul(w1) + b1);
    let output = hidden.matmul(w2) + b2;
    output
        .into_data()
        .try_to_vec()
        .expect("policy export fixture setup and decoding succeed")
}

#[must_use]
fn greedy_actions(family: Family, actor_output: &[f32]) -> Vec<f32> {
    if matches!(family, Family::Sac) {
        // SAC's deterministic action is mid + half * tanh(mean), then clipped to the
        // environment's action box. The fixture uses Pendulum's [-2, 2] bound.
        let (mid, half, low, high) = (0.0f32, 2.0f32, -2.0f32, 2.0f32);
        actor_output[..1]
            .iter()
            .map(|mean| (mid + half * mean.tanh()).clamp(low, high))
            .collect()
    } else {
        vec![
            actor_output
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .expect("policy export fixture setup and decoding succeed")
                .0 as f32,
        ]
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "builds exports and checks expected bytes and independent inference"
)]
fn seeded_untrained_policy_exports_match_goldens() {
    let _guard = FIXTURE_GUARD.lock();
    let device = Device::flex();
    // DQN has only a GPU-resident tier, and RunConfig correctly rejects it unless this test is
    // built with `--features wedge`. Its fixture remains committed in either build.
    for family in families() {
        let run_dir = tempfile::tempdir().expect("tempdir succeeds");
        let out_dir = tempfile::tempdir().expect("tempdir succeeds");
        let checkpoint_dir = run_dir.path().join("checkpoints");
        fs::create_dir(&checkpoint_dir).expect("create_dir succeeds");
        let fixture_dir = fixture_dir(family);
        fs::copy(
            fixture_dir.join("config.toml"),
            run_dir.path().join("config.toml"),
        )
        .expect("copy succeeds");
        fs::copy(
            fixture_dir.join("checkpoints/meta.json"),
            checkpoint_dir.join("meta.json"),
        )
        .expect("copy succeeds");
        let config = oniro::RunConfig::load(run_dir.path().join("config.toml"))
            .expect("RunConfig::load succeeds");
        assert_eq!(config.train.algo, family.algo());
        assert_eq!(config.train.env, family.env());
        let meta = fs::read(checkpoint_dir.join("meta.json")).expect("read succeeds");
        let policy = checkpoint(family);
        fs::write(checkpoint_dir.join("policy.safetensors"), &policy).expect("write succeeds");
        write_manifest(run_dir.path(), family, &config, &meta, &policy);
        let source_manifest =
            fs::read(checkpoint_dir.join("manifest.json")).expect("read succeeds");

        let options = ExportOptions {
            name: Some(family.id().to_owned()),
            note: Some("seeded untrained fixture".to_owned()),
            ..Default::default()
        };
        let first = policy_export::export_policy(run_dir.path(), out_dir.path(), options.clone())
            .expect("export_policy succeeds");
        let first_weights = fs::read(first.weights_path()).expect("read succeeds");
        let first_manifest = fs::read(first.manifest_path()).expect("read succeeds");
        let second = policy_export::export_policy(run_dir.path(), out_dir.path(), options)
            .expect("export_policy succeeds");
        assert_eq!(
            first_weights,
            fs::read(second.weights_path()).expect("read succeeds"),
            "{} weight bytes drifted",
            family.id()
        );
        assert_eq!(
            first_manifest,
            fs::read(second.manifest_path()).expect("read succeeds"),
            "{} manifest bytes drifted",
            family.id()
        );

        let capture = env::var_os("POLICY_EXPORT_CAPTURE_GOLDENS").is_some();
        let golden_path = fixture_dir.join("golden.json");
        let golden: Option<Golden> = if capture {
            None
        } else {
            Some(
                serde_json::from_slice(&fs::read(&golden_path).expect("read succeeds"))
                    .expect("from_slice succeeds"),
            )
        };
        let observation = golden
            .as_ref()
            .map_or_else(|| observation(family), |golden| golden.observation.clone());
        let independent = independent_forward(
            &first_weights,
            &observation,
            family.hidden(),
            Family::output(),
        );
        let burn = burn_forward(&first_weights, family, &observation, &device);
        assert_eq!(burn.len(), independent.len());
        for (actual, expected) in burn.iter().zip(&independent) {
            assert!(
                (actual - expected).abs() <= 1e-6,
                "{} Burn output {actual} differs from independent {expected}",
                family.id()
            );
        }
        if matches!(family, Family::SacDiscrete) {
            use burn::store::ModuleSnapshot;
            let mut actor =
                CheckpointActor::new(family.input(), family.hidden(), Family::output(), &device);
            let mut store = SafetensorsStore::from_bytes(Some(policy.clone()));
            actor.load_from(&mut store).expect("load_from succeeds");
            let input = Tensor::<2>::from_data(
                TensorData::new(observation.clone(), [1, family.input()]),
                &device,
            );
            let checkpoint_logits = actor
                .forward(input)
                .into_data()
                .try_to_vec::<f32>()
                .expect("try_to_vec succeeds");
            assert_eq!(checkpoint_logits, burn);
            let loaded = LoadedPolicy::from_bytes(&first_manifest, &first_weights)
                .expect("LoadedPolicy::from_bytes succeeds");
            loaded
                .warm_start_for_config(&config)
                .expect("warm_start_for_config succeeds");
            assert_eq!(
                loaded.act(&observation).expect("act succeeds"),
                greedy_actions(family, &checkpoint_logits)
            );
        }
        let greedy = greedy_actions(family, &burn);
        let hash = lower_hex(&Sha256::digest(&first_weights));
        let cost = first.cost();
        let Some(golden) = golden else {
            fs::write(fixture_dir.join("checkpoints/policy.safetensors"), &policy)
                .expect("write succeeds");
            fs::write(
                fixture_dir.join("checkpoints/manifest.json"),
                &source_manifest,
            )
            .expect("write succeeds");
            fs::write(
                fixture_dir.join(format!("{}.safetensors", family.id())),
                &first_weights,
            )
            .expect("write succeeds");
            fs::write(
                fixture_dir.join(format!("{}.policy.json", family.id())),
                without_version(&first_manifest),
            )
            .expect("write succeeds");
            fs::write(
                fixture_dir.join("golden.json"),
                serde_json::to_vec_pretty(&serde_json::json!({
                    "provenance_note": "seeded untrained fixture",
                    "weights_sha256": hash,
                    "observation": observation,
                    "actor_output": burn,
                    "greedy_actions": greedy,
                    "cost": cost,
                }))
                .expect("to_vec_pretty succeeds"),
            )
            .expect("write succeeds");
            continue;
        };
        assert_eq!(
            policy,
            fs::read(fixture_dir.join("checkpoints/policy.safetensors")).expect("read succeeds"),
            "{} source checkpoint differs",
            family.id()
        );
        assert_eq!(
            source_manifest,
            fs::read(fixture_dir.join("checkpoints/manifest.json")).expect("read succeeds"),
            "{} source manifest differs",
            family.id()
        );
        assert_eq!(
            first_weights,
            fs::read(fixture_dir.join(format!("{}.safetensors", family.id())))
                .expect("read succeeds"),
            "{} checked-in weights differ",
            family.id()
        );
        assert_eq!(
            without_version(&first_manifest),
            fs::read(fixture_dir.join(format!("{}.policy.json", family.id())))
                .expect("read succeeds"),
            "{} checked-in manifest differs",
            family.id()
        );
        let manifest: Value = serde_json::from_slice(&first_manifest).expect("from_slice succeeds");
        assert_eq!(manifest["provenance"]["note"], "seeded untrained fixture");
        assert_eq!(golden.provenance_note, "seeded untrained fixture");
        assert_eq!(
            hash,
            golden.weights_sha256,
            "{} export hash drifted",
            family.id()
        );
        assert_eq!(
            burn,
            golden.actor_output,
            "{} actor output drifted",
            family.id()
        );
        assert_eq!(
            greedy,
            golden.greedy_actions,
            "{} greedy output drifted",
            family.id()
        );
        assert_eq!(
            (cost.parameters, cost.multiply_adds, cost.bytes),
            (
                golden.cost.parameters,
                golden.cost.multiply_adds,
                golden.cost.bytes
            ),
            "{} cost drifted",
            family.id()
        );
    }
}

#[must_use]
fn independent_forward_without_hidden_activation(
    bytes: &[u8],
    observation: &[f32],
    hidden: usize,
    output: usize,
) -> Vec<f32> {
    let header_len = u64::from_le_bytes(
        bytes[..8]
            .try_into()
            .expect("policy export fixture setup and decoding succeed"),
    ) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + header_len])
        .expect("policy export fixture setup and decoding succeed");
    let payload = &bytes[8 + header_len..];
    let tensor = |name: &str| {
        let descriptor = &header[name];
        let offsets = descriptor["data_offsets"]
            .as_array()
            .expect("policy export fixture setup and decoding succeed");
        let start = offsets
            .first()
            .expect("policy export fixture setup and decoding succeed")
            .as_u64()
            .expect("policy export fixture setup and decoding succeed")
            as usize;
        let end = offsets
            .get(1)
            .expect("policy export fixture setup and decoding succeed")
            .as_u64()
            .expect("policy export fixture setup and decoding succeed") as usize;
        payload[start..end]
            .chunks_exact(4)
            .map(|chunk| {
                f32::from_le_bytes(
                    chunk
                        .try_into()
                        .expect("policy export fixture setup and decoding succeed"),
                )
            })
            .collect::<Vec<_>>()
    };
    let w1 = tensor("fc1.weight");
    let b1 = tensor("fc1.bias");
    let w2 = tensor("fc2.weight");
    let b2 = tensor("fc2.bias");
    let activation = (0..hidden)
        .map(|h| {
            b1[h]
                + observation
                    .iter()
                    .enumerate()
                    .map(|(i, x)| x * w1[i * hidden + h])
                    .sum::<f32>()
        })
        .collect::<Vec<_>>();
    (0..output)
        .map(|o| {
            b2[o]
                + activation
                    .iter()
                    .enumerate()
                    .map(|(h, x)| x * w2[h * output + o])
                    .sum::<f32>()
        })
        .collect()
}

#[test]
fn taxi_v2_one_hot_policy_round_trip_and_refusal_contract() {
    let mut tensors = BTreeMap::new();
    // The Q table is `fc1.weight`; Taxi v2 requires zero biases and an identity `fc2.weight`.
    add_tensor(&mut tensors, "fc1.weight", vec![500, 6], 9211);
    let words =
        |values: Vec<f32>| -> Vec<u8> { values.into_iter().flat_map(f32::to_le_bytes).collect() };
    tensors.insert("fc1.bias".to_owned(), (vec![6], words(vec![0.0; 6])));
    let identity: Vec<f32> = (0..36)
        .map(|index| if index / 6 == index % 6 { 1.0 } else { 0.0 })
        .collect();
    tensors.insert("fc2.weight".to_owned(), (vec![6, 6], words(identity)));
    tensors.insert("fc2.bias".to_owned(), (vec![6], words(vec![0.0; 6])));
    let weights = encode_tensors(tensors);
    let manifest = serde_json::json!({
        "schema":"oniro.policy/2-draft",
        "env_id":"rs/toy_text/taxi",
        "family":"q_learning",
        "weights":"taxi.safetensors",
        "weights_sha256":lower_hex(&Sha256::digest(&weights)),
        "weight_layout":"in_out",
        "layers":[
            {"weight":"fc1.weight","bias":"fc1.bias","activation":"none"},
            {"weight":"fc2.weight","bias":"fc2.bias","activation":"none"}
        ],
        "preprocessing":{
            "id":"gymnasium.taxi_one_hot_v1",
            "raw_input":4,
            "model_input":500
        },
        "obs_norm":null,
        "action_rule":"argmax",
        "cost":{"parameters":3048,"multiply_adds":3036,"bytes":12192}
    });
    let loaded = LoadedPolicy::from_bytes(
        &serde_json::to_vec(&manifest).expect("to_vec succeeds"),
        &weights,
    )
    .expect("Taxi Q policy should validate");
    assert_eq!(
        loaded.preprocessing(),
        Some(PolicyPreprocessing::TaxiOneHotV1)
    );
    assert_eq!(loaded.raw_input_width(), Some(4));
    assert_eq!(loaded.input_width(), 500);

    let state = 173;
    let mut one_hot = vec![0.0; 500];
    one_hot[state] = 1.0;
    let logits = independent_forward_without_hidden_activation(&weights, &one_hot, 6, 6);
    let expected = logits
        .iter()
        .enumerate()
        .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
        .expect("max_by succeeds")
        .0 as f32;
    assert_eq!(loaded.act(&one_hot).expect("act succeeds"), vec![expected]);
    let rejects = |candidate: &Value| {
        LoadedPolicy::from_bytes(
            &serde_json::to_vec(candidate).expect("to_vec succeeds"),
            &weights,
        )
        .is_err()
    };
    let mut mismatch = manifest.clone();
    mismatch["preprocessing"]["id"] = serde_json::json!("gymnasium.taxi_one_hot_v2");
    assert!(rejects(&mismatch), "wrong Taxi adapter must fail");
    let mut mismatch = manifest.clone();
    mismatch["preprocessing"]["raw_input"] = serde_json::json!(3);
    assert!(rejects(&mismatch), "wrong raw width must fail");
    let mut mismatch = manifest.clone();
    mismatch["env_id"] = serde_json::json!("rs/classic_control/cart_pole");
    assert!(rejects(&mismatch), "non-Taxi environment must fail");
    let mut mismatch = manifest.clone();
    mismatch["family"] = serde_json::json!("ppo");
    assert!(rejects(&mismatch), "non-q_learning family must fail");
    let mut mismatch = manifest;
    mismatch["obs_norm"] = serde_json::json!({"mean":[0.0]});
    assert!(
        rejects(&mismatch),
        "non-null observation normalization must fail"
    );
}

fn flappy_v1_policy_fixture() -> (Vec<u8>, Value) {
    let mut tensors = BTreeMap::new();
    add_mlp(&mut tensors, "", 6, 8, 2, 8117);
    let weights = encode_tensors(tensors);
    let manifest = serde_json::json!({
        "schema":"oniro.policy/1-draft",
        "env_id":"rs/classic_control/flappy",
        "family":"ppo",
        "weights":"flappy.safetensors",
        "weights_sha256":lower_hex(&Sha256::digest(&weights)),
        "weight_layout":"in_out",
        "layers":[
            {"weight":"fc1.weight","bias":"fc1.bias","activation":"relu"},
            {"weight":"fc2.weight","bias":"fc2.bias","activation":"none"}
        ],
        "action_rule":"argmax",
        "preprocessing":{
            "id":"gymnasium.flappy_pixels_v1",
            "raw_input":256,
            "model_input":6
        }
    });
    (weights, manifest)
}

#[test]
fn flappy_v1_temporal_features_and_policy_actions_round_trip() {
    let hidden = 8;
    let (weights, manifest) = flappy_v1_policy_fixture();
    let loaded = LoadedPolicy::from_bytes(
        &serde_json::to_vec(&manifest).expect("to_vec succeeds"),
        &weights,
    )
    .expect("Flappy v1 policy should validate");
    assert_eq!(
        loaded.preprocessing(),
        Some(PolicyPreprocessing::FlappyPixelsV1)
    );
    assert_eq!(loaded.raw_input_width(), Some(256));
    assert_eq!(loaded.input_width(), 6);

    let mut adapter = FlappyFeaturesV1::default();
    let first: Vec<f32> = (0..256)
        .map(|i| if i % 7 < 3 { 1.0 } else { 0.0 })
        .collect();
    let second: Vec<f32> = (0..256)
        .map(|i| if (i + 5) % 11 < 4 { 1.0 } else { 0.0 })
        .collect();
    adapter.reset(&first).expect("reset succeeds");
    let features = adapter.observe(&second).expect("observe succeeds");
    let action = loaded.act(&features).expect("act succeeds");
    let logits = independent_forward(&weights, &features, hidden, 2);
    let expected_action = logits
        .iter()
        .enumerate()
        .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
        .expect("max_by succeeds")
        .0 as f32;
    assert_eq!(action, vec![expected_action]);
    assert!(
        loaded.act(&second).is_err(),
        "raw pixels must not reach the MLP"
    );

    let mut config = oniro::RunConfig::default();
    config.train.algo = "ppo".into();
    config.train.env = "flappy".into();
    config.ppo.hidden = hidden;
    loaded
        .watch_for_config(&config)
        .expect("watch_for_config succeeds");
    loaded
        .warm_start_for_config(&config)
        .expect("warm_start_for_config succeeds");
}

#[test]
fn flappy_v1_loader_refuses_unknown_mismatched_and_legacy_adapters() {
    let (weights, base) = flappy_v1_policy_fixture();
    let rejects = |manifest: &Value| {
        LoadedPolicy::from_bytes(
            &serde_json::to_vec(manifest).expect("to_vec succeeds"),
            &weights,
        )
        .is_err()
    };

    let mut unknown = base.clone();
    unknown["preprocessing"]["id"] = serde_json::json!("gymnasium.flappy_pixels_v2");
    assert!(rejects(&unknown), "unknown adapter must fail");

    let mut mismatched = base.clone();
    mismatched["preprocessing"]["raw_input"] = serde_json::json!(255);
    assert!(rejects(&mismatched), "wrong raw width must fail");
    let mut mismatched = base.clone();
    mismatched["preprocessing"]["model_input"] = serde_json::json!(5);
    assert!(rejects(&mismatched), "wrong model width must fail");

    let mut missing = base.clone();
    missing
        .as_object_mut()
        .expect("as_object_mut succeeds")
        .remove("preprocessing");
    assert!(rejects(&missing), "missing adapter must fail");

    let mut legacy_flappy = base.clone();
    legacy_flappy["schema"] = serde_json::json!("oniro.policy/0-draft");
    legacy_flappy
        .as_object_mut()
        .expect("as_object_mut succeeds")
        .remove("preprocessing");
    assert!(rejects(&legacy_flappy), "legacy Flappy policy must fail");

    let mut legacy_adapter = base.clone();
    legacy_adapter["schema"] = serde_json::json!("oniro.policy/0-draft");
    legacy_adapter["env_id"] = serde_json::json!("rs/classic_control/cart_pole");
    assert!(rejects(&legacy_adapter), "v0 adapter metadata must fail");

    let mut wrong_environment = base;
    wrong_environment["env_id"] = serde_json::json!("rs/classic_control/cart_pole");
    assert!(
        rejects(&wrong_environment),
        "v1 adapter on another env must fail"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Checks two export formats against reconstructed actors and native Flappy histories."
)]
fn categorical_sac_mountaincar_and_flappy_export_checkpoint_temporal_reset_parity() {
    use burn::store::{ModuleSnapshot, SafetensorsStore};
    use gymnasium::Env;
    let _guard = FIXTURE_GUARD.lock();
    let device = Device::flex();
    for (env, input, output, schema) in [
        ("mountaincar", 2, 3, "oniro.policy/0-draft"),
        ("flappy", 6, 2, "oniro.policy/1-draft"),
    ] {
        let run = tempfile::tempdir().expect("tempdir succeeds");
        let out = tempfile::tempdir().expect("tempdir succeeds");
        fs::create_dir(run.path().join("checkpoints")).expect("create_dir succeeds");
        let mut config = oniro::RunConfig::default();
        config.train.algo = "sac".into();
        config.train.env = env.into();
        config.run.tier = oniro::Tier::Cpu;
        config.sac.hidden = 8;
        config.run.seed = 2705;
        let mut tensors = BTreeMap::new();
        add_mlp(&mut tensors, "", input, 8, output, 8117);
        let policy = encode_tensors(tensors);
        let mut meta = serde_json::from_slice::<Value>(
            &fs::read(fixture_dir(Family::SacDiscrete).join("checkpoints/meta.json"))
                .expect("read succeeds"),
        )
        .expect("from_slice succeeds");
        meta["env"] = serde_json::json!(env);
        meta["obs_layout_fingerprint"] = serde_json::json!(state_layout_fingerprint(input));
        let meta = serde_json::to_vec(&meta).expect("to_vec succeeds");
        fs::write(
            run.path().join("config.toml"),
            toml::to_string(&config).expect("to_string succeeds"),
        )
        .expect("write succeeds");
        fs::write(run.path().join("checkpoints/meta.json"), &meta).expect("write succeeds");
        fs::write(run.path().join("checkpoints/policy.safetensors"), &policy)
            .expect("write succeeds");
        write_manifest(run.path(), Family::SacDiscrete, &config, &meta, &policy);
        let exported = policy_export::export_policy(
            run.path(),
            out.path(),
            ExportOptions {
                solve_bar: Some(if env == "flappy" { 450.0 } else { -110.0 }),
                ..Default::default()
            },
        )
        .expect("export_policy succeeds");
        let manifest = fs::read(exported.manifest_path()).expect("read succeeds");
        let weights = fs::read(exported.weights_path()).expect("read succeeds");
        assert_eq!(
            serde_json::from_slice::<Value>(&manifest).expect("from_slice succeeds")["schema"],
            schema
        );
        let loaded = LoadedPolicy::from_bytes(&manifest, &weights)
            .expect("LoadedPolicy::from_bytes succeeds");
        let mut actor = CheckpointActor::new(input, 8, output, &device);
        let mut store = SafetensorsStore::from_bytes(Some(policy));
        actor.load_from(&mut store).expect("load_from succeeds");
        // The loader's warm-start namespace must also reconstruct the bare categorical actor.
        let mut reconstructed = CheckpointActor::new(input, 8, output, &device);
        let mut store = SafetensorsStore::from_bytes(Some(
            loaded
                .warm_start_for_config(&config)
                .expect("warm_start_for_config succeeds")
                .to_vec(),
        ));
        reconstructed
            .load_from(&mut store)
            .expect("load_from succeeds");
        let parity = |obs: &[f32]| {
            let t = Tensor::<2>::from_data(TensorData::new(obs.to_vec(), [1, input]), &device);
            let logits = actor
                .forward(t.clone())
                .into_data()
                .try_to_vec::<f32>()
                .expect("try_to_vec succeeds");
            assert_eq!(
                logits,
                reconstructed
                    .forward(t)
                    .into_data()
                    .try_to_vec::<f32>()
                    .expect("try_to_vec succeeds")
            );
            for (expected, portable) in logits
                .iter()
                .zip(independent_forward(&weights, obs, 8, output))
            {
                assert!((expected - portable).abs() < 1e-6);
            }
            let action = logits
                .iter()
                .enumerate()
                .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
                .expect("max_by succeeds")
                .0;
            assert_eq!(loaded.act(obs).expect("act succeeds"), vec![action as f32]);
            action
        };
        if env == "mountaincar" {
            parity(&[-0.5, 0.01]);
            continue;
        }
        assert_eq!(
            loaded.preprocessing(),
            Some(PolicyPreprocessing::FlappyPixelsV1)
        );
        assert_eq!(loaded.raw_input_width(), Some(256));
        assert_eq!(loaded.input_width(), 6);
        let mut adapter = FlappyFeaturesV1::default();
        for seed in [7, 11, 7] {
            let mut raw = FlappyEnv::new(FlappyConfig::default().with_seed(seed))
                .expect("FlappyEnv::new succeeds");
            let mut managed = FlappyEnv::new(FlappyConfig::default().with_seed(seed))
                .expect("FlappyEnv::new succeeds");
            let mut fresh_adapter = FlappyFeaturesV1::default();
            let reset = raw.reset().expect("reset succeeds");
            let mut features = adapter
                .reset(
                    reset
                        .observation
                        .as_slice_memory_order()
                        .expect("as_slice_memory_order succeeds"),
                )
                .expect("reset succeeds")
                .to_vec();
            let fresh_reset = managed.reset().expect("reset succeeds");
            assert_eq!(
                features,
                fresh_adapter
                    .reset(
                        fresh_reset
                            .observation
                            .as_slice_memory_order()
                            .expect("as_slice_memory_order succeeds")
                    )
                    .expect("reset succeeds")
            );
            for _ in 0..30 {
                let action = parity(&features);
                let step = raw
                    .step(FlappyEnv::action(action).expect("FlappyEnv::action succeeds"))
                    .expect("step succeeds");
                let managed_step = managed
                    .step(FlappyEnv::action(action).expect("FlappyEnv::action succeeds"))
                    .expect("step succeeds");
                features = adapter
                    .observe(
                        step.observation
                            .as_slice_memory_order()
                            .expect("as_slice_memory_order succeeds"),
                    )
                    .expect("observe succeeds")
                    .to_vec();
                assert_eq!(
                    features,
                    fresh_adapter
                        .observe(
                            managed_step
                                .observation
                                .as_slice_memory_order()
                                .expect("as_slice_memory_order succeeds")
                        )
                        .expect("observe succeeds")
                );
                assert_eq!(step.reward, managed_step.reward);
                assert_eq!(step.terminated, managed_step.terminated);
                if step.terminated || step.truncated {
                    break;
                }
            }
        }
    }
}
