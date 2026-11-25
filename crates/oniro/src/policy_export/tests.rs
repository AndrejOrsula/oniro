use crate::environment_metadata::EnvKind;
use crate::policy_export::{
    ExportTensor, POLICY_ENV_ROUTES, POLICY_TENSOR_PARSE_COUNT, PolicyActivation, PolicyCost,
    PolicyManifestContract, PolicyPreprocessing,
};
use crate::{
    LoadedPolicy, OniroError, PolicyShape, RunConfig, algo_env, environment_metadata,
    policy_export, q_learning, run_metadata,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// Create a zero-filled export tensor with the exact payload length the fixture requests.
#[must_use]
fn zeroed_tensor(shape: Vec<usize>, byte_count: usize) -> ExportTensor {
    ExportTensor {
        shape,
        bytes: vec![0; byte_count],
    }
}

#[test]
fn actor_cost_counts_only_the_two_policy_layers() {
    let cost = policy_export::estimate_policy_cost(&RunConfig::default())
        .expect("default REINFORCE actor");
    assert_eq!(cost.parameters, 450); // 4×64 + 64 + 64×2 + 2
    assert_eq!(cost.multiply_adds, 384); // 4×64 + 64×2
    assert_eq!(cost.bytes, 1800);
}

#[test]
fn producer_keeps_draft_zero_contract_and_marks_flappy_v1() {
    assert_eq!(
        policy_export::policy_manifest_contract("rs/classic_control/cart_pole", "reinforce"),
        PolicyManifestContract {
            schema: "oniro.policy/0-draft",
            preprocessing: None
        }
    );
    assert_eq!(
        policy_export::policy_manifest_contract("rs/classic_control/flappy", "ppo"),
        PolicyManifestContract {
            schema: "oniro.policy/1-draft",
            preprocessing: Some(json!({
                "id":"gymnasium.flappy_pixels_v1",
                "raw_input":256,
                "model_input":6
            }))
        }
    );
}

#[must_use]
fn taxi_manifest(weights: &[u8]) -> Value {
    json!({
        "schema":"oniro.policy/2-draft",
        "env_id":"rs/toy_text/taxi",
        "family":"q_learning",
        "weights":"taxi.safetensors",
        "weights_sha256":run_metadata::lower_hex(&Sha256::digest(weights)),
        "weight_layout":"in_out",
        "layers":[
            {"weight":"fc1.weight","bias":"fc1.bias","activation":"none"},
            {"weight":"fc2.weight","bias":"fc2.bias","activation":"none"}
        ],
        "preprocessing":{"id":"gymnasium.taxi_one_hot_v1","raw_input":4,"model_input":500},
        "obs_norm":null,
        "action_rule":"argmax",
        "cost":{"parameters":3048,"multiply_adds":3036,"bytes":12192},
        "provenance":{"held_out_return":1.0,"eval_seeds":[7],"solve_bar":0.0}
    })
}

#[must_use]
fn encode_taxi_checkpoint(table: &[f32], shape: [usize; 2]) -> Vec<u8> {
    let mut header = serde_json::to_vec(&json!({
        "q_table":{"dtype":"F32","shape":shape,"data_offsets":[0,table.len()*4]}
    }))
    .expect("to_vec succeeds");
    while !header.len().is_multiple_of(8) {
        header.push(b' ');
    }
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&header);
    for value in table {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

#[test]
#[expect(
    clippy::cast_sign_loss,
    reason = "The CartPole fixture supplies nonnegative sampled discrete actions; float-to-usize retains Rust's saturating conversion semantics."
)]
fn taxi_q_actor_round_trips_all_values_and_preserves_negative_q_values() {
    let table = (0..500 * 6)
        .map(|index| -((index % 37) as f32) - 0.25)
        .collect::<Vec<_>>();
    let mut table = table;
    table[..6].copy_from_slice(&[-5.0, -4.0, -3.0, -2.0, -1.0, -6.0]);
    let weights = policy_export::encode_safetensors(
        &policy_export::taxi_q_table_tensors(&table).expect("taxi_q_table_tensors succeeds"),
    )
    .expect("encode_safetensors succeeds");
    let manifest = taxi_manifest(&weights);
    let loaded = LoadedPolicy::from_bytes(
        &serde_json::to_vec(&manifest).expect("to_vec succeeds"),
        &weights,
    )
    .expect("LoadedPolicy::from_bytes succeeds");
    assert_eq!(
        (
            loaded.env_id(),
            loaded.family(),
            loaded.input_width(),
            loaded.output_width()
        ),
        ("rs/toy_text/taxi", "q_learning", 500, 6)
    );
    assert_eq!(
        loaded.preprocessing(),
        Some(PolicyPreprocessing::TaxiOneHotV1)
    );
    assert_eq!(loaded.raw_input_width(), Some(4));
    loaded
        .warm_start_weights(
            "q_learning",
            "rs/toy_text/taxi",
            PolicyShape {
                input: 500,
                hidden: 6,
                output: 6,
            },
        )
        .expect_err("warm_start_weights is refused");
    let watch_config = RunConfig {
        train: crate::TrainSection {
            algo: "q_learning".into(),
            env: "taxi".into(),
            ..Default::default()
        },
        ..Default::default()
    };
    assert!(loaded.watch_for_config(&watch_config).is_err());
    let tensors = policy_export::parse_policy_tensors(&weights, 500, 6)
        .expect("parse_policy_tensors succeeds");
    let encoded = tensors["fc1.weight"]
        .bytes
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("the conversion fits")))
        .collect::<Vec<_>>();
    assert_eq!(
        encoded, table,
        "all 500 by 6 q values retain exact F32 bits"
    );
    let identity = tensors["fc2.weight"]
        .bytes
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("the conversion fits")))
        .collect::<Vec<_>>();
    assert_eq!(
        identity,
        (0..36)
            .map(|index| if index / 6 == index % 6 { 1.0 } else { 0.0 })
            .collect::<Vec<_>>()
    );
    for bias in ["fc1.bias", "fc2.bias"] {
        assert!(
            tensors[bias]
                .bytes
                .chunks_exact(4)
                .all(
                    |bytes| f32::from_le_bytes(bytes.try_into().expect("the conversion fits"))
                        == 0.0
                )
        );
    }
    for state in 0..500 {
        let mut input = vec![0.0; 500];
        input[state] = 1.0;
        let action = loaded.act(&input).expect("act succeeds")[0] as usize;
        let row = &table[state * 6..state * 6 + 6];
        let expected = row
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
            .expect("max_by succeeds")
            .0;
        assert_eq!(action, expected, "state {state}");
    }
    let mut first_state = vec![0.0; 500];
    first_state[0] = 1.0;
    assert_eq!(loaded.act(&first_state).expect("act succeeds"), vec![4.0]);
    loaded.act(&[-1.0; 500]).expect_err("act is refused");
    loaded.act(&[0.0; 4]).expect_err("act is refused");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one sequential scenario; each expectation states its reason on its own line"
)]
fn taxi_checkpoint_and_v2_contract_reject_corruption() {
    let table = vec![-1.0_f32; 500 * 6];
    let parsed = q_learning::decode_taxi_q_table(&encode_taxi_checkpoint(&table, [500, 6]))
        .expect("decode_taxi_q_table succeeds");
    assert_eq!(parsed.as_slice(), table);
    q_learning::decode_taxi_q_table(&encode_taxi_checkpoint(&table, [499, 6]))
        .expect_err("decode_taxi_q_table is refused");
    let mut nonfinite = table.clone();
    nonfinite[17] = f32::NAN;
    q_learning::decode_taxi_q_table(&encode_taxi_checkpoint(&nonfinite, [500, 6]))
        .expect_err("decode_taxi_q_table is refused");
    policy_export::taxi_q_table_tensors(&table[..table.len() - 1])
        .expect_err("taxi_q_table_tensors is refused");

    let weights = policy_export::encode_safetensors(
        &policy_export::taxi_q_table_tensors(&table).expect("taxi_q_table_tensors succeeds"),
    )
    .expect("encode_safetensors succeeds");
    let manifest = taxi_manifest(&weights);
    LoadedPolicy::from_bytes(
        &serde_json::to_vec(&manifest).expect("to_vec succeeds"),
        &weights,
    )
    .expect("LoadedPolicy::from_bytes succeeds");
    for mutate in [
        json!({"id":"gymnasium.other_v1","raw_input":4,"model_input":500}),
        json!({"id":"gymnasium.taxi_one_hot_v1","raw_input":5,"model_input":500}),
    ] {
        let mut bad = manifest.clone();
        bad["preprocessing"] = mutate;
        LoadedPolicy::from_bytes(
            &serde_json::to_vec(&bad).expect("to_vec succeeds"),
            &weights,
        )
        .expect_err("LoadedPolicy::from_bytes is refused");
    }
    let mut bad = manifest.clone();
    bad["cost"]["bytes"] = json!(12191);
    LoadedPolicy::from_bytes(
        &serde_json::to_vec(&bad).expect("to_vec succeeds"),
        &weights,
    )
    .expect_err("LoadedPolicy::from_bytes is refused");
    let mut bad = manifest.clone();
    bad["obs_norm"] = json!({"mean":vec![0.0;500],"std":vec![1.0;500]});
    LoadedPolicy::from_bytes(
        &serde_json::to_vec(&bad).expect("to_vec succeeds"),
        &weights,
    )
    .expect_err("LoadedPolicy::from_bytes is refused");
    let mut bad = manifest.clone();
    bad["layers"][0]["activation"] = json!("relu");
    LoadedPolicy::from_bytes(
        &serde_json::to_vec(&bad).expect("to_vec succeeds"),
        &weights,
    )
    .expect_err("LoadedPolicy::from_bytes is refused");
    let mut bad = manifest;
    bad["family"] = json!("ppo");
    LoadedPolicy::from_bytes(
        &serde_json::to_vec(&bad).expect("to_vec succeeds"),
        &weights,
    )
    .expect_err("LoadedPolicy::from_bytes is refused");
    let mut bad = taxi_manifest(&weights);
    bad["env_id"] = json!("rs/classic_control/cart_pole");
    LoadedPolicy::from_bytes(
        &serde_json::to_vec(&bad).expect("to_vec succeeds"),
        &weights,
    )
    .expect_err("LoadedPolicy::from_bytes is refused");
    let wrong_hidden = policy_export::encode_safetensors(&BTreeMap::from([
        (
            "fc1.weight".into(),
            zeroed_tensor(vec![500, 7], 500 * 7 * 4),
        ),
        ("fc1.bias".into(), zeroed_tensor(vec![7], 7 * 4)),
        ("fc2.weight".into(), zeroed_tensor(vec![7, 6], 7 * 6 * 4)),
        ("fc2.bias".into(), zeroed_tensor(vec![6], 6 * 4)),
    ]))
    .expect("encode_safetensors succeeds");
    LoadedPolicy::from_bytes(
        &serde_json::to_vec(&taxi_manifest(&wrong_hidden)).expect("to_vec succeeds"),
        &wrong_hidden,
    )
    .expect_err("LoadedPolicy::from_bytes is refused");
    let mut nonzero_bias =
        policy_export::taxi_q_table_tensors(&table).expect("taxi_q_table_tensors succeeds");
    nonzero_bias
        .get_mut("fc1.bias")
        .expect("get_mut succeeds")
        .bytes[0..4]
        .copy_from_slice(&1.0_f32.to_le_bytes());
    let nonzero_bias =
        policy_export::encode_safetensors(&nonzero_bias).expect("encode_safetensors succeeds");
    LoadedPolicy::from_bytes(
        &serde_json::to_vec(&taxi_manifest(&nonzero_bias)).expect("to_vec succeeds"),
        &nonzero_bias,
    )
    .expect_err("LoadedPolicy::from_bytes is refused");
    for (index, value) in [(1, 0.5_f32), (0, 0.0_f32)] {
        let mut non_identity =
            policy_export::taxi_q_table_tensors(&table).expect("taxi_q_table_tensors succeeds");
        let bytes = &mut non_identity
            .get_mut("fc2.weight")
            .expect("get_mut succeeds")
            .bytes;
        bytes[index * 4..index * 4 + 4].copy_from_slice(&value.to_le_bytes());
        let non_identity =
            policy_export::encode_safetensors(&non_identity).expect("encode_safetensors succeeds");
        let manifest = taxi_manifest(&non_identity);
        LoadedPolicy::from_bytes(
            &serde_json::to_vec(&manifest).expect("to_vec succeeds"),
            &non_identity,
        )
        .expect_err("LoadedPolicy::from_bytes is refused");
    }
    let mut corrupted = weights.clone();
    *corrupted.last_mut().expect("last_mut succeeds") ^= 1;
    LoadedPolicy::from_bytes(
        &serde_json::to_vec(&taxi_manifest(&weights)).expect("to_vec succeeds"),
        &corrupted,
    )
    .expect_err("LoadedPolicy::from_bytes is refused");
}

#[test]
fn new_policy_environments_have_canonical_ids_and_actor_costs() {
    let environments = vec![(
        "taxi",
        "ppo",
        "rs/toy_text/taxi",
        PolicyCost {
            parameters: 94,
            multiply_adds: 80,
            bytes: 376,
        },
    )];
    #[cfg(feature = "gymnasium_rapier")]
    let environments = {
        let mut environments = environments;
        environments.extend([
            (
                "lander",
                "ppo",
                "rs/physics/lander",
                PolicyCost {
                    parameters: 116,
                    multiply_adds: 104,
                    bytes: 464,
                },
            ),
            (
                "pusher",
                "sac",
                "rs/physics/pusher",
                PolicyCost {
                    parameters: 124,
                    multiply_adds: 112,
                    bytes: 496,
                },
            ),
        ]);
        environments
    };
    for (env, family, env_id, expected_cost) in environments {
        assert_eq!(
            policy_export::canonical_env_id(env, family).expect("canonical_env_id succeeds"),
            env_id
        );
        assert_eq!(
            policy_export::canonical_policy_env_id(env).expect("canonical_policy_env_id succeeds"),
            env_id
        );

        let mut config = RunConfig::default();
        config.train.env = env.into();
        config.train.algo = family.into();
        if family == "sac" {
            config.sac.hidden = 8;
        } else {
            config.ppo.hidden = 8;
        }
        let cost = policy_export::estimate_policy_cost(&config)
            .unwrap_or_else(|error| panic!("{family}/{env} actor cost: {error}"));
        assert_eq!(cost, expected_cost, "{family}/{env}");

        let mut alternative = config.clone();
        alternative.train.algo = if family == "sac" { "ppo" } else { "sac" }.into();
        alternative.sac.hidden = 8;
        alternative.ppo.hidden = 8;
        if environment_metadata::env_spec(env)
            .expect("env_spec succeeds")
            .kind
            == EnvKind::Discrete
        {
            assert_eq!(
                policy_export::estimate_policy_cost(&alternative)
                    .expect("estimate_policy_cost succeeds"),
                expected_cost
            );
        } else {
            assert!(matches!(
                policy_export::estimate_policy_cost(&alternative),
                Err(OniroError::PolicyNotExportable { reason, .. })
                    if reason.contains("family/action-space combination")
            ));
        }
    }
}

#[test]
fn unknown_policy_environment_ids_keep_typed_refusals() {
    assert!(matches!(
        policy_export::canonical_env_id("unknown", "ppo"),
        Err(OniroError::PolicyNotExportable { .. })
    ));
    assert!(matches!(
        policy_export::canonical_policy_env_id("unknown"),
        Err(OniroError::ArtifactCompatibility(message))
            if message.contains("unsupported policy environment")
    ));
}

#[test]
fn policy_bytes_loader_checks_manifest_digest_and_tensor_shapes() {
    let tensors = BTreeMap::from([
        ("fc1.bias".into(), zeroed_tensor(vec![2], 8)),
        ("fc1.weight".into(), zeroed_tensor(vec![4, 2], 32)),
        ("fc2.bias".into(), zeroed_tensor(vec![2], 8)),
        ("fc2.weight".into(), zeroed_tensor(vec![2, 2], 16)),
    ]);
    let weights = policy_export::encode_safetensors(&tensors).expect("encode_safetensors succeeds");
    let manifest = json!({
        "schema":"oniro.policy/0-draft", "env_id":"rs/classic_control/cart_pole",
        "family":"reinforce", "weights":"policy.safetensors",
        "weights_sha256":run_metadata::lower_hex(&Sha256::digest(&weights)),
        "weight_layout":"in_out", "action_rule":"argmax",
        "layers":[{"weight":"fc1.weight","bias":"fc1.bias","activation":"relu"},
            {"weight":"fc2.weight","bias":"fc2.bias","activation":"none"}]
    });
    let bytes = serde_json::to_vec(&manifest).expect("to_vec succeeds");
    let loaded = policy_export::validate_policy_bytes(&bytes, &weights)
        .expect("validate_policy_bytes succeeds");
    assert_eq!(
        (loaded.env_id.as_str(), loaded.family.as_str()),
        ("rs/classic_control/cart_pole", "reinforce")
    );
    assert_eq!((loaded.input, loaded.hidden, loaded.output), (4, 2, 2));
    loaded
        .warm_start_weights(
            "reinforce",
            loaded.env_id(),
            PolicyShape {
                input: 4,
                hidden: 2,
                output: 2,
            },
        )
        .expect("warm_start_weights succeeds");
    assert!(matches!(
        loaded.warm_start_weights(
            "ppo",
            loaded.env_id(),
            PolicyShape {
                input: 4,
                hidden: 2,
                output: 2
            }
        ),
        Err(OniroError::ArtifactCompatibility(_))
    ));
    assert!(matches!(
        loaded.warm_start_weights(
            "reinforce",
            loaded.env_id(),
            PolicyShape {
                input: 4,
                hidden: 3,
                output: 2
            }
        ),
        Err(OniroError::ArtifactCompatibility(_))
    ));

    let mut tampered = weights;
    *tampered.last_mut().expect("last_mut succeeds") ^= 1;
    policy_export::validate_policy_bytes(&bytes, &tampered)
        .expect_err("validate_policy_bytes is refused");

    let bad = BTreeMap::from([
        ("fc1.bias".into(), zeroed_tensor(vec![2], 8)),
        ("fc1.weight".into(), zeroed_tensor(vec![4, 2], 32)),
        ("fc2.bias".into(), zeroed_tensor(vec![2], 8)),
        ("fc2.weight".into(), zeroed_tensor(vec![2, 3], 24)),
    ]);
    let bad_weights = policy_export::encode_safetensors(&bad).expect("encode_safetensors succeeds");
    let mut bad_manifest = manifest;
    bad_manifest["weights_sha256"] = json!(run_metadata::lower_hex(&Sha256::digest(&bad_weights)));
    policy_export::validate_policy_bytes(
        &serde_json::to_vec(&bad_manifest).expect("to_vec succeeds"),
        &bad_weights,
    )
    .expect_err("validate_policy_bytes is refused");
}

#[test]
fn policy_bytes_loader_rejects_non_object_provenance() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/policy_export/reinforce_discrete");
    let mut manifest: Value = serde_json::from_slice(
        &fs::read(dir.join("reinforce_discrete.policy.json")).expect("read succeeds"),
    )
    .expect("from_slice succeeds");
    let weights = fs::read(dir.join("reinforce_discrete.safetensors")).expect("read succeeds");
    manifest["provenance"] = json!("bad");
    assert!(matches!(
        LoadedPolicy::from_bytes(
            &serde_json::to_vec(&manifest).expect("to_vec succeeds"),
            &weights
        ),
        Err(OniroError::ArtifactCompatibility(_))
    ));
}

/// The former forward pass, which re-parsed the weights: normalize into a `Vec`, then fold
/// each input-to-hidden and hidden-to-output dot product in the same left-to-right order.
#[must_use]
fn reference_logits(loaded: &LoadedPolicy, weights: &[u8], observation: &[f32]) -> Vec<f32> {
    let normalized = observation
        .iter()
        .enumerate()
        .map(|(i, value)| {
            let normalized = (*value - loaded.obs_mean[i]) / loaded.obs_std[i];
            loaded
                .obs_clip
                .map_or(normalized, |clip| normalized.clamp(-clip, clip))
        })
        .collect::<Vec<_>>();
    let tensors = policy_export::parse_policy_tensors(weights, loaded.input, loaded.output)
        .expect("test fixture operation succeeds");
    let decode = |name: &str| {
        tensors[name]
            .bytes
            .chunks_exact(4)
            .map(|bytes| {
                f32::from_le_bytes(bytes.try_into().expect("test fixture operation succeeds"))
            })
            .collect::<Vec<_>>()
    };
    let (w1, b1, w2, b2) = (
        decode("fc1.weight"),
        decode("fc1.bias"),
        decode("fc2.weight"),
        decode("fc2.bias"),
    );
    let hidden = (0..loaded.hidden)
        .map(|h| {
            let sum = normalized
                .iter()
                .enumerate()
                .fold(b1[h], |sum, (i, value)| {
                    sum + value * w1[i * loaded.hidden + h]
                });
            match loaded.hidden_activation {
                PolicyActivation::None => sum,
                PolicyActivation::Relu => sum.max(0.0),
            }
        })
        .collect::<Vec<_>>();
    (0..loaded.output)
        .map(|o| {
            hidden.iter().enumerate().fold(b2[o], |sum, (h, value)| {
                sum + value * w2[h * loaded.output + o]
            })
        })
        .collect()
}

#[test]
fn loaded_policy_parses_layers_once_and_keeps_forward_bits() {
    let dir =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/policy_export/sac_continuous");
    let mut manifest: Value = serde_json::from_slice(
        &fs::read(dir.join("sac_continuous.policy.json")).expect("read succeeds"),
    )
    .expect("from_slice succeeds");
    let source_weights = fs::read(dir.join("sac_continuous.safetensors")).expect("read succeeds");
    let source_tensors = policy_export::parse_policy_tensors(&source_weights, 3, 2)
        .expect("parse_policy_tensors succeeds");
    let mut tensors = BTreeMap::new();
    for (tensor_index, (name, ExportTensor { shape, bytes: data })) in
        source_tensors.into_iter().enumerate()
    {
        let mut seeded = data;
        for (index, word) in seeded.chunks_exact_mut(4).enumerate() {
            let seed_value = ((index * 37 + tensor_index * 19 + 11) % 97) as f32;
            word.copy_from_slice(&((seed_value - 48.0) / 97.0).to_le_bytes());
        }
        tensors.insert(
            name,
            ExportTensor {
                shape,
                bytes: seeded,
            },
        );
    }
    let weights = policy_export::encode_safetensors(&tensors).expect("encode_safetensors succeeds");
    manifest["weights_sha256"] = json!(run_metadata::lower_hex(&Sha256::digest(&weights)));
    let loaded = LoadedPolicy::from_bytes(
        &serde_json::to_vec(&manifest).expect("to_vec succeeds"),
        &weights,
    )
    .expect("LoadedPolicy::from_bytes succeeds");

    let observation = [0.125_f32, -0.25, 0.5];
    assert!(
        loaded.continuous,
        "the SAC fixture exercises the tanh-mean action rule"
    );
    let logits = reference_logits(&loaded, &weights, &observation);
    let reference = logits[..loaded.output / 2]
        .iter()
        .enumerate()
        .map(|(i, value)| {
            let half = 0.5 * (loaded.action_high[i] - loaded.action_low[i]);
            let mid = 0.5 * (loaded.action_high[i] + loaded.action_low[i]);
            mid + half * value.tanh()
        })
        .collect::<Vec<_>>();

    let parses_before = POLICY_TENSOR_PARSE_COUNT.with(Cell::get);
    for _ in 0..3 {
        let actual = loaded.act(&observation).expect("act succeeds");
        assert_eq!(
            actual
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            reference
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }
    let parses_after = POLICY_TENSOR_PARSE_COUNT.with(Cell::get);
    assert_eq!(
        parses_after, parses_before,
        "act must not parse tensor bytes"
    );
}

#[test]
fn categorical_sac_greedy_ties_include_signed_zero() {
    let dir =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/policy_export/sac_discrete");
    let mut loaded = LoadedPolicy::from_bytes(
        &fs::read(dir.join("sac_discrete.policy.json")).expect("read succeeds"),
        &fs::read(dir.join("sac_discrete.safetensors")).expect("read succeeds"),
    )
    .expect("LoadedPolicy::from_bytes succeeds");
    loaded.layers.fc1_weight.fill(0.0);
    loaded.layers.fc1_bias.fill(1.0);
    loaded.layers.fc2_bias = vec![-0.0, 0.0];
    for row in loaded.layers.fc2_weight.chunks_exact_mut(2) {
        row.copy_from_slice(&[-0.0, 0.0]);
    }
    assert_eq!(loaded.act(&[0.0; 4]).expect("act succeeds"), vec![0.0]);
}

/// Read the fixture's `f32` array at `key`.
#[must_use]
fn golden_f32s(golden: &Value, key: &str) -> Vec<f32> {
    golden[key]
        .as_array()
        .expect("the value is an array")
        .iter()
        .map(|value| value.as_f64().expect("the value is a number") as f32)
        .collect()
}

#[test]
fn policy_bytes_loader_accepts_existing_cpu_golden_exports() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/policy_export");
    for (family, env) in [
        ("ppo_discrete", "cartpole"),
        ("reinforce_discrete", "cartpole"),
        ("sac_continuous", "pendulum"),
    ] {
        let dir = fixtures.join(family);
        let manifest = fs::read(dir.join(format!("{family}.policy.json"))).expect("read succeeds");
        let weights = fs::read(dir.join(format!("{family}.safetensors"))).expect("read succeeds");
        let golden: Value =
            serde_json::from_slice(&fs::read(dir.join("golden.json")).expect("read succeeds"))
                .expect("from_slice succeeds");
        let validated = LoadedPolicy::from_bytes(&manifest, &weights)
            .expect("LoadedPolicy::from_bytes succeeds");
        assert_eq!(
            validated.family,
            if family.starts_with("ppo") {
                "ppo"
            } else if family.starts_with("reinforce") {
                "reinforce"
            } else {
                "sac"
            }
        );
        assert_eq!(
            validated.env_id,
            policy_export::canonical_env_id(env, &validated.family)
                .expect("canonical_env_id succeeds")
        );
        assert_eq!(
            golden.get("weights_sha256").and_then(Value::as_str),
            Some(run_metadata::lower_hex(&Sha256::digest(&weights)).as_str())
        );
        let observation = golden_f32s(&golden, "observation");
        let action = validated.act(&observation).expect("act succeeds");
        let expected_action = golden_f32s(&golden, "greedy_actions");
        assert_eq!(action.len(), expected_action.len());
        for (actual, expected) in action.iter().zip(expected_action) {
            assert!(
                (actual - expected).abs() <= 1e-6,
                "{family} greedy action drift: {actual} != {expected}"
            );
        }
        let tensors =
            policy_export::parse_policy_tensors(&weights, validated.input, validated.output)
                .expect("parse_policy_tensors succeeds");
        let read = |name: &str| {
            tensors[name]
                .bytes
                .chunks_exact(4)
                .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("the conversion fits")))
                .collect::<Vec<_>>()
        };
        let (w1, b1, w2, b2) = (
            read("fc1.weight"),
            read("fc1.bias"),
            read("fc2.weight"),
            read("fc2.bias"),
        );
        let hidden = (0..validated.hidden)
            .map(|h| {
                (b1[h]
                    + observation
                        .iter()
                        .enumerate()
                        .map(|(i, x)| x * w1[i * validated.hidden + h])
                        .sum::<f32>())
                .max(0.0)
            })
            .collect::<Vec<_>>();
        let output = (0..validated.output)
            .map(|o| {
                b2[o]
                    + hidden
                        .iter()
                        .enumerate()
                        .map(|(h, x)| x * w2[h * validated.output + o])
                        .sum::<f32>()
            })
            .collect::<Vec<_>>();
        let expected = golden_f32s(&golden, "actor_output");
        assert_eq!(output.len(), expected.len());
        for (actual, expected) in output.iter().zip(expected) {
            assert!(
                (actual - expected).abs() <= 1e-6,
                "{family} output drift: {actual} != {expected}"
            );
        }
    }
}

#[test]
fn model_based_families_are_typed_as_not_exportable() {
    let config = RunConfig {
        train: crate::TrainSection {
            algo: "dreamer".into(),
            ..Default::default()
        },
        ..Default::default()
    };
    let error =
        policy_export::estimate_policy_cost(&config).expect_err("Dreamer needs its world model");
    assert!(matches!(
        error,
        OniroError::PolicyNotExportable { family, reason }
            if family == "dreamer" && reason.contains("unsupported")
    ));
}

#[test]
fn pixel_policy_cost_refuses_vector_mlp_estimates() {
    let mut config = RunConfig::default();
    config.train.pixel = Some(16);
    let error =
        policy_export::estimate_policy_cost(&config).expect_err("pixel policy uses a conv encoder");
    assert!(matches!(
        error,
        OniroError::PolicyNotExportable { family, reason }
            if family == "reinforce" && reason.contains("pixel")
    ));
}

#[test]
fn held_out_export_provenance_requires_unique_nonempty_seeds() {
    assert!(matches!(
        policy_export::validate_provenance(Some(1.0), None, 0.0),
        Err(OniroError::InvalidConfig(message)) if message.contains("at least one")
    ));
    assert!(matches!(
        policy_export::validate_provenance(Some(1.0), Some(&[]), 0.0),
        Err(OniroError::InvalidConfig(message)) if message.contains("at least one")
    ));
    assert!(matches!(
        policy_export::validate_provenance(Some(1.0), Some(&[4, 4]), 0.0),
        Err(OniroError::InvalidConfig(message)) if message.contains("unique")
    ));
    policy_export::validate_provenance(Some(1.0), Some(&[4, 5]), 0.0)
        .expect("validate_provenance succeeds");
}

#[test]
fn held_out_export_provenance_rejects_nonfinite_values_as_config_errors() {
    for (held_out_return, solve_bar) in [
        (Some(f64::NAN), 0.0),
        (Some(f64::INFINITY), 0.0),
        (Some(1.0), f64::NEG_INFINITY),
    ] {
        assert!(matches!(
            policy_export::validate_provenance(held_out_return, Some(&[4]), solve_bar),
            Err(OniroError::InvalidConfig(message)) if message.contains("finite")
        ));
    }
}

#[test]
fn held_out_export_can_omit_source_provenance() {
    policy_export::validate_provenance(Some(1.0), Some(&[4]), 0.0)
        .expect("validate_provenance succeeds");
    policy_export::validate_source_provenance(None, None, None)
        .expect("validate_source_provenance succeeds");
}

#[test]
fn source_provenance_fields_are_each_optional_and_validated_when_present() {
    policy_export::validate_source_provenance(None, None, None)
        .expect("validate_source_provenance succeeds");
    policy_export::validate_source_provenance(
        Some(&"a".repeat(40)),
        Some(&"b".repeat(40)),
        Some(&"c".repeat(64)),
    )
    .expect("validate_source_provenance succeeds");
    policy_export::validate_source_provenance(Some(&"a".repeat(40)), None, None)
        .expect("a lone Oniro commit is valid");
    policy_export::validate_source_provenance(None, None, Some(&"c".repeat(64)))
        .expect("a lone report digest is valid");
    assert!(matches!(
        policy_export::validate_source_provenance(None, Some("not-a-commit"), None),
        Err(OniroError::InvalidConfig(message)) if message.contains("gymnasium_commit")
    ));
    assert!(matches!(
        policy_export::validate_source_provenance(
            Some("not-a-commit"),
            Some(&"b".repeat(40)),
            Some(&"c".repeat(64)),
        ),
        Err(OniroError::InvalidConfig(message)) if message.contains("oniro_commit")
    ));
    assert!(matches!(
        policy_export::validate_source_provenance(
            Some(&"a".repeat(40)),
            Some(&"b".repeat(40)),
            Some("bad-sha"),
        ),
        Err(OniroError::InvalidConfig(message)) if message.contains("report_sha256")
    ));
    assert!(matches!(
        policy_export::validate_source_provenance(
            Some(&"A".repeat(40)),
            Some(&"b".repeat(40)),
            Some(&"c".repeat(64)),
        ),
        Err(OniroError::InvalidConfig(message)) if message.contains("oniro_commit")
    ));
    assert!(matches!(
        policy_export::validate_source_provenance(
            Some(&"a".repeat(40)),
            Some(&"b".repeat(40)),
            Some(&"C".repeat(64)),
        ),
        Err(OniroError::InvalidConfig(message))
            if message.contains("report_sha256") && message.contains("lowercase")
    ));
    assert!(matches!(
        policy_export::validate_source_provenance(
            Some(&"a".repeat(64)),
            Some(&"b".repeat(40)),
            Some(&"c".repeat(64)),
        ),
        Err(OniroError::InvalidConfig(message)) if message.contains("oniro_commit")
    ));
}

/// The temporary sits beside its target, so it must not need a longer name than the target:
/// a name the filesystem accepts has to stay exportable.
#[test]
fn export_pair_publishes_a_name_at_the_filesystem_component_limit() {
    let dir = tempfile::tempdir().expect("tempdir succeeds");
    let weights = dir.path().join(format!("{}.safetensors", "w".repeat(243)));
    let manifest = dir.path().join(format!("{}.json", "w".repeat(250)));

    policy_export::write_export_pair(dir.path(), &weights, b"weights", &manifest, b"manifest")
        .expect("write_export_pair succeeds");

    assert_eq!(fs::read(weights).expect("read succeeds"), b"weights");
    assert_eq!(fs::read(manifest).expect("read succeeds"), b"manifest");
    assert_eq!(
        fs::read_dir(dir.path()).expect("read_dir succeeds").count(),
        2
    );
}

#[test]
fn export_pair_retries_temp_collisions_and_publishes_manifest_last() {
    let dir = tempfile::tempdir().expect("tempdir succeeds");
    let weights = dir.path().join("policy.safetensors");
    let manifest = dir.path().join("policy.json");
    let collision = dir.path().join("would-be-temp.tmp");
    fs::write(&collision, b"unowned").expect("write succeeds");

    let mut attempt_paths = Vec::new();
    let temp = policy_export::write_temp_with(&weights, b"weights", |attempt| {
        let path = if attempt == 0 {
            collision.clone()
        } else {
            dir.path().join(format!("candidate-{attempt}.tmp"))
        };
        attempt_paths.push(path.clone());
        Ok(path)
    })
    .expect("write_temp_with succeeds");

    assert_eq!(fs::read(&collision).expect("read succeeds"), b"unowned");
    assert_eq!(fs::read(&temp).expect("read succeeds"), b"weights");
    assert_eq!(attempt_paths.len(), 2);
    fs::remove_file(temp).expect("remove_file succeeds");

    policy_export::write_export_pair(dir.path(), &weights, b"weights", &manifest, b"manifest")
        .expect("write_export_pair succeeds");

    assert_eq!(fs::read(weights).expect("read succeeds"), b"weights");
    assert_eq!(fs::read(manifest).expect("read succeeds"), b"manifest");
    assert_eq!(fs::read(collision).expect("read succeeds"), b"unowned");
    assert_eq!(
        fs::read_dir(dir.path()).expect("read_dir succeeds").count(),
        3
    );
}

#[test]
fn export_pair_failure_leaves_manifest_as_mismatch_detector() {
    let dir = tempfile::tempdir().expect("tempdir succeeds");
    let weights = dir.path().join("policy.safetensors");
    let manifest = dir.path().join("policy.json");
    fs::write(&weights, b"old weights").expect("write succeeds");
    fs::create_dir(&manifest).expect("create_dir succeeds");

    assert!(
        policy_export::write_export_pair(
            dir.path(),
            &weights,
            b"new weights",
            &manifest,
            b"new manifest"
        )
        .is_err()
    );

    assert_eq!(fs::read(weights).expect("read succeeds"), b"new weights");
    assert!(manifest.is_dir());
    assert_eq!(
        fs::read_dir(dir.path()).expect("read_dir succeeds").count(),
        2
    );
}

#[test]
fn policy_option_identities_round_trip_and_refuse_mismatches() {
    for continuous in [false, true] {
        let output = if continuous { 2 } else { 3 };
        let tensors = BTreeMap::from([
            ("fc1.bias".into(), zeroed_tensor(vec![2], 8)),
            ("fc1.weight".into(), zeroed_tensor(vec![2, 2], 16)),
            ("fc2.bias".into(), zeroed_tensor(vec![output], output * 4)),
            (
                "fc2.weight".into(),
                zeroed_tensor(vec![2, output], output * 8),
            ),
        ]);
        let weights =
            policy_export::encode_safetensors(&tensors).expect("encode_safetensors succeeds");
        let slug = if continuous {
            "mountaincarcontinuous"
        } else {
            "mountaincar"
        };
        let route = policy_export::policy_env_route(slug).expect("policy_env_route succeeds");
        let mut manifest = json!({
            "schema":"oniro.policy/0-draft", "env_id":route.id,
            "env_options":route.options(), "family":"sac", "weights":"policy.safetensors",
            "weights_sha256":run_metadata::lower_hex(&Sha256::digest(&weights)),
            "weight_layout":"in_out", "action_rule":if continuous {"tanh_mean"} else {"argmax"},
            "layers":[{"weight":"fc1.weight","bias":"fc1.bias","activation":"relu"},
                {"weight":"fc2.weight","bias":"fc2.bias","activation":"none"}]
        });
        let load = |manifest: &Value| {
            LoadedPolicy::from_bytes(
                &serde_json::to_vec(manifest).expect("to_vec succeeds"),
                &weights,
            )
        };
        let loaded = load(&manifest).expect("load succeeds");
        assert_eq!(loaded.env_id(), route.id);
        assert_eq!(loaded.env_options(), &route.options());
        let mut config = RunConfig::default();
        config.train.algo = "sac".into();
        config.train.env = slug.into();
        config.sac.hidden = 2;
        loaded
            .warm_start_for_config(&config)
            .expect("warm_start_for_config succeeds");
        loaded
            .watch_for_config(&config)
            .expect("watch_for_config succeeds");
        config.train.env = if continuous {
            "mountaincar"
        } else {
            "mountaincarcontinuous"
        }
        .into();
        assert!(
            matches!(loaded.watch_for_config(&config), Err(OniroError::ArtifactCompatibility(message)) if message.contains("options"))
        );
        assert!(
            matches!(loaded.warm_start_for_config(&config), Err(OniroError::ArtifactCompatibility(message)) if message.contains("options"))
        );

        for options in [
            json!({"action":"invalid"}),
            json!({}),
            json!(null),
            json!({"action":3}),
            json!({"action":"discrete","extra":"x"}),
        ] {
            let mut bad = manifest.clone();
            bad["env_options"] = options;
            assert!(matches!(
                load(&bad),
                Err(OniroError::ArtifactCompatibility(_))
            ));
        }
        // Both MountainCar routes share one identity, so a manifest must record its options.
        manifest
            .as_object_mut()
            .expect("as_object_mut succeeds")
            .remove("env_options");
        assert!(matches!(
            load(&manifest),
            Err(OniroError::ArtifactCompatibility(_))
        ));
    }
}

/// Registered solve thresholds follow Gymnasium's `reward_threshold` wherever Gymnasium declares
/// one; Oniro keeps its own bar only for environments without one.
#[test]
fn solve_thresholds_follow_gymnasium_where_declared() {
    use gymnasium::envs::NativeEnvCatalog;
    let catalog = NativeEnvCatalog::new().expect("NativeEnvCatalog::new succeeds");
    let mut declared = 0;
    for route in &POLICY_ENV_ROUTES {
        let Some(spec) = environment_metadata::env_spec(route.slug) else {
            continue;
        };
        let registered = catalog
            .spec_with_options(route.id, &route.options())
            .expect("spec_with_options succeeds");
        if let Some(threshold) = registered.reward_threshold() {
            declared += 1;
            assert_eq!(
                spec.solved_threshold.map(f64::from),
                Some(threshold),
                "{}: the solve threshold must equal Gymnasium's reward_threshold",
                route.slug
            );
        }
    }
    assert!(
        declared >= 4,
        "Gymnasium declares CartPole, Acrobot and both MountainCar bars"
    );
}

#[test]
fn policy_routes_match_catalog_descriptors_and_typed_constructors() {
    use crate::env::{ContinuousEnv, DiscreteEnv};
    use gymnasium::Env;
    use gymnasium::envs::{NativeEnvCatalog, NativeEnvConfig, NativeVectorEnvConfig};
    let catalog = NativeEnvCatalog::new().expect("NativeEnvCatalog::new succeeds");
    for route in &POLICY_ENV_ROUTES {
        let Some(spec) = environment_metadata::env_spec(route.slug) else {
            continue;
        };
        // Flappy's policy consumes a temporal feature adapter rather than its raw pixel space.
        if route.slug == "flappy" {
            continue;
        }
        let options = route.options();
        let resolved = catalog
            .resolve(route.id, &options)
            .expect("resolve succeeds");
        assert_eq!(resolved.options(), &options);
        let descriptor = catalog
            .descriptor_with_options(route.id, &options)
            .expect("descriptor_with_options succeeds");
        assert_eq!(descriptor.identity(), resolved.identity());
        let mut config = RunConfig::default();
        config.train.env = route.slug.into();
        let scalar = NativeEnvConfig::new(route.id)
            .with_seed(7)
            .with_options(options.clone())
            .without_time_limit();
        let vector = NativeVectorEnvConfig::new(route.id, 2).with_options(options);
        if spec.kind == EnvKind::Discrete {
            let mut typed = algo_env::discrete_make_env(&config)
                .expect("discrete_make_env succeeds")(7)
            .expect("the expression succeeds");
            let mut native = catalog
                .make_discrete(scalar)
                .expect("make_discrete succeeds");
            assert!(descriptor.action_schema().is_discrete());
            assert_eq!(
                descriptor
                    .action_schema()
                    .discrete_domain()
                    .expect("discrete_domain succeeds")
                    .n(),
                typed.n_actions()
            );
            assert_eq!(descriptor.observation_schema().shape(), &[typed.obs_dim()]);
            assert_eq!(
                native
                    .reset()
                    .expect("reset succeeds")
                    .observation
                    .iter()
                    .copied()
                    .collect::<Vec<_>>(),
                typed.reset().expect("reset succeeds")
            );
            assert_eq!(
                catalog
                    .make_discrete_vector(vector)
                    .expect("make_discrete_vector succeeds")
                    .spec()
                    .identity(),
                resolved.identity()
            );
        } else {
            let mut typed = algo_env::continuous_make_env(&config)
                .expect("continuous_make_env succeeds")(7)
            .expect("the expression succeeds");
            let mut native = catalog
                .make_continuous(scalar)
                .expect("make_continuous succeeds");
            assert_eq!(descriptor.action_schema().shape(), &[typed.act_dim()]);
            assert_eq!(descriptor.observation_schema().shape(), &[typed.obs_dim()]);
            assert_eq!(
                native
                    .reset()
                    .expect("reset succeeds")
                    .observation
                    .iter()
                    .copied()
                    .collect::<Vec<_>>(),
                typed.reset().expect("reset succeeds")
            );
            assert_eq!(
                catalog
                    .make_continuous_vector(vector)
                    .expect("make_continuous_vector succeeds")
                    .spec()
                    .identity(),
                resolved.identity()
            );
        }
    }
}

// Lander has a policy consumer only with Rapier.
#[cfg(feature = "gymnasium_rapier")]
#[test]
fn lander_policies_require_the_resolved_options() {
    let tensors = BTreeMap::from([
        ("fc1.bias".into(), zeroed_tensor(vec![2], 8)),
        ("fc1.weight".into(), zeroed_tensor(vec![9, 2], 72)),
        ("fc2.bias".into(), zeroed_tensor(vec![4], 16)),
        ("fc2.weight".into(), zeroed_tensor(vec![2, 4], 32)),
    ]);
    let weights = policy_export::encode_safetensors(&tensors).expect("encode_safetensors succeeds");
    let route = policy_export::policy_env_route("lander").expect("policy_env_route succeeds");
    let manifest = |options: Value| {
        json!({
            "schema":"oniro.policy/0-draft", "env_id":route.id,
            "env_options":options, "family":"sac", "weights":"policy.safetensors",
            "weights_sha256":run_metadata::lower_hex(&Sha256::digest(&weights)),
            "weight_layout":"in_out", "action_rule":"argmax",
            "layers":[{"weight":"fc1.weight","bias":"fc1.bias","activation":"relu"},
                {"weight":"fc2.weight","bias":"fc2.bias","activation":"none"}]
        })
    };
    let load = |manifest: &Value| {
        LoadedPolicy::from_bytes(
            &serde_json::to_vec(manifest).expect("to_vec succeeds"),
            &weights,
        )
    };
    let canonical = BTreeMap::from([
        ("action".to_string(), "discrete".to_string()),
        ("dynamics".to_string(), "fixed".to_string()),
    ]);
    assert_eq!(route.options(), canonical);
    let current = load(&manifest(json!(canonical))).expect("load succeeds");
    assert_eq!(current.env_id(), "rs/physics/lander");
    assert_eq!(current.env_options(), &canonical);
    for options in [
        json!({"action":"discrete"}),
        json!({"action":"discrete","dynamics":"hidden"}),
    ] {
        assert!(matches!(
            load(&manifest(options)),
            Err(OniroError::ArtifactCompatibility(_))
        ));
    }
}
