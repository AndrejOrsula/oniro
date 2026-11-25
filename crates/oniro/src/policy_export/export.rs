#[cfg(test)]
fn parse_policy_tensors(
    bytes: &[u8],
    input: usize,
    output: usize,
) -> Result<BTreeMap<String, ExportTensor>> {
    Ok(parse_policy_tensor_refs(bytes, input, output)?
        .into_iter()
        .map(|(name, tensor)| {
            (
                name,
                ExportTensor {
                    shape: tensor.shape,
                    bytes: tensor.data.to_vec(),
                },
            )
        })
        .collect())
}

impl ExportedPolicy {
    /// Path to the JSON manifest.
    #[must_use]
    pub fn manifest_path(&self) -> &Path {
        &self.manifest_path
    }
    /// Path to actor-only F32 safetensors.
    #[must_use]
    pub fn weights_path(&self) -> &Path {
        &self.weights_path
    }
    /// Computed actor inference cost.
    #[must_use]
    pub const fn cost(&self) -> PolicyCost {
        self.cost
    }
}

/// Compute actor cost from a resolved run configuration.
///
/// # Errors
///
/// Returns an error if the configured run has no exportable vector MLP actor (pixel
/// observations, an environment without policy dimensions, or an unsupported family/action-space
/// pair), or if a dimension or cost count overflows.
pub fn estimate_policy_cost(config: &RunConfig) -> Result<PolicyCost> {
    let PolicyShape {
        input,
        hidden,
        output,
    } = dimensions(config)?;
    cost_for(input, hidden, output)
}

fn dimensions(config: &RunConfig) -> Result<PolicyShape> {
    if config.train.pixel.is_some() {
        return Err(not_exportable(
            &config.train.algo,
            "pixel policies are not supported by the vector MLP export format",
        ));
    }
    let spec = environment_metadata::env_spec(&config.train.env).ok_or_else(|| {
        not_exportable(
            &config.train.algo,
            &format!(
                "environment {:?} has no policy consumer ID",
                config.train.env
            ),
        )
    })?;
    let (input, action) = spec.dims;
    let supported = matches!(
        (config.train.algo.as_str(), spec.kind),
        (
            "ppo" | "reinforce" | "dqn" | "sac",
            EnvKind::Discrete
        ) | ("sac", EnvKind::Continuous)
    );
    if !supported {
        return Err(not_exportable(
            &config.train.algo,
            "family/action-space combination is unsupported",
        ));
    }
    let hidden = match config.train.algo.as_str() {
        "ppo" => config.ppo.hidden,
        "reinforce" => {
            if spec.kind == EnvKind::Continuous {
                config.reinforce_continuous.hidden
            } else {
                config.train.hidden
            }
        }
        "sac" => config.sac.hidden,
        "dqn" => config.train.hidden,
        family => {
            return Err(not_exportable(
                family,
                "family has no supported actor-only MLP",
            ));
        }
    };
    let output = if spec.kind == EnvKind::Continuous {
        action.checked_mul(2)
    } else {
        Some(action)
    }
    .ok_or_else(|| OniroError::InvalidConfig("policy output dimension overflow".into()))?;
    Ok(PolicyShape {
        input,
        hidden,
        output,
    })
}

fn cost_for(input: usize, hidden: usize, output: usize) -> Result<PolicyCost> {
    let first = input
        .checked_mul(hidden)
        .and_then(|n| n.checked_add(hidden));
    let second = hidden
        .checked_mul(output)
        .and_then(|n| n.checked_add(output));
    let parameters = first
        .and_then(|a| second.and_then(|b| a.checked_add(b)))
        .ok_or_else(|| OniroError::InvalidConfig("policy parameter count overflow".into()))?;
    let multiply_adds = input
        .checked_mul(hidden)
        .and_then(|a| hidden.checked_mul(output).and_then(|b| a.checked_add(b)))
        .ok_or_else(|| OniroError::InvalidConfig("policy multiply-add count overflow".into()))?;
    let bytes = parameters
        .checked_mul(4)
        .ok_or_else(|| OniroError::InvalidConfig("policy byte count overflow".into()))?;
    Ok(PolicyCost {
        parameters,
        multiply_adds,
        bytes,
    })
}

/// The export's file stem: the caller's name, else the run directory's name, else `policy`.
fn export_name(run_dir: &Path, name: Option<String>) -> Result<String> {
    let name = name.unwrap_or_else(|| {
        run_dir
            .file_name()
            .and_then(|value| value.to_str())
            .unwrap_or("policy")
            .to_owned()
    });
    if name.is_empty() || name == "." || name == ".." || name.contains('/') || name.contains('\\') {
        return Err(OniroError::InvalidConfig(
            "export name must be one filename component".into(),
        ));
    }
    Ok(name)
}

/// Export a completed run's actor as an `oniro.policy/*` manifest and safetensors file.
///
/// The environment and family select the manifest contract: Taxi Q-learning uses
/// `oniro.policy/2-draft`, Flappy uses `oniro.policy/1-draft`, and other supported actors use
/// `oniro.policy/0-draft`. Only actor layers are copied into the new safetensors file; critics and
/// training state are omitted. A Taxi Q-learning export also requires the caller's solve bar,
/// held-out return and evaluation seeds, so it never writes placeholders. Every manifest records
/// the exporting Oniro version; source commits and the report digest are optional.
///
/// # Errors
///
/// Returns an error if the run directory's config, checkpoint or normalization state cannot be
/// read, if the run's family, environment or tier has no supported actor-only export, if the
/// export name is not one filename component, if the checkpoint's actor tensors do not match the
/// config, if the provenance options are invalid or no solve bar is available, or if writing the
/// exported files fails.
#[expect(
    clippy::missing_panics_doc,
    reason = "the only `expect` re-reads the static environment entry that `dimensions` already found"
)]
#[expect(
    clippy::too_many_lines,
    reason = "validates and writes policy artifacts with metadata"
)]
pub fn export_policy(
    run_dir: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
    options: ExportOptions,
) -> Result<ExportedPolicy> {
    let run_dir = run_dir.as_ref();
    let out_dir = out_dir.as_ref();
    let (config, source, norm_state) =
        run::policy_export_inputs(run_dir, ensure_exportable)?;
    if config.train.algo == "q_learning" {
        return export_taxi_q_policy(run_dir, out_dir, &source, options);
    }
    let PolicyShape {
        input,
        hidden,
        output,
    } = dimensions(&config)?;
    let name = export_name(run_dir, options.name)?;
    validate_reconstructed_actor(&config, &source, input, hidden, output)?;
    let prefixes: &[&str] = match config.train.algo.as_str() {
        "ppo" => &["actor."],
        "sac"
            if environment_metadata::env_spec(&config.train.env)
                .is_some_and(|s| s.kind == EnvKind::Continuous) =>
        {
            &["net."]
        }
        "reinforce" | "dqn" | "sac" => &[""],
        family => {
            return Err(not_exportable(
                family,
                "family has no supported actor-only MLP",
            ));
        }
    };
    let selected = select_tensors(&source, prefixes, input, hidden, output)?;
    let weights = encode_safetensors(&selected)?;
    let cost = cost_for(input, hidden, output)?;
    if weights.len() < cost.bytes {
        return Err(OniroError::Component(
            "exported weight payload is shorter than declared cost".into(),
        ));
    }
    let weights_path = out_dir.join(format!("{name}.safetensors"));
    let manifest_path = out_dir.join(format!("{name}.policy.json"));
    let digest = run_metadata::lower_hex(&Sha256::digest(&weights));
    let spec =
        environment_metadata::env_spec(&config.train.env).expect("dimensions checked");
    let env_id = canonical_env_id(&config.train.env, &config.train.algo)?;
    let solve_bar = options
        .solve_bar
        .or_else(|| spec.solved_threshold.map(f64::from))
        .ok_or_else(|| {
            OniroError::InvalidConfig(format!(
                "environment {:?} has no registered solve threshold; provide one with \
                 ExportOptions::solve_bar (CLI `--solve-bar`)",
                config.train.env
            ))
        })?;
    let held_out_return = options.held_out_return.unwrap_or(0.0);
    let eval_seeds = options.eval_seeds.as_deref().unwrap_or(&[]);
    validate_provenance(
        options.held_out_return,
        options.eval_seeds.as_deref(),
        solve_bar,
    )?;
    validate_source_provenance(
        options.oniro_commit.as_deref(),
        options.gymnasium_commit.as_deref(),
        options.report_sha256.as_deref(),
    )?;
    let default_note = match (
        options.held_out_return.is_none(),
        options.eval_seeds.is_none(),
    ) {
        (true, true) => {
            "Before publishing, set held_out_return to the measured return and list one or more held-out evaluation seeds in eval_seeds."
        }
        (true, false) => {
            "Before publishing, set held_out_return to the measured return from a held-out evaluation."
        }
        (false, true) => {
            "Before publishing, list one or more held-out evaluation seeds in eval_seeds."
        }
        (false, false) => "held-out evaluation values supplied by the caller",
    };
    let continuous = spec.kind == EnvKind::Continuous;
    let PolicyManifestContract {
        schema,
        preprocessing,
    } = policy_manifest_contract(env_id, &config.train.algo);
    let mut manifest = json!({
        "schema":schema, "env_id":env_id, "family":config.train.algo,
        "weights":format!("{name}.safetensors"), "weights_sha256":digest, "weight_layout":"in_out",
        "layers":[{"weight":"fc1.weight","bias":"fc1.bias","activation":"relu"},{"weight":"fc2.weight","bias":"fc2.bias","activation":"none"}],
        "obs_norm":observation_norm(&config, norm_state.as_deref(), input)?,
        "action_rule":if continuous {"tanh_mean"} else {"argmax"},
        "provenance":{"oniro_version":env!("CARGO_PKG_VERSION"),"oniro_commit":options.oniro_commit,"gymnasium_commit":options.gymnasium_commit,"report_sha256":options.report_sha256,"held_out_return":held_out_return,"eval_seeds":eval_seeds,"solve_bar":solve_bar,"note":options.note.as_deref().unwrap_or(default_note)},
        "cost":cost,
    });
    if let Some(preprocessing) = preprocessing {
        manifest["preprocessing"] = preprocessing;
    }
    let env_options = policy_env_route(&config.train.env)?.options();
    if !env_options.is_empty() {
        manifest["env_options"] = json!(env_options);
    }
    fs::create_dir_all(out_dir)?;
    write_export_pair(
        out_dir,
        &weights_path,
        &weights,
        &manifest_path,
        &serde_json::to_vec_pretty(&manifest)?,
    )?;
    Ok(ExportedPolicy {
        manifest_path,
        weights_path,
        cost,
    })
}

fn export_taxi_q_policy(
    run_dir: &Path,
    out_dir: &Path,
    checkpoint: &[u8],
    options: ExportOptions,
) -> Result<ExportedPolicy> {
    let q_table = q_learning::decode_taxi_q_table(checkpoint)?;
    let tensors = taxi_q_table_tensors(&q_table)?;
    let weights = encode_safetensors(&tensors)?;
    let cost = PolicyCost {
        parameters: 3048,
        multiply_adds: 3036,
        bytes: 12192,
    };
    let name = export_name(run_dir, options.name)?;
    let solve_bar = options.solve_bar.ok_or_else(|| {
        OniroError::InvalidConfig(
            "Taxi Q export requires a caller-supplied solve bar: Taxi has no registered solve \
             threshold; provide one with ExportOptions::solve_bar (CLI `--solve-bar`)"
                .into(),
        )
    })?;
    let held_out_return = options.held_out_return.ok_or_else(|| {
        OniroError::InvalidConfig("Taxi Q export requires held-out evaluation".into())
    })?;
    let eval_seeds = options.eval_seeds.as_deref().ok_or_else(|| {
        OniroError::InvalidConfig("Taxi Q export requires held-out evaluation seeds".into())
    })?;
    validate_provenance(Some(held_out_return), Some(eval_seeds), solve_bar)?;
    validate_source_provenance(
        options.oniro_commit.as_deref(),
        options.gymnasium_commit.as_deref(),
        options.report_sha256.as_deref(),
    )?;
    let manifest = json!({
        "schema":"oniro.policy/2-draft",
        "env_id":"rs/toy_text/taxi",
        "family":"q_learning",
        "weights":format!("{name}.safetensors"),
        "weights_sha256":run_metadata::lower_hex(&Sha256::digest(&weights)),
        "weight_layout":"in_out",
        "layers":[
            {"weight":"fc1.weight","bias":"fc1.bias","activation":"none"},
            {"weight":"fc2.weight","bias":"fc2.bias","activation":"none"}
        ],
        "preprocessing":{"id":"gymnasium.taxi_one_hot_v1","raw_input":4,"model_input":500},
        "obs_norm":Value::Null,
        "action_rule":"argmax",
        "provenance":{
            "oniro_version":env!("CARGO_PKG_VERSION"),
            "oniro_commit":options.oniro_commit,
            "gymnasium_commit":options.gymnasium_commit,
            "report_sha256":options.report_sha256,
            "held_out_return":held_out_return,
            "eval_seeds":eval_seeds,
            "solve_bar":solve_bar,
            "note":options.note.as_deref().unwrap_or("held-out evaluation values supplied by the caller")
        },
        "cost":cost
    });
    let weights_path = out_dir.join(format!("{name}.safetensors"));
    let manifest_path = out_dir.join(format!("{name}.policy.json"));
    fs::create_dir_all(out_dir)?;
    write_export_pair(
        out_dir,
        &weights_path,
        &weights,
        &manifest_path,
        &serde_json::to_vec_pretty(&manifest)?,
    )?;
    Ok(ExportedPolicy {
        manifest_path,
        weights_path,
        cost,
    })
}

/// The manifest version and model-input conversion for a policy export.
#[derive(Debug, PartialEq)]
struct PolicyManifestContract {
    /// Draft manifest schema identifier.
    schema: &'static str,
    /// Preprocessing descriptor when the model input differs from the raw input.
    preprocessing: Option<Value>,
}

#[must_use]
fn policy_manifest_contract(env_id: &str, family: &str) -> PolicyManifestContract {
    if env_id == "rs/toy_text/taxi" && family == "q_learning" {
        PolicyManifestContract {
            schema: "oniro.policy/2-draft",
            preprocessing: Some(json!({
                "id":"gymnasium.taxi_one_hot_v1",
                "raw_input":4,
                "model_input":500
            })),
        }
    } else if env_id == "rs/classic_control/flappy" {
        PolicyManifestContract {
            schema: "oniro.policy/1-draft",
            preprocessing: Some(json!({
                "id":"gymnasium.flappy_pixels_v1",
                "raw_input":256,
                "model_input":6
            })),
        }
    } else {
        PolicyManifestContract {
            schema: "oniro.policy/0-draft",
            preprocessing: None,
        }
    }
}

/// One owner for Oniro slugs and the public Gymnasium identities and options they export.
struct PolicyEnvRoute {
    slug: &'static str,
    id: &'static str,
    options: &'static [(&'static str, &'static str)],
}

impl PolicyEnvRoute {
    #[must_use]
    fn options(&self) -> BTreeMap<String, String> {
        self.options
            .iter()
            .map(|(k, v)| ((*k).into(), (*v).into()))
            .collect()
    }
}

#[must_use]
const fn policy_route(
    slug: &'static str,
    id: &'static str,
    options: &'static [(&'static str, &'static str)],
) -> PolicyEnvRoute {
    PolicyEnvRoute { slug, id, options }
}

const POLICY_ENV_ROUTES: [PolicyEnvRoute; 10] = [
    policy_route(
        "cartpole",
        "rs/classic_control/cart_pole",
        &[("action", "discrete"), ("task", "balance")],
    ),
    policy_route(
        "mountaincar",
        "rs/classic_control/mountain_car",
        &[("action", "discrete")],
    ),
    policy_route(
        "acrobot",
        "rs/classic_control/acrobot",
        &[("action", "discrete")],
    ),
    policy_route("pendulum", "rs/classic_control/pendulum", &[]),
    policy_route("pointmass", "rs/classic_control/point_mass", &[]),
    policy_route(
        "mountaincarcontinuous",
        "rs/classic_control/mountain_car",
        &[("action", "continuous")],
    ),
    policy_route("flappy", "rs/classic_control/flappy", &[]),
    policy_route("taxi", "rs/toy_text/taxi", &[]),
    policy_route(
        "lander",
        "rs/physics/lander",
        &[("action", "discrete"), ("dynamics", "fixed")],
    ),
    policy_route("pusher", "rs/physics/pusher", &[]),
];

fn canonical_env_id(env: &str, family: &str) -> Result<&'static str> {
    policy_env_route(env).map(|route| route.id).map_err(|_| {
        not_exportable(
            family,
            &format!("environment {env:?} has no canonical policy consumer ID"),
        )
    })
}

pub(crate) fn canonical_policy_env_id(env: &str) -> Result<&'static str> {
    Ok(policy_env_route(env)?.id)
}

fn policy_env_route(env: &str) -> Result<&'static PolicyEnvRoute> {
    POLICY_ENV_ROUTES
        .iter()
        .find(|route| route.slug == env)
        .ok_or_else(|| {
            OniroError::ArtifactCompatibility(format!("unsupported policy environment {env:?}"))
        })
}

fn validate_provenance(
    held_out_return: Option<f64>,
    eval_seeds: Option<&[u64]>,
    solve_bar: f64,
) -> Result<()> {
    if held_out_return.is_some_and(|value| !value.is_finite()) || !solve_bar.is_finite() {
        return Err(OniroError::InvalidConfig(
            "policy export held-out return and solve bar must be finite".into(),
        ));
    }
    let seeds = eval_seeds.unwrap_or(&[]);
    if held_out_return.is_some() && seeds.is_empty() {
        return Err(OniroError::InvalidConfig(
            "held-out return requires at least one evaluation seed".into(),
        ));
    }
    let mut seen_seeds = BTreeSet::new();
    if seeds.iter().any(|seed| !seen_seeds.insert(seed)) {
        return Err(OniroError::InvalidConfig(
            "policy export evaluation seeds must be unique".into(),
        ));
    }
    Ok(())
}

/// Validate each optional source-provenance field that the caller supplied.
fn validate_source_provenance(
    oniro_commit: Option<&str>,
    gymnasium_commit: Option<&str>,
    report_sha256: Option<&str>,
) -> Result<()> {
    for (name, commit) in [
        ("oniro_commit", oniro_commit),
        ("gymnasium_commit", gymnasium_commit),
    ] {
        if commit.is_some_and(|commit| !is_lowercase_hex(commit, 40)) {
            return Err(OniroError::InvalidConfig(format!(
                "policy export {name} must be a 40-character lowercase hexadecimal commit"
            )));
        }
    }
    if report_sha256.is_some_and(|digest| !is_lowercase_hex(digest, 64)) {
        return Err(OniroError::InvalidConfig(
            "policy export report_sha256 must be a 64-character lowercase hexadecimal SHA-256"
                .into(),
        ));
    }
    Ok(())
}

#[must_use]
fn is_lowercase_hex(value: &str, length: usize) -> bool {
    value.len() == length
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Stage both payloads, then publish weights before the manifest commit marker. The pair is not
/// crash-atomic: if the second rename fails, the manifest hash detects the new-weights/old-manifest
/// mismatch.
fn write_export_pair(
    out_dir: &Path,
    weights_path: &Path,
    weights: &[u8],
    manifest_path: &Path,
    manifest: &[u8],
) -> Result<()> {
    let weights_temp = write_temp(out_dir, weights_path, weights)?;
    let manifest_temp = match write_temp(out_dir, manifest_path, manifest) {
        Ok(path) => path,
        Err(error) => {
            remove_temp(&weights_temp)?;
            return Err(error);
        }
    };
    if let Err(error) = fs::rename(&weights_temp, weights_path) {
        let manifest_cleanup = remove_temp(&manifest_temp);
        remove_temp(&weights_temp)?;
        manifest_cleanup?;
        return Err(error.into());
    }
    if let Err(error) = fs::rename(&manifest_temp, manifest_path) {
        remove_temp(&manifest_temp)?;
        return Err(error.into());
    }
    Ok(())
}

fn remove_temp(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

/// A staging name independent of the target's, which may already fill a filename component.
#[must_use]
fn temporary_path(out_dir: &Path, attempt: usize) -> PathBuf {
    let sequence = EXPORT_TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    out_dir.join(format!(
        ".oniro-export.{}.{sequence}.{attempt}.tmp",
        process::id()
    ))
}

fn write_temp(out_dir: &Path, target: &Path, bytes: &[u8]) -> Result<PathBuf> {
    write_temp_with(target, bytes, |attempt| {
        Ok(temporary_path(out_dir, attempt))
    })
}

#[expect(
    clippy::unnecessary_debug_formatting,
    reason = "the quoted Debug form of the path is the established message text"
)]
fn write_temp_with(
    target: &Path,
    bytes: &[u8],
    mut candidate_path: impl FnMut(usize) -> Result<PathBuf>,
) -> Result<PathBuf> {
    for attempt in 0..EXPORT_TEMP_ATTEMPTS {
        let path = candidate_path(attempt)?;
        let mut file = match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(file) => file,
            Err(error) if error.kind() == ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error.into()),
        };
        if let Err(error) = write_temp_contents(&mut file, bytes) {
            drop(file);
            remove_temp(&path)?;
            return Err(error);
        }
        return Ok(path);
    }
    Err(OniroError::Component(format!(
        "could not allocate a unique temporary file for {target:?} after {EXPORT_TEMP_ATTEMPTS} attempts"
    )))
}

fn write_temp_contents(file: &mut File, bytes: &[u8]) -> Result<()> {
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

/// Refuse a run whose family, environment or tier has no actor-only export from its validated
/// config alone, before any checkpoint file is read: a model-based run keeps no
/// `policy.safetensors`, so reading first would report a missing file instead of the refusal.
fn ensure_exportable(config: &RunConfig) -> Result<()> {
    match config.train.algo.as_str() {
        "q_learning" => {
            if config.train.env != "taxi"
                || config.run.tier != crate::Tier::Cpu
                || config.run.num_envs != 1
                || config.train.pixel.is_some()
                || config.train.normalize_obs
                || config.train.normalize_reward
                || config.smoothing.measure
            {
                return Err(not_exportable(
                    "q_learning",
                    "Taxi Q export requires CPU, one lane, raw vector observations and rewards",
                ));
            }
            Ok(())
        }
        "dreamer" | "tdmpc2" => Err(not_exportable(
            &config.train.algo,
            "model-based policies require a world model or planner",
        )),
        _ => {
            dimensions(config)?;
            if config.train.normalize_obs && config.run.tier == crate::Tier::Gpu {
                return Err(not_exportable(
                    &config.train.algo,
                    "resident observation-normalized policies are not supported by vector MLP export",
                ));
            }
            Ok(())
        }
    }
}

#[must_use]
fn not_exportable(family: &str, reason: &str) -> OniroError {
    OniroError::PolicyNotExportable {
        family: family.to_owned(),
        reason: reason.to_owned(),
    }
}

fn observation_norm(config: &RunConfig, state_bytes: Option<&[u8]>, input: usize) -> Result<Value> {
    if !config.train.normalize_obs {
        return Ok(Value::Null);
    }
    let state: Value = serde_json::from_slice(state_bytes.ok_or_else(|| {
        OniroError::ArtifactCompatibility("normalized run has no observation state".into())
    })?)?;
    let obs = state.get("obs").and_then(Value::as_object).ok_or_else(|| {
        OniroError::ArtifactCompatibility(
            "normalized run checkpoint has no observation statistics".into(),
        )
    })?;
    let mean = obs
        .get("mean")
        .and_then(Value::as_array)
        .ok_or_else(|| OniroError::ArtifactCompatibility("normalization mean is missing".into()))?;
    let m2 = obs
        .get("m2")
        .and_then(Value::as_array)
        .ok_or_else(|| OniroError::ArtifactCompatibility("normalization m2 is missing".into()))?;
    let count = obs
        .get("count")
        .and_then(Value::as_u64)
        .filter(|n| *n > 0)
        .ok_or_else(|| OniroError::ArtifactCompatibility("normalization count is invalid".into()))?
        as f64;
    if mean.len() != input || m2.len() != input {
        return Err(OniroError::ArtifactCompatibility(
            "normalization dimensions do not match policy input".into(),
        ));
    }
    let mean: Vec<f64> = mean
        .iter()
        .map(|v| v.as_f64().unwrap_or(f64::NAN))
        .collect();
    let std: Vec<f64> = m2
        .iter()
        .map(|v| (v.as_f64().unwrap_or(f64::NAN) / count + config.train.normalize_epsilon).sqrt())
        .collect();
    if mean.iter().chain(&std).any(|v| !v.is_finite()) || std.iter().any(|v| *v <= 0.0) {
        return Err(OniroError::ArtifactCompatibility(
            "normalization statistics are invalid".into(),
        ));
    }
    Ok(json!({"mean":mean,"std":std,"clip":null}))
}

fn validate_reconstructed_actor(
    config: &RunConfig,
    bytes: &[u8],
    input: usize,
    hidden: usize,
    output: usize,
) -> Result<()> {
    let device = backend::cpu_device();
    let kind = environment_metadata::env_spec(&config.train.env)
        .expect("validated environment")
        .kind;
    match (config.train.algo.as_str(), kind) {
        ("ppo", EnvKind::Discrete) => {
            let mut actor = AcNet::<PolicyNet>::new(
                input, hidden, output, &device,
            );
            toolkit::load_module_from_bytes(&mut actor, bytes)?;
        }
        ("reinforce" | "dqn" | "sac", EnvKind::Discrete) => {
            let mut actor = PolicyNet::new(input, hidden, output, &device);
            toolkit::load_module_from_bytes(&mut actor, bytes)?;
        }
        ("sac", EnvKind::Continuous) => {
            let mut actor =
                TanhGaussianPolicy::new(input, output / 2, hidden, &device);
            toolkit::load_module_from_bytes(&mut actor, bytes)?;
        }
        _ => {
            return Err(OniroError::InvalidConfig(
                "policy family/action-space pair is not exportable".into(),
            ));
        }
    }
    Ok(())
}

fn select_tensors(
    bytes: &[u8],
    prefixes: &[&str],
    input: usize,
    hidden: usize,
    output: usize,
) -> Result<BTreeMap<String, ExportTensor>> {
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
    let mut out = BTreeMap::new();
    for layer in ["fc1", "fc2"] {
        for suffix in ["weight", "bias"] {
            let shape = if suffix == "weight" {
                if layer == "fc1" {
                    vec![input, hidden]
                } else {
                    vec![hidden, output]
                }
            } else if layer == "fc1" {
                vec![hidden]
            } else {
                vec![output]
            };
            let found = prefixes
                .iter()
                .find_map(|prefix| {
                    let key = format!("{prefix}{layer}.{suffix}");
                    header.get(&key).map(|v| (key, v))
                })
                .ok_or_else(|| {
                    OniroError::ArtifactCompatibility(format!(
                        "actor checkpoint lacks {layer}.{suffix}"
                    ))
                })?;
            let (key, descriptor) = found;
            if descriptor.get("dtype").and_then(Value::as_str) != Some("F32")
                || descriptor
                    .get("shape")
                    .and_then(Value::as_array)
                    .map(|s| {
                        s.iter()
                            .filter_map(Value::as_u64)
                            .map(|v| v as usize)
                            .collect::<Vec<_>>()
                    })
                    .as_deref()
                    != Some(shape.as_slice())
            {
                return Err(OniroError::ArtifactCompatibility(format!(
                    "actor tensor {key:?} has incompatible dtype or shape"
                )));
            }
            let offsets = descriptor
                .get("data_offsets")
                .and_then(Value::as_array)
                .ok_or_else(|| OniroError::Component("invalid safetensors offsets".into()))?;
            let a = offsets.first().and_then(Value::as_u64).unwrap_or(u64::MAX) as usize;
            let b = offsets.get(1).and_then(Value::as_u64).unwrap_or(u64::MAX) as usize;
            let data = payload
                .get(a..b)
                .ok_or_else(|| OniroError::Component("actor tensor range is invalid".into()))?
                .to_vec();
            out.insert(
                format!("{layer}.{suffix}"),
                ExportTensor { shape, bytes: data },
            );
        }
    }
    Ok(out)
}

fn encode_safetensors(tensors: &BTreeMap<String, ExportTensor>) -> Result<Vec<u8>> {
    let entries = tensors
        .iter()
        .map(|(name, tensor)| (name.clone(), tensor.shape.clone(), tensor.bytes.as_slice()))
        .collect();
    encode_safetensors_entries(entries)
}

fn encode_safetensors_refs(
    tensors: &BTreeMap<String, PolicyTensorRef<'_>>,
    prefix: &str,
) -> Result<Vec<u8>> {
    let entries = tensors
        .iter()
        .map(|(name, tensor)| (format!("{prefix}{name}"), tensor.shape.clone(), tensor.data))
        .collect();
    encode_safetensors_entries(entries)
}

fn encode_safetensors_entries(tensors: Vec<(String, Vec<usize>, &[u8])>) -> Result<Vec<u8>> {
    let mut offset = 0usize;
    let mut header = serde_json::Map::new();
    for (name, shape, data) in &tensors {
        let end = offset
            .checked_add(data.len())
            .ok_or_else(|| OniroError::Component("safetensors size overflow".into()))?;
        header.insert(
            name.clone(),
            json!({"dtype":"F32","shape":shape,"data_offsets":[offset,end]}),
        );
        offset = end;
    }
    let mut header = serde_json::to_vec(&Value::Object(header))?;
    while header.len() % 8 != 0 {
        header.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + header.len() + offset);
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(&header);
    for (_, _, data) in tensors {
        out.extend_from_slice(data);
    }
    Ok(out)
}

/// Build the portable linear actor for a verified Taxi Q table.
fn taxi_q_table_tensors(q_table: &[f32]) -> Result<BTreeMap<String, ExportTensor>> {
    if q_table.len() != 500 * 6 {
        return Err(OniroError::ArtifactCompatibility(format!(
            "Taxi q_table must contain 3000 F32 values, got {}",
            q_table.len()
        )));
    }
    if q_table.iter().any(|value| !value.is_finite()) {
        return Err(OniroError::ArtifactCompatibility(
            "Taxi q_table contains a non-finite value".into(),
        ));
    }
    let bytes = |values: &[f32]| {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>()
    };
    let identity = [
        1.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        1.0,
    ];
    Ok(BTreeMap::from([
        (
            "fc1.weight".into(),
            ExportTensor {
                shape: vec![500, 6],
                bytes: bytes(q_table),
            },
        ),
        (
            "fc1.bias".into(),
            ExportTensor {
                shape: vec![6],
                bytes: bytes(&[0.0; 6]),
            },
        ),
        (
            "fc2.weight".into(),
            ExportTensor {
                shape: vec![6, 6],
                bytes: bytes(&identity),
            },
        ),
        (
            "fc2.bias".into(),
            ExportTensor {
                shape: vec![6],
                bytes: bytes(&[0.0; 6]),
            },
        ),
    ]))
}
