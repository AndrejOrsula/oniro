// ---------------------------------------------------------------------------------------------
// Pure: no training.
// ---------------------------------------------------------------------------------------------

#[test]
fn help_lists_the_commands() {
    let output = oniro_tune(&["--help"]);
    assert!(output.status.success());
    let stdout = text(&output.stdout);
    for command in ["tune", "check", "resume", "report", "population"] {
        assert!(stdout.contains(command), "{stdout}");
    }
    assert!(
        !stdout.contains("worker"),
        "the worker command is internal: {stdout}"
    );
    let output = oniro_tune(&["tune", "--help"]);
    assert!(output.status.success());
    assert!(text(&output.stdout).contains("--test-seeds"));
    let output = oniro_tune(&["population", "--help"]);
    assert!(output.status.success());
    let stdout = text(&output.stdout);
    for arm in ["default", "static", "perturb", "pb2"] {
        assert!(stdout.contains(arm), "{stdout}");
    }
}

#[test]
fn population_refuses_a_one_member_arm_and_creates_nothing() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let space = tmp.path().join("space.toml");
    fs::write(
        &space,
        "[space]\n\"ppo.learning_rate\" = \"loguniform(1e-4, 1e-2)\"\n",
    )
    .expect("write succeeds");
    let out = tmp.path().join("arm");
    let output = oniro_tune(&[
        "population",
        "--space",
        path(&space),
        "--arm",
        "pb2",
        "--members",
        "1",
        "--out",
        path(&out),
    ]);
    assert_eq!(output.status.code(), Some(1));
    assert!(text(&output.stderr).contains("2 to 16 members"));
    assert!(!out.exists());
}

#[test]
fn the_linked_oniro_registry_offers_the_tuned_families() {
    let algos: Vec<&str> = oniro::list_algos().iter().map(|algo| algo.name).collect();
    for family in ["ppo", "sac"] {
        assert!(algos.contains(&family), "{algos:?}");
    }
    assert!(oniro::can_run("ppo", "cartpole", false));
    assert!(oniro::can_run("sac", "cartpole", false));
}

#[test]
fn shipped_spaces_validate() {
    let ppo = spaces().join("ppo_cartpole.toml");
    let output = oniro_tune(&["check", "--space", path(&ppo)]);
    assert!(output.status.success(), "{}", text(&output.stderr));
    let stdout = text(&output.stdout);
    assert!(stdout.starts_with("ok: 7 parameter(s)"), "{stdout}");
    assert!(
        stdout.contains("3 tune seed(s), 5 test seed(s)"),
        "{stdout}"
    );

    // The schedule-family spaces add schedule keys to the setpoint keys.
    let ppo_schedules = spaces().join("ppo_cartpole_schedules.toml");
    let output = oniro_tune(&["check", "--space", path(&ppo_schedules)]);
    assert!(output.status.success(), "{}", text(&output.stderr));
    let stdout = text(&output.stdout);
    assert!(stdout.starts_with("ok: 13 parameter(s)"), "{stdout}");

    let sac = spaces().join("sac_cartpole.toml");
    let base = spaces().join("sac_cartpole_base.toml");
    let sac_schedules = spaces().join("sac_cartpole_schedules.toml");
    let output = oniro_tune(&[
        "check",
        "--space",
        path(&sac_schedules),
        "--base",
        path(&base),
    ]);
    assert!(output.status.success(), "{}", text(&output.stderr));
    assert!(
        text(&output.stdout).starts_with("ok: 7 parameter(s)"),
        "{}",
        text(&output.stdout)
    );
    let output = oniro_tune(&["check", "--space", path(&sac), "--base", path(&base)]);
    assert!(output.status.success(), "{}", text(&output.stderr));
    // Six-step segments are too short for SAC's 500-step learning warmup.
    let output = oniro_tune(&[
        "check",
        "--space",
        path(&sac),
        "--base",
        path(&base),
        "--scheduler",
        "asha",
        "--segment-steps",
        "1000",
    ]);
    assert!(output.status.success(), "{}", text(&output.stderr));

    // The example protocol, exactly as its header documents it.
    let header = fs::read_to_string(spaces().join("dreamer_pendulum.toml")).expect("read_to_string succeeds");
    let command: String = header
        .lines()
        .skip_while(|line| !line.contains("oniro-tune tune"))
        .take_while(|line| line.starts_with('#') && line.len() > 1)
        .map(|line| line.trim_start_matches('#').trim().trim_end_matches('\\'))
        .collect::<Vec<_>>()
        .join(" ");
    let pendulum_space = spaces().join("dreamer_pendulum.toml");
    let pendulum_base = spaces().join("dreamer_pendulum_base.toml");
    let mut args = vec!["check"];
    args.extend(
        command
            .strip_prefix("oniro-tune tune ")
            .unwrap_or_else(|| panic!("{command}"))
            .split_whitespace()
            .map(|arg| match arg {
                "spaces/dreamer_pendulum.toml" => path(&pendulum_space),
                "spaces/dreamer_pendulum_base.toml" => path(&pendulum_base),
                other => other,
            }),
    );
    let out = args.iter().position(|arg| *arg == "--out").expect("the item is found");
    args.drain(out..out + 2);
    let output = oniro_tune(&args);
    assert!(
        output.status.success(),
        "{args:?}: {}",
        text(&output.stderr)
    );
    let stdout = text(&output.stdout);
    assert!(
        stdout.contains("score targets: best >= -250, last >= -300; final checks: 3 seed(s), each must score above its targets; stop after a trial meets every target on all tune seeds"),
        "{stdout}"
    );
}

/// Flattens a TOML table into its dotted leaf keys and values.
fn leaves(prefix: &str, table: &toml::Table, out: &mut Vec<(String, toml::Value)>) {
    for (key, value) in table {
        let name = if prefix.is_empty() {
            key.clone()
        } else {
            format!("{prefix}.{key}")
        };
        match value {
            toml::Value::Table(inner) => leaves(&name, inner, out),
            leaf => out.push((name, leaf.clone())),
        }
    }
}

/// Every leaf of Oniro's default config is a tunable key: a space may fix each one at its default
/// (the tuner-owned run keys excepted), and the fixed config is Oniro's default again.
#[test]
fn every_run_config_key_is_tunable() {
    let default = oniro::RunConfig::default().to_toml_string().expect("to_toml_string succeeds");
    let mut keys = Vec::new();
    leaves("", &toml::from_str(&default).expect("from_str succeeds"), &mut keys);
    let base = oniro_tuning::BaseConfig::default_config().expect("BaseConfig::default_config succeeds");
    let mut tuned = 0;
    for (key, value) in &keys {
        if space::TUNER_OWNED_KEYS.contains(&key.as_str()) {
            continue;
        }
        let point = match value {
            toml::Value::String(text) => text.clone(),
            toml::Value::Integer(_) | toml::Value::Float(_) | toml::Value::Boolean(_) => {
                value.to_string()
            }
            other => panic!("`{key}` has a value kind no distribution renders: {other:?}"),
        };
        let space = oniro_tuning::parse_overlay(&format!("\"{key}\" = \"choice({point})\""))
            .unwrap_or_else(|error| panic!("`{key}`: {error}"));
        space
            .validate_against(&base)
            .unwrap_or_else(|error| panic!("`{key}` = {point}: {error}"));
        tuned += 1;
    }
    // Keys the dump cannot list: `Option` fields that default to `None`, the learner schedule
    // keys and `[smoothing]`, which are omitted while all-default. Each is settable over a base that omits it, at a point of a
    // distribution a space would declare for it.
    for (key, distribution) in [
        ("train.pixel", "choice(16, 32)"),
        ("dqn.replay_cap", "int(1024, 8192, step=1024)"),
        ("ppo.kl_target", "loguniform(0.001, 0.05)"),
        ("ppo.lr_shape", "choice(constant, linear, cosine)"),
        ("ppo.lr_final_ratio", "uniform(0.0, 1.0)"),
        ("ppo.lr_warmup", "uniform(0.0, 0.1)"),
        ("ppo.entropy_shape", "choice(constant, linear, cosine)"),
        ("ppo.entropy_final_ratio", "uniform(0.0, 1.0)"),
        ("ppo.entropy_warmup", "uniform(0.0, 0.1)"),
        ("sac.lr_shape", "choice(constant, linear, cosine)"),
        ("sac.lr_final_ratio", "uniform(0.0, 1.0)"),
        ("sac.lr_warmup", "uniform(0.0, 0.1)"),
        ("sac.target_entropy", "uniform(-2.0, -0.5)"),
        ("dreamer.entropy_coef_end", "loguniform(1e-5, 1e-3)"),
        ("dreamer.actor_grad_clip", "uniform(1.0, 100.0)"),
        ("dreamer.replay_capacity_episodes", "int(64, 512)"),
        ("tdmpc2.grad_clip", "uniform(1.0, 20.0)"),
        ("tdmpc2.replay_capacity_episodes", "int(64, 512)"),
        ("tdmpc2_continuous.replay_capacity_episodes", "int(64, 512)"),
        ("smoothing.measure", "bool()"),
    ] {
        let space = oniro_tuning::parse_overlay(&format!("\"{key}\" = \"{distribution}\""))
            .unwrap_or_else(|error| panic!("`{key}`: {error}"));
        space
            .validate_against(&base)
            .unwrap_or_else(|error| panic!("`{key}` = {distribution}: {error}"));
        tuned += 1;
    }
    assert!(tuned > 100, "only {tuned} keys");
    eprintln!("{tuned} of {} RunConfig keys tunable", keys.len());
}

/// Every cell Oniro's registry can run, on every environment, is admitted by the tuner's
/// creation-time validation, with an in-run-curve objective wherever the cell streams one.
#[test]
fn every_registry_cell_is_admitted() {
    let space = oniro_tuning::parse_overlay("\"train.gamma\" = \"uniform(0.9, 0.999)\"").expect("parse_overlay succeeds");
    let mut admitted = 0;
    for algo in oniro::list_algos() {
        for env in oniro::list_envs() {
            for pixel in [false, true] {
                if !oniro::can_run(algo.name, env.name, pixel) {
                    continue;
                }
                let mut base = format!(
                    "[train]\nalgo = \"{}\"\nenv = \"{}\"\n",
                    algo.name, env.name
                );
                if pixel {
                    base.push_str("pixel = 16\n");
                }
                let run_config =
                    oniro::RunConfig::from_toml_str(&base).expect("valid run config");
                let resolved_tier = run_config.resolved_tier().expect("tier resolves");
                let base = oniro_tuning::BaseConfig::from_toml_str(&base).expect("BaseConfig::from_toml_str succeeds");
                space.validate_against(&base).expect("validate_against succeeds");
                let cell = format!("{} {} pixel={pixel}", algo.name, env.name);
                oniro_tuning::TuneSpec::default()
                    .validate(&space, &base)
                    .unwrap_or_else(|error| panic!("{cell}: {error}"));
                let curve = oniro_tuning::TuneSpec {
                    objective: oniro_tuning::ObjectiveSource::CurveBest,
                    ..oniro_tuning::TuneSpec::default()
                }
                .validate(&space, &base);
                let streams = !(algo.name == "reinforce"
                    && env.action_kind == oniro::ActionKind::Discrete
                    && resolved_tier == oniro::Tier::Cpu);
                assert_eq!(curve.is_ok(), streams, "{cell}: {curve:?}");
                admitted += 1;
            }
        }
    }
    eprintln!("{admitted} registry cells admitted");
    assert!(admitted >= 12);
}
