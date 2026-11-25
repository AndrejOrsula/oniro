//! Config schema descriptions state where fields apply, including resident fields that are inert,
//! fields rejected by unsupported combinations, and the literal `[run] timestamp` behavior.

use oniro::{
    DqnSection, DreamerSection, PpoSection, RssmSection, RunSection, SacSection,
    TdMpc2ContinuousSection, TdMpc2Section, TrainSection, WorldModelSection,
};

/// Fields whose effect is limited to CPU training or evaluation.
const CPU_ONLY: &str = "CPU only";

/// Options specific to continuous CPU Dreamer.
const CONTINUOUS_CPU_ONLY: &str = "Continuous CPU Dreamer only";

#[must_use]
fn description<'a>(schema: &'a serde_json::Value, field: &str) -> &'a str {
    schema["properties"][field]["description"]
        .as_str()
        .unwrap_or_else(|| {
            panic!(
                "{}.{field}: missing description",
                schema["title"].as_str().unwrap_or("?")
            )
        })
}

fn contains_text(description: &str, phrase: &str) -> bool {
    description.to_lowercase().contains(&phrase.to_lowercase())
}

fn assert_applicability(schema: &serde_json::Value, fields: &[(&str, &str)]) {
    for (field, phrase) in fields {
        let d = description(schema, field);
        assert!(
            contains_text(d, phrase),
            "{}.{field}: description must state its applicability ({phrase:?}), got: {d}",
            schema["title"].as_str().unwrap_or("?")
        );
    }
}

fn assert_not_cpu_only(schema: &serde_json::Value, fields: &[&str]) {
    for field in fields {
        let d = description(schema, field);
        assert!(
            !contains_text(d, CPU_ONLY),
            "{}.{field}: read on the resident tier — it must not claim {CPU_ONLY:?}: {d}",
            schema["title"].as_str().unwrap_or("?")
        );
    }
}

/// Resident-inert fields stay accepted and must say where they apply.
#[test]
fn resident_inert_fields_document_their_applicability() {
    let train = TrainSection::json_schema();
    assert_applicability(&train, &[("episodes_per_update", CPU_ONLY)]);

    let ppo = PpoSection::json_schema();
    assert_applicability(
        &ppo,
        &[
            ("max_episode_steps", CPU_ONLY),
            ("eval_every", CPU_ONLY),
            ("eval_episodes", CPU_ONLY),
            ("kl_target", CPU_ONLY),
            ("lr_shape", CPU_ONLY),
            ("lr_final_ratio", CPU_ONLY),
            ("lr_warmup", CPU_ONLY),
            ("entropy_shape", CPU_ONLY),
            ("entropy_final_ratio", CPU_ONLY),
            ("entropy_warmup", CPU_ONLY),
        ],
    );

    let sac = SacSection::json_schema();
    assert_applicability(
        &sac,
        &[
            ("eval_episodes", CPU_ONLY),
            ("max_episode_steps", CPU_ONLY),
            ("lr_shape", CPU_ONLY),
            ("lr_final_ratio", CPU_ONLY),
            ("lr_warmup", CPU_ONLY),
        ],
    );

    let tdmpc2 = TdMpc2Section::json_schema();
    assert_applicability(
        &tdmpc2,
        &[
            ("prefill_episodes", CPU_ONLY),
            ("episodes_per_round", CPU_ONLY),
            ("eval_episodes", CPU_ONLY),
            ("lr_decay", CPU_ONLY),
            ("length_weighted_replay", CPU_ONLY),
            ("replay_capacity_episodes", CPU_ONLY),
        ],
    );

    let tdmpc2_continuous = TdMpc2ContinuousSection::json_schema();
    assert_applicability(
        &tdmpc2_continuous,
        &[
            ("prefill_episodes", CPU_ONLY),
            ("episodes_per_round", CPU_ONLY),
            ("eval_episodes", CPU_ONLY),
            ("replay_capacity_episodes", CPU_ONLY),
        ],
    );

    let dreamer = DreamerSection::json_schema();
    assert_applicability(
        &dreamer,
        &[
            ("episodes_per_round", CPU_ONLY),
            ("pretrain_wm_steps", CPU_ONLY),
            ("imag_batch", CPU_ONLY),
            ("eval_episodes_real", CPU_ONLY),
            ("value_bins", CPU_ONLY),
            ("adv_return_ema", CPU_ONLY),
            ("value_symlog_range", CPU_ONLY),
            ("return_ema_decay", CPU_ONLY),
            ("pathwise", CONTINUOUS_CPU_ONLY),
            ("imagine_hard_latent", CONTINUOUS_CPU_ONLY),
            ("actor_grad_clip", CONTINUOUS_CPU_ONLY),
            ("replay_capacity_episodes", CPU_ONLY),
        ],
    );

    let world_model = WorldModelSection::json_schema();
    assert_applicability(
        &world_model,
        &[
            ("snapshot_count", CPU_ONLY),
            ("episodes_per_snapshot", CPU_ONLY),
        ],
    );
}

/// Live resident fields must not be labeled CPU-only.
#[test]
fn resident_live_fields_do_not_claim_cpu_only() {
    let train = TrainSection::json_schema();
    assert_not_cpu_only(&train, &["gamma", "hidden", "max_episode_steps"]);

    let ppo = PpoSection::json_schema();
    assert_not_cpu_only(&ppo, &["rollout_steps", "clip", "eval_max_steps"]);

    let sac = SacSection::json_schema();
    assert_not_cpu_only(&sac, &["eval_every", "warmup_steps", "eval_max_steps"]);

    let tdmpc2 = TdMpc2Section::json_schema();
    assert_not_cpu_only(&tdmpc2, &["updates_per_round", "eval_every"]);

    let tdmpc2_continuous = TdMpc2ContinuousSection::json_schema();
    assert_not_cpu_only(&tdmpc2_continuous, &["updates_per_round", "explore_std"]);

    let dreamer = DreamerSection::json_schema();
    assert_not_cpu_only(
        &dreamer,
        &[
            "wm_steps_per_round",
            "ac_steps_per_round",
            "eval_every",
            "critic_ema_tau",
        ],
    );

    let world_model = WorldModelSection::json_schema();
    assert_not_cpu_only(&world_model, &["batch_size", "window", "warmup"]);
}

/// RSSM descriptions distinguish settings read everywhere from reward settings refused elsewhere.
#[test]
fn dreamer_recipe_fields_declare_where_they_apply() {
    let rssm = RssmSection::json_schema();

    let unimix = description(&rssm, "unimix");
    assert!(
        !contains_text(unimix, CPU_ONLY) && !contains_text(unimix, CONTINUOUS_CPU_ONLY),
        "rssm.unimix must not narrow applicability: {unimix}"
    );
    assert!(
        contains_text(unimix, "both tiers"),
        "rssm.unimix must say both tiers read it: {unimix}"
    );

    for field in ["reward_bins", "reward_symlog_range"] {
        let d = description(&rssm, field);
        assert!(
            contains_text(d, CONTINUOUS_CPU_ONLY),
            "rssm.{field} must name its supported combination ({CONTINUOUS_CPU_ONLY:?}): {d}"
        );
    }
    // Unsupported non-default values are refused, and changing bins changes checkpoint shape.
    let bins = description(&rssm, "reward_bins");
    assert!(
        contains_text(bins, "reject"),
        "rssm.reward_bins must say unsupported values are rejected, got: {bins}"
    );
    assert!(
        contains_text(bins, "checkpoint"),
        "rssm.reward_bins must warn that it changes checkpoint shape, got: {bins}"
    );
}

/// The imagination-root knob applies to all Dreamer variants and ships disabled because deeper
/// roots can destabilize the tuned recipes.
#[test]
fn imagination_root_prefix_declares_where_it_applies() {
    let schema = DreamerSection::json_schema();
    let d = description(&schema, "imag_root_prefix");
    assert!(
        !contains_text(d, CPU_ONLY),
        "imag_root_prefix must not be CPU-only: {d}"
    );
    assert!(
        contains_text(d, "both tiers"),
        "imag_root_prefix must say both tiers read it: {d}"
    );
    assert_eq!(
        schema["properties"]["imag_root_prefix"]["default"].as_u64(),
        Some(0),
        "imag_root_prefix must remain disabled by default"
    );
    assert!(
        contains_text(d, "experimental"),
        "imag_root_prefix must explain its experimental status: {d}"
    );
}

/// Every DQN field belongs to the GPU-resident family; none is a CPU-only field.
#[test]
fn dqn_section_fields_declare_the_resident_tier() {
    let schema = DqnSection::json_schema();
    let fields = [
        "collect_steps",
        "batch_size",
        "updates_per_iter",
        "replay_cap",
        "target_update_every",
        "epsilon",
        "eval_every",
        "eval_steps",
        "eval_num_envs",
    ];
    for field in fields {
        let d = description(&schema, field);
        assert!(
            contains_text(d, "GPU-resident"),
            "dqn.{field} must say GPU-resident, got: {d}"
        );
        assert!(
            !contains_text(d, CPU_ONLY),
            "dqn.{field} must not claim {CPU_ONLY:?}, got: {d}"
        );
    }
    let d = description(&schema, "eval_steps");
    assert!(
        contains_text(d, "checkpoint"),
        "dqn.eval_steps must mention managed checkpoint evaluation, got: {d}"
    );
}

/// Timestamp values are literal; reruns use the first free `-<n>` sibling directory.
#[test]
fn run_timestamp_documents_literal_suffix_semantics() {
    let run = RunSection::json_schema();
    let d = description(&run, "timestamp");
    assert!(
        !contains_text(d, "stamps the actual wall-clock time"),
        "run.timestamp must not claim wall-clock stamping: {d}"
    );
    assert!(
        contains_text(d, "literal"),
        "run.timestamp must say the value is used literally: {d}"
    );
    assert!(
        contains_text(d, "-<n>"),
        "run.timestamp must mention `-<n>` reruns: {d}"
    );
}
