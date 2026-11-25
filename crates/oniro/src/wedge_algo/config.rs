//! Resident config mapping from the public run config.

use super::{RunConfig, validation};
use crate::config::DQN_REPLAY_PER_LANE;
use crate::toolkit::rssm::RssmConfig;
use crate::wedge::{
    DqnConfig, DreamerResidentConfig, ResidentConfig, TdMpc2ResidentConfig,
    TdMpc2ResidentContinuousConfig,
};
use crate::world_model::DreamerConfig;

/// Map the `[run]`/`[train]`/`[tdmpc2]` sections onto the GPU-resident TD-MPC2 config. The
/// world-model + planner hyper-params (latent, hidden, `num_q`, plan/train horizon, coefficients,
/// continuation pos-weight, EMA τ, ε schedule) come from `[tdmpc2]` — SHARED with the CPU
/// `tdmpc2` so a resident run mirrors the proven agent — while the resident-collector shape
/// (parallel envs, iterations, ring capacity) comes from `[run]`. Shared by training and eval so
/// the reconstructed net shapes match the checkpoint. `[tdmpc2].grad_clip` is honoured (the same
/// stabiliser as the CPU agent), as are the update-to-data ratio (`updates_per_round`) and the
/// greedy-eval cadence (`eval_every`), whose resident counterparts are `updates_per_iter` and
/// `eval_every` — a resident round IS an iteration.
///
/// The `[tdmpc2]` fields with NO resident counterpart, and therefore genuinely inert here: the
/// EPISODE-shaped collection schedule (`prefill_episodes`, `episodes_per_round`), which the
/// resident collector expresses in on-device STEPS instead (`prefill_steps`, `rollout_steps`);
/// `eval_episodes`, since one resident eval is a single fixed-horizon rollout across all `num_envs`
/// lanes rather than a count of episodes; and the two stabiliser knobs `lr_decay` and
/// `length_weighted_replay` (fixed learning rate; the device ring samples windows uniformly).
#[cfg(feature = "wedge")]
pub(super) fn tdmpc2_resident_config(config: &RunConfig) -> crate::Result<TdMpc2ResidentConfig> {
    let t = &config.tdmpc2;
    let n = config.run.num_envs;
    let default = TdMpc2ResidentConfig::default();
    let replay_cap = validation::lane_rounded_capacity(default.replay_cap, n)?;
    Ok(TdMpc2ResidentConfig {
        iterations: config.run.steps as usize,
        num_envs: n,
        latent: t.latent,
        hidden: t.hidden,
        num_q: t.num_q,
        plan_horizon: t.horizon,
        train_horizon: t.train_horizon,
        learning_rate: t.learning_rate,
        grad_clip: t.grad_clip,
        batch_size: t.batch_size,
        updates_per_iter: t.updates_per_round,
        gamma: config.train.gamma,
        q_ema_tau: t.q_ema_tau,
        consistency_coef: t.consistency_coef,
        reward_coef: t.reward_coef,
        continue_coef: t.continue_coef,
        value_coef: t.value_coef,
        continue_pos_weight: t.continue_pos_weight,
        explore_start: t.explore_start,
        explore_end: t.explore_end,
        replay_cap, // multiple of num_envs
        eval_every: t.eval_every,
        seed: config.run.seed,
        schedule: config.run.schedule_span(),
        ..default
    })
}

/// Map the `[run]`/`[train]`/`[tdmpc2_continuous]` sections onto the GPU-resident CONTINUOUS
/// TD-MPC2 config. The world-model + MPPI planner + loss hyper-params come from
/// `[tdmpc2_continuous]` —
/// SHARED with the CPU `tdmpc2_continuous` so a resident run mirrors the proven agent — while the
/// resident-collector shape (parallel envs, iterations, ring capacity) comes from `[run]`.
/// `grad_clip` (the decisive stabiliser) is honoured. Shared by training and eval so net shapes
/// match the checkpoint.
///
/// The update-to-data ratio (`updates_per_round`) and the greedy-eval cadence (`eval_every`) are
/// mapped too, onto `updates_per_iter` / `eval_every` — a resident round IS an iteration, exactly
/// as on the DISCRETE side ([`tdmpc2_resident_config`]). Both sides must agree about which knobs
/// are live: leaving these two out here meant `[tdmpc2_continuous] updates_per_round = 60` ran the
/// wedge default 40 while the identically-named `[tdmpc2]` key was honoured, a tier- AND
/// action-space-specific drop invisible in the archived `config.toml`.
///
/// The `[tdmpc2_continuous]` fields with NO resident counterpart, and therefore genuinely inert
/// here: the EPISODE-shaped collection schedule (`prefill_episodes`, `episodes_per_round`), which
/// the resident collector expresses in on-device STEPS (`prefill_steps`, `rollout_steps`), and
/// `eval_episodes`, since one resident eval is a single fixed-horizon rollout across all `num_envs`
/// lanes rather than a count of episodes.
#[cfg(feature = "wedge")]
pub(super) fn tdmpc2_resident_continuous_config(
    config: &RunConfig,
) -> crate::Result<TdMpc2ResidentContinuousConfig> {
    let t = &config.tdmpc2_continuous;
    let n = config.run.num_envs;
    let default = TdMpc2ResidentContinuousConfig::default();
    let replay_cap = validation::lane_rounded_capacity(default.replay_cap, n)?;
    Ok(TdMpc2ResidentContinuousConfig {
        iterations: config.run.steps as usize,
        num_envs: n,
        latent: t.latent,
        hidden: t.hidden,
        num_q: t.num_q,
        plan_horizon: t.horizon,
        learning_rate: t.learning_rate,
        policy_lr: t.policy_lr,
        grad_clip: t.grad_clip_norm(),
        batch_size: t.batch_size,
        updates_per_iter: t.updates_per_round,
        gamma: config.train.gamma,
        q_ema_tau: t.q_ema_tau,
        consistency_coef: t.consistency_coef,
        reward_coef: t.reward_coef,
        continue_coef: t.continue_coef,
        value_coef: t.value_coef,
        entropy_coef: t.entropy_coef,
        reward_scale: t.reward_scale,
        continue_pos_weight: t.continue_pos_weight,
        plan_samples: t.plan_samples,
        plan_pi_samples: t.plan_pi_samples,
        plan_elites: t.plan_elites,
        plan_iters: t.plan_iters,
        plan_temperature: t.plan_temperature,
        plan_init_std: t.plan_init_std,
        plan_min_std: t.plan_min_std,
        explore_std: t.explore_std,
        replay_cap, // multiple of num_envs
        eval_every: t.eval_every,
        seed: config.run.seed,
        ..default
    })
}

/// Map the `[run]`/`[train]`/`[dqn]` sections onto the resident DQN config. ONE mapper for BOTH
/// resident faces: `dqn_train_resident_discrete` builds this once and hands the same value to the
/// state-vector body (`run_dqn_resident_admitted`) or, under `[train] pixel`, to the `dqn_run`
/// column of the resolved pixel-env row — so a `[dqn]` knob can never reach one face and not the
/// other. The collector shape comes from `[run]` (`steps` → iterations, `num_envs`, `seed`) and
/// the net/optimiser basics from `[train]` (`hidden`/`learning_rate`/`gamma`); the nine
/// DQN-specific knobs come from `[dqn]`.
///
/// `replay_cap` keeps its hard multiple-of-`num_envs` invariant: an omitted `[dqn] replay_cap`
/// auto-sizes to `num_envs × 128` (a multiple by construction), and an explicit off-multiple value
/// is refused BY NAME at config ingress (`validation::validate_scalar_config`) — matching the
/// trainer's own ring-capacity assertion rather than the floor-rounding the other residents
/// apply to their struct defaults.
#[cfg(feature = "wedge")]
pub(super) fn dqn_config(config: &RunConfig) -> crate::Result<DqnConfig> {
    let d = &config.dqn;
    let replay_cap = match d.replay_cap {
        Some(capacity) => capacity,
        None => config
            .run
            .num_envs
            .checked_mul(DQN_REPLAY_PER_LANE)
            .ok_or_else(|| {
                super::resident_invalid(
                    "resident.dqn.replay_cap",
                    "num_envs × 128 capacity overflows",
                )
            })?,
    };
    Ok(DqnConfig {
        iterations: config.run.steps as usize,
        num_envs: config.run.num_envs,
        hidden: config.train.hidden,
        learning_rate: config.train.learning_rate,
        gamma: config.train.gamma,
        seed: config.run.seed,
        collect_steps: d.collect_steps,
        batch_size: d.batch_size,
        updates_per_iter: d.updates_per_iter,
        // must be a multiple of num_envs (auto default is one by construction)
        replay_cap,
        target_update_every: d.target_update_every,
        epsilon: d.epsilon,
        eval_every: d.eval_every,
        eval_steps: d.eval_steps,
        eval_num_envs: d.eval_num_envs,
        schedule: config.run.schedule_span(),
    })
}

/// Map the `[run]`/`[train]` sections onto the resident REINFORCE config (unspecified fields
/// keep the trainer's defaults). Shared by training and eval so their net shapes match.
///
/// The `[train]` knobs with NO resident TRAINING counterpart, and therefore omitted here:
/// `episodes_per_update` (the resident collector advances a fixed `rollout_steps` × `num_envs`
/// step schedule per iteration, not an episode count) and `max_episode_steps` (the resident
/// kernel's autoreset bakes the collection cap in). Managed checkpoint evaluation reads the latter
/// through `run_metadata::evaluation_step_limit`, outside this training-config mapper.
/// `[train] normalize_*` is REFUSED for resident runs by the registry rather than dropped.
#[must_use]
pub(super) fn resident_config(config: &RunConfig) -> ResidentConfig {
    ResidentConfig {
        iterations: config.run.steps as usize,
        num_envs: config.run.num_envs,
        hidden: config.train.hidden,
        learning_rate: config.train.learning_rate,
        gamma: config.train.gamma,
        seed: config.run.seed,
        ..Default::default()
    }
}

/// Map the `[run]`/`[train]`/`[dreamer]`/`[world_model]` sections onto the GPU-resident Dreamer
/// config. The RSSM / KL / overshoot / continuation world-model knobs come from `[world_model]`
/// (SHARED with the CPU `dreamer` so a resident run mirrors the proven agent's world model), the
/// imagination actor-critic knobs (lr, γ, λ, horizon, EMA τ, entropy, the stabilization toggles)
/// from `[dreamer]`, and the resident-collector shape (parallel envs, iterations, ring capacity)
/// from `[run]`. Shared by training and eval so the reconstructed net shapes match the checkpoint.
///
/// A resident ITERATION is exactly what `[dreamer]` calls a round, so the per-round update counts
/// and the greedy-eval cadence map straight across and ARE wired below: `wm_steps_per_round`,
/// `ac_steps_per_round` and `eval_every` (whose resident counterparts carry the same names). They
/// were absent from the literal, which made them a silent tier-specific DROP rather than knobs
/// without meaning — a config asking for the CPU tier's 10 WM + 12 AC steps per round ran the wedge
/// struct's 8 + 8, and one asking to evaluate every 4 rounds evaluated every 10, while its archived
/// `config.toml` recorded the values it asked for. Same defect `[world_model] batch_size` had.
///
/// The `[dreamer]`/`[world_model]` knobs with NO resident counterpart, and therefore genuinely
/// inert here: the behavioural CURRICULUM (`snapshot_count`, `episodes_per_snapshot`) and
/// `pretrain_wm_steps`, both replaced by the resident collector's random-action ring prefill; the
/// EPISODE-shaped collection schedule (`episodes_per_round`), which the resident collector
/// expresses in on-device STEPS instead (`prefill_steps`, `rollout_steps`); and
/// `eval_episodes_real`, since one resident eval is a single fixed-horizon rollout across all
/// `num_envs` lanes rather than a count of episodes.
///
/// `[dreamer] imag_batch` is inert too, but for a different reason: the resident imagination
/// samples its start states with `DreamerResidentConfig::batch_size` (the same minibatch the
/// world-model window update uses), and `wedge::dreamer::resident_dreamer_config` (with its
/// continuous twin `resident_dreamer_config_c`) pins `imag_batch` to it so the `DreamerConfig`
/// handed to the shared `behaviour_losses` describes the batch that actually arrives.
/// `[world_model] batch_size` is therefore the ONE batch knob on this tier. Leaving it unmapped
/// meant a `batch_size = 8` config trained on 64-sequence windows anyway while
/// its archived `config.toml` recorded the 8.
///
/// Two more `[dreamer]` groups are inert on this tier even though the fields exist below:
/// `value_bins` / `adv_return_ema` ARE mapped but then FORCE-PINNED by both resident trainers
/// (`wedge::dreamer::resident_dreamer_config` sets `value_bins = 0`, `adv_return_ema = false` —
/// the resident imagination keeps a scalar critic with per-batch advantage z-norm), which also
/// makes their dependents `value_symlog_range` / `return_ema_decay` unreachable; and the
/// CONTINUOUS-actor recipe toggles `pathwise` / `imagine_hard_latent` / `actor_grad_clip` are not
/// mapped at all (the `..default()` below keeps them off) — the resident continuous Dreamer never
/// dispatches on them (score-function actor, its own latent recipe, bare-Adam actor optimiser;
/// see `wedge::dreamer_continuous`'s module docs for the full not-a-like-for-like-port list).
pub(super) fn dreamer_resident_config(config: &RunConfig) -> crate::Result<DreamerResidentConfig> {
    let d = &config.dreamer;
    let w = &config.world_model;
    let n = config.run.num_envs;
    let default = DreamerResidentConfig::default();
    let replay_cap = validation::lane_rounded_capacity(default.replay_cap, n)?;
    // The imagination AC config the CPU `behaviour_losses` consumes (obs/action dims are env-set
    // inside the trainer). Only the fields the resident path actually reads are mapped.
    let dreamer = DreamerConfig {
        actor_lr: d.actor_lr,
        critic_lr: d.critic_lr,
        gamma: config.train.gamma,
        lambda: d.lambda,
        entropy_coef: d.entropy_coef,
        imag_horizon: d.imag_horizon,
        imag_batch: d.imag_batch,
        // The resident imagination roots replay a prefix out of the device ring, so this
        // depth knob is live on this tier too (its replay SOURCE differs, not its meaning).
        imag_root_prefix: d.imag_root_prefix,
        critic_ema_tau: d.critic_ema_tau,
        value_bins: d.value_bins,
        value_symlog_range: d.value_symlog_range,
        entropy_coef_end: d.entropy_coef_end,
        adv_return_ema: d.adv_return_ema,
        return_ema_decay: d.return_ema_decay,
        ..DreamerConfig::default()
    };
    Ok(DreamerResidentConfig {
        iterations: config.run.steps as usize,
        num_envs: n,
        wm_steps_per_round: d.wm_steps_per_round,
        ac_steps_per_round: d.ac_steps_per_round,
        eval_every: d.eval_every,
        batch_size: w.batch_size,
        window: w.window,
        warmup: w.warmup,
        wm_lr: w.learning_rate,
        overshoot_scale: w.overshoot_scale,
        continue_scale: w.continue_scale,
        rssm: RssmConfig {
            hidden: w.rssm.hidden,
            groups: w.rssm.groups,
            classes: w.rssm.classes,
            feature: w.rssm.feature,
            free_bits: w.rssm.free_bits,
            kl_balance: w.rssm.kl_balance,
            kl_scale: w.rssm.kl_scale,
            // The DreamerV3 recipe. `unimix` reaches EVERY latent read of both resident
            // Dreamers (collection, greedy eval, imagination roots, the world-model recursion and
            // each imagined prior step), so it is live here. `reward_bins`/`reward_symlog_range`
            // are mapped so the resident validators can REFUSE a wide reward head by name — both
            // resident imagination paths decode the reward head as a scalar, so `>= 2` is an
            // applicability error there, not a silently ignored value.
            unimix: w.rssm.unimix,
            reward_bins: w.rssm.reward_bins,
            reward_symlog_range: w.rssm.reward_symlog_range,
            ..RssmConfig::default()
        },
        dreamer,
        replay_cap, // multiple of num_envs
        seed: config.run.seed,
        ..default
    })
}
