//! The CONTINUOUS resident PPO collector: the one async per-iteration body behind every resident
//! continuous PPO cell, reached only through the native and browser adapters in
//! [`super::trainer`].

use crate::toolkit::nets::GaussianParameters;
use burn::optim::{AdamConfig, GradientsParams};
use burn::tensor::{Distribution, Int, Tensor, TensorData};
use cubecl::server::Handle;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use std::path::Path;

use crate::ppo;
use crate::space::ActorCriticC;
use crate::toolkit::smoothness::ActionMeasurements;
use crate::toolkit::{backend, distributions, returns};

use gymnasium::CubeClWgpuBuffer;
use gymnasium::envs::ResidentContinuousEnv;

use crate::wedge::exec::{
    ContinuousGate, ExecMode, IterationHooks, overlay_snapshot, step_admitted_on,
};

use super::trainer;
use super::trainer::ERRORS;
use crate::ppo::PpoConfig;
use crate::run_metadata::WriteDirectory;
use crate::space::{Continuous, ContinuousLossMeta};
use crate::toolkit::progress;
use crate::wedge::ResidentRun;
use crate::{space, validation, wedge};

/// The ONE async implementation body behind every resident CONTINUOUS PPO cell — the
/// discrete body's sibling ([`ppo_resident_body`], whose docs cover the shared read strategy and
/// the adapter split), generic over gymnasium's `ResidentContinuousEnv` rather than the discrete
/// surface. That trait is ALREADY the production dispatch seam for two real shapes — Pendulum
/// (`OBS_DIM = 3`, box ±2) and MountainCarContinuous (`OBS_DIM = 2`, box ±1) — so this body's
/// generalization is exercised by production cells, not a test-only adapter.
///
/// Two continuous-only differences from the discrete body:
///   * every step goes through a `ContinuousGate`, which clamps the sample into the box on the
///     device and adds its NaN flag to the rollout's batched read, so a step reads nothing back;
///   * no phase measurement: only the discrete browser body is instrumented.
///
/// [`ppo_resident_body`]: super::discrete::ppo_resident_body
#[expect(
    clippy::cast_possible_wrap,
    reason = "Each minibatch row selects allocated rollout tensors; the resident gather consumes Burn `Int` (i32) indices in this update loop."
)]
#[expect(
    clippy::too_many_lines,
    reason = "runs continuous resident policy rollouts, updates, and bounded eval"
)]
pub(in crate::wedge::ppo) async fn ppo_resident_continuous_body<
    E: ResidentContinuousEnv + 'static,
>(
    config: &PpoConfig,
    num_envs: usize,
    ckpt_dir: Option<&WriteDirectory>,
    resume: Option<&Path>,
    mode: ExecMode,
    mut hooks: IterationHooks<'_, '_>,
    measurement_slot: &mut Option<ActionMeasurements>,
) -> crate::Result<ResidentRun> {
    use burn::module::Module;
    use cubecl::CubeElement;
    use rand::SeedableRng;
    let mut action_measurements = measurement_slot.take();
    // Ahead of `device()`, so an invalid config costs nothing and touches no GPU state.
    trainer::validate_resident_continuous_config::<E>(config, num_envs)?;
    let env_seed = validation::wrapping_seed(config.seed, 1)?;
    if let Some(measurements) = action_measurements.as_mut() {
        for lane in 0..num_envs {
            wedge::collect_result(measurements.flush_lane(lane))?;
        }
    }
    let dev = backend::device();
    dev.seed(config.seed);
    let (n, k, obs_dim, action_dim) = (num_envs, config.rollout_steps, E::OBS_DIM, E::ACT_DIM);
    let mut rng = StdRng::seed_from_u64(config.seed);

    let mut net: ActorCriticC = ActorCriticC::new(obs_dim, action_dim, config.hidden, &dev);
    let mut optim = AdamConfig::new().init();
    if let Some(dir) = resume {
        (net, optim) = wedge::load_full_state(net, optim, &dir.join("checkpoints"))?;
    }
    let mut curve = Vec::with_capacity(config.iterations);

    // ONE resident env + one persistent per-lane return accumulator for the whole run — see
    // [`ppo_resident_body`] for why a per-iteration rebuild truncated the state distribution.
    let mut env = wedge::build_continuous_env::<E>(n, env_seed)?;
    // The collector's ONE expected device: every lease is checked against it before it is bridged.
    let env_device = env.device().clone();
    let client = wedge::wgpu_client(&env_device);
    // Device-only reset (no host read); a provider failure stops the run here.
    env.try_reset().map_err(wedge::bridge_error)?;
    // Only collection steps move this env, so after this lease each step's attached observation is
    // the next step's input and the rollout's bootstrap.
    let mut obs_lease = env
        .obs_packed_buffer()
        .map_err(wedge::bridge_error)
        .map_err(wedge::collect_error)?;
    let mut ep_ret = vec![0.0f32; n];

    // Box rows and gate bounds are run constants; building them consumes no RNG or fp operations.
    let (half_row, mid_row) =
        trainer::action_box_rows(E::ACTION_LOW_PER_DIM, E::ACTION_HIGH_PER_DIM, &dev);
    let loss_half = half_row.clone();
    let loss_mid = mid_row
        .clone()
        .unwrap_or_else(|| Tensor::zeros([1, action_dim], &dev));
    let mut gate = ContinuousGate::new::<E>(n, &dev);

    for iteration in 0..config.iterations {
        let net_valid = net.valid();
        let mut obs_leases: Vec<CubeClWgpuBuffer> = Vec::with_capacity(k);
        // Keep actions rank-1: `float_handle` takes flat bytes; host reads chunk by `n * action_dim`.
        let mut action_tensors: Vec<Tensor<1>> = Vec::with_capacity(k);
        let mut reward_handles: Vec<Handle> = Vec::with_capacity(k);
        let mut term_handles: Vec<Handle> = Vec::with_capacity(k);
        let mut first_handles: Vec<Handle> = Vec::with_capacity(k);
        let mut trunc_tensors: Vec<Tensor<1>> = Vec::with_capacity(k);
        let mut value_tensors: Vec<Tensor<1>> = Vec::with_capacity(k);
        let mut oldlp_tensors: Vec<Tensor<1>> = Vec::with_capacity(k);
        for _ in 0..k {
            let obs_t = wedge::collect_result(wedge::bridge_obs_dim(
                obs_lease.clone(),
                n,
                obs_dim,
                &env_device,
            ))?;
            let GaussianParameters {
                mean: mean_raw,
                log_std,
            } = net_valid.actor.forward(obs_t.clone());
            let value = net_valid.critic.raw(obs_t).reshape([n]);
            let std = log_std.clone().exp();
            // A symmetric box skips the midpoint add; see [`bounded_mean`].
            let bounded = trainer::bounded_mean(mean_raw, &half_row, mid_row.as_ref());
            // Sampling `[n, action_dim]` preserves draw order and count when `action_dim = 1`.
            let eps = Tensor::<2>::random([n, action_dim], Distribution::Normal(0.0, 1.0), &dev);
            let action = bounded + std.mul(eps.clone()); // [n, action_dim] unclipped action

            // log N(sample | μ, σ) = -½ε² - logσ - ½ln2π (with pre = μ + σ·ε → (pre-μ)/σ = ε).
            // `gaussian_log_density` sums action dimensions to one log-probability per lane.
            let logp = distributions::gaussian_log_density(eps, log_std).reshape([n]);
            // Keep actions flat for the gate; at `action_dim = 1`, `[n * action_dim]` is `[n]`.
            let action_flat = action.reshape([n * action_dim]);
            // The env executes the sample CLIPPED to its box, the loss keeps the RAW sample — the
            // CPU continuous space's convention (`space.rs`: "the env gets the CLIPPED action, the
            // rollout stores the RAW value"). Pendulum's kernel clamps the torque itself, but
            // MountainCarContinuous deliberately penalises the RAW action (`-0.1·a²`, matching
            // Gymnasium), so an unclipped sample would give the GPU tier a different — and
            // unbounded-below — reward function from its CPU sibling on the same config.
            // The gate's tiled bounds make this clamp elementwise, with no broadcast or rounding;
            // a NaN sample fails the rollout read below.
            let executed = wedge::collect_result(gate.admit(action_flat.clone()))?;
            // SAFETY: this thread built `executed` and `env`.
            let step = unsafe { step_admitted_on(&mut env, executed, mode) }.await;
            let step = wedge::collect_result(step)?;
            // The kernel's step cap arrives on its own typed `truncated` channel (see
            // [`crate::wedge::step_truncated`]), so the two boundary kinds are simply read apart:
            // a capped step's `s_final` is an ordinary state whose `γ·V(s_final)` GAE must keep —
            // see [`wedge::boundaries_from_terminated_continuous`]. Retained as a device tensor and
            // exported with the other columns, so this channel adds no host read.
            let trunc_t =
                wedge::collect_result(wedge::step_truncated(&step, n, &env_device))?.float();

            obs_leases.push(obs_lease);
            obs_lease = step
                .observation_buffer()
                .map_err(wedge::bridge_error)
                .map_err(wedge::collect_error)?;
            action_tensors.push(action_flat);
            reward_handles.push(wedge::collect_result(wedge::step_reward_handle(&step))?);
            term_handles.push(wedge::collect_result(wedge::step_terminated_handle(&step))?);
            first_handles.push(wedge::collect_result(wedge::step_first_handle(&step))?);
            trunc_tensors.push(trunc_t);
            value_tensors.push(value);
            oldlp_tensors.push(logp);
        }
        // ONE batched read per rollout (see [`ppo_resident_body`]): the bootstrap, per-step values,
        // truncation flags and the gate's NaN flag in one device tensor, the raw actions while
        // measuring, and the env's reward, terminated and first columns.
        let boot_t = net_valid
            .critic
            .raw(wedge::collect_result(wedge::bridge_obs_dim(
                obs_lease.clone(),
                n,
                obs_dim,
                &env_device,
            ))?)
            .reshape([n]);
        let values_t = Tensor::cat(value_tensors, 0);
        let trunc_t = Tensor::cat(trunc_tensors, 0);
        // Flat `[k·n·action_dim]`, ordered by step `t`, lane, then action dimension.
        let action_all = Tensor::cat(action_tensors, 0);
        let read_actions = action_measurements.is_some();
        let (head_t, flag_folded) = gate.fold(Tensor::cat(vec![boot_t, values_t, trunc_t], 0));
        let mut handles = vec![wedge::float_handle(head_t)];
        if read_actions {
            handles.push(wedge::float_handle(action_all.clone()));
        }
        let head = handles.len();
        handles.extend(reward_handles);
        handles.extend(term_handles);
        handles.extend(first_handles);
        let bytes = client
            .read_async(handles)
            .await
            .map_err(|error| ERRORS.backend(mode, "rollout read", error))
            .map_err(wedge::collect_error)?;
        if bytes.len() != head + 3 * k {
            return Err(wedge::collect_error(ERRORS.component(
                mode,
                &format!(
                    "rollout read returned {} buffers, expected {}",
                    bytes.len(),
                    head + 3 * k
                ),
            )));
        }
        let floats = wedge::collect_result(ContinuousGate::unfold(
            f32::from_bytes(&bytes[0]),
            flag_folded,
            ERRORS,
            mode,
        ))?;
        if floats.len() != (2 * k + 1) * n {
            return Err(wedge::collect_error(ERRORS.component(
                mode,
                &format!(
                    "value read returned {} values, expected {}",
                    floats.len(),
                    (2 * k + 1) * n
                ),
            )));
        }
        let boot = floats[..n].to_vec();
        let values: Vec<Vec<f32>> = floats[n..(k + 1) * n]
            .chunks(n)
            .map(<[f32]>::to_vec)
            .collect();
        let truncateds: Vec<Vec<f32>> = floats[(k + 1) * n..]
            .chunks(n)
            .map(<[f32]>::to_vec)
            .collect();
        let scalar_bytes = &bytes[head..];
        let rewards: Vec<Vec<f32>> = scalar_bytes[..k]
            .iter()
            .map(|b| f32::from_bytes(b).to_vec())
            .collect();
        let terminateds: Vec<Vec<u32>> = scalar_bytes[k..2 * k]
            .iter()
            .map(|b| u32::from_bytes(b).to_vec())
            .collect();
        let firsts: Vec<Vec<u32>> = scalar_bytes[2 * k..]
            .iter()
            .map(|b| u32::from_bytes(b).to_vec())
            .collect();
        // the measured value is the EXECUTED action, re-derived on the host from these raw
        // samples by the same exact per-dimension clamp — no extra device read.
        if let Some(measurements) = action_measurements.as_mut() {
            let act_flat = f32::from_bytes(&bytes[1]);
            if act_flat.len() != k * n * action_dim {
                return Err(wedge::collect_error(ERRORS.component(
                    mode,
                    &format!(
                        "action read returned {} values, expected {}",
                        act_flat.len(),
                        k * n * action_dim
                    ),
                )));
            }
            // One row-major action row per step; at `action_dim = 1`, it is the scalar row.
            let acts: Vec<Vec<f32>> = act_flat
                .chunks(n * action_dim)
                .map(<[f32]>::to_vec)
                .collect();
            wedge::collect_result(wedge::record_resident_continuous_action_grid(
                wedge::ContinuousActionGrid {
                    family: "PPO continuous",
                    measurements,
                    actions: &acts,
                    firsts: &firsts,
                    rollout_steps: k,
                    num_envs: n,
                    low: E::ACTION_LOW_PER_DIM,
                    high: E::ACTION_HIGH_PER_DIM,
                },
            ))?;
            hooks.close_measurement_interval(measurements, iteration as u64)?;
        }

        let point = wedge::mean_episode_return_carry(&rewards, &firsts, n, k, &mut ep_ret);
        curve.push(point);

        // The CONTINUOUS boundary grid, built from the env's OWN two channels: a capped step is a
        // TRUNCATION carrying `V(s_final) = value[t+1]` rather than an absorbing terminal (see
        // [`wedge::boundaries_from_terminated_continuous`]). On resident Pendulum the cap is the
        // ONLY boundary there is, so this is the difference between bootstrapping every episode end
        // and bootstrapping none of them.
        let boundary = wedge::boundaries_from_terminated_continuous(
            &terminateds,
            &truncateds,
            &values,
            &boot,
            n,
            k,
        );
        let returns::AdvantageEstimates {
            advantages: adv2,
            returns: ret2,
        } = returns::gae(
            &rewards,
            &values,
            &boundary,
            &boot,
            config.gamma,
            config.gae_lambda,
        );

        let batch = k * n;
        let (mut adv, mut ret) = (Vec::with_capacity(batch), Vec::with_capacity(batch));
        for t in 0..k {
            for lane in 0..n {
                adv.push(adv2[t][lane]);
                ret.push(ret2[t][lane]);
            }
        }
        // Autoreset launches dropped from the trained rows + the advantage normalisation — see
        // [`ppo_resident_body`].
        let rows = wedge::training_rows_normalized_adv(&mut adv, &firsts, n, k);

        let mut obs_parts: Vec<Tensor<2>> = Vec::with_capacity(obs_leases.len());
        for lease in obs_leases {
            obs_parts.push(Tensor::from_inner(wedge::update_result(
                wedge::bridge_obs_dim(lease, n, obs_dim, &env_device),
            )?));
        }
        let obs_all = Tensor::cat(obs_parts, 0); // [K*N, obs_dim]

        // The rollout's raw actions and their log-probs, still on the device, as untracked
        // constants. At `action_dim = 1`, `[batch, action_dim]` is the scalar `[batch, 1]` layout.
        let act_all =
            Tensor::<2>::from_inner(action_all.without_autodiff().reshape([batch, action_dim]));
        let oldlp_all = Tensor::<1>::from_inner(Tensor::cat(oldlp_tensors, 0).without_autodiff());
        let adv_all = Tensor::<1>::from_data(TensorData::new(adv, [batch]), &dev);
        let ret_all = Tensor::<1>::from_data(TensorData::new(ret, [batch]), &dev);
        let minibatch = ppo::minibatch_size(rows.len(), config.minibatches);
        let mut idxs: Vec<usize> = rows;
        for _ in 0..config.epochs {
            idxs.shuffle(&mut rng);
            for mb in idxs.chunks(minibatch) {
                let mb_i: Vec<i32> = mb.iter().map(|&j| j as i32).collect();
                let mb_idx = Tensor::<1, Int>::from_ints(mb_i.as_slice(), &dev);
                let mb_obs = obs_all.clone().select(0, mb_idx.clone());
                let mb_act = act_all.clone().select(0, mb_idx.clone());
                let mb_oldlp = oldlp_all.clone().select(0, mb_idx.clone());
                let mb_adv = adv_all.clone().select(0, mb_idx.clone());
                let mb_ret = ret_all.clone().select(0, mb_idx);

                // Reuse precomputed box rows. Symmetric bounds give zero midpoint
                // and scalar half-width.
                let loss = space::ppo_loss::<Continuous>(
                    &net.actor,
                    &net.critic,
                    &ContinuousLossMeta {
                        midpoint: loss_mid.clone(),
                        half_range: loss_half.clone(),
                    },
                    mb_obs,
                    mb_act,
                    mb_oldlp,
                    mb_adv,
                    mb_ret,
                    config.clip,
                    config.value_coef,
                    config.entropy_coef,
                );
                let grads = GradientsParams::from_grads(loss.backward(), &net);
                net = optim.step(config.learning_rate, net, grads);
            }
        }

        // The run orchestrator's per-iteration seam — see [`ppo_resident_body`]. Native only: the
        // browser adapter never ticks (its host is the UI callback below).
        if hooks.tick {
            progress::resident_tick(iteration as u64, Some(point))?;
        }

        // Overlay snapshot (post-update, browser adapter only): async-read the collection env's
        // current packed obs (E::OBS_DIM wide), hand the first M lanes ([M, obs_dim] row-major) to the
        // callback for the swarm. An EXTRA read that samples no RNG and feeds no training, so the
        // curve stays bit-for-bit identical.
        if let Some(on_iteration) = hooks.on_iteration.as_mut() {
            let snapshot = overlay_snapshot(
                wedge::resident_obs(&env, n, obs_dim, &env_device)?,
                ERRORS,
                mode,
            )
            .await?;
            on_iteration(iteration, point, &snapshot);
        }
        hooks.publish_measurement()?;
        if hooks.should_stop.is_some_and(|should_stop| should_stop()) {
            break;
        }
    }

    if let Some(measurements) = action_measurements.as_mut() {
        for lane in 0..n {
            wedge::collect_result(measurements.flush_lane(lane))?;
        }
    }
    let saved = wedge::save_full_state(net, &optim, ckpt_dir)
        .map_err(|error| error.at_phase(crate::TrainerPhase::Checkpoint))?;
    *measurement_slot = action_measurements;
    Ok(ResidentRun {
        curve,
        checkpoints: saved,
    })
}
