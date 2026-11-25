//! The DISCRETE resident PPO collector: the one async per-iteration body behind every resident
//! discrete PPO cell, reached only through the native and browser adapters in [`super::trainer`].

use burn::optim::{AdamConfig, GradientsParams};
use burn::tensor::{Int, Tensor, TensorData, activation};
use cubecl::server::Handle;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use std::path::Path;

use crate::ppo;
use crate::space::ActorCritic;
use crate::toolkit::smoothness::ActionMeasurements;
use crate::toolkit::{backend, returns};

use gymnasium::CubeClWgpuBuffer;

use crate::wedge::exec::{ExecMode, IterationHooks, ResidentDiscreteExt};

use super::trainer::{self, ERRORS};
use crate::ppo::PpoConfig;
use crate::run_metadata::WriteDirectory;
use crate::space::Discrete;
use crate::toolkit::progress;
use crate::wedge::{Lap, ResidentRun, exec};
use crate::{space, validation, wedge};

/// The ONE async implementation body behind every resident DISCRETE PPO cell. The adapters around
/// it differ only in the [`IterationHooks`] they attach, the checkpoint IO they request, and the
/// [`ExecMode`] error label and browser-only phase-measurement option. Wasm-safe by construction:
/// every GPU→host read is `.await`ed (synchronous reads panic on wasm), and on native those
/// awaited reads resolve on the same wgpu device through the same `read_async`.
///
/// Read strategy: one `read_async(Vec<Handle>)` per rollout. It carries the bootstrap and per-step
/// values (one device tensor), the executed actions while measuring, and the env's reward,
/// terminated and first columns, in handle order. The rollout log-probs and actions the update
/// trains on stay on the device.
///
/// What each adapter preserves:
///   * native ([`run_ppo_resident_admitted_on`]): warm-start `resume`, end-of-run checkpoint via
///     [`wedge::save_full_state`], and the run orchestrator's per-iteration `resident_tick` seam
///     (`hooks.tick`) — the crash-safe partial curve + clean Ctrl-C abort boundary. No callback,
///     so the browser's extra snapshot read never runs, and no phase measurement.
///   * browser ([`train_ppo_resident_browser_admitted`]): the `on_iteration` UI callback with its
///     post-update `[M, OBS_DIM]` obs snapshot (an EXTRA read that neither samples RNG nor feeds
///     training — the parity test pins that the curve is identical without it), the cooperative
///     `should_stop` early break, the opt-in `?measure=1` phase timing (which suppresses the
///     overlay snapshot and feeds the callback an empty one), and NO filesystem traffic
///     (`ckpt_dir`/`resume` stay `None`).
///
/// [`run_ppo_resident_admitted_on`]: super::trainer::run_ppo_resident_admitted_on
/// [`train_ppo_resident_browser_admitted`]: super::trainer::train_ppo_resident_browser_admitted
#[expect(
    clippy::cast_possible_wrap,
    reason = "Each minibatch row selects allocated rollout tensors; the resident gather consumes Burn `Int` (i32) indices in this update loop."
)]
#[expect(
    clippy::too_many_lines,
    reason = "runs discrete resident policy rollouts, minibatch updates, and eval"
)]
pub(in crate::wedge::ppo) async fn ppo_resident_body<Env: ResidentDiscreteExt>(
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
    trainer::validate_resident_discrete_config::<Env>(config, num_envs)?;
    let env_seed = validation::wrapping_seed(config.seed, 1)?;
    if let Some(measurements) = action_measurements.as_mut() {
        for lane in 0..num_envs {
            wedge::collect_result(measurements.flush_lane(lane))?;
        }
    }
    let dev = backend::device();
    dev.seed(config.seed);
    let (n, k) = (num_envs, config.rollout_steps);
    let mut rng = StdRng::seed_from_u64(config.seed);

    let mut net: ActorCritic = ActorCritic::new(Env::OBS_DIM, config.hidden, Env::N_ACTIONS, &dev);
    let mut optim = AdamConfig::new().init();
    if let Some(dir) = resume {
        (net, optim) = wedge::load_full_state(net, optim, &dir.join("checkpoints"))?;
    }
    let mut curve = Vec::with_capacity(config.iterations);

    // ONE resident env for the whole run, as the off-policy residents already do (`sac`/`dqn`): its
    // lanes autoreset ACROSS iterations, so collection keeps sampling the policy's OWN state
    // distribution. A per-iteration env would restart every lane at an episode start each rollout,
    // so PPO would only see the first `rollout_steps` steps of an episode — the CPU trainer keeps
    // its envs and `obs_state` alive across rollouts for the same reason (an episode may span
    // several fixed-length rollouts).
    let mut env = Env::build(n, env_seed)?;
    // The collector's ONE expected device: every lease is checked against it before it is bridged.
    let env_device = env.device().clone();
    let client = wedge::wgpu_client(&env_device);
    // Device-only reset (no host read, so the browser runs it too); a provider failure stops the
    // run here.
    exec::reset_discrete_env(&mut env)?;
    // Per-lane accumulating episode return, persisting across iterations now that an episode can
    // span rollouts, so the curve reports WHOLE-episode returns (see `mean_episode_return_carry`).
    let mut ep_ret = vec![0.0f32; n];

    for iteration in 0..config.iterations {
        // Opt-in phase measurement — a BROWSER-perf facility (off in normal runs: no timers, no
        // barriers, snapshot intact), so the native adapter never reads the flag. See [`ExecMode`].
        let measure = mode == ExecMode::Browser && wedge::measuring();

        // ---- On-device collection: retain each step's obs handle + on-device value & old log-prob;
        // batch-read the scalars at the end (obs never leaves the GPU). ----
        let net_valid = net.valid();
        let mut obs_leases: Vec<CubeClWgpuBuffer> = Vec::with_capacity(k);
        let mut action_tensors: Vec<Tensor<2, Int>> = Vec::with_capacity(k);
        let mut reward_handles: Vec<Handle> = Vec::with_capacity(k);
        let mut term_handles: Vec<Handle> = Vec::with_capacity(k);
        let mut first_handles: Vec<Handle> = Vec::with_capacity(k);
        let mut value_tensors: Vec<Tensor<1>> = Vec::with_capacity(k);
        let mut oldlp_tensors: Vec<Tensor<1>> = Vec::with_capacity(k);
        let lap_collect = measure.then(Lap::now);
        for _ in 0..k {
            let obs_lease = env
                .obs_packed_buffer()
                .map_err(wedge::bridge_error)
                .map_err(wedge::collect_error)?;
            let obs_t = wedge::collect_result(wedge::bridge_obs_dim(
                obs_lease.clone(),
                n,
                Env::OBS_DIM,
                &env_device,
            ))?;
            let logits = net_valid.logits(obs_t.clone());
            let value = net_valid.value(obs_t).reshape([n]);
            let (action_t, step) = wedge::collect_result(exec::sample_and_step_discrete_env(
                &mut env,
                logits.clone(),
                &dev,
            ))?;
            let logp = activation::log_softmax(logits, 1)
                .gather(1, action_t.clone())
                .reshape([n]);
            obs_leases.push(obs_lease);
            action_tensors.push(action_t);
            reward_handles.push(wedge::collect_result(wedge::step_reward_handle(&step))?);
            term_handles.push(wedge::collect_result(wedge::step_terminated_handle(&step))?);
            first_handles.push(wedge::collect_result(wedge::step_first_handle(&step))?);
            value_tensors.push(value);
            oldlp_tensors.push(logp);
        }
        // Barrier so `collect` captures the collection's real GPU+host cost, not just its queueing.
        let collect_ms = match &lap_collect {
            Some(l) => {
                client
                    .sync()
                    .await
                    .map_err(|error| ERRORS.backend(mode, "collection sync", error))
                    .map_err(wedge::collect_error)?;
                l.ms()
            }
            None => 0.0,
        };
        let lap_read = measure.then(Lap::now);

        // ONE batched read per rollout — see the body docs above.
        let boot_t = net_valid
            .value(wedge::collect_result(exec::resident_discrete_obs(
                &env,
                n,
                &env_device,
            ))?)
            .reshape([n]);
        let values_t = Tensor::cat(value_tensors, 0);
        // Row `t·n + lane`, the order the update's flat rows use.
        let action_all = Tensor::cat(
            action_tensors.into_iter().map(|a| a.reshape([n])).collect(),
            0,
        );
        let read_actions = action_measurements.is_some();
        let mut handles = vec![wedge::float_handle(Tensor::cat(vec![boot_t, values_t], 0))];
        if read_actions {
            handles.push(wedge::int_handle(action_all.clone()));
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
        let floats = f32::from_bytes(&bytes[0]);
        if floats.len() != (k + 1) * n {
            return Err(wedge::collect_error(ERRORS.component(
                mode,
                &format!(
                    "value read returned {} values, expected {}",
                    floats.len(),
                    (k + 1) * n
                ),
            )));
        }
        let boot = floats[..n].to_vec();
        let values: Vec<Vec<f32>> = floats[n..].chunks(n).map(<[f32]>::to_vec).collect();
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
        if let Some(measurements) = action_measurements.as_mut() {
            let action_flat = i32::from_bytes(&bytes[1]);
            if action_flat.len() != k * n {
                return Err(wedge::collect_error(ERRORS.component(
                    mode,
                    &format!(
                        "action read returned {} values, expected {}",
                        action_flat.len(),
                        k * n
                    ),
                )));
            }
            let actions: Vec<Vec<i32>> = action_flat.chunks(n).map(<[i32]>::to_vec).collect();
            wedge::collect_result(wedge::record_resident_discrete_action_grid(
                "PPO",
                measurements,
                &actions,
                &firsts,
                k,
                n,
                Env::N_ACTIONS,
            ))?;
            hooks.close_measurement_interval(measurements, iteration as u64)?;
        }
        // The awaited reads above already synced; capture their cost and start the update timer.
        let read_ms = lap_read.as_ref().map_or(0.0, Lap::ms);
        let lap_update = measure.then(Lap::now);

        let point = wedge::mean_episode_return_carry(&rewards, &firsts, n, k, &mut ep_ret);
        curve.push(point);

        // `boundary[t]` = how step t ended its episode, read from the env's OWN `terminated` column
        // so it is defined on the horizon step too (see [`wedge::boundaries_from_terminated`],
        // which also explains why every resident boundary is an absorbing termination); the horizon
        // step then bootstraps via `boot` only when it did NOT terminate.
        let boundary = wedge::boundaries_from_terminated(&terminateds, n, k);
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

        // Flatten t-major (row t*N + lane), matching the obs cat order.
        let batch = k * n;
        let (mut adv, mut ret) = (Vec::with_capacity(batch), Vec::with_capacity(batch));
        for t in 0..k {
            for lane in 0..n {
                adv.push(adv2[t][lane]);
                ret.push(ret2[t][lane]);
            }
        }
        // The rows the update may train on: every flat row EXCEPT the kernel's autoreset launches
        // (see [`wedge::training_rows_normalized_adv`]) — those hold the finished episode's
        // terminal obs, an action the env discarded and r = 0, so the surrogate would push an
        // unexecuted action and the critic would regress V(terminal) toward γ·V(fresh init). They
        // stay in the GAE arrays (the recursion is cut at the real terminal by `done[t-1]`, so
        // their advantage never leaks backward) and are simply never put in the minibatch index set
        // — nor in the statistics the surviving rows are normalised against.
        let rows = wedge::training_rows_normalized_adv(&mut adv, &firsts, n, k);

        // ---- Clipped-surrogate + value + entropy update over K epochs of minibatches. Obs sourced
        // from the retained DEVICE handles (never read to host), bridged + cat to `[K*N, OBS_DIM]`
        // on the autodiff backend; minibatches gathered on-device via `select`. ----
        let mut obs_parts: Vec<Tensor<2>> = Vec::with_capacity(obs_leases.len());
        for lease in obs_leases {
            obs_parts.push(Tensor::from_inner(wedge::update_result(
                wedge::bridge_obs_dim(lease, n, Env::OBS_DIM, &env_device),
            )?));
        }
        let obs_all = Tensor::cat(obs_parts, 0); // [K*N, OBS_DIM]
        // The rollout's actions and their log-probs, still on the device, as untracked constants.
        let act_all = Tensor::<1, Int>::from_inner(action_all.without_autodiff());
        let oldlp_all = Tensor::<1>::from_inner(Tensor::cat(oldlp_tensors, 0).without_autodiff());
        let adv_all = Tensor::<1>::from_data(TensorData::new(adv, [batch]), &dev);
        let ret_all = Tensor::<1>::from_data(TensorData::new(ret, [batch]), &dev);
        // The CPU tier's `div_ceil` splitter, NOT `rows.len() / minibatches`: the trained row count
        // is `k·n` minus one row per episode boundary, so it is essentially never divisible by
        // `minibatches` and flooring would make `chunks` emit a ragged tail EVERY epoch — one extra
        // full-`lr` Adam step on a handful of samples (see [`minibatch_size`]).
        let minibatch = ppo::minibatch_size(rows.len(), config.minibatches);
        let mut idxs: Vec<usize> = rows;
        for _ in 0..config.epochs {
            idxs.shuffle(&mut rng);
            for mb in idxs.chunks(minibatch) {
                let m = mb.len();
                let mb_i: Vec<i32> = mb.iter().map(|&j| j as i32).collect();
                let mb_idx = Tensor::<1, Int>::from_ints(mb_i.as_slice(), &dev);
                let mb_obs = obs_all.clone().select(0, mb_idx.clone());
                let mb_act = act_all.clone().select(0, mb_idx.clone()).reshape([m, 1]);
                let mb_oldlp = oldlp_all.clone().select(0, mb_idx.clone());
                let mb_adv = adv_all.clone().select(0, mb_idx.clone());
                let mb_ret = ret_all.clone().select(0, mb_idx);

                let loss = space::ppo_loss::<Discrete>(
                    &net.actor,
                    &net.critic,
                    &(),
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

        // The run orchestrator's per-iteration seam (`crate::IterationHook` + the crash-safe partial
        // curve) — how a Python caller's Ctrl-C aborts this loop on a clean boundary, and how a run
        // killed mid-training still leaves the iterations it finished. No-op when nobody observes.
        // This path pushes a curve point EVERY iteration, so every tick carries one. Native only:
        // the browser adapter never ticks (its host is the UI callback below).
        if hooks.tick {
            progress::resident_tick(iteration as u64, Some(point))?;
        }

        // Measuring: barrier so `update` captures the epochs/minibatches' real cost, log the split,
        // and SKIP the overlay snapshot (UI is suppressed while measuring) — feed the callback an
        // empty snapshot so the curve/stop bookkeeping is unchanged. Otherwise the overlay snapshot
        // (post-update): async-read the env's current packed obs and hand the first M lanes
        // ([M, OBS_DIM] row-major) to the callback for the swarm. An EXTRA read that samples no RNG
        // and feeds no training, so the curve stays bit-for-bit identical. Browser adapter only —
        // the native adapter attaches no callback, so neither branch does any work there.
        if measure {
            client
                .sync()
                .await
                .map_err(|error| ERRORS.backend(mode, "update sync", error))
                .map_err(wedge::update_error)?;
            let update_ms = lap_update.as_ref().map_or(0.0, Lap::ms);
            log::info!(
                target: "oniro::wedge::ppo",
                "[measure] ppo it={iteration} n={n} k={k} collect={collect_ms:.1}ms read={read_ms:.1}ms update={update_ms:.1}ms"
            );
            if let Some(on_iteration) = hooks.on_iteration.as_mut() {
                on_iteration(iteration, point, &[]);
            }
        } else if let Some(on_iteration) = hooks.on_iteration.as_mut() {
            let snapshot = exec::overlay_snapshot(
                exec::resident_discrete_obs(&env, n, &env_device)?,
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
    let output = ResidentRun {
        curve,
        checkpoints: saved,
    };
    *measurement_slot = action_measurements;
    Ok(output)
}
