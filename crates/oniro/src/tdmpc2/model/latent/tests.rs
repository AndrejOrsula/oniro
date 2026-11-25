use super::TdMpc2ContinuousModel;
use crate::tdmpc2;
use crate::tdmpc2::model::{MAX_PLANNED_EVAL_HOST_BYTES, planner};
use crate::tdmpc2_continuous::TdMpc2ContinuousConfig;
use crate::toolkit::nets::GaussianParameters;
use crate::toolkit::{backend, nets};
use burn::tensor::{Tensor, TensorData, activation};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, StandardNormal};

#[test]
fn planned_eval_host_budget_prices_every_live_column_and_result_capacity() {
    let budget = tdmpc2::planned_eval_host_budget(256, 100_000)
        .expect("the largest currently admitted resident evaluation must remain bounded");
    assert_eq!(budget.device_to_host_transfers, 2);
    assert_eq!(budget.mapped_column_allocations, 200_000);
    assert_eq!(budget.decoded_column_allocations, 200_000);
    assert_eq!(budget.live_column_buffers, 400_000);
    assert_eq!(budget.column_payload_bytes, 409_600_000);
    assert_eq!(budget.column_descriptor_bytes, 25_600_000);
    assert_eq!(budget.return_capacity_bytes, 204_800_000);
    assert_eq!(budget.estimated_peak_bytes, 640_000_000);
    assert_eq!(budget.reserve_bytes, 160_000_000);
    assert_eq!(budget.required_bytes, 800_000_000);
    assert!(budget.required_bytes <= MAX_PLANNED_EVAL_HOST_BYTES);
}

#[test]
fn planned_eval_host_budget_refuses_zero_overflow_and_over_budget_shapes() {
    let byte_budget = MAX_PLANNED_EVAL_HOST_BYTES.to_string();
    for (lanes, steps, expected) in [
        (0, 1, "nonzero"),
        (1, 0, "nonzero"),
        (usize::MAX, 2, "overflows"),
        (256, 200_000, byte_budget.as_str()),
    ] {
        let error = tdmpc2::planned_eval_host_budget(lanes, steps)
            .expect_err("an unsafe planned-evaluation host shape must be refused");
        assert!(
            error.contains(expected),
            "{lanes} lanes × {steps} steps: expected {expected:?} in {error:?}"
        );
    }
}

/// A reference copy of the single-env MPPI planner, reproduced as an independent ORACLE for
/// [`plan_batch_matches_plan_at_n1`]: the same policy-prior rollout, candidate draw, on-device
/// scoring, finite-score sanitisation, elite sort and softmax refit as
/// [`TdMpc2ContinuousModel::plan_batch`], written out again WITHOUT the env-major indexing.
/// Production code reaches none of it — the batched body is entered at `n_env == 1` instead — and
/// the equivalence test below is what makes that reuse a proof rather than an assumption (the
/// resident oracle, `sync_plan_batch_resident_oracle`, uses the same idiom).
#[expect(
    clippy::many_single_char_names,
    reason = "names follow the TD-MPC2 MPPI planner notation (horizon h, action dim d, latent z, action a, Q-ensemble q)"
)]
#[expect(
    clippy::too_many_lines,
    reason = "keeps the single-env planner oracle intact for parity checks"
)]
fn single_env_plan_oracle(
    m: &TdMpc2ContinuousModel,
    z0: &Tensor<2>,
    rng: &mut StdRng,
) -> (Vec<f32>, Vec<f32>) {
    use burn::module::Module;
    let cfg = &m.spec;
    let h = cfg.horizon;
    let d = m.act_dim;
    let n_sample = cfg.plan_samples;
    let n_pi = cfg.plan_pi_samples;
    let n = n_sample + n_pi;
    let device = &m.device;
    let model = m.nets().model.valid();
    let policy = m.policy_net().valid();
    let q = m.nets().q.valid();
    let mid = m.action_mid.clone().inner();
    let half_t = m.action_half.clone().inner();

    let half: Vec<f32> = m
        .action_low
        .iter()
        .zip(&m.action_high)
        .map(|(lo, hi)| 0.5 * (hi - lo))
        .collect();
    let mut mean = vec![vec![0.0f32; d]; h];
    let mut std = vec![vec![0.0f32; d]; h];
    for t in 0..h {
        for k in 0..d {
            mean[t][k] = 0.5 * (m.action_low[k] + m.action_high[k]);
            std[t][k] = cfg.plan_init_std * half[k];
        }
    }

    let mut pi_actions: Vec<Vec<f32>> = Vec::with_capacity(h); // [h][n_pi * d]
    if n_pi > 0 {
        let mut z = z0.clone().repeat_dim(0, n_pi).detach();
        for _ in 0..h {
            let GaussianParameters { mean: mu, log_std } = policy.forward(z.clone());
            let noise: Vec<f32> = (0..n_pi * d)
                .map(|_| <StandardNormal as Distribution<f32>>::sample(&StandardNormal, rng))
                .collect();
            let eps = Tensor::<2>::from_data(TensorData::new(noise, [n_pi, d]), device);
            let a = planner::squash_action(mu + log_std.exp().mul(eps), &mid, &half_t);
            let a_host = a
                .clone()
                .into_data()
                .try_to_vec::<f32>()
                .expect("pi action export");
            pi_actions.push(a_host);
            z = model.step(z, a).detach();
        }
    }

    let z_init = z0.clone().repeat_dim(0, n).detach();

    for _ in 0..cfg.plan_iters {
        let mut acts: Vec<Vec<f32>> = Vec::with_capacity(h);
        for t in 0..h {
            let mut step_actions = vec![0.0f32; n * d];
            for i in 0..n_sample {
                for k in 0..d {
                    let eps: f32 =
                        <StandardNormal as Distribution<f32>>::sample(&StandardNormal, rng);
                    step_actions[i * d + k] =
                        (mean[t][k] + std[t][k] * eps).clamp(m.action_low[k], m.action_high[k]);
                }
            }
            if n_pi > 0 {
                step_actions[n_sample * d..].copy_from_slice(&pi_actions[t]);
            }
            acts.push(step_actions);
        }

        let mut z = z_init.clone();
        let mut score = Tensor::<2>::zeros([n, 1], device);
        let mut survival = Tensor::<2>::ones([n, 1], device);
        let mut discount = 1.0f32;
        for step_actions in &acts {
            let a = Tensor::<2>::from_data(TensorData::new(step_actions.clone(), [n, d]), device);
            let reward = model.predict_reward(z.clone(), a.clone()).detach();
            let cont = activation::sigmoid(model.cont_logit(z.clone(), a.clone())).detach();
            score = score + survival.clone().mul(reward).mul_scalar(discount);
            survival = survival.mul(cont);
            z = model.step(z, a).detach();
            discount *= cfg.gamma;
        }
        let a_term = planner::policy_mean_squashed(&policy, z.clone(), &mid, &half_t);
        let vterm = nets::ensemble_min(&q.forward_all(z, a_term));
        score = score + survival.mul(vterm).mul_scalar(discount);
        let scores: Vec<f32> = score
            .into_data()
            .try_to_vec::<f32>()
            .expect("score export")
            .into_iter()
            .map(|s| if s.is_finite() { s } else { f32::MIN })
            .collect();

        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| scores[j].total_cmp(&scores[i]));
        let elites = &order[..cfg.plan_elites.min(n)];
        let best = scores[elites[0]];
        let weights: Vec<f32> = elites
            .iter()
            .map(|&i| ((scores[i] - best) * cfg.plan_temperature).exp())
            .collect();
        let wsum = weights.iter().sum::<f32>().max(1e-9);

        for t in 0..h {
            for k in 0..d {
                let mut mu = 0.0f32;
                for (w, &i) in weights.iter().zip(elites) {
                    mu += w * acts[t][i * d + k];
                }
                mu /= wsum;
                let mut v = 0.0f32;
                for (w, &i) in weights.iter().zip(elites) {
                    let delta = acts[t][i * d + k] - mu;
                    v += w * delta * delta;
                }
                v /= wsum;
                mean[t][k] = mu.clamp(m.action_low[k], m.action_high[k]);
                std[t][k] = v.sqrt().max(cfg.plan_min_std * half[k]);
            }
        }
    }

    (mean[0].clone(), std[0].clone())
}

#[must_use]
fn planner_probe_config() -> TdMpc2ContinuousConfig {
    TdMpc2ContinuousConfig {
        horizon: 3,
        plan_samples: 24,
        plan_pi_samples: 6,
        plan_iters: 2,
        plan_elites: 8,
        ..TdMpc2ContinuousConfig::default()
    }
}

// The batched MPPI must consume rng identically to the single-env planner oracle at N == 1, so
// `plan_latents([z0], rng)` == the oracle bit-for-bit. This anchors the env-major `[N·n]`
// expansion + per-env elite/refit indexing — a wrong layout still emits finite, box-clamped
// actions, so a determinism/finite test alone could not catch it. This equivalence proves the
// single-env path preserves behavior.
#[test]
fn plan_batch_matches_plan_at_n1() {
    let _guard = crate::test_rng_guard(); // serialise on the global Flex seed RNG
    let device = backend::device();
    device.seed(5);
    let config = planner_probe_config();
    // Pendulum shapes: obs 3, act 1, bounds ±2.
    let model =
        TdMpc2ContinuousModel::new(&config.model_spec(), 3, 1, vec![-2.0], vec![2.0], &device);
    let latent = config.latent;
    // A fixed latent `[1, latent]` from a small pseudo-random stream (no rng dep).
    let mut s: u64 = 0xdead_beef_cafe_1234;
    let data: Vec<f32> = (0..latent)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect();
    let z0 = Tensor::<2>::from_data(TensorData::new(data, [1, latent]), &device);

    let mut rng_single = StdRng::seed_from_u64(99);
    let mut rng_batched = StdRng::seed_from_u64(99);
    let single = single_env_plan_oracle(&model, &z0, &mut rng_single);
    let batched = model
        .plan_latents(&z0, &mut rng_batched)
        .expect("test tensor read succeeds");
    assert_eq!(batched.len(), 1);
    assert_eq!(
        single.0, batched[0].0,
        "the batched MPPI's mean disagrees with the single-env planner oracle at N=1"
    );
    assert_eq!(
        single.1, batched[0].1,
        "the batched MPPI's std disagrees with the single-env planner oracle at N=1"
    );
}

// N > 1 correctness: env 1's plan must be INDEPENDENT of env 0's z0. The envs
// share the rng, but env 0 draws a fixed COUNT (config-determined, z0-independent),
// so env 1's samples sit at the same rng positions regardless of env 0's latent.
// If changing ONLY env 0's z0 changes env 1's result, the env-major `[N·n]`
// indexing is leaking across envs (a bug the N=1 anchor cannot catch).
#[test]
fn plan_batch_has_no_cross_env_contamination() {
    let _guard = crate::test_rng_guard(); // serialise on the global Flex seed RNG
    let device = backend::device();
    device.seed(5);
    let config = planner_probe_config();
    let model =
        TdMpc2ContinuousModel::new(&config.model_spec(), 3, 1, vec![-2.0], vec![2.0], &device);
    let latent = config.latent;
    let mk = |seed: u64| -> Vec<f32> {
        let mut s = seed;
        (0..latent)
            .map(|_| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect()
    };
    let (z_a, z_a2, z_b) = (mk(1), mk(2), mk(3)); // two env-0 latents, same env-1 latent
    let stack = |a: &[f32], b: &[f32]| {
        let mut v = a.to_vec();
        v.extend_from_slice(b);
        Tensor::<2>::from_data(TensorData::new(v, [2, latent]), &device)
    };
    let mut r1 = StdRng::seed_from_u64(77);
    let mut r2 = StdRng::seed_from_u64(77);
    let p1 = model
        .plan_latents(&stack(&z_a, &z_b), &mut r1)
        .expect("test tensor read succeeds");
    let p2 = model
        .plan_latents(&stack(&z_a2, &z_b), &mut r2)
        .expect("test tensor read succeeds");
    assert_eq!(
        p1[1], p2[1],
        "env 1's plan leaked from env 0's z0 — env-major indexing is contaminated"
    );
}

/// A host fold equivalent to [`ensemble_min_max_host`], kept as its oracle: every member exported,
/// `f32::min` folded over members in order, then `fold(f32::MIN, f32::max)` over each row's
/// actions.
#[must_use]
fn host_ensemble_min_max_oracle(members: &[Vec<f32>], n_actions: usize) -> Vec<f32> {
    members
        .iter()
        .cloned()
        .reduce(|prev, host| prev.iter().zip(&host).map(|(a, b)| a.min(*b)).collect())
        .expect("ensemble is non-empty")
        .chunks(n_actions)
        .map(|row| row.iter().copied().fold(f32::MIN, f32::max))
        .collect()
}

// The device reduction must reproduce the host fold bit-for-bit on non-NaN values.
// A half-step grid over [-2, 2] makes exact ties between members and between actions common;
// pinned rows add the sequential fold's `f32::MIN` seed (an all-`-inf` row), `f32::MIN` itself, and
// signed-zero ties in both orders. `f32::min`/`f32::max` leave a `±0` tie unspecified; x86-64
// returns the first operand, which is what `min_pair` and Flex's argmax keep, so the
// signed-zero rows are pinned there only (Wgpu under `gpu` returns `+0.0` from `max_dim`).
#[test]
fn device_ensemble_min_max_matches_the_host_fold_bit_for_bit() {
    let device = backend::device();
    let (rows, n_actions) = (96, 3);
    let mut rng = StdRng::seed_from_u64(24);
    for num_q in 1..=4 {
        let mut members: Vec<Vec<f32>> = (0..num_q)
            .map(|_| {
                (0..rows * n_actions)
                    .map(|_| rng.random_range(-4i32..=4) as f32 * 0.5)
                    .collect()
            })
            .collect();
        for (index, member) in members.iter_mut().enumerate() {
            member[..n_actions].fill(f32::NEG_INFINITY);
            member[n_actions..2 * n_actions].fill(f32::MIN);
            member[2 * n_actions..3 * n_actions].copy_from_slice(&[
                f32::NEG_INFINITY,
                f32::MIN,
                -1.5,
            ]);
            if cfg!(all(target_arch = "x86_64", not(feature = "gpu"))) {
                let (first, second) = if index % 2 == 0 {
                    (0.0, -0.0)
                } else {
                    (-0.0, 0.0)
                };
                member[3 * n_actions..4 * n_actions].copy_from_slice(&[first, second, -0.5]);
                member[4 * n_actions..5 * n_actions].copy_from_slice(&[second, first, first]);
            }
        }
        let tensors: Vec<Tensor<2>> = members
            .iter()
            .map(|member| {
                Tensor::from_data(TensorData::new(member.clone(), [rows, n_actions]), &device)
            })
            .collect();

        let device_rows =
            planner::ensemble_min_max_host(&tensors).expect("test tensor read succeeds");
        let host_rows = host_ensemble_min_max_oracle(&members, n_actions);
        assert_eq!(device_rows.len(), rows);
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&device_rows),
            bits(&host_rows),
            "{num_q}-member device reduction differs from the host fold"
        );
        assert_eq!(
            device_rows[0],
            f32::MIN,
            "the all--inf row keeps the fold seed"
        );
    }
}
