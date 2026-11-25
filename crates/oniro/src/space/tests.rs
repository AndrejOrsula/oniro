use super::{
    AcNet, ActionSpace, ActionSpec, Continuous, ContinuousHostMeta, ContinuousLossMeta, Discrete,
    PpoLossInput, SampledAction,
};
use crate::toolkit::distributions::LN_2PI;
use crate::toolkit::nets::{Critic, GaussianParameters, GaussianPolicy, PolicyNet};
use crate::toolkit::{backend, distributions};
use burn::tensor::{Int, Tensor, TensorData, activation};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, StandardNormal};

#[test]
fn action_spec_rejects_degenerate_and_nonfinite_boxes() {
    for (low, high) in [
        (vec![0.0], vec![0.0]),
        (vec![1.0], vec![-1.0]),
        (vec![f32::NEG_INFINITY], vec![1.0]),
        (vec![-1.0], vec![f32::NAN]),
    ] {
        assert!(
            ActionSpec::continuous(3, 8, 1, &low, &high).is_err(),
            "invalid action box {low:?}..{high:?} was admitted"
        );
    }
}

// Local canonical reference implementations of the two PPO losses — the EXACT inline math,
// embedded so this parity check is ground truth independent of the production trainers
// (which delegate to `ppo_loss`). These are what `ppo_loss` must reproduce bit-for-bit.
#[expect(
    clippy::too_many_arguments,
    reason = "Mirrors the discrete PPO loss from policy, critic, and rollout tensors."
)]
#[must_use]
fn ref_discrete(
    head: &PolicyNet,
    critic: &Critic,
    obs: Tensor<2>,
    actions: Tensor<2, Int>,
    old_logprob: Tensor<1>,
    advantages: Tensor<1>,
    returns: Tensor<1>,
    clip: f32,
    value_coef: f32,
    entropy_coef: f32,
) -> Tensor<1> {
    let m = advantages.dims()[0];
    let logp_all = activation::log_softmax(head.forward(obs.clone()), 1);
    let new_lp = logp_all.clone().gather(1, actions).reshape([m]);
    let ratio = (new_lp - old_logprob).exp();
    let surr1 = ratio.clone().mul(advantages.clone());
    let surr2 = ratio.clamp(1.0 - clip, 1.0 + clip).mul(advantages);
    let policy_loss = surr1.min_pair(surr2).mean().neg();
    let value_loss = (critic.raw(obs).reshape([m]) - returns)
        .powf_scalar(2.0)
        .mean();
    let entropy = logp_all.clone().exp().mul(logp_all).sum_dim(1).neg().mean();
    policy_loss + value_loss.mul_scalar(value_coef) - entropy.mul_scalar(entropy_coef)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Mirrors the continuous PPO loss with bounds and rollout tensors."
)]
#[must_use]
fn ref_continuous(
    head: &GaussianPolicy,
    critic: &Critic,
    action_mid: Tensor<2>,
    action_half: Tensor<2>,
    obs: Tensor<2>,
    actions: Tensor<2>,
    old_logprob: Tensor<1>,
    advantages: Tensor<1>,
    returns: Tensor<1>,
    clip: f32,
    value_coef: f32,
    entropy_coef: f32,
) -> Tensor<1> {
    let m = advantages.dims()[0];
    let GaussianParameters {
        mean: mean_raw,
        log_std,
    } = head.forward(obs.clone());
    let mean = action_mid + action_half.mul(activation::tanh(mean_raw));
    let inv_std = log_std.clone().neg().exp();
    let diff = actions - mean;
    // Deliberately spelled out longhand (not via `gaussian_log_density`/`gaussian_entropy`):
    // this is an independent reference implementation checked byte-identical against
    // `ppo_loss::<Continuous>`, which itself calls the shared helpers. Substituting the
    // helpers here would make both sides of that assertion call the same code, turning the
    // parity check into a tautology that cannot detect a regression in the helpers.
    let new_lp =
        (diff.mul(inv_std).powf_scalar(2.0).mul_scalar(-0.5) - log_std.clone() - (0.5 * LN_2PI))
            .sum_dim(1)
            .reshape([m]);
    let ratio = (new_lp - old_logprob).exp();
    let surr1 = ratio.clone().mul(advantages.clone());
    let surr2 = ratio.clamp(1.0 - clip, 1.0 + clip).mul(advantages);
    let policy_loss = surr1.min_pair(surr2).mean().neg();
    let value_loss = (critic.raw(obs).reshape([m]) - returns)
        .powf_scalar(2.0)
        .mean();
    let entropy = log_std.add_scalar(0.5 * (1.0 + LN_2PI)).sum_dim(1).mean();
    policy_loss + value_loss.mul_scalar(value_coef) - entropy.mul_scalar(entropy_coef)
}

/// A fixed pseudo-random `[len]` vector in `[-1, 1]`.
fn rand_vec(rng: &mut StdRng, len: usize) -> Vec<f32> {
    (0..len).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect()
}

// The generic PPO loss with `S = Discrete` must reproduce the independent reference
// bit-for-bit — both the forward loss value and the gradient
// it backpropagates (probed through the `obs` leaf) — on the SAME net + SAME inputs.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one sequential scenario; each expectation states its reason on its own line"
)]
fn ppo_loss_discrete_matches_inline() {
    let _guard = crate::test_rng_guard();
    let dev = backend::cpu_device().autodiff();
    dev.seed(7);
    let (m, obs_dim, na, hidden) = (6usize, 4usize, 3usize, 8usize);
    let net = AcNet::<PolicyNet>::new(obs_dim, hidden, na, &dev);

    let mut rng = StdRng::seed_from_u64(11);
    let obs_data = rand_vec(&mut rng, m * obs_dim);
    let na_i32 = i32::try_from(na).expect("fixture action count fits tensor indices");
    let act_data: Vec<i32> = (0..m).map(|_| rng.random_range(0..na_i32)).collect();
    let oldlp_data = rand_vec(&mut rng, m);
    let adv_data = rand_vec(&mut rng, m);
    let ret_data = rand_vec(&mut rng, m);
    let (clip, vc, ec) = (0.2f32, 0.5f32, 0.01f32);

    let obs_t = |g: bool| {
        let t = Tensor::<2>::from_data(TensorData::new(obs_data.clone(), [m, obs_dim]), &dev);
        if g { t.require_grad() } else { t }
    };
    let act_t = || Tensor::<1, Int>::from_ints(act_data.as_slice(), &dev).reshape([m, 1]);
    let vec1 = |d: &[f32]| Tensor::<1>::from_data(TensorData::new(d.to_vec(), [m]), &dev);

    let obs_a = obs_t(true);
    let l_a = ref_discrete(
        &net.actor,
        &net.critic,
        obs_a.clone(),
        act_t(),
        vec1(&oldlp_data),
        vec1(&adv_data),
        vec1(&ret_data),
        clip,
        vc,
        ec,
    );
    let obs_b = obs_t(true);
    let l_b = super::ppo_loss::<Discrete>(
        &net.actor,
        &net.critic,
        &(),
        obs_b.clone(),
        act_t(),
        vec1(&oldlp_data),
        vec1(&adv_data),
        vec1(&ret_data),
        clip,
        vc,
        ec,
    );

    assert_eq!(
        l_a.clone()
            .into_data()
            .try_to_vec::<f32>()
            .expect("try_to_vec succeeds"),
        l_b.clone()
            .into_data()
            .try_to_vec::<f32>()
            .expect("try_to_vec succeeds"),
        "discrete PPO loss value must be byte-identical"
    );
    let g_a = obs_a
        .grad(&l_a.backward())
        .expect("grad succeeds")
        .into_data()
        .try_to_vec::<f32>()
        .expect("try_to_vec succeeds");
    let g_b = obs_b
        .grad(&l_b.backward())
        .expect("grad succeeds")
        .into_data()
        .try_to_vec::<f32>()
        .expect("try_to_vec succeeds");
    assert_eq!(
        g_a, g_b,
        "discrete PPO loss gradient must be byte-identical"
    );

    // The CPU learner's stats variant is the same loss, value and gradient, to the bit.
    let obs_c = obs_t(true);
    let (l_c, stats) = super::ppo_loss_with_stats::<Discrete>(PpoLossInput {
        head: &net.actor,
        critic: &net.critic,
        meta: &(),
        obs: obs_c.clone(),
        actions: act_t(),
        old_logprob: vec1(&oldlp_data),
        advantages: vec1(&adv_data),
        returns: vec1(&ret_data),
        clip,
        value_coef: vc,
        entropy_coef: ec,
    });
    assert_eq!(stats.log_ratio.dims(), [m]);
    assert_eq!(
        l_c.clone()
            .into_data()
            .try_to_vec::<f32>()
            .expect("try_to_vec succeeds"),
        l_a.into_data()
            .try_to_vec::<f32>()
            .expect("try_to_vec succeeds"),
        "ppo_loss_with_stats must compute ppo_loss's value"
    );
    let g_c = obs_c
        .grad(&l_c.backward())
        .expect("grad succeeds")
        .into_data()
        .try_to_vec::<f32>()
        .expect("try_to_vec succeeds");
    assert_eq!(
        g_c, g_a,
        "ppo_loss_with_stats must compute ppo_loss's gradient"
    );
}

// The generic PPO loss with `S = Continuous` must reproduce the independent reference
// bit-for-bit (forward value + obs-gradient),
// exercising a multi-dim (act_dim = 2) action box to cover the per-dim sum.
#[test]
fn ppo_loss_continuous_matches_inline() {
    let _guard = crate::test_rng_guard();
    let dev = backend::cpu_device().autodiff();
    dev.seed(13);
    let (m, obs_dim, act_dim, hidden) = (6usize, 3usize, 2usize, 8usize);
    let net = AcNet::<GaussianPolicy>::new(obs_dim, act_dim, hidden, &dev);

    let mut rng = StdRng::seed_from_u64(17);
    let obs_data = rand_vec(&mut rng, m * obs_dim);
    let act_data = rand_vec(&mut rng, m * act_dim);
    let oldlp_data = rand_vec(&mut rng, m);
    let adv_data = rand_vec(&mut rng, m);
    let ret_data = rand_vec(&mut rng, m);
    // Asymmetric action box → non-trivial mid/half affine.
    let mid_data = vec![0.25f32, -0.5];
    let half_data = vec![2.0f32, 1.5];
    let (clip, vc, ec) = (0.2f32, 0.5f32, 0.01f32);

    let obs_t = || {
        Tensor::<2>::from_data(TensorData::new(obs_data.clone(), [m, obs_dim]), &dev).require_grad()
    };
    let act2 = || Tensor::<2>::from_data(TensorData::new(act_data.clone(), [m, act_dim]), &dev);
    let mid = || Tensor::<2>::from_data(TensorData::new(mid_data.clone(), [1, act_dim]), &dev);
    let half = || Tensor::<2>::from_data(TensorData::new(half_data.clone(), [1, act_dim]), &dev);
    let vec1 = |d: &[f32]| Tensor::<1>::from_data(TensorData::new(d.to_vec(), [m]), &dev);

    let obs_a = obs_t();
    let l_a = ref_continuous(
        &net.actor,
        &net.critic,
        mid(),
        half(),
        obs_a.clone(),
        act2(),
        vec1(&oldlp_data),
        vec1(&adv_data),
        vec1(&ret_data),
        clip,
        vc,
        ec,
    );
    let obs_b = obs_t();
    let l_b = super::ppo_loss::<Continuous>(
        &net.actor,
        &net.critic,
        &ContinuousLossMeta {
            midpoint: mid(),
            half_range: half(),
        },
        obs_b.clone(),
        act2(),
        vec1(&oldlp_data),
        vec1(&adv_data),
        vec1(&ret_data),
        clip,
        vc,
        ec,
    );

    assert_eq!(
        l_a.clone()
            .into_data()
            .try_to_vec::<f32>()
            .expect("try_to_vec succeeds"),
        l_b.clone()
            .into_data()
            .try_to_vec::<f32>()
            .expect("try_to_vec succeeds"),
        "continuous PPO loss value must be byte-identical"
    );
    let g_a = obs_a
        .grad(&l_a.backward())
        .expect("grad succeeds")
        .into_data()
        .try_to_vec::<f32>()
        .expect("try_to_vec succeeds");
    let g_b = obs_b
        .grad(&l_b.backward())
        .expect("grad succeeds")
        .into_data()
        .try_to_vec::<f32>()
        .expect("try_to_vec succeeds");
    assert_eq!(
        g_a, g_b,
        "continuous PPO loss gradient must be byte-identical"
    );
}

// `Discrete::sample_row` must reproduce `ppo::collect`'s host categorical sample bit-for-bit,
// AND draw the same number of RNG values (checked by comparing the next draw from each rng).
#[test]
fn sample_row_discrete_matches_inline() {
    let dev = backend::cpu_device();
    let cfg = <Discrete as ActionSpace>::try_build_cfg(4, 8, 3, &dev).expect("valid action count");
    let logits = vec![0.3f32, -1.2, 0.8];

    let mut rng_a = StdRng::seed_from_u64(99);
    let mut stored_a: Vec<i32> = vec![];
    let SampledAction {
        action: a,
        log_probability: lp,
    } = <Discrete as ActionSpace>::sample_row(&cfg, &logits, &mut rng_a, &mut stored_a);

    let mut rng_b = StdRng::seed_from_u64(99);
    let probs = distributions::host_softmax(&logits);
    let a2 = distributions::sample_categorical(&probs, &mut rng_b);
    let lp2 = probs[a2].max(1e-8).ln();

    assert_eq!(a, a2, "sampled index");
    assert_eq!(lp, lp2, "old log-prob");
    assert_eq!(
        stored_a,
        vec![i32::try_from(a2).expect("fixture action fits tensor index")],
        "stored action"
    );
    assert_eq!(
        rng_a.random::<f32>(),
        rng_b.random::<f32>(),
        "identical RNG draw count"
    );
    assert_eq!(
        <Discrete as ActionSpace>::greedy(&cfg, &logits),
        2,
        "greedy = argmax logit"
    );
}

// Burn's device `softmax` is NOT bit-identical to `host_softmax` on single-threaded Flex (it
// was on NdArray): over this sweep it differs by at most one ULP per probability. Every
// categorical collector therefore draws from `host_softmax`, never from the device path; moving
// moving a sampler to the device would change the categorical draw sequence and require
// updating its expected output.
#[test]
fn device_softmax_is_within_one_ulp_of_host_softmax() {
    let dev = backend::cpu_device();
    let mut rng = StdRng::seed_from_u64(1);
    let mut max_ulp = 0u32;
    for _ in 0..2000 {
        let na = 2 + (rng.random::<u32>() % 5) as usize;
        let logits: Vec<f32> = (0..na).map(|_| rng.random::<f32>() * 12.0 - 6.0).collect();
        let t = Tensor::<2>::from_data(TensorData::new(logits.clone(), [1, na]), &dev);
        let device_probs = activation::softmax(t, 1)
            .into_data()
            .try_to_vec::<f32>()
            .expect("try_to_vec succeeds");
        let host_probs = distributions::host_softmax(&logits);
        for (device, host) in device_probs.iter().zip(&host_probs) {
            assert!(device.is_sign_positive() && host.is_sign_positive());
            max_ulp = max_ulp.max(device.to_bits().abs_diff(host.to_bits()));
        }
    }
    assert!(
        max_ulp <= 1,
        "device softmax is {max_ulp} ULP from host_softmax"
    );
}

// An unbounded action box (`±f32::INFINITY`) makes `mid = ½(-inf + inf) = NaN` and
// `half = inf`; the bounded mean and `sample_row` clamp then propagate NaNs. `try_build_cfg`
// rejects this malformed input before PPO or continuous REINFORCE can train on a NaN loss.
#[test]
fn try_build_cfg_continuous_rejects_unbounded_action_box() {
    let dev = backend::cpu_device();
    let meta = ContinuousHostMeta::new(1, vec![f32::NEG_INFINITY], vec![f32::INFINITY]);
    let Err(error) = <Continuous as ActionSpace>::try_build_cfg(3, 8, meta, &dev) else {
        panic!("unbounded action boxes must be rejected");
    };
    assert!(
        matches!(error, crate::OniroError::InvalidConfig(message) if message.contains("finite"))
    );
}

// A bound vector whose length disagrees with the env's `act_dim` otherwise only surfaces as
// burn's opaque "Shape ... is invalid for input of size ..." assert inside `TensorData::new`,
// deep in trainer setup. Name the offending dimensions instead.
#[test]
fn try_build_cfg_continuous_rejects_bounds_of_the_wrong_length() {
    let dev = backend::cpu_device();
    let meta = ContinuousHostMeta::new(2, vec![-1.0f32], vec![1.0f32]); // act_dim 2, one-element
    let Err(error) = <Continuous as ActionSpace>::try_build_cfg(3, 8, meta, &dev) else {
        panic!("mismatched action metadata must be rejected");
    };
    assert!(
        matches!(error, crate::OniroError::InvalidConfig(message) if message.contains("length"))
    );
}

#[test]
fn action_spec_rejects_zero_dimensions_before_tensor_allocation() {
    let dev = backend::cpu_device();
    <Discrete as ActionSpace>::try_build_cfg(0, 8, 2, &dev).expect_err("try_build_cfg is refused");
    <Discrete as ActionSpace>::try_build_cfg(3, 8, 0, &dev).expect_err("try_build_cfg is refused");
    let empty_meta = ContinuousHostMeta::new(0, Vec::new(), Vec::new());
    <Continuous as ActionSpace>::try_build_cfg(3, 8, empty_meta, &dev)
        .expect_err("try_build_cfg is refused");
}

// …and the checks must not reject a WELL-FORMED box: the bundled continuous envs (Pendulum's ±2,
// MountainCarContinuous's ±1) and multidimensional strict intervals must still build.
#[test]
fn try_build_cfg_continuous_accepts_a_well_formed_box() {
    let dev = backend::cpu_device();
    let meta = ContinuousHostMeta::new(2, vec![-2.0f32, 0.5], vec![2.0f32, 1.5]);
    let cfg =
        <Continuous as ActionSpace>::try_build_cfg(3, 8, meta, &dev).expect("valid action box");
    assert_eq!(cfg.act_dim, 2);
    assert_eq!(cfg.action_low, vec![-2.0, 0.5]);
}

// `Continuous::sample_row` must reproduce `PpoC::collect`'s per-dim Gaussian sample bit-for-bit
// (stored RAW value, env CLIPPED value, summed log-density) AND the RNG draw count.
#[test]
fn sample_row_continuous_matches_inline() {
    let dev = backend::cpu_device();
    let (low, high) = (vec![-2.0f32, -1.0], vec![2.0f32, 1.0]);
    let meta = ContinuousHostMeta::new(2, low.clone(), high.clone());
    let cfg =
        <Continuous as ActionSpace>::try_build_cfg(3, 8, meta, &dev).expect("valid action box");
    let params = vec![0.5f32, -0.3, 0.9, 1.1]; // [mean(2) ‖ std(2)]

    let mut rng_a = StdRng::seed_from_u64(123);
    let mut stored_a: Vec<f32> = vec![];
    let SampledAction {
        action: env_a,
        log_probability: lp_a,
    } = <Continuous as ActionSpace>::sample_row(&cfg, &params, &mut rng_a, &mut stored_a);

    let mut rng_b = StdRng::seed_from_u64(123);
    let action_dim = 2usize;
    let (mean, std) = (&params[0..action_dim], &params[action_dim..2 * action_dim]);
    let mut raw = vec![0.0f32; action_dim];
    let mut logp = 0.0f32;
    for (k, slot) in raw.iter_mut().enumerate() {
        let eps: f32 = <StandardNormal as Distribution<f32>>::sample(&StandardNormal, &mut rng_b);
        let a = mean[k] + std[k] * eps;
        *slot = a;
        let z = (a - mean[k]) / std[k].max(1e-8);
        logp += -0.5 * z * z - std[k].max(1e-8).ln() - 0.5 * LN_2PI;
    }
    let clip: Vec<f32> = raw
        .iter()
        .enumerate()
        .map(|(k, a)| a.clamp(low[k], high[k]))
        .collect();

    assert_eq!(stored_a, raw, "stored raw action");
    assert_eq!(lp_a, logp, "summed log-density");
    assert_eq!(env_a, clip, "env action = clipped raw");
    assert_eq!(
        rng_a.random::<f32>(),
        rng_b.random::<f32>(),
        "identical RNG draw count"
    );
    // Greedy uses the (bounded) MEAN, not the sample: clip params[0..action_dim] to the box.
    let greedy_expect: Vec<f32> = mean
        .iter()
        .enumerate()
        .map(|(k, m)| m.clamp(low[k], high[k]))
        .collect();
    assert_eq!(
        <Continuous as ActionSpace>::greedy(&cfg, &params),
        greedy_expect,
        "greedy = clipped mean"
    );
}

/// Continuous host packing lays out `[mean(act_dim) || std(act_dim)]` per env row, the mean
/// bounded into an asymmetric box, each row from its own observation.
#[test]
fn collect_policy_host_continuous_packs_mean_and_std_for_multi_dim_actions() {
    let _guard = crate::test_rng_guard();
    let dev = backend::cpu_device();
    let (low, high) = ([-1.0f32, -3.0], [1.0f32, 1.0]);
    let meta = ContinuousHostMeta::new(2, low.to_vec(), high.to_vec());
    let cfg =
        <Continuous as ActionSpace>::try_build_cfg(3, 8, meta, &dev).expect("valid action box");
    let head = <Continuous as ActionSpace>::build_head(&cfg, &dev);
    let obs = Tensor::<2>::from_data(
        TensorData::new(vec![0.1f32, -0.2, 0.3, -0.4, 0.5, -0.6], [2, 3]),
        &dev,
    );
    let GaussianParameters { mean, log_std } = head.forward(obs.clone());
    let host = |t: Tensor<2>| {
        t.into_data()
            .try_to_vec::<f32>()
            .expect("policy output data must be f32")
    };
    let (raw_mean, std) = (host(mean), host(log_std.exp()));
    let packed = <Continuous as ActionSpace>::collect_policy_host(&head, obs, &cfg)
        .expect("collect_policy_host succeeds");
    for row in 0..2 {
        for k in 0..2 {
            let bounded_mean =
                0.5 * (low[k] + high[k]) + 0.5 * (high[k] - low[k]) * raw_mean[row * 2 + k].tanh();
            let (packed_mean, packed_std) = (
                packed.parameters[row * 4 + k],
                packed.parameters[row * 4 + 2 + k],
            );
            assert!(
                (packed_mean - bounded_mean).abs() < 1e-6,
                "row {row} dim {k}: packed mean {packed_mean} != bounded mean {bounded_mean}"
            );
            assert!(
                (packed_std - std[row * 2 + k]).abs() < 1e-6,
                "row {row} dim {k}: packed std {packed_std} != exp(log_std) {}",
                std[row * 2 + k]
            );
        }
    }
    assert_eq!(packed.row_width, 4, "packed row width must be 2 * act_dim");
    assert_eq!(
        packed.parameters.len(),
        8,
        "packed parameters must hold two 4-wide rows"
    );

    let mut rng = StdRng::seed_from_u64(19);
    let mut stored = Vec::new();
    for i in 0..2 {
        let row = &packed.parameters[i * packed.row_width..(i + 1) * packed.row_width];
        let sampled = <Continuous as ActionSpace>::sample_row(&cfg, row, &mut rng, &mut stored);
        assert_eq!(
            sampled.action.len(),
            2,
            "sampled env action must have act_dim elements"
        );
    }
    assert_eq!(
        stored.len(),
        4,
        "sampling two 2D continuous rows must store 4 raw action scalars"
    );
}
