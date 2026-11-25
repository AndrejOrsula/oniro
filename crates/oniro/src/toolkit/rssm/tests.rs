use super::{DT, Rssm, RssmConfig};
use crate::toolkit::nets::Mlp;
use crate::toolkit::{backend, distributions};
use burn::module::{ModuleMapper, Param};
use burn::tensor::{Device, Tensor, TensorData, activation};
use std::collections::VecDeque;

// The producer's fields are private. Set the same four parameters through Burn's
// declaration-order mapper while retaining every ParamId used by the test.
#[must_use]
fn with_test_parameters(
    model: Mlp,
    fc1_weight: Tensor<2>,
    fc1_bias: Tensor<1>,
    fc2_weight: Tensor<2>,
    fc2_bias: Tensor<1>,
) -> Mlp {
    use burn::module::Module;
    struct Parameters(VecDeque<TensorData>);
    impl ModuleMapper for Parameters {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            let data = self
                .0
                .pop_front()
                .expect("one replacement per MLP parameter");
            param.map(|tensor| Tensor::from_data(data, &tensor.device()))
        }
    }
    let mut parameters = Parameters(
        [
            fc1_weight.into_data(),
            fc1_bias.into_data(),
            fc2_weight.into_data(),
            fc2_bias.into_data(),
        ]
        .into(),
    );
    let model = model.map(&mut parameters);
    assert!(parameters.0.is_empty(), "all four MLP parameters replaced");
    model
}

/// One CartPole-layout lane moving at CONSTANT velocity (`x_dot = 1`, `theta_dot = 2`) for
/// `seq` steps of `DT` — exactly the motion the velocity baseline extrapolates.
#[must_use]
fn constant_velocity_obs(seq: usize, device: &Device) -> Tensor<3> {
    let mut data = Vec::with_capacity(seq * 4);
    for t in 0..seq {
        let steps = t as f32;
        data.extend_from_slice(&[DT * steps * 1.0, 1.0, DT * steps * 2.0, 2.0]);
    }
    Tensor::<3>::from_data(TensorData::new(data, [1, seq, 4]), device)
}

/// The velocity baseline IS `pos + dt·h·vel`, so on constant-velocity truth it must be exact at
/// every horizon, while persistence (predict-no-change) must pay the full displacement it
/// ignores: `(dt·h·1)² + (dt·h·2)²` over the 4 lanes. Hand-computed from the definition — a
/// swapped position/velocity lane pair or a dropped `steps_ahead` breaks it.
#[test]
fn velocity_baseline_is_exact_on_constant_velocity_motion() {
    let device = backend::cpu_device();
    let obs = constant_velocity_obs(4, &device);
    let super::BaselineCurves {
        velocity,
        persistence,
    } = super::baseline_curves(&obs, 1, 3).expect("test tensor read succeeds");

    assert_eq!(velocity.len(), 3);
    for (h_idx, v) in velocity.iter().enumerate() {
        assert!(
            *v < 1e-12,
            "velocity baseline must be exact at horizon {h_idx}, got {v}"
        );
    }
    for (h_idx, p) in persistence.iter().enumerate() {
        let d = DT * (h_idx + 1) as f32;
        let expected = (d * d + 4.0 * d * d) / 4.0; // x lane + theta lane (2·d), /4 lanes
        assert!(
            (*p - expected).abs() < 1e-9,
            "persistence at horizon {h_idx}: expected {expected}, got {p}"
        );
    }
}

/// `warmup == 0` is a legal-looking config value (`[world_model] warmup` is schema-declared
/// `0..=100`) but leaves the baselines with no observed step to extrapolate. It must fail with
/// that diagnosis rather than underflowing `warmup - 1` into a wrapped index.
#[test]
#[should_panic(expected = "baseline_curves needs warmup >= 1")]
fn baseline_curves_rejects_a_zero_warmup() {
    let device = backend::cpu_device();
    let obs = constant_velocity_obs(4, &device);
    let _ = super::baseline_curves(&obs, 0, 3).expect("test tensor read succeeds");
}

/// Same degenerate value on the model-side diagnostic: with no warmup step there is no observed
/// state for the frozen ablation to hold, so the call is a typed error.
#[test]
fn model_horizon_error_rejects_a_zero_warmup() {
    let _guard = crate::test_rng_guard(); // Rssm::new draws the global Flex seed RNG
    let device = backend::cpu_device();
    let config = RssmConfig {
        hidden: 4,
        groups: 2,
        classes: 2,
        feature: 4,
        obs_dim: 4,
        n_actions: 2,
        ..RssmConfig::default()
    };
    let model = Rssm::new(&config, &device);
    let obs = constant_velocity_obs(4, &device);
    let actions = Tensor::<3>::from_data(
        TensorData::new(vec![1.0f32, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], [1, 4, 2]),
        &device,
    );
    let error = super::model_horizon_error(&model, &config, &obs, &actions, 0, 2, &device)
        .expect_err("a zero warmup must be refused");
    assert!(
        matches!(&error, crate::OniroError::Component(message) if message.contains("warmup")),
        "a zero warmup must be a typed component error naming it: {error}"
    );
}

/// Mean-squared error over all elements.
#[must_use]
fn mse<const D: usize>(prediction: Tensor<D>, target: Tensor<D>) -> Tensor<1> {
    (prediction - target).powf_scalar(2.0).mean()
}

/// Step `t` of a `[batch, seq, width]` tensor as `[batch, width]`.
#[must_use]
fn slice_step(seq: &Tensor<3>, t: usize, width: usize) -> Tensor<2> {
    let [batch, _, _] = seq.dims();
    seq.clone()
        .slice([0..batch, t..t + 1, 0..width])
        .squeeze_dim::<2>(1)
}

/// The module's `h_0 = 0` START-STATE CONVENTION, pinned on the one RSSM recursion that is
/// fully deterministic (no straight-through sampling): the FIRST posterior must be read at the
/// ZERO recurrent state — the state `Dreamer::begin_episode`, `sample_start_states`'
/// replay-prefix recursion and the resident collectors all start their recursion from — and
/// exactly ONE GRU application must separate step 0
/// from step 1. Both halves are rebuilt here by hand from the submodules and compared against
/// `model_horizon_error(warmup = 1, horizon = 1)`, whose `frozen` curve is the decode at step 0
/// and whose `rolled` curve is the prior decode at step 1.
///
/// This guards against a train/inference offset: a recursion primed with `h_0 = GRU(0, 0; 0)`, a
/// bias-only and so NON-zero state, while every acting and imagination path starts at `0`, computes
/// both hand-built references below at the wrong `h`, and the MSEs disagree.
#[test]
fn the_first_posterior_is_read_at_a_zero_recurrent_state() {
    let _guard = crate::test_rng_guard(); // Rssm::new draws the global Flex seed RNG
    let device = backend::cpu_device();
    let config = RssmConfig {
        hidden: 6,
        groups: 2,
        classes: 3,
        feature: 5,
        obs_dim: 4,
        n_actions: 2,
        ..RssmConfig::default()
    };
    let model = Rssm::new(&config, &device);
    let obs = constant_velocity_obs(2, &device);
    let actions = Tensor::<3>::from_data(
        TensorData::new(vec![1.0f32, 0.0, 0.0, 1.0], [1, 2, 2]),
        &device,
    );
    let (rolled, frozen) =
        super::model_horizon_error(&model, &config, &obs, &actions, 1, 1, &device)
            .expect("test tensor read succeeds");

    // Hand-built reference for step 0, read at `h = 0`.
    let obs_0 = slice_step(&obs, 0, config.obs_dim);
    let obs_1 = slice_step(&obs, 1, config.obs_dim);
    let h0 = Tensor::<2>::zeros([1, config.hidden], &device);
    let feature = model.encoder.forward(obs_0);
    let post = model
        .posterior
        .forward(Tensor::cat(vec![h0.clone(), feature], 1))
        .reshape([1, config.groups, config.classes]);
    let z0 = distributions::soft_latent_unimix(post, config.unimix);
    let frozen_hat = model
        .decoder
        .forward(Tensor::cat(vec![h0.clone(), z0.clone()], 1));
    let expected_frozen = mse(frozen_hat, obs_1.clone())
        .into_data()
        .try_to_vec::<f32>()
        .expect("mse export")[0];
    assert!(
        (frozen[0] - expected_frozen).abs() < 1e-6,
        "the frozen ablation must be the decode at h = 0: expected {expected_frozen}, got {}",
        frozen[0]
    );

    // …and exactly one GRU application reaches step 1.
    let a_0 = slice_step(&actions, 0, config.n_actions);
    let h1 = model.gru.step(Tensor::cat(vec![z0, a_0], 1), h0);
    let prior = model
        .prior
        .forward(h1.clone())
        .reshape([1, config.groups, config.classes]);
    let z1 = distributions::soft_latent_unimix(prior, config.unimix);
    let rolled_hat = model.decoder.forward(Tensor::cat(vec![h1, z1], 1));
    let expected_rolled = mse(rolled_hat, obs_1)
        .into_data()
        .try_to_vec::<f32>()
        .expect("mse export")[0];
    assert!(
        (rolled[0] - expected_rolled).abs() < 1e-6,
        "step 1 must be exactly one GRU application from h = 0: expected {expected_rolled}, \
             got {}",
        rolled[0]
    );
}

/// The reward and continuation heads must see the current action alongside an otherwise
/// identical latent state. This is the one-step seam for the frozen `(s_t, a_t, r_t, c_t)`
/// convention: the two action rows are the only differing inputs, so both head predictions
/// should be able to distinguish the action (rather than being forced to predict a state-only
/// marginal). The head width assertion is intentional: it also catches an old-shape checkpoint
/// construction before any training loop can silently use the wrong temporal contract.
#[test]
fn reward_and_continue_heads_consume_the_current_action() {
    let _guard = crate::test_rng_guard();
    let device = backend::cpu_device();
    let config = RssmConfig {
        hidden: 8,
        groups: 1,
        classes: 2,
        feature: 4,
        obs_dim: 1,
        n_actions: 2,
        ..RssmConfig::default()
    };
    let mut model = Rssm::new(&config, &device);
    let state_dim = config.hidden + config.latent_dim();
    let input_dim = state_dim + config.n_actions;
    let controlled_head = || {
        let mut fc1 = vec![0.0f32; input_dim * config.hidden];
        // Only the current one-hot action reaches hidden unit zero: action 0 -> 1, action 1 -> 2.
        fc1[state_dim * config.hidden] = 1.0;
        fc1[(state_dim + 1) * config.hidden] = 2.0;
        let mut fc2 = vec![0.0f32; config.hidden];
        fc2[0] = 1.0;
        with_test_parameters(
            Mlp::try_new_compat(input_dim, config.hidden, 1, &device)
                .expect("validated network dimensions"),
            Tensor::from_data(TensorData::new(fc1, [input_dim, config.hidden]), &device),
            Tensor::zeros([config.hidden], &device),
            Tensor::from_data(TensorData::new(fc2, [config.hidden, 1]), &device),
            Tensor::zeros([1], &device),
        )
    };
    model.reward = controlled_head();
    model.continue_head = controlled_head();

    let state = Tensor::<2>::zeros([2, state_dim], &device);
    let actions = Tensor::<2>::from_data(
        TensorData::new(vec![1.0f32, 0.0, 0.0, 1.0], [2, config.n_actions]),
        &device,
    );
    let (reward, continue_logit) = model.reward_continue(state, actions);
    let reward = reward
        .into_data()
        .try_to_vec::<f32>()
        .expect("reward export");
    let continuation = activation::sigmoid(continue_logit)
        .into_data()
        .try_to_vec::<f32>()
        .expect("continuation export");
    assert_eq!(reward, vec![1.0, 2.0]);
    assert!((continuation[0] - 0.731_058_6).abs() < 1e-6);
    assert!((continuation[1] - 0.880_797).abs() < 1e-6);
}

/// The sequence objective refuses an encoder that does not match its config, before any tensor
/// work: a vector encoder with a pixel shape, and a pixel encoder without one.
#[test]
fn run_sequence_refuses_an_encoder_config_mismatch() {
    use crate::toolkit::nets::PixelShape;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    let _guard = crate::test_rng_guard(); // Rssm::new draws the global Flex seed RNG
    let device = backend::device();
    let vector = RssmConfig::default();
    let pixel = RssmConfig {
        obs_dim: 2 * 8 * 8,
        pixel: Some(PixelShape {
            channels: 2,
            height: 8,
            width: 8,
        }),
        ..RssmConfig::default()
    };
    let tensor = |width: usize| Tensor::<3>::zeros([1, 2, width], &device);
    for (model_config, run_config) in [(&vector, &pixel), (&pixel, &vector)] {
        let model = Rssm::new(model_config, &device);
        let result = super::run_sequence(
            &model,
            run_config,
            &tensor(run_config.obs_dim),
            &tensor(run_config.n_actions),
            &tensor(1),
            &tensor(1),
            &Tensor::<2>::ones([1, 2], &device),
            1,
            &mut StdRng::seed_from_u64(0),
            &device,
        );
        assert!(
            matches!(result, Err(crate::OniroError::InvalidConfig(ref message)) if message.contains("encoder")),
            "a mismatched encoder must be refused"
        );
    }
}
