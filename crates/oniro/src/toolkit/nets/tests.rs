use super::{Critic, QEnsemble, QSAEnsemble};
use crate::toolkit::backend;
use burn::tensor::{Device, Tensor, TensorData};
use world_model::unstable::{ConvEncoder, LatentEncoder, Mlp};

#[must_use]
fn probe(critic: &Critic, device: &Device) -> Vec<f32> {
    let x = Tensor::<2>::from_data(
        TensorData::new(vec![0.1f32, -0.2, 0.3, 0.4], [1, 4]),
        device,
    );
    critic
        .raw(x)
        .into_data()
        .try_to_vec::<f32>()
        .expect("try_to_vec succeeds")
}

#[test]
#[should_panic(expected = "ensemble sizes differ")]
fn soft_update_refuses_a_live_action_ensemble_of_another_size() {
    let device = backend::cpu_device();
    let target = QSAEnsemble::new(2, 4, 2, 8, &device);
    let live = QSAEnsemble::new(1, 4, 2, 8, &device);
    let _ = target.soft_update(&live, 0.5);
}

#[test]
#[should_panic(expected = "ensemble sizes differ")]
fn soft_update_refuses_a_live_ensemble_of_another_size() {
    let device = backend::cpu_device();
    let target = QEnsemble::new(2, 4, 8, 2, &device);
    let live = QEnsemble::new(1, 4, 8, 2, &device);
    let _ = target.soft_update(&live, 0.5);
}

// The Polyak endpoints are exact: τ=0 copies the live critic, τ=1 leaves the
// target untouched (and the two distinct inits differ to begin with, so the
// update is doing real work).
#[test]
fn critic_soft_update_endpoints_are_exact() {
    let _guard = crate::test_rng_guard(); // serialise on the global Flex seed RNG
    let device = backend::cpu_device();
    device.seed(1);
    let target = Critic::new(4, 8, 3, &device);
    device.seed(2);
    let live = Critic::new(4, 8, 3, &device);

    let target_out = probe(&target, &device);
    let live_out = probe(&live, &device);
    assert_ne!(target_out, live_out, "distinct inits must differ");

    let copied = target.clone().soft_update(&live, 0.0);
    assert_eq!(probe(&copied, &device), live_out, "τ=0 copies live exactly");

    let kept = target.soft_update(&live, 1.0);
    assert_eq!(
        probe(&kept, &device),
        target_out,
        "τ=1 leaves target unchanged"
    );
}

// The pixel path: `LatentEncoder::Pixel` reshapes a FLAT `[batch, C*H*W]` stacked
// image to `[batch, C, H, W]`, runs the conv stack, and returns `[batch, latent]` —
// matching the `Vector` (MLP) variant's flat-in/flat-out signature so the RSSM /
// model call sites are encoder-agnostic (this is what makes pixel Dreamer work).
#[test]
fn latent_encoder_pixel_and_vector_share_flat_signature() {
    let _guard = crate::test_rng_guard(); // serialise on the global Flex seed RNG
    let device = backend::cpu_device();
    let (c, h, w, latent, batch) = (2usize, 8usize, 8usize, 16usize, 3usize);

    let pixel = LatentEncoder::Pixel(
        ConvEncoder::try_new_compat(c, h, w, latent, &device)
            .expect("validated network dimensions"),
    );
    let out = pixel.forward(Tensor::<2>::zeros([batch, c * h * w], &device));
    assert_eq!(
        out.dims(),
        [batch, latent],
        "pixel encoder maps flat image -> latent"
    );
    assert!(
        out.into_data()
            .try_to_vec::<f32>()
            .expect("try_to_vec succeeds")
            .iter()
            .all(|v| v.is_finite())
    );

    let vector = LatentEncoder::Vector(
        Mlp::try_new_compat(c * h * w, latent, latent, &device)
            .expect("validated network dimensions"),
    );
    let vout = vector.forward(Tensor::<2>::zeros([batch, c * h * w], &device));
    assert_eq!(
        vout.dims(),
        [batch, latent],
        "vector variant same signature"
    );
}
