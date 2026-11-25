//! The compute backend is centralized here, so the whole trainer switches between the default
//! pure-Rust CPU backend and an opt-in GPU backend at compile time.
//!
//! Default (`--features` without `gpu`): the single-threaded Flex device with autodiff — the
//! pure-Rust CPU path. Burn's `flex` feature reaches `burn-flex` without `simd`, `rayon` or
//! `x86-v4`, so its kernels run on one thread and its elementwise kernels are scalar; matmuls go
//! through `gemm`, which picks FMA (x86-64) or NEON (aarch64) kernels at run time. It is
//! bit-deterministic for a fixed seed on one CPU feature class, so the determinism tests and the
//! reproducibility guarantees hold here.
//!
//! With the `gpu` feature, the Wgpu device uses autodiff (wgpu / Vulkan) for compute-heavy work
//! such as batched matrix multiplies and convolutions, which helps pixel and convolutional
//! training. GPU parallel reductions are not bit-reproducible, so determinism is
//! a CPU/Flex guarantee only. The TD-MPC2 planners keep their rollouts on-device: the
//! discrete planner reads back once per plan, and the continuous MPPI planner uploads its
//! candidates and reads back their scores once per refit iteration, plus one upload and one read
//! for its policy-prior rollout. The remaining host-side scoring loops (the training TD target,
//! Dreamer's imagination) still round-trip tensors to the host, so runs dominated by those speed
//! up less.
//!
//! [`Device::seed`] calls Burn's `Backend::seed`. Flex and CubeCL each use one process-wide RNG.
//! Seeding any device resets that backend's stream for every device. Weight initialization and
//! exploration draw from the same stream, including the resident trainer's Gumbel-max sampling.
//! Run trainers serially for reproducible seeds. Oniro's tests use `crate::test_rng_guard`.

#[cfg(all(feature = "gpu", not(target_family = "wasm")))]
use crate::gpu_teardown;
pub use burn::tensor::Device;
#[cfg(feature = "gpu")]
use burn::tensor::DeviceKind;
use burn::tensor::kind::Basic;
use burn::tensor::{Element, Tensor, TensorReadError};

/// Read tensor elements on the host, preserving device and dtype failures as typed errors.
pub(crate) fn host_vec<E: Element, const D: usize, K: Basic>(
    tensor: Tensor<D, K>,
    what: &str,
) -> crate::Result<Vec<E>> {
    tensor
        .try_into_data()
        .map_err(|error| {
            crate::OniroError::BackendAdapter(format!("{what} device read failed: {error:?}"))
        })?
        .try_into_vec::<E>()
        .map_err(|error| {
            crate::OniroError::Component(format!("{what} element conversion failed: {error:?}"))
        })
}

/// Read a one-element tensor on the host as `f64`, preserving failures as typed errors.
pub(crate) fn host_scalar<const D: usize, K: Basic>(
    tensor: Tensor<D, K>,
    what: &str,
) -> crate::Result<f64> {
    tensor
        .try_into_scalar::<f64>()
        .map_err(|error| match error {
            TensorReadError::Execution(error) => {
                crate::OniroError::BackendAdapter(format!("{what} device read failed: {error:?}"))
            }
            error => {
                crate::OniroError::Component(format!("{what} element conversion failed: {error:?}"))
            }
        })
}

/// The training device: the selected compute device with autodiff enabled.
///
/// Burn 0.22 carries no backend type parameter; a tensor's backend and autodiff state come from
/// the runtime [`Device`] it was created on. Model parameters built here record gradients; a
/// `valid()` copy and `Tensor::inner()` values run on the same compute device without autodiff.
/// Browser-resident builds use the fallibly initialized adapter; native GPU and CPU builds use
/// the default adapter or the Flex CPU device.
#[must_use]
pub fn device() -> Device {
    #[cfg(all(feature = "wedge", target_arch = "wasm32"))]
    if let Some(device) = crate::webgpu::selected_device() {
        return Device::from(device).autodiff();
    }
    #[cfg(feature = "gpu")]
    let device = Device::wgpu(DeviceKind::default());
    #[cfg(all(feature = "gpu", not(target_family = "wasm")))]
    gpu_teardown::record_device(&device);
    #[cfg(not(feature = "gpu"))]
    let device = cpu_device();
    device.autodiff()
}

/// `device` without autodiff: the device for acting and evaluation inputs.
///
/// Burn registers a graph step for every operation on an autodiff tensor, tracked or not, and
/// releases the steps only in a backward pass. A `valid()` module fed an input from the training
/// device still runs through autodiff, so a loop that runs no backward pass, such as evaluation
/// or a long warmup, would keep every forward it computes.
#[must_use]
pub(crate) fn inference_device(device: &Device) -> Device {
    device.clone().inner()
}

/// The pure-Rust single-threaded Flex CPU device without autodiff, whatever backend the crate
/// compiles: the bit-deterministic reference that policy-export validation and the CPU-pinned tests
/// run on.
#[must_use]
pub fn cpu_device() -> Device {
    Device::flex()
}

/// The compute backend actually COMPILED into this binary.
///
/// The backend is a compile-time `cfg` (see the module docs), so this is the ground truth for which
/// path is running — there is no runtime backend switch.
#[must_use]
pub const fn compiled_backend() -> &'static str {
    if cfg!(feature = "gpu") { "gpu" } else { "cpu" }
}

/// A backend recommendation for a training config, with a one-line rationale.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct BackendAdvice {
    /// `"cpu"` or `"gpu"` — the backend expected to be faster for this config.
    pub recommended: &'static str,
    pub reason: String,
}

/// Hidden width at or above which the measured world-model or latent update favors the GPU.
///
/// Measured on an RTX 4090, the batched WM update crosses over to GPU-favorable near this width
/// (about 3x at 512, about 19x at 1024). Below it, and for the thin policy step or host-bound
/// collection and planning, the GPU is 15 to 70 times slower.
pub const GPU_HIDDEN_THRESHOLD: usize = 512;

/// Recommend a backend from measured update times.
///
/// For Dreamer and TD-MPC2, `hidden` is the latent model's width for either action space. The
/// thinner policy trainers ignore this parameter. Build with `--features gpu` to select the GPU
/// backend.
#[must_use]
pub fn recommend_backend(algo: &str, hidden: usize, pixel: bool) -> BackendAdvice {
    if pixel {
        return BackendAdvice {
            recommended: "gpu",
            reason: format!(
                "{algo} uses pixel observations — the Conv2d encoder update is ~11-19x \
                 faster on GPU at any image size"
            ),
        };
    }
    // `algo` is now a FAMILY name (the action space is inferred from the env), so `"tdmpc2"` covers
    // both discrete + continuous TD-MPC2.
    let world_model_algo = matches!(algo, "dreamer" | "tdmpc2");
    if !world_model_algo {
        return BackendAdvice {
            recommended: "cpu",
            reason: format!(
                "{algo} is a thin policy — its per-step tensor compute is tiny, so CPU is \
                 15-70x faster than GPU"
            ),
        };
    }
    if hidden >= GPU_HIDDEN_THRESHOLD {
        BackendAdvice {
            recommended: "gpu",
            reason: format!(
                "{algo} trains a world/latent model and hidden={hidden} >= {GPU_HIDDEN_THRESHOLD}: \
                 the batched update is ~{}x faster on GPU",
                if hidden >= 1024 { "19" } else { "3-8" }
            ),
        }
    } else {
        BackendAdvice {
            recommended: "cpu",
            reason: format!(
                "{algo} hidden={hidden} < {GPU_HIDDEN_THRESHOLD}: below the width where the batched \
                 update reliably beats CPU on GPU — GPU can still win at large batch (this heuristic \
                 keys on width, not batch)"
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_vec_preserves_elements_and_reports_dtype_mismatch() {
        use burn::tensor::{Int, Tensor};
        let device = cpu_device();
        let floats = Tensor::<1>::from_floats([1.25, -2.5], &device);
        assert_eq!(
            host_vec::<f32, _, _>(floats.clone(), "floats").expect("host_vec succeeds"),
            vec![1.25, -2.5]
        );
        // Flex's default integer element is `i32`, as on Wgpu.
        let ints = Tensor::<1, Int>::from_data([1i32, -2], &device);
        assert_eq!(
            host_vec::<i32, _, _>(ints, "ints").expect("host_vec succeeds"),
            vec![1, -2]
        );
        let error = host_vec::<i64, _, _>(floats, "mismatch").expect_err("host_vec is refused");
        assert!(
            matches!(&error, crate::OniroError::Component(message) if message.starts_with("mismatch element conversion failed:"))
        );
    }

    #[test]
    fn host_scalar_converts_elements_and_reports_invalid_shape() {
        use burn::tensor::{Int, Tensor};
        let device = cpu_device();
        let float = Tensor::<1>::from_floats([1.25], &device);
        assert_eq!(
            host_scalar(float, "float").expect("host_scalar succeeds"),
            1.25
        );
        let int = Tensor::<1, Int>::from_data([3i64], &device);
        assert_eq!(host_scalar(int, "int").expect("host_scalar succeeds"), 3.0);
        let values = Tensor::<1>::from_floats([1.0, 2.0], &device);
        let error = host_scalar(values, "shape").expect_err("host_scalar is refused");
        assert!(
            matches!(&error, crate::OniroError::Component(message) if message.starts_with("shape element conversion failed:"))
        );
    }

    #[test]
    fn recommends_gpu_only_for_wide_world_model_training() {
        // Thin policy algos: always CPU, whatever the width.
        assert_eq!(
            recommend_backend("reinforce", 4096, false).recommended,
            "cpu"
        );
        assert_eq!(recommend_backend("sac", 4096, false).recommended, "cpu");
        // World-model algos: GPU once the hidden width reaches the crossover. `"tdmpc2"` is the
        // family name covering both discrete + continuous TD-MPC2.
        assert_eq!(recommend_backend("dreamer", 256, false).recommended, "cpu");
        assert_eq!(recommend_backend("dreamer", 512, false).recommended, "gpu");
        assert_eq!(recommend_backend("tdmpc2", 1024, false).recommended, "gpu");
        assert_eq!(recommend_backend("tdmpc2", 512, false).recommended, "gpu");
        // Pixel observations: GPU at any width (the Conv2d encoder wins from 16x16).
        assert_eq!(recommend_backend("tdmpc2", 64, true).recommended, "gpu");
        // The compiled backend is one of the two known strings.
        assert!(matches!(compiled_backend(), "cpu" | "gpu"));
    }
}
