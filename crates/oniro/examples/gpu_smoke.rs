//! Check that wgpu/Vulkan can run a matrix multiplication and return the expected values.
//! Run: `cargo run --release -p oniro --features gpu --example gpu_smoke`

use burn::tensor::{Device, DeviceKind, Tensor};

fn main() {
    let device = Device::wgpu(DeviceKind::default());
    let a = Tensor::<2>::from_data([[1.0f32, 2.0], [3.0, 4.0]], &device);
    let out = a
        .clone()
        .matmul(a)
        .into_data()
        .try_to_vec::<f32>()
        .expect("gpu tensor exports to host");
    assert_eq!(
        out.as_slice(),
        &[7.0, 10.0, 15.0, 22.0],
        "GPU matmul result"
    );
    println!("wgpu/Vulkan GPU matmul ok: {out:?}");
}
