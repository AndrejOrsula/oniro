//! Checks that Oniro builds and runs autodiff on the pure-Rust Flex device
//! (no LLVM, no cubecl). Burn is a default dependency.

use burn::tensor::{Device, Tensor};

#[test]
fn autodiff_flex_backend_computes_gradients() {
    let device = Device::flex().autodiff();
    let x = Tensor::<1>::from_floats([1.0, 2.0, 3.0], &device).require_grad();
    let loss = (x.clone() * x.clone()).sum(); // sum(x^2)
    let grads = loss.backward();
    let gx = x.grad(&grads).expect("x has a gradient");
    // d/dx sum(x^2) = 2x
    let g = gx
        .into_data()
        .try_to_vec::<f32>()
        .expect("try_to_vec succeeds");
    assert_eq!(g, vec![2.0, 4.0, 6.0]);
}
