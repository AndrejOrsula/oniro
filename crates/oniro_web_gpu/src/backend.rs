//! GPU-resident backend module and stable backend type path.

mod gpu_backend;
mod memory;
mod session;

pub use gpu_backend::GpuBackend;
use gpu_backend::{ResidentDispatch, ResidentLaunch, roster_cell};
