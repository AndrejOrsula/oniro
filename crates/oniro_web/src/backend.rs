//! CPU-tier backend module and stable backend type path.

mod cpu_backend;
mod display;
mod memory;

pub use cpu_backend::CpuBackend;
use cpu_backend::{DISPLAY_BUDGET_MS, MAX_DISPLAY_STEPS_PER_FRAME};
