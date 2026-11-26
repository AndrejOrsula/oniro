//! Shared UI for Oniro's CPU and WebGPU browser demos. [`PlaygroundApp`] renders the algorithm and
//! environment pickers, controls, scene and learning curve. [`PlaygroundBackend`] supplies each
//! tier's run lifecycle and playback: decoupled greedy environments on CPU or resident lanes on
//! GPU. Separate binaries select their backend at compile time: Flex or Wgpu.

mod app;
mod browser_query;
mod curve;
pub mod kit;
pub mod memory;
pub mod page;
mod playground_backend;
pub mod polygon;
pub mod style;

pub use app::PlaygroundApp;
pub use browser_query::{
    Autostart, AutostartError, ParsedBrowserRequest, is_plain_weights_file_name,
    is_same_origin_policy_url, parse_browser_request,
};
pub use curve::Curve;
pub use playground_backend::{
    AlgoMeta, CuratedRun, CurveCrossing, EnvMeta, MAX_ITERATIONS, MAX_NUM_ENVS, MAX_SHOWN_LANES,
    PlaygroundBackend, PolicyMode, PretrainedPolicy, RecipeCard, RunOptions, RunSpec,
};
