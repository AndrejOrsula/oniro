//! Shared configuration support for CPU-browser WASM integration binaries.

#[must_use]
pub fn run_toml(algo: &str, env: &str, seed: u64, steps: usize) -> String {
    format!(
        "[run]\n\
         seed = {seed}\n\
         steps = {steps}\n\
         num_envs = 1\n\
         \n\
         [train]\n\
         algo = \"{algo}\"\n\
         env = \"{env}\"\n"
    )
}
