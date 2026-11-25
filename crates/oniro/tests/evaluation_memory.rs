//! Greedy evaluation runs no backward pass, so it must leave no autodiff graph steps behind: a
//! second, longer evaluation of a run ends with the live heap of the first.
#![cfg(feature = "gymnasium")]

use oniro::RunConfig;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

/// The system allocator with a count of the bytes currently allocated.
struct Counting;

static LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every request goes to the system allocator unchanged; the counter is bookkeeping only.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LIVE_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        // SAFETY: the caller upholds the contract of `GlobalAlloc::alloc` for `layout`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        LIVE_BYTES.fetch_sub(layout.size(), Ordering::Relaxed);
        // SAFETY: `pointer` came from `alloc` above with this `layout`.
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Small networks and planners: the check counts retained graph steps, not their size.
const TDMPC2: &str = "max_episode_steps = 100

[tdmpc2]
latent = 8
hidden = 16
horizon = 2
batch_size = 8
prefill_episodes = 1
episodes_per_round = 1
updates_per_round = 1
eval_episodes = 1
";
const TDMPC2_CONTINUOUS: &str = "max_episode_steps = 100

[tdmpc2_continuous]
latent = 8
hidden = 16
horizon = 2
batch_size = 8
plan_samples = 8
plan_pi_samples = 2
plan_elites = 2
plan_iters = 1
prefill_episodes = 1
episodes_per_round = 1
updates_per_round = 1
eval_episodes = 1
";
const DREAMER: &str = "max_episode_steps = 100

[dreamer]
imag_horizon = 2
imag_batch = 4
episodes_per_round = 1
wm_steps_per_round = 1
ac_steps_per_round = 1
pretrain_wm_steps = 1
eval_episodes_real = 1

[world_model]
batch_size = 2
window = 8

[world_model.rssm]
hidden = 16
groups = 2
classes = 4
feature = 8
";

/// Families that act through a network on the training device, on environments whose untrained
/// episodes always run to the step limit. The third entry continues the `[train]` table.
const CASES: [(&str, &str, &str); 6] = [
    ("sac", "mountaincar", ""),
    ("sac", "pendulum", ""),
    ("tdmpc2", "mountaincar", TDMPC2),
    ("tdmpc2", "pendulum", TDMPC2_CONTINUOUS),
    ("dreamer", "mountaincar", DREAMER),
    ("dreamer", "pendulum", DREAMER),
];

/// Far below what three retained episodes cost (megabytes for the smallest network here) and
/// above the bookkeeping a repeated evaluation may keep.
const RETAINED_LIMIT_BYTES: usize = 256 * 1024;

#[test]
fn greedy_evaluation_retains_no_memory() {
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    for (algo, env, family) in CASES {
        let config = RunConfig::from_toml_str(&format!(
            "[run]\nslug = \"{algo}_{env}\"\nsteps = 1\nseed = 0\ntier = \"cpu\"\n\n\
             [train]\nalgo = \"{algo}\"\nenv = \"{env}\"\n{family}"
        ))
        .expect("config parses")
        .with_run_root(tmp.path().join("runs"));
        let run = oniro::run_training(&config).expect("training succeeds");

        drop(oniro::evaluate_run(run.run_dir(), 1).expect("first evaluation succeeds"));
        let before = LIVE_BYTES.load(Ordering::Relaxed);
        drop(oniro::evaluate_run(run.run_dir(), 3).expect("second evaluation succeeds"));
        let retained = LIVE_BYTES.load(Ordering::Relaxed).saturating_sub(before);

        assert!(
            retained < RETAINED_LIMIT_BYTES,
            "{algo} on {env}: three evaluation episodes retained {retained} bytes"
        );
    }
}
