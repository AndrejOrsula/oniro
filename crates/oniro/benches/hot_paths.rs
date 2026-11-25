//! Criterion micro-benchmarks of deterministic CPU work inside training loops, isolated from
//! backend-dependent tensor compute and usable as CI regression checks:
//!   * [`gae`] — the PPO GAE-λ advantage/return scan over a `[T][N]` vectorised rollout.
//!   * [`discounted_returns_to_go`] — REINFORCE's per-lane Monte-Carlo returns with autoreset resets.
//!   * [`TransitionReplay::try_push`] / [`TransitionReplay::try_sample`] — the SAC off-policy ring's
//!     insertion and minibatch draw.
//!   * the continuous MPPI planner's per-env elite sort, full-sort against partition.
//!
//! Also measures a vectorised collection sweep through `Lanes` and a short CPU TD-MPC2-continuous
//! run at the default planner shape, to put per-step costs in context.
//!
//! Run: `cargo bench -p oniro --features bench`. The `bench` feature exposes these internals via
//! `oniro::bench_support` without widening the normal public API.
//!
//! Each group uses [`BENCH_SAMPLES`] samples over [`MEASUREMENT_SECS`]; the run takes under two
//! minutes.

use criterion::measurement::WallTime;
use criterion::{Criterion, criterion_group, criterion_main};
use gymnasium::Env as _;
use gymnasium::envs::{CartPoleConfig, CartPoleEnv};
use oniro::bench_support::{Boundary, TransitionReplay};
use oniro::env::Pendulum;
use oniro::lanes_support::{DiscreteGymEnvs, Lanes};
use oniro::tdmpc2_continuous::TdMpc2ContinuousConfig;
use oniro::{bench_support, tdmpc2_continuous};
use rand::rngs::StdRng;
use std::hint;
use std::time::Duration;

/// Samples per benchmark. Criterion defaults to 100; 50 limits runtime while retaining outlier
/// classification.
const BENCH_SAMPLES: usize = 50;
/// Measurement window per benchmark, in seconds (criterion's default is 5).
const MEASUREMENT_SECS: u64 = 3;

/// The representative PPO iteration shape these benches are sized to: 128 steps × 64 lanes.
const T: usize = 128;
const N: usize = 64;

#[must_use]
fn bounded<'a>(c: &'a mut Criterion, name: &'a str) -> criterion::BenchmarkGroup<'a, WallTime> {
    let mut group = c.benchmark_group(name);
    group.sample_size(BENCH_SAMPLES);
    group.measurement_time(Duration::from_secs(MEASUREMENT_SECS));
    group
}

/// GAE over a 128-step, 64-lane rollout (a representative PPO iteration shape) with no episode
/// boundary in the window — the branch every non-boundary step takes, i.e. the scan's steady state.
fn bench_gae(c: &mut Criterion) {
    let reward = vec![vec![1.0f32; N]; T];
    let value = vec![vec![0.5f32; N]; T];
    let boundary = vec![vec![Boundary::Ongoing; N]; T];
    let bootstrap = vec![0.0f32; N];

    let mut group = bounded(c, "gae");
    group.bench_function("128x64", |b| {
        b.iter(|| {
            bench_support::gae(
                hint::black_box(&reward),
                hint::black_box(&value),
                hint::black_box(&boundary),
                hint::black_box(&bootstrap),
                0.99,
                0.95,
            )
        });
    });
    group.finish();
}

/// Discounted returns-to-go over a 128-step, 64-lane rollout (REINFORCE's per-lane MC return).
fn bench_returns_to_go(c: &mut Criterion) {
    let reward = vec![vec![1.0f32; N]; T];
    let first = vec![vec![0u32; N]; T];

    let mut group = bounded(c, "discounted_returns_to_go");
    group.bench_function("128x64", |b| {
        b.iter(|| {
            bench_support::discounted_returns_to_go(
                hint::black_box(&reward),
                hint::black_box(&first),
                0.99,
            )
        });
    });
    group.finish();
}

/// The SAC replay ring: a 256-transition minibatch draw from a full 100k-capacity ring, and the
/// per-step insertion that fills it (`obs_dim` 4, `act_dim` 1).
///
/// Insertion is benchmarked because `try_push` is on the per-environment-step path — the hottest
/// loop oniro has.
fn bench_replay(c: &mut Criterion) {
    use rand::SeedableRng;

    let (cap, obs_dim, act_dim) = (100_000usize, 4usize, 1usize);
    let mut replay = TransitionReplay::try_new(cap, obs_dim, act_dim)
        .expect("benchmark replay dimensions are valid");
    let obs = vec![0.1f32; obs_dim];
    for i in 0..cap {
        replay
            .try_push(&obs, &[0.0], i as f32, &obs, false)
            .expect("benchmark transition shape is valid");
    }
    let mut rng = StdRng::seed_from_u64(0);

    let mut group = bounded(c, "replay");
    group.bench_function("sample_256", |b| {
        b.iter(|| {
            replay
                .try_sample(hint::black_box(256), &mut rng)
                .expect("benchmark replay is populated")
        });
    });
    // Pushing into an already-full ring is the steady state: it overwrites rather than grows, so
    // the timing is the validation plus the column writes, with no allocation noise.
    group.bench_function("push_full_ring", |b| {
        b.iter(|| {
            replay
                .try_push(
                    hint::black_box(&obs),
                    hint::black_box(&[0.0]),
                    hint::black_box(1.0),
                    hint::black_box(&obs),
                    false,
                )
                .expect("benchmark transition shape is valid");
        });
    });
    group.finish();
}

/// The continuous MPPI planner's HOST block: `n_env = 8` envs each scoring `n = 280` candidate
/// sequences (`plan_samples + plan_pi_samples`), `plan_elites = 32`.
///
/// Benchmarks continuous MPPI host sorts. Production (`tdmpc2/model.rs`) fully sorts every
/// candidate index per env even though only the top `plan_elites` are ever read, so the two arms
/// price that choice directly:
///   * `full_sort` — the production `order.sort_by(|i, j| scores[j].total_cmp(&scores[i]))`.
///   * `select_nth` — `select_nth_unstable_by` to partition at `k`, then sort only the `k` elites.
///
/// Both select the SAME elite set. They are not bit-equivalent in ORDER beyond rank `k`, which is
/// why this is a benchmark and not a swap: production reads `elites[0]` as the best score and
/// weights the rest, so any adoption has to prove the elite ORDER matches too. The sort is priced
/// here in isolation; the softmax refit that follows it is a separate `O(elites · horizon · dim)`
/// cost this bench deliberately does not model.
fn bench_mppi_elites(c: &mut Criterion) {
    const N_ENV: usize = 8;
    const N_CANDIDATES: usize = 280;
    const N_ELITES: usize = 32;

    // Deterministic pseudo-random scores: a real planner's candidate returns are unordered, and a
    // sorted or constant input would measure the sort's best case rather than its real one.
    let scores: Vec<f32> = (0..N_ENV * N_CANDIDATES)
        .map(|i| {
            // The golden ratio's fractional part, to `f32` precision: successive multiples of an
            // irrational stride land quasi-uniformly in `[0, 1)` without repeating.
            let x = (i as f32 * 0.618_034).fract();
            x * 20.0 - 10.0
        })
        .collect();

    let mut group = bounded(c, "mppi_elite_selection");
    group.bench_function("full_sort_8x280", |b| {
        b.iter(|| {
            let scores = hint::black_box(&scores);
            let mut picked = 0usize;
            for e in 0..N_ENV {
                let base = e * N_CANDIDATES;
                let mut order: Vec<usize> = (0..N_CANDIDATES).collect();
                order.sort_by(|&i, &j| scores[base + j].total_cmp(&scores[base + i]));
                picked += order[..N_ELITES].len();
            }
            picked
        });
    });
    group.bench_function("select_nth_8x280_k32", |b| {
        b.iter(|| {
            let scores = hint::black_box(&scores);
            let mut picked = 0usize;
            for e in 0..N_ENV {
                let base = e * N_CANDIDATES;
                let mut order: Vec<usize> = (0..N_CANDIDATES).collect();
                order.select_nth_unstable_by(N_ELITES, |&i, &j| {
                    scores[base + j].total_cmp(&scores[base + i])
                });
                order.truncate(N_ELITES);
                order.sort_by(|&i, &j| scores[base + j].total_cmp(&scores[base + i]));
                picked += order.len();
            }
            picked
        });
    });
    group.finish();
}

/// **The denominator.** One vectorised collection sweep over 64 CartPole lanes through the real
/// `Lanes` substrate every CPU collector sits on.
///
/// Without this number the estimator timings above are uninterpretable: a microsecond-scale change
/// in `gae` is either significant or noise depending entirely on what one PPO iteration costs, and
/// a PPO iteration is `T` of these sweeps plus the network work. Multiply this by `T`
/// (128 in the shapes above) before comparing against any per-iteration figure — and remember the
/// product is still only the ENV half; the policy forward/backward is not in it.
fn bench_collection_sweep(c: &mut Criterion) {
    let envs = (0..N as u64)
        .map(|lane| {
            CartPoleEnv::new(CartPoleConfig::default().with_seed(11 + lane * 7))
                .expect("benchmark CartPole config is valid")
        })
        .collect();
    let mut lanes = Lanes::gym_discrete(DiscreteGymEnvs::CartPole(envs), None)
        .expect("benchmark lane substrate builds");
    lanes.reset_all().expect("benchmark lanes reset");
    // A fixed action per lane rather than a policy: this prices the env substrate, and a policy
    // forward would put backend compute inside a bench whose whole point is to exclude it.
    let actions: Vec<usize> = (0..N).map(|lane| lane % 2).collect();

    let mut group = bounded(c, "collection");
    group.bench_function("lanes_step_all_64", |b| {
        b.iter(|| {
            lanes
                .step_all(hint::black_box(&actions))
                .expect("benchmark sweep steps")
        });
    });
    group.finish();
}

/// End-to-end CPU TD-MPC2-continuous training with the default planner shape: 256 + 24 candidates,
/// 32 elites, 4 plan iterations, horizon 5. The trainer schedule is set to its minimum.
///
/// Planner settings stay at their defaults while the rest is small. The sort benchmark shows only
/// whether sorting is a meaningful share of planning time. The byte-exact test
/// (`model_based_golden::tdmpc2_continuous_matches_golden`) uses 40 candidates and finishes in
/// 0.05 s, too quickly to measure the full plan. This benchmark runs the Pendulum training path
/// with the full production candidate grid.
fn bench_tdmpc2_continuous_train(c: &mut Criterion) {
    let config = TdMpc2ContinuousConfig {
        seed: 11,
        prefill_episodes: 1,
        rounds: 1,
        episodes_per_round: 1,
        updates_per_round: 1,
        max_episode_steps: 20,
        // Never inside the measured window: evaluation plans too, and mixing it in would blur the
        // collection/update split this exists to size. 100 is the validated ceiling, and with
        // `rounds: 1` no round is ever a multiple of it.
        eval_every: 100,
        eval_episodes: 1,
        ..TdMpc2ContinuousConfig::default()
    };

    let mut group = c.benchmark_group("planner_end_to_end");
    // A single sample is a whole training run; criterion's floor is 10.
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(20));
    group.bench_function("tdmpc2_continuous_default_plan_shape", |b| {
        b.iter(|| {
            tdmpc2_continuous::train_tdmpc2_continuous(hint::black_box(&config), &|s| {
                Pendulum::try_new(s)
            })
            .expect("benchmark training run succeeds")
        });
    });
    group.finish();
}

criterion_group!(
    benches,
    bench_gae,
    bench_returns_to_go,
    bench_replay,
    bench_mppi_elites,
    bench_collection_sweep,
    bench_tdmpc2_continuous_train
);
criterion_main!(benches);
