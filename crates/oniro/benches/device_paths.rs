//! Measures two device-boundary costs excluded by `benches/hot_paths.rs`:
//! `Tensor::into_data()` for Dreamer's `[horizon, batch]` reward/cont/value columns and continuous
//! MPPI's `[n_env, n]` scores, plus the resident TD-MPC2 elite selectors: native
//! `topk_with_indices` and browser masked argmax (`wedge/tdmpc2_continuous.rs::select_elites`).
//!
//! Run: `cargo bench -p oniro --features wedge --bench device_paths`. **Needs a working wgpu
//! adapter at run time** — that is why this is a separate target from `hot_paths`, which is pure
//! host code and runs anywhere.
//!
//! Tensors are built once outside each measured closure, so round-trip timings include transfer,
//! not the upstream compute; they are lower bounds on production stalls. Both selector arms pull
//! their `[n_env, elites]` index tensor with `into_data()`, so transfer is common to both timings.
//!
//! The browser selector is faster but shifted one A/B value by 2 ULP; evaluating changes requires
//! the resident A/B comparison.

use burn::backend::wgpu::WgpuDevice;
use burn::tensor::{Device, Int, Tensor};
use criterion::measurement::WallTime;
use criterion::{Criterion, criterion_group, criterion_main};
use std::hint;
use std::time::Duration;

/// Samples per benchmark — lower than `hot_paths`' 50 because each sample here contains a device
/// synchronisation, so the wall clock per sample is orders of magnitude larger.
const BENCH_SAMPLES: usize = 20;
/// Measurement window per benchmark, in seconds.
const MEASUREMENT_SECS: u64 = 5;

/// Dreamer's imagination rollout shape (`world_model/behaviour.rs`): a short horizon over the
/// replayed batch, three columns (reward, continue, value) pulled per behaviour update.
const HORIZON: usize = 5;
const BATCH: usize = 64;
/// The continuous MPPI candidate grid (`wedge/tdmpc2_continuous.rs`): `n_env` rows of
/// `plan_samples + plan_pi_samples` candidates, `plan_elites` of which are kept.
const N_ENV: usize = 8;
const N_CANDIDATES: usize = 280;
const N_ELITES: usize = 32;

#[must_use]
fn bounded<'a>(c: &'a mut Criterion, name: &'a str) -> criterion::BenchmarkGroup<'a, WallTime> {
    let mut group = c.benchmark_group(name);
    group.sample_size(BENCH_SAMPLES);
    group.measurement_time(Duration::from_secs(MEASUREMENT_SECS));
    group
}

/// Device to host: the two shapes production actually moves, and — for Dreamer — the two ways of
/// moving them.
///
/// The `three_pulls` / `cat_one_pull` pair prices the concatenation Dreamer's `sync_columns`
/// already performs. If the two are within noise the concatenation is buying nothing; if the single
/// pull wins, the sites that still pull column-by-column have a cheap, arithmetic-free improvement
/// available. Either way the answer is measured rather than assumed.
fn bench_roundtrip(c: &mut Criterion) {
    let dev = Device::from(WgpuDevice::default());
    let reward = Tensor::<2>::zeros([HORIZON, BATCH], &dev);
    let cont = Tensor::<2>::zeros([HORIZON, BATCH], &dev);
    let value = Tensor::<2>::zeros([HORIZON, BATCH], &dev);
    let catted = Tensor::cat(vec![reward.clone(), cont.clone(), value.clone()], 0);
    let scores = Tensor::<2>::zeros([N_ENV, N_CANDIDATES], &dev);

    let mut group = bounded(c, "roundtrip");
    group.bench_function("dreamer_three_pulls_5x64", |b| {
        b.iter(|| {
            let r = hint::black_box(reward.clone())
                .into_data()
                .try_to_vec::<f32>()
                .expect("benchmark tensor dtype matches its explicitly constructed backend tensor");
            let c = hint::black_box(cont.clone())
                .into_data()
                .try_to_vec::<f32>()
                .expect("benchmark tensor dtype matches its explicitly constructed backend tensor");
            let v = hint::black_box(value.clone())
                .into_data()
                .try_to_vec::<f32>()
                .expect("benchmark tensor dtype matches its explicitly constructed backend tensor");
            r.len() + c.len() + v.len()
        });
    });
    group.bench_function("dreamer_cat_one_pull_15x64", |b| {
        b.iter(|| {
            hint::black_box(catted.clone())
                .into_data()
                .try_to_vec::<f32>()
                .expect("benchmark tensor dtype matches its explicitly constructed backend tensor")
                .len()
        });
    });
    group.bench_function("mppi_scores_8x280", |b| {
        b.iter(|| {
            hint::black_box(scores.clone())
                .into_data()
                .try_to_vec::<f32>()
                .expect("benchmark tensor dtype matches its explicitly constructed backend tensor")
                .len()
        });
    });
    group.finish();
}

/// The two `select_elites` arms, transcribed from `wedge/tdmpc2_continuous.rs` at its real shape.
///
/// Scores are a deterministic non-monotone ramp: a constant or already-sorted input would let
/// either selector hit a best case that production never sees. Ties are avoided so the two arms
/// select the same set — the residual tie-order ambiguity is the measure-zero class the production
/// comment already accounts for, and this bench is not the place to re-litigate it.
fn bench_elite_selection(c: &mut Criterion) {
    let dev = Device::from(WgpuDevice::default());
    let values: Vec<f32> = (0..N_ENV * N_CANDIDATES)
        // Golden-ratio stride to `f32` precision — quasi-uniform in `[-10, 10)`, never repeating.
        .map(|i| (i as f32 * 0.618_034).fract() * 20.0 - 10.0)
        .collect();
    let score = Tensor::<1>::from_floats(values.as_slice(), &dev).reshape([N_ENV, N_CANDIDATES]);

    let mut group = bounded(c, "elite_selection");
    group.bench_function("topk_with_indices_8x280_k32", |b| {
        b.iter(|| {
            let (_, idx) = hint::black_box(score.clone()).topk_with_indices(N_ELITES, 1);
            idx.into_data()
                .try_to_vec::<i32>()
                .expect("benchmark tensor dtype matches its explicitly constructed backend tensor")
                .len()
        });
    });
    group.bench_function("argmax_mask_8x280_k32", |b| {
        b.iter(|| {
            let cols = Tensor::<1, Int>::arange(
                0..i64::try_from(N_CANDIDATES).expect("candidate count fits backend arange"),
                &dev,
            )
            .reshape([1, N_CANDIDATES])
            .repeat_dim(0, N_ENV);
            let mut work = hint::black_box(score.clone());
            let mut idx_cols: Vec<Tensor<2, Int>> = Vec::with_capacity(N_ELITES);
            for _ in 0..N_ELITES {
                let amax = work.clone().argmax(1);
                let picked = cols.clone().equal(amax.clone().repeat_dim(1, N_CANDIDATES));
                work = work.mask_fill(picked, f32::NEG_INFINITY);
                idx_cols.push(amax);
            }
            Tensor::cat(idx_cols, 1)
                .into_data()
                .try_to_vec::<i32>()
                .expect("benchmark tensor dtype matches its explicitly constructed backend tensor")
                .len()
        });
    });
    group.finish();
}

criterion_group!(benches, bench_roundtrip, bench_elite_selection);
criterion_main!(benches);
