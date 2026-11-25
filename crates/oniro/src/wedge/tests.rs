use super::bridge::{self, BRIDGE_INVARIANT, OBS_DIM};
use super::device_ring::DeviceRing;
use super::metrics::{self, ContinuousActionGrid};
use super::training_support;
use crate::toolkit::backend;
use crate::toolkit::returns::Boundary;
use crate::toolkit::smoothness::ActionMeasurements;
use burn::tensor::{Int, Tensor, TensorData};
use cubecl::CubeElement;
use cubecl::wgpu::{WgpuDevice, WgpuDeviceKind};
use gymnasium::envs::{ResidentContinuousEnv, WgpuResidentCartPole, WgpuResidentPendulum};
use rand::rngs::StdRng;
use std::path::Path;

use std::fs;

/// Resident bodies also run in the browser, where a synchronous GPU→host read panics. Native
/// tests cannot catch these reads. Two are known on the browser path: SAC's actor-loss statistic
/// and TD-MPC2's Burn `one_hot` (which validates its input with `into_scalar`). This host-only
/// test checks their awaited replacements.
#[test]
fn resident_browser_paths_avoid_known_synchronous_reads() {
    let source = |relative: &str| {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(relative);
        let source = fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("expected {relative} to exist: {error}"));
        match source.find("\nmod tests {") {
            Some(index) => source[..index].to_string(),
            None => source,
        }
    };
    let sac = source("src/wedge/sac/discrete.rs");
    assert!(
        !sac.contains("sac_discrete_actor_loss(") && sac.contains("sac_discrete_actor_loss_lazy("),
        "resident SAC must await the actor-loss statistic, not read it synchronously"
    );
    let tdmpc2 = source("src/wedge/tdmpc2.rs");
    assert!(
        !tdmpc2.contains(".one_hot::<"),
        "resident TD-MPC2 must one-hot on device, not through Burn's host-validated one_hot"
    );
}

/// One synthetic flag grid fed to both the return rule and the grid recorders yields
/// per-episode records aligned one-to-one with the returns. A launch row (`first == 1`) pays
/// 0, so with a unit reward elsewhere every return equals its episode's recorded decisions.
#[test]
fn resident_episode_records_align_with_the_returns_of_the_same_grid() {
    // Lane 0 resets at t3 (trailing partial dropped); lane 1 never resets; lane 2 launches at
    // t0 (an empty episode) and resets at t4; lane 3 terminates on the last step, whose
    // launch row never arrives, so it counts as never reset.
    let firsts: Vec<Vec<u32>> = vec![
        vec![0, 0, 1, 0],
        vec![0, 0, 0, 0],
        vec![0, 0, 0, 0],
        vec![1, 0, 0, 0],
        vec![0, 0, 1, 0],
        vec![0, 0, 0, 0],
    ];
    let (steps, lanes) = (firsts.len(), firsts[0].len());
    let rewards: Vec<Vec<f32>> = firsts
        .iter()
        .map(|row| {
            row.iter()
                .map(|&first| if first == 1 { 0.0 } else { 1.0 })
                .collect()
        })
        .collect();
    let returns = metrics::episode_returns_from(&rewards, &firsts, lanes, steps);
    assert_eq!(returns, [3.0, 6.0, 0.0, 3.0, 6.0]);
    let records = |events: &[crate::MetricEvent]| -> Vec<(f64, f64, f64)> {
        assert_eq!(events[1].values()["count"], returns.len() as f64);
        events[2..]
            .iter()
            .map(|event| {
                let values = event.values();
                (values["lane"], values["episode"], values["decisions"])
            })
            .collect()
    };
    let expected = [
        (0.0, 0.0, 3.0),
        (1.0, 0.0, 6.0),
        (2.0, 0.0, 0.0),
        (2.0, 1.0, 3.0),
        (3.0, 0.0, 6.0),
    ];

    let mut discrete = metrics::resident_eval_measurements(lanes, None)
        .expect("resident_eval_measurements succeeds");
    let actions: Vec<Vec<i32>> = (0..steps)
        .map(|t| {
            (0..lanes)
                .map(|lane| i32::try_from((t + lane) % 2).expect("fixture parity fits backend Int"))
                .collect()
        })
        .collect();
    metrics::record_resident_discrete_action_grid(
        "test",
        &mut discrete,
        &actions,
        &firsts,
        steps,
        lanes,
        2,
    )
    .expect("record_resident_discrete_action_grid succeeds");
    let mut events = Vec::new();
    metrics::finish_resident_eval_measurements(discrete, &mut events)
        .expect("finish_resident_eval_measurements succeeds");
    assert_eq!(records(&events), expected);
    for (record, &ret) in records(&events).iter().zip(&returns) {
        assert_eq!(record.2, f64::from(ret));
    }

    let mut continuous = metrics::resident_eval_measurements(lanes, Some(&[(-1.0, 1.0)]))
        .expect("resident_eval_measurements succeeds");
    let actions: Vec<Vec<f32>> = (0..steps)
        .map(|t| {
            (0..lanes)
                .map(|lane| ((t * 3 + lane) as f32 * 0.4).sin())
                .collect()
        })
        .collect();
    metrics::record_resident_continuous_action_grid(ContinuousActionGrid {
        family: "test",
        measurements: &mut continuous,
        actions: &actions,
        firsts: &firsts,
        rollout_steps: steps,
        num_envs: lanes,
        low: &[-1.0],
        high: &[1.0],
    })
    .expect("record_resident_continuous_action_grid succeeds");
    let mut events = Vec::new();
    metrics::finish_resident_eval_measurements(continuous, &mut events)
        .expect("finish_resident_eval_measurements succeeds");
    assert_eq!(records(&events), expected);
}

#[test]
fn resident_continuous_action_grid_records_the_clamped_executed_action() {
    // Two lanes, two dimensions, box [-1, 1] × [0, 2]. Lane 1 autoresets on the second step.
    let (low, high) = ([-1.0, 0.0], [1.0, 2.0]);
    let bounds = [(-1.0, 1.0), (0.0, 2.0)];
    let mut measurements = ActionMeasurements::try_new(2, Some(&bounds))
        .expect("ActionMeasurements::try_new succeeds");
    let actions = [
        vec![3.0, -5.0, 0.5, 1.0],
        vec![-4.0, 9.0, 7.0, 7.0],
        vec![0.25, 1.5, 0.5, 1.0],
    ];
    let firsts = [vec![0, 0], vec![0, 1], vec![0, 0]];
    metrics::record_resident_continuous_action_grid(ContinuousActionGrid {
        family: "PPO",
        measurements: &mut measurements,
        actions: &actions,
        firsts: &firsts,
        rollout_steps: 3,
        num_envs: 2,
        low: &low,
        high: &high,
    })
    .expect("record_resident_continuous_action_grid succeeds");
    let values = measurements
        .finish(0)
        .expect("finish succeeds")
        .values()
        .clone();

    // Lane 0 records three clamped decisions; lane 1 records one, flushes at its autoreset
    // launch (which records nothing), then records one more in a fresh window.
    assert_eq!(values["dimensions"], 2.0);
    assert_eq!(values["decisions"], 5.0);
    assert_eq!(values["windows"], 3.0);
    // Executed lane-0 trace: (1, 0), (-1, 2), (0.25, 1.5). Mean |Δ1| per dimension is
    // (2 + 1.25) / 2 and (2 + 0.5) / 2; their mean is 1.4375. The raw samples would give a
    // larger value, so this pins the clamp.
    assert_eq!(values["first_differences"], 2.0);
    assert!((values["mean_abs_first_difference"] - 1.4375).abs() < 1e-12);
    // Saturated decisions: lane 0 steps 1 and 2 (both dimensions on a bound).
    assert!((values["saturation_fraction"] - 0.4).abs() < 1e-12);
}

#[test]
fn resident_continuous_action_grid_refuses_malformed_grids() {
    type Case<'a> = (&'a [Vec<f32>], &'a [Vec<u32>], &'a str);
    let (low, high) = ([-2.0], [2.0]);
    let mut measurements = ActionMeasurements::try_new(2, Some(&[(-2.0, 2.0)]))
        .expect("ActionMeasurements::try_new succeeds");
    let cases: [Case<'_>; 4] = [
        (
            &[vec![0.0, 0.0]],
            &[],
            "one action and first row per rollout step",
        ),
        (
            &[vec![0.0]],
            &[vec![0, 0]],
            "one action vector and first flag",
        ),
        (
            &[vec![0.0, 0.0]],
            &[vec![0, 2]],
            "first flags must be 0 or 1",
        ),
        (&[vec![0.0, f32::NAN]], &[vec![0, 0]], ""),
    ];
    for (actions, firsts, expected) in cases {
        let error = metrics::record_resident_continuous_action_grid(ContinuousActionGrid {
            family: "PPO",
            measurements: &mut measurements,
            actions,
            firsts,
            rollout_steps: 1,
            num_envs: 2,
            low: &low,
            high: &high,
        })
        .expect_err("a malformed grid must be refused");
        assert!(error.to_string().contains(expected), "{error}");
    }
    let error = metrics::record_resident_continuous_action_grid(ContinuousActionGrid {
        family: "PPO",
        measurements: &mut measurements,
        actions: &[],
        firsts: &[],
        rollout_steps: 0,
        num_envs: 2,
        low: &low,
        high: &[],
    })
    .expect_err("mismatched bounds must be refused");
    assert!(error.to_string().contains("bound pair"), "{error}");
}

#[test]
fn resident_phase_boundaries_classify_errors_without_double_wrapping() {
    let collect = bridge::collect_result::<()>(Err(crate::OniroError::Component(
        "injected collection failure".to_string(),
    )))
    .expect_err("collection failure must propagate");
    assert_eq!(collect.phase(), Some(crate::TrainerPhase::Collect));

    let update = bridge::update_result::<()>(Err(crate::OniroError::Component(
        "injected learner failure".to_string(),
    )))
    .expect_err("learner failure must propagate");
    assert_eq!(
        update.phase(),
        Some(crate::TrainerPhase::UpdateActorValuePlanner)
    );

    let already_phased = bridge::collect_result::<()>(Err(crate::OniroError::Phase {
        phase: crate::TrainerPhase::Evaluate,
        error: Box::new(crate::OniroError::Component(
            "injected evaluation failure".to_string(),
        )),
    }))
    .expect_err("pre-classified failure must propagate");
    assert_eq!(already_phased.phase(), Some(crate::TrainerPhase::Evaluate));
}

/// The bridge seam's contract: every helper takes a gymnasium-owned TYPED lease and
/// validates it against the ENV's device selector before touching a runtime client. A
/// non-default env device cannot be mis-bridged through `WgpuDevice::default()` hardcoding.
///
/// Asserted on a real resident CartPole: its own observation lease bridges (and reads back the
/// same values an owned export of the same lease reads), while a lease presented against a
/// FOREIGN device selector is refused rather than bridged. Needs a device.
#[test]
fn bridge_helpers_accept_the_envs_own_lease_and_refuse_a_foreign_device() {
    let _ready = bridge::test_webgpu_ready();
    let _guard = crate::test_rng_guard();
    let n = 4usize;
    let mut env = WgpuResidentCartPole::new(n, 3);
    let _ = env.reset();
    let env_device = env.device().clone();

    let lease = env
        .obs_packed_buffer()
        .expect("resident CartPole hands out a typed lease");
    let bridged = bridge::bridge_obs(lease.clone(), n, &env_device)
        .expect("the env's own lease must bridge against the env's own device");
    let seen: Vec<f32> = bridged
        .into_data()
        .try_to_vec()
        .expect("bridged obs export");

    let client = bridge::wgpu_client(&env_device);
    let owned: Vec<f32> =
        f32::from_bytes(&client.read_one_unchecked(lease.clone_handle())).to_vec();
    assert_eq!(seen, owned, "the bridge must not copy or reshape the lease");

    let error = bridge::bridge_obs(lease.clone(), n, &WgpuDevice::new(WgpuDeviceKind::Cpu))
        .expect_err("a lease from another device must be refused, not bridged");
    assert!(
        error.to_string().contains("device"),
        "the refusal must name the device mismatch: {error}"
    );
    let error = bridge::bridge_obs_dim(lease, n, OBS_DIM + 1, &env_device)
        .expect_err("a wrong-width expectation must be refused, not bridged");
    assert!(
        error.to_string().contains("shape"),
        "the refusal must name the shape mismatch: {error}"
    );
}

/// The Burn-to-env bridge enforces its device-identity precondition in every build mode.
/// A mismatch must not reach [`action_lease`]'s unsafe conversion unchecked.
///
/// The mismatch is constructed for REAL, not simulated: a `try_new_on` with the
/// `WgpuDeviceKind::DiscreteGpu(0)` selector brings the env up on a SECOND logical wgpu device —
/// cubecl keys its servers by selector, and `DiscreteGpu(0)` maps to a different `DeviceId`
/// (type 0) than the default `DefaultDevice` (type 4), so the same adapter serves two distinct
/// device identities — while the action tensor
/// lives where every wedge Burn tensor lives, the default device. Driving that env must be
/// refused with the bridge's typed error BEFORE the unsafe conversion can label the
/// default-device handle with the foreign selector, because that mislabel is exactly the one
/// gymnasium's own lease validation cannot catch (the label matches the env's device, so
/// `step_device` would bind a foreign buffer into its kernel). Needs a device.
#[test]
fn action_bridge_refuses_a_foreign_device_env_before_the_unsafe_conversion() {
    let _ready = bridge::test_webgpu_ready();
    let _guard = crate::test_rng_guard();
    let n = 4usize;
    let foreign = WgpuDevice::new(WgpuDeviceKind::DiscreteGpu(0));
    assert_ne!(
        foreign,
        bridge::burn_wgpu_device().expect("the wedge's Burn device is a wgpu one"),
        "fixture premise: the explicit selector must differ from the wedge's Burn device"
    );
    let mut env = WgpuResidentCartPole::try_new_on(n, 11, foreign.clone())
        .expect("one adapter admits a second logical device");
    assert_eq!(env.device(), &foreign, "the env lives on the second device");
    let _ = env.reset();

    // Built exactly as every trainer builds an action: on the DEFAULT Burn device.
    let action = Tensor::<1, Int>::zeros([n], &backend::device());
    let error = bridge::step_discrete(&mut env, bridge::int_handle(action))
        .expect_err("a default-device action handle must not drive an env on another device");
    assert!(
        matches!(error, crate::OniroError::BackendAdapter(_)),
        "the refusal speaks the bridge's typed vocabulary: {error:?}"
    );
    assert!(
        error.to_string().contains("device"),
        "the refusal must name the device mismatch: {error}"
    );
}

/// A `first == 1` row is the resident kernel's autoreset LAUNCH, not a transition: the action it
/// was handed was discarded, its reward is 0, and the obs recorded for it is the finished
/// episode's terminal state. [`training_support::training_rows`] must drop exactly those flat
/// rows (t-major, `row = t*N + lane`) and keep every other one, so no on-policy loss ever sees
/// them. Host-only — no device needed.
#[test]
fn training_rows_drops_only_the_autoreset_rows() {
    // 3 steps x 2 lanes: lane 0 autoresets at t=1 (row 2), lane 1 at t=2 (row 5).
    let first = vec![vec![0u32, 0], vec![1, 0], vec![0, 1]];
    assert_eq!(
        training_support::training_rows(&first, 2, 3),
        vec![0, 1, 3, 4]
    );
}

/// The block every resident PPO limb runs between GAE and the minibatch loop: the trained rows
/// are the window MINUS its autoreset launches, and the advantage is standardised over EXACTLY
/// those rows. Normalising the whole flat window instead (what the trainers did) let an autoreset
/// row's `γ·V(fresh init) − V(terminal)` — an arbitrary number with no transition behind it —
/// shift and rescale every real row, so this feeds one such row a huge outlier and pins the
/// surviving rows to the values their OWN mean/std give. Host-only — no device needed.
#[test]
fn training_rows_normalized_adv_excludes_the_autoreset_rows() {
    // 3 steps x 2 lanes; the autoreset rows (2 and 5) carry ±1e6 advantages.
    let first = vec![vec![0u32, 0], vec![1, 0], vec![0, 1]];
    let mut adv = vec![1.0f32, 3.0, 1e6, 5.0, 7.0, -1e6];
    let rows = training_support::training_rows_normalized_adv(&mut adv, &first, 2, 3);
    assert_eq!(
        rows.len(),
        3 * 2 - 2,
        "one row dropped per autoreset launch"
    );
    assert_eq!(rows, vec![0, 1, 3, 4]);
    // Trained rows [1, 3, 5, 7]: mean 4, population std √5 — untouched by the two outliers.
    let expected = [-3.0, -1.0, 1.0, 3.0].map(|d: f32| d / 5.0f32.sqrt());
    for (&row, want) in rows.iter().zip(expected) {
        assert!(
            (adv[row] - want).abs() < 1e-4,
            "row {row} normalised to {} against the trained rows' statistics, want {want}",
            adv[row]
        );
    }
    // The dropped rows are left exactly as GAE produced them — nothing reads them again.
    assert_eq!(adv[2], 1e6);
    assert_eq!(adv[5], -1e6);
}

/// An episode that spans two rollout windows must be reported ONCE, WHOLE, by the window that
/// closes it: the resident PPO env persists across iterations, so a per-window tally would cap
/// every reported return at `rollout_steps`. Window 1 (2 steps, r=1) closes nothing, so it
/// reports the in-progress 2.0; window 2 pays 2 more rewards and then autoresets (`first == 1`,
/// r = 0), closing an episode whose true return is 4 — ABOVE that window's 3-step length, which a
/// window-local tally could never report. Host-only — no device needed.
#[test]
fn mean_episode_return_carry_reports_an_episode_spanning_two_windows() {
    let mut carry = vec![0.0f32];
    let w1 = (vec![vec![1.0], vec![1.0]], vec![vec![0u32], vec![0]]);
    assert_eq!(
        metrics::mean_episode_return_carry(&w1.0, &w1.1, 1, 2, &mut carry),
        2.0
    );
    let w2 = (
        vec![vec![1.0], vec![1.0], vec![0.0]],
        vec![vec![0u32], vec![0], vec![1]],
    );
    assert_eq!(
        metrics::mean_episode_return_carry(&w2.0, &w2.1, 1, 3, &mut carry),
        4.0
    );
    // The autoreset row restarts the lane's tally: it pays 0 and nothing follows it here.
    assert_eq!(carry, vec![0.0]);
}

/// The boundary grid must come from the rollout's OWN `terminated` column, not from the NEXT
/// step's autoreset flag: the two agree for every `t < steps-1`, but the inference is
/// unconditionally "no boundary" on the horizon step (whose `first` is never collected), so a
/// lane that terminated exactly there bootstrapped `γ·V(terminal state)` instead of 0. Host-only
/// — no device needed.
#[test]
fn boundaries_from_terminated_marks_the_horizon_step() {
    // 3 steps x 2 lanes: lane 0 terminates at t=0 (hence its autoreset `first` at t=1), lane 1
    // terminates at t=2 — the horizon, whose reset flag would only surface at the uncollected t=3.
    let term = vec![vec![1u32, 0], vec![0, 0], vec![0, 1]];
    let first = [vec![0u32, 0], vec![1, 0], vec![0, 0]];
    let done = training_support::boundaries_from_terminated(&term, 2, 3);
    // Reference flag inferred from reset markers, for comparison.
    let inferred: Vec<Vec<Boundary>> = (0..3)
        .map(|t| {
            (0..2)
                .map(|lane| {
                    if t + 1 < 3 && first[t + 1][lane] == 1 {
                        Boundary::Terminated
                    } else {
                        Boundary::Ongoing
                    }
                })
                .collect()
        })
        .collect();
    assert_eq!(done[0], inferred[0], "the two agree away from the horizon");
    assert_eq!(done[1], inferred[1], "the two agree away from the horizon");
    assert_eq!(
        done[2],
        [Boundary::Ongoing, Boundary::Terminated],
        "lane 1 terminated on the horizon step and must be marked done"
    );
    assert_eq!(
        inferred[2],
        [Boundary::Ongoing, Boundary::Ongoing],
        "which the next-step inference can never do"
    );
}

/// A CONTINUOUS resident reports its step cap on the `truncated` channel, which the discrete
/// construction above cannot see at all — and on resident Pendulum, which has no terminal state,
/// that channel carries EVERY boundary there is. The continuous grid must therefore pair a
/// `truncated` step with `V(s_final) = value[t+1]` (`bootstrap` on the horizon step, the kernel
/// autoresetting one launch late) and emit [`Boundary::Truncated`], keeping `terminated`
/// absorbing. Pinned at BOTH levels: the
/// grid itself, and the value target `gae` builds from it — with γ = λ = 1 an absorbing cap
/// regresses the critic onto the bare truncated return `r`, which is the whole defect. Host-only
/// — no device needed.
#[test]
fn boundaries_from_terminated_continuous_bootstraps_the_step_cap() {
    use crate::toolkit::returns;

    // 3 steps x 2 lanes, as the two DEVICE channels carry them. Lane 0: a REAL terminal at t=0
    // (`terminated`) and a CAP at t=2, the horizon (`truncated`). Lane 1: a CAP at t=1. The two
    // columns are mutually exclusive, exactly as both resident continuous envs report them.
    let terminated = vec![vec![1u32, 0], vec![0, 0], vec![0, 0]];
    let truncated = vec![vec![0.0f32, 0.0], vec![0.0, 1.0], vec![1.0, 0.0]];
    let value = vec![vec![10.0f32, 20.0], vec![11.0, 21.0], vec![12.0, 22.0]];
    let boot = vec![13.0f32, 23.0];
    let done = training_support::boundaries_from_terminated_continuous(
        &terminated,
        &truncated,
        &value,
        &boot,
        2,
        3,
    );
    assert_eq!(
        done[0],
        [Boundary::Terminated, Boundary::Ongoing],
        "a real terminal stays absorbing; a lane with no boundary is ongoing"
    );
    assert_eq!(
        done[1],
        [Boundary::Ongoing, Boundary::Truncated(22.0)],
        "the cap at t=1 bootstraps V(s_final) = value[2], the row still holding the final obs"
    );
    assert_eq!(
        done[2],
        [Boundary::Truncated(13.0), Boundary::Ongoing],
        "the cap on the HORIZON step bootstraps the post-rollout `bootstrap` instead"
    );
    // Apply one boundary column (`terminated || truncated`) to the discrete construction.
    let any_boundary = vec![vec![1u32, 0], vec![0, 1], vec![1, 0]];
    let absorbing = training_support::boundaries_from_terminated(&any_boundary, 2, 3);
    assert_eq!(
        absorbing[1][1],
        Boundary::Terminated,
        "which collapses the cap into an absorbing terminal"
    );

    // γ = λ = 1, r = 1 everywhere: lane 0's horizon cap must target r + V(s_final) = 1 + 13 = 14,
    // where the absorbing grid targets the bare r = 1 (V(s_next) thrown away).
    let reward = vec![vec![1.0f32; 2]; 3];
    let ret = returns::gae(&reward, &value, &done, &boot, 1.0, 1.0).returns;
    let ret_absorbing = returns::gae(&reward, &value, &absorbing, &boot, 1.0, 1.0).returns;
    assert_eq!(ret[2][0], 14.0, "truncation keeps γ·V(s_final)");
    assert_eq!(
        ret_absorbing[2][0], 1.0,
        "the absorbing grid regresses the critic onto the bare truncated return"
    );
    // ... and the λ recursion is cut all the same: t=1 lane 1 must NOT inherit t=2's advantage.
    assert_eq!(
        ret[1][1], 23.0,
        "a truncation still cuts the recursion: r + V(s_final) = 1 + 22, not the 25 an ongoing \
             step would carry A_{{k+1}} into"
    );
}

/// The EPISODE-COUNT INVARIANT of the typed [`bridge::step_truncated`] channel: the device's
/// `truncated` must fire on exactly the launches — and lanes — a host step-count mirror fires on.
/// Drift by one and a cap would either sail through as an ordinary step (no bootstrap cut, the λ
/// recursion running across two episodes) or fire a step early on a lane the kernel never ended.
///
/// So the host mirror is built here (`sc` restarts on `first == 1`, otherwise +1; capped at
/// `sc >= MAX_EPISODE_STEPS`, the trait const that IS the in-kernel cap) and compared against the
/// device channel lane-for-lane at EVERY launch — the "run both signals side by side" check, once,
/// for the one formula all four continuous collectors share. Resident Pendulum is the sharp case:
/// it has no terminal state, so `terminated` must stay 0 throughout while EVERY boundary it can
/// report lands on `truncated`, on launch 200 exactly. Zero torque, so the lanes stay phase-locked.
/// Needs a device.
#[test]
fn the_device_truncation_channel_matches_the_host_step_mirror() {
    let dev = backend::device();
    let n = 4usize;
    let cap = WgpuResidentPendulum::MAX_EPISODE_STEPS;
    let mut env = WgpuResidentPendulum::new(n, 7);
    let env_device = ResidentContinuousEnv::device(&env).clone();
    let client = bridge::wgpu_client(&env_device);
    // Consumes the all-lanes autoreset launch, so the mirror starts at 0 alongside the kernel's
    // `step_count`.
    env.reset();
    let mut lane_steps = Tensor::<1>::zeros([n], &dev);
    let mut boundaries = 0usize;
    // Two launches past the cap: the capped step itself, then its autoreset.
    for launch in 1..=cap + 2 {
        let action = Tensor::<1>::zeros([n], &dev);
        let step = bridge::step_continuous(&mut env, bridge::float_handle(action))
            .expect(BRIDGE_INVARIANT);
        let first_t = bridge::step_first(&step, n, &env_device)
            .expect(BRIDGE_INVARIANT)
            .float();
        // The host step-count mirror.
        lane_steps = lane_steps.add_scalar(1.0) * (first_t.neg().add_scalar(1.0));
        let mirrored: Vec<f32> = lane_steps
            .clone()
            .greater_equal_elem(cap as f32)
            .float()
            .into_data()
            .try_to_vec()
            .expect("mirror export");
        // The DEVICE channels.
        let truncated: Vec<f32> = bridge::step_truncated(&step, n, &env_device)
            .expect(BRIDGE_INVARIANT)
            .float()
            .into_data()
            .try_to_vec()
            .expect("truncated export");
        let terminated = bridge::step_terminated_handle(&step).expect(BRIDGE_INVARIANT);
        let term: Vec<u32> = u32::from_bytes(&client.read_one_unchecked(terminated)).to_vec();
        for lane in 0..n {
            assert_eq!(
                truncated[lane], mirrored[lane],
                "launch {launch} lane {lane}: the device truncation channel must fire on \
                     exactly the launches the host step mirror does"
            );
            assert_eq!(
                term[lane], 0,
                "launch {launch} lane {lane}: resident Pendulum has no terminal state, so its \
                     `terminated` channel must stay zero"
            );
            if truncated[lane] != 0.0 {
                boundaries += 1;
                assert_eq!(
                    launch, cap,
                    "the only boundary resident Pendulum reports is its step cap"
                );
            }
        }
    }
    assert_eq!(
        boundaries,
        n,
        "every lane must have hit the cap exactly once in {} launches",
        cap + 2
    );
}

/// Window-mode gather is a correct strided, lane-consistent sequence read. Push 6 steps of a
/// 2-lane ring where every slot's obs/action/reward carry a UNIQUE id `s*100 + l` (step, lane).
/// A window is one lane's consecutive rows, so within each returned window: obs[k] must equal
/// its own step's action (same slot), and obs[k+1] must be obs[k] + 100 (the logically-next row
/// of the SAME lane — id increments by 100 per row, lane fixed). This proves the `select` +
/// reshape is contiguous per lane and seam-free, independent of which windows the RNG drew.
#[test]
fn device_ring_windows_gather_contiguous_lane_steps() {
    use rand::SeedableRng;
    let dev = backend::device();
    let (n, cap) = (2usize, 16usize);
    let mut ring = DeviceRing::new(cap, n, &dev);
    for s in 0..6usize {
        // obs id broadcast across all OBS_DIM channels for both lanes.
        let mut obs_vec = Vec::with_capacity(n * OBS_DIM);
        for l in 0..n {
            let id = (s * 100 + l) as f32;
            for _ in 0..OBS_DIM {
                obs_vec.push(id);
            }
        }
        let obs = Tensor::<2>::from_data(TensorData::new(obs_vec, [n, OBS_DIM]), &dev);
        let action = Tensor::<1, Int>::from_ints(
            [
                i32::try_from(s * 100).expect("fixture marker fits backend Int"),
                i32::try_from(s * 100 + 1).expect("fixture marker fits backend Int"),
            ]
            .as_slice(),
            &dev,
        );
        let reward = Tensor::<1>::from_data(
            TensorData::new(vec![(s * 100) as f32, (s * 100 + 1) as f32], [n]),
            &dev,
        );
        let terminated = Tensor::<1>::zeros([n], &dev);
        let first = Tensor::<1>::zeros([n], &dev);
        ring.push(obs, action, reward, terminated, first);
    }

    let (batch, w) = (8usize, 3usize);
    let mut window_rng = StdRng::seed_from_u64(1);
    let wb = ring
        .sample_windows(batch, w, &mut window_rng)
        .expect("6 rows fit length-3 windows");
    assert_eq!(wb.batch, batch);
    assert_eq!(wb.w, w);

    let obs: Vec<f32> = wb.obs.into_data().try_to_vec().expect("obs export");
    let action: Vec<i32> = wb.action.into_data().try_to_vec().expect("action export");
    let reward: Vec<f32> = wb.reward.into_data().try_to_vec().expect("reward export");

    for i in 0..batch {
        for k in 0..w {
            // obs[i, k, 0]: window i, step k, channel 0.
            let o_k = obs[(i * (w + 1) + k) * OBS_DIM];
            let o_k1 = obs[(i * (w + 1) + k + 1) * OBS_DIM];
            let a_k = action[i * w + k];
            let r_k = reward[i * w + k];
            // Same slot: obs id == action id == reward id.
            assert_eq!(o_k, a_k as f32, "window {i} step {k}: obs vs action");
            assert_eq!(o_k, r_k, "window {i} step {k}: obs vs reward");
            // Logically-next row of the SAME lane: id increments by exactly 100.
            assert_eq!(
                o_k1,
                o_k + 100.0,
                "window {i} step {k}: next obs is next row of same lane"
            );
        }
    }
}
