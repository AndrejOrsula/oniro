use crate::toolkit::backend;
#[cfg(test)]
use crate::toolkit::nets::PolicyNet;
#[cfg(test)]
use crate::toolkit::smoothness;
use crate::toolkit::smoothness::ActionMeasurements;
#[cfg(test)]
use crate::toolkit::smoothness::EpisodeRecord;
use crate::wedge::bridge;
#[cfg(test)]
use crate::wedge::bridge::BRIDGE_INVARIANT;
use crate::wedge_algo;
use burn::tensor::{Int, Tensor};
use core::sync::atomic::{AtomicBool, Ordering};
use cubecl::CubeElement;
use cubecl::server::Handle;
use cubecl::wgpu::WgpuDevice;
#[cfg(test)]
use gymnasium::envs::WgpuResidentCartPole;
use std::fmt::Debug;
use std::mem;

/// The shared lane, horizon, and seed controls for resident greedy evaluation.
pub(super) struct ResidentEvalControls {
    pub(super) lanes: usize,
    pub(super) steps: usize,
    pub(super) seed: u64,
}

/// Host-side continuous action rows and their lane geometry for measurement.
pub(super) struct ContinuousActionGrid<'a> {
    pub(super) family: &'a str,
    pub(super) measurements: &'a mut ActionMeasurements,
    pub(super) actions: &'a [Vec<f32>],
    pub(super) firsts: &'a [Vec<u32>],
    pub(super) rollout_steps: usize,
    pub(super) num_envs: usize,
    pub(super) low: &'a [f32],
    pub(super) high: &'a [f32],
}

/// Pending device rows and their layout, awaiting a single batched measurement read.
pub(super) struct PendingContinuousActionGrid<'a> {
    pub(super) family: &'a str,
    pub(super) measurements: &'a mut ActionMeasurements,
    pub(super) device: &'a WgpuDevice,
    pub(super) actions: Vec<Tensor<2>>,
    pub(super) first_handles: Vec<Handle>,
    pub(super) num_envs: usize,
    pub(super) low: &'a [f32],
    pub(super) high: &'a [f32],
}

/// An evaluation collector with per-episode accounting, retaining at most the managed
/// resident episode bound per lane, so a long fixed-horizon rollout keeps a bounded record set.
pub(super) fn resident_eval_measurements(
    lanes: usize,
    bounds: Option<&[(f32, f32)]>,
) -> crate::Result<ActionMeasurements> {
    Ok(ActionMeasurements::try_new(lanes, bounds)?
        .with_episodes(wedge_algo::MAX_RESIDENT_EVAL_EPISODES))
}

/// Close a resident evaluation collector under [`episode_returns_from`]'s rule and push
/// its events. The recorders below end a lane's episode at every `first == 1` row, where the
/// return rule pushes that lane's running return; a lane with no such row contributes its whole
/// window as one episode, and any other lane's trailing partial episode (including one whose
/// terminal step is the last rollout step, whose `first` row never arrives) is dropped. Episode
/// records are emitted lane-major, the order of the returns.
pub(super) fn finish_resident_eval_measurements(
    mut measurements: ActionMeasurements,
    events: &mut Vec<crate::MetricEvent>,
) -> crate::Result<()> {
    measurements.end_lanes_without_episodes()?;
    measurements.finish_into(0, events)
}

/// Record one `[steps][num_envs]` discrete action grid. A `first == 1` row is the autoreset
/// launch whose action the env discarded: it ends the lane's episode (a flush without episode
/// accounting) and records nothing.
pub(super) fn record_resident_discrete_action_grid(
    family: &str,
    measurements: &mut ActionMeasurements,
    actions: &[Vec<i32>],
    firsts: &[Vec<u32>],
    rollout_steps: usize,
    num_envs: usize,
    n_actions: usize,
) -> crate::Result<()> {
    let invalid = |message: &str| {
        crate::OniroError::Component(format!("invalid resident {family} action grid: {message}"))
    };
    if actions.len() != rollout_steps || firsts.len() != rollout_steps {
        return Err(invalid(
            "expected one action and first row per rollout step",
        ));
    }
    if actions.iter().any(|row| row.len() != num_envs)
        || firsts.iter().any(|row| row.len() != num_envs)
    {
        return Err(invalid(
            "expected one action and first flag per environment lane",
        ));
    }
    for (action_row, first_row) in actions.iter().zip(firsts) {
        if first_row.iter().any(|&first| first > 1) {
            return Err(invalid("first flags must be 0 or 1"));
        }
        if action_row
            .iter()
            .any(|&action| usize::try_from(action).map_or(true, |action| action >= n_actions))
        {
            return Err(invalid("action label outside the environment domain"));
        }
    }

    for (action_row, first_row) in actions.iter().zip(firsts) {
        let lanes = action_row.iter().zip(first_row).enumerate();
        for (lane, (&action, &first)) in lanes {
            if first == 1 {
                measurements.end_episode(lane)?;
            } else {
                measurements.record(lane, &[action as f32], false)?;
            }
        }
    }
    Ok(())
}

/// The continuous sibling of [`record_resident_discrete_action_grid`]: `actions` holds one
/// row-major `[num_envs · action_dim]` row per rollout step of RAW policy samples (what the
/// on-policy loss keeps), and the recorded value is the EXECUTED action — the same per-dimension
/// clamp to `[low, high]` the trainer applied on device before stepping. A clamp is an exact
/// selection, so the host and device values agree bit-for-bit; a non-finite sample stays
/// non-finite and is refused by the window rather than silently clamped. Autoreset launches
/// (`first == 1`) end the lane's episode and record nothing, because the env discarded that
/// action.
pub(super) fn record_resident_continuous_action_grid(
    grid: ContinuousActionGrid<'_>,
) -> crate::Result<()> {
    let ContinuousActionGrid {
        family,
        measurements,
        actions,
        firsts,
        rollout_steps,
        num_envs,
        low,
        high,
    } = grid;
    let invalid = |message: &str| {
        crate::OniroError::Component(format!("invalid resident {family} action grid: {message}"))
    };
    let action_dim = low.len();
    if action_dim == 0 || high.len() != action_dim {
        return Err(invalid("expected one bound pair per action dimension"));
    }
    if actions.len() != rollout_steps || firsts.len() != rollout_steps {
        return Err(invalid(
            "expected one action and first row per rollout step",
        ));
    }
    if actions.iter().any(|row| row.len() != num_envs * action_dim)
        || firsts.iter().any(|row| row.len() != num_envs)
    {
        return Err(invalid(
            "expected one action vector and first flag per environment lane",
        ));
    }
    if firsts.iter().flatten().any(|&first| first > 1) {
        return Err(invalid("first flags must be 0 or 1"));
    }

    let mut executed = vec![0.0f32; action_dim];
    for (action_row, first_row) in actions.iter().zip(firsts) {
        let lanes = action_row.chunks(action_dim).zip(first_row).enumerate();
        for (lane, (raw, &first)) in lanes {
            if first == 1 {
                measurements.end_episode(lane)?;
                continue;
            }
            let dimensions = executed.iter_mut().zip(raw).zip(low).zip(high);
            for (((slot, &value), &lo), &hi) in dimensions {
                *slot = value.clamp(lo, hi);
            }
            measurements.record(lane, &executed, false)?;
        }
    }
    Ok(())
}

/// The most collection or evaluation steps a measuring resident trainer holds on the
/// device before reading them back, so a long evaluation interval never pins an unbounded number of
/// action tensors and first-flag buffers. Windows stream across these reads; only the interval end
/// closes them.
pub(super) const MEASURED_READ_STEPS: usize = 64;

/// Read back pending discrete collection steps (one `[num_envs]` action tensor and one
/// first-flag handle per step) and record them through [`record_resident_discrete_action_grid`].
/// Measuring-only: an unmeasured run never reaches it, so it adds no read to that path.
pub(super) async fn record_pending_discrete_actions(
    family: &str,
    measurements: &mut ActionMeasurements,
    device: &WgpuDevice,
    actions: Vec<Tensor<1, Int>>,
    first_handles: Vec<Handle>,
    num_envs: usize,
    n_actions: usize,
) -> crate::Result<()> {
    let steps = actions.len();
    if steps != first_handles.len() {
        return Err(crate::OniroError::Component(format!(
            "resident {family} measured {steps} action steps but {} first-flag steps",
            first_handles.len()
        )));
    }
    if steps == 0 {
        return Ok(());
    }
    let failed = |what: &str, error: &dyn Debug| {
        crate::OniroError::Component(format!("resident {family} measured {what}: {error:?}"))
    };
    let flat = Tensor::stack::<2>(actions, 0)
        .into_data_async()
        .await
        .map_err(|error| {
            crate::OniroError::BackendAdapter(format!(
                "resident {family} measured action read: {error:?}"
            ))
        })?
        .try_to_vec::<i32>()
        .map_err(|error| failed("action export", &error))?;
    let actions: Vec<Vec<i32>> = flat.chunks(num_envs).map(<[i32]>::to_vec).collect();
    let firsts = read_first_flags(family, device, first_handles).await?;
    record_resident_discrete_action_grid(
        family,
        measurements,
        &actions,
        &firsts,
        steps,
        num_envs,
        n_actions,
    )
}

/// The continuous sibling of [`record_pending_discrete_actions`]: one `[num_envs, action_dim]`
/// executed-action tensor per step, recorded through [`record_resident_continuous_action_grid`].
pub(super) async fn record_pending_continuous_actions(
    pending: PendingContinuousActionGrid<'_>,
) -> crate::Result<()> {
    let PendingContinuousActionGrid {
        family,
        measurements,
        device,
        actions,
        first_handles,
        num_envs,
        low,
        high,
    } = pending;
    let steps = actions.len();
    if steps != first_handles.len() {
        return Err(crate::OniroError::Component(format!(
            "resident {family} measured {steps} action steps but {} first-flag steps",
            first_handles.len()
        )));
    }
    if steps == 0 {
        return Ok(());
    }
    let failed = |what: &str, error: &dyn Debug| {
        crate::OniroError::Component(format!("resident {family} measured {what}: {error:?}"))
    };
    let flat = Tensor::stack::<3>(actions, 0)
        .into_data_async()
        .await
        .map_err(|error| {
            crate::OniroError::BackendAdapter(format!(
                "resident {family} measured action read: {error:?}"
            ))
        })?
        .try_to_vec::<f32>()
        .map_err(|error| failed("action export", &error))?;
    let actions: Vec<Vec<f32>> = flat
        .chunks(num_envs * low.len())
        .map(<[f32]>::to_vec)
        .collect();
    let firsts = read_first_flags(family, device, first_handles).await?;
    record_resident_continuous_action_grid(ContinuousActionGrid {
        family,
        measurements,
        actions: &actions,
        firsts: &firsts,
        rollout_steps: steps,
        num_envs,
        low,
        high,
    })
}

/// The synchronous checkpoint-evaluation sibling of [`record_pending_continuous_actions`]:
/// drains the pending `[num_envs, action_dim]` executed-action tensors and records them against the
/// matching tail of the first-flag rows the evaluator already read for its returns.
pub(super) fn record_greedy_continuous_actions(
    family: &str,
    measurements: &mut ActionMeasurements,
    pending: &mut Vec<Tensor<2>>,
    first: &[Vec<u32>],
    num_envs: usize,
    low: &[f32],
    high: &[f32],
) -> crate::Result<()> {
    let steps = pending.len();
    if steps == 0 {
        return Ok(());
    }
    let flat = backend::host_vec::<f32, _, _>(
        Tensor::stack::<3>(mem::take(pending), 0),
        &format!("resident {family} measured action"),
    )?;
    let actions: Vec<Vec<f32>> = flat
        .chunks(num_envs * low.len())
        .map(<[f32]>::to_vec)
        .collect();
    record_resident_continuous_action_grid(ContinuousActionGrid {
        family,
        measurements,
        actions: &actions,
        firsts: &first[first.len() - steps..],
        rollout_steps: steps,
        num_envs,
        low,
        high,
    })
}

/// One batched read of per-step first-flag buffers, as `u32` rows.
pub(super) async fn read_first_flags(
    family: &str,
    device: &WgpuDevice,
    first_handles: Vec<Handle>,
) -> crate::Result<Vec<Vec<u32>>> {
    Ok(bridge::wgpu_client(device)
        .read_async(first_handles)
        .await
        .map_err(|error| {
            crate::OniroError::BackendAdapter(format!(
                "resident {family} measured first-flag read: {error:?}"
            ))
        })?
        .iter()
        .map(|bytes| u32::from_bytes(bytes).to_vec())
        .collect())
}

// ---- Opt-in per-update phase measurement (browser-perf attribution) ------------------------------
//
// OFF by default and in every normal run, so it changes nothing about training: the parity tests and
// the shipped pages never enable it, so their code path has no timers or barriers and keeps the
// snapshot intact. The resident browser flips it on for an admitted `?measure=1`
// run. When ON, an instrumented `*_browser` trainer logs one `log::info!("[measure] …")` line per
// update with the wall-clock ms of each phase (collection / read / update), inserting a device
// `client.sync().await` barrier at each phase boundary so a phase's time reflects real GPU+host
// cost rather than async-queued deferral, and skips the post-update overlay snapshot read (UI is
// suppressed while measuring).

static MEASURE: AtomicBool = AtomicBool::new(false);

/// Enable/disable per-update phase measurement in the browser trainers (see the module note above).
/// Must be called BEFORE training starts; it is a process-global flag read once per phase.
pub fn set_measuring(on: bool) {
    MEASURE.store(on, Ordering::Relaxed);
}

/// Whether per-update phase measurement is currently enabled.
#[must_use]
pub fn measuring() -> bool {
    MEASURE.load(Ordering::Relaxed)
}

/// A wall-clock lap timer, wasm-safe via `web_time` (`std::time::Instant` on native, a
/// `performance.now()` shim on wasm — plain `std::time::Instant::now()` panics in the browser).
pub(crate) struct Lap(web_time::Instant);

impl Lap {
    /// Start a lap now.
    pub(crate) fn now() -> Self {
        Self(web_time::Instant::now())
    }
    /// Milliseconds elapsed since [`Self::now`].
    #[must_use]
    pub(crate) fn ms(&self) -> f32 {
        self.0.elapsed().as_secs_f32() * 1000.0
    }
}

/// Per-lane completed-episode returns from a `[steps][N]` reward/`first` rollout: each `first==1`
/// closes the running episode, and a lane that never resets contributes its full-window sum (so a
/// solved policy reads ~`steps`, not an empty set). The tally under every GREEDY-EVAL metric, whose
/// rollout runs in a FRESH env and so does begin at an episode start. The on-policy TRAINING curves
/// use [`mean_episode_return_carry`] instead: their env persists, so the "never reset" fallback here
/// would silently cap every reported return at the window length.
#[must_use]
pub(super) fn episode_returns_from(
    rew: &[Vec<f32>],
    first: &[Vec<u32>],
    n: usize,
    steps: usize,
) -> Vec<f32> {
    let mut returns: Vec<f32> = Vec::new();
    for lane in 0..n {
        let (mut ep, mut any) = (0.0f32, false);
        for t in 0..steps {
            if first[t][lane] == 1 {
                returns.push(ep);
                ep = 0.0;
                any = true;
            }
            ep += rew[t][lane];
        }
        if !any {
            returns.push(ep);
        }
    }
    returns
}

/// Mean of a slice, or `0.0` when empty — the "no completed episode" guard shared by every eval.
#[must_use]
pub(super) fn mean_or_zero(values: &[f32]) -> f32 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f32>() / values.len() as f32
    }
}

/// Mean COMPLETED-episode return over ONE `[steps][N]` rollout window whose lanes may be mid-episode
/// at BOTH ends — the resident analogue of the CPU PPO trainer's per-rollout `mean_ret`.
/// `carry[lane]` is the return that lane already accumulated in EARLIER windows and is advanced in
/// place, so an episode spanning several rollouts is reported once, whole, by the window that closes
/// it (`first == 1`, the autoreset launch, which itself pays 0) instead of being truncated to the
/// window. A window in which NO lane closes an episode reports the mean in-progress return rather
/// than an empty mean — the CPU trainer's `completed.is_empty()` fallback — so a policy whose
/// episodes outlive the window reads its running length, not 0.
///
/// THE metric for every on-policy resident (PPO discrete/continuous, REINFORCE, `pixel`'s REINFORCE):
/// each builds ONE env before its iteration loop, so no window is guaranteed to begin at an
/// episode start and a per-window tally would report nothing above `rollout_steps`. The off-policy
/// residents report a greedy-eval curve instead and never come here.
pub(super) fn mean_episode_return_carry(
    rew: &[Vec<f32>],
    first: &[Vec<u32>],
    n: usize,
    steps: usize,
    carry: &mut [f32],
) -> f32 {
    let mut completed: Vec<f32> = Vec::new();
    for lane in 0..n {
        for t in 0..steps {
            if first[t][lane] == 1 {
                completed.push(carry[lane]);
                carry[lane] = 0.0;
            }
            carry[lane] += rew[t][lane];
        }
    }
    if completed.is_empty() {
        carry.iter().sum::<f32>() / n as f32
    } else {
        completed.iter().sum::<f32>() / completed.len() as f32
    }
}

/// Greedy rollout of `qnet` (argmax, no exploration) for `steps` in a fresh resident env;
/// returns each COMPLETED episode's return (≈ its length). A never-terminating lane contributes
/// its full window, so a solved policy reads ~`steps`.
///
/// Independent synchronous oracle used by equivalence tests for the generalized resident rollout.
#[cfg(test)]
#[must_use]
pub(super) fn greedy_episode_returns(
    qnet: &PolicyNet,
    n: usize,
    steps: usize,
    seed: u64,
) -> Vec<f32> {
    let mut env = WgpuResidentCartPole::new(n, seed);
    let env_device = env.device().clone();
    let client = bridge::wgpu_client(&env_device);
    let _ = env.reset();
    let mut rew: Vec<Vec<f32>> = Vec::with_capacity(steps);
    let mut first: Vec<Vec<u32>> = Vec::with_capacity(steps);
    for _ in 0..steps {
        let obs = bridge::cartpole_obs(&env, n, &env_device).expect(BRIDGE_INVARIANT);
        let action = qnet.forward(obs).argmax(1);
        let step =
            bridge::step_discrete(&mut env, bridge::int_handle(action)).expect(BRIDGE_INVARIANT);
        let reward = bridge::step_reward_handle(&step).expect(BRIDGE_INVARIANT);
        let first_h = bridge::step_first_handle(&step).expect(BRIDGE_INVARIANT);
        rew.push(f32::from_bytes(&client.read_one_unchecked(reward)).to_vec());
        first.push(u32::from_bytes(&client.read_one_unchecked(first_h)).to_vec());
    }
    episode_returns_from(&rew, &first, n, steps)
}

/// Greedy evaluation: the MEAN episode length over a greedy rollout — the unbounded "solved?"
/// metric (the training rollout is too short to show long episodes).
///
/// Synchronous oracle used by the SAC equivalence test for its generalized greedy evaluator.
#[cfg(test)]
#[must_use]
pub(super) fn eval_greedy(qnet: &PolicyNet, n: usize, steps: usize, seed: u64) -> f32 {
    mean_or_zero(&greedy_episode_returns(qnet, n, steps, seed))
}

/// Test oracle for a measured resident evaluation stream: the pooled event, then a
/// closed-episode count equal to the raw return count, then the lane-major record prefix the
/// managed path keeps, aligned (checked by the same splitter `evaluate_run` uses) with
/// `returns[..records.len()]`.
#[cfg(test)]
#[must_use]
pub(crate) fn resident_episode_records(
    events: &[crate::MetricEvent],
    returns: &[f32],
) -> Vec<EpisodeRecord> {
    use crate::toolkit::smoothness::{EPISODE_COUNT_EVENT, EPISODE_EVENT, EVENT};
    assert_eq!(events[0].name(), EVENT, "the pooled summary comes first");
    assert_eq!(
        events[1].name(),
        EPISODE_COUNT_EVENT,
        "the episode count follows the pooled summary"
    );
    assert_eq!(
        events[1].values()["count"],
        returns.len() as f64,
        "the tap closes exactly one episode per raw return"
    );
    let kept = returns.len().min(wedge_algo::MAX_RESIDENT_EVAL_EPISODES);
    assert_eq!(
        events.len(),
        2 + kept,
        "the retained records are the managed prefix"
    );
    assert!(
        events[2..]
            .iter()
            .all(|event| event.name() == EPISODE_EVENT),
        "every retained event after the count is an episode record"
    );
    let mut stream = vec![events[0].clone()];
    stream.extend_from_slice(&events[2..]);
    smoothness::split_evaluation_events(stream, kept)
        .expect("records are lane-major and one per kept return")
        .episodes
        .expect("an accounting tap emits records")
}

/// On resident CartPole each live step pays 1 and the discarded autoreset launch is not
/// recorded, so every episode's return equals its recorded decision count. Entry `i` of the
/// record prefix must therefore carry exactly `returns[i]` decisions: a per-episode identity
/// check against the lane-major return construction, not only a total.
#[cfg(test)]
pub(crate) fn assert_cartpole_episode_records(events: &[crate::MetricEvent], returns: &[f32]) {
    let records = resident_episode_records(events, returns);
    assert!(
        !records.is_empty(),
        "the measured rollout retains at least one episode record"
    );
    for (index, record) in records.iter().enumerate() {
        assert_eq!(
            record.values["decisions"],
            f64::from(returns[index]),
            "record {index} (lane {}, episode {}) is the episode of returns[{index}]",
            record.lane,
            record.episode
        );
    }
}

/// A rollout in which every lane contributes exactly one return (never reset, or reset
/// once with its trailing partial episode dropped) yields record `i` = `(lane i, episode 0)`
/// with `decisions` executed decisions.
#[cfg(test)]
pub(crate) fn assert_one_episode_per_lane(
    events: &[crate::MetricEvent],
    returns: &[f32],
    decisions: usize,
) {
    let records = resident_episode_records(events, returns);
    assert_eq!(
        records.len(),
        returns.len(),
        "one retained episode record is expected for each lane return"
    );
    for (index, record) in records.iter().enumerate() {
        assert_eq!(
            (record.lane as usize, record.episode),
            (index, 0),
            "lane-major identity"
        );
        assert_eq!(
            record.values["decisions"], decisions as f64,
            "record {index}: {:?}",
            record.values
        );
    }
}
