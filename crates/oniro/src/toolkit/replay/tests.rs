use super::{
    EpisodeData, EpisodicReplayEstimate, MAX_REPLAY_BYTES, Policy, REPLAY_ALLOCATION_QUANTUM_BYTES,
    REPLAY_VEC_CAPACITY_FACTOR, TransitionBatch, TransitionReplay, TransitionReplayRecord,
    ValidatedReplay,
};
use crate::OniroError;
use crate::toolkit::env::{DiscreteEnv, EnvStep};
use crate::toolkit::smoothness::ActionMeasurements;
use crate::toolkit::{backend, transitions};
use burn::tensor::{Device, Tensor};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::rc::Rc;

#[must_use]
fn max_vec_capacity<T>() -> usize {
    isize::MAX as usize / size_of::<T>()
}

#[must_use]
fn production_body(source: &str) -> &str {
    source
        .match_indices("#[cfg(test)]")
        .find_map(|(index, marker)| {
            let after_attribute = source[index + marker.len()..].trim_start();
            after_attribute
                .starts_with("mod ")
                .then_some(&source[..index])
        })
        .unwrap_or(source)
}

#[must_use]
fn replacement_is_bounded(source: &str, start: usize) -> bool {
    let window = &source[start..source.len().min(start + 600)];
    window.contains("collect_curriculum_capped") || window.contains("apply_replay_cap")
}

#[derive(Clone, Copy)]
struct FixedPolicy;

impl Policy for FixedPolicy {
    fn act(&self, _observation: &[f32], _rng: &mut StdRng) -> crate::Result<usize> {
        Ok(0)
    }
}

struct OneStepEnv;

impl DiscreteEnv for OneStepEnv {
    fn obs_dim(&self) -> usize {
        1
    }

    fn n_actions(&self) -> usize {
        1
    }

    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        Ok(vec![0.0])
    }

    fn step(&mut self, _action: usize) -> crate::Result<EnvStep> {
        Ok(EnvStep {
            observation: vec![0.0],
            reward: 1.0,
            terminated: true,
            truncated: false,
        })
    }
}

struct RowWidthEnv {
    reset_width: usize,
    rows: VecDeque<(usize, bool)>,
}
impl DiscreteEnv for RowWidthEnv {
    fn obs_dim(&self) -> usize {
        2
    }
    fn n_actions(&self) -> usize {
        1
    }
    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        Ok(vec![0.0; self.reset_width])
    }
    fn step(&mut self, _action: usize) -> crate::Result<EnvStep> {
        let (width, terminated) = self.rows.pop_front().expect("pop_front succeeds");
        Ok(EnvStep {
            observation: vec![0.0; width],
            reward: 1.0,
            terminated,
            truncated: false,
        })
    }
}
struct CountPolicy(Cell<usize>);
impl Policy for CountPolicy {
    fn act(&self, _observation: &[f32], _rng: &mut StdRng) -> crate::Result<usize> {
        self.0.set(self.0.get() + 1);
        Ok(0)
    }
}

struct LoggedEpisodeEnv {
    plans: Vec<(usize, bool, bool)>,
    episode: usize,
    reset_count: usize,
    step: usize,
    actions: Rc<RefCell<Vec<usize>>>,
}

impl DiscreteEnv for LoggedEpisodeEnv {
    fn obs_dim(&self) -> usize {
        1
    }
    fn n_actions(&self) -> usize {
        2
    }
    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        if self.reset_count > 0 {
            self.episode += 1;
        }
        self.reset_count += 1;
        self.step = 0;
        Ok(vec![0.0])
    }
    fn step(&mut self, action: usize) -> crate::Result<EnvStep> {
        self.actions.borrow_mut().push(action);
        let (length, terminated, truncated) = self.plans[self.episode];
        self.step += 1;
        let boundary = self.step == length;
        Ok(EnvStep {
            observation: vec![self.step as f32],
            reward: action as f32 + self.step as f32,
            terminated: boundary && terminated,
            truncated: boundary && truncated,
        })
    }
}

struct RngProbePolicy(Cell<usize>);
impl Policy for RngProbePolicy {
    fn act(&self, _observation: &[f32], rng: &mut StdRng) -> crate::Result<usize> {
        let _: u64 = rng.random();
        let action = self.0.get() % 2;
        self.0.set(self.0.get() + 1);
        Ok(action)
    }
}

struct FailSecondStepEnv(usize);
impl DiscreteEnv for FailSecondStepEnv {
    fn obs_dim(&self) -> usize {
        1
    }
    fn n_actions(&self) -> usize {
        1
    }
    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        self.0 = 0;
        Ok(vec![0.0])
    }
    fn step(&mut self, _action: usize) -> crate::Result<EnvStep> {
        self.0 += 1;
        if self.0 == 2 {
            return Err(OniroError::Component("synthetic step failure".into()));
        }
        Ok(EnvStep {
            observation: vec![self.0 as f32],
            reward: 1.0,
            terminated: false,
            truncated: false,
        })
    }
}

#[test]
fn episode_collection_validates_rows_before_policy_or_replay_use() {
    for (reset_width, rows, calls) in [
        (1, vec![(3, false), (2, true)], 0),
        (2, vec![(1, false), (3, true)], 1),
        (2, vec![(3, true)], 1),
    ] {
        let mut env = RowWidthEnv {
            reset_width,
            rows: rows.into(),
        };
        let policy = CountPolicy(Cell::new(0));
        let error = super::roll_episode(&policy, &mut env, &mut StdRng::seed_from_u64(7), 2)
            .expect_err("a wrong individual row cannot be hidden by the aggregate shape");
        assert!(error.to_string().contains("observation"), "{error}");
        assert_eq!(
            policy.0.get(),
            calls,
            "invalid rows must never reach the policy"
        );
    }
}

/// The budget must ADMIT everything that ships. This is the over-refusal guard, and it is
/// the half that actually constrains the constant — refusing a runaway is easy, not refusing a
/// real recipe is the requirement. The two configurations below are the largest shipped ones,
/// read from their own defaults, so if a future edit raises episode counts past the budget this
/// fails HERE rather than in a weekly solve.
#[test]
fn the_replay_budget_admits_every_shipped_recipe() {
    // `continuous_tdmpc2_solves_pendulum`: prefill 20 + rounds 30 * 2 per round, 200-step cap,
    // Pendulum obs_dim 3, continuous act_dim 1.
    let pendulum =
        super::replay_budget(80, 200, 3, 1).expect("the Pendulum solve must be admitted");
    assert_eq!(pendulum.episodes, 80);
    assert!(
        pendulum.bytes < 1 << 20,
        "the Pendulum solve should estimate well under a MiB, got {} bytes",
        pendulum.bytes
    );

    // `dreamer_learns_to_control_cartpole`: rounds 40 * 6 per round, CartPole 200-step cap,
    // obs_dim 4, and a DISCRETE action stored one-hot so action_width is n_actions = 2.
    let cartpole =
        super::replay_budget(240, 200, 4, 2).expect("the Dreamer solve must be admitted");
    assert!(
        cartpole.bytes < 4 << 20,
        "the Dreamer solve should conservatively estimate under 4 MiB, got {} bytes",
        cartpole.bytes
    );

    // Both clear the budget by orders of magnitude — the headroom is the point.
    assert!(cartpole.bytes * 1000 < MAX_REPLAY_BYTES);
}

#[test]
fn replay_budget_prices_capacity_headers_and_allocation_rounding() {
    let budget = super::replay_budget(1, 1, 1, 1).expect("one tiny episode is admissible");
    let header = size_of::<EpisodeData>() as u64 * REPLAY_VEC_CAPACITY_FACTOR;
    let rounded_header =
        header.div_ceil(REPLAY_ALLOCATION_QUANTUM_BYTES) * REPLAY_ALLOCATION_QUANTUM_BYTES;
    assert_eq!(
        budget.bytes,
        3 * REPLAY_ALLOCATION_QUANTUM_BYTES + rounded_header,
        "observations, actions, and rewards each own one rounded 2x-capacity allocation, plus the 2x outer header block"
    );
}

#[test]
fn validated_replay_scans_history_once_across_repeated_minibatches() {
    let episodes = vec![EpisodeData {
        observations: vec![0.0, 1.0, 2.0],
        actions: vec![1.0, 1.0, 1.0],
        rewards: vec![0.25, 0.5, 0.75],
        len: 3,
        terminated: true,
    }];
    let device = backend::cpu_device();
    let mut rng = StdRng::seed_from_u64(9);

    super::reset_full_replay_validation_count();
    let replay = ValidatedReplay::try_new(&episodes, 1, 1).expect("valid replay");
    assert_eq!(super::full_replay_validation_count(), 1);
    replay
        .try_sample_window_batch(2, 2, 1, &mut rng, &device)
        .expect("first sample");
    replay
        .try_sample_window_batch(2, 2, 1, &mut rng, &device)
        .expect("second sample");
    assert_eq!(
        super::full_replay_validation_count(),
        1,
        "sampling through an immutable validated view must not rescan retained episodes"
    );

    let second_view = ValidatedReplay::try_new(&episodes, 1, 1).expect("second validated view");
    second_view
        .try_sample_window_batch(1, 1, 1, &mut rng, &device)
        .expect("sample through the second validated view");
    assert_eq!(
        super::full_replay_validation_count(),
        2,
        "each validated view must scan its untrusted slice exactly once"
    );
}

/// A runaway native configuration is refused BEFORE allocation, and the refusal names
/// both the estimate and the limit so the operator can act on it.
#[test]
fn the_replay_budget_refuses_a_runaway_before_allocating() {
    // A pixel-scale observation (84x84) held for a million steps — the shape of the case this
    // budget exists for.
    let detail = super::replay_budget(5_000, 1_000, 84 * 84, 4)
        .expect_err("a multi-terabyte replay must be refused");
    assert!(
        detail.contains("above the") && detail.contains(&MAX_REPLAY_BYTES.to_string()),
        "the refusal must name the budget it broke, got: {detail}"
    );
    assert!(
        detail.contains("grows monotonically") && detail.contains("replay_capacity_episodes"),
        "the refusal must say WHY the footprint is fatal and NAME the cap that bounds it, \
         got: {detail}"
    );
}

/// In-progress lane buffers are priced exactly like replay episodes but carry no verdict:
/// training admits no lane budget, so the estimate publishes even a figure above the replay
/// budget, and only an overflow is an error.
#[test]
fn lane_buffers_are_priced_like_replay_without_a_verdict() {
    let replay = super::replay_budget(1, 1, 1, 1).expect("a one-step replay is admitted");
    let small = EpisodicReplayEstimate::with_lane_buffers(replay, 2, 200, 4, 2, "test")
        .expect("two cartpole lanes are priced");
    assert_eq!(
        small.lane_buffer_bytes,
        super::replay_budget(2, 200, 4, 2).expect("admitted").bytes
    );
    assert_eq!(small.replay, replay);

    let huge = EpisodicReplayEstimate::with_lane_buffers(replay, 5_000, 1_000, 84 * 84, 4, "test")
        .expect("lane buffers are priced, never refused");
    assert!(huge.lane_buffer_bytes > MAX_REPLAY_BYTES);
    assert_eq!(
        Ok(huge.lane_buffer_bytes),
        super::replay_estimate_bytes(5_000, 1_000, 84 * 84, 4)
    );

    let overflow =
        EpisodicReplayEstimate::with_lane_buffers(replay, usize::MAX, usize::MAX, 4, 2, "test")
            .expect_err("an overflowing lane estimate is refused, never wrapped");
    assert!(
        overflow
            .to_string()
            .contains("test: in-progress lane buffers"),
        "{overflow}"
    );
}

/// Overflow is refused, never wrapped. `usize::mul` WRAPS in release, so an unchecked
/// estimator would compute a small number for an enormous configuration and admit it — the
/// failure mode is silent admission, not a panic, which is why this is pinned.
#[test]
fn the_replay_budget_refuses_overflow_instead_of_wrapping() {
    let detail = super::replay_budget(usize::MAX, usize::MAX, usize::MAX, 1)
        .expect_err("an overflowing estimate must be refused, not wrapped");
    assert!(
        detail.contains("overflows"),
        "the refusal must name the overflow, got: {detail}"
    );
}

/// Cross-surface fixture: a structured [State{4}, Pixels{2,8,8}]
/// observation is stored, validated, and sampled through the EXISTING flat formats with
/// zero migration — `ObsLayout` is out-of-band and never changes a byte, so
/// `validate_replay` and `TransitionReplay` serve a mixed observation at
/// `layout.flat_dim()` exactly as they serve a flat `obs_dim`. (`ring_window` is
/// slot-index-only and needs nothing; the checkpoint schema stores no observation.)
#[test]
fn a_mixed_layout_flat_payload_needs_no_replay_format_change() {
    use crate::toolkit::obs_layout::{ObsComponent, ObsLayout};
    let layout = ObsLayout::try_new(vec![
        ObsComponent::State { dim: 4 },
        ObsComponent::Pixels {
            channels: 2,
            height: 8,
            width: 8,
        },
    ])
    .expect("valid mixed layout");
    let obs_dim = layout.flat_dim();
    assert_eq!(obs_dim, 132);

    // Episodic replay: the flat width IS the layout's flat_dim; validation is unchanged.
    let len = 3usize;
    let episode = EpisodeData {
        observations: vec![0.25; len * obs_dim],
        actions: vec![0.0; len],
        rewards: vec![0.0; len],
        len,
        terminated: true,
    };
    super::validate_replay(&[episode], obs_dim, 1).expect("mixed-width episode validates as-is");

    // Flat transition ring: same story, push/sample at the layout width round-trips.
    let mut transition_ring =
        TransitionReplay::try_new(4, obs_dim, 1).expect("ring at the mixed width");
    let row = vec![0.5f32; obs_dim];
    transition_ring
        .try_push(&row, &[0.0], 1.0, &row, false)
        .expect("push at the mixed width");
    let mut rng = StdRng::seed_from_u64(0);
    let batch = transition_ring
        .try_sample(1, &mut rng)
        .expect("sample at the mixed width");
    assert_eq!(batch.obs.len(), obs_dim);

    // And the component structure remains recoverable from the SAME bytes.
    let pixels = layout
        .slice(1, &batch.obs)
        .expect("pixel slice of the stored row");
    assert_eq!(pixels.len(), 128);
}

/// A minimal marked episode for the cap tests: `rewards[0]` carries the push index so retention
/// ORDER is observable, not just retention count.
#[must_use]
fn marked_episode(i: usize) -> EpisodeData {
    EpisodeData {
        observations: vec![i as f32],
        actions: vec![i as f32],
        rewards: vec![i as f32],
        len: 1,
        terminated: false,
    }
}

/// With `cap = None` (every family's default), replay retains every episode unchanged and in order.
/// This test catches a changed default before it changes expected outputs.
#[test]
fn no_cap_retains_every_episode_untouched() {
    let mut replay: Vec<EpisodeData> = (0..100).map(marked_episode).collect();
    super::apply_replay_cap(&mut replay, None);
    assert_eq!(replay.len(), 100, "None must never evict");
    for (i, episode) in replay.iter().enumerate() {
        assert_eq!(
            episode.rewards[0], i as f32,
            "None must preserve order and content"
        );
    }
}

/// Replay cap: `Some(cap)` evicts the OLDEST episodes first and never lets the buffer exceed
/// `cap` — FIFO over collection order, independent of episode content.
#[test]
fn the_cap_evicts_oldest_first_and_bounds_the_buffer() {
    let mut replay: Vec<EpisodeData> = Vec::new();
    for i in 0..10 {
        replay.push(marked_episode(i));
        super::apply_replay_cap(&mut replay, Some(3));
        assert!(replay.len() <= 3, "the buffer must never exceed the cap");
    }
    let retained: Vec<f32> = replay.iter().map(|e| e.rewards[0]).collect();
    assert_eq!(
        retained,
        vec![7.0, 8.0, 9.0],
        "the survivors must be the NEWEST episodes, in collection order"
    );

    // A wholesale replacement (restore-from-checkpoint shape): one call caps it in one drain.
    let mut restored: Vec<EpisodeData> = (0..8).map(marked_episode).collect();
    super::apply_replay_cap(&mut restored, Some(5));
    let retained: Vec<f32> = restored.iter().map(|e| e.rewards[0]).collect();
    assert_eq!(retained, vec![3.0, 4.0, 5.0, 6.0, 7.0]);
    assert!(
        restored.capacity() <= 5,
        "capping a wholesale bootstrap/restore must release excess outer-vector capacity; len={}, capacity={}",
        restored.len(),
        restored.capacity()
    );

    // At or under the cap, nothing moves.
    let mut exact: Vec<EpisodeData> = (0..5).map(marked_episode).collect();
    super::apply_replay_cap(&mut exact, Some(5));
    assert_eq!(exact.len(), 5);
}

#[test]
fn capped_curriculum_never_allocates_for_the_uncapped_episode_count() {
    let snapshots = [FixedPolicy; 12];
    let mut env = OneStepEnv;
    let mut rng = StdRng::seed_from_u64(9);
    let replay =
        super::collect_curriculum_capped(&snapshots, &mut env, &mut rng, 4, 1, Some(3), None)
            .expect("a bounded one-step curriculum must collect");
    assert_eq!(replay.len(), 3);
    assert!(
        replay.capacity() <= 3,
        "the 48-episode curriculum must not reserve beyond its retained cap: {}",
        replay.capacity()
    );
}

/// The Dreamer bootstrap curriculum is collection, so a managed run's progress counts every
/// transition it stepped, including the episodes the replay cap then evicts.
#[test]
fn capped_curriculum_counts_every_stepped_transition_toward_run_progress() {
    let snapshots = [FixedPolicy; 12];
    let mut env = OneStepEnv;
    let mut rng = StdRng::seed_from_u64(9);
    transitions::install();
    let result =
        super::collect_curriculum_capped(&snapshots, &mut env, &mut rng, 4, 1, Some(3), None);
    let counted = transitions::take_since_progress();
    transitions::clear();
    assert_eq!(result.expect("a bounded one-step curriculum").len(), 3);
    assert_eq!(counted, 48, "12 snapshots x 4 one-step episodes");
}

#[test]
fn capped_curriculum_measurement_counts_each_successful_action() {
    let snapshots = [FixedPolicy; 2];
    let mut env = OneStepEnv;
    let mut rng = StdRng::seed_from_u64(9);
    let mut measurements =
        ActionMeasurements::try_new(1, None).expect("single-lane measurement is valid");
    let _ = super::collect_curriculum_capped(
        &snapshots,
        &mut env,
        &mut rng,
        1,
        1,
        Some(1),
        Some(&mut measurements),
    )
    .expect("one-step curriculum succeeds");
    let event = measurements.finish(1).expect("measurement interval closes");
    assert_eq!(
        event.values()["decisions"],
        2.0,
        "both executed episodes count, including one evicted from replay"
    );
}

#[test]
fn capped_curriculum_flushes_the_borrowed_stage_tail() {
    let mut measurements =
        ActionMeasurements::try_new(1, None).expect("single-lane measurement is valid");
    measurements
        .record(0, &[0.0], false)
        .expect("record succeeds");
    let _ = super::collect_curriculum_capped::<FixedPolicy, _>(
        &[],
        &mut OneStepEnv,
        &mut StdRng::seed_from_u64(10),
        1,
        1,
        None,
        Some(&mut measurements),
    )
    .expect("empty stage is valid");
    measurements
        .record(0, &[1.0], true)
        .expect("record succeeds");
    let event = measurements.finish(1).expect("finish succeeds");
    let values = event.values();
    assert_eq!(values["windows"], 2.0);
    assert_eq!(values["decisions"], 2.0);
    assert_eq!(values["spectral_decisions"], 0.0);
}

#[test]
fn curriculum_tap_preserves_replay_actions_rng_and_reset_windows() {
    let plans = vec![
        (2, true, false),
        (4, false, true),
        (2, true, false),
        (4, false, true),
    ];
    let off_actions = Rc::new(RefCell::new(Vec::new()));
    let on_actions = Rc::new(RefCell::new(Vec::new()));
    let make_env = |actions| LoggedEpisodeEnv {
        plans: plans.clone(),
        episode: 0,
        reset_count: 0,
        step: 0,
        actions,
    };
    let snapshots_off = [RngProbePolicy(Cell::new(0)), RngProbePolicy(Cell::new(0))];
    let snapshots_on = [RngProbePolicy(Cell::new(0)), RngProbePolicy(Cell::new(0))];
    let mut env_off = make_env(off_actions.clone());
    let mut env_on = make_env(on_actions.clone());
    let mut rng_off = StdRng::seed_from_u64(0xd2ea_2026);
    let mut rng_on = StdRng::seed_from_u64(0xd2ea_2026);
    let replay_off = super::collect_curriculum_capped(
        &snapshots_off,
        &mut env_off,
        &mut rng_off,
        2,
        4,
        Some(3),
        None,
    )
    .expect("disabled curriculum succeeds");
    let mut measurements =
        ActionMeasurements::try_new(1, None).expect("single-lane measurement is valid");
    let replay_on = super::collect_curriculum_capped(
        &snapshots_on,
        &mut env_on,
        &mut rng_on,
        2,
        4,
        Some(3),
        Some(&mut measurements),
    )
    .expect("measured curriculum succeeds");
    assert_eq!(replay_on.len(), replay_off.len());
    for (measured, disabled) in replay_on.iter().zip(&replay_off) {
        assert_eq!(measured.observations, disabled.observations);
        assert_eq!(measured.actions, disabled.actions);
        assert_eq!(measured.rewards, disabled.rewards);
        assert_eq!(measured.len, disabled.len);
        assert_eq!(measured.terminated, disabled.terminated);
    }
    assert_eq!(*on_actions.borrow(), *off_actions.borrow());
    assert_eq!(
        *on_actions.borrow(),
        vec![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    );
    assert_eq!(
        rng_on.random::<u64>(),
        rng_off.random::<u64>(),
        "tap consumes no RNG"
    );

    let event = measurements.finish(4).expect("cold-start stage closes");
    let values = event.values();
    assert_eq!(values["windows"], 4.0);
    assert_eq!(
        values["decisions"], 12.0,
        "includes actions from the evicted episode"
    );
    assert_eq!(values["first_differences"], 8.0);
    assert_eq!(values["third_differences"], 2.0);
    assert!((values["spectral_sm"] - 7.0 / 36.0).abs() < 1e-12);
    assert_eq!(values["mean_abs_first_difference"], 1.0);
    assert_eq!(values["mean_abs_third_difference"], 4.0);
}

#[test]
fn curriculum_tap_includes_collector_cap_action_and_excludes_failed_or_invalid_rows() {
    let mut capped_env = LoggedEpisodeEnv {
        plans: vec![(5, false, false)],
        episode: 0,
        reset_count: 0,
        step: 0,
        actions: Rc::new(RefCell::new(Vec::new())),
    };
    let mut measurements =
        ActionMeasurements::try_new(1, None).expect("single-lane measurement is valid");
    let capped = super::collect_curriculum_capped(
        &[FixedPolicy],
        &mut capped_env,
        &mut StdRng::seed_from_u64(11),
        1,
        2,
        None,
        Some(&mut measurements),
    )
    .expect("collector cap closes the episode");
    assert_eq!(capped[0].len, 2);
    assert!(
        !capped[0].terminated,
        "a collector cap is not true termination"
    );
    let event = measurements
        .finish(2)
        .expect("cap flushes its partial window");
    assert_eq!(event.values()["decisions"], 2.0);

    let mut failed_measurements =
        ActionMeasurements::try_new(1, None).expect("ActionMeasurements::try_new succeeds");
    let error = super::collect_curriculum_capped(
        &[FixedPolicy],
        &mut FailSecondStepEnv(0),
        &mut StdRng::seed_from_u64(12),
        1,
        3,
        None,
        Some(&mut failed_measurements),
    )
    .expect_err("environment step error propagates");
    assert!(matches!(error, OniroError::Component(message) if message == "synthetic step failure"));
    assert_eq!(
        failed_measurements
            .finish(3)
            .expect("finish succeeds")
            .values()["decisions"],
        1.0,
        "the failed second step contributes no action"
    );

    let mut malformed_measurements =
        ActionMeasurements::try_new(1, None).expect("ActionMeasurements::try_new succeeds");
    let error = super::collect_curriculum_capped(
        &[FixedPolicy],
        &mut RowWidthEnv {
            reset_width: 2,
            rows: vec![(2, false), (3, true)].into(),
        },
        &mut StdRng::seed_from_u64(13),
        1,
        2,
        None,
        Some(&mut malformed_measurements),
    )
    .expect_err("malformed observation propagates");
    assert!(matches!(error, OniroError::Component(message) if message.contains("observation")));
    assert_eq!(
        malformed_measurements
            .finish(3)
            .expect("finish succeeds")
            .values()["decisions"],
        1.0,
        "the invalid row is rejected before its action is recorded"
    );
}

// Follow the original trainer/collection boundaries into every leaf extracted from
// their facades. Shared checkpoint/model and registry helpers retain their separate
// boundaries; the TD checkpoint reader delegates replay capping to its trainer callers.
const FAMILY_REPLAY_SOURCES: &[(&str, &str)] = &[
    ("tdmpc2.rs", include_str!("../../tdmpc2.rs")),
    (
        "tdmpc2/td_mpc2_config.rs",
        include_str!("../../tdmpc2/td_mpc2_config.rs"),
    ),
    ("tdmpc2/td_mpc2.rs", include_str!("../../tdmpc2/td_mpc2.rs")),
    ("tdmpc2/trainer.rs", include_str!("../../tdmpc2/trainer.rs")),
    (
        "tdmpc2/browser_memory.rs",
        include_str!("../../tdmpc2/browser_memory.rs"),
    ),
    (
        "tdmpc2/collection.rs",
        include_str!("../../tdmpc2/collection.rs"),
    ),
    (
        "tdmpc2_continuous.rs",
        include_str!("../../tdmpc2_continuous.rs"),
    ),
    (
        "tdmpc2_continuous/td_mpc2_continuous_config.rs",
        include_str!("../../tdmpc2_continuous/td_mpc2_continuous_config.rs"),
    ),
    (
        "tdmpc2_continuous/td_mpc2_continuous.rs",
        include_str!("../../tdmpc2_continuous/td_mpc2_continuous.rs"),
    ),
    (
        "tdmpc2_continuous/trainer.rs",
        include_str!("../../tdmpc2_continuous/trainer.rs"),
    ),
    (
        "tdmpc2_continuous/collection.rs",
        include_str!("../../tdmpc2_continuous/collection.rs"),
    ),
    (
        "world_model/agent.rs",
        include_str!("../../world_model/agent.rs"),
    ),
    (
        "world_model/agent/dreamer_config.rs",
        include_str!("../../world_model/agent/dreamer_config.rs"),
    ),
    (
        "world_model/agent/dreamer.rs",
        include_str!("../../world_model/agent/dreamer.rs"),
    ),
    (
        "world_model/agent/collection.rs",
        include_str!("../../world_model/agent/collection.rs"),
    ),
    (
        "world_model/continuous.rs",
        include_str!("../../world_model/continuous.rs"),
    ),
    (
        "world_model/continuous/dreamer_continuous.rs",
        include_str!("../../world_model/continuous/dreamer_continuous.rs"),
    ),
    (
        "world_model/continuous/behaviour.rs",
        include_str!("../../world_model/continuous/behaviour.rs"),
    ),
    (
        "world_model/continuous/entry.rs",
        include_str!("../../world_model/continuous/entry.rs"),
    ),
    (
        "world_model/continuous/continuous_step_face.rs",
        include_str!("../../world_model/continuous/continuous_step_face.rs"),
    ),
    (
        "world_model/continuous/collection.rs",
        include_str!("../../world_model/continuous/collection.rs"),
    ),
    (
        "world_model/entry.rs",
        include_str!("../../world_model/entry.rs"),
    ),
];

/// Replay cap insertion check: each family must use the capped insertion helper.
/// `push_replay_capped`, and every wholesale `replay = ...` replacement must either collect
/// through `collect_curriculum_capped` or immediately call `apply_replay_cap`. A future raw
/// push silently reintroduces transient growth beyond the configured window; this fails
/// instead. Source-scan, same idiom as `tdmpc2.rs`'s own source-pinning test; test modules are
/// excluded (tests may build fixtures directly).
#[test]
fn every_family_replay_mutation_applies_the_cap() {
    let mut total_bounded_sites = 0;
    for (name, source) in FAMILY_REPLAY_SOURCES {
        // Strip any cfg(test) module by its attribute rather than its local name (fixtures may
        // push directly), then collapse whitespace so rustfmt's line breaks cannot hide a
        // match. Standalone cfg(test) items are not module boundaries.
        let body = production_body(source);
        let flat: String = body.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(
            !flat.contains("replay.push("),
            "{name}: raw episodic replay insertion bypasses push_replay_capped"
        );

        total_bounded_sites += flat.match_indices("push_replay_capped(").count();
        let replacement_starts: Vec<usize> =
            flat.match_indices("replay = ").map(|(i, _)| i).collect();
        total_bounded_sites += replacement_starts.len();
        for start in replacement_starts {
            let window = &flat[start..flat.len().min(start + 600)];
            assert!(
                replacement_is_bounded(&flat, start),
                "{name}: a wholesale replay replacement is neither bounded while collecting \
                 nor followed by apply_replay_cap:\n  …{}…",
                &window[..window.len().min(160)]
            );
        }
    }
    // Vacuity guard: at landing this scan matched 13 bounded insertion sites plus three
    // wholesale replacements. Fewer matches means the PATTERN went stale (a rename or a move),
    // not that the sites disappeared — fix the needles, do not delete the test.
    assert!(
        total_bounded_sites >= 16,
        "the mutation scan matched only {total_bounded_sites} sites; the pattern has gone stale"
    );
}

#[test]
fn replay_mutation_scan_excludes_any_cfg_test_module_only() {
    let alternate =
        "push_replay_capped(x);\n#[cfg(test)]\nmod action_measurement_tests { replay = fixture; }";
    assert_eq!(production_body(alternate), "push_replay_capped(x);\n");

    let standalone = "#[cfg(test)]\nfn helper() {}\npush_replay_capped(x);\n#[cfg(test)]\nmod tests { replay = fixture; }";
    assert_eq!(
        production_body(standalone),
        "#[cfg(test)]\nfn helper() {}\npush_replay_capped(x);\n"
    );
}

#[test]
fn replay_mutation_scan_accepts_direct_capped_collection_assignment() {
    let source = "self.replay = match collect_curriculum_capped(...) { Ok(value) => value };";
    let assignment = source.rfind("replay = ").expect("rfind succeeds");
    assert!(replacement_is_bounded(source, assignment));
}

#[test]
fn replay_mutation_scan_rejects_a_capped_binding_outside_its_scope() {
    let source = "{ let prior = 0; let replay = collect_curriculum_capped(...); } self.replay = match replay { Ok(value) => value };";
    let assignment = source.rfind("replay = ").expect("rfind succeeds");
    assert!(
        !replacement_is_bounded(source, assignment),
        "a capped local from a closed scope cannot bound this replacement"
    );
}

/// A transition whose every column carries the same identifiable payload `i`, so a sampled row
/// can be traced back to exactly one push (and a column that slipped out of alignment shows up
/// as a mismatch rather than as plausible-looking noise).
fn push_marked(replay: &mut TransitionReplay, i: usize) {
    let x = i as f32;
    replay.push(&[x, x + 0.5], &[x], x, &[-x, -x - 0.5], i % 2 == 1);
}

/// Decompose a sampled row back into the payload it was pushed with, asserting every column
/// agrees. Returns that payload.
#[expect(
    clippy::cast_sign_loss,
    reason = "push_marked stores small nonnegative integer markers as f32, and marker_of decodes those fixture markers."
)]
#[must_use]
fn marker_of(batch: &TransitionBatch, row: usize) -> f32 {
    let x = batch.obs[row * 2];
    assert_eq!(
        batch.obs[row * 2 + 1],
        x + 0.5,
        "obs row {row} is not self-consistent"
    );
    assert_eq!(batch.act[row], x, "act row {row} is misaligned with obs");
    assert_eq!(batch.rew[row], x, "rew row {row} is misaligned with obs");
    assert_eq!(
        batch.next_obs[row * 2],
        -x,
        "next_obs row {row} is misaligned with obs"
    );
    assert_eq!(
        batch.next_obs[row * 2 + 1],
        -x - 0.5,
        "next_obs row {row} is not self-consistent"
    );
    let expect_done = if (x as usize) % 2 == 1 { 1.0 } else { 0.0 };
    assert_eq!(
        batch.done[row], expect_done,
        "done row {row} is misaligned with obs"
    );
    x
}

/// A new ring holds nothing, one push makes it non-empty, and `len` and `is_empty` agree.
#[test]
fn a_new_ring_is_empty_until_its_first_push() {
    let mut replay = TransitionReplay::new(4, 2, 1);
    assert!(
        replay.is_empty(),
        "a ring allocates its capacity but holds no transition before a push"
    );
    push_marked(&mut replay, 0);
    assert!(
        !replay.is_empty() && replay.len() == 1,
        "one push must leave exactly one transition"
    );
}

/// The ring keeps exactly the LAST `cap` transitions: `cap + 3` pushes must leave `filled`
/// saturated at `cap` and the three oldest payloads overwritten, with every column still
/// row-aligned across the wrap. Pins `pos = (pos + 1) % cap` writing BEFORE it advances and
/// `filled = (filled + 1).min(cap)`.
#[test]
#[expect(
    clippy::cast_sign_loss,
    reason = "marker_of returns the nonnegative integer marker encoded by each small fixture row."
)]
fn push_wraps_and_keeps_only_the_last_cap_transitions() {
    let cap = 4;
    let mut replay = TransitionReplay::new(cap, 2, 1);
    let mut rng = StdRng::seed_from_u64(11);
    for i in 0..cap + 3 {
        push_marked(&mut replay, i);
    }
    assert_eq!(
        replay.filled, cap,
        "filled must saturate at cap, not keep growing"
    );
    assert_eq!(
        replay.pos,
        (cap + 3) % cap,
        "the write head must wrap modulo cap"
    );

    // 3,4,5,6 survive; 0,1,2 were overwritten. Enough draws to hit all four slots.
    let batch = replay.sample(256, &mut rng);
    let mut seen = [false; 4];
    for row in 0..256 {
        let marker = marker_of(&batch, row) as usize;
        assert!(
            (3..cap + 3).contains(&marker),
            "sampled overwritten transition {marker}; only the last {cap} survive"
        );
        seen[marker - 3] = true;
    }
    assert!(
        seen.iter().all(|s| *s),
        "the wrapped ring must expose all {cap} live slots"
    );
}

/// Before the ring fills, the draw window is the WRITTEN prefix only — never a slot `new` merely
/// zero-filled. Two pushes into a capacity-16 ring must be the only two transitions sampling can
/// return, however many draws are taken.
#[test]
fn sample_before_the_ring_fills_only_returns_written_slots() {
    let mut replay = TransitionReplay::new(16, 2, 1);
    let mut rng = StdRng::seed_from_u64(5);
    push_marked(&mut replay, 1);
    push_marked(&mut replay, 2);
    assert_eq!(replay.filled, 2);

    let batch = replay.sample(128, &mut rng);
    for row in 0..128 {
        let marker = marker_of(&batch, row);
        assert!(
            marker == 1.0 || marker == 2.0,
            "sampled slot {marker} was never written (zero-initialised slots must be unreachable)"
        );
    }
}

/// An EMPTY buffer has nothing to sample: it must say so rather than hand back `batch` copies of
/// the zero-initialised slot 0, which a SAC critic would happily regress a fake
/// `Q(0,0) -> 0 + γ·Q(0,·)` bootstrap on.
#[test]
fn sample_on_an_empty_replay_is_rejected_without_panicking() {
    let replay = TransitionReplay::try_new(1024, 4, 1).expect("valid dimensions");
    let mut rng = StdRng::seed_from_u64(0);
    assert!(matches!(
        replay.try_sample(64, &mut rng),
        Err(OniroError::Replay(message)) if message.contains("empty")
    ));
}

#[test]
fn checked_transition_replay_rejects_invalid_shapes_and_non_finite_data() {
    TransitionReplay::try_new(0, 4, 1).expect_err("TransitionReplay::try_new is refused");
    TransitionReplay::try_new(4, 0, 1).expect_err("TransitionReplay::try_new is refused");
    TransitionReplay::try_new(usize::MAX, 2, 1).expect_err("TransitionReplay::try_new is refused");

    let mut replay = TransitionReplay::try_new(4, 2, 1).expect("valid replay");
    assert!(
        replay
            .try_push(&[0.0], &[0.0], 0.0, &[0.0, 0.0], false)
            .is_err()
    );
    assert!(
        replay
            .try_push(&[0.0, f32::NAN], &[0.0], 0.0, &[0.0, 0.0], false)
            .is_err()
    );
    replay
        .try_sample(0, &mut StdRng::seed_from_u64(0))
        .expect_err("try_sample is refused");
}

#[test]
fn review_cpu_transition_replay_rejects_byte_capacity_overflow_without_panicking() {
    let over_capacity = max_vec_capacity::<f32>() + 1;
    assert!(matches!(
        TransitionReplay::try_new(over_capacity, 1, 1),
        Err(OniroError::Replay(_))
    ));

    TransitionReplay::try_new(0, 1, 1).expect_err("TransitionReplay::try_new is refused");
    TransitionReplay::try_new(1, 1, 1).expect("TransitionReplay::try_new succeeds");
}

#[test]
fn review_cpu_transition_sample_rejects_byte_capacity_overflow_without_panicking() {
    let mut replay = TransitionReplay::try_new(1, 1, 1).expect("small replay fits");
    replay
        .try_push(&[0.0], &[0.0], 0.0, &[1.0], false)
        .expect("fixture transition is valid");
    let batch = max_vec_capacity::<f32>() + 1;
    let mut rng = StdRng::seed_from_u64(0);
    assert!(matches!(
        replay.try_sample(batch, &mut rng),
        Err(OniroError::Replay(_))
    ));

    replay
        .try_sample(0, &mut rng)
        .expect_err("try_sample is refused");
    assert_eq!(
        replay
            .try_sample(1, &mut rng)
            .expect("try_sample succeeds")
            .obs,
        vec![0.0]
    );
}

#[test]
fn review_cpu_validated_window_batch_rejects_byte_capacity_overflow_without_panicking() {
    let episodes = [EpisodeData {
        observations: vec![0.0],
        actions: vec![1.0],
        rewards: vec![1.0],
        len: 1,
        terminated: true,
    }];
    let replay = ValidatedReplay::try_new(&episodes, 1, 1).expect("fixture replay is valid");
    let device = backend::cpu_device();
    let batch = max_vec_capacity::<f32>() + 1;
    let mut rng = StdRng::seed_from_u64(0);
    assert!(matches!(
        replay.try_sample_window_batch(batch, 1, 1, &mut rng, &device),
        Err(OniroError::Replay(_))
    ));

    replay
        .try_sample_window_batch(0, 1, 1, &mut rng, &device)
        .expect_err("try_sample_window_batch is refused");
    let batch = replay
        .try_sample_window_batch(1, 1, 1, &mut rng, &device)
        .expect("one valid window fits");
    assert_eq!(batch.obs.dims(), [1, 1, 1]);
}

/// One episode, `min_valid == len == window`, so the offset draw is forced to 0 and the whole
/// window is real — everything below is then a deterministic fixture.
#[must_use]
fn one_episode_window(
    episode: EpisodeData,
    window: usize,
    device: &Device,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let len = episode.len;
    let episodes = [episode];
    let replay = ValidatedReplay::try_new(&episodes, 2, 2)
        .expect("the deterministic fixture has valid replay structure");
    let mut rng = StdRng::seed_from_u64(3);
    let window_batch = replay
        .try_sample_window_batch(1, window, len, &mut rng, device)
        .expect("the deterministic fixture is a validated replay window");
    let host = |t: Tensor<3>| {
        t.into_data()
            .try_to_vec::<f32>()
            .expect("try_to_vec succeeds")
    };
    (
        host(window_batch.obs),
        host(window_batch.act),
        host(window_batch.rew),
        [
            host(window_batch.cont),
            window_batch
                .mask
                .into_data()
                .try_to_vec::<f32>()
                .expect("try_to_vec succeeds"),
        ]
        .concat(),
    )
}

/// `continue` is 0 ONLY at a real terminal step. A truncated episode (step cap / eval cut) ends
/// with `continue = 1` so the critic still bootstraps across the cut — mixing the two up teaches
/// the world model that a perfectly healthy state has no future. Also pins the row alignment of
/// obs / one-hot action / reward against the source episode.
#[test]
fn window_batch_marks_only_a_real_terminal_as_the_episode_end() {
    let device = backend::cpu_device();
    // obs_dim 2, n_actions 2, 3 steps: actions 0,1,0; rewards 1,2,3.
    let fixture = |terminated: bool| EpisodeData {
        observations: vec![0.0, 0.1, 1.0, 1.1, 2.0, 2.1],
        actions: vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0],
        rewards: vec![1.0, 2.0, 3.0],
        len: 3,
        terminated,
    };

    let (obs, act, rew, cont_mask) = one_episode_window(fixture(true), 3, &device);
    assert_eq!(
        obs,
        vec![0.0, 0.1, 1.0, 1.1, 2.0, 2.1],
        "obs rows must copy in order"
    );
    assert_eq!(
        act,
        vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0],
        "one-hot actions must stay row-aligned"
    );
    assert_eq!(rew, vec![1.0, 2.0, 3.0], "rewards must stay row-aligned");
    assert_eq!(
        cont_mask,
        vec![1.0, 1.0, 0.0, /* mask */ 1.0, 1.0, 1.0],
        "a REAL terminal ends the episode: continue = 0 at the last step only"
    );

    let (_, _, _, cont_mask) = one_episode_window(fixture(false), 3, &device);
    assert_eq!(
        cont_mask,
        vec![1.0, 1.0, 1.0, /* mask */ 1.0, 1.0, 1.0],
        "a TRUNCATED episode keeps continue = 1 at its last step (the bootstrap survives the cut)"
    );
}

/// A window longer than the episode is zero-PADDED, and the mask — not the padded values — is
/// what marks the tail as unreal.
#[test]
fn window_batch_pads_a_short_episode_behind_a_zero_mask() {
    let device = backend::cpu_device();
    let episode = EpisodeData {
        observations: vec![0.0, 0.1, 1.0, 1.1],
        actions: vec![1.0, 0.0, 0.0, 1.0],
        rewards: vec![1.0, 2.0],
        len: 2,
        terminated: true,
    };
    let (obs, _, rew, cont_mask) = one_episode_window(episode, 4, &device);
    assert_eq!(
        obs,
        vec![0.0, 0.1, 1.0, 1.1, 0.0, 0.0, 0.0, 0.0],
        "padded obs rows are zero"
    );
    assert_eq!(rew, vec![1.0, 2.0, 0.0, 0.0]);
    assert_eq!(
        cont_mask,
        vec![1.0, 0.0, 0.0, 0.0, /* mask */ 1.0, 1.0, 0.0, 0.0],
        "only the 2 real steps are masked in; the terminal is the episode's own last step"
    );
}

/// `stack_eval` takes the TAIL window (`start = len - length`), i.e. the approach to the fall —
/// taking the head instead would score the eval on the easy, far-from-terminal part.
#[test]
fn stack_eval_takes_the_window_ending_at_the_fall() {
    let device = backend::cpu_device();
    let episode = EpisodeData {
        // 4 steps of a 1-wide obs / 1-wide action, each carrying its own step index.
        observations: vec![0.0, 1.0, 2.0, 3.0],
        actions: vec![0.0, 1.0, 2.0, 3.0],
        rewards: vec![1.0; 4],
        len: 4,
        terminated: true,
    };
    let super::EvaluationBatch {
        observations: obs,
        actions: act,
    } = super::stack_eval(&[episode], 2, 1, 1, &device);
    assert_eq!(
        obs.into_data()
            .try_to_vec::<f32>()
            .expect("try_to_vec succeeds"),
        vec![2.0, 3.0]
    );
    assert_eq!(
        act.into_data()
            .try_to_vec::<f32>()
            .expect("try_to_vec succeeds"),
        vec![2.0, 3.0]
    );
}

#[must_use]
fn round_trip(replay: &TransitionReplay, collected: u64) -> TransitionReplayRecord {
    let bytes = serde_json::to_vec(&replay.snapshot(collected)).expect("to_vec succeeds");
    serde_json::from_slice(&bytes).expect("from_slice succeeds")
}

type Columns = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

#[must_use]
fn columns(replay: &TransitionReplay) -> Columns {
    (
        replay.obs.clone(),
        replay.act.clone(),
        replay.rew.clone(),
        replay.next_obs.clone(),
        replay.done.clone(),
    )
}

/// At the saved capacity a restored ring is the saved ring, partly filled or wrapped, so
/// seeded sampling continues identically; the step count travels with it.
#[test]
fn a_transition_replay_snapshot_restores_the_ring_exactly() {
    let cap = 4;
    for pushes in [3, cap + 2] {
        let mut saved = TransitionReplay::new(cap, 2, 1);
        for i in 0..pushes {
            push_marked(&mut saved, i);
        }
        let record = round_trip(&saved, 41);
        assert_eq!(record.collected_steps, 41);
        let mut restored = TransitionReplay::new(cap, 2, 1);
        restored.restore(&record).expect("restore succeeds");
        assert_eq!(columns(&restored), columns(&saved), "{pushes} pushes");
        assert_eq!((restored.pos, restored.filled), (saved.pos, saved.filled));
        let mut a = StdRng::seed_from_u64(5);
        let mut b = StdRng::seed_from_u64(5);
        let (x, y) = (saved.sample(32, &mut a), restored.sample(32, &mut b));
        assert_eq!((x.obs, x.rew), (y.obs, y.rew));
    }
}

/// A resumed run may change `replay_cap`; the restore keeps the newest transitions.
#[test]
#[expect(
    clippy::cast_sign_loss,
    reason = "marker_of returns the nonnegative integer marker encoded by each small fixture row."
)]
fn a_transition_replay_snapshot_restores_into_another_capacity_newest_first() {
    let mut saved = TransitionReplay::new(4, 2, 1);
    for i in 0..6 {
        push_marked(&mut saved, i);
    }
    let record = round_trip(&saved, 6);
    let mut smaller = TransitionReplay::new(2, 2, 1);
    smaller.restore(&record).expect("restore succeeds");
    assert_eq!(smaller.filled, 2);
    let mut rng = StdRng::seed_from_u64(1);
    let batch = smaller.sample(64, &mut rng);
    for row in 0..64 {
        assert!((4..6).contains(&(marker_of(&batch, row) as usize)));
    }
    let mut larger = TransitionReplay::new(8, 2, 1);
    larger.restore(&record).expect("restore succeeds");
    assert_eq!((larger.filled, larger.pos), (4, 4));
}

/// A snapshot from another observation width, or one whose columns disagree with its
/// fill, is refused rather than misread; so is restoring into a ring that already holds data.
#[test]
fn a_mismatched_transition_replay_snapshot_is_refused() {
    let mut saved = TransitionReplay::new(4, 2, 1);
    push_marked(&mut saved, 0);
    let record = round_trip(&saved, 1);
    let mut wider = TransitionReplay::new(4, 3, 1);
    assert!(matches!(
        wider.restore(&record),
        Err(OniroError::ArtifactCompatibility(message)) if message.contains("observations")
    ));
    let mut broken = round_trip(&saved, 1);
    broken.rew.push(0.0);
    assert!(matches!(
        TransitionReplay::new(4, 2, 1).restore(&broken),
        Err(OniroError::ArtifactCompatibility(message)) if message.contains("inconsistent")
    ));
    let mut future = round_trip(&saved, 1);
    future.schema_version = 2;
    assert!(TransitionReplay::new(4, 2, 1).restore(&future).is_err());
    assert!(matches!(
        saved.restore(&record),
        Err(OniroError::Replay(message)) if message.contains("empty ring")
    ));
}

/// Multi-dim-action counterpart to [`push_marked`] with `act_dim = 2` so stride bugs surface.
fn push_marked_2d(replay: &mut TransitionReplay, i: usize) {
    let x = i as f32;
    replay.push(
        &[x, x + 0.5],
        &[x, -x - 0.25],
        x,
        &[-x, -x - 0.5],
        i % 2 == 1,
    );
}

/// Multi-dim action snapshots restore identically across ring wrap and capacity changes.
#[test]
fn a_multi_dim_transition_replay_snapshot_restores_across_wrap_and_capacity() {
    let cap = 4;
    let mut saved = TransitionReplay::new(cap, 2, 2);
    for i in 0..cap + 2 {
        push_marked_2d(&mut saved, i);
    }
    assert!(saved.pos > 0, "6 pushes into cap 4 must wrap write cursor");

    let record = round_trip(&saved, 42);
    let mut restored = TransitionReplay::new(4, 2, 2);
    restored.restore(&record).expect("restore succeeds");
    assert_eq!(
        columns(&restored),
        columns(&saved),
        "restored columns must match saved"
    );
    assert_eq!(
        (restored.pos, restored.filled),
        (saved.pos, saved.filled),
        "restored cursor and fill must match saved"
    );
    let mut a = StdRng::seed_from_u64(7);
    let mut b = StdRng::seed_from_u64(7);
    let (x, y) = (saved.sample(16, &mut a), restored.sample(16, &mut b));
    assert_eq!(
        x.act, y.act,
        "seeded sampling on restored ring must match saved action vectors"
    );

    let assert_aligned_rows = |batch: &TransitionBatch, allowed: &[f32]| {
        for r in 0..32 {
            let a0 = batch.act[r * 2];
            assert!(
                allowed.contains(&a0),
                "sampled marker {a0} outside expected set {allowed:?}"
            );
            assert_eq!(
                batch.act[r * 2 + 1],
                -a0 - 0.25,
                "second action dim must stay aligned with first at row {r}"
            );
            assert_eq!(
                batch.obs[r * 2],
                a0,
                "obs must stay aligned with act at row {r}"
            );
        }
    };

    let mut smaller = TransitionReplay::new(2, 2, 2);
    smaller
        .restore(&record)
        .expect("restore into smaller capacity succeeds");
    assert_eq!(smaller.filled, 2, "smaller ring must retain 2 newest rows");
    let mut rng = StdRng::seed_from_u64(11);
    let small_batch = smaller.sample(32, &mut rng);
    assert_aligned_rows(&small_batch, &[4.0, 5.0]);

    let mut larger = TransitionReplay::new(8, 2, 2);
    larger
        .restore(&record)
        .expect("restore into larger capacity succeeds");
    assert_eq!(
        (larger.filled, larger.pos),
        (4, 4),
        "larger ring must hold all 4 saved rows with pos at 4"
    );
    let large_batch = larger.sample(32, &mut rng);
    assert_aligned_rows(&large_batch, &[2.0, 3.0, 4.0, 5.0]);
}
