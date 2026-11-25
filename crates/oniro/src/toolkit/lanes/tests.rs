use super::{Lanes, NORM_STATE_VERSION, NormLayers, NormState};
use crate::algo_env::DiscreteGymEnvs;
use crate::run_metadata::WriteDirectory;
use crate::space::{ActionSpace, Discrete};
use crate::toolkit::env::{DiscreteEnv, EnvStep};
use gymnasium::envs::{CartPoleConfig, CartPoleEnv};
use gymnasium::{NormalizeObservationState, VectorNormalizeRewardState};

/// A stub seam env with a configurable observation width, so a lane set can be built with
/// deliberately mismatched shapes.
struct StubEnv {
    obs_dim: usize,
}

impl DiscreteEnv for StubEnv {
    fn obs_dim(&self) -> usize {
        self.obs_dim
    }
    fn n_actions(&self) -> usize {
        2
    }
    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        Ok(vec![0.0; self.obs_dim])
    }
    fn step(&mut self, _action: usize) -> crate::Result<EnvStep> {
        Ok(EnvStep {
            observation: vec![0.0; self.obs_dim],
            reward: 1.0,
            terminated: false,
            truncated: false,
        })
    }
}

#[must_use]
fn cartpole_envs(count: usize) -> Vec<CartPoleEnv> {
    use gymnasium::Env;
    (0..count)
        .map(|seed| {
            CartPoleEnv::new(CartPoleConfig::default().with_seed(seed as u64))
                .expect("CartPoleEnv::new succeeds")
        })
        .collect()
}

/// Every reward-normalizing stack reports the bare stack's rewards as its raw rewards, sweep
/// for sweep, while its rows carry the rescaled ones; stacks without a reward layer report none.
#[test]
fn raw_rewards_are_the_unnormalized_rewards_under_a_reward_layer() {
    let layers = |obs, reward| NormLayers {
        obs,
        reward,
        epsilon: 1e-8,
        reward_gamma: 0.99,
    };
    let mut bare = Lanes::gym_discrete(DiscreteGymEnvs::CartPole(cartpole_envs(2)), None)
        .expect("Lanes::gym_discrete succeeds");
    let mut stacks = [
        Lanes::gym_discrete(
            DiscreteGymEnvs::CartPole(cartpole_envs(2)),
            Some(layers(false, true)),
        )
        .expect("Lanes::gym_discrete succeeds"),
        Lanes::gym_discrete(
            DiscreteGymEnvs::CartPole(cartpole_envs(2)),
            Some(layers(true, true)),
        )
        .expect("Lanes::gym_discrete succeeds"),
    ];
    let mut obs_only = Lanes::gym_discrete(
        DiscreteGymEnvs::CartPole(cartpole_envs(2)),
        Some(layers(true, false)),
    )
    .expect("Lanes::gym_discrete succeeds");
    bare.reset_all().expect("reset_all succeeds");
    obs_only.reset_all().expect("reset_all succeeds");
    for stack in &mut stacks {
        stack.reset_all().expect("reset_all succeeds");
    }
    let mut rescaled = false;
    for sweep in 0..30 {
        let actions = [sweep % 2, 1];
        let raw: Vec<f32> = bare
            .step_all(&actions)
            .expect("step_all succeeds")
            .iter()
            .map(|row| row.reward)
            .collect();
        assert!(bare.raw_rewards().is_none());
        obs_only.step_all(&actions).expect("step_all succeeds");
        assert!(obs_only.raw_rewards().is_none());
        for stack in &mut stacks {
            let rows = stack.step_all(&actions).expect("step_all succeeds");
            assert_eq!(
                stack.raw_rewards().expect("raw_rewards succeeds"),
                raw.as_slice(),
                "sweep {sweep}"
            );
            rescaled |= rows.iter().zip(&raw).any(|(row, raw)| row.reward != *raw);
        }
    }
    assert!(rescaled, "the reward layer must actually rescale some rows");
}

/// `Lanes` carries a boxed backend and is deliberately not `Debug`, so `expect_err` is
/// unavailable; this keeps the failure message just as loud.
#[must_use]
fn expect_error<S: ActionSpace>(result: crate::Result<Lanes<S>>, why: &str) -> crate::OniroError {
    match result {
        Ok(_) => panic!("{why}"),
        Err(error) => error,
    }
}

#[must_use]
fn layers(obs: bool, reward: bool) -> NormLayers {
    NormLayers {
        obs,
        reward,
        epsilon: 1e-8,
        reward_gamma: 0.99,
    }
}

#[test]
fn normalization_state_rejects_non_finite_or_impossible_moments() {
    let invalid_obs = NormState {
        version: NORM_STATE_VERSION,
        obs: Some(NormalizeObservationState {
            mean: vec![f64::NAN],
            m2: vec![0.0],
            count: 1,
        }),
        reward: None,
    };
    assert!(invalid_obs.validate().is_err());

    let negative_variance = NormState {
        version: NORM_STATE_VERSION,
        obs: Some(NormalizeObservationState {
            mean: vec![0.0],
            m2: vec![-1.0],
            count: 1,
        }),
        reward: None,
    };
    assert!(negative_variance.validate().is_err());

    let invalid_reward = NormState {
        version: NORM_STATE_VERSION,
        obs: None,
        reward: Some(VectorNormalizeRewardState {
            discounted_returns: vec![f64::INFINITY],
            mean: 0.0,
            m2: 0.0,
            count: 1,
        }),
    };
    assert!(invalid_reward.validate().is_err());
}

#[test]
fn normalization_state_rejects_non_zero_moments_and_returns_when_count_is_zero() {
    let observation_mean = NormState {
        version: NORM_STATE_VERSION,
        obs: Some(NormalizeObservationState {
            mean: vec![1.0],
            m2: vec![0.0],
            count: 0,
        }),
        reward: None,
    };
    assert!(
        matches!(
            observation_mean.validate(),
            Err(crate::OniroError::InvalidConfig(_))
        ),
        "a zero-count observation state cannot carry a non-zero mean"
    );

    let observation_m2 = NormState {
        version: NORM_STATE_VERSION,
        obs: Some(NormalizeObservationState {
            mean: vec![0.0],
            m2: vec![1.0],
            count: 0,
        }),
        reward: None,
    };
    assert!(
        matches!(
            observation_m2.validate(),
            Err(crate::OniroError::InvalidConfig(_))
        ),
        "a zero-count observation state cannot carry a non-zero m2"
    );

    let reward_mean = NormState {
        version: NORM_STATE_VERSION,
        obs: None,
        reward: Some(VectorNormalizeRewardState {
            discounted_returns: vec![0.0, 0.0],
            mean: 1.0,
            m2: 0.0,
            count: 0,
        }),
    };
    assert!(
        matches!(
            reward_mean.validate(),
            Err(crate::OniroError::InvalidConfig(_))
        ),
        "a zero-count reward state cannot carry a non-zero mean"
    );

    let reward_m2 = NormState {
        version: NORM_STATE_VERSION,
        obs: None,
        reward: Some(VectorNormalizeRewardState {
            discounted_returns: vec![0.0, 0.0],
            mean: 0.0,
            m2: 1.0,
            count: 0,
        }),
    };
    assert!(
        matches!(
            reward_m2.validate(),
            Err(crate::OniroError::InvalidConfig(_))
        ),
        "a zero-count reward state cannot carry a non-zero m2"
    );

    let reward_return = NormState {
        version: NORM_STATE_VERSION,
        obs: None,
        reward: Some(VectorNormalizeRewardState {
            discounted_returns: vec![1.0, 0.0],
            mean: 0.0,
            m2: 0.0,
            count: 0,
        }),
    };
    assert!(
        matches!(
            reward_return.validate(),
            Err(crate::OniroError::InvalidConfig(_))
        ),
        "a zero-count reward state cannot carry a non-zero discounted return"
    );
}

#[test]
fn failed_both_layer_installation_leaves_both_live_states_unchanged() {
    let mut lanes = Lanes::gym_discrete(
        DiscreteGymEnvs::CartPole(cartpole_envs(2)),
        Some(layers(true, true)),
    )
    .expect("Lanes::gym_discrete succeeds");
    let obs_dim = lanes.obs_dim();
    lanes
        .set_norm_state(NormState {
            version: NORM_STATE_VERSION,
            obs: Some(NormalizeObservationState {
                mean: vec![0.5; obs_dim],
                m2: vec![1.0; obs_dim],
                count: 2,
            }),
            reward: Some(VectorNormalizeRewardState {
                discounted_returns: vec![0.25, -0.5],
                mean: 0.5,
                m2: 1.0,
                count: 2,
            }),
        })
        .expect("set_norm_state succeeds");
    let before = lanes.norm_state().expect("both layers are live");

    super::inject_both_observation_install_failure();
    let error = lanes.set_norm_state(NormState {
        version: NORM_STATE_VERSION,
        obs: Some(NormalizeObservationState {
            mean: vec![0.75; obs_dim],
            m2: vec![1.0; obs_dim],
            count: 3,
        }),
        reward: Some(VectorNormalizeRewardState {
            discounted_returns: vec![1.25, -0.75],
            mean: 1.5,
            m2: 2.0,
            count: 3,
        }),
    });
    assert!(
        error.is_err(),
        "the injected second-layer failure must be refused"
    );
    assert_eq!(
        lanes.norm_state().expect("both layers are live"),
        before,
        "a failed Both-layer install must not partially mutate either live state"
    );
}

#[test]
fn native_lanes_reject_mismatched_observation_shapes() {
    let error = expect_error(
        Lanes::<Discrete>::native(vec![StubEnv { obs_dim: 4 }, StubEnv { obs_dim: 3 }], None),
        "a lane set with disagreeing observation widths is unusable",
    );
    assert!(
        matches!(error, crate::OniroError::InvalidConfig(ref message) if message.contains("lane 1")),
        "the error names the offending lane: {error}"
    );
}

#[test]
fn empty_lane_sets_are_rejected() {
    Lanes::<Discrete>::native(Vec::<StubEnv>::new(), None).expect_err("native is refused");
}

#[test]
fn native_lanes_reject_normalization() {
    let error = expect_error(
        Lanes::<Discrete>::native(vec![StubEnv { obs_dim: 4 }], Some(layers(true, false))),
        "the native backend cannot normalize",
    );
    assert!(
        matches!(error, crate::OniroError::InvalidConfig(_)),
        "normalization on a native lane set is a config error, not a silent drop: {error}"
    );
    // All layers off is not a request to normalize, so it stays constructible.
    Lanes::<Discrete>::native(vec![StubEnv { obs_dim: 4 }], Some(layers(false, false)))
        .expect("native succeeds");
}

/// The reason the cap truncation is routed through the substrate rather than applied behind
/// its back: a masked reset reaches `wrap_reset_return`, which zeroes exactly those
/// lanes' discounted-return accumulators.
#[test]
fn masked_reset_zeroes_the_reward_normalizer_accumulator() {
    let mut lanes = Lanes::gym_discrete(
        DiscreteGymEnvs::CartPole(cartpole_envs(2)),
        Some(layers(false, true)),
    )
    .expect("Lanes::gym_discrete succeeds");
    lanes.reset_all().expect("reset_all succeeds");
    for _ in 0..5 {
        lanes.step_all(&[0, 1]).expect("step_all succeeds");
    }
    let before = lanes
        .norm_state()
        .expect("a reward-normalizing lane set has state")
        .reward
        .expect("the reward layer is on");
    assert!(
        before.discounted_returns.iter().all(|value| *value != 0.0),
        "both lanes are mid-episode with a non-zero discounted return: {:?}",
        before.discounted_returns
    );

    lanes
        .reset_masked(&[true, false])
        .expect("reset_masked succeeds");

    let after = lanes
        .norm_state()
        .expect("norm_state succeeds")
        .reward
        .expect("reward is present");
    assert_eq!(
        after.discounted_returns[0], 0.0,
        "the masked lane's accumulator was zeroed by the reset"
    );
    assert_eq!(
        after.discounted_returns[1], before.discounted_returns[1],
        "the unmasked lane stays mid-episode"
    );
    assert_eq!(
        after.count, before.count,
        "a reset does not fold anything into the shared statistics"
    );
}

#[test]
fn norm_state_round_trips_through_both_layers() {
    let mut lanes = Lanes::gym_discrete(
        DiscreteGymEnvs::CartPole(cartpole_envs(2)),
        Some(layers(true, true)),
    )
    .expect("Lanes::gym_discrete succeeds");
    lanes.reset_all().expect("reset_all succeeds");
    for _ in 0..5 {
        lanes.step_all(&[0, 1]).expect("step_all succeeds");
    }
    let state = lanes.norm_state().expect("both layers are on");
    assert!(state.obs.is_some() && state.reward.is_some());

    let mut restored = Lanes::gym_discrete(
        DiscreteGymEnvs::CartPole(cartpole_envs(2)),
        Some(layers(true, true)),
    )
    .expect("Lanes::gym_discrete succeeds");
    restored
        .set_norm_state(state.clone())
        .expect("set_norm_state succeeds");
    assert_eq!(restored.norm_state().expect("norm_state succeeds"), state);
}

#[test]
fn norm_state_that_disagrees_with_the_layers_is_refused() {
    let mut lanes = Lanes::gym_discrete(
        DiscreteGymEnvs::CartPole(cartpole_envs(1)),
        Some(layers(true, false)),
    )
    .expect("Lanes::gym_discrete succeeds");
    let mut bare = Lanes::gym_discrete(DiscreteGymEnvs::CartPole(cartpole_envs(1)), None)
        .expect("Lanes::gym_discrete succeeds");
    assert!(bare.norm_state().is_none(), "no layers, no state");

    let state = lanes.norm_state().expect("norm_state succeeds");
    assert!(
        bare.set_norm_state(state.clone()).is_err(),
        "installing observation statistics into a bare lane set is refused"
    );
    assert!(
        bare.set_norm_state(NormState {
            version: NORM_STATE_VERSION,
            obs: None,
            reward: None,
        })
        .is_err(),
        "a bare (Stack::Plain) lane set carries no normalization layers, so even an \
         all-None snapshot is refused rather than silently accepted — symmetric with the \
         native backend, which always errors"
    );
    assert!(
        lanes
            .set_norm_state(NormState {
                version: NORM_STATE_VERSION,
                obs: None,
                reward: None,
            })
            .is_err(),
        "an empty snapshot for a normalizing run is refused, not defaulted"
    );
    assert!(
        lanes
            .set_norm_state(NormState {
                version: 2,
                ..state
            })
            .is_err(),
        "an unknown state version is refused"
    );
}

/// Resume ordering is construct → `set_norm_state` → `reset_all`, so a wrong-width snapshot
/// must be refused right here, at load time: on this FRESH lane set gymnasium's own
/// `set_state` width guards are vacuous (the reward guard only fires once
/// `discounted_returns` is already non-empty; the observation guard only fires once `mean` is
/// already established), so without `GymLanes::set_norm_state`'s own width check a wrong-width
/// blob would be accepted here and only surface once collection is already under way.
#[test]
fn set_norm_state_refuses_wrong_width_snapshots_on_a_fresh_lane_set() {
    let mut reward_lanes = Lanes::gym_discrete(
        DiscreteGymEnvs::CartPole(cartpole_envs(2)),
        Some(layers(false, true)),
    )
    .expect("Lanes::gym_discrete succeeds");
    let wrong_reward_width = NormState {
        version: NORM_STATE_VERSION,
        obs: None,
        reward: Some(VectorNormalizeRewardState {
            discounted_returns: vec![0.0; 3], // 2 lanes, not 3
            mean: 0.0,
            m2: 0.0,
            count: 0,
        }),
    };
    assert!(
        reward_lanes.set_norm_state(wrong_reward_width).is_err(),
        "a reward snapshot whose discounted_returns width disagrees with num_lanes is \
         refused before reset_all, not accepted and left to misbehave mid-collection"
    );

    let mut obs_lanes = Lanes::gym_discrete(
        DiscreteGymEnvs::CartPole(cartpole_envs(2)),
        Some(layers(true, false)),
    )
    .expect("Lanes::gym_discrete succeeds");
    let obs_dim = obs_lanes.obs_dim();
    let wrong_obs_width = NormState {
        version: NORM_STATE_VERSION,
        obs: Some(NormalizeObservationState {
            mean: vec![0.0; obs_dim + 1],
            m2: vec![0.0; obs_dim + 1],
            count: 0,
        }),
        reward: None,
    };
    assert!(
        obs_lanes.set_norm_state(wrong_obs_width).is_err(),
        "an observation snapshot whose mean/m2 width disagrees with obs_dim is refused \
         before reset_all"
    );

    // A mismatched m2 width alone (mean correct) is refused too.
    let mismatched_m2 = NormState {
        version: NORM_STATE_VERSION,
        obs: Some(NormalizeObservationState {
            mean: vec![0.0; obs_dim],
            m2: vec![0.0; obs_dim + 1],
            count: 0,
        }),
        reward: None,
    };
    assert!(
        obs_lanes.set_norm_state(mismatched_m2).is_err(),
        "an internally-inconsistent (mean OK, m2 wrong) snapshot is refused too"
    );
}

#[test]
fn step_and_reset_masked_validate_their_widths() {
    let mut lanes = Lanes::gym_discrete(DiscreteGymEnvs::CartPole(cartpole_envs(2)), None)
        .expect("Lanes::gym_discrete succeeds");
    lanes.reset_all().expect("reset_all succeeds");
    assert!(lanes.step_all(&[0]).is_err(), "one action per lane");
    assert!(lanes.reset_masked(&[true]).is_err(), "one flag per lane");
    // An all-false mask resets nothing and is not an error, so collectors can call it every
    // sweep without first checking whether any lane hit the cap.
    assert_eq!(
        lanes
            .reset_masked(&[false, false])
            .expect("reset_masked succeeds"),
        vec![None, None]
    );
}

/// This fixture records why Oniro declined gymnasium's `RecordEpisodeStatistics` wrapper:
/// its own per-lane `steps`/`ep_ret` counters feed the `mean_returns` curves and the reset mask.
/// A changed trace means these semantics changed and requires deliberate recapture.
///
/// The test follows `ppo/collection.rs` pass 3: per-lane `steps += 1` / `ep_ret += reward` off each
/// [`SweepRow`], boundary = done OR `steps >= cap`, mask = capped lanes the env did NOT
/// finish this sweep ([`Lanes::reset_masked`]'s caller-held invariant), one masked reset,
/// counters zeroed on every boundary — and pins the full 20-sweep trace over two seeded
/// CartPole lanes. Lane 0 pushes constantly right (topples — natural dones), lane 1
/// alternates (balances — the cap cuts it).
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "pins lane counters, cap truncation, and masked reset behavior"
)]
fn cap_truncation_counters_and_mask_trace_is_pinned() {
    const CAP: u32 = 9;
    // Per sweep: (dones, cap-reset mask, steps AFTER zeroing, ep_ret-after as f32 bits).
    type TraceRow = ([bool; 2], [bool; 2], [u32; 2], [u32; 2]);
    let mut lanes = Lanes::gym_discrete(DiscreteGymEnvs::CartPole(cartpole_envs(2)), None)
        .expect("Lanes::gym_discrete succeeds");
    lanes.reset_all().expect("reset_all succeeds");

    let mut steps = [0u32; 2];
    let mut ep_ret = [0f32; 2];
    let mut trace: Vec<TraceRow> = Vec::new();
    for sweep in 0..20u32 {
        // Lane 0 topples (constant push-right); lane 1 balances (alternating push).
        let actions = [1usize, (sweep % 2) as usize];
        let rows = lanes.step_all(&actions).expect("step_all succeeds");

        let mut dones = [false; 2];
        let mut cap_reset = [false; 2];
        for (i, row) in rows.into_iter().enumerate() {
            steps[i] += 1;
            ep_ret[i] += row.reward;
            dones[i] = row.terminated || row.truncated;
            let boundary = dones[i] || steps[i] >= CAP;
            if boundary {
                ep_ret[i] = 0.0;
                steps[i] = 0;
                // The sweep already autoreset an env-reported boundary; ONLY the collector's
                // own cap cut may be selected by the masked reset (the caller-held invariant).
                cap_reset[i] = !dones[i];
            }
        }
        for (i, observation) in lanes
            .reset_masked(&cap_reset)
            .expect("reset_masked succeeds")
            .into_iter()
            .enumerate()
        {
            assert_eq!(
                observation.is_some(),
                cap_reset[i],
                "a reset observation comes back for exactly the masked lanes"
            );
        }
        trace.push((
            dones,
            cap_reset,
            steps,
            [ep_ret[0].to_bits(), ep_ret[1].to_bits()],
        ));
    }

    // Freeze fixture — the DECLINED RecordEpisodeStatistics adoption surface:
    // this trace moving means the counters/mask semantics changed, which is a
    // deliberate-recapture event, not a refactor. Observed under seeds 0/1; ep_ret is pinned
    // as `f32::to_bits` (0x3F80_0000 = 1.0, ..., 0x4100_0000 = 8.0). The trace holds both
    // counter paths: lane 0 ends NATURALLY at sweeps 7 (8 steps) and 16 (9 steps — exactly
    // at the cap, where done wins and the mask stays false), lane 1 is CAP-cut at sweeps 8
    // and 17 (9 steps, no env boundary — the only rows the mask may select).
    assert_eq!(
        trace,
        vec![
            (
                [false, false],
                [false, false],
                [1, 1],
                [0x3f80_0000, 0x3f80_0000]
            ),
            (
                [false, false],
                [false, false],
                [2, 2],
                [0x4000_0000, 0x4000_0000]
            ),
            (
                [false, false],
                [false, false],
                [3, 3],
                [0x4040_0000, 0x4040_0000]
            ),
            (
                [false, false],
                [false, false],
                [4, 4],
                [0x4080_0000, 0x4080_0000]
            ),
            (
                [false, false],
                [false, false],
                [5, 5],
                [0x40a0_0000, 0x40a0_0000]
            ),
            (
                [false, false],
                [false, false],
                [6, 6],
                [0x40c0_0000, 0x40c0_0000]
            ),
            (
                [false, false],
                [false, false],
                [7, 7],
                [0x40e0_0000, 0x40e0_0000]
            ),
            ([true, false], [false, false], [0, 8], [0, 0x4100_0000]),
            ([false, false], [false, true], [1, 0], [0x3f80_0000, 0]),
            (
                [false, false],
                [false, false],
                [2, 1],
                [0x4000_0000, 0x3f80_0000]
            ),
            (
                [false, false],
                [false, false],
                [3, 2],
                [0x4040_0000, 0x4000_0000]
            ),
            (
                [false, false],
                [false, false],
                [4, 3],
                [0x4080_0000, 0x4040_0000]
            ),
            (
                [false, false],
                [false, false],
                [5, 4],
                [0x40a0_0000, 0x4080_0000]
            ),
            (
                [false, false],
                [false, false],
                [6, 5],
                [0x40c0_0000, 0x40a0_0000]
            ),
            (
                [false, false],
                [false, false],
                [7, 6],
                [0x40e0_0000, 0x40c0_0000]
            ),
            (
                [false, false],
                [false, false],
                [8, 7],
                [0x4100_0000, 0x40e0_0000]
            ),
            ([true, false], [false, false], [0, 8], [0, 0x4100_0000]),
            ([false, false], [false, true], [1, 0], [0x3f80_0000, 0]),
            (
                [false, false],
                [false, false],
                [2, 1],
                [0x4000_0000, 0x3f80_0000]
            ),
            (
                [false, false],
                [false, false],
                [3, 2],
                [0x4040_0000, 0x4000_0000]
            ),
        ]
    );
}

/// The scalar-equivalence proof at N = 1: with observation normalization on, a one-lane Gym
/// set emits exactly the stream a hand-run Welford produces from the RAW rows — bit for bit.
///
/// This is the pin that says the normalization oniro ships is gymnasium's documented one and
/// not something adjacent to it: the test computes `(x - mean) / sqrt(m2/count + eps)` in f64
/// over the raw observations of an identically-seeded BARE lane set, in the order the wrapper
/// sees them (fold first, then transform — including the reset observation), and compares
/// `f32::to_bits`.
#[test]
fn width_one_gym_lanes_reproduce_the_welford_stream_exactly() {
    /// Fold `row` into the running statistics, then normalize it — the wrapper's own order.
    fn fold_then_normalize(
        row: &[f32],
        mean: &mut Vec<f64>,
        m2: &mut Vec<f64>,
        count: &mut u64,
        epsilon: f64,
    ) -> Vec<f32> {
        if mean.is_empty() {
            *mean = vec![0.0; row.len()];
            *m2 = vec![0.0; row.len()];
        }
        *count += 1;
        let n = *count as f64;
        let moments = mean.iter_mut().zip(m2.iter_mut());
        for ((mean, m2), value) in moments.zip(row) {
            let delta = f64::from(*value) - *mean;
            *mean += delta / n;
            *m2 += delta * (f64::from(*value) - *mean);
        }
        row.iter()
            .enumerate()
            .map(|(index, value)| {
                ((f64::from(*value) - mean[index]) / (m2[index] / *count as f64 + epsilon).sqrt())
                    as f32
            })
            .collect()
    }

    fn assert_bit_equal(actual: &[f32], expected: &[f32], what: &str) {
        let (actual_bits, expected_bits): (Vec<u32>, Vec<u32>) = (
            actual.iter().map(|v| v.to_bits()).collect(),
            expected.iter().map(|v| v.to_bits()).collect(),
        );
        assert_eq!(
            actual_bits, expected_bits,
            "{what}: {actual:?} vs {expected:?}"
        );
    }

    let epsilon = 1e-8;
    let mut normalizing = Lanes::gym_discrete(
        DiscreteGymEnvs::CartPole(cartpole_envs(1)),
        Some(NormLayers {
            obs: true,
            reward: false,
            epsilon,
            reward_gamma: 0.99,
        }),
    )
    .expect("Lanes::gym_discrete succeeds");
    // The identically-seeded twin, bare: its rows are the RAW observations the wrapper folds.
    let mut raw = Lanes::gym_discrete(DiscreteGymEnvs::CartPole(cartpole_envs(1)), None)
        .expect("Lanes::gym_discrete succeeds");

    let (mut mean, mut m2, mut count) = (Vec::new(), Vec::new(), 0u64);
    assert_bit_equal(
        &normalizing.reset_all().expect("reset_all succeeds")[0],
        &fold_then_normalize(
            &raw.reset_all().expect("reset_all succeeds")[0],
            &mut mean,
            &mut m2,
            &mut count,
            epsilon,
        ),
        "the reset observation is folded and normalized like any other",
    );

    // Five steps, none of which topples the pole (a constant action needs ~10), so every row
    // is an ordinary in-episode observation — the autoreset asymmetry (a final observation is
    // transformed but NOT folded) is a separate concern, pinned by the wrapper's own suite.
    for (step, action) in [0usize, 1, 0, 1, 0].into_iter().enumerate() {
        let row = normalizing
            .step_all(&[action])
            .expect("step_all succeeds")
            .remove(0);
        let raw_row = raw
            .step_all(&[action])
            .expect("step_all succeeds")
            .remove(0);
        assert!(
            !(raw_row.terminated || raw_row.truncated),
            "step {step} must stay in-episode for this comparison"
        );
        assert_bit_equal(
            &row.step_observation,
            &fold_then_normalize(
                &raw_row.step_observation,
                &mut mean,
                &mut m2,
                &mut count,
                epsilon,
            ),
            &format!("step {step}"),
        );
        assert_eq!(
            row.reward, raw_row.reward,
            "step {step}: the observation layer alone must not touch rewards"
        );
    }

    let state = normalizing
        .norm_state()
        .expect("norm_state succeeds")
        .obs
        .expect("obs is present");
    assert_eq!((state.mean, state.m2, state.count), (mean, m2, count));
}

/// The FROZEN eval transform equals the (unfrozen) training wrapper's transform for identical
/// statistics — bit for bit, through a CHECKPOINTED snapshot — and the statistics do NOT move
/// while frozen.
///
/// The comparison is exact rather than approximate because of what the training wrapper does
/// in what order: it folds a row into the statistics and THEN normalizes with those same (now
/// committed) statistics. So the state read back right after a step, applied through the
/// frozen wrapper (`EvalNormalizedEnv` — `NormalizeObservation` with
/// `set_update_running_mean(false)`), must reproduce the row the training wrapper emitted —
/// through a `save_norm_state_to` / `load_norm_state` round trip, which is how eval actually
/// gets it. Both sides are gymnasium's own arithmetic now; this pins that the freeze toggle
/// changes WHEN statistics move, never WHAT the transform computes.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one sequential scenario; each expectation states its reason on its own line"
)]
fn frozen_eval_wrapper_matches_the_training_transform_and_stats_do_not_move() {
    use crate::toolkit::checkpoint;
    use crate::toolkit::env::{DiscreteEnv, EvalNormalizedEnv};

    /// A stub seam env that replays ONE observation, so the frozen wrapper can be applied to a
    /// row chosen by the test rather than to whatever an env happens to produce.
    struct Replay(Vec<f32>);
    impl DiscreteEnv for Replay {
        fn obs_dim(&self) -> usize {
            self.0.len()
        }
        fn n_actions(&self) -> usize {
            2
        }
        fn reset(&mut self) -> crate::Result<Vec<f32>> {
            Ok(self.0.clone())
        }
        fn step(&mut self, _action: usize) -> crate::Result<EnvStep> {
            Ok(EnvStep {
                observation: self.0.clone(),
                reward: 0.0,
                terminated: false,
                truncated: false,
            })
        }
    }

    let epsilon = 1e-8;
    let layers = NormLayers {
        obs: true,
        reward: false,
        epsilon,
        reward_gamma: 0.99,
    };
    let mut normalizing =
        Lanes::gym_discrete(DiscreteGymEnvs::CartPole(cartpole_envs(1)), Some(layers))
            .expect("Lanes::gym_discrete succeeds");
    let mut raw = Lanes::gym_discrete(DiscreteGymEnvs::CartPole(cartpole_envs(1)), None)
        .expect("Lanes::gym_discrete succeeds");
    normalizing.reset_all().expect("reset_all succeeds");
    raw.reset_all().expect("reset_all succeeds");

    let dir = tempfile::tempdir().expect("tempdir succeeds");
    for action in [0usize, 1, 0] {
        let normalized = normalizing
            .step_all(&[action])
            .expect("step_all succeeds")
            .remove(0);
        let raw_row = raw
            .step_all(&[action])
            .expect("step_all succeeds")
            .remove(0);

        let state = normalizing.norm_state().expect("norm_state succeeds");
        let write_directory = WriteDirectory::open(dir.path(), "normalization test")
            .expect("WriteDirectory::open succeeds");
        checkpoint::save_norm_state_to(&write_directory, &state)
            .expect("save_norm_state_to succeeds");
        let reloaded = checkpoint::load_norm_state(dir.path()).expect("load_norm_state succeeds");
        assert_eq!(reloaded, state, "the artefact round-trips unchanged");

        let width = raw_row.step_observation.len();
        let mut frozen = EvalNormalizedEnv::try_new(
            Replay(raw_row.step_observation.clone()),
            reloaded.obs.as_ref(),
            epsilon,
            width,
        )
        .expect("EvalNormalizedEnv::try_new succeeds");
        let first = DiscreteEnv::reset(&mut frozen).expect("DiscreteEnv::reset succeeds");
        assert_eq!(
            first.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
            normalized
                .step_observation
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<u32>>(),
            "the frozen eval transform must reproduce the training wrapper's own output bit \
             for bit"
        );

        // Frozen means FROZEN: replaying the same raw row must yield bit-identical output. An
        // unfrozen wrapper would have folded the first row into its statistics and emitted a
        // different second row.
        let second = DiscreteEnv::reset(&mut frozen).expect("DiscreteEnv::reset succeeds");
        assert_eq!(
            second.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
            first.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
            "statistics must not move while frozen"
        );
    }

    // A snapshot that has seen nothing is the IDENTITY — the wrapper's own `count == 0` rule,
    // so a checkpoint written before the first batch cannot silently rescale an eval. (A
    // `count == 0` state with NONZERO moments is refused upstream by gymnasium's
    // `set_state` — the same internal-consistency rule `NormState::validate` enforces on the
    // artefact — so the identity fixture is the all-zeros snapshot.)
    let mut identity = EvalNormalizedEnv::try_new(
        Replay(vec![1.5, -2.5, 0.0]),
        Some(&NormalizeObservationState {
            mean: vec![0.0; 3],
            m2: vec![0.0; 3],
            count: 0,
        }),
        epsilon,
        3,
    )
    .expect("EvalNormalizedEnv::try_new succeeds");
    assert_eq!(
        DiscreteEnv::reset(&mut identity).expect("DiscreteEnv::reset succeeds"),
        vec![1.5, -2.5, 0.0]
    );

    // …and so is "this run does not normalize" (`None`), which is what makes the eval path one
    // code path instead of two.
    let mut off = EvalNormalizedEnv::try_new(Replay(vec![1.5, -2.5, 0.0]), None, epsilon, 3)
        .expect("EvalNormalizedEnv::try_new succeeds");
    assert_eq!(
        DiscreteEnv::reset(&mut off).expect("DiscreteEnv::reset succeeds"),
        vec![1.5, -2.5, 0.0]
    );

    // A checkpoint whose statistics belong to a DIFFERENT env width is refused at construction
    // (`set_state_checked`, the width-validated door), not surfaced later as a half-normalized
    // observation that merely looks like a bad policy.
    assert!(
        EvalNormalizedEnv::try_new(
            Replay(vec![1.5, -2.5, 0.0]),
            Some(&NormalizeObservationState {
                mean: vec![0.0; 4],
                m2: vec![0.0; 4],
                count: 4,
            }),
            epsilon,
            3,
        )
        .is_err()
    );
}
