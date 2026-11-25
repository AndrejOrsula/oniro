//! Compare `Lanes` with the independent per-environment stepping loop.
//!
//! `Lanes` is the single lane substrate the six vectorized collectors are stacked onto, and
//! it has TWO backends: `Gym` (a gymnasium `SyncVectorEnv` under `SameStep` autoreset, optionally
//! wrapped in the normalization stack) and `Native` (a serial loop over the oniro
//! `toolkit::env` seam, for the generic `train_*<E, F>` entry points, unit-test envs and
//! `PixelCartPole`). Both backends reproduce, exactly, the per-lane interleave:
//!
//! ```text
//! for lane in 0..N (ascending):
//!     step(action[lane])
//!     if terminated || truncated { reset(lane) immediately }
//! ```
//!
//! This file drives three legs over identically seeded envs with the SAME scripted action stream —
//! (a) N independent `toolkit::env` wrappers, (b) `Lanes::gym_*` bare (no normalization layers),
//! (c) `Lanes::native` over those same wrappers — and asserts the row streams are BIT-identical
//! (`f32::to_bits`), including the collector-side cap-truncation sweeps that route through
//! `Lanes::reset_masked`.
//!
//! The split a done lane produces is the core contract: `step_observation` carries
//! the FINAL (pre-reset) observation — byte-compatible with `EnvStep.observation` — while
//! `next_observation` carries the observation that feeds the NEXT sweep's batched policy forward
//! (the reset observation on a done lane, identical to `step_observation` otherwise).

use gymnasium::Env as _;
use gymnasium::envs::{CartPoleConfig, CartPoleEnv, PendulumConfig, PendulumEnv};
use oniro::env::{CartPole, ContinuousEnv, DiscreteEnv, Pendulum};
use oniro::lanes_support::{Continuous, ContinuousGymEnvs, Discrete, DiscreteGymEnvs, Lanes};

/// Sweeps driven per configuration — long enough that CartPole terminates (and is autoreset) many
/// times over, and that the 25-step cap fires eight times per lane.
const SWEEPS: usize = 200;
/// The collector-side per-episode step cap (the boundary the env never reports), enforced exactly
/// as the collectors do: a masked reset of the capped lanes after the sweep completes.
const CAP: usize = 25;

/// One lane's outcome for one sweep, recorded as raw bits for exact comparison.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Row {
    step_obs: Vec<u32>,
    next_obs: Vec<u32>,
    reward: u32,
    terminated: bool,
    truncated: bool,
    /// The reset observation produced by the collector-side cap truncation for this lane on this
    /// sweep, when the cap fired (`None` otherwise).
    cap_reset: Option<Vec<u32>>,
}

/// Everything one leg produces: the initial reset observations plus every sweep's per-lane rows.
type Trace = (Vec<Vec<u32>>, Vec<Vec<Row>>);

#[must_use]
fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// The scripted discrete action for `(sweep, lane)` — a fixed sequence, deliberately NOT a policy,
/// so the three legs are compared on env stepping alone with no RNG shared between them.
#[must_use]
const fn discrete_action(sweep: usize, lane: usize, n_actions: usize) -> usize {
    (sweep * 3 + lane * 5) % n_actions
}

/// The scripted continuous action for `(sweep, lane)`, inside Pendulum's `[-2, 2]` torque box.
#[must_use]
fn continuous_action(sweep: usize, lane: usize) -> Vec<f32> {
    const TORQUES: [f32; 5] = [-2.0, -1.0, 0.0, 1.0, 2.0];
    vec![TORQUES[(sweep * 3 + lane * 5) % TORQUES.len()]]
}

/// Leg (a), discrete: N independent `toolkit::env` wrappers stepped one lane at a time.
#[must_use]
fn per_lane_discrete(seeds: &[u64]) -> Trace {
    let mut envs: Vec<CartPole> = seeds
        .iter()
        .map(|seed| {
            CartPole::try_new(*seed)
                .expect("conformance fixture uses valid environment and lane operations")
        })
        .collect();
    let n_actions = envs[0].n_actions();
    let initial: Vec<Vec<u32>> = envs
        .iter_mut()
        .map(|env| {
            bits(
                &env.reset()
                    .expect("conformance fixture uses valid environment and lane operations"),
            )
        })
        .collect();

    let mut lane_steps = vec![0usize; envs.len()];
    let mut sweeps = Vec::with_capacity(SWEEPS);
    for sweep in 0..SWEEPS {
        let mut rows = Vec::with_capacity(envs.len());
        let mut capped = vec![false; envs.len()];
        for (lane, env) in envs.iter_mut().enumerate() {
            let step = env
                .step(discrete_action(sweep, lane, n_actions))
                .expect("conformance fixture uses valid environment and lane operations");
            lane_steps[lane] += 1;
            let done = step.terminated || step.truncated;
            let next = if done {
                lane_steps[lane] = 0;
                env.reset()
                    .expect("conformance fixture uses valid environment and lane operations")
            } else {
                if lane_steps[lane] >= CAP {
                    capped[lane] = true;
                }
                step.observation.clone()
            };
            rows.push(Row {
                step_obs: bits(&step.observation),
                next_obs: bits(&next),
                reward: step.reward.to_bits(),
                terminated: step.terminated,
                truncated: step.truncated,
                cap_reset: None,
            });
        }
        // The cap is a collector-side boundary: it is applied AFTER the sweep completes, as a
        // masked reset of exactly the capped lanes (`Lanes::reset_masked`).
        for (lane, env) in envs.iter_mut().enumerate() {
            if capped[lane] {
                rows[lane].cap_reset = Some(bits(
                    &env.reset()
                        .expect("conformance fixture uses valid environment and lane operations"),
                ));
                lane_steps[lane] = 0;
            }
        }
        sweeps.push(rows);
    }
    (initial, sweeps)
}

/// Leg (d), discrete: immediate in-lane cap-truncation reset — the cap-truncation reset for a
/// capped lane fires immediately, inside that lane's own turn, BEFORE lane `i + 1` steps — as
/// opposed to leg (a), which collects the capped mask over the whole sweep and applies it
/// afterward. Comparing (d) against (a) pins that post-sweep cap resets are byte-neutral: each lane
/// owns a private, per-lane-constructed env RNG that nothing else reads between `step_all` and
/// `reset_masked`, so moving a lane's cap-reset earlier or later relative to OTHER lanes' steps
/// cannot perturb its own RNG stream or its own future observations.
#[must_use]
fn in_lane_cap_discrete(seeds: &[u64]) -> Trace {
    let mut envs: Vec<CartPole> = seeds
        .iter()
        .map(|seed| {
            CartPole::try_new(*seed)
                .expect("conformance fixture uses valid environment and lane operations")
        })
        .collect();
    let n_actions = envs[0].n_actions();
    let initial: Vec<Vec<u32>> = envs
        .iter_mut()
        .map(|env| {
            bits(
                &env.reset()
                    .expect("conformance fixture uses valid environment and lane operations"),
            )
        })
        .collect();

    let mut lane_steps = vec![0usize; envs.len()];
    let mut sweeps = Vec::with_capacity(SWEEPS);
    for sweep in 0..SWEEPS {
        let mut rows = Vec::with_capacity(envs.len());
        for (lane, env) in envs.iter_mut().enumerate() {
            let step = env
                .step(discrete_action(sweep, lane, n_actions))
                .expect("conformance fixture uses valid environment and lane operations");
            lane_steps[lane] += 1;
            let done = step.terminated || step.truncated;
            let mut cap_reset = None;
            let next = if done {
                lane_steps[lane] = 0;
                env.reset()
                    .expect("conformance fixture uses valid environment and lane operations")
            } else if lane_steps[lane] >= CAP {
                // The in-lane interleave: this lane's cap reset fires NOW, before lane
                // `lane + 1` is stepped below — not deferred to a post-sweep masked pass.
                let reset_obs = env
                    .reset()
                    .expect("conformance fixture uses valid environment and lane operations");
                cap_reset = Some(bits(&reset_obs));
                lane_steps[lane] = 0;
                step.observation.clone()
            } else {
                step.observation.clone()
            };
            rows.push(Row {
                step_obs: bits(&step.observation),
                next_obs: bits(&next),
                reward: step.reward.to_bits(),
                terminated: step.terminated,
                truncated: step.truncated,
                cap_reset,
            });
        }
        sweeps.push(rows);
    }
    (initial, sweeps)
}

/// Leg (d), continuous — see [`in_lane_cap_discrete`].
#[must_use]
fn in_lane_cap_continuous(seeds: &[u64]) -> Trace {
    let mut envs: Vec<Pendulum> = seeds
        .iter()
        .map(|seed| {
            Pendulum::try_new(*seed)
                .expect("conformance fixture uses valid environment and lane operations")
        })
        .collect();
    let initial: Vec<Vec<u32>> = envs
        .iter_mut()
        .map(|env| {
            bits(
                &env.reset()
                    .expect("conformance fixture uses valid environment and lane operations"),
            )
        })
        .collect();

    let mut lane_steps = vec![0usize; envs.len()];
    let mut sweeps = Vec::with_capacity(SWEEPS);
    for sweep in 0..SWEEPS {
        let mut rows = Vec::with_capacity(envs.len());
        for (lane, env) in envs.iter_mut().enumerate() {
            let step = env
                .step(&continuous_action(sweep, lane))
                .expect("conformance fixture uses valid environment and lane operations");
            lane_steps[lane] += 1;
            let done = step.terminated || step.truncated;
            let mut cap_reset = None;
            let next = if done {
                lane_steps[lane] = 0;
                env.reset()
                    .expect("conformance fixture uses valid environment and lane operations")
            } else if lane_steps[lane] >= CAP {
                let reset_obs = env
                    .reset()
                    .expect("conformance fixture uses valid environment and lane operations");
                cap_reset = Some(bits(&reset_obs));
                lane_steps[lane] = 0;
                step.observation.clone()
            } else {
                step.observation.clone()
            };
            rows.push(Row {
                step_obs: bits(&step.observation),
                next_obs: bits(&next),
                reward: step.reward.to_bits(),
                terminated: step.terminated,
                truncated: step.truncated,
                cap_reset,
            });
        }
        sweeps.push(rows);
    }
    (initial, sweeps)
}

/// Leg (a), continuous.
#[must_use]
fn per_lane_continuous(seeds: &[u64]) -> Trace {
    let mut envs: Vec<Pendulum> = seeds
        .iter()
        .map(|seed| {
            Pendulum::try_new(*seed)
                .expect("conformance fixture uses valid environment and lane operations")
        })
        .collect();
    let initial: Vec<Vec<u32>> = envs
        .iter_mut()
        .map(|env| {
            bits(
                &env.reset()
                    .expect("conformance fixture uses valid environment and lane operations"),
            )
        })
        .collect();

    let mut lane_steps = vec![0usize; envs.len()];
    let mut sweeps = Vec::with_capacity(SWEEPS);
    for sweep in 0..SWEEPS {
        let mut rows = Vec::with_capacity(envs.len());
        let mut capped = vec![false; envs.len()];
        for (lane, env) in envs.iter_mut().enumerate() {
            let step = env
                .step(&continuous_action(sweep, lane))
                .expect("conformance fixture uses valid environment and lane operations");
            lane_steps[lane] += 1;
            let done = step.terminated || step.truncated;
            let next = if done {
                lane_steps[lane] = 0;
                env.reset()
                    .expect("conformance fixture uses valid environment and lane operations")
            } else {
                if lane_steps[lane] >= CAP {
                    capped[lane] = true;
                }
                step.observation.clone()
            };
            rows.push(Row {
                step_obs: bits(&step.observation),
                next_obs: bits(&next),
                reward: step.reward.to_bits(),
                terminated: step.terminated,
                truncated: step.truncated,
                cap_reset: None,
            });
        }
        for (lane, env) in envs.iter_mut().enumerate() {
            if capped[lane] {
                rows[lane].cap_reset = Some(bits(
                    &env.reset()
                        .expect("conformance fixture uses valid environment and lane operations"),
                ));
                lane_steps[lane] = 0;
            }
        }
        sweeps.push(rows);
    }
    (initial, sweeps)
}

/// Legs (b)/(c), discrete: the same script driven through the `Lanes` substrate, whichever backend
/// `lanes` carries.
#[must_use]
fn lanes_discrete(mut lanes: Lanes<Discrete>) -> Trace {
    let n_actions = lanes.space_meta();
    let initial: Vec<Vec<u32>> = lanes
        .reset_all()
        .expect("conformance fixture uses valid environment and lane operations")
        .iter()
        .map(|obs| bits(obs))
        .collect();

    let num_lanes = lanes.num_lanes();
    let mut lane_steps = vec![0usize; num_lanes];
    let mut sweeps = Vec::with_capacity(SWEEPS);
    for sweep in 0..SWEEPS {
        let actions: Vec<usize> = (0..num_lanes)
            .map(|lane| discrete_action(sweep, lane, n_actions))
            .collect();
        let step_rows = lanes
            .step_all(&actions)
            .expect("conformance fixture uses valid environment and lane operations");
        let mut capped = vec![false; num_lanes];
        let mut rows = Vec::with_capacity(num_lanes);
        for (lane, row) in step_rows.iter().enumerate() {
            lane_steps[lane] += 1;
            if row.terminated || row.truncated {
                lane_steps[lane] = 0;
            } else if lane_steps[lane] >= CAP {
                capped[lane] = true;
            }
            rows.push(Row {
                step_obs: bits(&row.step_observation),
                next_obs: bits(&row.next_observation),
                reward: row.reward.to_bits(),
                terminated: row.terminated,
                truncated: row.truncated,
                cap_reset: None,
            });
        }
        if capped.iter().any(|c| *c) {
            for (lane, obs) in lanes
                .reset_masked(&capped)
                .expect("conformance fixture uses valid environment and lane operations")
                .iter()
                .enumerate()
            {
                assert_eq!(
                    obs.is_some(),
                    capped[lane],
                    "reset_masked returned an observation for exactly the masked lanes"
                );
                if let Some(obs) = obs {
                    rows[lane].cap_reset = Some(bits(obs));
                    lane_steps[lane] = 0;
                }
            }
        }
        sweeps.push(rows);
    }
    (initial, sweeps)
}

/// Legs (b)/(c), continuous.
#[must_use]
fn lanes_continuous(mut lanes: Lanes<Continuous>) -> Trace {
    let initial: Vec<Vec<u32>> = lanes
        .reset_all()
        .expect("conformance fixture uses valid environment and lane operations")
        .iter()
        .map(|obs| bits(obs))
        .collect();

    let num_lanes = lanes.num_lanes();
    let mut lane_steps = vec![0usize; num_lanes];
    let mut sweeps = Vec::with_capacity(SWEEPS);
    for sweep in 0..SWEEPS {
        let actions: Vec<Vec<f32>> = (0..num_lanes)
            .map(|lane| continuous_action(sweep, lane))
            .collect();
        let step_rows = lanes
            .step_all(&actions)
            .expect("conformance fixture uses valid environment and lane operations");
        let mut capped = vec![false; num_lanes];
        let mut rows = Vec::with_capacity(num_lanes);
        for (lane, row) in step_rows.iter().enumerate() {
            lane_steps[lane] += 1;
            if row.terminated || row.truncated {
                lane_steps[lane] = 0;
            } else if lane_steps[lane] >= CAP {
                capped[lane] = true;
            }
            rows.push(Row {
                step_obs: bits(&row.step_observation),
                next_obs: bits(&row.next_observation),
                reward: row.reward.to_bits(),
                terminated: row.terminated,
                truncated: row.truncated,
                cap_reset: None,
            });
        }
        if capped.iter().any(|c| *c) {
            for (lane, obs) in lanes
                .reset_masked(&capped)
                .expect("conformance fixture uses valid environment and lane operations")
                .iter()
                .enumerate()
            {
                assert_eq!(
                    obs.is_some(),
                    capped[lane],
                    "reset_masked returned an observation for exactly the masked lanes"
                );
                if let Some(obs) = obs {
                    rows[lane].cap_reset = Some(bits(obs));
                    lane_steps[lane] = 0;
                }
            }
        }
        sweeps.push(rows);
    }
    (initial, sweeps)
}

#[must_use]
fn seeds(num_lanes: usize) -> Vec<u64> {
    (0..num_lanes as u64).map(|lane| 11 + lane * 7).collect()
}

#[must_use]
fn gym_cartpole(seeds: &[u64]) -> Lanes<Discrete> {
    let envs = seeds
        .iter()
        .map(|seed| {
            CartPoleEnv::new(CartPoleConfig::default().with_seed(*seed))
                .expect("conformance fixture uses valid environment and lane operations")
        })
        .collect();
    Lanes::gym_discrete(DiscreteGymEnvs::CartPole(envs), None)
        .expect("conformance fixture uses valid environment and lane operations")
}

#[must_use]
fn gym_pendulum(seeds: &[u64]) -> Lanes<Continuous> {
    let envs = seeds
        .iter()
        .map(|seed| {
            PendulumEnv::new(PendulumConfig::default().with_seed(*seed))
                .expect("conformance fixture uses valid environment and lane operations")
        })
        .collect();
    Lanes::gym_continuous(ContinuousGymEnvs::Pendulum(envs), None)
        .expect("conformance fixture uses valid environment and lane operations")
}

#[must_use]
fn native_cartpole(seeds: &[u64]) -> Lanes<Discrete> {
    let envs: Vec<CartPole> = seeds
        .iter()
        .map(|seed| {
            CartPole::try_new(*seed)
                .expect("conformance fixture uses valid environment and lane operations")
        })
        .collect();
    Lanes::native(envs, None)
        .expect("conformance fixture uses valid environment and lane operations")
}

#[must_use]
fn native_pendulum(seeds: &[u64]) -> Lanes<Continuous> {
    let envs: Vec<Pendulum> = seeds
        .iter()
        .map(|seed| {
            Pendulum::try_new(*seed)
                .expect("conformance fixture uses valid environment and lane operations")
        })
        .collect();
    Lanes::native(envs, None)
        .expect("conformance fixture uses valid environment and lane operations")
}

/// Assert two legs agree bit-for-bit, reporting the FIRST divergence (sweep, lane, field) rather
/// than a wall of vectors — the reviewer of a parity break needs the diverging index, not the diff.
fn assert_traces_identical(left: &Trace, right: &Trace, what: &str) {
    let (left_initial, left_sweeps) = left;
    let (right_initial, right_sweeps) = right;
    assert_eq!(
        left_initial, right_initial,
        "{what}: initial reset observations diverged"
    );
    assert_eq!(
        left_sweeps.len(),
        right_sweeps.len(),
        "{what}: sweep counts diverged"
    );
    let sweep_pairs = left_sweeps.iter().zip(right_sweeps).enumerate();
    for (sweep, (left_rows, right_rows)) in sweep_pairs {
        assert_eq!(
            left_rows.len(),
            right_rows.len(),
            "{what}: lane counts diverged at sweep {sweep}"
        );
        let row_pairs = left_rows.iter().zip(right_rows).enumerate();
        for (lane, (left_row, right_row)) in row_pairs {
            assert_eq!(
                left_row, right_row,
                "{what}: row diverged at sweep {sweep}, lane {lane}"
            );
        }
    }
}

/// Compare per-lane, Gym, and native stepping for CartPole at N ∈ {1, 3}.
#[test]
fn discrete_lanes_backends_match_the_per_lane_interleave() {
    for num_lanes in [1, 3] {
        let seeds = seeds(num_lanes);
        let oracle = per_lane_discrete(&seeds);
        let gym = lanes_discrete(gym_cartpole(&seeds));
        let native = lanes_discrete(native_cartpole(&seeds));
        assert_traces_identical(&oracle, &gym, &format!("cartpole N={num_lanes} gym"));
        assert_traces_identical(&oracle, &native, &format!("cartpole N={num_lanes} native"));
    }
}

/// Compare per-lane, Gym, and native stepping for Pendulum at N ∈ {1, 3}.
#[test]
fn continuous_lanes_backends_match_the_per_lane_interleave() {
    for num_lanes in [1, 3] {
        let seeds = seeds(num_lanes);
        let oracle = per_lane_continuous(&seeds);
        let gym = lanes_continuous(gym_pendulum(&seeds));
        let native = lanes_continuous(native_pendulum(&seeds));
        assert_traces_identical(&oracle, &gym, &format!("pendulum N={num_lanes} gym"));
        assert_traces_identical(&oracle, &native, &format!("pendulum N={num_lanes} native"));
    }
}

/// Ensure traces include a completed lane and a cap truncation, exercising both observation values
/// and `reset_masked`.
#[test]
fn the_oracle_exercises_done_lanes_and_cap_truncation() {
    // Covered at every lane count from a single lane (no cross-lane interleave to hide a bug
    // behind) up to the 3-lane case the rest of this file also exercises.
    for num_lanes in 1..=3 {
        let seeds = seeds(num_lanes);
        let (_, sweeps) = per_lane_discrete(&seeds);
        let done_rows = sweeps
            .iter()
            .flatten()
            .filter(|row| row.terminated || row.truncated)
            .count();
        let split_rows = sweeps
            .iter()
            .flatten()
            .filter(|row| (row.terminated || row.truncated) && row.step_obs != row.next_obs)
            .count();
        let capped_rows = sweeps
            .iter()
            .flatten()
            .filter(|row| row.cap_reset.is_some())
            .count();
        assert!(
            done_rows > 0,
            "cartpole lanes terminate within {SWEEPS} sweeps (num_lanes={num_lanes})"
        );
        assert_eq!(
            split_rows, done_rows,
            "every done lane splits final observation from reset observation \
             (num_lanes={num_lanes})"
        );
        assert!(
            capped_rows > 0,
            "the {CAP}-step cap fires within {SWEEPS} sweeps (num_lanes={num_lanes})"
        );

        let (_, sweeps) = per_lane_continuous(&seeds);
        assert!(
            sweeps
                .iter()
                .flatten()
                .filter(|row| row.cap_reset.is_some())
                .count()
                > 0,
            "the {CAP}-step cap fires on pendulum, which never terminates (num_lanes={num_lanes})"
        );
        assert_eq!(
            sweeps
                .iter()
                .flatten()
                .filter(|row| row.step_obs != row.next_obs)
                .count(),
            0,
            "pendulum never terminates, so no sweep row splits its observations \
             (num_lanes={num_lanes})"
        );
    }
}

/// Pins that moving the cap-truncation reset from inside each lane's own turn (leg (d), the
/// immediate interleave) to a collected masked pass after the whole sweep (leg (a)) is
/// byte-neutral, because each lane's env RNG is private and nothing reads a lane's observation
/// between `step_all` and the cap reset. If a future change ever let lanes share state (e.g. a
/// shared RNG, or cross-lane normalization statistics read mid-sweep), this is the guard that would
/// catch it.
#[test]
fn cap_reset_relocation_from_in_lane_to_post_sweep_is_byte_neutral() {
    for num_lanes in [1, 3] {
        let seeds = seeds(num_lanes);

        let post_sweep = per_lane_discrete(&seeds);
        let in_lane = in_lane_cap_discrete(&seeds);
        assert_traces_identical(
            &post_sweep,
            &in_lane,
            &format!("cartpole N={num_lanes} in-lane-vs-post-sweep cap reset"),
        );

        let post_sweep = per_lane_continuous(&seeds);
        let in_lane = in_lane_cap_continuous(&seeds);
        assert_traces_identical(
            &post_sweep,
            &in_lane,
            &format!("pendulum N={num_lanes} in-lane-vs-post-sweep cap reset"),
        );
    }
}

/// A non-done lane's two observations are the same object, at every N: the substrate must not
/// introduce a spurious reset (which would consume env RNG the per-lane loop never consumes).
#[test]
fn quiet_lanes_carry_identical_step_and_next_observations() {
    let seeds = seeds(3);
    let (_, sweeps) = lanes_discrete(gym_cartpole(&seeds));
    for (sweep, rows) in sweeps.iter().enumerate() {
        for (lane, row) in rows.iter().enumerate() {
            if !(row.terminated || row.truncated) {
                assert_eq!(
                    row.step_obs, row.next_obs,
                    "quiet lane {lane} at sweep {sweep} must carry one observation twice"
                );
            }
        }
    }
}
