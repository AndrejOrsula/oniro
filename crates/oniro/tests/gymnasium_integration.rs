//! Integration checks for the native Gymnasium continuous-control adapters.

#![cfg(feature = "gymnasium")]

#[test]
fn pendulum_continuous_adapter_contract() {
    use oniro::env::{ContinuousEnv, Pendulum};

    let mut env = Pendulum::try_new(7).expect("Pendulum::try_new succeeds");
    assert_eq!(env.obs_dim(), 3);
    assert_eq!(env.act_dim(), 1);
    assert_eq!(env.action_low(), vec![-2.0]);
    assert_eq!(env.action_high(), vec![2.0]);

    let obs = env.reset().expect("reset succeeds");
    assert_eq!(obs.len(), 3);
    // Same seed -> same start state (deterministic collection).
    let obs_again = Pendulum::try_new(7)
        .expect("Pendulum::try_new succeeds")
        .reset()
        .expect("reset succeeds");
    assert_eq!(obs, obs_again);

    let step = env.step(&[1.5]).expect("step succeeds");
    assert_eq!(step.observation.len(), 3);
    assert!(step.reward <= 0.0);
    assert!(!step.terminated); // Pendulum never terminates on its own.
    assert!(!step.truncated); // Truncation is the training driver's job.
    assert!(step.observation.iter().all(|value| value.is_finite()));

    // Wrong action dimensionality is a hard error, not silent truncation.
    env.step(&[0.0, 0.0]).expect_err("step is refused");
}

#[test]
fn mountaincarcontinuous_adapter_contract() {
    use oniro::env::{ContinuousEnv, MountainCarContinuous};

    let mut env =
        MountainCarContinuous::try_new(7).expect("MountainCarContinuous::try_new succeeds");
    assert_eq!(env.obs_dim(), 2);
    assert_eq!(env.act_dim(), 1);
    assert_eq!(env.action_low(), vec![-1.0]);
    assert_eq!(env.action_high(), vec![1.0]);

    let obs = env.reset().expect("reset succeeds");
    assert_eq!(obs.len(), 2);
    // Same seed -> same start state (deterministic collection).
    let obs_again = MountainCarContinuous::try_new(7)
        .expect("MountainCarContinuous::try_new succeeds")
        .reset()
        .expect("reset succeeds");
    assert_eq!(obs, obs_again);

    // A small force from the reset state (~ -0.5) cannot reach the goal in one
    // step, so the per-step reward is the pure action penalty (-0.1 * a^2 <= 0)
    // and the episode does not terminate.
    let step = env.step(&[0.5]).expect("step succeeds");
    assert_eq!(step.observation.len(), 2);
    assert!(step.reward <= 0.0);
    assert!(!step.terminated);
    assert!(!step.truncated); // Truncation is the training driver's job.
    assert!(step.observation.iter().all(|value| value.is_finite()));

    // Wrong action dimensionality is a hard error, not silent truncation.
    env.step(&[0.0, 0.0]).expect_err("step is refused");
}

/// The CPU-tier end-to-end pin for the THIRD continuous env: PointMass is the first env
/// with `act_dim > 1`, and its PER-DIMENSION-DIFFERING symmetric bounds (`ax ∈ [-1, 1]`,
/// `ay ∈ [-2, 2]`) must flow from the gymnasium `BoxSpace` through the adapter unbroadcast — a
/// scalar-bound assumption anywhere above would collapse them to one value.
#[test]
fn pointmass_adapter_contract() {
    use oniro::env::{ContinuousEnv, PointMass};

    let mut env = PointMass::try_new(7).expect("PointMass::try_new succeeds");
    assert_eq!(env.obs_dim(), 4);
    assert_eq!(env.act_dim(), 2);
    assert_eq!(env.action_low(), vec![-1.0, -2.0]);
    assert_eq!(env.action_high(), vec![1.0, 2.0]);

    let obs = env.reset().expect("reset succeeds");
    assert_eq!(obs.len(), 4);
    // Same seed -> same start state (deterministic collection).
    let obs_again = PointMass::try_new(7)
        .expect("PointMass::try_new succeeds")
        .reset()
        .expect("reset succeeds");
    assert_eq!(obs, obs_again);

    // Reward is dense and always <= 0 (`-(‖p‖ + 0.05·‖a‖²)`), and the env never terminates on
    // its own (200-step truncation is the training driver's job).
    let step = env.step(&[0.5, -1.5]).expect("step succeeds");
    assert_eq!(step.observation.len(), 4);
    assert!(step.reward <= 0.0);
    assert!(!step.terminated);
    assert!(!step.truncated); // Truncation is the training driver's job.
    assert!(step.observation.iter().all(|value| value.is_finite()));

    // Wrong action dimensionality is a hard error, not silent truncation — in BOTH directions
    // (a 1-dim action from a scalar-action assumption, and an overlong one).
    env.step(&[0.0]).expect_err("step is refused");
    env.step(&[0.0, 0.0, 0.0]).expect_err("step is refused");
}
