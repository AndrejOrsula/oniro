//! Return computation shared across agents: REINFORCE return normalisation,
//! Dreamer's bootstrapped λ-returns, PPO's generalised advantage estimation, and the one
//! Monte-Carlo returns-to-go recursion behind every REINFORCE-style return.

/// Normalise a flat batch of returns/advantages to zero mean, unit variance
/// in place (the standard REINFORCE baseline-free variance reduction).
pub fn normalize_in_place(values: &mut [f32]) {
    let n = values.len() as f32;
    let mean = values.iter().sum::<f32>() / n;
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n;
    let std = variance.sqrt() + 1e-8;
    for value in values {
        *value = (*value - mean) / std;
    }
}

/// Dreamer-style λ-returns over an imagined rollout, host-side:
///
/// `V^λ_k = r_k + γ c_k [(1-λ) v_{k+1} + λ V^λ_{k+1}]`, bootstrapped at the
/// horizon by `boot` (the critic's value of the final imagined state).
///
/// Each input is `[horizon][batch]` (rewards, continue probabilities, critic
/// values) except `boot` which is `[batch]`. Returns `[horizon][batch]`. Clipped to
/// `±reward_bound/(1-γ)` — the largest discounted return a per-step reward of magnitude at most
/// `reward_bound` can reach (the environment's declared bound, `DiscreteEnv::reward_bound`;
/// `±1/(1-γ)` for the unit-reward environments) —
/// so the critic can't chase an unbounded value when the actor briefly exploits the world
/// model. The bound is on the MAGNITUDE only, deliberately NOT on the sign: the discrete
/// envs pay `+1` per step (CartPole) or `-1` per step (MountainCar, Acrobot), and a
/// one-sided `[0, ..]` clip pinned every return on the negative-reward ones to exactly
/// `0.0` — the recursion feeds the clipped value forward, so the whole trace collapsed, the
/// critic was regressed onto 0 (a stable fixed point) and the actor was left with nothing
/// but its entropy bonus. An infinite, negative or NaN `reward_bound` (an environment that
/// declares no bound) leaves the returns unclipped; the continuous Dreamer passes
/// `f32::INFINITY`, since a continuous environment declares no per-step bound.
#[must_use]
pub fn lambda_returns(
    reward: &[Vec<f32>],
    cont: &[Vec<f32>],
    value: &[Vec<f32>],
    boot: &[f32],
    gamma: f32,
    lambda: f32,
    reward_bound: f32,
) -> Vec<Vec<f32>> {
    let horizon = reward.len();
    let batch = boot.len();
    // `Σ_k γ^k = 1/(1-γ)` bounds |return| for a per-step |reward| <= `reward_bound` at
    // `reward_bound/(1-γ)`. Only a discount in `[0, 1)` has such a finite bound at all — and above
    // 1 the expression goes NEGATIVE, which would make `f32::clamp` panic on `min > max` — so an
    // out-of-range `gamma`, like a bound that is not a non-negative number, leaves the return
    // unbounded instead of aborting the run inside a numeric helper.
    let return_cap = if (0.0..1.0).contains(&gamma) && reward_bound >= 0.0 {
        reward_bound / (1.0 - gamma)
    } else {
        f32::INFINITY
    };
    let mut returns = vec![vec![0.0f32; batch]; horizon];
    let mut next_g = boot.to_vec();
    for k in (0..horizon).rev() {
        let v_next = if k + 1 < horizon { &value[k + 1] } else { boot };
        for b in 0..batch {
            let raw = reward[k][b]
                + gamma * cont[k][b] * ((1.0 - lambda) * v_next[b] + lambda * next_g[b]);
            returns[k][b] = raw.clamp(-return_cap, return_cap);
        }
        next_g.clone_from(&returns[k]);
    }
    returns
}

/// What ended the episode at one rollout step — the distinction a single `done` boolean throws
/// away, and the one [`gae`] needs to build an unbiased value target.
///
/// A TERMINATION is absorbing: the MDP really pays nothing after it, so `V(s_{k+1}) = 0`. A
/// TRUNCATION is bookkeeping — an env's own `truncated` flag, or the collector's `max_episode_steps`
/// cap, which is the ONLY episode boundary a never-terminating env like Pendulum ever has — and its
/// `s_final` is a perfectly ordinary state whose future the critic can still estimate, so the
/// one-step bootstrap `γ·V(s_final)` MUST be kept. Collapsing the two regressed the critic onto the
/// bare truncated return (`value_target = r`) at every cap, on states that also occur mid-episode
/// with the correct target — contradictory labels, not a neutral simplification. Both kinds cut the
/// λ recursion all the same: a vectorised rollout autoresets, so `A_{k+1}` past a boundary belongs
/// to the NEXT episode and must never leak backward.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Boundary {
    /// The episode continues past this step: `V(s_{k+1})` is the rollout's own `value[k+1]` (or
    /// `bootstrap` at the horizon).
    Ongoing,
    /// A real, absorbing termination (the pole fell, the goal was reached) — no bootstrap.
    Terminated,
    /// A time-limit truncation, carrying `V(s_final)`: the critic's value of the PRE-RESET
    /// observation, which the collector must evaluate before the autoreset discards it.
    Truncated(f32),
}

/// Generalised advantage estimates and their corresponding value targets.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct AdvantageEstimates {
    /// Advantages indexed by rollout step and environment.
    pub advantages: Vec<Vec<f32>>,
    /// Value targets, computed as advantage plus value, with the same layout.
    pub returns: Vec<Vec<f32>>,
}

/// Generalised Advantage Estimation (GAE-λ) over an on-policy vectorised rollout, host-side —
/// PPO's advantage + value target. For each step `k` and env `i`, backward over the rollout:
///
/// `δ_k = r_k + γ·V(s_{k+1}) - V(s_k)`,  `A_k = δ_k + γ·λ·c_k·A_{k+1}`
///
/// where [`Boundary`] supplies BOTH per-step terms at an episode end. `V(s_{k+1})` is the rollout's
/// own `value[k+1]` while the episode runs — `bootstrap` (the critic's value of each env's state
/// AFTER the last collected step) at the horizon — `0` at a real termination, and the truncation's
/// own `V(s_final)` at a time-limit cut. The carry `c_k` is 1 only while the episode runs: because a
/// vectorised rollout autoresets, everything past a boundary belongs to the next episode and must
/// never leak backward. Inputs are `[T][N]` (`reward`, `value`, `boundary`) except `bootstrap` which
/// is `[N]`. The advantages and value targets are both `[T][N]`.
#[must_use]
pub fn gae(
    reward: &[Vec<f32>],
    value: &[Vec<f32>],
    boundary: &[Vec<Boundary>],
    bootstrap: &[f32],
    gamma: f32,
    lambda: f32,
) -> AdvantageEstimates {
    let horizon = reward.len();
    let batch = bootstrap.len();
    let mut advantages = vec![vec![0.0f32; batch]; horizon];
    let mut returns = vec![vec![0.0f32; batch]; horizon];
    let mut last = vec![0.0f32; batch]; // A_{k+1}, zero past the horizon
    for k in (0..horizon).rev() {
        let v_next = if k + 1 < horizon {
            &value[k + 1]
        } else {
            bootstrap
        };
        for i in 0..batch {
            let (v_boot, carry) = match boundary[k][i] {
                Boundary::Ongoing => (v_next[i], 1.0),
                Boundary::Terminated => (0.0, 0.0),
                Boundary::Truncated(v_final) => (v_final, 0.0),
            };
            let delta = reward[k][i] + gamma * v_boot - value[k][i];
            last[i] = delta + gamma * lambda * carry * last[i];
            advantages[k][i] = last[i];
            returns[k][i] = last[i] + value[k][i];
        }
    }
    AdvantageEstimates {
        advantages,
        returns,
    }
}

/// Discounted returns-to-go over a `[T][N]` vectorised rollout, reset at episode boundaries — the
/// simple per-lane Monte-Carlo return REINFORCE trains on (cf. [`gae`], PPO's advantage).
///
/// Scanning each lane backward, the running return `g` zeroes whenever the NEXT step starts a fresh
/// episode (`first[t+1] == 1`, the autoreset flag) or at the horizon end, so a return never sums
/// across an episode boundary (the leading/trailing partials keep their bounded n-step return).
/// `reward` and `first` are `[T][N]`; `gamma` the discount. Returns `[T][N]`.
// Consumed only by the GPU-resident REINFORCE/pixel trainers (feature `wedge`); the unit test
// keeps it exercised on the default (CPU) build, so guard against the dead-code lint there.
#[cfg_attr(
    not(any(feature = "wedge", feature = "bench", test)),
    expect(
        dead_code,
        reason = "only the `wedge` or `bench` feature and tests use this item"
    )
)]
#[must_use]
pub fn discounted_returns_to_go(
    reward: &[Vec<f32>],
    first: &[Vec<u32>],
    gamma: f32,
) -> Vec<Vec<f32>> {
    let k = reward.len();
    let n = reward.first().map_or(0, Vec::len);
    let mut returns = vec![vec![0.0f32; n]; k];
    for lane in 0..n {
        scan_returns_to_go(
            k,
            |t| reward[t][lane],
            |_| gamma,
            |t| t + 1 == k || first[t + 1][lane] == 1,
            |t, g| returns[t][lane] = g,
        );
    }
    returns
}

/// Monte-Carlo returns-to-go over ONE episode's flat reward sequence at a constant discount:
/// `G_t = r_t + γ·G_{t+1}`, bootstrapped at zero past the end — the CPU REINFORCE return.
#[must_use]
pub(crate) fn episode_returns_to_go(rewards: &[f32], gamma: f32) -> Vec<f32> {
    let mut returns = vec![0.0f32; rewards.len()];
    scan_returns_to_go(
        rewards.len(),
        |t| rewards[t],
        |_| gamma,
        |_| false,
        |t, g| returns[t] = g,
    );
    returns
}

/// The one Monte-Carlo return-to-go recursion behind every helper above. Scanning `len` steps
/// backward from a zero bootstrap, the running return restarts at zero before step `t` whenever
/// `restarts(t)` (step `t` ends an episode), then becomes `G_t = reward(t) + discount(t)·G_{t+1}`
/// and is handed to `store(t, G_t)`.
///
/// Every caller shares this exact f32 expression and order, so routing one through it keeps its
/// returns bit-identical.
fn scan_returns_to_go(
    len: usize,
    reward: impl Fn(usize) -> f32,
    discount: impl Fn(usize) -> f32,
    restarts: impl Fn(usize) -> bool,
    mut store: impl FnMut(usize, f32),
) {
    let mut g = 0.0f32;
    for t in (0..len).rev() {
        if restarts(t) {
            g = 0.0;
        }
        g = reward(t) + discount(t) * g;
        store(t, g);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AdvantageEstimates, Boundary, discounted_returns_to_go, episode_returns_to_go, gae,
        lambda_returns,
    };

    // A negative per-step reward (MountainCar / Acrobot pay -1) must produce NEGATIVE λ-returns.
    // The clip is a magnitude bound, so it must not touch them: a one-sided `[0, ..]` clip pinned
    // the whole trace to 0.0 (the clipped value is fed forward), which erased the actor's signal.
    // γ=0.5, λ=1 keeps the arithmetic exact in f32: G_1 = -1, G_0 = -1 + 0.5·G_1 = -1.5.
    #[test]
    fn lambda_returns_keeps_negative_rewards_negative() {
        let reward = vec![vec![-1.0], vec![-1.0]];
        let cont = vec![vec![1.0], vec![1.0]];
        let value = vec![vec![0.0], vec![0.0]];
        let g = lambda_returns(&reward, &cont, &value, &[0.0], 0.5, 1.0, 1.0);
        assert_eq!(g, vec![vec![-1.5], vec![-1.0]]);
    }

    // The clip binds SYMMETRICALLY at ±1/(1-γ) (= ±2 at γ=0.5): a runaway world-model reward is
    // truncated on both sides, so the critic can't chase an unbounded value in either direction.
    #[test]
    fn lambda_returns_clamps_both_signs_at_the_magnitude_cap() {
        let reward = vec![vec![-10.0, 10.0]];
        let cont = vec![vec![1.0, 1.0]];
        let value = vec![vec![0.0, 0.0]];
        let g = lambda_returns(&reward, &cont, &value, &[0.0, 0.0], 0.5, 1.0, 1.0);
        assert_eq!(g, vec![vec![-2.0, 2.0]]);
    }

    // The cap scales with the environment's declared per-step bound: Taxi pays up to 20 per
    // step, so a unit cap would truncate its returns. At γ=0.5 a bound of 10 caps at ±20, and an
    // undeclared (infinite) or meaningless (NaN, negative) bound leaves the recursion unclipped.
    #[test]
    fn lambda_returns_scale_the_cap_by_the_declared_reward_bound() {
        let reward = vec![vec![-100.0, 15.0, 100.0]];
        let cont = vec![vec![1.0; 3]];
        let value = vec![vec![0.0; 3]];
        let boot = [0.0; 3];
        assert_eq!(
            lambda_returns(&reward, &cont, &value, &boot, 0.5, 1.0, 10.0),
            vec![vec![-20.0, 15.0, 20.0]]
        );
        for bound in [f32::INFINITY, f32::NAN, -1.0] {
            assert_eq!(
                lambda_returns(&reward, &cont, &value, &boot, 0.5, 1.0, bound),
                vec![vec![-100.0, 15.0, 100.0]],
                "bound {bound}"
            );
        }
    }

    // `1/(1-γ)` is only a bound for γ in `[0, 1)`; at γ=1 it is infinite and above 1 it is
    // negative, which `f32::clamp` rejects (`min > max`) with a panic. A mis-specified discount
    // must fall through unbounded rather than abort the run inside the return helper.
    #[test]
    fn lambda_returns_tolerates_a_discount_outside_zero_one() {
        let reward = vec![vec![-1.0]];
        let cont = vec![vec![1.0]];
        let value = vec![vec![0.0]];
        assert_eq!(
            lambda_returns(&reward, &cont, &value, &[0.0], 1.5, 1.0, 1.0),
            vec![vec![-1.0]]
        );
        assert_eq!(
            lambda_returns(&reward, &cont, &value, &[0.0], 1.0, 1.0, 1.0),
            vec![vec![-1.0]]
        );
    }

    // At γ=λ=1 with no episode boundary, GAE reduces to the Monte-Carlo advantage:
    // return_k = Σ future rewards + bootstrap, advantage_k = return_k - V(s_k).
    #[test]
    fn gae_reduces_to_monte_carlo_at_lambda_one() {
        let reward = vec![vec![1.0], vec![1.0]];
        let value = vec![vec![0.5], vec![0.5]];
        let boundary = vec![vec![Boundary::Ongoing], vec![Boundary::Ongoing]];
        let AdvantageEstimates {
            advantages: adv,
            returns: ret,
        } = gae(&reward, &value, &boundary, &[0.0], 1.0, 1.0);
        // return[0]=r0+r1+boot=2, return[1]=r1+boot=1; adv=return-value.
        assert_eq!(ret, vec![vec![2.0], vec![1.0]]);
        assert_eq!(adv, vec![vec![1.5], vec![0.5]]);
    }

    // A termination at step 0 must stop the return there — no value leaks back across the boundary.
    #[test]
    fn gae_done_zeroes_bootstrap_across_boundary() {
        let reward = vec![vec![1.0], vec![1.0]];
        let value = vec![vec![0.5], vec![0.5]];
        let boundary = vec![vec![Boundary::Terminated], vec![Boundary::Ongoing]];
        let AdvantageEstimates {
            advantages: adv,
            returns: ret,
        } = gae(&reward, &value, &boundary, &[0.0], 1.0, 1.0);
        // terminated[0] => return[0]=r0=1 (no bootstrap past the boundary); return[1]=r1=1.
        assert_eq!(ret, vec![vec![1.0], vec![1.0]]);
        assert_eq!(adv, vec![vec![0.5], vec![0.5]]);
    }

    // The convention this module pins for a TIME-LIMIT cut, which a single `done` boolean could not
    // express: a truncation keeps the one-step `γ·V(s_final)` bootstrap (the episode was cut for
    // bookkeeping — `s_final` is an ordinary state) while still cutting the λ recursion (the rollout
    // autoresets, so nothing past the cut belongs to this episode). Same fixture as the termination
    // test above, so the two differ ONLY in the boundary kind: γ=1, λ=1, V(s_final)=10 =>
    // return[0] = r0 + V(s_final) = 11 (vs 1 when terminated), and return[1] = r1 = 1 is untouched
    // because the λ recursion was cut either way.
    #[test]
    fn gae_truncation_keeps_the_bootstrap_but_still_cuts_the_recursion() {
        let reward = vec![vec![1.0], vec![1.0]];
        let value = vec![vec![0.5], vec![0.5]];
        let boundary = vec![vec![Boundary::Truncated(10.0)], vec![Boundary::Ongoing]];
        let AdvantageEstimates {
            advantages: adv,
            returns: ret,
        } = gae(&reward, &value, &boundary, &[0.0], 1.0, 1.0);
        assert_eq!(ret, vec![vec![11.0], vec![1.0]]);
        assert_eq!(adv, vec![vec![10.5], vec![0.5]]);
    }

    // Returns-to-go must reset at an episode boundary (`first[t+1]==1`) and at the horizon end,
    // never summing a return across a boundary. One lane, γ=1, rewards [1,1,1], fresh episode at t=2.
    #[test]
    fn discounted_returns_to_go_resets_at_boundary() {
        let reward = vec![vec![1.0], vec![1.0], vec![1.0]];
        let first = vec![vec![0u32], vec![0], vec![1]];
        let g = discounted_returns_to_go(&reward, &first, 1.0);
        // t=2: horizon end => g=r2=1. t=1: next is `first` => reset, g=r1=1. t=0: g=r0+g1=2.
        assert_eq!(g, vec![vec![2.0], vec![1.0], vec![1.0]]);
    }

    // The CPU REINFORCE episode return shares the one recursion: it must match a plain backward
    // loop bit for bit, signed zeros included.
    #[test]
    fn episode_returns_to_go_is_bit_identical_to_the_hand_rolled_loop() {
        let rewards = [1.0f32, -0.5, 2.25, -3.0, 0.125, -1.75, 0.5, -0.0, 0.0, -0.0];
        let gamma = 0.99f32;
        let mut hand_rolled = vec![0.0f32; rewards.len()];
        let mut g = 0.0f32;
        for t in (0..rewards.len()).rev() {
            g = rewards[t] + gamma * g;
            hand_rolled[t] = g;
        }
        let shared = episode_returns_to_go(&rewards, gamma);
        for t in 0..rewards.len() {
            assert_eq!(shared[t].to_bits(), hand_rolled[t].to_bits(), "t = {t}");
        }
        assert!(episode_returns_to_go(&[], gamma).is_empty());
    }
}
