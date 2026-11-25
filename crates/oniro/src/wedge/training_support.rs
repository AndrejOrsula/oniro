use crate::toolkit::backend::Device;
use crate::toolkit::returns;
use crate::toolkit::returns::Boundary;
use burn::tensor::{Int, Tensor, activation};

/// Exploration floor the ε-greedy schedule decays to.
pub(super) const EPS_FLOOR: f32 = 0.02;

/// The alive-prefix mask of a sampled replay window, `[rows, 1]`, shared by the resident TD-MPC2
/// and Dreamer updates. A row stays alive until and including its first boundary (a real terminal
/// or an autoreset start); the autoreset step itself is invalid, since it is a spurious
/// cross-episode edge, matching the CPU window semantics.
pub(crate) struct AlivePrefix(Tensor<2>);

impl AlivePrefix {
    /// Every row alive.
    pub(crate) fn new(rows: usize, device: &Device) -> Self {
        Self(Tensor::ones([rows, 1], device))
    }

    /// `valid[k] = alive[k] * (1 - first[k])`, detached.
    #[must_use]
    pub(crate) fn valid(&self, first_k: &Tensor<2>) -> Tensor<2> {
        (self.0.clone() * (first_k.clone().neg().add_scalar(1.0))).detach()
    }

    /// Close the prefix past step `k`: a boundary, `clamp(terminated[k] + first[k], 0, 1)`, ends
    /// the episode, so every later step is masked.
    pub(crate) fn advance(self, term_k: Tensor<2>, first_k: Tensor<2>) -> Self {
        let boundary = (term_k + first_k).clamp(0.0, 1.0);
        Self(self.0 * (boundary.neg().add_scalar(1.0)))
    }
}

/// The REINFORCE policy-gradient loss both resident REINFORCE bodies minimise over their trained
/// rows: `-mean(log pi(a | s) * G)` from the policy logits `[b, actions]`, the taken actions
/// `[b, 1]` and the normalized returns `[b]`.
#[must_use]
pub(super) fn reinforce_policy_loss(
    logits: Tensor<2>,
    actions: Tensor<2, Int>,
    returns: Tensor<1>,
) -> Tensor<1> {
    let [b] = returns.dims();
    let log_probabilities = activation::log_softmax(logits, 1);
    let chosen = log_probabilities.gather(1, actions).reshape([b]);
    (chosen * returns).mean().neg()
}

/// The flat rows of a `[steps][N]` rollout an on-policy update may train on — every row EXCEPT the
/// autoreset launches — in the t-major order the resident trainers flatten into (`row = t*N + lane`).
///
/// The resident kernels autoreset on the launch AFTER a terminal: that launch DISCARDS the submitted
/// action and emits `reward = 0`, `first = 1`, while the obs recorded for the row was captured BEFORE
/// it. A `first == 1` row is therefore `(the finished episode's TERMINAL obs, an action the env never
/// executed, r = 0)` — not a transition at all — and the return helpers credit it with the NEXT
/// episode's return (`discounted_returns_to_go` zeroes its running return on `first[t+1]`, not
/// `first[t]`; `gae` gives it `γ·V(fresh init) - V(terminal)`). The model-based residents delete the
/// same row on-device ([`AlivePrefix::valid`], used by [`crate::wedge::dreamer`] and
/// [`crate::wedge::tdmpc2`]); the
/// on-policy ones drop it here, host-side, before it can reach a loss.
#[must_use]
pub(super) fn training_rows(first: &[Vec<u32>], n: usize, steps: usize) -> Vec<usize> {
    let mut rows = Vec::with_capacity(steps * n);
    let timesteps = first.iter().enumerate().take(steps);
    for (t, step) in timesteps {
        let lanes = step.iter().enumerate().take(n);
        for (lane, &flag) in lanes {
            if flag == 0 {
                rows.push(t * n + lane);
            }
        }
    }
    rows
}

/// [`training_rows`] for one PPO window, together with the advantage normalisation those rows — and
/// ONLY those rows — may see. `adv` is the flat `[steps·N]` GAE advantage in the same t-major order;
/// it is standardised IN PLACE across the returned rows, while every dropped autoreset row keeps its
/// raw value (no consumer reads it again).
///
/// Normalising the whole flat vector would let rows the update never trains on shift and rescale
/// every row it does: an autoreset row's advantage is `γ·V(fresh init) − V(terminal)`, an arbitrary
/// number with no transition behind it, and one such row per episode boundary is ~5% of a CartPole
/// window. The four resident PPO limbs (native + browser × discrete + continuous) share this one
/// helper rather than four copies of the same six lines, so their masks cannot drift apart.
pub(super) fn training_rows_normalized_adv(
    adv: &mut [f32],
    first: &[Vec<u32>],
    n: usize,
    steps: usize,
) -> Vec<usize> {
    let rows = training_rows(first, n, steps);
    let mut adv_rows: Vec<f32> = rows.iter().map(|&r| adv[r]).collect();
    returns::normalize_in_place(&mut adv_rows);
    for (&r, a) in rows.iter().zip(&adv_rows) {
        adv[r] = *a;
    }
    rows
}

/// The `[steps][N]` [`Boundary`] grid [`gae`](crate::toolkit::returns::gae) wants, read from a
/// rollout's OWN `terminated` column.
///
/// The resident kernels commit each step's `terminated` as the NEXT launch's autoreset trigger, so
/// `terminated[t] == 1` and `first[t+1] == 1` carry the same information — except on the horizon
/// step, whose `first[steps]` is never collected. Inferring the mask from the next step's reset flag
/// would force `done[steps-1]` false for EVERY lane, and since the kernel autoresets only on the
/// following launch, the bootstrap `gae` adds for a lane that terminated exactly there would be
/// `γ·V(terminal state)` instead of 0. The env's own column is defined at every `t`.
///
/// Every boundary the device reports arrives on that ONE column, and this DISCRETE-only variant takes
/// each as an ABSORBING [`Boundary::Terminated`]. That is exact for the discrete residents — resident
/// CartPole never truncates, its 500-step cap living in the host `TimeLimit` wrapper, so its flag is
/// always a real pole drop. The CONTINUOUS residents report their step cap on the SEPARATE
/// `truncated` channel, a boundary this variant would never see at all, and so must use
/// [`boundaries_from_terminated_continuous`] instead.
#[must_use]
pub(super) fn boundaries_from_terminated(
    term: &[Vec<u32>],
    n: usize,
    steps: usize,
) -> Vec<Vec<Boundary>> {
    (0..steps)
        .map(|t| {
            (0..n)
                .map(|lane| {
                    if term[t][lane] == 1 {
                        Boundary::Terminated
                    } else {
                        Boundary::Ongoing
                    }
                })
                .collect()
        })
        .collect()
}

/// [`boundaries_from_terminated`] for the CONTINUOUS residents, whose time limit arrives on its OWN
/// device channel: it keeps the ABSORBING terminations absorbing and turns the time-limit
/// TRUNCATIONS into bootstrapping boundaries, so a capped step keeps GAE's `γ·V(s_final)` instead of
/// being regressed onto the bare truncated return. Without the split the GPU tier would carry the
/// truncation bias the CPU collector avoids, and worse: resident Pendulum has NO terminal state at
/// all — every boundary it can report is its `sc >= 200` cap — so all of them would be
/// mis-labelled absorbing.
///
/// The two columns come straight from the transition's typed
/// [`gymnasium::envs::DeviceStep`] channels — `terminated` (`step_terminated_handle`, u32) and
/// `truncated` ([`crate::wedge::bridge::step_truncated`], bridged and exported as 0/1
/// floats). They are mutually exclusive for every resident continuous env (Pendulum and PointMass
/// hard-zero `terminated`; MountainCarContinuous classifies a done lane as goal XOR cap), and the
/// ordering below states the tie-break anyway: a step flagged BOTH is an absorbing terminal, matching
/// the convention that a coincident goal and cap is a true termination. This
/// avoids a host-mirrored per-lane step counter that would re-derive the cap from `first`.
///
/// `V(s_final)` is simply `value[t + 1]`: the kernel autoresets one launch LATE, so row `t + 1` still
/// holds the finished episode's final obs (which is why [`training_rows`] drops it from the trained
/// rows — the action there was discarded — while its critic value stays perfectly usable), and the
/// post-rollout `bootstrap` holds it for the horizon step. A truncation's `δ` is therefore identical
/// to an ongoing step's; what actually differs is the λ carry, which is cut all the same because the
/// next row belongs to a fresh episode.
#[must_use]
pub(super) fn boundaries_from_terminated_continuous(
    terminated: &[Vec<u32>],
    truncated: &[Vec<f32>],
    value: &[Vec<f32>],
    bootstrap: &[f32],
    n: usize,
    steps: usize,
) -> Vec<Vec<Boundary>> {
    (0..steps)
        .map(|t| {
            let v_next = if t + 1 < steps {
                &value[t + 1]
            } else {
                bootstrap
            };
            (0..n)
                .map(|lane| {
                    if terminated[t][lane] != 0 {
                        Boundary::Terminated
                    } else if truncated[t][lane] != 0.0 {
                        Boundary::Truncated(v_next[lane])
                    } else {
                        Boundary::Ongoing
                    }
                })
                .collect()
        })
        .collect()
}
