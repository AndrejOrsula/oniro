//! DQN **learner state**: the online Q-net, the frozen target net, the Adam moments, and the
//! Double-DQN + Huber update that consumes them.
//!
//! **This family's shared axis is VECTOR-against-PIXEL, not CPU-against-resident.** DQN has no
//! CPU module at all; it has two resident implementations — the state-vector trainer in
//! [`crate::wedge::dqn`] over `PolicyNet`, and the pixel trainer in [`crate::wedge::pixel`] over
//! `PixelNet`, each with a `TransitionReplay` of its observation rank. This module provides the
//! single implementation of the DQN update rule serving both faces: the state-vector trainer
//! (native adapter, browser adapter, and the typed discrete env table's `dqn_run` column) and the
//! pixel trainer (its direct entries plus checkpointing run). The boundary is pinned by
//! `tests/dqn_learner.rs`.
//!
//! **Generic over the NET, with no new trait.** [`DqnLearner`] is parameterised by `N` under
//! burn's own module bounds ([`Module`] plus [`ModuleSnapshot`]), which is all
//! the optimiser step, the gradient computation, the target clone and the two persistence helpers
//! need. The two pieces that differ per face — how the net is built and how a Q read is spelled
//! on it — arrive as ordinary function arguments.
//!
//! The observation RANK is the only other difference and it travels as a const parameter on the
//! two methods that touch a batch: the state-vector face is `D = 2` (`[batch, obs_dim]`), the pixel
//! face is `D = 4` (`[batch, k·C, H, W]`). Both faces' replays already expose the identical
//! `sample(idx) -> (s, a, r, s2, d)` shape, so the storage difference vanishes at the boundary as
//! [`Transitions`].
//!
//! [`Module`]: burn::module::Module
//! [`Transitions`]: crate::wedge::dqn::learner::Transitions
//!
//! The online net is an `Option` because burn's optimiser step CONSUMES the module and hands back
//! the new one; it is `Some` at every observable point (between updates), which is what the
//! `expect` below asserts.
//!
//! Architecture across modules:
//!
//! * **Collection.** Both faces keep their own rollout: the env, the device replay, the frame
//!   stack, the bridge reads and the push. This module shares the ε-greedy exploration POLICY
//!   ([`epsilon_greedy_actions`]), because the schedule produces ε and the policy spends it.
//! * **Evaluation.** `exec::greedy_mean_return` (state-vector, awaited/batched, wasm-safe) and
//!   `greedy_episode_returns_pixel` (pixel, and shared with the reinforce-pixel evaluator) stay in
//!   their files; the pixel evaluator is not DQN-exclusive.
//! * **The replays.** Both faces store `TransitionReplay` rows (state vectors or frame stacks) and
//!   build each step's `done` mask with the one `transition_done` rule before pushing it.
//! * **The public family config** stays in [`crate::wedge::dqn`]; it maps onto [`DqnHyper`]
//!   through the `hyper` mapper declared beside it, and this module never names the public type
//!   at all.
//!
//! Replay capacity is checked once before the update loop because the replay is not modified
//! during the updates.

use crate::SchedulePoint;
use burn::module::Module;
use burn::optim::{AdamConfig, GradientsParams, ModuleOptimizer};
use burn::store::ModuleSnapshot;
use burn::tensor::{Distribution, Int, Tensor};
use rand::rngs::StdRng;
use std::path::Path;

use crate::run_metadata::WriteDirectory;
use crate::toolkit::backend::Device;
use crate::wedge;
use crate::wedge::EPS_FLOOR;

/// The Adam state over one Q-net.
type QOptim = ModuleOptimizer;

/// The invariant both `expect`s below assert: burn's optimiser step is the only thing that ever
/// takes the online net out, and it puts the stepped one straight back.
const NET_PRESENT: &str = "the online Q-net is present between updates";

/// One sampled minibatch of transitions from either resident replay. The observation pair has
/// the face's own rank `D`; the remaining columns are flat.
pub(crate) struct Transitions<const D: usize> {
    pub(crate) observation: Tensor<D>,
    pub(crate) action: Tensor<1, Int>,
    pub(crate) reward: Tensor<1>,
    pub(crate) next_observation: Tensor<D>,
    pub(crate) done: Tensor<1>,
}

/// The immutable DQN learner knobs, as ONE value.
///
/// These scalars are fixed for the whole run, so they are data, not a config the learner keeps
/// re-querying: the family config maps onto this record at exactly one point — the `hyper` mapper
/// declared beside it in [`crate::wedge::dqn`] — and the record is what travels. The learner never
/// names the public config type at all, which is what the boundary test pins.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DqnHyper {
    /// Total training iterations — the DENOMINATOR of the ε-decay schedule, not a loop bound the
    /// learner runs (each face still owns its own iteration loop).
    pub(crate) iterations: usize,
    /// ε-greedy exploration probability at iteration 0; decays linearly to
    /// [`crate::wedge::EPS_FLOOR`].
    pub(crate) epsilon: f32,
    /// Discount factor in the TD target.
    pub(crate) gamma: f32,
    /// Adam learning rate.
    pub(crate) learning_rate: f64,
    /// FIXED minibatch size for the TD update — independent of the collection width.
    pub(crate) batch_size: usize,
    /// Gradient updates per iteration.
    pub(crate) updates_per_iter: usize,
    /// Iterations between hard target-network syncs.
    pub(crate) target_update_every: usize,
    /// The ε schedule's span across resumed runs; `None` decays over `iterations` from 0.
    pub(crate) schedule: Option<crate::ScheduleSpan>,
}

impl DqnHyper {
    /// [`DqnLearner::epsilon_at`]'s schedule, which reads only these knobs.
    #[must_use]
    fn scheduled_epsilon(&self, iteration: usize) -> f32 {
        let SchedulePoint {
            position: iteration,
            horizon: iterations,
        } = match self.schedule {
            Some(span) => span.at(iteration),
            None => SchedulePoint::new(iteration, self.iterations),
        };
        epsilon_for_iteration(self.epsilon, iterations, iteration)
    }
}

/// The mutable DQN learner: the online Q-net, its frozen target copy, the Adam moments, and the
/// immutable knobs the update rule reads.
///
/// `N` is the face's Q-net — `toolkit::nets::PolicyNet` for the state-vector resident,
/// `wedge::pixel::PixelNet` for the pixel resident. The bounds are burn's own: no trait is declared
/// here.
pub(crate) struct DqnLearner<N: Module> {
    /// The ONLINE Q-net, trained every step. `Option` only because `Optimizer::step` consumes it.
    qnet: Option<N>,
    /// The frozen TARGET net that evaluates the online net's chosen a' — a hard copy taken every
    /// `target_update_every` iterations, which is what keeps the Double-DQN target from chasing
    /// itself.
    target: N,
    optim: QOptim,
    hyper: DqnHyper,
}

impl<N> DqnLearner<N>
where
    N: Module + ModuleSnapshot,
{
    /// Build the Q-net on `device`, its fresh Adam state, and — after any warm `resume` — the
    /// target copy.
    ///
    /// The order (net -> optimiser -> optional full-state resume -> target clone) is
    /// load-bearing twice over. The net draws from the PROCESS-GLOBAL init RNG, so
    /// callers seed the backend immediately before constructing and anything inserted between the
    /// draws shifts the stream; and the target must clone the RESUMED weights, not the freshly
    /// initialised ones, or a warm-started run would begin with a cold target.
    ///
    /// `build_net` is the one per-face piece: the state-vector face builds
    /// `PolicyNet::new(obs_dim, hidden, n_actions, …)` from its env type's validated metadata, the
    /// pixel face builds `PixelNet::new(c, h, w, n_actions, hidden, …)` from its render dims. It
    /// arrives as an ordinary argument rather than a trait method.
    pub(crate) fn try_new(
        hyper: &DqnHyper,
        device: &Device,
        resume: Option<&Path>,
        build_net: impl FnOnce(&Device) -> N,
    ) -> crate::Result<Self> {
        let mut qnet = build_net(device);
        let mut optim = AdamConfig::new().init();
        if let Some(dir) = resume {
            (qnet, optim) = wedge::load_full_state(qnet, optim, &dir.join("checkpoints"))?;
        }
        let target = qnet.clone();
        Ok(Self {
            qnet: Some(qnet),
            target,
            optim,
            hyper: *hyper,
        })
    }

    /// The online net's INFERENCE copy (`valid()`, off-tape) — what a face's ε-greedy collection
    /// read and its greedy evaluator take.
    ///
    /// Handed out per call rather than kept, because the online net is REPLACED by every optimiser
    /// step; both faces hoist one of these per iteration, before collection.
    #[must_use]
    pub(crate) fn online_valid(&self) -> N {
        self.qnet.as_ref().expect(NET_PRESENT).valid()
    }

    /// ε for `iteration`: a linear decay from [`DqnHyper::epsilon`] to
    /// [`crate::wedge::EPS_FLOOR`] across the whole run, or across a [`DqnHyper::schedule`] span at
    /// its offset plus `iteration`. A start at or below the floor never rises toward it: ε stays
    /// at the configured start.
    #[must_use]
    pub(crate) fn epsilon_at(&self, iteration: usize) -> f32 {
        self.hyper.scheduled_epsilon(iteration)
    }

    /// `updates_per_iter` FIXED-minibatch TD steps, once the replay holds a full batch — the whole
    /// per-iteration update schedule, so the cost stays independent of the collection width.
    ///
    /// `filled` is the replay's populated slot count, read once by the caller. The readiness check
    /// and every index draw use the same value, since nothing pushes to the replay between them. The remaining three arguments are the per-face pieces:
    ///
    /// * `sample` draws the minibatch out of the face's own replay and returns it as
    ///   [`Transitions`], so no storage trait is needed.
    /// * `q_train` reads Q ON-TAPE from the autodiff net (the only read the gradient flows
    ///   through).
    /// * `q_infer` reads Q OFF-TAPE from an inference net — used twice per step, once on the online
    ///   net to pick a' and once on the target net to evaluate it.
    ///
    /// The host RNG is touched here and only here: `batch_size` replay indices per update, drawn
    /// update by update.
    #[expect(
        clippy::cast_possible_wrap,
        reason = "Each `0..filled` replay draw becomes a Burn `Int` for the resident gather; the per-sample update loop uses the backend's i32 index representation."
    )]
    pub(crate) fn run_updates<const D: usize>(
        &mut self,
        filled: usize,
        rng: &mut StdRng,
        device: &Device,
        sample: impl Fn(Tensor<1, Int>) -> Transitions<D>,
        q_train: impl Fn(&N, Tensor<D>) -> Tensor<2>,
        q_infer: impl Fn(&N, Tensor<D>) -> Tensor<2>,
    ) {
        use rand::RngExt;
        if filled < self.hyper.batch_size {
            return;
        }
        let b = self.hyper.batch_size;
        for _ in 0..self.hyper.updates_per_iter {
            let idx: Vec<i32> = (0..b).map(|_| rng.random_range(0..filled) as i32).collect();
            let idx_t = Tensor::<1, Int>::from_ints(idx.as_slice(), device);
            self.update_step(sample(idx_t), &q_train, &q_infer);
        }
    }

    /// ONE Double-DQN + Huber TD step over a sampled minibatch, followed by the Adam step.
    ///
    /// Double-DQN target: the ONLINE net picks a', the TARGET net evaluates it — cuts the Q
    /// overestimation that makes vanilla DQN oscillate. Constant (no grad). `argmax(1)` keeps the
    /// reduced dim, so `next_action` is `[b, 1]` — the shape `gather` wants. The loss is Huber
    /// (smooth-L1), robust to the large TD errors DQN produces, which plain MSE would let explode.
    fn update_step<const D: usize>(
        &mut self,
        batch: Transitions<D>,
        q_train: &impl Fn(&N, Tensor<D>) -> Tensor<2>,
        q_infer: &impl Fn(&N, Tensor<D>) -> Tensor<2>,
    ) {
        let Transitions {
            observation,
            action,
            reward,
            next_observation,
            done,
        } = batch;
        let b = self.hyper.batch_size;
        let qnet = self.qnet.take().expect(NET_PRESENT);

        let q_all = q_train(&qnet, Tensor::from_inner(observation));
        let action_index = Tensor::<1, Int>::from_inner(action).reshape([b, 1]);
        let q_sa = q_all.gather(1, action_index).reshape([b]);

        let next_action = q_infer(&qnet.valid(), next_observation.clone()).argmax(1);
        let max_next = q_infer(&self.target.valid(), next_observation)
            .gather(1, next_action)
            .reshape([b]);
        let one_minus_d = done.neg().add_scalar(1.0);
        let target_val = reward + max_next.mul_scalar(self.hyper.gamma) * one_minus_d;
        let target_b = Tensor::<1>::from_inner(target_val);

        let td = q_sa - target_b;
        let abs = td.clone().abs();
        let quadratic = (td.clone() * td).mul_scalar(0.5);
        let linear = abs.clone().sub_scalar(0.5);
        let loss = quadratic.mask_where(abs.greater_elem(1.0), linear).mean();

        let gradients = loss.backward();
        let gradients = GradientsParams::from_grads(gradients, &qnet);
        self.qnet = Some(self.optim.step(self.hyper.learning_rate, qnet, gradients));
    }

    /// The HARD target-network sync: after iteration `i` completes, copy the online net onto the
    /// target every `target_update_every` iterations.
    ///
    /// `is_multiple_of` is `false` for a ZERO divisor where `%` would panic; both faces validate
    /// `target_update_every` into `1..=1_000_000` before the learner is built
    /// (`resident.dqn.target_update_every` / `resident.dqn_pixel.target_update_every`), so zero
    /// never reaches it.
    pub(crate) fn sync_target_if_due(&mut self, iteration: usize) {
        if (iteration + 1).is_multiple_of(self.hyper.target_update_every) {
            self.target = self.qnet.as_ref().expect(NET_PRESENT).clone();
        }
    }

    /// End-of-run persistence: the portable inference artefact plus the id-preserving record and
    /// the Adam moments a warm [`Self::try_new`] resume needs. Returns the saved filenames (empty
    /// when `ckpt_dir` is `None`, which is how the browser adapter writes nothing).
    pub(crate) fn save(mut self, ckpt_dir: Option<&WriteDirectory>) -> crate::Result<Vec<String>> {
        let qnet = self.qnet.take().expect(NET_PRESENT);
        wedge::save_full_state(qnet, &self.optim, ckpt_dir)
    }
}

#[must_use]
fn epsilon_for_iteration(start: f32, iterations: usize, iteration: usize) -> f32 {
    if start <= EPS_FLOOR {
        return start;
    }
    let Some(last) = iterations.checked_sub(1) else {
        return EPS_FLOOR;
    };
    if last == 0 {
        return EPS_FLOOR;
    }
    if iteration == 0 {
        return start;
    }
    if iteration >= last {
        return EPS_FLOOR;
    }
    let progress = iteration as f32 / last as f32;
    start + (EPS_FLOOR - start) * progress
}

/// The ε-greedy exploration POLICY: with probability ε per lane take a uniformly random action,
/// otherwise the greedy `argmax`.
///
/// Takes the Q values the caller's own net produced, so it names no net type and needs no rank —
/// and it sizes the exploration draw from `q`'s own width rather than from a separately supplied
/// action count (a shape that cannot disagree with the net beats one that merely happens to match
/// the env metadata).
///
/// Everything runs on-device: `Tensor::random` draws from the backend's seeded stream, so no host
/// RNG is touched and residency is preserved. The draw order — greedy `argmax` (no RNG), then the
/// exploration pick, then the coin — is load-bearing for bit-exactness.
#[must_use]
pub(crate) fn epsilon_greedy_actions(q: Tensor<2>, eps: f32, device: &Device) -> Tensor<2, Int> {
    let [n, n_actions] = q.dims();
    let greedy = q.argmax(1);
    let explore_pick =
        Tensor::<2>::random([n, n_actions], Distribution::Uniform(0.0, 1.0), device).argmax(1);
    let coin = Tensor::<2>::random([n, 1], Distribution::Uniform(0.0, 1.0), device).lower_elem(eps);
    greedy.mask_where(coin, explore_pick)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// resident DQN restarts `iteration` at 0 on resume, so a chain of segments carrying
    /// one `[run] schedule_steps` span must still walk ε exactly as one unsegmented run does.
    #[test]
    fn a_segment_chain_on_one_schedule_span_matches_the_unsegmented_epsilon() {
        let (total, segment) = (12, 4);
        let hyper = |iterations, schedule| DqnHyper {
            iterations,
            epsilon: 0.9,
            gamma: 0.99,
            learning_rate: 1e-3,
            batch_size: 8,
            updates_per_iter: 1,
            target_update_every: 1,
            schedule,
        };
        let whole: Vec<u32> = (0..total)
            .map(|iteration| hyper(total, None).scheduled_epsilon(iteration).to_bits())
            .collect();
        let chain = |spanned: bool| -> Vec<u32> {
            (0..total)
                .step_by(segment)
                .flat_map(|offset| {
                    let schedule = spanned.then_some(crate::ScheduleSpan {
                        offset,
                        horizon: total,
                    });
                    (0..segment).map(move |iteration| {
                        hyper(segment, schedule)
                            .scheduled_epsilon(iteration)
                            .to_bits()
                    })
                })
                .collect()
        };
        assert_eq!(chain(true), whole);
        assert_ne!(
            chain(false),
            whole,
            "without a schedule span, each resumed segment restarts its schedule"
        );
    }

    #[test]
    fn epsilon_schedule_hits_executed_endpoints_and_stays_bounded() {
        let start = 0.9;
        assert_eq!(epsilon_for_iteration(start, 1, 0), EPS_FLOOR);

        assert_eq!(epsilon_for_iteration(start, 2, 0), start);
        assert_eq!(epsilon_for_iteration(start, 2, 1), EPS_FLOOR);

        let iterations = 200;
        let values: Vec<f32> = (0..iterations)
            .map(|iteration| epsilon_for_iteration(start, iterations, iteration))
            .collect();
        assert_eq!(values[0], start);
        assert!((values[iterations - 1] - EPS_FLOOR).abs() <= f32::EPSILON);
        assert!(values.windows(2).all(|pair| pair[1] <= pair[0]));
        assert!(
            values
                .iter()
                .all(|value| *value >= EPS_FLOOR && *value <= start)
        );
    }

    #[test]
    fn epsilon_below_the_floor_never_rises() {
        for start in [0.0, 0.01, EPS_FLOOR] {
            for (iterations, iteration) in [(1, 0), (2, 1), (200, 100), (200, 199)] {
                assert_eq!(
                    epsilon_for_iteration(start, iterations, iteration),
                    start,
                    "start {start}, iteration {iteration} of {iterations}"
                );
            }
        }
    }
}
