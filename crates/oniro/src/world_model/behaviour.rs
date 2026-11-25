//! Behaviour-learning losses: build start states for imagination, `behaviour_losses` (+ its `wedge`
//! async twin) and the decode/critic helpers they share.

use super::DreamerHyper;
use burn::tensor::{Distribution, Int, Tensor, TensorData, activation};
use rand::RngExt;
use rand::rngs::StdRng;
use world_model::unstable::Twohot;

use crate::toolkit::backend::Device;
use crate::toolkit::nets::{Actor, Critic};
use crate::toolkit::replay::EpisodeData;
use crate::toolkit::rssm::{Rssm, RssmConfig};
use crate::toolkit::{backend, distributions, returns};
#[cfg(test)]
use std::cell::Cell;
#[cfg(feature = "wedge")]
use std::fmt::Debug;

/// The blocks [`PackedBehaviourReads`] packs: the value, reward and continuation traces and the
/// bootstrap.
const BEHAVIOUR_PACKED_BLOCKS: usize = 4;
const DISCRETE_BEHAVIOUR_HOST_TRANSFERS: usize = 1;

fn trace_discrete_behaviour_transfers(mode: &'static str, horizon: usize, batch: usize) {
    tracing::trace!(
        target: "oniro::dreamer",
        mode,
        horizon,
        batch,
        host_transfers = DISCRETE_BEHAVIOUR_HOST_TRANSFERS,
        packed_blocks = BEHAVIOUR_PACKED_BLOCKS,
        "discrete imagination host-transfer profile"
    );
}

#[cfg(test)]
thread_local! {
    static FORCE_NON_FINITE_RETURN: Cell<bool> = const { Cell::new(false) };
    static FORCE_NON_FINITE_OBJECTIVE: Cell<Option<BehaviourObjective>> = const { Cell::new(None) };
    static NON_FINITE_OBJECTIVE_REACHED: Cell<bool> = const { Cell::new(false) };
    static FINITE_IMAGINED_RETURNS_VALIDATED: Cell<bool> = const { Cell::new(false) };
    static FORCE_MEMBER_STOP: Cell<Option<ForcedMemberStop>> = const { Cell::new(None) };
}

/// The kind of stop [`with_forced_member_stop`] arms for the next non-lead population member.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ForcedMemberStop {
    /// Stop as if the member's objectives turned non-finite.
    NonFinite,
    /// Stop with a failure that is not divergence.
    Failed,
}

/// Run `run` with the next healthy non-lead population member's actor-critic round replaced by
/// `stop` (one shot), so a test can drive both outcomes of the population loop.
#[cfg(test)]
#[must_use]
pub(crate) fn with_forced_member_stop<T>(stop: ForcedMemberStop, run: impl FnOnce() -> T) -> T {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            FORCE_MEMBER_STOP.with(|armed| armed.set(None));
        }
    }

    FORCE_MEMBER_STOP.with(|armed| armed.set(Some(stop)));
    let _reset = Reset;
    run()
}

/// The stop a test armed for this non-lead member round, if any (taken once).
#[cfg(test)]
#[must_use]
pub(crate) fn take_forced_member_stop() -> Option<AcRoundStop> {
    FORCE_MEMBER_STOP.with(Cell::take).map(|stop| match stop {
        ForcedMemberStop::NonFinite => AcRoundStop::NonFinite(non_finite_imagined_return_error()),
        ForcedMemberStop::Failed => AcRoundStop::Failed(crate::OniroError::Component(
            "forced population member failure".to_string(),
        )),
    })
}

#[cfg(not(test))]
#[must_use]
pub(crate) const fn take_forced_member_stop() -> Option<AcRoundStop> {
    None
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BehaviourObjective {
    ActorLogProbability,
    LiveCriticPrediction,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ObjectiveFaultEvidence {
    pub(crate) injected: bool,
    pub(crate) finite_imagined_returns_validated: bool,
}

#[cfg(test)]
#[must_use]
pub(crate) fn with_forced_non_finite_return<T>(run: impl FnOnce() -> T) -> T {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            FORCE_NON_FINITE_RETURN.with(|flag| flag.set(false));
        }
    }

    FORCE_NON_FINITE_RETURN.with(|flag| flag.set(true));
    let _reset = Reset;
    run()
}

#[cfg(test)]
fn inject_non_finite_return(returns: &mut [Vec<f32>]) {
    FORCE_NON_FINITE_RETURN.with(|flag| {
        if flag.get() {
            returns[0][0] = f32::NAN;
        }
    });
}

#[cfg(not(test))]
const fn inject_non_finite_return(_returns: &mut [Vec<f32>]) {}

#[cfg(test)]
#[must_use]
pub(crate) fn with_forced_non_finite_objective<T>(
    objective: BehaviourObjective,
    run: impl FnOnce() -> T,
) -> (T, ObjectiveFaultEvidence) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            FORCE_NON_FINITE_OBJECTIVE.with(|fault| fault.set(None));
            NON_FINITE_OBJECTIVE_REACHED.with(|reached| reached.set(false));
            FINITE_IMAGINED_RETURNS_VALIDATED.with(|validated| validated.set(false));
        }
    }

    FORCE_NON_FINITE_OBJECTIVE.with(|fault| fault.set(Some(objective)));
    NON_FINITE_OBJECTIVE_REACHED.with(|reached| reached.set(false));
    FINITE_IMAGINED_RETURNS_VALIDATED.with(|validated| validated.set(false));
    let _reset = Reset;
    let result = run();
    let evidence = ObjectiveFaultEvidence {
        injected: NON_FINITE_OBJECTIVE_REACHED.with(Cell::get),
        finite_imagined_returns_validated: { FINITE_IMAGINED_RETURNS_VALIDATED.with(Cell::get) },
    };
    (result, evidence)
}

#[cfg(test)]
pub(crate) fn mark_finite_imagined_returns_validated() {
    FINITE_IMAGINED_RETURNS_VALIDATED.with(|validated| validated.set(true));
}

#[cfg(not(test))]
pub(crate) const fn mark_finite_imagined_returns_validated() {}

#[cfg(test)]
#[must_use]
pub(crate) fn inject_non_finite_actor_log_probability(value: Tensor<2>) -> Tensor<2> {
    inject_non_finite_objective(value, BehaviourObjective::ActorLogProbability)
}

#[cfg(test)]
#[must_use]
pub(crate) fn inject_non_finite_live_critic_prediction(value: Tensor<2>) -> Tensor<2> {
    inject_non_finite_objective(value, BehaviourObjective::LiveCriticPrediction)
}

#[cfg(test)]
#[must_use]
fn inject_non_finite_objective(value: Tensor<2>, objective: BehaviourObjective) -> Tensor<2> {
    let inject = FORCE_NON_FINITE_OBJECTIVE.with(|fault| fault.get() == Some(objective));
    if inject {
        NON_FINITE_OBJECTIVE_REACHED.with(|reached| reached.set(true));
        value.mul_scalar(f32::NAN)
    } else {
        value
    }
}

#[cfg(not(test))]
#[must_use]
pub(crate) const fn inject_non_finite_actor_log_probability(value: Tensor<2>) -> Tensor<2> {
    value
}

#[cfg(not(test))]
#[must_use]
pub(crate) const fn inject_non_finite_live_critic_prediction(value: Tensor<2>) -> Tensor<2> {
    value
}

/// Draw the `(episode, step)` replay coordinates [`sample_start_states`] roots its imagined
/// rollouts at: one uniform episode, then one uniform step inside it, per batch row, in that
/// order. Separate from [`sample_start_states`] so the RNG protocol is a NAMED contract a test can
/// replay against an identically-seeded clone (`imagination_roots_match_the_deployed_recurrent_
/// trajectory` does exactly that) instead of re-deriving `rand`'s internal draw count by hand.
pub(crate) fn sample_root_indices(
    episodes: &[EpisodeData],
    batch: usize,
    rng: &mut StdRng,
) -> Vec<(usize, usize)> {
    (0..batch)
        .map(|_| {
            let episode = rng.random_range(0..episodes.len());
            let step = rng.random_range(0..episodes[episode].len);
            (episode, step)
        })
        .collect()
}

/// Build start states for imagination by RECOVERING the recurrent state each sampled replay step
/// was actually reached in: draw `(episode, t)` per row, replay the `min(t, prefix)` steps before
/// `t` through encoder → posterior → GRU starting from `h = 0`, and read the root latent from the
/// posterior at `t` under that recovered `h`. Returned detached (imagination never trains the
/// model).
///
/// The `h_0 = 0` convention is correct for the start of an episode (see `toolkit::rssm`'s module
/// docs), but a mid-episode replay row has a recurrent state built by the preceding GRU steps.
/// [`Dreamer::act`](super::Dreamer::act) carries `h` through the episode, and the posterior
/// consumes `cat(h, enc(obs))`.
/// Replaying the prefix therefore recovers the deployed recurrent state and root latent; for
/// `t <= prefix`, returned `h` matches the state held by `Dreamer::act` at step `t`.
///
/// `prefix` bounds the replay depth and its cost (one batched encoder + posterior + GRU per unit of
/// depth, shared across the whole batch — rows are front-padded and masked so every row's last
/// replayed step lands on the same column). `prefix = 0` disables prefix replay: the loop below
/// does not execute and no extra device op is emitted. When `t > prefix` the root is a
/// depth-`prefix` state rather than the exact deployed one. `DreamerConfig::imag_root_prefix`
/// defaults to `0`, disabling prefix replay; a setting no deeper than a `[world_model] window`
/// reaches keeps every root inside the distribution `run_sequence` fits.
///
/// `unimix` is read off `config`, i.e. the SAME `(1-u)·softmax + u/classes` latent as each later
/// imagination step (`soft_latent_unimix` on the prior), as the world-model training recursion
/// (`run_sequence`) and as the acting path — including for every latent the prefix recursion feeds
/// back into the GRU, so the recovered `h` matches the acting path. Both discrete and continuous
/// callers use the config value, keeping the root distribution aligned with training.
pub(crate) fn sample_start_states(
    model: &Rssm,
    config: &RssmConfig,
    episodes: &[EpisodeData],
    batch: usize,
    prefix: usize,
    rng: &mut StdRng,
    device: &Device,
) -> (Tensor<2>, Tensor<2>) {
    let obs_dim = config.obs_dim;
    let n_actions = config.n_actions;
    let picks = sample_root_indices(episodes, batch, rng);

    // Root observations (the step each rollout starts AT) …
    let mut obs = vec![0.0f32; batch * obs_dim];
    for (i, &(episode, t)) in picks.iter().enumerate() {
        let source = &episodes[episode].observations;
        obs[i * obs_dim..i * obs_dim + obs_dim]
            .copy_from_slice(&source[t * obs_dim..t * obs_dim + obs_dim]);
    }
    let obs_t = Tensor::<2>::from_data(TensorData::new(obs, [batch, obs_dim]), device);

    // … and the prefix each row replays to reach it. `depth` is per row; `steps` is the batched
    // column count. Rows are FRONT-padded (a row is inactive for its first `steps - depth`
    // columns, where the mask holds `h` at zero), so every row's LAST column is its step `t - 1`.
    let depths: Vec<usize> = picks.iter().map(|&(_, t)| t.min(prefix)).collect();
    let steps = depths.iter().copied().max().unwrap_or(0);
    let mut h = Tensor::<2>::zeros([batch, config.hidden], device);
    if steps > 0 {
        let mut prefix_obs = vec![0.0f32; batch * steps * obs_dim];
        let mut prefix_act = vec![0.0f32; batch * steps * n_actions];
        let mut active = vec![0.0f32; batch * steps];
        let root_depths = picks.iter().zip(&depths).enumerate();
        for (i, (&(episode, t), &depth)) in root_depths {
            let source = &episodes[episode];
            for k in (steps - depth)..steps {
                let s = t + k - steps; // the absolute replay index of column `k` for row `i`
                let dst = i * steps + k;
                prefix_obs[dst * obs_dim..dst * obs_dim + obs_dim]
                    .copy_from_slice(&source.observations[s * obs_dim..s * obs_dim + obs_dim]);
                prefix_act[dst * n_actions..dst * n_actions + n_actions]
                    .copy_from_slice(&source.actions[s * n_actions..s * n_actions + n_actions]);
                active[dst] = 1.0;
            }
        }
        let prefix_obs =
            Tensor::<3>::from_data(TensorData::new(prefix_obs, [batch, steps, obs_dim]), device);
        let prefix_act = Tensor::<3>::from_data(
            TensorData::new(prefix_act, [batch, steps, n_actions]),
            device,
        );
        let active = Tensor::<2>::from_data(TensorData::new(active, [batch, steps]), device);
        for k in 0..steps {
            let obs_k = prefix_obs
                .clone()
                .slice([0..batch, k..k + 1, 0..obs_dim])
                .squeeze_dim::<2>(1);
            let act_k = prefix_act
                .clone()
                .slice([0..batch, k..k + 1, 0..n_actions])
                .squeeze_dim::<2>(1);
            let feature = model.encoder.forward(obs_k);
            let post = model
                .posterior
                .forward(Tensor::cat(vec![h.clone(), feature], 1))
                .reshape([batch, config.groups, config.classes]);
            let z = distributions::soft_latent_unimix(post, config.unimix);
            let advanced = model.gru.step(Tensor::cat(vec![z, act_k], 1), h.clone());
            // Hold `h` for rows whose prefix has not started yet and advance the rest. Those rows
            // still carry `h = 0`, so the `[batch, 1]` broadcast has the same result either way.
            // Detached per step: the root is detached anyway (imagination never trains the world
            // model), and this keeps the replay from accumulating an autodiff tape it never uses.
            let keep = active.clone().slice([0..batch, k..k + 1]);
            h = (advanced * keep.clone() + h * keep.neg().add_scalar(1.0)).detach();
        }
    }

    let feature = model.encoder.forward(obs_t);
    let post = model
        .posterior
        .forward(Tensor::cat(vec![h.clone(), feature], 1))
        .reshape([batch, config.groups, config.classes]);
    (
        h.detach(),
        distributions::soft_latent_unimix(post, config.unimix).detach(),
    )
}

/// Decode a critic head output to per-batch host values (used for the λ-return
/// targets + bootstrap, read from the EMA *target* critic): the raw `[batch,1]` for
/// the scalar head, or the two-hot expected value for the categorical head. The packed read's
/// test oracle.
#[cfg(test)]
pub(crate) fn decode_value_host(
    raw: Tensor<2>,
    twohot: Option<&Twohot>,
    batch: usize,
) -> crate::Result<Vec<f32>> {
    Ok(match twohot {
        None => backend::host_vec::<f32, _, _>(raw, "value")?,
        Some(codec) => {
            let bins = codec.bins();
            let probs = backend::host_vec::<f32, _, _>(activation::softmax(raw, 1), "value probs")?;
            (0..batch)
                .map(|b| codec.decode(&probs[b * bins..b * bins + bins]))
                .collect()
        }
    })
}

/// Bulk device→host transfer for the imagination traces: cat the per-step `[batch, 1]`
/// columns into one `[horizon * batch, 1]` tensor, pull it across in a SINGLE sync, and
/// split back into per-step `[batch]` rows. Replaces one host round-trip per imagined
/// step (each of which flushed the GPU pipeline).
pub(crate) fn sync_columns(cols: &[Tensor<2>], batch: usize) -> crate::Result<Vec<Vec<f32>>> {
    if cols.is_empty() {
        return Ok(Vec::new());
    }
    Ok(
        backend::host_vec::<f32, _, _>(Tensor::cat(cols.to_vec(), 0), "imagination trace")?
            .chunks(batch)
            .map(<[f32]>::to_vec)
            .collect(),
    )
}

/// Bulk value decode for the imagination rollout: cat the per-step raw critic outputs,
/// pull them across ONCE, then decode each step's `[batch, bins|1]` block to scalar
/// values host-side. The on-device values reach the host in a single sync rather than
/// one per imagined step; equivalent to [`decode_value_host`] applied per step. The packed read's
/// test oracle.
#[cfg(test)]
pub(crate) fn decode_value_batch(
    raws: &[Tensor<2>],
    twohot: Option<&Twohot>,
    batch: usize,
) -> crate::Result<Vec<Vec<f32>>> {
    Ok(match twohot {
        None => sync_columns(raws, batch)?,
        Some(codec) => {
            let bins = codec.bins();
            backend::host_vec::<f32, _, _>(
                activation::softmax(Tensor::cat(raws.to_vec(), 0), 1),
                "value probs",
            )?
            .chunks(bins)
            .map(|p| codec.decode(p))
            .collect::<Vec<f32>>()
            .chunks(batch)
            .map(<[f32]>::to_vec)
            .collect()
        }
    })
}

#[cfg(feature = "wedge")]
fn map_async_tensor_result<T, E: Debug>(result: Result<T, E>, operation: &str) -> crate::Result<T> {
    result.map_err(|error| {
        crate::OniroError::Component(format!(
            "Dreamer browser async tensor {operation} failed: {error:?}"
        ))
    })
}

/// An imagination's host-side traces, split back out of ONE packed device read: the decoded
/// value, reward and continuation traces (`[horizon][batch]` each) and the decoded bootstrap
/// (`[batch]`). Each is exactly what a separate read returns: the value and reward traces as
/// `decode_value_batch` with their codecs, the continuation trace as [`sync_columns`], and the
/// bootstrap as `decode_value_host`.
pub(crate) struct BehaviourReads {
    pub(crate) value: Vec<Vec<f32>>,
    pub(crate) reward: Vec<Vec<f32>>,
    pub(crate) cont: Vec<Vec<f32>>,
    pub(crate) boot: Vec<f32>,
}

/// The device side of [`BehaviourReads`]: the value and reward blocks (two-hot probabilities or
/// the raw head), the continuation block and the bootstrap block, each built by the same ops its
/// separate read exported, flattened and concatenated in that fixed order into one `f32` tensor.
/// Every block is already `f32`, so packing moves data and never casts.
pub(crate) struct PackedBehaviourReads {
    packed: Tensor<1>,
    /// Element counts of the value, reward, continuation and bootstrap blocks, in pack order.
    lens: [usize; BEHAVIOUR_PACKED_BLOCKS],
}

impl PackedBehaviourReads {
    /// `twohot` is the value head's codec and `reward_codec` the reward head's; `None` reads a
    /// head as a scalar column.
    pub(crate) fn new(
        value_raw: &[Tensor<2>],
        reward_cols: &[Tensor<2>],
        cont_cols: &[Tensor<2>],
        boot_raw: Tensor<2>,
        twohot: Option<&Twohot>,
        reward_codec: Option<&Twohot>,
    ) -> Self {
        let columns =
            |cols: &[Tensor<2>]| (!cols.is_empty()).then(|| Tensor::cat(cols.to_vec(), 0));
        let head = |block: Tensor<2>, codec: Option<&Twohot>| match codec {
            None => block,
            Some(_) => activation::softmax(block, 1),
        };
        let value = columns(value_raw).map(|value| head(value, twohot));
        let reward = columns(reward_cols).map(|reward| head(reward, reward_codec));
        let boot = head(boot_raw, twohot);
        let blocks = [value, reward, columns(cont_cols), Some(boot)];
        let lens = blocks.each_ref().map(|block| {
            block
                .as_ref()
                .map_or(0, |block| block.shape().num_elements())
        });
        let flat = blocks
            .into_iter()
            .flatten()
            .map(|block| {
                let len = block.shape().num_elements();
                block.reshape([len])
            })
            .collect();
        Self {
            packed: Tensor::cat(flat, 0),
            lens,
        }
    }

    /// Split the packed host values back into the separate reads' vectors, decoding the value,
    /// reward and bootstrap blocks exactly as `decode_value_batch` and `decode_value_host` do.
    #[must_use]
    fn split(
        values: &[f32],
        lens: [usize; BEHAVIOUR_PACKED_BLOCKS],
        twohot: Option<&Twohot>,
        reward_codec: Option<&Twohot>,
        batch: usize,
    ) -> BehaviourReads {
        let [value_len, reward_len, cont_len, boot_len] = lens;
        let (value, rest) = values.split_at(value_len);
        let (reward, rest) = rest.split_at(reward_len);
        let (cont, boot) = rest.split_at(cont_len);
        debug_assert_eq!(boot.len(), boot_len, "packed bootstrap block length");
        let rows = |block: &[f32]| block.chunks(batch).map(<[f32]>::to_vec).collect::<Vec<_>>();
        let (value, boot) = match twohot {
            None => (rows(value), boot.to_vec()),
            Some(codec) => {
                let bins = codec.bins();
                let value = value
                    .chunks(bins)
                    .map(|p| codec.decode(p))
                    .collect::<Vec<f32>>();
                let boot = (0..batch)
                    .map(|b| codec.decode(&boot[b * bins..b * bins + bins]))
                    .collect();
                (rows(&value), boot)
            }
        };
        let reward = match reward_codec {
            None => rows(reward),
            Some(codec) => rows(
                &reward
                    .chunks(codec.bins())
                    .map(|p| codec.decode(p))
                    .collect::<Vec<f32>>(),
            ),
        };
        BehaviourReads {
            value,
            reward,
            cont: rows(cont),
            boot,
        }
    }

    /// The blocking read: ONE `.into_data()` for all four blocks.
    pub(crate) fn read(
        self,
        twohot: Option<&Twohot>,
        reward_codec: Option<&Twohot>,
        batch: usize,
    ) -> crate::Result<BehaviourReads> {
        let values = backend::host_vec::<f32, _, _>(self.packed, "imagination trace")?;
        Ok(Self::split(&values, self.lens, twohot, reward_codec, batch))
    }

    /// Async, wasm-safe twin of [`Self::read`]: the IDENTICAL split, with the one GPU→host read
    /// AWAITED. Only used by [`behaviour_losses_async`] (the dreamer browser imagination path).
    #[cfg(feature = "wedge")]
    async fn read_async(
        self,
        twohot: Option<&Twohot>,
        batch: usize,
    ) -> crate::Result<BehaviourReads> {
        let data = map_async_tensor_result(
            self.packed.into_data_async().await,
            "imagination trace tensor read",
        )?;
        let values = map_async_tensor_result(data.try_to_vec::<f32>(), "imagination trace export")?;
        Ok(Self::split(&values, self.lens, twohot, None, batch))
    }
}

/// The differentiable critic prediction used in the loss (read from the *live*
/// critic): raw `[batch,1]` value for the scalar head, or `[batch,bins]`
/// log-probabilities for the two-hot head.
#[must_use]
pub(crate) fn critic_pred(raw: Tensor<2>, twohot: Option<&Twohot>) -> Tensor<2> {
    match twohot {
        None => raw,
        Some(_) => activation::log_softmax(raw, 1),
    }
}

/// One step's critic loss: MSE for the scalar head, or two-hot cross-entropy
/// (`-(target · log_softmax(logits))`) for the categorical head. Callers validate the λ-returns
/// first, so every two-hot target is finite.
#[must_use]
pub(crate) fn critic_step_loss(
    pred: &Tensor<2>,
    target_returns: &[f32],
    twohot: Option<&Twohot>,
    weight: Option<&Tensor<2>>,
    batch: usize,
    device: &Device,
) -> Tensor<1> {
    let per_lane = match twohot {
        None => {
            let target = Tensor::<2>::from_data(
                TensorData::new(target_returns.to_vec(), [batch, 1]),
                device,
            );
            (pred.clone() - target).powf_scalar(2.0)
        }
        Some(codec) => {
            let bins = codec.bins();
            let mut tgt = vec![0.0f32; batch * bins];
            for b in 0..batch {
                codec
                    .encode_into(target_returns[b], &mut tgt[b * bins..b * bins + bins])
                    .expect("validated finite λ-returns encode into one bins-wide row each");
            }
            let target = Tensor::<2>::from_data(TensorData::new(tgt, [batch, bins]), device);
            (pred.clone() * target).sum_dim(1).neg()
        }
    };
    weighted(per_lane, weight).mean()
}

/// One actor-critic step's `(actor, critic)` objective values, read in one transfer. A
/// non-finite imagined return or objective stops the round before any optimizer step.
pub(crate) fn behaviour_step_values(
    actor_loss: &Tensor<1>,
    critic_loss: &Tensor<1>,
    imagined: f32,
) -> Result<(f32, f32), AcRoundStop> {
    if !imagined.is_finite() {
        return Err(AcRoundStop::NonFinite(non_finite_imagined_return_error()));
    }
    let values = backend::host_vec::<f32, _, _>(
        Tensor::cat(vec![actor_loss.clone(), critic_loss.clone()], 0),
        "actor and critic losses",
    )?;
    let (actor, critic) = (values[0], values[1]);
    for (value, objective) in [(actor, "actor"), (critic, "critic")] {
        if !value.is_finite() {
            return Err(AcRoundStop::NonFinite(crate::OniroError::Component(
                format!(
                    "Dreamer {objective} objective is non-finite; actor/critic optimisation was aborted before the optimizer step"
                ),
            )));
        }
    }
    Ok((actor, critic))
}

/// The host finish every score-function Dreamer objective shares (discrete blocking, discrete
/// async and continuous): validate the λ-returns, scale the advantages, and build the critic loss
/// and the actor objective from the imagination's per-step critic predictions, action
/// log-probabilities and entropies. Returns `(actor_loss, critic_loss, imagined_return)`, or the
/// non-finite marker when the returns or their spread are non-finite.
#[expect(
    clippy::too_many_arguments,
    reason = "Takes one imagination's host and device traces and its behaviour hyper-parameters."
)]
#[must_use]
pub(crate) fn finish_behaviour(
    returns: &[Vec<f32>],
    value_host: &[Vec<f32>],
    cont_host: &[Vec<f32>],
    crit_preds: &[Tensor<2>],
    logps: &[Tensor<2>],
    entropies: &[Tensor<2>],
    twohot: Option<&Twohot>,
    hyper: &DreamerHyper,
    entropy_coef: f32,
    return_range_ema: &mut f32,
    batch: usize,
    device: &Device,
) -> (Tensor<1>, Tensor<1>, f32) {
    if validate_imagined_returns(returns).is_err() {
        return non_finite_behaviour_result(device);
    }
    mark_finite_imagined_returns_validated();
    let horizon = returns.len();

    // Advantage scaling for a stable actor signal — two modes:
    //  - per-batch z-normalisation: subtract the mean, divide by the std;
    //  - DreamerV3 return-EMA: divide the raw advantage by a slow EMA of the
    //    imagined-return 5–95% spread, decoupling the actor step from return scale.
    let (return_scale, adv_mean, adv_std) = if hyper.adv_return_ema {
        let Ok(spread) = return_spread(returns) else {
            return non_finite_behaviour_result(device);
        };
        *return_range_ema =
            hyper.return_ema_decay * *return_range_ema + (1.0 - hyper.return_ema_decay) * spread;
        (return_range_ema.max(1.0), 0.0, 1.0)
    } else {
        let mut adv_flat = Vec::with_capacity(horizon * batch);
        for k in 0..horizon {
            for b in 0..batch {
                adv_flat.push(returns[k][b] - value_host[k][b]);
            }
        }
        let adv_mean = adv_flat.iter().sum::<f32>() / adv_flat.len() as f32;
        let adv_std = (adv_flat.iter().map(|a| (a - adv_mean).powi(2)).sum::<f32>()
            / adv_flat.len() as f32)
            .sqrt()
            + 1e-8;
        (1.0, adv_mean, adv_std)
    };

    let mut critic_loss = Tensor::<1>::zeros([1], device);
    let mut actor_obj = Tensor::<1>::zeros([1], device);
    let mut entropy_term = Tensor::<1>::zeros([1], device);
    let alive = hyper
        .continuation_weighted
        .then(|| alive_weights(cont_host, batch, device));
    for k in 0..horizon {
        let weight = alive.as_ref().map(|alive| &alive[k]);
        critic_loss = critic_loss
            + critic_step_loss(&crit_preds[k], &returns[k], twohot, weight, batch, device);

        let adv: Vec<f32> = (0..batch)
            .map(|b| {
                let raw = returns[k][b] - value_host[k][b];
                if hyper.adv_return_ema {
                    raw / return_scale
                } else {
                    (raw - adv_mean) / adv_std
                }
            })
            .collect();
        let adv_t = Tensor::<2>::from_data(TensorData::new(adv, [batch, 1]), device);
        actor_obj = actor_obj + weighted(logps[k].clone() * adv_t, weight).mean();
        entropy_term = entropy_term + weighted(entropies[k].clone(), weight).mean();
    }
    let scale = 1.0 / horizon as f32;
    let critic_loss = critic_loss.mul_scalar(scale);
    // Maximise advantage-weighted log-prob + (decayed) entropy → minimise the negation.
    let actor_loss =
        (actor_obj.mul_scalar(scale) + entropy_term.mul_scalar(scale * entropy_coef)).neg();

    let imagined_return = returns[0].iter().sum::<f32>() / batch as f32;
    (actor_loss, critic_loss, imagined_return)
}

/// DreamerV3's imagined-loss weights: imagined state `k` counts with the predicted probability
/// `c_0 · … · c_{k-1}` that its trajectory has not terminated before it, where `cont[k]` is the
/// continuation predicted for the transition out of state `k`. The replay start state weighs 1.
/// Returned as one detached `[batch, 1]` column per imagined step.
#[must_use]
fn alive_weights(cont: &[Vec<f32>], batch: usize, device: &Device) -> Vec<Tensor<2>> {
    let mut alive = vec![1.0f32; batch];
    let mut columns = Vec::with_capacity(cont.len());
    for step in cont {
        columns.push(Tensor::<2>::from_data(
            TensorData::new(alive.clone(), [batch, 1]),
            device,
        ));
        for (weight, continuation) in alive.iter_mut().zip(step) {
            *weight *= continuation;
        }
    }
    columns
}

/// `per_lane` (`[batch, k]`) scaled lane-wise by `weight` (`[batch, 1]`), or unchanged.
#[must_use]
pub(crate) fn weighted(per_lane: Tensor<2>, weight: Option<&Tensor<2>>) -> Tensor<2> {
    match weight {
        Some(weight) => per_lane * weight.clone(),
        None => per_lane,
    }
}

/// Error used when the host-side λ-return trace cannot be used for Dreamer behaviour learning.
/// The tuple-returning imagination objectives surface this condition as the non-finite marker
/// ([`non_finite_behaviour_result`]); the round owners turn that marker into this typed error
/// before calling either actor/critic optimiser.
#[must_use]
pub(crate) fn non_finite_imagined_return_error() -> crate::OniroError {
    crate::OniroError::Component(
        "Dreamer imagined return is non-finite; actor/critic optimisation was aborted before the optimizer step"
            .to_string(),
    )
}

/// One completed actor-critic round's scalars.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RoundMetric {
    /// The actor objective.
    pub(crate) actor: f32,
    /// The critic loss.
    pub(crate) critic: f32,
    /// The mean imagined return.
    pub(crate) imagined: f32,
}

/// Why one behaviour member's actor-critic round stopped short. Every imagination seam reports a
/// non-finite trace or objective as a non-finite result that the CPU round owners check, so only
/// those checks build [`Self::NonFinite`]; every `?` failure (a host read, say) converts to
/// [`Self::Failed`].
#[derive(Debug)]
pub(crate) enum AcRoundStop {
    /// The imagined return or an objective turned non-finite before an optimizer step. A
    /// non-lead population member that hits it has diverged and stops learning.
    NonFinite(crate::OniroError),
    /// Any other failure, which ends the run whichever member hits it.
    Failed(crate::OniroError),
}

impl From<crate::OniroError> for AcRoundStop {
    fn from(error: crate::OniroError) -> Self {
        Self::failed(error)
    }
}

impl AcRoundStop {
    /// Construct a fatal round stop from `error`.
    pub(crate) const fn failed(error: crate::OniroError) -> Self {
        Self::Failed(error)
    }

    /// The error either kind of stop carries.
    #[must_use]
    pub(crate) fn into_error(self) -> crate::OniroError {
        match self {
            Self::NonFinite(error) | Self::Failed(error) => error,
        }
    }
}

/// The non-finite marker the tuple-returning imagination objectives return: NaN losses and a NaN
/// imagined return. Callers inspect it immediately after the rollout ([`behaviour_step_values`]
/// on the CPU, the resident checks on the GPU) and return [`non_finite_imagined_return_error`];
/// it is not a finite fallback and is never recorded as a successful update.
#[must_use]
pub(crate) fn non_finite_behaviour_result(device: &Device) -> (Tensor<1>, Tensor<1>, f32) {
    let loss = Tensor::<1>::from_data(TensorData::new(vec![f32::NAN], [1]), device);
    (loss.clone(), loss, f32::NAN)
}

#[cfg(feature = "wedge")]
#[must_use]
fn async_behaviour_failure(
    device: &Device,
    error: &crate::OniroError,
) -> (Tensor<1>, Tensor<1>, f32) {
    log::error!("Dreamer browser behaviour update failed: {error}");
    non_finite_behaviour_result(device)
}

/// Validate the complete `[horizon][batch]` imagined-return trace before it can influence an
/// actor/critic loss. A non-finite value is an explicit training failure, never a percentile input
/// to be dropped or turned into an apparently successful curve point.
pub(crate) fn validate_imagined_returns(returns: &[Vec<f32>]) -> crate::Result<()> {
    for (horizon, row) in returns.iter().enumerate() {
        for (batch, &value) in row.iter().enumerate() {
            if !value.is_finite() {
                return Err(crate::OniroError::Component(format!(
                    "Dreamer imagined return at horizon {horizon}, batch {batch} is non-finite ({value})"
                )));
            }
        }
    }
    Ok(())
}

/// The 5–95% spread of a `[horizon][batch]` imagined-return trace — the DreamerV3 return-EMA
/// advantage scale (`adv_return_ema`). The full trace is validated first: non-finite model output
/// must abort the owning training update, not be filtered into an apparent success, so this helper
/// is fallible.
#[expect(
    clippy::cast_sign_loss,
    reason = "Percentile ranks use q in [0,1] and stay within the last index."
)]
pub(crate) fn return_spread(returns: &[Vec<f32>]) -> crate::Result<f32> {
    validate_imagined_returns(returns)?;
    let mut values: Vec<f32> = returns.iter().flatten().copied().collect();
    let Some(last) = values.len().checked_sub(1) else {
        return Ok(0.0);
    };
    let rank = |q: f32| ((q * last as f32).round() as usize).min(last);
    let (low, high) = (rank(0.05), rank(0.95));
    // Two selections instead of a full sort: everything before `high` is at most its value, so
    // the low percentile is selected within that prefix.
    let high_value = *values.select_nth_unstable_by(high, f32::total_cmp).1;
    let low_value = *values[..=high]
        .select_nth_unstable_by(low, f32::total_cmp)
        .1;
    Ok(high_value - low_value)
}

/// One behaviour-learning update: imagine `horizon` steps under the (frozen)
/// world model with the actor choosing actions, compute λ-returns, and return the
/// actor + critic losses (and the mean imagined return for logging). The world
/// model is detached throughout — only actor/critic receive gradients.
#[expect(
    clippy::too_many_arguments,
    reason = "Combines RSSM imagination, reward predictions, and actor-critic optimization."
)]
pub(crate) fn behaviour_losses(
    model: &Rssm,
    actor: &Actor,
    critic: &Critic,
    target_critic: &Critic,
    twohot: Option<&Twohot>,
    hyper: &DreamerHyper,
    entropy_coef: f32,
    return_range_ema: &mut f32,
    rssm: &RssmConfig,
    h0: Tensor<2>,
    z0: Tensor<2>,
    device: &Device,
) -> crate::Result<(Tensor<1>, Tensor<1>, f32)> {
    let [batch, _] = h0.dims();
    let n_actions = rssm.n_actions;
    let horizon = hyper.imag_horizon;
    let mut h = h0;
    let mut z = z0;
    // reward_bins (the symlog two-hot reward head) is a CONTINUOUS-Dreamer knob; the discrete
    // imagination decodes the reward head as a scalar. Guard the misuse loudly.
    debug_assert!(
        rssm.reward_twohot().is_none(),
        "two-hot reward head (reward_bins >= 2) is unsupported by the discrete Dreamer"
    );

    let mut logps: Vec<Tensor<2>> = Vec::with_capacity(horizon);
    let mut entropies: Vec<Tensor<2>> = Vec::with_capacity(horizon);
    let mut crit_preds: Vec<Tensor<2>> = Vec::with_capacity(horizon);
    // The imagined value / reward / continuation traces stay ON-DEVICE as per-step tensors. After
    // the rollout they and the final bootstrap are packed into one device tensor and pulled by ONE
    // transfer, instead of three host round-trips at every imagined step. The count is fixed
    // independent of `horizon` and traced at the read site.
    let mut value_raw: Vec<Tensor<2>> = Vec::with_capacity(horizon);
    let mut reward_cols: Vec<Tensor<2>> = Vec::with_capacity(horizon);
    let mut cont_cols: Vec<Tensor<2>> = Vec::with_capacity(horizon);
    let action_axis = Tensor::<1, Int>::arange(
        0..i64::try_from(n_actions).expect("action axis fits backend arange"),
        device,
    )
    .reshape([1, n_actions]);

    for _ in 0..horizon {
        let state = Tensor::cat(vec![h.clone(), z.clone()], 1).detach();

        let logits = actor.logits(state.clone());
        let logp_all = activation::log_softmax(logits.clone(), 1);
        let probs = activation::softmax(logits.clone(), 1);
        // Draw the imagined action by Gumbel-max: argmaxₐ(logitsₐ + gₐ) with
        // gₐ = −log(−log Uₐ) is distributed EXACTLY as softmax(logits), so the policy
        // sample is unchanged in distribution — but the whole draw runs on-device,
        // eliminating the per-step probs→host sync (and the host sampling loop).
        let noise = Tensor::<2>::random([batch, n_actions], Distribution::Default, device);
        let gumbel = noise.clamp(1e-9, 1.0).log().neg().log().neg();
        let choice = (logits + gumbel).argmax(1);
        let onehot_t = choice.equal(action_axis.clone()).float();
        let logp = inject_non_finite_actor_log_probability(
            (logp_all.clone() * onehot_t.clone()).sum_dim(1),
        );
        let entropy = (probs * logp_all).sum_dim(1).neg();
        // The sampled one-hot is the current executed action. Reward and continuation are
        // evaluated on `[h_t, z_t, a_t]` before the same action advances the GRU.
        let (reward, continue_logit) = model.reward_continue(state.clone(), onehot_t.clone());

        // λ-return targets/baseline come from the slow EMA target critic; the loss
        // trains the live critic toward them — the target-network stabilization. Kept
        // as on-device tensors here; each complete trace is decoded by one bulk sync after the loop.
        value_raw.push(target_critic.raw(state.clone()));
        let crit_pred = inject_non_finite_live_critic_prediction(critic_pred(
            critic.raw(state.clone()),
            twohot,
        ));

        reward_cols.push(reward);
        cont_cols.push(activation::sigmoid(continue_logit));

        logps.push(logp);
        entropies.push(entropy);
        crit_preds.push(crit_pred);

        let gru_in = Tensor::cat(vec![z.clone(), onehot_t], 1);
        h = model.gru.step(gru_in, h).detach();
        let prior = model
            .prior
            .forward(h.clone())
            .reshape([batch, rssm.groups, rssm.classes]);
        z = distributions::soft_latent_unimix(prior, rssm.unimix).detach();
    }

    // ONE device→host transfer for the whole operation: the horizon-wide value, reward and
    // continuation traces and the final-state bootstrap, packed in that order. This replaces
    // `3 × horizon + 1` per-step/bootstrap syncs; the host split hands the λ-return math exactly
    // the vectors the separate pulls did, so it stays unchanged.
    trace_discrete_behaviour_transfers("blocking", horizon, batch);
    // Bootstrap value at the final imagined state.
    let final_state = Tensor::cat(vec![h, z], 1).detach();
    let BehaviourReads {
        value: value_host,
        reward: reward_host,
        cont: cont_host,
        boot: boot_host,
    } = PackedBehaviourReads::new(
        &value_raw,
        &reward_cols,
        &cont_cols,
        target_critic.raw(final_state),
        twohot,
        None,
    )
    .read(twohot, None, batch)?;

    // λ-returns (bootstrapped, clipped to ±the max attainable |discounted return| under the
    // environment's declared reward bound — a magnitude bound, so the `-1`-per-step envs keep their
    // negative returns).
    let mut returns = returns::lambda_returns(
        &reward_host,
        &cont_host,
        &value_host,
        &boot_host,
        hyper.gamma,
        hyper.lambda,
        hyper.reward_bound,
    );
    inject_non_finite_return(&mut returns);
    Ok(finish_behaviour(
        &returns,
        &value_host,
        &cont_host,
        &crit_preds,
        &logps,
        &entropies,
        twohot,
        hyper,
        entropy_coef,
        return_range_ema,
        batch,
        device,
    ))
}

/// Async, wasm-safe twin of [`behaviour_losses`]: the SAME imagination rollout (identical device
/// ops in the identical order, identical Gumbel-max device-RNG draws) and the SAME host finish
/// ([`finish_behaviour`]), with the ONLY device→host read — the one packed trace and bootstrap
/// read — AWAITED via [`PackedBehaviourReads::read_async`]. On native this awaits the exact bytes
/// the sync path blocks on, so it returns IDENTICAL `(actor_loss, critic_loss, imagined_return)`.
/// Wired ONLY into the Dreamer browser imagination AC loop, whose call graph cannot hold a
/// blocking read (it panics on wasm).
#[cfg(feature = "wedge")]
#[expect(
    clippy::too_many_arguments,
    reason = "Awaits device reads for RSSM imagination, rewards, and actor-critic losses."
)]
pub(crate) async fn behaviour_losses_async(
    model: &Rssm,
    actor: &Actor,
    critic: &Critic,
    target_critic: &Critic,
    twohot: Option<&Twohot>,
    hyper: &DreamerHyper,
    entropy_coef: f32,
    return_range_ema: &mut f32,
    rssm: &RssmConfig,
    h0: Tensor<2>,
    z0: Tensor<2>,
    device: &Device,
) -> (Tensor<1>, Tensor<1>, f32) {
    let [batch, _] = h0.dims();
    let n_actions = rssm.n_actions;
    let horizon = hyper.imag_horizon;
    let mut h = h0;
    let mut z = z0;
    debug_assert!(
        rssm.reward_twohot().is_none(),
        "two-hot reward head (reward_bins >= 2) is unsupported by the discrete Dreamer"
    );

    let mut logps: Vec<Tensor<2>> = Vec::with_capacity(horizon);
    let mut entropies: Vec<Tensor<2>> = Vec::with_capacity(horizon);
    let mut crit_preds: Vec<Tensor<2>> = Vec::with_capacity(horizon);
    let mut value_raw: Vec<Tensor<2>> = Vec::with_capacity(horizon);
    let mut reward_cols: Vec<Tensor<2>> = Vec::with_capacity(horizon);
    let mut cont_cols: Vec<Tensor<2>> = Vec::with_capacity(horizon);
    let action_axis = Tensor::<1, Int>::arange(
        0..i64::try_from(n_actions).expect("action axis fits backend arange"),
        device,
    )
    .reshape([1, n_actions]);

    for _ in 0..horizon {
        let state = Tensor::cat(vec![h.clone(), z.clone()], 1).detach();

        let logits = actor.logits(state.clone());
        let logp_all = activation::log_softmax(logits.clone(), 1);
        let probs = activation::softmax(logits.clone(), 1);
        let noise = Tensor::<2>::random([batch, n_actions], Distribution::Default, device);
        let gumbel = noise.clamp(1e-9, 1.0).log().neg().log().neg();
        let choice = (logits + gumbel).argmax(1);
        let onehot_t = choice.equal(action_axis.clone()).float();
        let logp = inject_non_finite_actor_log_probability(
            (logp_all.clone() * onehot_t.clone()).sum_dim(1),
        );
        let entropy = (probs * logp_all).sum_dim(1).neg();
        // Keep the async twin on the same current-action temporal convention as the CPU path.
        let (reward, continue_logit) = model.reward_continue(state.clone(), onehot_t.clone());

        value_raw.push(target_critic.raw(state.clone()));
        let crit_pred = inject_non_finite_live_critic_prediction(critic_pred(
            critic.raw(state.clone()),
            twohot,
        ));

        reward_cols.push(reward);
        cont_cols.push(activation::sigmoid(continue_logit));

        logps.push(logp);
        entropies.push(entropy);
        crit_preds.push(crit_pred);

        let gru_in = Tensor::cat(vec![z.clone(), onehot_t], 1);
        h = model.gru.step(gru_in, h).detach();
        let prior = model
            .prior
            .forward(h.clone())
            .reshape([batch, rssm.groups, rssm.classes]);
        z = distributions::soft_latent_unimix(prior, rssm.unimix).detach();
    }

    // The SAME one packed device→host transfer as `behaviour_losses`, but AWAITED (the blocking
    // `.into_data()` panics on wasm). The host-side λ-return math remains identical.
    trace_discrete_behaviour_transfers("async", horizon, batch);
    let final_state = Tensor::cat(vec![h, z], 1).detach();
    let packed = PackedBehaviourReads::new(
        &value_raw,
        &reward_cols,
        &cont_cols,
        target_critic.raw(final_state),
        twohot,
        None,
    );
    let BehaviourReads {
        value: value_host,
        reward: reward_host,
        cont: cont_host,
        boot: boot_host,
    } = match packed.read_async(twohot, batch).await {
        Ok(reads) => reads,
        Err(error) => return async_behaviour_failure(device, &error),
    };

    let mut returns = returns::lambda_returns(
        &reward_host,
        &cont_host,
        &value_host,
        &boot_host,
        hyper.gamma,
        hyper.lambda,
        hyper.reward_bound,
    );
    inject_non_finite_return(&mut returns);
    finish_behaviour(
        &returns,
        &value_host,
        &cont_host,
        &crit_preds,
        &logps,
        &entropies,
        twohot,
        hyper,
        entropy_coef,
        return_range_ema,
        batch,
        device,
    )
}

#[cfg(all(test, feature = "wedge"))]
mod async_tests {
    use super::*;
    use crate::toolkit::backend;
    use crate::wedge;
    use cubecl::future;

    #[test]
    fn discrete_imagination_transfer_profile_counts_one_packed_read() {
        assert_eq!(BEHAVIOUR_PACKED_BLOCKS, 4);
        assert_eq!(DISCRETE_BEHAVIOUR_HOST_TRANSFERS, 1);
    }

    #[test]
    fn async_tensor_failures_are_typed_without_a_device() {
        let result =
            map_async_tensor_result::<(), _>(Err("injected export failure"), "value export");
        assert!(matches!(
            result,
            Err(crate::OniroError::Component(message))
                if message.contains("value export") && message.contains("injected export failure")
        ));

        let success = map_async_tensor_result(Ok::<u8, &str>(7u8), "unused operation");
        assert_eq!(success.ok(), Some(7));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "checks matching blocking and async imagination objectives"
    )]
    fn blocking_and_async_discrete_objectives_match_for_equal_backend_seed() {
        let _guard = crate::test_rng_guard();
        let _ready = wedge::test_webgpu_ready();
        let device = backend::device();
        let rssm = RssmConfig {
            hidden: 8,
            groups: 2,
            classes: 2,
            feature: 8,
            obs_dim: 4,
            n_actions: 2,
            ..RssmConfig::default()
        };
        let state_dim = rssm.hidden + rssm.latent_dim();
        device.seed(91);
        let model = Rssm::new(&rssm, &device);
        let actor = Actor::new(state_dim, 8, rssm.n_actions, &device);
        let critic = Critic::new(state_dim, 8, 1, &device);
        let hyper = DreamerHyper {
            rounds: 2,
            ac_steps_per_round: 1,
            imag_batch: 2,
            imag_horizon: 3,
            imag_root_prefix: 0,
            actor_lr: 3e-4,
            critic_lr: 3e-4,
            gamma: 0.99,
            lambda: 0.95,
            entropy_coef: 1e-3,
            entropy_coef_end: None,
            value_bins: 0,
            value_symlog_range: 20.0,
            critic_ema_tau: 0.98,
            adv_return_ema: true,
            return_ema_decay: 0.99,
            pathwise: false,
            imagine_hard_latent: false,
            schedule: None,
            continuation_weighted: true,
            reward_bound: 1.0,
        };
        let batch = hyper.imag_batch;
        let h0 = Tensor::<2>::from_data(
            TensorData::new(
                (0..batch * rssm.hidden)
                    .map(|index| index as f32 * 0.01 - 0.04)
                    .collect(),
                [batch, rssm.hidden],
            ),
            &device,
        );
        let z0 = Tensor::<2>::from_data(
            TensorData::new(
                (0..batch * rssm.latent_dim())
                    .map(|index| index as f32 * -0.02 + 0.06)
                    .collect(),
                [batch, rssm.latent_dim()],
            ),
            &device,
        );

        // Burn initialises module parameters lazily. Materialise every parameter before the two
        // measured arms so resetting the backend seed controls only their identical imagination
        // draws, not first-use weight initialisation in the first arm.
        device.seed(123);
        let mut warm_range = 1.0;
        let (warm_actor, warm_critic, _) = behaviour_losses(
            &model,
            &actor,
            &critic,
            &critic,
            None,
            &hyper,
            hyper.entropy_coef,
            &mut warm_range,
            &rssm,
            h0.clone(),
            z0.clone(),
            &device,
        )
        .expect("test tensor read succeeds");
        let _ = warm_actor.into_data();
        let _ = warm_critic.into_data();

        device.seed(777);
        let mut sync_range = 1.0;
        let (sync_actor, sync_critic, sync_return) = behaviour_losses(
            &model,
            &actor,
            &critic,
            &critic,
            None,
            &hyper,
            hyper.entropy_coef,
            &mut sync_range,
            &rssm,
            h0.clone(),
            z0.clone(),
            &device,
        )
        .expect("test tensor read succeeds");
        let sync_actor = sync_actor
            .into_data()
            .try_to_vec::<f32>()
            .expect("sync actor export")[0];
        let sync_critic = sync_critic
            .into_data()
            .try_to_vec::<f32>()
            .expect("sync critic export")[0];

        device.seed(777);
        let mut async_range = 1.0;
        let (async_actor, async_critic, async_return) = future::block_on(behaviour_losses_async(
            &model,
            &actor,
            &critic,
            &critic,
            None,
            &hyper,
            hyper.entropy_coef,
            &mut async_range,
            &rssm,
            h0,
            z0,
            &device,
        ));
        let async_actor = async_actor
            .into_data()
            .try_to_vec::<f32>()
            .expect("async actor export")[0];
        let async_critic = async_critic
            .into_data()
            .try_to_vec::<f32>()
            .expect("async critic export")[0];

        assert_eq!(sync_actor.to_bits(), async_actor.to_bits(), "actor loss");
        assert_eq!(sync_critic.to_bits(), async_critic.to_bits(), "critic loss");
        assert_eq!(sync_return.to_bits(), async_return.to_bits(), "return");
        assert_eq!(sync_range.to_bits(), async_range.to_bits(), "return EMA");
    }
}

#[cfg(test)]
mod packed_read_tests {
    use super::*;
    use crate::toolkit::backend;
    use std::slice;

    /// One imagination's device traces: per-step value heads of `width` (1 for the scalar head,
    /// `bins` for two-hot), reward and continuation columns, and the bootstrap head.
    struct Traces {
        value_raw: Vec<Tensor<2>>,
        reward_cols: Vec<Tensor<2>>,
        cont_cols: Vec<Tensor<2>>,
        boot_raw: Tensor<2>,
    }

    fn traces(
        horizon: usize,
        batch: usize,
        width: usize,
        reward_width: usize,
        rng: &mut StdRng,
    ) -> Traces {
        let device = backend::device();
        let mut tensor = |cols: usize| {
            let values = (0..batch * cols)
                .map(|_| rng.random_range(-8.0f32..8.0))
                .collect();
            Tensor::<2>::from_data(TensorData::new(values, [batch, cols]), &device)
        };
        Traces {
            value_raw: (0..horizon).map(|_| tensor(width)).collect(),
            reward_cols: (0..horizon).map(|_| tensor(reward_width)).collect(),
            cont_cols: (0..horizon)
                .map(|_| activation::sigmoid(tensor(1)))
                .collect(),
            boot_raw: tensor(width),
        }
    }

    #[must_use]
    fn bits(rows: &[Vec<f32>]) -> Vec<Vec<u32>> {
        rows.iter()
            .map(|row| row.iter().map(|value| value.to_bits()).collect())
            .collect()
    }

    // The packed read must hand the λ-return math exactly the vectors the four separate exports
    // did, for scalar and two-hot critic and reward heads and for an empty horizon.
    #[test]
    fn packed_behaviour_read_matches_the_separate_exports_bit_for_bit() {
        use rand::SeedableRng;
        let mut rng = StdRng::seed_from_u64(24);
        let codec = Twohot::new(7, 20.0);
        let reward = Twohot::new(5, 6.0);
        for (horizon, batch, twohot, reward_codec) in [
            (5, 4, None, None),
            (5, 4, Some(&codec), None),
            (1, 3, Some(&codec), None),
            (5, 4, None, Some(&reward)),
            (3, 2, Some(&codec), Some(&reward)),
            (0, 4, None, None),
        ] {
            let width = twohot.map_or(1, Twohot::bins);
            let reward_width = reward_codec.map_or(1, Twohot::bins);
            let t = traces(horizon, batch, width, reward_width, &mut rng);
            let value =
                decode_value_batch(&t.value_raw, twohot, batch).expect("test tensor read succeeds");
            let reward = decode_value_batch(&t.reward_cols, reward_codec, batch)
                .expect("test tensor read succeeds");
            let cont = sync_columns(&t.cont_cols, batch).expect("test tensor read succeeds");
            let boot = decode_value_host(t.boot_raw.clone(), twohot, batch)
                .expect("test tensor read succeeds");

            let packed = PackedBehaviourReads::new(
                &t.value_raw,
                &t.reward_cols,
                &t.cont_cols,
                t.boot_raw,
                twohot,
                reward_codec,
            );
            let reads = packed
                .read(twohot, reward_codec, batch)
                .expect("test tensor read succeeds");
            let case = format!("horizon {horizon}, batch {batch}, width {width}");
            assert_eq!(value.len(), horizon, "{case}");
            assert_eq!(bits(&reads.value), bits(&value), "value trace, {case}");
            assert_eq!(bits(&reads.reward), bits(&reward), "reward trace, {case}");
            assert_eq!(bits(&reads.cont), bits(&cont), "continuation trace, {case}");
            assert_eq!(
                bits(slice::from_ref(&reads.boot)),
                bits(slice::from_ref(&boot)),
                "bootstrap, {case}"
            );
        }
    }
}

#[cfg(test)]
mod continuation_weight_tests {
    use super::*;
    use crate::toolkit::backend;

    /// Imagined state `k` weighs `c_0 · … · c_{k-1}`: the start state 1, and a predicted terminal
    /// (`c = 0`) zeroes every later state of that lane.
    #[test]
    fn alive_weights_are_the_cumulative_predicted_continuation() {
        let device = backend::device();
        let cont = vec![vec![0.5, 1.0], vec![0.5, 0.0], vec![1.0, 1.0]];
        let weights: Vec<Vec<f32>> = alive_weights(&cont, 2, &device)
            .into_iter()
            .map(|column| {
                column
                    .into_data()
                    .try_to_vec::<f32>()
                    .expect("try_to_vec succeeds")
            })
            .collect();
        assert_eq!(weights, [[1.0, 1.0], [0.5, 1.0], [0.25, 0.0]]);
    }

    /// A weighted critic loss is the lane-weighted mean; no weight is the plain mean.
    #[test]
    fn the_critic_loss_weights_each_lane() {
        let device = backend::device();
        let pred = Tensor::<2>::from_data(TensorData::new(vec![1.0, 3.0], [2, 1]), &device);
        let loss = |weight: Option<Tensor<2>>| {
            critic_step_loss(&pred, &[0.0, 0.0], None, weight.as_ref(), 2, &device)
                .into_data()
                .try_to_vec::<f32>()
                .expect("try_to_vec succeeds")[0]
        };
        assert_eq!(loss(None), 5.0);
        let half = Tensor::<2>::from_data(TensorData::new(vec![1.0, 0.0], [2, 1]), &device);
        assert_eq!(loss(Some(half)), 0.5);
    }
}
