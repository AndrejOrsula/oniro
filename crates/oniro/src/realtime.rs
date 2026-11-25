//! Real-time discrete SAC runs actor inference on the caller's thread and learning on a separate
//! thread. The actor never waits for the learner. Both share the CPU by default or the same GPU
//! queue when enabled. The actor accepts any [`crate::env::DiscreteEnv`] and the environment and
//! its factory need no `Send` bound.
//!
//! Actor-to-learner transitions use a bounded [`std::sync::mpsc::sync_channel`]. `try_send` drops
//! and counts a transition when full. The learner keeps one pending policy snapshot, replacing
//! it when a newer one is ready. The actor takes the newest snapshot at each tick.
//! After joining the learner, the caller takes the latest snapshot for final evaluation.
//!
//! The learner builds `SacD` on its own thread. Actor failure sets a stop flag. The learner checks
//! it between update phases and waits at most 50 ms when idle. It lets any backend call finish,
//! restores any moved module, stops, and publishes its final snapshot.
//!
//! The cumulative update budget is `update_to_data_ratio × (received − max(warmup_steps,
//! batch_size))`. The default ratio is `1.0`. Each cycle accepts up to 256 transitions and runs
//! up to 8 updates. The learner polls while updates are due. Timing and dropped transitions
//! affect results. Use synchronous [`crate::sac`] for bit-reproducible runs.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TryRecvError, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use crate::runtime::RuntimeContext;
use crate::sac::SacD;
use crate::sac_continuous::SacConfig;
use crate::space::ActionSpec;
use crate::toolkit::env::DiscreteEnv;
use crate::toolkit::nets::PolicyNet;
use crate::toolkit::replay::TransitionReplay;
use crate::toolkit::{backend, distributions, objectives};
use crate::{OniroError, validation};
use std::io;
use std::sync::TryLockError;

/// The longest the learner parks for the next sample while it owes no update — bounds the
/// shutdown-detection latency without busy-spinning a starved learner. A learner that owes updates
/// polls instead of parking.
const LEARNER_PARK: Duration = Duration::from_millis(50);

/// Bounds gradient work between learner receive/park points. Pending budget is deliberately not
/// chased after the actor disconnects: shutdown must remain bounded even when the configured
/// finite ratio is enormous.
const MAX_LEARNER_UPDATES_PER_CYCLE: usize = 8;

/// Bounds replay-ingest work in one learner cycle as well as gradient work. The transition channel
/// itself remains caller-sized and bounded; this prevents a large configured backlog from making a
/// single receive cycle monopolise the learner thread.
const MAX_LEARNER_SAMPLES_PER_CYCLE: usize = 256;

const LEARNER_THREAD_NAME: &str = "oniro-realtime-sac-learner";

/// Resource ceilings for the in-process realtime tests. These match the root run horizon and
/// keep channel/statistics reservations finite before a thread, environment, or model is created.
const MAX_REALTIME_ACTOR_STEPS: usize = 1_000_000;
const MAX_REALTIME_QUEUE_CAP: usize = 65_536;

/// A one-slot, latest-value handoff. The notification channel is capacity one, while `slot` holds
/// at most one model and is replaced before each notification. The producer's mutex section only
/// swaps ownership; the consumer never runs user work while holding it. Notification uses
/// `try_send`, so a stalled consumer cannot retain an unbounded backlog.
struct LatestSnapshotSender<T> {
    slot: Arc<Mutex<Option<T>>>,
    notify: SyncSender<()>,
}

struct LatestSnapshotReceiver<T> {
    slot: Arc<Mutex<Option<T>>>,
    notify: Receiver<()>,
}

#[must_use]
fn latest_snapshot_channel<T>() -> (LatestSnapshotSender<T>, LatestSnapshotReceiver<T>) {
    let (notify, receiver) = mpsc::sync_channel(1);
    let slot = Arc::new(Mutex::new(None));
    (
        LatestSnapshotSender {
            slot: Arc::clone(&slot),
            notify,
        },
        LatestSnapshotReceiver {
            slot,
            notify: receiver,
        },
    )
}

impl<T> LatestSnapshotSender<T> {
    /// Replace the pending value. `false` means the receiver is gone; the caller may drop the
    /// snapshot because no consumer remains, or the slot is poisoned.
    #[must_use]
    fn publish(&self, snapshot: T) -> bool {
        let Ok(mut slot) = self.slot.lock() else {
            // A panic while holding the slot makes its pending snapshot untrustworthy.
            return false;
        };
        *slot = Some(snapshot);
        drop(slot);

        match self.notify.try_send(()) {
            Ok(()) | Err(TrySendError::Full(())) => true,
            Err(TrySendError::Disconnected(())) => false,
        }
    }
}

impl<T> LatestSnapshotReceiver<T> {
    /// Take the newest pending value, dropping any older value already replaced in the slot.
    #[must_use]
    fn take_latest(&self) -> Option<T> {
        // Acquire the slot before consuming the notification. If the producer is replacing a
        // value concurrently, leave the token in place for the next tick rather than losing the
        // only wake-up while returning an empty result.
        let mut slot = match self.slot.try_lock() {
            Ok(slot) => slot,
            Err(TryLockError::Poisoned(_)) => {
                // Do not inspect a snapshot slot left by a panicking publisher.
                return None;
            }
            Err(TryLockError::WouldBlock) => return None,
        };
        let mut notified = false;
        while self.notify.try_recv().is_ok() {
            notified = true;
        }
        if notified { slot.take() } else { None }
    }
}

/// Configuration for [`train_realtime_sac`]: the underlying SAC hyper-parameters plus the async /
/// real-time knobs.
///
/// The learner reads the SAC update knobs, `warmup_steps`, `replay_cap`, `batch_size`,
/// `reward_scale`, `max_episode_steps` and `eval_max_steps` from [`Self::sac`]. The fields this
/// config replaces (`seed`, `updates_per_iter`, `iterations`, `eval_every`, `eval_episodes`) and
/// the schedule span (`schedule`) must keep their defaults, and `lr_schedule` must stay constant:
/// validation refuses a changed one rather than ignoring it.
#[derive(Debug, Clone)]
pub struct RealtimeConfig {
    /// SAC hyper-parameters for the learner (and the warmup/replay/reward-scale knobs).
    pub sac: SacConfig,
    /// Total ticks the actor runs before signalling shutdown (drops its transition sender).
    pub actor_steps: usize,
    /// Target control cadence. `Some(hz)` paces each tick to `1/hz` (sleeping any slack) and
    /// reports realized period + compute-overrun stats; `None` free-runs (still fully decoupled,
    /// for a fast learning demo where wall-clock pacing is not the point).
    pub tick_hz: Option<f32>,
    /// Learner update budget: total updates are capped at `update_to_data_ratio` × the POST-WARMUP
    /// transition count `received − sac.warmup_steps.max(sac.batch_size)` (1.0 = synchronous-SAC's
    /// one-update-per-post-warmup-step ratio; the learner's `update_budget` computes it).
    pub update_to_data_ratio: f32,
    /// Publish a fresh actor snapshot to the actor thread every `weight_sync_every` learner updates.
    pub weight_sync_every: usize,
    /// Capacity of the bounded transition channel; when full the actor drops (and counts) the
    /// transition rather than blocking. Sized to absorb the learner's worst-case update burst.
    pub queue_cap: usize,
    /// Greedy real-env episodes run on the caller's thread AFTER the learner is joined, scored with
    /// the learner's latest published weights (see [`RealtimeOutcome::final_eval`]) — a snapshot
    /// published at least as late as the last one the actor swapped in, never earlier. "Later" is a
    /// claim about PROVENANCE, not values: if the learner completes no updates between the actor's
    /// final top-of-tick drain and its sign-off send (a run with no post-warmup transitions, or one
    /// whose data ratio is already exhausted, is exactly that), the later snapshot carries numerically
    /// identical weights.
    pub eval_episodes: usize,
    /// Seed used to initialize the actor, learner, and evaluation environments.
    pub seed: u64,
}

impl Default for RealtimeConfig {
    fn default() -> Self {
        Self {
            sac: SacConfig::default(),
            actor_steps: 20_000,
            tick_hz: None,
            update_to_data_ratio: 1.0,
            weight_sync_every: 50,
            queue_cap: 1024,
            eval_episodes: 5,
            seed: 0,
        }
    }
}

impl RealtimeConfig {
    fn validate(&self) -> crate::Result<()> {
        self.sac.validate()?;
        let defaults = SacConfig::default();
        for (field, changed) in [
            ("seed", self.sac.seed != defaults.seed),
            (
                "updates_per_iter",
                self.sac.updates_per_iter != defaults.updates_per_iter,
            ),
            ("iterations", self.sac.iterations != defaults.iterations),
            ("eval_every", self.sac.eval_every != defaults.eval_every),
            (
                "eval_episodes",
                self.sac.eval_episodes != defaults.eval_episodes,
            ),
            ("lr_schedule", !self.sac.lr_schedule.is_constant()),
            ("schedule", self.sac.schedule != defaults.schedule),
        ] {
            if changed {
                return Err(OniroError::InvalidConfig(format!(
                    "realtime does not read sac.{field}; leave it at its default"
                )));
            }
        }
        validation::check_usize(
            "realtime.actor_steps",
            self.actor_steps,
            1,
            MAX_REALTIME_ACTOR_STEPS,
        )?;
        validation::validate_episode_count(self.eval_episodes)?;
        validation::check_usize(
            "realtime.weight_sync_every",
            self.weight_sync_every,
            1,
            MAX_REALTIME_ACTOR_STEPS,
        )?;
        validation::check_usize(
            "realtime.queue_cap",
            self.queue_cap,
            1,
            MAX_REALTIME_QUEUE_CAP,
        )?;
        if !self.update_to_data_ratio.is_finite() || self.update_to_data_ratio <= 0.0 {
            return Err(OniroError::InvalidConfig(
                "realtime.update_to_data_ratio must be finite and > 0".to_string(),
            ));
        }
        let maximum_budget = f64::from(self.update_to_data_ratio) * self.actor_steps as f64;
        if !maximum_budget.is_finite() || maximum_budget >= usize::MAX as f64 {
            return Err(OniroError::InvalidConfig(
                "realtime.update_to_data_ratio is not representable for actor_steps".to_string(),
            ));
        }
        if let Some(hz) = self.tick_hz {
            tick_period(hz)?;
        }
        Ok(())
    }
}

/// Convert a configured tick rate to the exact duration the actor will use, before any channel,
/// environment, model, or thread resource is acquired. `Duration::from_secs_f32` can panic for
/// non-finite/overflowing input and silently round an unrepresentable subnormal period to zero, so
fn tick_period(hz: f32) -> crate::Result<Duration> {
    if !hz.is_finite() || hz <= 0.0 {
        return Err(OniroError::InvalidConfig(
            "realtime.tick_hz must be finite and > 0 when set".to_string(),
        ));
    }

    let period_secs_f32 = 1.0f32 / hz;
    if !period_secs_f32.is_finite() || period_secs_f32.is_subnormal() {
        return Err(OniroError::InvalidConfig(
            "realtime.tick_hz produces a non-representable period".to_string(),
        ));
    }
    let period = Duration::try_from_secs_f64(1.0f64 / f64::from(hz)).map_err(|_| {
        OniroError::InvalidConfig(
            "realtime.tick_hz produces a period outside Duration's representable range".to_string(),
        )
    })?;
    if period.is_zero() {
        return Err(OniroError::InvalidConfig(
            "realtime.tick_hz produces a sub-nanosecond period".to_string(),
        ));
    }
    Ok(period)
}

/// One `(s, a, r, s', done)` transition sent from the actor to the learner. `action` is the discrete
/// index; `reward` is already reward-scaled (matching the synchronous SAC collector).
struct Sample {
    obs: Vec<f32>,
    action: usize,
    reward: f32,
    next_obs: Vec<f32>,
    done: bool,
}

/// Summary statistics (microseconds) over a per-tick measurement.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TickStats {
    /// Arithmetic mean of the measured durations, in microseconds.
    pub mean_us: f64,
    /// Longest measured duration, in microseconds.
    pub max_us: f64,
    /// 99th-percentile measured duration, in microseconds.
    pub p99_us: f64,
}

impl TickStats {
    fn from_samples(mut xs: Vec<f64>) -> Self {
        let sum = xs.iter().sum::<f64>();
        xs.sort_by(f64::total_cmp);
        let Some(&max) = xs.last() else {
            return Self::default();
        };
        let mean = sum / xs.len() as f64;
        let p99 = xs[(xs.len() * 99).div_ceil(100) - 1];
        Self {
            mean_us: mean,
            max_us: max,
            p99_us: p99,
        }
    }
}

/// The actor thread's outcome: the online learning signal + the real-time budget evidence.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ActorStats {
    /// Per-episode returns as they completed online (the learning curve — climbs as weights sync in).
    pub returns: Vec<f32>,
    /// Ticks executed.
    pub steps: usize,
    /// Transitions dropped because the channel was full (learner fell behind) — should stay small.
    pub dropped: usize,
    /// Per-tick COMPUTE time (weight pickup + inference + env step + send), EXCLUDING any pacing
    /// sleep. Its `max` staying well under the tick period is the core real-time claim: the
    /// learner's gradient bursts never stall the actor's deadline.
    pub tick_compute: TickStats,
    /// Realized per-tick PERIOD (compute + sleep), only when `tick_hz` paced the loop.
    pub tick_period: Option<TickStats>,
    /// Ticks whose compute overran the target period (paced runs only).
    pub missed_deadlines: usize,
    /// Ticks at which the actor swapped in a fresher published snapshot — at most one per tick,
    /// since the top-of-tick latest-value take collapses a whole burst into its newest. With
    /// [`LearnerStats::publishes`] and [`RealtimeOutcome::post_actor_publishes`] this completes the
    /// weight-sync ledger: what the learner published, what the control loop actually absorbed, and
    /// what the caller had to drain afterwards. `0` means the actor ran the whole horizon on random
    /// actions (no weights ever reached it), which is the case a post-actor-drain assertion must
    /// exclude before it means anything.
    pub weight_swaps: usize,
}

/// The learner thread's outcome.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct LearnerStats {
    /// Number of SAC gradient updates completed.
    pub updates: usize,
    /// Number of transitions accepted from the actor into the replay.
    pub received: usize,
    /// Number of actor-weight snapshots successfully published.
    pub publishes: usize,
    /// Critic loss from the most recent completed update, or zero if no update ran.
    pub last_critic_loss: f32,
}

/// The full outcome of an async run.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RealtimeOutcome {
    /// Actor-side returns, timing measurements, transition drops, and weight swaps.
    pub actor: ActorStats,
    /// Learner-side transition, update, publication, and loss counters.
    pub learner: LearnerStats,
    /// Greedy real-env returns from the learner's LATEST published weights — the actor's last
    /// swapped-in snapshot plus the newest value the learner published after the actor stopped,
    /// which the caller takes once the learner is joined. Empty only if the learner never
    /// published at all.
    pub final_eval: Vec<f32>,
    /// Whether the caller's post-join take pulled the one latest value published after the actor's
    /// last top-of-tick pickup. It is `1` on a normal run because the learner's sign-off publish
    /// happens only once the transition receiver disconnects, after `actor_loop` returns; it is
    /// `0` if no snapshot was retained or the caller skipped the take.
    pub post_actor_publishes: usize,
}

/// The actor thread's run result (kept internal — the final net seeds the caller-side eval, which
/// then upgrades it to anything the learner published after the actor's last tick).
struct ActorRun {
    stats: ActorStats,
    final_net: Option<PolicyNet>,
}

/// Train discrete SAC online with a real-time-decoupled actor/learner split, on any
/// [`DiscreteEnv`].
///
/// The actor runs on THIS thread (the latency-critical control loop); the learner is spawned.
/// Returns the online learning curve, the actor's real-time budget evidence, the learner's
/// counters, and a final greedy eval. NOT deterministic (async by design).
///
/// # Errors
///
/// Returns an invalid-config error if `config` fails validation, [`crate::OniroError::Busy`] if
/// another run holds the process-wide runtime lease, and an error if an environment, the action
/// or replay dimensions, the learner, or the final greedy evaluation fails.
pub fn train_realtime_sac<E, F>(
    config: &RealtimeConfig,
    make_env: &F,
) -> crate::Result<RealtimeOutcome>
where
    E: DiscreteEnv,
    F: Fn(u64) -> crate::Result<E>,
{
    config.validate()?;
    // Admission comes after validation, so an invalid config is refused before the runtime lease
    // and a busy runtime is refused before the environment probe.
    RuntimeContext::admit_family_training(config.seed, || {
        let (obs_dim, n_actions) = {
            let probe = make_env(config.seed)?;
            (probe.obs_dim(), probe.n_actions())
        };
        ActionSpec::discrete(obs_dim, config.sac.hidden, n_actions)?;
        TransitionReplay::validate_dimensions(config.sac.replay_cap, obs_dim, 1)?;

        // Actor -> learner transitions (bounded, dropped on full); learner -> actor latest
        // snapshot.
        let (sample_tx, sample_rx) = mpsc::sync_channel::<Sample>(config.queue_cap);
        let (weight_tx, weight_rx) = latest_snapshot_channel::<PolicyNet>();

        // Build the actor's env BEFORE spawning the learner, so an env-construction failure returns
        // early WITHOUT having left a thread running (it could not be joined here).
        let mut actor_env = make_env(validation::wrapping_seed(config.seed, 1)?)?;

        // Spawn the learner: it builds its own SacD (never crossing the thread boundary) and trains
        // from the replay the actor feeds it, publishing snapshots back. Dropping `sample_tx` —
        // which happens when `actor_loop` returns, on the Ok OR the Err path, or unwinds —
        // disconnects `sample_rx`, the learner's shutdown signal.
        let shutdown = AtomicBool::new(false);
        // The learner is a scoped thread, so it is joined before this scope ends, even when the
        // actor panics: the scope waits for it and then resumes the actor's panic. The actor runs
        // on this thread and owns `sample_tx`, so the learner always disconnects and finishes, and
        // an actor error is surfaced only after the join, never orphaning the thread on an early
        // `?`.
        let (learner_stats, actor_res) = thread::scope(|scope| {
            let learner_shutdown = &shutdown;
            let learner = spawn_learner_thread(scope, move || {
                learner_loop(
                    config,
                    obs_dim,
                    n_actions,
                    &sample_rx,
                    &weight_tx,
                    learner_shutdown,
                )
            })?;
            let actor_res = actor_loop(
                config,
                obs_dim,
                n_actions,
                &mut actor_env,
                sample_tx,
                &weight_rx,
            );
            if actor_res.is_err() {
                shutdown.store(true, Ordering::Release);
            }
            let learner_stats = learner.join().map_err(|_| {
                OniroError::Component("realtime learner thread panicked".to_string())
            })??;
            crate::Result::Ok((learner_stats, actor_res))
        })?;
        let mut actor_run = actor_res?;

        // Pick up whatever the learner published AFTER the actor's last tick. The actor takes
        // `weight_rx` at the TOP of each tick, so by construction it cannot see the sign-off
        // snapshot sent once `rx` disconnects. `join` above guarantees the learner is finished, so
        // this one capacity-one take gives eval the newest value without retaining a backlog.
        let post_actor_publishes = if let Some(latest) = weight_rx.take_latest() {
            actor_run.final_net = Some(latest);
            1
        } else {
            0
        };

        // Final greedy eval on this thread with the learner's latest published weights (the drain
        // above is what makes them the latest, rather than the actor's last-tick snapshot).
        let final_eval = match &actor_run.final_net {
            Some(net) => greedy_eval(
                net,
                make_env,
                obs_dim,
                config.seed.wrapping_add(7),
                config.eval_episodes,
                config.sac.eval_max_steps,
            )?,
            None => Vec::new(),
        };

        Ok(RealtimeOutcome {
            actor: actor_run.stats,
            learner: learner_stats,
            final_eval,
            post_actor_publishes,
        })
    })
}

fn spawn_learner_thread<'scope, T: Send + 'scope>(
    scope: &'scope thread::Scope<'scope, '_>,
    task: impl FnOnce() -> T + Send + 'scope,
) -> crate::Result<thread::ScopedJoinHandle<'scope, T>> {
    map_learner_spawn(
        thread::Builder::new()
            .name(LEARNER_THREAD_NAME.to_string())
            .spawn_scoped(scope, task),
    )
}

fn map_learner_spawn<Handle>(result: io::Result<Handle>) -> crate::Result<Handle> {
    result.map_err(|error| {
        OniroError::Component(format!("failed to spawn realtime learner thread: {error}"))
    })
}

/// The actor control loop (runs on the caller's thread). Each tick: pick up the freshest published
/// weights (non-blocking), choose an action (uniform-random during warmup, else sampled from the
/// policy), step the env, non-blocking-send the transition, and — if paced — sleep to the deadline.
#[expect(
    clippy::needless_pass_by_value,
    reason = "Own the sender so returning from the actor loop disconnects the learner channel."
)]
fn actor_loop<E: DiscreteEnv>(
    config: &RealtimeConfig,
    obs_dim: usize,
    n_actions: usize,
    env: &mut E,
    tx: SyncSender<Sample>,
    weight_rx: &LatestSnapshotReceiver<PolicyNet>,
) -> crate::Result<ActorRun> {
    let dev = backend::device();
    let mut rng = StdRng::seed_from_u64(config.seed ^ 0xa5a5_a5a5);
    let mut net: Option<PolicyNet> = None;
    let period = config.tick_hz.map(tick_period).transpose()?;

    let mut obs = env
        .reset()
        .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))?;
    let mut ep_ret = 0.0f32;
    let mut ep_steps = 0usize;
    let mut returns = Vec::new();
    let mut dropped = 0usize;
    let mut compute_us = Vec::with_capacity(config.actor_steps);
    let mut period_us = Vec::new();
    let mut missed = 0usize;
    let mut steps = 0usize;
    let mut weight_swaps = 0usize;

    for step in 0..config.actor_steps {
        let tick_start = Instant::now();

        // Swap in the freshest weights the learner has published (non-blocking; keep the current
        // net if nothing new is queued).
        if let Some(latest) = weight_rx.take_latest() {
            net = Some(latest);
            weight_swaps += 1;
        }

        // Warmup takes uniform-random actions (matching synchronous SAC's exploration prefill); once
        // past warmup, act from the policy if any weights have arrived.
        let action = match net.as_ref() {
            Some(policy) if step >= config.sac.warmup_steps => {
                let probs = objectives::policy_probs(policy, &obs, obs_dim, &dev)
                    .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))?;
                validation::validate_policy_values(&probs, "realtime SAC")
                    .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))?;
                distributions::sample_categorical(&probs, &mut rng)
            }
            _ => rng.random_range(0..n_actions),
        };

        let out = env
            .step(action)
            .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))?;
        ep_ret += out.reward;
        let done = out.terminated;

        match tx.try_send(Sample {
            obs,
            action,
            reward: out.reward * config.sac.reward_scale,
            next_obs: out.observation.clone(),
            done,
        }) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => dropped += 1,
            Err(TrySendError::Disconnected(_)) => break, // learner gone — stop
        }

        // Episode boundary on a real termination, the env's own truncation, OR the per-episode step
        // cap (matching the synchronous SAC driver — oniro's envs never self-truncate, so the cap is
        // the driver's job). The cap is a TRUNCATION: the transition just pushed keeps
        // `done = out.terminated`, so a capped step never zeroes its bootstrap.
        ep_steps += 1;
        if done || out.truncated || ep_steps >= config.sac.max_episode_steps {
            returns.push(ep_ret);
            ep_ret = 0.0;
            ep_steps = 0;
            obs = env
                .reset()
                .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))?;
        } else {
            obs = out.observation;
        }

        steps += 1;
        let compute = tick_start.elapsed();
        compute_us.push(compute.as_secs_f64() * 1e6);

        if let Some(p) = period {
            if compute < p {
                thread::sleep(p.saturating_sub(compute));
            } else {
                missed += 1;
            }
            period_us.push(tick_start.elapsed().as_secs_f64() * 1e6);
        }
    }

    // `tx` drops here → the learner's receiver disconnects (shutdown).
    let run = ActorRun {
        stats: ActorStats {
            returns,
            steps,
            dropped,
            tick_compute: TickStats::from_samples(compute_us),
            tick_period: period.map(|_| TickStats::from_samples(period_us)),
            missed_deadlines: missed,
            weight_swaps,
        },
        final_net: net,
    };
    Ok(run)
}

/// The learner's cumulative update budget once `received` transitions have landed in the replay:
/// `ratio` updates per POST-WARMUP transition. The `ready_at` warmup transitions are subtracted
/// from the budget, matching `sac_run`: zero updates until `warmup_steps.max(batch_size)`, then
/// `updates_per_iter` per step. Counting them made the budget jump to `ready_at` when learning
/// started. An uncapped loop would then fire that whole burst against replay containing only the
/// actor's uniform-random warmup actions. The readiness threshold also keeps the budget at 0 for
/// `received <= ready_at`, so no update can run on a short replay.
#[expect(
    clippy::cast_sign_loss,
    reason = "The finite scaled update budget is checked below usize::MAX before flooring to the integer update count."
)]
#[must_use]
fn update_budget(ratio: f32, received: usize, ready_at: usize) -> usize {
    let post_warmup = received.saturating_sub(ready_at);
    if !ratio.is_finite() || ratio <= 0.0 {
        return 0;
    }
    let scaled = f64::from(ratio) * post_warmup as f64;
    if !scaled.is_finite() || scaled >= usize::MAX as f64 {
        usize::MAX
    } else {
        // Flooring the cumulative budget preserves fractional ratios across receive cycles: the
        // fraction remains in `scaled` until enough post-warmup transitions arrive for one update.
        scaled.floor() as usize
    }
}

#[must_use]
fn updates_for_cycle(budget: usize, updates: usize) -> usize {
    budget
        .saturating_sub(updates)
        .min(MAX_LEARNER_UPDATES_PER_CYCLE)
}

/// The learner loop (runs on a spawned thread). Builds its own [`SacD`], drains transitions into a
/// replay, and applies at most [`update_budget`] total updates, with a fixed per-cycle work cap,
/// publishing a fresh actor snapshot every `weight_sync_every` updates. Exits when the transition
/// channel disconnects (the actor finished and dropped its sender).
fn learner_loop(
    config: &RealtimeConfig,
    obs_dim: usize,
    n_actions: usize,
    rx: &Receiver<Sample>,
    weight_tx: &LatestSnapshotSender<PolicyNet>,
    shutdown: &AtomicBool,
) -> crate::Result<LearnerStats> {
    let dev = backend::device();
    // `SacD` is the family's LEARNER, built from the ONE immutable knob record the
    // family config maps onto (`SacConfig::hyper`) rather than from the whole public config. This
    // loop never collects an episode or evaluates, so it holds nothing else the CPU trainer holds.
    let mut agent = SacD::new(&config.sac.hyper(), obs_dim, n_actions, &dev);
    let mut replay = TransitionReplay::try_new(config.sac.replay_cap, obs_dim, 1)
        .expect("realtime replay dimensions were preflighted before the learner started");
    let mut rng = StdRng::seed_from_u64(config.seed ^ 0x5a5a_5a5a);
    let ready_at = config.sac.warmup_steps.max(config.sac.batch_size);

    let mut received = 0usize;
    let mut updates = 0usize;
    let mut publishes = 0usize;
    let mut last_loss = 0.0f32;

    // Publish initial weights so the actor has a net available early (ignored during its warmup).
    if weight_tx.publish(agent.actor_snapshot()) {
        publishes += 1;
    }

    loop {
        if shutdown.load(Ordering::Acquire) {
            break;
        }
        // Park (bounded) for the next sample only when no update is owed, so a starved learner does
        // not busy-spin and a learner with debt keeps updating between slow actor transitions.
        let owes_updates = updates_for_cycle(
            update_budget(config.update_to_data_ratio, received, ready_at),
            updates,
        ) > 0;
        match next_sample(rx, owes_updates, LEARNER_PARK) {
            NextSample::Sample(first) => {
                if shutdown.load(Ordering::Acquire) {
                    break;
                }
                push_sample(&mut replay, &first)?;
                received = received.saturating_add(1);
                // Absorb a bounded slice of backlog before computing the update budget. Remaining
                // samples are handled by later cycles, which keeps both ingest and update work
                // bounded even when the transition queue is configured very large.
                let mut cycle_samples = 1;
                while cycle_samples < MAX_LEARNER_SAMPLES_PER_CYCLE {
                    let Ok(sample) = rx.try_recv() else {
                        break;
                    };
                    push_sample(&mut replay, &sample)?;
                    received = received.saturating_add(1);
                    cycle_samples += 1;
                }
            }
            NextSample::Empty => {}
            NextSample::Disconnected => break,
        }

        if shutdown.load(Ordering::Acquire) {
            break;
        }
        let budget = update_budget(config.update_to_data_ratio, received, ready_at);
        for _ in 0..updates_for_cycle(budget, updates) {
            if !agent
                .try_update_interruptible(&replay, &mut rng, || shutdown.load(Ordering::Acquire))?
            {
                break;
            }
            updates += 1;
            if shutdown.load(Ordering::Acquire) {
                break;
            }
            if updates.is_multiple_of(config.weight_sync_every)
                && weight_tx.publish(agent.actor_snapshot())
            {
                publishes += 1;
            }
        }
        // One read per cycle; it also bounds the learner's buffered update values.
        if let (Some(loss), _) = agent.take_health()? {
            last_loss = loss;
        }
    }

    // Final snapshot — `train_realtime_sac` takes it after joining this thread, so the caller's
    // eval sees the latest weights (the actor itself has already stopped by then). Any unspent
    // update debt is intentionally abandoned here so an extreme ratio cannot delay shutdown.
    if weight_tx.publish(agent.actor_snapshot()) {
        publishes += 1;
    }

    Ok(LearnerStats {
        updates,
        received,
        publishes,
        last_critic_loss: last_loss,
    })
}

enum NextSample {
    Sample(Sample),
    Empty,
    Disconnected,
}

/// The learner's receive point: a learner that owes updates polls, so it never parks while it
/// could be updating (parking there would cap the effective ratio at one cycle's updates per
/// transition from an actor slower than the learner); otherwise it parks for at most `park`.
#[must_use]
fn next_sample(rx: &Receiver<Sample>, owes_updates: bool, park: Duration) -> NextSample {
    if owes_updates {
        match rx.try_recv() {
            Ok(sample) => NextSample::Sample(sample),
            Err(TryRecvError::Empty) => NextSample::Empty,
            Err(TryRecvError::Disconnected) => NextSample::Disconnected,
        }
    } else {
        match rx.recv_timeout(park) {
            Ok(sample) => NextSample::Sample(sample),
            Err(RecvTimeoutError::Timeout) => NextSample::Empty,
            Err(RecvTimeoutError::Disconnected) => NextSample::Disconnected,
        }
    }
}

fn push_sample(replay: &mut TransitionReplay, s: &Sample) -> crate::Result<()> {
    replay.try_push(&s.obs, &[s.action as f32], s.reward, &s.next_obs, s.done)
}

/// Greedy real-env eval (argmax action) from a bare inference net — the async analogue of
/// `crate::sac`'s greedy eval, run on the caller's thread with the learner's latest PUBLISHED
/// weights (drained after the join, so they can be newer than anything the actor ever swapped in).
fn greedy_eval<E, F>(
    net: &PolicyNet,
    make_env: &F,
    obs_dim: usize,
    seed: u64,
    episodes: usize,
    max_steps: usize,
) -> crate::Result<Vec<f32>>
where
    E: DiscreteEnv,
    F: Fn(u64) -> crate::Result<E>,
{
    let dev = backend::device();
    let mut returns = Vec::with_capacity(episodes);
    for e in 0..episodes {
        let mut env = make_env(seed.wrapping_add(e as u64))
            .map_err(|error| error.at_phase(crate::TrainerPhase::Evaluate))?;
        let mut obs = env
            .reset()
            .map_err(|error| error.at_phase(crate::TrainerPhase::Evaluate))?;
        let mut ret = 0.0f32;
        for _ in 0..max_steps {
            let probs = objectives::policy_probs(net, &obs, obs_dim, &dev)
                .map_err(|error| error.at_phase(crate::TrainerPhase::Evaluate))?;
            validation::validate_policy_values(&probs, "realtime SAC")
                .map_err(|error| error.at_phase(crate::TrainerPhase::Evaluate))?;
            let action = distributions::argmax(&probs);
            let out = env
                .step(action)
                .map_err(|error| error.at_phase(crate::TrainerPhase::Evaluate))?;
            ret += out.reward;
            obs = out.observation;
            if out.terminated || out.truncated {
                break;
            }
        }
        returns.push(ret);
    }
    Ok(returns)
}

#[cfg(test)]
#[path = "realtime_tests.rs"]
mod tests;
