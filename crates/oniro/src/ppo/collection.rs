//! PPO **collection**: the vectorized rollout sweep.
//!
//! `trainer` owns construction, evaluation and run driving; `registry` owns algorithm mapping;
//! this module keeps the one loop that turns lane sweeps into a [`Rollout`]. The collector reads
//! the learner only through its narrow interface (`forward_collect`, `forward_value`, `cfg`).

use rand::rngs::StdRng;

use crate::space::{ActionSpace, SampledAction};
use crate::toolkit::lanes::{Lanes, SweepRow};
use crate::toolkit::returns::Boundary;

use super::{Ppo, Rollout};
use crate::toolkit::smoothness::ActionMeasurements;

impl<S: ActionSpace> Ppo<S> {
    /// Collect a `rollout_steps`-step rollout over N lanes (autoreset mid-rollout). Returns the
    /// rollout and the mean completed-episode return (the on-policy curve; falls back to the
    /// in-progress partial return if no episode finished within the horizon).
    /// `measurement_step = Some(iteration)` additionally measures the executed actions and
    /// returns one separate metric event. `None` allocates no measurement state and performs
    /// no coordinate conversion. Managed run and browser callers pass `Some` when measurement is
    /// enabled.
    ///
    /// One rollout step is ONE SWEEP over the [`Lanes`] substrate, in three ascending-lane passes
    /// with a fixed RNG stream order:
    ///
    /// 1. ONE batched `forward_collect(obs_state)`, then ascending-lane policy draws
    ///    ([`ActionSpace::sample_row`]) off those PRE-SWEEP parameters, one lane after another
    ///    from the same `params` slice.
    /// 2. ONE `lanes.step_all`, which steps every lane in ascending order and — under `SameStep` —
    ///    resets a lane the env itself finished immediately, inside that lane's turn.
    /// 3. Ascending-lane bookkeeping over the returned [`SweepRow`]s, then ONE `lanes.reset_masked`
    ///    for the lanes the collector's OWN `max_episode_steps` cap cut (a boundary the env never
    ///    reports, so the substrate did not reset them). The mask therefore selects only lanes
    ///    whose row reported neither `terminated` nor `truncated` — [`Lanes::reset_masked`]'s
    ///    caller-held invariant, which would otherwise draw a second time from an already-reset
    ///    lane's env RNG.
    ///
    /// All cap resets happen after the sweep rather than inside each lane's turn; each lane's env
    /// owns a private RNG, so only the cross-lane reset order depends on this, and nothing
    /// observes it.
    pub(super) fn collect(
        &self,
        lanes: &mut Lanes<S>,
        obs_state: &mut [Vec<f32>],
        steps: &mut [usize],
        ep_ret: &mut [f32],
        rng: &mut StdRng,
        measurement_step: Option<u64>,
    ) -> crate::Result<(Rollout<S>, f32, Option<crate::MetricEvent>)> {
        let (t, n) = (self.rollout_steps, lanes.num_lanes());
        let mut measurements = if measurement_step.is_some() {
            let bounds = S::measurement_bounds(self.learner.cfg())?;
            Some(ActionMeasurements::try_new(n, bounds.as_deref())?)
        } else {
            None
        };
        let obs_dim = S::obs_dim(self.learner.cfg());
        let act_width = S::stored_width(self.learner.cfg());
        let mut roll = Rollout::<S> {
            obs: Vec::with_capacity(t * n * obs_dim),
            action: Vec::with_capacity(t * n * act_width),
            act_width,
            old_logprob: Vec::with_capacity(t * n),
            reward: Vec::with_capacity(t),
            value: Vec::with_capacity(t),
            boundary: Vec::with_capacity(t),
            bootstrap: vec![0.0; n],
        };
        let mut completed: Vec<f32> = Vec::new();
        for _ in 0..t {
            let (params, width, value_h) = self.learner.forward_collect(obs_state)?;
            let mut r_row = vec![0.0f32; n];
            let mut b_row = vec![Boundary::Ongoing; n];
            // Lanes TRUNCATED at this step, paired with the pre-reset observation each was cut at
            // (`SweepRow::step_observation` — the FINAL observation on a lane the sweep autoreset).
            // The reset throws that observation out of `obs_state`, but GAE needs the critic's value
            // of it (the truncation bootstrap), so it is parked here and valued in ONE batched
            // forward after the lane sweep.
            let mut trunc_lanes: Vec<usize> = Vec::new();
            let mut trunc_obs: Vec<Vec<f32>> = Vec::new();
            // Pass 1 — ascending-lane policy draws off the PRE-SWEEP parameters. Buffered rather
            // than executed one lane at a time because a batched sweep cannot interleave.
            let mut actions: Vec<S::Act> = Vec::with_capacity(n);
            for i in 0..n {
                // Space-specific host sample: appends the stored action element(s), returns the env
                // action + the fixed "old" log-prob the surrogate ratio is taken against.
                let SampledAction {
                    action,
                    log_probability: old_lp,
                } = S::sample_row(
                    self.learner.cfg(),
                    &params[i * width..(i + 1) * width],
                    rng,
                    &mut roll.action,
                );
                roll.obs.extend_from_slice(&obs_state[i]);
                roll.old_logprob.push(old_lp);
                actions.push(action);
            }
            // Pass 2 — ONE sweep: every lane stepped in ascending order, an env-reported boundary
            // auto-reset inside that lane's turn (`SameStep`).
            let rows = lanes.step_all(&actions)?;
            let env_rewards = lanes.reported_rewards(&rows)?;
            // Pass 3 — ascending-lane bookkeeping. `cap_reset[i]` marks a lane the COLLECTOR's step
            // cap cut while the env reported no boundary of its own: those are the only lanes the
            // sweep left un-reset, and the only ones `reset_masked` may select.
            let mut cap_reset = vec![false; n];
            for (i, row) in rows.into_iter().enumerate() {
                let SweepRow {
                    step_observation,
                    next_observation,
                    reward,
                    terminated,
                    truncated,
                } = row;
                r_row[i] = reward;
                ep_ret[i] += env_rewards[i];
                steps[i] += 1;
                // Boundary = real termination, env truncation, OR the collection episode cap (which
                // gives a non-terminating env like Pendulum its episode boundaries + resets). Only a
                // real `terminated` is ABSORBING; the other two cut the episode for bookkeeping and
                // keep GAE's `γ·V(s_final)` bootstrap, so they are recorded apart (SAC draws the same
                // line: `sac_continuous/collection.rs` stores `terminal`, not `boundary`).
                let terminal = terminated;
                let boundary = terminal || truncated || steps[i] >= self.max_episode_steps;
                if let Some(measurements) = &mut measurements {
                    measurements.record(i, &S::measurement_values(&actions[i])?, boundary)?;
                }
                if boundary {
                    completed.push(ep_ret[i]);
                    ep_ret[i] = 0.0;
                    steps[i] = 0;
                    if terminal {
                        b_row[i] = Boundary::Terminated;
                    } else {
                        trunc_lanes.push(i);
                        trunc_obs.push(step_observation);
                    }
                    // The env's own boundary was already autoreset by the sweep; only the cap needs
                    // a reset here.
                    cap_reset[i] = !terminated && !truncated;
                }
                // On an env-reported boundary this is the substrate's reset observation; otherwise
                // the plain step observation. A cap-only lane is overwritten by its masked reset
                // just below.
                obs_state[i] = next_observation;
            }
            // ONE masked reset for the cap-truncated lanes (a no-op when none were cut).
            for (i, observation) in lanes.reset_masked(&cap_reset)?.into_iter().enumerate() {
                if let Some(observation) = observation {
                    obs_state[i] = observation;
                }
            }
            // ONE batched critic forward over the lanes truncated this step — skipped entirely in the
            // common case where none were, so the bootstrap costs at most one extra forward per step
            // rather than one per truncated lane. Draws no RNG (only `sample_row` does), so the
            // collection RNG stream is untouched by whether a lane was cut here.
            if !trunc_obs.is_empty() {
                let v_final = self.learner.forward_value(&trunc_obs)?;
                for (slot, &i) in trunc_lanes.iter().enumerate() {
                    b_row[i] = Boundary::Truncated(v_final[slot]);
                }
            }
            roll.reward.push(r_row);
            roll.value.push(value_h);
            roll.boundary.push(b_row);
        }
        // Bootstrap: V(s) of each env's current (post-rollout) observation.
        roll.bootstrap = self.learner.forward_value(obs_state)?;
        let mean_ret = if completed.is_empty() {
            ep_ret.iter().sum::<f32>() / n as f32
        } else {
            completed.iter().sum::<f32>() / completed.len() as f32
        };
        let metrics = match (measurements, measurement_step) {
            (Some(measurements), Some(step)) => Some(measurements.finish(step)?),
            _ => None,
        };
        Ok((roll, mean_ret, metrics))
    }
}
