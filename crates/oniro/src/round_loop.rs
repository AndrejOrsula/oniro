//! The model-based round loop (the `RoundLoop` trait): the outer
//! `prefill -> for round { collect episodes_per_round -> updates_per_round updates ->
//! maybe eval }` shape shared by the TD-MPC2 and Dreamer trainers, discrete and continuous. Each
//! trainer implements `RoundLoop` privately with its own collection, update and eval logic; only
//! the round, episode and eval bookkeeping lives here.
//!
//! Every impl answers `RoundUpdate::should_evaluate` with [`eval_due`], the one greedy-eval
//! cadence the model-based trainers share with the GPU-resident tier.

use rand::rngs::StdRng;

use crate::MetricEvent;
use crate::space::ActionSpace;
use crate::toolkit::checkpoint::PopulationRecord;
use crate::toolkit::health::Health;
use crate::toolkit::lanes::Lanes;
use crate::toolkit::{progress, transitions};

/// The vectorized-collection substrate handed to one round: the PERSISTENT lane pool the caller
/// built once, plus the factory that rebuilds an identically-sized pool from a base seed
/// (`base_seed + i` for lane `i`).
///
/// Both halves are here because the four model-based impls split on exactly this: TD-MPC2
/// (discrete + continuous) and Dreamer discrete collect from the persistent pool round after
/// round, while Dreamer continuous deliberately rebuilds fresh envs every round (diverse start
/// states across the growing replay) and only reads the pool's WIDTH. Handing both over as one
/// value keeps `run_rounds` out of that decision: it neither knows nor cares which impl rebuilds.
pub(crate) struct LaneSet<'a, S: ActionSpace> {
    /// The persistent pool, already `reset_all`-able and stepped as one sweep.
    pub lanes: &'a mut Lanes<S>,
    /// Build a FRESH lane set of the same width, lane `i` seeded `base_seed + i`.
    pub rebuild: &'a dyn Fn(u64) -> crate::Result<Lanes<S>>,
}

/// Whether zero-based round `round` of `rounds` runs a greedy evaluation.
///
/// Every model-based trainer uses this cadence, as the GPU-resident trainers do: each round that is
/// a multiple of `eval_every`, and always the last round. Zero `eval_every` never evaluates.
#[must_use]
pub(crate) const fn eval_due(eval_every: usize, round: usize, rounds: usize) -> bool {
    eval_every > 0 && (round.is_multiple_of(eval_every) || round + 1 == rounds)
}

/// The env-INDEPENDENT half of a `RoundLoop`: update and eval-cadence bookkeeping that
/// never touches the env type. Separate from `RoundLoop` so callers outside
/// `run_rounds` (e.g. a bespoke step-at-a-time `StepTrainer`) can call these via plain
/// dot-syntax without turbofish disambiguation — `RoundLoop<E>` is (necessarily, for
/// `run_rounds`'s genericity) implemented once per concrete env type, so a method that
/// doesn't mention `E` would otherwise be ambiguous to call directly.
pub(crate) trait RoundUpdate {
    /// The action space this impl's lanes carry. An associated type rather than a trait
    /// parameter: every impl has exactly ONE action space (TD-MPC2 discrete is always
    /// [`crate::space::Discrete`], its continuous sibling always [`crate::space::Continuous`]),
    /// so there is nothing for a caller to choose.
    type Space: ActionSpace;

    /// Run one gradient update; called `updates_per_round` times per round.
    fn update_round(&mut self, rng: &mut StdRng) -> crate::Result<f32>;

    /// Collect `episodes` complete episodes total from the [`LaneSet`], stepped as sweeps.
    ///
    /// The episode count is checked AFTER a sweep completes, never mid-sweep: a batched
    /// `step_all` cannot skip the lanes above the one that just finished the count-th episode, so
    /// every impl shares this sweep-completion convention.
    /// Episodes the overshoot produces are kept, not discarded.
    ///
    /// This lives in the env-INDEPENDENT half precisely because the lane substrate erases the env
    /// type: with no `E` in the signature, a `RoundLoop<E>` method would be ambiguous to call by
    /// dot-syntax (`RoundLoop<E>` is implemented once per concrete `E`), which is the same reason
    /// [`Self::update_round`] and friends live here.
    fn collect_round_vectorized(
        &mut self,
        lanes: &mut LaneSet<'_, Self::Space>,
        episodes: usize,
        rng: &mut StdRng,
    ) -> crate::Result<()>;

    /// Called exactly once per round, after all `updates_per_round` calls to
    /// [`Self::update_round`] — e.g. to advance a round counter a schedule (ε-greedy
    /// decay, LR decay) is keyed on. Distinct from a per-update hook: those schedules
    /// advance once per ROUND, not once per individual update. An error is the round's health
    /// telemetry failing its device read, after the schedules have advanced.
    fn round_completed(&mut self) -> crate::Result<()>;

    /// Whether round `round` (0-based, just completed) should evaluate: [`eval_due`] with the
    /// impl's `eval_every`.
    fn should_evaluate(&self, round: usize, rounds: usize) -> bool;

    /// The health of the round whose updates just ran, which `run_rounds`
    /// streams beside its loss. `None` (the default) for an impl that records none.
    fn last_round_health(&self) -> Option<&Health> {
        None
    }

    /// Close the armed action-measurement interval for `round`'s collection and re-arm the next
    /// one. `None` means no tap is armed; `run_rounds` refuses that when the caller asked for
    /// measurement, so a family without a tap fails closed rather than measuring nothing.
    fn finish_round_measurement(&mut self, _round: u64) -> crate::Result<Option<MetricEvent>> {
        Ok(None)
    }

    /// Make `member` of an in-run population the one that acts, evaluates and
    /// reports: its private state moves into place, the shared substrate stays. A trainer without
    /// a population has member 0 only, which is always active.
    fn activate_member(&mut self, _member: usize) {}

    /// An exploit: copy member `donor`'s private learner state into member `recipient`. The
    /// default keeps nothing per member, so there is nothing to copy.
    fn copy_member(&mut self, _recipient: usize, _donor: usize) {}

    /// Whether `member` is still learning: a member whose private update diverged reports
    /// unhealthy to the controller, which replaces it (health is feasibility, not a penalty).
    fn member_healthy(&self, _member: usize) -> bool {
        true
    }

    /// Give `member` the live-key values of `config` (its member config, or a live update of a
    /// run without a population, which has member 0 only).
    fn configure_member(
        &mut self,
        _member: usize,
        _config: &crate::RunConfig,
    ) -> crate::Result<()> {
        Err(crate::OniroError::InvalidConfig(
            "this trainer takes no live config".into(),
        ))
    }
}

/// An in-run population driven by [`run_rounds`]. The agent owns the members
/// ([`RoundUpdate::activate_member`]); this holds the schedule. Members act in turn, one per
/// round; at every evaluation round each member evaluates, in member order, the controller decides
/// and its exploits apply. The lead member's loss, health and evaluation are the run's curve.
pub(crate) struct RoundPopulation {
    /// The population size.
    pub(crate) members: usize,
    /// The member that acts the next round.
    pub(crate) next_member: usize,
    /// Environment transitions before this run (a resumed population's record).
    pub(crate) transitions_before: u64,
    /// The member the run reports: the controller's best, else member 0.
    pub(crate) lead: usize,
}

impl RoundPopulation {
    /// The schedule of a population of `members`, continuing `resumed` when the run resumes one.
    pub(crate) fn start(members: usize, resumed: Option<&PopulationRecord>) -> crate::Result<Self> {
        Ok(Self {
            members,
            next_member: resumed.map_or(0, |record| record.next_member),
            transitions_before: resumed.map_or(0, |record| record.transitions),
            lead: progress::population_best()?.unwrap_or(0),
        })
    }

    /// The record the run's checkpoint stores: the deployed member is the controller's best, else
    /// the lead.
    pub(crate) fn record(&self) -> crate::Result<PopulationRecord> {
        let deployed = progress::population_best()?.unwrap_or(self.lead);
        let controller = progress::population_snapshot()?.ok_or_else(|| {
            crate::OniroError::InvalidConfig("an in-run population lost its controller".into())
        })?;
        Ok(PopulationRecord::new(
            self.members,
            deployed,
            self.next_member,
            self.progress(),
            controller,
        ))
    }

    /// Environment transitions so far, across resumes.
    #[must_use]
    fn progress(&self) -> u64 {
        self.transitions_before.saturating_add(transitions::total())
    }
}

/// One TD-MPC2-shaped algorithm's round-loop hooks, generic over its env type `E`.
pub(crate) trait RoundLoop<E>: RoundUpdate {
    /// Collect `episodes` complete episodes on the single persistent `env`. UNCHANGED by the lane
    /// restack: the model-based `num_envs == 1` path keeps its single-persistent-env dispatch, and
    /// `tests/model_based_golden.rs` pins it byte-for-byte.
    fn collect_round(
        &mut self,
        env: &mut E,
        episodes: usize,
        rng: &mut StdRng,
    ) -> crate::Result<()>;

    /// Mean greedy return over `episodes`. `eval_env` is a PERSISTENT env (reset between
    /// episodes, reused across every eval point in the run — never rebuilt) for an impl
    /// that wants it (discrete's convention); `make_env`/`eval_seed` are supplied too for
    /// an impl that instead builds fresh per-episode envs (continuous's convention) — the
    /// two variants have never shared one eval mechanism, so both are offered rather than
    /// forcing one.
    fn evaluate<F: Fn(u64) -> crate::Result<E>>(
        &self,
        eval_env: &mut E,
        make_env: &F,
        eval_seed: u64,
        episodes: usize,
    ) -> crate::Result<f32>;
}

/// Drive `agent` through `rounds` rounds. `num_envs <= 1` selects the single-env path (which
/// requires `env` to be `Some`); `num_envs > 1` vectorizes collection over `lanes` (which must
/// then be `Some`, and whose `rebuild` half serves the impl that wants fresh envs each round —
/// hence the explicit `num_envs` rather than inspecting the lane set, and hence `env` is `Option`
/// since that impl has no single persistent env at `num_envs > 1`). Builds a PERSISTENT
/// `eval_env` once (from `make_env(eval_seed)`) and threads it through every eval point —
/// Per-run evaluation, collection, measurement, and optional population controls for `run_rounds`.
pub(crate) struct RoundRunOptions<'a> {
    pub(crate) eval_seed: u64,
    pub(crate) num_envs: usize,
    pub(crate) rounds: usize,
    pub(crate) episodes_per_round: usize,
    pub(crate) updates_per_round: usize,
    pub(crate) eval_episodes: usize,
    pub(crate) measurement_events: Option<&'a mut Vec<MetricEvent>>,
    pub(crate) population: Option<&'a mut RoundPopulation>,
}

/// Run the model-based round loop, emitting one progress event at each completed round.
///
/// A non-finite update loss aborts immediately so later updates cannot train on NaN weights.
#[expect(
    clippy::too_many_lines,
    reason = "orchestrates round collection evaluation and population updates"
)]
pub(crate) fn run_rounds<A, E, F>(
    agent: &mut A,
    mut env: Option<&mut E>,
    mut lanes: Option<LaneSet<'_, A::Space>>,
    make_env: &F,
    options: RoundRunOptions<'_>,
    rng: &mut StdRng,
) -> crate::Result<(Vec<f32>, Vec<f32>)>
where
    A: RoundLoop<E>,
    F: Fn(u64) -> crate::Result<E>,
{
    let RoundRunOptions {
        eval_seed,
        num_envs,
        rounds,
        episodes_per_round,
        updates_per_round,
        eval_episodes,
        mut measurement_events,
        mut population,
    } = options;
    let mut eval_env =
        make_env(eval_seed).map_err(|error| error.at_phase(crate::TrainerPhase::Evaluate))?;
    let mut losses = Vec::new();
    let mut real_returns = Vec::new();
    for round in 0..rounds {
        // A population's members act in turn, one per round.
        if let Some(population) = population.as_deref_mut() {
            agent.activate_member(population.next_member);
            population.next_member = (population.next_member + 1) % population.members;
        }
        if num_envs <= 1 {
            let env = env
                .as_deref_mut()
                .expect("single-env path (num_envs <= 1) requires `env` to be Some");
            agent
                .collect_round(env, episodes_per_round, rng)
                .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))?;
        } else {
            let lanes = lanes
                .as_mut()
                .expect("vectorized path (num_envs > 1) requires `lanes` to be Some");
            agent
                .collect_round_vectorized(lanes, episodes_per_round, rng)
                .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))?;
        }
        // One interval per round: exactly this round's collection actions, never prefill,
        // bootstrap or evaluation (evaluation borrows the agent immutably).
        if let Some(events) = measurement_events.as_deref_mut() {
            let event = agent
                .finish_round_measurement(round as u64)
                .map_err(|error| error.at_phase(crate::TrainerPhase::Collect))?
                .ok_or_else(|| {
                    crate::OniroError::Component(
                        "smoothing.measure was requested but the action-measurement tap is not \
                         armed"
                            .to_string(),
                    )
                    .at_phase(crate::TrainerPhase::Collect)
                })?;
            events.push(event);
        }
        // The lead member reports the round's updates (a Dreamer population updates every member).
        if let Some(population) = population.as_deref() {
            agent.activate_member(population.lead);
        }
        let round_start = losses.len();
        for update in 0..updates_per_round {
            let loss = agent
                .update_round(rng)
                .map_err(|error| error.at_phase(crate::TrainerPhase::UpdateActorValuePlanner))?;
            // Divergence abort (see the doc comment): a non-finite loss means the weights are
            // already NaN, so every later round would train — and CHECKPOINT — garbage.
            if !loss.is_finite() {
                return Err(crate::OniroError::Component(format!(
                    "training diverged: round {round}, update {update} returned a non-finite loss \
                     ({loss}) — the model's own predictions have gone NaN/±inf, so every later \
                     round would train on NaN weights"
                ))
                .at_phase(crate::TrainerPhase::UpdateActorValuePlanner));
            }
            losses.push(loss);
        }
        agent
            .round_completed()
            .map_err(|error| error.at_phase(crate::TrainerPhase::UpdateActorValuePlanner))?;
        // Kept alongside the push so the tick below can report the round's eval WITHOUT re-deriving
        // which rounds evaluated (the trainers do replay `should_evaluate` after the fact to
        // re-attach returns to rounds; here the answer is already in hand).
        let mut evaluated = None;
        let mut values: Vec<(String, f64)> = Vec::new();
        if agent.should_evaluate(round, rounds) {
            let mean_return = match population.as_deref_mut() {
                None => agent
                    .evaluate(&mut eval_env, make_env, eval_seed, eval_episodes)
                    .map_err(|error| error.at_phase(crate::TrainerPhase::Evaluate))?,
                Some(population) => {
                    let returns = evaluate_population(
                        agent,
                        population,
                        round,
                        &mut eval_env,
                        make_env,
                        eval_seed,
                        eval_episodes,
                    )?;
                    values = returns
                        .iter()
                        .enumerate()
                        .map(|(member, ret)| (format!("member.{member}.return"), f64::from(*ret)))
                        .chain([("population.lead".to_string(), population.lead as f64)])
                        .collect();
                    returns[population.lead]
                }
            };
            evaluated = Some(mean_return);
            real_returns.push(mean_return);
        }
        // The round is fully accounted for: stream it and give the caller its interrupt point.
        let round_losses = &losses[round_start..];
        let mean_loss = if round_losses.is_empty() {
            0.0
        } else {
            round_losses.iter().sum::<f32>() / round_losses.len() as f32
        };
        progress::round_tick(
            round as u64,
            mean_loss,
            evaluated,
            agent.last_round_health(),
            &values,
        )?;
        // A live update applies from the next round (a population run refuses them).
        if population.is_none()
            && let Some(progress::LiveUpdate { config: live, .. }) = progress::take_live_update()
        {
            agent.configure_member(0, &live)?;
        }
    }
    Ok((losses, real_returns))
}

/// Evaluate every member of `population` in member order, report them to the controller at
/// `round`, apply its exploits and make its best member the lead (and active). Returns each
/// member's mean greedy return.
fn evaluate_population<A, E, F>(
    agent: &mut A,
    population: &mut RoundPopulation,
    round: usize,
    eval_env: &mut E,
    make_env: &F,
    eval_seed: u64,
    eval_episodes: usize,
) -> crate::Result<Vec<f32>>
where
    A: RoundLoop<E>,
    F: Fn(u64) -> crate::Result<E>,
{
    let mut returns = Vec::with_capacity(population.members);
    for member in 0..population.members {
        agent.activate_member(member);
        returns.push(
            agent
                .evaluate(eval_env, make_env, eval_seed, eval_episodes)
                .map_err(|error| error.at_phase(crate::TrainerPhase::Evaluate))?,
        );
    }
    let progress = population.progress() as f64;
    let reports: Vec<crate::MemberReport> = returns
        .iter()
        .enumerate()
        .map(|(member, ret)| crate::MemberReport {
            member,
            progress,
            fitness: f64::from(*ret),
            healthy: ret.is_finite() && agent.member_healthy(member),
        })
        .collect();
    for progress::PopulationExploit {
        recipient,
        donor,
        config,
    } in evaluate_phase(progress::population_decide(round as u64, &reports))?
    {
        agent.copy_member(recipient, donor);
        evaluate_phase(agent.configure_member(recipient, &config))?;
    }
    population.lead = evaluate_phase(progress::population_best())?.unwrap_or(population.lead);
    agent.activate_member(population.lead);
    Ok(returns)
}

fn evaluate_phase<T>(result: crate::Result<T>) -> crate::Result<T> {
    result.map_err(|error| error.at_phase(crate::TrainerPhase::Evaluate))
}

/// Attach each greedy real-env eval return to the round that produced it, one event per round.
/// Each eval point adds one `real_returns` entry in round order when the agent's
/// `should_evaluate` predicate returns true. Replaying that predicate post-run re-attaches each
/// return to its round; it reads only the agent's config, so `metrics.jsonl`
/// carries the curve the run paid real eval episodes to compute. Only an eval round consumes an
/// entry — pulling one on a non-eval round would shift every later return onto the wrong round —
/// and a non-eval round keeps its event alone, since carrying the previous return forward would
/// fabricate an eval that never ran. `return` is the key every family and the GPU-resident tier
/// emit, so a plotter needs no per-algo case.
#[must_use]
pub(crate) fn attach_eval_returns(
    rounds: impl IntoIterator<Item = MetricEvent>,
    should_evaluate: impl Fn(usize) -> bool,
    real_returns: &[f32],
) -> Vec<MetricEvent> {
    let mut evals = real_returns.iter();
    rounds
        .into_iter()
        .enumerate()
        .map(|(round, event)| {
            if !should_evaluate(round) {
                return event;
            }
            match evals.next() {
                Some(ret) => event.with_value("return", f64::from(*ret)),
                None => event,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{RoundLoop, RoundUpdate, run_rounds};
    use crate::space::Discrete;
    use crate::{OniroError, TrainerPhase};
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn population_controller_failures_are_classified_as_evaluation() {
        let error =
            super::evaluate_phase::<()>(Err(OniroError::Component("controller failure".into())))
                .expect_err("controller failure must propagate");
        assert_eq!(error.phase(), Some(TrainerPhase::Evaluate));
        assert!(error.to_string().contains("controller failure"));
    }

    /// Minimal `RoundLoop` over the unit env type (the trait puts no bounds on `E`): every hook
    /// is a no-op except [`RoundUpdate::update_round`], which returns the scripted per-update
    /// losses in order. Enough to exercise `run_rounds`' own bookkeeping with no tensor machinery.
    /// `measure` arms a stand-in measurement tap that reports one empty interval per round.
    struct ScriptedAgent {
        losses: Vec<f32>,
        next: usize,
        measure: bool,
    }

    impl RoundUpdate for ScriptedAgent {
        type Space = Discrete;

        fn update_round(&mut self, _rng: &mut StdRng) -> crate::Result<f32> {
            let loss = self.losses[self.next];
            self.next += 1;
            Ok(loss)
        }
        fn collect_round_vectorized(
            &mut self,
            _lanes: &mut super::LaneSet<'_, Self::Space>,
            _episodes: usize,
            _rng: &mut StdRng,
        ) -> crate::Result<()> {
            Ok(())
        }
        fn round_completed(&mut self) -> crate::Result<()> {
            Ok(())
        }
        fn should_evaluate(&self, _round: usize, _rounds: usize) -> bool {
            false
        }
        fn finish_round_measurement(
            &mut self,
            round: u64,
        ) -> crate::Result<Option<crate::MetricEvent>> {
            Ok(self
                .measure
                .then(|| crate::MetricEvent::new(round, "train", "action.smoothness")))
        }
    }

    impl RoundLoop<()> for ScriptedAgent {
        fn collect_round(
            &mut self,
            _env: &mut (),
            _episodes: usize,
            _rng: &mut StdRng,
        ) -> crate::Result<()> {
            Ok(())
        }
        fn evaluate<F: Fn(u64) -> crate::Result<()>>(
            &self,
            _eval_env: &mut (),
            _make_env: &F,
            _eval_seed: u64,
            _episodes: usize,
        ) -> crate::Result<f32> {
            Ok(0.0)
        }
    }

    fn drive(losses: Vec<f32>, rounds: usize) -> crate::Result<(Vec<f32>, Vec<f32>)> {
        let mut agent = ScriptedAgent {
            losses,
            next: 0,
            measure: false,
        };
        let mut env = ();
        run_rounds(
            &mut agent,
            Some(&mut env),
            // `rounds` here always runs the single-env path (`num_envs == 1`), which never touches
            // the lane set.
            None,
            &|_seed| Ok(()),
            super::RoundRunOptions {
                eval_seed: 0,
                num_envs: 1,
                rounds,
                episodes_per_round: 1,
                updates_per_round: 1,
                eval_episodes: 1,
                measurement_events: None,
                population: None,
            },
            &mut StdRng::seed_from_u64(0),
        )
    }

    /// A measurement request yields exactly one interval event per round, stepped by the round
    /// index; a request the agent's tap cannot honour fails closed in the collection phase instead
    /// of silently measuring nothing.
    #[test]
    fn a_measurement_request_reports_every_round_or_fails_closed() {
        let run = |measure| {
            let mut agent = ScriptedAgent {
                losses: vec![1.0; 3],
                next: 0,
                measure,
            };
            let mut events = Vec::new();
            let result = run_rounds(
                &mut agent,
                Some(&mut ()),
                None,
                &|_seed| Ok(()),
                super::RoundRunOptions {
                    eval_seed: 0,
                    num_envs: 1,
                    rounds: 3,
                    episodes_per_round: 1,
                    updates_per_round: 1,
                    eval_episodes: 1,
                    measurement_events: Some(&mut events),
                    population: None,
                },
                &mut StdRng::seed_from_u64(0),
            );
            (result, events)
        };

        let (result, events) = run(true);
        result.expect("an armed tap reports every round");
        let steps: Vec<u64> = events.iter().map(crate::MetricEvent::step).collect();
        assert_eq!(steps, [0, 1, 2]);

        let (result, events) = run(false);
        let error = result.expect_err("an unarmed tap must refuse a measurement request");
        assert_eq!(error.phase(), Some(TrainerPhase::Collect));
        assert!(error.to_string().contains("smoothing.measure"), "{error}");
        assert!(events.is_empty());
    }

    /// A diverged trainer must ABORT the run, not keep training on NaN weights for the rest of the
    /// budget. The Dreamer/TD-MPC2 optimizers are unclipped, so once a model's own predictions go
    /// non-finite the loss does too, every later update writes NaN parameters, and the run
    /// checkpoints them — with nothing to notice but a human reading the curve afterwards. The loss
    /// the impl already returns is the detector and `run_rounds` (already fallible, unlike
    /// `RoundUpdate::update_round`) is where it is acted on. The finite prefix is discarded with
    /// the error; the run is over either way.
    #[test]
    fn a_non_finite_update_loss_aborts_the_run() {
        let (losses, _) = drive(vec![1.0, 0.5, 0.25], 3).expect("a finite run completes");
        assert_eq!(losses, vec![1.0, 0.5, 0.25], "finite losses are recorded");

        for poison in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let error = drive(vec![1.0, poison, 0.25], 3)
                .expect_err("a non-finite update loss must abort the run");
            assert_eq!(
                error.phase(),
                Some(TrainerPhase::UpdateActorValuePlanner),
                "model/value divergence belongs to the update phase"
            );
            let message = error.to_string();
            assert!(
                message.contains("training diverged") && message.contains("round 1"),
                "the abort must name the divergence and where it happened: {message}"
            );
        }
    }

    struct FailingAgent {
        stage: TrainerPhase,
    }

    impl RoundUpdate for FailingAgent {
        type Space = Discrete;

        fn update_round(&mut self, _rng: &mut StdRng) -> crate::Result<f32> {
            if self.stage == TrainerPhase::UpdateActorValuePlanner {
                Err(OniroError::Component("injected update failure".to_string()))
            } else {
                Ok(0.0)
            }
        }

        fn collect_round_vectorized(
            &mut self,
            _lanes: &mut super::LaneSet<'_, Self::Space>,
            _episodes: usize,
            _rng: &mut StdRng,
        ) -> crate::Result<()> {
            unreachable!("the test drives the single-env path")
        }

        fn round_completed(&mut self) -> crate::Result<()> {
            Ok(())
        }

        fn should_evaluate(&self, _round: usize, _rounds: usize) -> bool {
            self.stage == TrainerPhase::Evaluate
        }
    }

    impl RoundLoop<()> for FailingAgent {
        fn collect_round(
            &mut self,
            _env: &mut (),
            _episodes: usize,
            _rng: &mut StdRng,
        ) -> crate::Result<()> {
            if self.stage == TrainerPhase::Collect {
                Err(OniroError::Component(
                    "injected collection failure".to_string(),
                ))
            } else {
                Ok(())
            }
        }

        fn evaluate<F: Fn(u64) -> crate::Result<()>>(
            &self,
            _eval_env: &mut (),
            _make_env: &F,
            _eval_seed: u64,
            _episodes: usize,
        ) -> crate::Result<f32> {
            Err(OniroError::Component(
                "injected evaluation failure".to_string(),
            ))
        }
    }

    #[test]
    fn round_loop_errors_report_the_real_lifecycle_phase() {
        for stage in [
            TrainerPhase::Collect,
            TrainerPhase::UpdateActorValuePlanner,
            TrainerPhase::Evaluate,
        ] {
            let mut agent = FailingAgent { stage };
            let mut env = ();
            let error = run_rounds(
                &mut agent,
                Some(&mut env),
                None,
                &|_seed| Ok(()),
                super::RoundRunOptions {
                    eval_seed: 0,
                    num_envs: 1,
                    rounds: 1,
                    episodes_per_round: 1,
                    updates_per_round: 1,
                    eval_episodes: 1,
                    measurement_events: None,
                    population: None,
                },
                &mut StdRng::seed_from_u64(0),
            )
            .expect_err("the selected lifecycle stage must fail");
            assert_eq!(error.phase(), Some(stage), "wrong phase for {stage:?}");
        }
    }
}
