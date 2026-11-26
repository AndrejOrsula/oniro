//! The atune [`Objective`] that turns one sampled configuration into Oniro runs.

use crate::config::{BaseConfig, RunIdentity, ScheduleSlice};
use crate::error::{Result, TuneError};
use crate::plan::{Admission, RungFloor, Segment, SegmentPlan};
use crate::runtime::{
    Cancellation, Completed, Curve, ObjectiveSource, Operation, Reporter, Runtime, Statistic,
};
use crate::{config, plan, report, space};
use atune::objective::{Objective, Outcome, TrialCtx};
use atune::sampler::Dehb;
use atune::space::{Distribution, ParamValue};
use atune::study::{Evaluation, StopHandle};
use oniro::policy_export::PolicyCost;
use oniro::{RunConfig, policy_export};
use std::collections::BTreeMap;
use std::fmt::{Debug, Formatter};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use std::{fmt, fs, io};

/// The config key a trial's training length lives at.
pub const FIDELITY_KEY: &str = "run.steps";

/// The trial user attribute listing the environment transitions each of the trial's runs
/// collected, in order: one entry per segment of a segmented trial (a fork child's list starts at
/// its own first segment), else one. Outside a multi-seed fan only, and only when every run counted
/// its transitions (a GPU-resident run counts none).
pub(crate) const TRANSITIONS_ATTR: &str = "oniro.transitions";
pub(crate) const POLICY_COST_ATTR: &str = "oniro.policy_cost";

/// How a trial spends its steps.
#[derive(Clone)]
pub(crate) enum TrialShape {
    /// One cold run. `default_steps` applies when the space does not tune [`FIDELITY_KEY`]; `None`
    /// keeps the base config's `run.steps`. A non-empty `rungs` reports the run's running curve
    /// statistic at those steps while it trains, and stops it in place when the scheduler prunes.
    Single {
        default_steps: Option<u64>,
        rungs: Arc<[u64]>,
    },
    /// A chain of runs reporting at each cumulative boundary; `end` says what its final boundary
    /// publishes.
    Segmented {
        plan: SegmentPlan,
        resume: bool,
        floor: RungFloor,
        end: ChainEnd,
    },
    /// One cold run at the fidelity DEHB scheduled for this trial number.
    Fidelity { dehb: Arc<Dehb>, full: u64 },
}

/// What a segmented chain publishes at its final boundary.
///
/// atune forks a PBT child from its parent's latest recorded checkpoint, so under PBT the chain's
/// end is never recorded: a child resumed there would have nothing left to train, and every
/// lineage trains the same total.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ChainEnd {
    /// Report the value and record the checkpoint (ASHA or no scheduler).
    Recorded,
    /// Report the value without recording the checkpoint: PBT with a horizon at the trial
    /// length, where the report is terminal and never forks.
    Reported,
    /// Neither report nor record: PBT without a horizon (a tuned `run.steps` gives trials
    /// different lengths), where a report at the end could fork.
    Silent,
}

impl Debug for TrialShape {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Single {
                default_steps,
                rungs,
            } => write!(f, "Single({default_steps:?}, rungs={rungs:?})"),
            Self::Segmented {
                plan,
                resume,
                floor,
                end,
            } => write!(
                f,
                "Segmented({plan:?}, resume={resume}, floor={floor}, end={end:?})"
            ),
            Self::Fidelity { full, .. } => write!(f, "Fidelity(full={full})"),
        }
    }
}

/// Optional minimum scores for a run's best and last evaluations.
/// Tune runs pass at `score >= minimum`; final checks require `score > minimum`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Gate {
    pub best: Option<f64>,
    pub last: Option<f64>,
}

/// The run's best and last in-run returns.
pub(crate) struct GateMeasurement {
    /// Highest return recorded during the run.
    pub(crate) best: f64,
    /// Last return recorded during the run.
    pub(crate) last: f64,
}

impl Gate {
    /// The best and last points from the full run curve.
    pub(crate) fn measure(curve: &Curve) -> Result<GateMeasurement> {
        let point = |statistic| {
            curve
                .statistic(statistic, None)
                .filter(|value| value.is_finite())
                .ok_or_else(|| {
                    TuneError::Oniro(
                        "the run recorded no finite in-run evaluation, so its score target cannot \
                         be checked: lower the family's evaluation interval"
                            .to_owned(),
                    )
                })
        };
        Ok(GateMeasurement {
            best: point(Statistic::Best)?,
            last: point(Statistic::Last)?,
        })
    }

    /// Returns one atune constraint per set minimum. Each is minimum minus score; values `<= 0`
    /// mean the tune score meets or exceeds the minimum.
    pub(crate) fn constraints(&self, curve: &Curve) -> Result<Vec<f64>> {
        let GateMeasurement { best, last } = Self::measure(curve)?;
        Ok([(self.best, best), (self.last, last)]
            .into_iter()
            .filter_map(|(floor, value)| floor.map(|floor| floor - value))
            .collect())
    }

    /// Whether a final check scores above every set minimum.
    #[must_use]
    pub(crate) fn passes(&self, best: f64, last: f64) -> bool {
        self.best.is_none_or(|floor| best > floor) && self.last.is_none_or(|floor| last > floor)
    }
}

#[cfg(test)]
mod gate_tests {
    use super::{Gate, GateStop};
    use atune::study::StopHandle;
    use std::collections::BTreeMap;
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Mutex};
    use std::thread;

    #[test]
    fn checkpoint_gate_last_requires_strictly_greater_return() {
        let gate = Gate {
            best: None,
            last: Some(10.0),
        };
        assert!(!gate.passes(9.0, 9.0));
        assert!(!gate.passes(10.0, 10.0));
        assert!(gate.passes(11.0, 11.0));
    }

    #[test]
    fn a_poisoned_gate_stop_returns_a_terminal_error() {
        let stop = Arc::new(GateStop {
            replicates: 1,
            satisfied: Mutex::new(BTreeMap::new()),
            met: AtomicBool::new(false),
            handle: StopHandle::new(),
        });
        let poison = Arc::clone(&stop);
        assert!(
            thread::spawn(move || {
                let _guard = poison.satisfied.lock().expect("the lock is not poisoned");
                panic!("poison gate stop lock");
            })
            .join()
            .is_err()
        );

        let error = stop
            .record(0, true)
            .expect_err("record is refused")
            .to_string();
        assert!(error.contains("score target check failed"), "{error}");
        assert!(
            error.contains("thread panicked while updating results"),
            "{error}"
        );
    }
}

/// Stop starting trials after one trial meets every minimum on every tune seed.
///
/// Once every replicate of a trial satisfies its constraints, stop the study before its next
/// trial. Trials already running finish.
#[derive(Debug)]
pub(crate) struct GateStop {
    replicates: u32,
    satisfied: Mutex<BTreeMap<u64, u32>>,
    met: AtomicBool,
    handle: StopHandle,
}

impl GateStop {
    pub(crate) const fn new(replicates: u32, handle: StopHandle) -> Self {
        Self {
            replicates,
            satisfied: Mutex::new(BTreeMap::new()),
            met: AtomicBool::new(false),
            handle,
        }
    }

    /// Records one finished replicate. Stop when every replicate meets every minimum.
    fn record(&self, trial: u64, satisfied: bool) -> atune::Result<()> {
        if !satisfied {
            return Ok(());
        }
        let mut counts = self.satisfied.lock().map_err(|_| {
            atune::Error::objective(TuneError::Oniro(
                "score target check failed: a thread panicked while updating results".to_owned(),
            ))
        })?;
        let count = counts.entry(trial).or_default();
        *count += 1;
        if *count >= self.replicates {
            self.trip();
        }
        Ok(())
    }

    /// Trips the rule (also for a reopened study whose journal already holds a feasible trial).
    pub(crate) fn trip(&self) {
        self.met.store(true, Ordering::SeqCst);
        self.handle.stop();
    }

    /// Whether the stop rule has fired.
    #[must_use]
    pub(crate) fn is_met(&self) -> bool {
        self.met.load(Ordering::SeqCst)
    }
}

/// Everything an objective needs that does not vary per trial.
#[derive(Debug, Clone)]
pub(crate) struct ObjectiveContext {
    pub names: Vec<String>,
    pub base: Arc<BaseConfig>,
    /// The canonical invocation directory; checkpoint references are relative to it.
    pub invocation: PathBuf,
    /// The canonical `runs/` directory, written as every run's `[run] root`.
    pub runs: PathBuf,
    pub source: ObjectiveSource,
    pub episodes: usize,
    pub curve_window: Option<usize>,
    pub trial_timeout: Duration,
    pub runtime: Arc<dyn Runtime>,
    pub cancel: Cancellation,
    pub admission: Arc<Admission>,
    /// When score minimums are set, each tune run records its distance from them as atune
    /// constraints; a score equal to its minimum satisfies the constraint.
    pub gate: Option<Gate>,
    pub max_params: Option<usize>,
    pub max_macs: Option<usize>,
    pub record_policy_cost: bool,
    pub save_checkpoints: bool,
    /// The optional stop rule the study's sampler watches.
    pub stop: Option<Arc<GateStop>>,
}

/// One trial: sample, materialize, run, report.
#[derive(Debug)]
pub(crate) struct OniroObjective {
    context: ObjectiveContext,
    shape: TrialShape,
}

impl OniroObjective {
    pub(crate) const fn new(context: ObjectiveContext, shape: TrialShape) -> Self {
        Self { context, shape }
    }

    /// The objective acceptance runs use. They are judged on the in-run curve alone, so they score
    /// it instead of running a separate evaluation, and keep every point the report lists.
    pub(crate) fn for_acceptance(&self) -> Self {
        Self::new(
            ObjectiveContext {
                source: ObjectiveSource::CurveLast,
                curve_window: Some(crate::MAX_CURVE_WINDOW),
                stop: None,
                ..self.context.clone()
            },
            self.shape.clone(),
        )
    }

    /// Reserves `operations` more Oniro operations against the invocation's cap.
    pub(crate) fn reserve(&self, operations: u64) -> Result<()> {
        self.context.admission.reserve(operations)
    }

    fn sample(&self, ctx: &mut TrialCtx<'_>) -> atune::Result<BTreeMap<String, String>> {
        let mut rendered = BTreeMap::new();
        for name in &self.context.names {
            let value = ctx.suggest_declared(name)?;
            let distribution =
                match value {
                    ParamValue::Cat(_) => ctx.distribution(name).cloned().ok_or_else(|| {
                        atune::Error::Incompatible {
                            param: name.clone(),
                            reason: "no recorded distribution to resolve this categorical label"
                                .to_owned(),
                        }
                    })?,
                    _ => Distribution::Bool,
                };
            let text =
                space::render_param(name, &distribution, value).map_err(atune::Error::objective)?;
            rendered.insert(name.clone(), text);
        }
        Ok(rendered)
    }

    fn policy_cost(
        &self,
        ctx: &TrialCtx<'_>,
        rendered: &BTreeMap<String, String>,
    ) -> atune::Result<Option<PolicyCost>> {
        if self.context.max_params.is_none()
            && self.context.max_macs.is_none()
            && !self.context.record_policy_cost
        {
            return Ok(None);
        }
        let identity = RunIdentity::for_operation(
            &self.context.runs,
            ctx.meta().number.get(),
            ctx.replicate_seed(),
            0,
            None,
        );
        let config = self
            .context
            .base
            .materialize(rendered, &identity)
            .map_err(atune::Error::objective)?;
        match policy_export::estimate_policy_cost(&config) {
            Ok(cost) => Ok(Some(cost)),
            Err(_error) if self.context.max_params.is_none() && self.context.max_macs.is_none() => {
                Ok(None)
            }
            Err(error) => Err(atune::Error::objective(TuneError::Oniro(error.to_string()))),
        }
    }

    fn remaining(&self, started: Instant, what: &str) -> Result<Duration> {
        if self.context.cancel.is_cancelled() {
            return Err(TuneError::Cancelled(format!("before {what}")));
        }
        self.context
            .trial_timeout
            .checked_sub(started.elapsed())
            .filter(|left| !left.is_zero())
            .ok_or_else(|| {
                TuneError::Timeout(format!(
                    "the trial spent its {:?} budget before {what}",
                    self.context.trial_timeout
                ))
            })
    }

    /// Records the environment transitions each of the trial's runs so far collected, in order,
    /// as the trial's [`TRANSITIONS_ATTR`]. Replicates of a multi-seed fan share the trial, and a
    /// run that counted none (GPU-resident) leaves nothing to report, so both record nothing.
    fn record_transitions(ctx: &mut TrialCtx<'_>, per_run: &[Option<u64>]) -> atune::Result<()> {
        if ctx.replicate_index().is_some() {
            return Ok(());
        }
        let Some(per_run) = per_run.iter().copied().collect::<Option<Vec<u64>>>() else {
            return Ok(());
        };
        ctx.set_user_attr(TRANSITIONS_ATTR, per_run)
    }

    /// Runs `config` as one Oniro operation, named after its run identity.
    fn operation(
        &self,
        config: RunConfig,
        resume_from: Option<PathBuf>,
        timeout: Duration,
        rungs: Option<(&[u64], Reporter<'_>)>,
    ) -> Result<Completed> {
        let (rungs, reporter) = match rungs {
            Some((rungs, reporter)) => (rungs.to_vec(), Some(reporter)),
            None => (Vec::new(), None),
        };
        let operation = Operation {
            label: format!("{}-{}", config.run.timestamp, config.run.slug),
            config,
            resume_from,
            source: self.context.source,
            episodes: self.context.episodes,
            curve_window: self.context.curve_window,
            rungs,
            timeout,
        };
        self.context
            .runtime
            .run(&operation, &self.context.cancel, reporter)
    }

    /// Records a completed run's directory as the trial's checkpoint at `step`.
    fn record_checkpoint(
        &self,
        ctx: &mut TrialCtx<'_>,
        step: u64,
        completed: &Completed,
    ) -> atune::Result<()> {
        let reference = config::checkpoint_reference(&self.context.invocation, &completed.run_dir)
            .map_err(atune::Error::objective)?;
        ctx.record_checkpoint(step, reference)
    }

    /// Trains `overrides` from scratch for `steps` once per seed, using `label` as the run name
    /// (`baseline` or `gate`), and returns runs in seed order.
    ///
    /// Unlike a trial, any failure is returned: a measurement with a missing seed is not
    /// comparable.
    pub(crate) fn cold_runs(
        &self,
        label: &str,
        overrides: &BTreeMap<String, String>,
        seeds: &[u64],
        steps: Option<u64>,
    ) -> Result<Vec<Completed>> {
        self.context.admission.reserve(seeds.len() as u64)?;
        let mut completed = Vec::with_capacity(seeds.len());
        for &seed in seeds {
            let started = Instant::now();
            let identity = RunIdentity {
                root: self.context.runs.clone(),
                timestamp: label.to_owned(),
                slug: format!("s{}-g0", config::oniro_seed(seed)),
                seed,
                steps,
                schedule: None,
            };
            let timeout = self.remaining(started, &format!("the {label} run"))?;
            let config = self.context.base.materialize(overrides, &identity)?;
            completed.push(self.operation(config, None, timeout, None)?);
        }
        Ok(completed)
    }

    /// The length a rendered config trains: its `run.steps`, else `default`.
    pub(crate) fn rendered_total(rendered: &BTreeMap<String, String>, default: u64) -> Result<u64> {
        match rendered.get(FIDELITY_KEY) {
            None => Ok(default),
            Some(raw) => raw.parse::<u64>().map_err(|_| {
                TuneError::Segment(format!(
                    "`{FIDELITY_KEY}` rendered as `{raw}`, which is not a step count: declare it \
                     as an integer distribution"
                ))
            }),
        }
    }

    fn evaluate_trial(
        &self,
        ctx: &mut TrialCtx<'_>,
        rendered: &BTreeMap<String, String>,
    ) -> atune::Result<(f64, Curve)> {
        let started = Instant::now();
        let fail = atune::Error::objective;
        self.remaining(started, "sampling").map_err(fail)?;
        let trial = ctx.meta().number.get();
        let seed = ctx.replicate_seed();
        let runs = &self.context.runs;
        match &self.shape {
            TrialShape::Single {
                default_steps,
                rungs,
            } => {
                self.context.admission.reserve(1).map_err(fail)?;
                let steps = if rendered.contains_key(FIDELITY_KEY) {
                    None
                } else {
                    *default_steps
                };
                let identity = RunIdentity::for_operation(runs, trial, seed, 0, steps);
                let timeout = self.remaining(started, "training").map_err(fail)?;
                let config = self
                    .context
                    .base
                    .materialize(rendered, &identity)
                    .map_err(fail)?;
                let run_steps = config.run.steps;
                if rungs.is_empty() {
                    let completed = self.operation(config, None, timeout, None).map_err(fail)?;
                    Self::record_transitions(ctx, &[completed.transitions])?;
                    if self.context.save_checkpoints {
                        self.record_checkpoint(ctx, run_steps, &completed)?;
                    }
                    return Ok((completed.value, completed.curve));
                }
                // In-run rungs: the scheduler's verdict (a prune, or a storage fault) is atune's
                // own error and is returned as is; the run it stopped reports `Pruned`.
                let mut verdict = None;
                let completed = {
                    let mut report = |step: u64, value: f64| match ctx.report(step, &[value]) {
                        Ok(()) => true,
                        Err(error) => {
                            verdict = Some(error);
                            false
                        }
                    };
                    self.operation(config, None, timeout, Some((&rungs[..], &mut report)))
                };
                if let Some(error) = verdict {
                    return Err(error);
                }
                let completed = completed.map_err(fail)?;
                Self::record_transitions(ctx, &[completed.transitions])?;
                if self.context.save_checkpoints {
                    self.record_checkpoint(ctx, run_steps, &completed)?;
                }
                Ok((completed.value, completed.curve))
            }
            TrialShape::Fidelity { dehb, full } => {
                self.context.admission.reserve(1).map_err(fail)?;
                let fidelity = dehb.target_fidelity(trial)?.unwrap_or(*full);
                if fidelity == 0 {
                    return Err(fail(TuneError::Segment(
                        "DEHB scheduled a zero-step fidelity".to_owned(),
                    )));
                }
                let identity = RunIdentity::for_operation(runs, trial, seed, 0, Some(fidelity));
                let timeout = self.remaining(started, "training").map_err(fail)?;
                let completed = self
                    .context
                    .base
                    .materialize(rendered, &identity)
                    .and_then(|config| self.operation(config, None, timeout, None))
                    .map_err(fail)?;
                Self::record_transitions(ctx, &[completed.transitions])?;
                if self.context.save_checkpoints {
                    self.record_checkpoint(ctx, fidelity, &completed)?;
                }
                ctx.report(fidelity, &[completed.value])?;
                Ok((completed.value, completed.curve))
            }
            TrialShape::Segmented {
                plan,
                resume,
                floor,
                end,
            } => self.evaluate_segmented(
                ctx,
                rendered,
                Chain {
                    plan: *plan,
                    resume: *resume,
                    floor: *floor,
                    end: *end,
                },
                started,
            ),
        }
    }

    /// Record `run_dir` as the chain's checkpoint at `step`, with the chain's curve so far beside
    /// it, so the next segment or a fork child resumes from it and scores the same curve.
    fn record_chain_checkpoint(
        &self,
        ctx: &mut TrialCtx<'_>,
        step: u64,
        run_dir: &Path,
        curve: &Curve,
    ) -> atune::Result<()> {
        let fail = atune::Error::objective;
        let reference =
            config::checkpoint_reference(&self.context.invocation, run_dir).map_err(fail)?;
        write_chain_curve(&self.context.invocation, run_dir, curve).map_err(fail)?;
        ctx.record_checkpoint(step, reference)
    }

    fn evaluate_segmented(
        &self,
        ctx: &mut TrialCtx<'_>,
        rendered: &BTreeMap<String, String>,
        chain: Chain,
        started: Instant,
    ) -> atune::Result<(f64, Curve)> {
        let Chain {
            plan,
            resume,
            floor,
            end,
        } = chain;
        let fail = atune::Error::objective;
        let trial = ctx.meta().number.get();
        let seed = ctx.replicate_seed();
        let runs = &self.context.runs;
        let total = Self::rendered_total(rendered, plan.total_steps()).map_err(fail)?;
        // A fork child continues its parent's chain: it trains only what the parent had left, so
        // every lineage ends at the same total.
        let (parent, offset) = if resume {
            (
                ctx.parent_checkpoint().map(str::to_owned),
                ctx.parent_step().unwrap_or(0),
            )
        } else {
            (None, 0)
        };
        let remaining = total.checked_sub(offset).filter(|left| *left > 0).ok_or_else(|| {
            fail(TuneError::Segment(format!(
                "the parent checkpoint at step {offset} leaves nothing of the {total}-step trial \
                 to train"
            )))
        })?;
        let segments = plan.segments_for(remaining).map_err(fail)?;
        // Prove the trial's own sampled config and floor before reserving its segments, so a
        // trial refused here spends none of the invocation's operations.
        let probe = self
            .context
            .base
            .materialize(
                rendered,
                &RunIdentity::for_operation(runs, trial, seed, 0, Some(total)),
            )
            .map_err(fail)?;
        plan::check_floor(floor, &probe, &segments, resume).map_err(fail)?;
        self.context
            .admission
            .reserve(segments.len() as u64)
            .map_err(fail)?;

        let mut resume_from = parent
            .map(|reference| config::resolve_checkpoint(&self.context.invocation, &reference))
            .transpose()
            .map_err(fail)?;
        let in_fan = ctx.replicate_index().is_some();
        let count = segments.len();
        let source = self.context.source;
        let window = self.context.curve_window;
        // A fork child's chain is its parent's chain continued, so it scores the parent's curve
        // up to the fork point followed by its own, exactly as one run of the same length would.
        let mut curve = match &resume_from {
            Some(parent) => read_chain_curve(&self.context.invocation, parent).map_err(fail)?,
            None => Curve::default(),
        };
        let mut last = None;
        let mut transitions = Vec::with_capacity(count);
        for (position, segment) in segments.into_iter().enumerate() {
            let identity =
                segment_identity(runs, trial, seed, &segment, resume.then_some(offset), total)
                    .map_err(fail)?;
            let timeout = self
                .remaining(started, &format!("segment {}", segment.index))
                .map_err(fail)?;
            let completed = self
                .context
                .base
                .materialize(rendered, &identity)
                .and_then(|config| self.operation(config, resume_from.take(), timeout, None))
                .map_err(|error| {
                    fail(TuneError::Segment(format!(
                        "segment {} ({} steps): {error}",
                        segment.index, segment.steps
                    )))
                })?;
            curve.extend(&completed.curve, Curve::keep(window));
            // Recorded before the report, so a segment the scheduler prunes or forks after still
            // shows what it consumed.
            transitions.push(completed.transitions);
            Self::record_transitions(ctx, &transitions)?;
            let value = chain_value(source, window, &curve, &completed, segment.index)?;
            let step = offset.checked_add(segment.cumulative).ok_or_else(|| {
                fail(TuneError::ResourceCap(
                    "the resumed step count overflowed".to_owned(),
                ))
            })?;
            let interior = position + 1 < count;
            if !in_fan && (interior || end == ChainEnd::Recorded || self.context.save_checkpoints) {
                self.record_chain_checkpoint(ctx, step, &completed.run_dir, &curve)?;
            }
            if interior || end != ChainEnd::Silent {
                ctx.report(step, &[value])?;
            }
            if resume {
                // The worker reports this directory; a replicate fan records no checkpoint, so
                // prove it lies inside the invocation here before the next segment resumes it.
                config::checkpoint_reference(&self.context.invocation, &completed.run_dir)
                    .map_err(fail)?;
                resume_from = Some(completed.run_dir);
            }
            last = Some(value);
        }
        let last = last.ok_or_else(|| {
            fail(TuneError::Segment(
                "the plan produced no segments".to_owned(),
            ))
        })?;
        Ok((last, curve))
    }
}

/// The run identity of one segment of a `trial`'s chain. A resumed chain (`offset`, the steps its
/// fork parent trained, is set) runs one schedule: the segment continues where the steps before it
/// (a fork child's parent included) left off, toward the trial's `total`.
fn segment_identity(
    runs: &Path,
    trial: u64,
    seed: u64,
    segment: &Segment,
    offset: Option<u64>,
    total: u64,
) -> Result<RunIdentity> {
    let identity =
        RunIdentity::for_operation(runs, trial, seed, segment.index, Some(segment.steps));
    let Some(offset) = offset else {
        return Ok(identity);
    };
    let trained = offset
        .checked_add(segment.cumulative - segment.steps)
        .ok_or_else(|| TuneError::ResourceCap("the resumed step count overflowed".to_owned()))?;
    Ok(identity.with_schedule(ScheduleSlice {
        offset: trained,
        horizon: total,
    }))
}

/// The largest chain-curve file read back; a summary and its at most 4096 trailing points
/// serialize far below it.
const MAX_CHAIN_CURVE_BYTES: usize = 1024 * 1024;

/// Where the chain curve up to a recorded checkpoint is kept: `curves/<run directory name>.json`.
fn chain_curve_path(invocation: &Path, run_dir: &Path) -> Result<PathBuf> {
    let name = run_dir
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| {
            TuneError::Invocation(format!("run directory {} has no name", run_dir.display()))
        })?;
    Ok(invocation.join(CURVES_DIR).join(format!("{name}.json")))
}

/// Records the chain curve that ends at the checkpoint in `run_dir`, before the checkpoint itself
/// is recorded, so every fork parent has one.
fn write_chain_curve(invocation: &Path, run_dir: &Path, curve: &Curve) -> Result<()> {
    fs::create_dir_all(invocation.join(CURVES_DIR))?;
    report::write_json(curve, &chain_curve_path(invocation, run_dir)?)
}

/// The chain curve recorded with the checkpoint in `run_dir`.
fn read_chain_curve(invocation: &Path, run_dir: &Path) -> Result<Curve> {
    let path = chain_curve_path(invocation, run_dir)?;
    let text = config::read_bounded(&path, MAX_CHAIN_CURVE_BYTES).map_err(|error| {
        TuneError::Invocation(format!(
            "the chain curve of fork parent {} is unreadable: {error}",
            run_dir.display()
        ))
    })?;
    serde_json::from_str(&text)
        .map_err(|error| TuneError::Invocation(format!("{} is invalid: {error}", path.display())))
}

/// The invocation subdirectory holding each recorded checkpoint's chain curve.
pub(crate) const CURVES_DIR: &str = "curves";

/// A segment boundary's value: a curve objective scores the chain's curve so far (from the trial's
/// first segment, including a PBT child's inherited prefix), not this segment's alone.
fn chain_value(
    source: ObjectiveSource,
    window: Option<usize>,
    curve: &Curve,
    completed: &Completed,
    segment: u64,
) -> atune::Result<f64> {
    if !source.is_curve() {
        return Ok(completed.value);
    }
    curve
        .statistic(source.statistic(), window)
        .filter(|value| value.is_finite())
        .ok_or_else(|| {
            atune::Error::objective(TuneError::Oniro(format!(
                "segment {segment} left the chain without a finite in-run evaluation"
            )))
        })
}

/// The per-trial view of a [`TrialShape::Segmented`].
#[derive(Debug, Clone, Copy)]
struct Chain {
    plan: SegmentPlan,
    resume: bool,
    floor: RungFloor,
    end: ChainEnd,
}

impl Objective for OniroObjective {
    fn evaluate(&self, ctx: &mut TrialCtx<'_>) -> atune::Result<Outcome> {
        let rendered = self.sample(ctx)?;
        let cost = self.policy_cost(ctx, &rendered)?;
        if ctx.evaluation().is_none()
            && let Some(cost) = cost
        {
            let cost = serde_json::to_value(report::PolicyCost::estimated(cost))
                .map_err(atune::Error::objective)?;
            ctx.set_user_attr(POLICY_COST_ATTR, cost)?;
        }
        let checkpoint = ctx.evaluation() == Some(Evaluation::Checkpoint);
        let (value, curve) = if checkpoint {
            let reference = ctx.parent_checkpoint().ok_or_else(|| {
                atune::Error::objective(io::Error::new(
                    ErrorKind::NotFound,
                    "held-out checkpoint is missing",
                ))
            })?;
            let run_dir = config::resolve_checkpoint(&self.context.invocation, reference)
                .map_err(atune::Error::objective)?;
            self.reserve(1).map_err(atune::Error::objective)?;
            let value = oniro::evaluate_run_with_seed(
                run_dir,
                self.context.episodes,
                config::oniro_seed(ctx.replicate_seed()),
            )
            .map_err(|error| atune::Error::objective(TuneError::Oniro(error.to_string())))?
            .mean_return();
            // Treat the greedy checkpoint evaluation as its one-point curve. This applies a
            // supported last-score minimum during held-out ranking without inventing curve history.
            let mut curve = Curve::default();
            curve.push(value, Curve::keep(self.context.curve_window));
            (value, curve)
        } else {
            self.evaluate_trial(ctx, &rendered)?
        };
        if !value.is_finite() {
            return Err(atune::Error::objective(TuneError::Oniro(format!(
                "non-finite objective {value}"
            ))));
        }
        let mut constraints = if let Some(gate) = &self.context.gate {
            gate.constraints(&curve).map_err(atune::Error::objective)?
        } else {
            Vec::new()
        };
        if let Some(max_params) = self.context.max_params {
            let cost = cost.ok_or_else(|| {
                atune::Error::objective(io::Error::other("policy cost is unavailable"))
            })?;
            #[expect(
                clippy::cast_precision_loss,
                reason = "parameter counts stay far below 2^53, where every integer is exact in f64"
            )]
            constraints.push(cost.parameters as f64 - max_params as f64);
        }
        if let Some(max_macs) = self.context.max_macs {
            let cost = cost.ok_or_else(|| {
                atune::Error::objective(io::Error::other("policy cost is unavailable"))
            })?;
            #[expect(
                clippy::cast_precision_loss,
                reason = "multiply-add counts stay far below 2^53, where every integer is exact in f64"
            )]
            constraints.push(cost.multiply_adds as f64 - max_macs as f64);
        }
        if !constraints.is_empty() {
            ctx.record_constraints(&constraints)?;
        }
        if self.context.gate.is_some()
            && let Some(stop) = &self.context.stop
        {
            stop.record(
                ctx.meta().number.get(),
                constraints.iter().all(|value| *value <= 0.0),
            )?;
        }
        Ok(value.into())
    }
}
