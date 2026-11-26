//! An in-run population controller backed by atune.
//!
//! Oniro hosts in-run populations ([`oniro::PopulationController`], `unstable`): one managed run
//! trains several members of one algorithm, sharing its expensive substrate, and asks a controller
//! at every evaluation boundary which member to copy into which, with which live-key values.
//! [`AtunePopulation`] answers with [`atune::pb2::InRunPopulation`] (PBT perturbation or PB2), so
//! Oniro's core gains no atune dependency.
//!
//! A run consumes its observer, so [`SharedPopulation`] keeps a handle on the controller:
//! [`PopulationObserver`] offers it to the run, and once the run returns
//! [`AtunePopulation::schedule`] exports the deployed member's lineage, the live-key values in
//! force from each progress point on, which a static recipe can replay.
//!
//! ```no_run
//! use atune::pb2::{Explore, InRunPopulation};
//! use atune::space::{Distribution, ParamSpec, SpaceSchema};
//! use oniro_tuning::population::{AtunePopulation, PopulationObserver, SharedPopulation};
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let space = SpaceSchema::try_new([ParamSpec::try_new(
//!     "sac.learning_rate",
//!     Distribution::try_new_with_log_float(1e-4, 1e-2)?,
//! )?])?;
//! let population = InRunPopulation::builder(space, 4).seed(7).explore(Explore::Pb2).build()?;
//! let shared = SharedPopulation::new(AtunePopulation::try_new(population)?);
//! let mut config = oniro::RunConfig::default();
//! config.train.algo = "sac".to_owned();
//! let observer = PopulationObserver::new(shared.clone(), |_: oniro::RunEvent<'_>| Ok(()));
//! oniro::run_training_with_observer(&config, None, observer)?;
//! let schedule = shared.lock().schedule()?;
//! println!("{}", serde_json::to_string_pretty(&schedule)?);
//! # Ok(())
//! # }
//! ```

use crate::config::BaseConfig;
use crate::error::{Result, TuneError};
use crate::runtime::Cancellation;
use crate::space::OverlaySpace;
use crate::{config, runtime};
use atune::pb2::{Exploit, Explore, Feasibility, InRunPopulation};
use atune::space::{Assignment, ParamValue, SpaceSchema};
use atune::storage::StateBlob;
use clap::ValueEnum;
use oniro::{
    ConfigUpdate, MAX_POPULATION_MEMBERS, MemberExploit, MemberReport, MetricEvent, OniroError,
    PopulationController, RunEvent, RunObserver,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::{fs, io, mem};

/// An [`InRunPopulation`]-backed [`PopulationController`].
///
/// Every axis of the population's space names a live run-config key (`"sac.learning_rate"`) with
/// a float or integer distribution; Oniro validates the keys when it applies them. Fitness is the
/// greedy evaluation return Oniro reports, maximized, and a member Oniro reports unhealthy is
/// infeasible, so it never donates.
#[derive(Debug)]
pub struct AtunePopulation {
    population: InRunPopulation,
    experimental: bool,
    /// A static population's own state, each member's latest fitness while it reports healthy and
    /// finite; `None` when atune exploits.
    fixed: Option<Vec<Option<f64>>>,
}

/// The `kind` tag of a static population's snapshot.
const STATIC_KIND: &str = "oniro_tuning.static_population";

/// A static population's snapshot.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StaticSnapshot {
    kind: String,
    version: u32,
    fitness: Vec<Option<f64>>,
}

impl AtunePopulation {
    /// Wraps `population`, refusing a member count outside Oniro's `1..=MAX_POPULATION_MEMBERS` or
    /// a parameter that is not a number.
    ///
    /// # Errors
    ///
    /// Returns [`TuneError::Space`] if the member count is outside `1..=MAX_POPULATION_MEMBERS`,
    /// or if a member has no parameters or a parameter that is neither a float nor an integer.
    pub fn try_new(population: InRunPopulation) -> Result<Self> {
        let members = population.members();
        if !(1..=MAX_POPULATION_MEMBERS).contains(&members) {
            return Err(TuneError::Space(format!(
                "an in-run population needs 1 to {MAX_POPULATION_MEMBERS} members, got {members}"
            )));
        }
        for member in 0..members {
            let params = population.params(member).ok_or_else(|| {
                TuneError::Space(format!(
                    "in-run population member {member} has no parameters"
                ))
            })?;
            values(params)?;
        }
        Ok(Self {
            population,
            experimental: false,
            fixed: None,
        })
    }

    /// Whether boundaries exploit and explore (default yes). Without, the members keep atune's
    /// seeded initial values for the whole run and the controller only tracks their fitness to
    /// deploy the best: the measurement's static arm at the same N. A static population never
    /// reports to atune, and its snapshot is its own, so neither mode restores the other's.
    #[must_use]
    pub fn with_exploit(mut self, enabled: bool) -> Self {
        self.fixed = (!enabled).then(|| vec![None; self.population.members()]);
        self
    }

    /// Opts in to the experimental populations of Dreamer and TD-MPC2, whose benefit is
    /// unmeasured ([`PopulationController::experimental`]).
    #[must_use]
    pub const fn with_experimental(mut self, enabled: bool) -> Self {
        self.experimental = enabled;
        self
    }

    /// The atune controller, for its lineage and observation counts.
    #[must_use]
    pub const fn population(&self) -> &InRunPopulation {
        &self.population
    }

    /// The deployed member's schedule: Oniro deploys [`PopulationController::best`], or member 0
    /// before any boundary.
    ///
    /// # Errors
    ///
    /// Returns [`TuneError::Space`] if the deployed member has no lineage, or if a lineage entry
    /// holds a parameter that is neither a float nor an integer.
    pub fn schedule(&self) -> Result<Schedule> {
        let member = PopulationController::best(self).unwrap_or(0);
        let lineage = self.population.lineage(member).ok_or_else(|| {
            TuneError::Space(format!("in-run population member {member} has no lineage"))
        })?;
        let steps = lineage
            .iter()
            .map(|entry| {
                Ok(ScheduleStep {
                    progress: entry.progress,
                    values: values(&entry.params)?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Schedule { member, steps })
    }
}

impl PopulationController for AtunePopulation {
    fn members(&self) -> usize {
        self.population.members()
    }

    fn params(&self, member: usize) -> oniro::Result<Vec<ConfigUpdate>> {
        let params = self.population.params(member).ok_or_else(|| {
            OniroError::Component(format!(
                "in-run population member {member} is outside 0..{}",
                self.population.members()
            ))
        })?;
        updates(params)
    }

    fn decide(
        &mut self,
        _step: u64,
        reports: &[MemberReport],
    ) -> oniro::Result<Vec<MemberExploit>> {
        // Oniro reports every member once, in member order; anything else would rank stale or
        // double-counted fitness.
        let members = self.population.members();
        if !reports.iter().map(|report| report.member).eq(0..members) {
            return Err(OniroError::Component(format!(
                "in-run population: a boundary must report members 0..{members} once each, in \
                 order"
            )));
        }
        if let Some(fitness) = &mut self.fixed {
            for report in reports {
                fitness[report.member] =
                    (report.healthy && report.fitness.is_finite()).then_some(report.fitness);
            }
            return Ok(Vec::new());
        }
        for report in reports {
            self.population
                .report(
                    report.member,
                    report.progress,
                    report.fitness,
                    Feasibility::from_feasible(report.healthy),
                )
                .map_err(|error| atune_error(&error))?;
        }
        self.population
            .decide()
            .map_err(|error| atune_error(&error))?
            .into_iter()
            .map(
                |Exploit {
                     recipient,
                     donor,
                     params,
                     ..
                 }| {
                    Ok(MemberExploit {
                        recipient,
                        donor,
                        updates: updates(&params)?,
                    })
                },
            )
            .collect()
    }

    fn best(&self) -> Option<usize> {
        let Some(fitness) = &self.fixed else {
            return self.population.best();
        };
        // atune's rule: the best feasible fitness, ties to the lowest index.
        let mut best: Option<(usize, f64)> = None;
        for (member, value) in fitness.iter().enumerate() {
            if let Some(value) = *value
                && best.is_none_or(|(_, top)| value > top)
            {
                best = Some((member, value));
            }
        }
        best.map(|(member, _)| member)
    }

    fn snapshot(&self) -> oniro::Result<serde_json::Value> {
        if let Some(fitness) = &self.fixed {
            return Ok(serde_json::to_value(StaticSnapshot {
                kind: STATIC_KIND.to_owned(),
                version: 1,
                fitness: fitness.clone(),
            })?);
        }
        let blob = self
            .population
            .snapshot()
            .map_err(|error| atune_error(&error))?;
        Ok(serde_json::to_value(blob)?)
    }

    fn restore(&mut self, snapshot: &serde_json::Value) -> oniro::Result<()> {
        if let Some(fitness) = &mut self.fixed {
            let state: StaticSnapshot = serde_json::from_value(snapshot.clone())?;
            if state.kind != STATIC_KIND
                || state.version != 1
                || state.fitness.len() != fitness.len()
                || state
                    .fitness
                    .iter()
                    .flatten()
                    .any(|value| !value.is_finite())
            {
                return Err(OniroError::Component(format!(
                    "in-run population: the checkpoint is not a {}-member static population",
                    fitness.len()
                )));
            }
            *fitness = state.fitness;
            return Ok(());
        }
        let blob: StateBlob = serde_json::from_value(snapshot.clone())?;
        self.population
            .restore(&blob)
            .map_err(|error| atune_error(&error))
    }

    fn experimental(&self) -> bool {
        self.experimental
    }
}

/// A deployed member's schedule: the live-key values in force from each progress point on, in
/// Oniro's progress unit (environment transitions collected by the run).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Schedule {
    /// The member the run deployed.
    pub member: usize,
    /// The member's lineage, oldest first; the first step starts at progress 0.
    pub steps: Vec<ScheduleStep>,
}

/// One step of a [`Schedule`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ScheduleStep {
    /// The progress from which these values are in force.
    pub progress: f64,
    /// Every live key's value.
    pub values: BTreeMap<String, f64>,
}

/// A cloneable handle on one [`AtunePopulation`]: the run drives it through a
/// [`PopulationObserver`] while the caller keeps a clone to read the controller afterwards.
#[derive(Debug, Clone)]
pub struct SharedPopulation(Arc<Mutex<AtunePopulation>>);

impl SharedPopulation {
    /// Shares `population`.
    #[must_use]
    pub fn new(population: AtunePopulation) -> Self {
        Self(Arc::new(Mutex::new(population)))
    }

    /// The controller; a panic while it was held leaves its state as the panic found it.
    ///
    /// # Panics
    ///
    /// Panics if a thread panicked while holding the population mutex.
    pub fn lock(&self) -> MutexGuard<'_, AtunePopulation> {
        self.0
            .lock()
            .expect("population mutex poisoned: a thread panicked while holding it")
    }

    fn try_lock(&self) -> oniro::Result<MutexGuard<'_, AtunePopulation>> {
        self.0.lock().map_err(|_| {
            OniroError::Component(
                "population mutex poisoned: a thread panicked while holding it".to_owned(),
            )
        })
    }
}

impl PopulationController for SharedPopulation {
    fn members(&self) -> usize {
        self.lock().members()
    }

    fn params(&self, member: usize) -> oniro::Result<Vec<ConfigUpdate>> {
        self.try_lock()?.params(member)
    }

    fn decide(&mut self, step: u64, reports: &[MemberReport]) -> oniro::Result<Vec<MemberExploit>> {
        self.try_lock()?.decide(step, reports)
    }

    fn best(&self) -> Option<usize> {
        self.lock().best()
    }

    fn snapshot(&self) -> oniro::Result<serde_json::Value> {
        self.try_lock()?.snapshot()
    }

    fn restore(&mut self, snapshot: &serde_json::Value) -> oniro::Result<()> {
        self.try_lock()?.restore(snapshot)
    }

    fn experimental(&self) -> bool {
        PopulationController::experimental(&*self.lock())
    }
}

/// A run observer that offers a [`SharedPopulation`] and forwards every event to `inner`.
///
/// A population run refuses live config updates, so this observer requests none.
#[derive(Debug)]
pub struct PopulationObserver<O> {
    controller: SharedPopulation,
    inner: O,
}

impl<O> PopulationObserver<O> {
    /// Offers `controller` and forwards events to `inner`.
    #[must_use]
    pub const fn new(controller: SharedPopulation, inner: O) -> Self {
        Self { controller, inner }
    }
}

impl<O: RunObserver> RunObserver for PopulationObserver<O> {
    fn observe(&mut self, event: RunEvent<'_>) -> oniro::Result<()> {
        self.inner.observe(event)
    }

    fn config_updates(&mut self, _progress: &MetricEvent) -> oniro::Result<Vec<ConfigUpdate>> {
        Ok(Vec::new())
    }

    fn population(&mut self) -> Option<&mut dyn PopulationController> {
        Some(&mut self.controller)
    }
}

/// One arm of the in-run population measurement (`oniro-tune population`).
///
/// Every arm trains the same base config, so all of them collect the same environment transitions:
/// population members share the run's step budget.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum Arm {
    /// One run of the base config, without a population.
    #[default]
    Default,
    /// The population's initial members, never exploited.
    ///
    /// See [`AtunePopulation::with_exploit`].
    Static,
    /// PBT: an exploited member copies a better one and perturbs its values.
    ///
    /// It explores by [`Explore::Perturb`].
    Perturb,
    /// PB2: an exploited member copies a better one and takes values from a GP-UCB fit.
    ///
    /// It explores by [`Explore::Pb2`] in atune's default trust region.
    Pb2,
}

/// What [`run_arm`] trains. The default is one seed-0 run of [`Arm::Default`] without evaluation.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct ArmSpec {
    /// The arm.
    pub arm: Arm,
    /// The population size, 2 to [`MAX_POPULATION_MEMBERS`]; ignored by [`Arm::Default`].
    pub members: usize,
    /// The controller's seed: its initial members and round randomness.
    pub seed: u64,
    /// The run's `run.seed`; the base config's when `None`.
    pub run_seed: Option<u64>,
    /// Greedy evaluation episodes of the deployed policy after training; 0 skips evaluation.
    pub episodes: usize,
    /// Opt in to the experimental Dreamer and TD-MPC2 populations.
    pub experimental: bool,
}

/// One in-run evaluation of the deployed (for a population, the lead) member.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CurvePoint {
    /// Environment transitions the run had collected, `None` while it reported no count.
    pub transitions: Option<u64>,
    /// The greedy evaluation return.
    pub value: f64,
}

/// What one arm produced, written as the arm directory's `outcome.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ArmOutcome {
    /// The arm.
    pub arm: Arm,
    /// The members trained (1 for [`Arm::Default`]).
    pub members: usize,
    /// The controller seed (unused by [`Arm::Default`]).
    pub seed: u64,
    /// The run's `run.seed`.
    pub run_seed: u64,
    /// The run directory.
    pub run_dir: PathBuf,
    /// Environment transitions the run collected, `None` when it reported no count, as a
    /// GPU-resident run does.
    pub transitions: Option<u64>,
    /// The run's own `final_metric`.
    pub final_metric: f64,
    /// The deployed member's mean greedy return over `episodes`, when evaluated.
    pub eval_return: Option<f64>,
    /// The evaluation episodes behind `eval_return`.
    pub episodes: usize,
    /// The in-run evaluation curve, oldest first.
    pub curve: Vec<CurvePoint>,
    /// The controller's completed exploit rounds (0 for the default and static arms).
    pub rounds: u64,
    /// The deployed member's schedule, for a population arm.
    pub schedule: Option<Schedule>,
}

/// Trains one measurement arm into `out`, which must not exist: `base.toml` and `space.toml` hold
/// the inputs, `runs/` the run, and `outcome.json` the [`ArmOutcome`].
///
/// The space's single-valued keys are fixed overrides every arm applies to `base`; its other
/// axes, each a float or integer live key, are the population's member space. The run trains on
/// the calling thread under Oniro's managed lifecycle, and `cancel` stops it at its next progress
/// event.
///
/// # Errors
///
/// Returns [`TuneError::Space`] if the space keeps a growth policy, does not fit `base` or cannot
/// build the arm's controller, an error if the arm's config does not materialize, if `out` exists
/// or an arm file cannot be written, or if training, evaluation or reading the run's metadata
/// fails, and [`TuneError::Cancelled`] if `cancel` stops the arm.
pub fn run_arm(
    base: &BaseConfig,
    space: &OverlaySpace,
    spec: &ArmSpec,
    out: &Path,
    cancel: &Cancellation,
) -> Result<ArmOutcome> {
    if !space.policy().is_empty() {
        return Err(TuneError::Space(
            "an in-run population space must be closed: drop the growth policy".to_owned(),
        ));
    }
    space.validate_against(base)?;
    let mut config = space.fixed_config(base)?;
    if let Some(seed) = spec.run_seed {
        config.run.seed = seed;
    }
    let controller = match spec.arm {
        Arm::Default => None,
        arm => Some(controller(space, spec, arm)?),
    };
    if let Some(parent) = out.parent().filter(|parent| !parent.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(out).map_err(|error| {
        TuneError::Invocation(format!(
            "cannot create the arm directory {} (it must not exist): {error}",
            out.display()
        ))
    })?;
    config::write_create_new(&out.join("base.toml"), base.text())?;
    config::write_create_new(&out.join("space.toml"), space.source())?;
    let config = config.with_run_root(out.join("runs"));
    let watch = Arc::new(Mutex::new(Watch::default()));
    let observer = watcher(cancel.clone(), Arc::clone(&watch));
    let trained = match &controller {
        Some(shared) => oniro::run_training_with_observer(
            &config,
            None,
            PopulationObserver::new(shared.clone(), observer),
        ),
        None => oniro::run_training_with_observer(&config, None, observer),
    };
    let watch = take_watch(&watch)?;
    let result = match trained {
        Err(OniroError::Interrupted(step)) if watch.cancelled => {
            return Err(TuneError::Cancelled(format!(
                "the {:?} arm at iteration {step}",
                spec.arm
            )));
        }
        // Oniro left no run behind (it removes the directory it claimed for a config it refuses),
        // so the arm holds only what this call wrote: remove it, as for any other refused input,
        // so a corrected rerun can reuse `out`.
        Err(error) if no_run_left(&out.join("runs")) => {
            let error = TuneError::from(error);
            return Err(match discard_arm(out) {
                Ok(()) => error,
                Err(cleanup) => TuneError::Invocation(format!(
                    "{error}; the refused arm directory {} could not be removed: {cleanup}",
                    out.display()
                )),
            });
        }
        trained => trained?,
    };
    let cancelled = |when: &str| {
        cancel.is_cancelled().then(|| {
            TuneError::Cancelled(format!("the {:?} arm {when}; no outcome written", spec.arm))
        })
    };
    if let Some(error) = cancelled("after training") {
        return Err(error);
    }
    let eval_return = if spec.episodes == 0 {
        None
    } else {
        Some(oniro::evaluate_run(result.run_dir(), spec.episodes)?.mean_return())
    };
    // Evaluation has no interruption hook, so a signal during it is honored once it returns.
    if let Some(error) = cancelled("while evaluating") {
        return Err(error);
    }
    let (rounds, schedule) = match &controller {
        Some(shared) => {
            let controller = shared.lock();
            (
                controller.population().round(),
                Some(controller.schedule()?),
            )
        }
        None => (0, None),
    };
    let outcome = ArmOutcome {
        arm: spec.arm,
        members: controller.as_ref().map_or(1, |_| spec.members),
        seed: spec.seed,
        run_seed: config.run.seed,
        run_dir: result.run_dir().to_path_buf(),
        transitions: watch.transitions,
        final_metric: runtime::read_final_metric(result.run_metadata_path())?,
        eval_return,
        episodes: spec.episodes,
        curve: watch.curve,
        rounds,
        schedule,
    };
    let text = serde_json::to_string_pretty(&outcome)
        .map_err(|error| TuneError::Invocation(format!("cannot encode the outcome: {error}")))?;
    config::write_create_new(&out.join("outcome.json"), &(text + "\n"))?;
    Ok(outcome)
}

/// Whether a failed run left nothing under the arm's run root: Oniro removes the run directory of
/// a config it refuses, leaving the root empty, or never created the root.
#[must_use]
fn no_run_left(runs: &Path) -> bool {
    match fs::read_dir(runs) {
        Ok(mut entries) => entries.next().is_none(),
        Err(error) => error.kind() == ErrorKind::NotFound,
    }
}

/// Removes an arm directory holding only the two inputs [`run_arm`] wrote and an empty run root;
/// anything else in it makes a removal fail rather than be deleted.
fn discard_arm(out: &Path) -> io::Result<()> {
    fs::remove_file(out.join("base.toml"))?;
    fs::remove_file(out.join("space.toml"))?;
    match fs::remove_dir(out.join("runs")) {
        Err(error) if error.kind() != ErrorKind::NotFound => return Err(error),
        _ => {}
    }
    fs::remove_dir(out)
}

/// The population controller of a non-default arm, over the space's searched axes.
fn controller(space: &OverlaySpace, spec: &ArmSpec, arm: Arm) -> Result<SharedPopulation> {
    if !(2..=MAX_POPULATION_MEMBERS).contains(&spec.members) {
        return Err(TuneError::Space(format!(
            "a population arm needs 2 to {MAX_POPULATION_MEMBERS} members, got {}",
            spec.members
        )));
    }
    let axes = space
        .schema()
        .into_iter()
        .filter(|param| !param.distribution().is_single_valued())
        .cloned();
    let schema = SpaceSchema::try_new(axes).map_err(|error| TuneError::Space(error.to_string()))?;
    let explore = if arm == Arm::Pb2 {
        Explore::Pb2
    } else {
        Explore::Perturb
    };
    let population = InRunPopulation::builder(schema, spec.members)
        .seed(spec.seed)
        .explore(explore)
        .build()
        .map_err(|error| TuneError::Space(format!("in-run population: {error}")))?;
    Ok(SharedPopulation::new(
        AtunePopulation::try_new(population)?
            .with_experimental(spec.experimental)
            .with_exploit(arm != Arm::Static),
    ))
}

/// What the arm's observer records while the run trains.
#[derive(Debug, Default)]
struct Watch {
    curve: Vec<CurvePoint>,
    transitions: Option<u64>,
    cancelled: bool,
}

/// Records the in-run curve against the transitions collected so far, and stops the run once
/// `cancel` is set.
fn watcher(
    cancel: Cancellation,
    watch: Arc<Mutex<Watch>>,
) -> impl FnMut(RunEvent<'_>) -> oniro::Result<()> + 'static {
    move |event: RunEvent<'_>| {
        let RunEvent::Progress(metric) = event else {
            return Ok(());
        };
        let mut watch = watch.lock().map_err(|_| {
            OniroError::Component(
                "population watch mutex poisoned: a thread panicked while holding it".to_owned(),
            )
        })?;
        if cancel.is_cancelled() {
            watch.cancelled = true;
            return Err(OniroError::Interrupted(metric.step()));
        }
        if let Some(value) = runtime::tally(metric, &mut watch.transitions) {
            let transitions = watch.transitions;
            watch.curve.push(CurvePoint { transitions, value });
        }
        Ok(())
    }
}

fn take_watch(watch: &Mutex<Watch>) -> Result<Watch> {
    watch
        .lock()
        .map(|mut watch| mem::take(&mut *watch))
        .map_err(|_| {
            TuneError::Invocation(
                "population watch mutex poisoned: a thread panicked while holding it".to_owned(),
            )
        })
}

/// An assignment's values as numbers, refusing a categorical or boolean axis.
fn values(params: &Assignment) -> Result<BTreeMap<String, f64>> {
    params
        .iter()
        .map(|(key, value)| match *value {
            ParamValue::F64(number) => Ok((key.clone(), number)),
            #[expect(
                clippy::cast_precision_loss,
                reason = "integer hyperparameters are exact in f64 below 2^53, far beyond any tuned range"
            )]
            ParamValue::I64(number) => Ok((key.clone(), number as f64)),
            other => Err(TuneError::Space(format!(
                "in-run population key `{key}` must be a float or integer, got {other:?}"
            ))),
        })
        .collect()
}

fn updates(params: &Assignment) -> oniro::Result<Vec<ConfigUpdate>> {
    let values = values(params).map_err(|error| OniroError::Component(error.to_string()))?;
    Ok(values
        .into_iter()
        .map(|(key, value)| ConfigUpdate::new(key, value))
        .collect())
}

#[must_use]
fn atune_error(error: &atune::Error) -> OniroError {
    OniroError::Component(format!("atune in-run population: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{CURVE_KEY, TRANSITIONS_KEY};
    use atune::pb2::Explore;
    use atune::space::{Distribution, ParamSpec, SpaceSchema};
    use std::{fs, thread};

    #[must_use]
    fn space() -> SpaceSchema {
        SpaceSchema::try_new([
            ParamSpec::try_new(
                "ppo.learning_rate",
                Distribution::try_new_with_log_float(1e-4, 1e-2)
                    .expect("Distribution::try_new_with_log_float succeeds"),
            )
            .expect("ParamSpec::try_new succeeds"),
            ParamSpec::try_new(
                "ppo.epochs",
                Distribution::try_new_with_int(1, 8)
                    .expect("Distribution::try_new_with_int succeeds"),
            )
            .expect("ParamSpec::try_new succeeds"),
        ])
        .expect("SpaceSchema::try_new succeeds")
    }

    #[must_use]
    fn population(members: usize, explore: Explore) -> AtunePopulation {
        let population = InRunPopulation::builder(space(), members)
            .seed(3)
            .explore(explore)
            .build()
            .expect("build succeeds");
        AtunePopulation::try_new(population).expect("AtunePopulation::try_new succeeds")
    }

    #[must_use]
    fn reports(round: u32, members: usize) -> Vec<MemberReport> {
        (0..members)
            .map(|member| MemberReport {
                member,
                progress: f64::from(round) * 1000.0,
                fitness: f64::from(u32::try_from(member).expect("try_from succeeds"))
                    * f64::from(round),
                healthy: member != 0,
            })
            .collect()
    }

    #[test]
    fn params_are_every_axis_as_a_live_update() {
        let controller = population(4, Explore::Perturb);
        assert_eq!(PopulationController::members(&controller), 4);
        for member in 0..4 {
            let updates = controller.params(member).expect("params succeeds");
            let keys: Vec<_> = updates.iter().map(ConfigUpdate::key).collect();
            assert_eq!(keys, ["ppo.epochs", "ppo.learning_rate"]);
            let epochs = updates[0].value();
            assert!(epochs.fract() == 0.0 && (1.0..=8.0).contains(&epochs));
        }
        controller.params(4).expect_err("params is refused");
        assert_eq!(controller.best(), None);
    }

    #[test]
    fn a_poisoned_shared_population_returns_a_terminal_error() {
        let shared = SharedPopulation::new(population(2, Explore::Perturb));
        let poison = shared.clone();
        assert!(
            thread::spawn(move || {
                let _guard = poison.0.lock().expect("the lock is not poisoned");
                panic!("poison population lock");
            })
            .join()
            .is_err()
        );

        let error = PopulationController::params(&shared, 0)
            .expect_err("PopulationController::params is refused");
        assert!(error.to_string().contains("population mutex poisoned"));
        assert!(
            error
                .to_string()
                .contains("thread panicked while holding it")
        );
    }

    #[test]
    fn a_poisoned_shared_population_panics_in_infallible_access() {
        let shared = SharedPopulation::new(population(2, Explore::Perturb));
        let poison = shared.clone();
        assert!(
            thread::spawn(move || {
                let _guard = poison.0.lock().expect("the lock is not poisoned");
                panic!("poison population lock for infallible access");
            })
            .join()
            .is_err(),
            "holder thread must panic while holding lock"
        );

        assert!(
            thread::spawn(move || {
                let _guard = shared.lock();
            })
            .join()
            .is_err(),
            "infallible population access must panic on poisoned lock"
        );
    }

    #[test]
    fn a_poisoned_population_watch_stops_the_observer_with_an_error() {
        let watch = Arc::new(Mutex::new(Watch::default()));
        let poison = Arc::clone(&watch);
        assert!(
            thread::spawn(move || {
                let _guard = poison.lock().expect("the lock is not poisoned");
                panic!("poison population watch lock");
            })
            .join()
            .is_err()
        );

        let mut observe = watcher(Cancellation::new(), watch);
        let progress = MetricEvent::new(0, "train", "progress");
        let error = observe(RunEvent::Progress(&progress)).expect_err("observe is refused");
        assert!(
            error
                .to_string()
                .contains("population watch mutex poisoned")
        );
        assert!(
            error
                .to_string()
                .contains("thread panicked while holding it")
        );
    }

    #[test]
    fn a_boundary_must_report_every_member_once_in_order() {
        let mut controller = population(3, Explore::Perturb);
        let mut short = reports(1, 3);
        short.pop();
        controller.decide(1, &short).expect_err("decide is refused");
        let mut duplicated = reports(1, 3);
        duplicated[2].member = 1;
        controller
            .decide(1, &duplicated)
            .expect_err("decide is refused");
        assert_eq!(
            controller.population().round(),
            0,
            "a refused boundary reports nothing"
        );
        controller
            .decide(1, &reports(1, 3))
            .expect("decide succeeds");
    }

    #[test]
    fn exploits_copy_healthy_donors_and_the_schedule_follows_the_best_member() {
        for explore in [Explore::Perturb, Explore::Pb2] {
            let mut controller = population(4, explore);
            let mut exploited = false;
            for round in 1..=6 {
                let exploits = controller
                    .decide(u64::from(round), &reports(round, 4))
                    .expect("decide succeeds");
                for exploit in &exploits {
                    assert_ne!(exploit.donor, 0, "an unhealthy member never donates");
                    assert_eq!(exploit.updates.len(), 2);
                }
                exploited |= !exploits.is_empty();
            }
            assert!(exploited, "{explore:?} never exploited");
            assert_eq!(controller.best(), Some(3));
            let schedule = controller.schedule().expect("schedule succeeds");
            assert_eq!(schedule.member, 3);
            assert!(
                schedule.steps[0].progress.to_bits() == 0,
                "the root starts at progress 0"
            );
            assert!(
                schedule
                    .steps
                    .windows(2)
                    .all(|pair| pair[0].progress <= pair[1].progress)
            );
            assert!(schedule.steps.iter().all(|step| step.values.len() == 2));
            let json = serde_json::to_string(&schedule).expect("to_string succeeds");
            assert_eq!(
                serde_json::from_str::<Schedule>(&json).expect("from_str succeeds"),
                schedule
            );
        }
    }

    #[test]
    fn a_static_population_reports_but_never_exploits() {
        let mut controller = population(4, Explore::Perturb).with_exploit(false);
        let initial: Vec<_> = (0..4)
            .map(|m| controller.params(m).expect("params succeeds"))
            .collect();
        for round in 1..=6 {
            assert!(
                controller
                    .decide(u64::from(round), &reports(round, 4))
                    .expect("decide succeeds")
                    .is_empty()
            );
        }
        assert_eq!(controller.population().round(), 0);
        let after: Vec<_> = (0..4)
            .map(|m| controller.params(m).expect("params succeeds"))
            .collect();
        assert_eq!(initial, after, "a static member keeps its initial values");
        assert_eq!(controller.best(), Some(3));
        let schedule = controller.schedule().expect("schedule succeeds");
        assert_eq!(schedule.member, 3);
        assert_eq!(
            schedule.steps.len(),
            1,
            "a static member's schedule is its root"
        );
        assert_eq!(
            controller.population().observations(),
            0,
            "a static population never reports to atune"
        );

        let snapshot = controller.snapshot().expect("snapshot succeeds");
        let mut restored = population(4, Explore::Perturb).with_exploit(false);
        restored.restore(&snapshot).expect("restore succeeds");
        assert_eq!(restored.best(), Some(3));
        assert!(
            population(4, Explore::Perturb).restore(&snapshot).is_err(),
            "an exploiting population refuses a static checkpoint"
        );
        let atune = population(4, Explore::Perturb)
            .snapshot()
            .expect("snapshot succeeds");
        assert!(
            population(4, Explore::Perturb)
                .with_exploit(false)
                .restore(&atune)
                .is_err(),
            "a static population refuses an atune checkpoint"
        );
        assert!(
            population(3, Explore::Perturb)
                .with_exploit(false)
                .restore(&snapshot)
                .is_err(),
            "a static population refuses another size"
        );
    }

    /// Configuration inputs for a population arm fixture.
    struct ArmInputs {
        /// Default base configuration.
        base: BaseConfig,
        /// Parsed hyperparameter overlay.
        space: OverlaySpace,
    }

    #[must_use]
    fn arm_inputs(space: &str) -> ArmInputs {
        ArmInputs {
            base: BaseConfig::default_config().expect("BaseConfig::default_config succeeds"),
            space: crate::parse_overlay(space).expect("parse_overlay succeeds"),
        }
    }

    #[must_use]
    fn arm(arm: Arm, members: usize) -> ArmSpec {
        ArmSpec {
            arm,
            members,
            seed: 1,
            run_seed: None,
            episodes: 0,
            experimental: false,
        }
    }

    #[test]
    fn an_arm_refuses_its_inputs_before_creating_its_directory() {
        let tmp = tempfile::tempdir().expect("tempdir succeeds");
        let out = tmp.path().join("arm");
        let cancel = Cancellation::new();
        let ArmInputs { base, space } = arm_inputs(
            r#"
            [space]
            "ppo.learning_rate" = "loguniform(1e-4, 1e-2)"
            "#,
        );
        for members in [0, 1, MAX_POPULATION_MEMBERS + 1] {
            let error = run_arm(&base, &space, &arm(Arm::Pb2, members), &out, &cancel)
                .expect_err("run_arm is refused")
                .to_string();
            assert!(error.contains("2 to 16 members"), "{error}");
        }
        let ArmInputs {
            space: categorical, ..
        } = arm_inputs(
            r#"
            [space]
            "ppo.learning_rate" = "loguniform(1e-4, 1e-2)"
            "ppo.clip" = "choice(0.1, 0.2)"
            "#,
        );
        let error = run_arm(&base, &categorical, &arm(Arm::Perturb, 2), &out, &cancel)
            .expect_err("run_arm is refused")
            .to_string();
        assert!(error.contains("in-run population"), "{error}");
        let ArmInputs { space: unknown, .. } = arm_inputs(
            r#"
            [space]
            "ppo.no_such_key" = "uniform(0.0, 1.0)"
            "#,
        );
        let error = run_arm(&base, &unknown, &arm(Arm::Default, 1), &out, &cancel)
            .expect_err("run_arm is refused")
            .to_string();
        assert!(error.contains("ppo.no_such_key"), "{error}");
        // A config Oniro refuses at run start leaves no arm either: the default config trains
        // REINFORCE, which hosts no population.
        let error = run_arm(&base, &space, &arm(Arm::Static, 2), &out, &cancel)
            .expect_err("run_arm is refused")
            .to_string();
        assert!(error.contains("hosts no in-run population"), "{error}");
        assert!(!out.exists(), "a refused arm creates nothing");
        fs::create_dir(&out).expect("create_dir succeeds");
        let error = run_arm(&base, &space, &arm(Arm::Static, 2), &out, &cancel)
            .expect_err("run_arm is refused")
            .to_string();
        assert!(error.contains("must not exist"), "{error}");
    }

    #[test]
    fn a_snapshot_restores_the_same_decisions() {
        let mut original = population(3, Explore::Pb2);
        for round in 1..=2 {
            original
                .decide(u64::from(round), &reports(round, 3))
                .expect("decide succeeds");
        }
        let snapshot = original.snapshot().expect("snapshot succeeds");
        let mut restored = population(3, Explore::Pb2);
        restored.restore(&snapshot).expect("restore succeeds");
        for round in 3..=5 {
            assert_eq!(
                original
                    .decide(u64::from(round), &reports(round, 3))
                    .expect("decide succeeds"),
                restored
                    .decide(u64::from(round), &reports(round, 3))
                    .expect("decide succeeds")
            );
        }
        assert_eq!(
            original.schedule().expect("schedule succeeds"),
            restored.schedule().expect("schedule succeeds")
        );
        assert!(
            restored
                .restore(&serde_json::json!({"kind": "tpe"}))
                .is_err()
        );
    }

    #[test]
    fn an_oversized_population_is_refused() {
        let large = InRunPopulation::builder(space(), MAX_POPULATION_MEMBERS + 1)
            .build()
            .expect("build succeeds");
        AtunePopulation::try_new(large).expect_err("AtunePopulation::try_new is refused");
    }

    /// A GPU-resident run reports progress without a count, which is not the same as collecting
    /// nothing: `outcome.json` must say null, not 0.
    #[test]
    fn an_uncounted_run_reports_no_transitions_rather_than_zero() {
        let watch = Arc::new(Mutex::new(Watch::default()));
        let mut observe = watcher(Cancellation::default(), Arc::clone(&watch));
        let progress = MetricEvent::new(1, "train", "progress").with_value(CURVE_KEY, 2.0);
        observe(RunEvent::Progress(&progress)).expect("observe succeeds");
        let counted = MetricEvent::new(2, "train", "progress")
            .with_value(TRANSITIONS_KEY, 8.0)
            .with_value(CURVE_KEY, 3.0);

        let seen = watch.lock().expect("the lock is not poisoned");
        assert!(
            serde_json::to_value(seen.transitions)
                .expect("to_value succeeds")
                .is_null()
        );
        assert!(
            serde_json::to_value(seen.curve[0]).expect("to_value succeeds")["transitions"]
                .is_null()
        );
        drop(seen);

        observe(RunEvent::Progress(&counted)).expect("observe succeeds");
        let seen = watch.lock().expect("the lock is not poisoned");
        assert_eq!(
            serde_json::to_value(seen.transitions).expect("to_value succeeds"),
            8
        );
        assert_eq!(
            serde_json::to_value(seen.curve[1]).expect("to_value succeeds")["transitions"],
            8
        );
    }

    #[test]
    fn the_observer_offers_the_shared_controller_and_forwards_events() {
        let shared = SharedPopulation::new(population(2, Explore::Perturb).with_experimental(true));
        let mut seen = 0;
        let mut observer = PopulationObserver::new(shared.clone(), |_: RunEvent<'_>| {
            seen += 1;
            Ok(())
        });
        let offered = observer.population().expect("population succeeds");
        assert!(offered.experimental());
        offered.decide(1, &reports(1, 2)).expect("decide succeeds");
        let event = MetricEvent::new(1, "train", "train.return");
        observer
            .observe(RunEvent::Progress(&event))
            .expect("observe succeeds");
        assert!(
            observer
                .config_updates(&event)
                .expect("config_updates succeeds")
                .is_empty()
        );
        drop(observer);
        assert_eq!(seen, 1);
        assert_eq!(shared.lock().population().round(), 1);
    }

    /// Every measurement arm trains the same tiny CPU PPO config to the same transitions, writes its
    /// outcome, and only the exploiting arms run exploit rounds.
    #[test]
    #[ignore = "trains real Oniro runs; run on a runtime host"]
    fn every_arm_trains_at_equal_transitions_and_writes_its_outcome() {
        let tmp = tempfile::tempdir().expect("tempdir succeeds");
        let mut config = oniro::RunConfig::default()
            .with_steps(6)
            .with_tier(oniro::Tier::Cpu);
        config.train.algo = "ppo".to_owned();
        config.train.env = "cartpole".to_owned();
        config.run.num_envs = 2;
        config.ppo.hidden = 16;
        config.ppo.rollout_steps = 32;
        config.ppo.eval_every = 2;
        config.ppo.eval_episodes = 2;
        config.ppo.eval_max_steps = 100;
        let base =
            BaseConfig::from_toml_str(&config.to_toml_string().expect("to_toml_string succeeds"))
                .expect("BaseConfig::from_toml_str succeeds");
        let space = crate::parse_overlay(
            r#"
            [space]
            "ppo.learning_rate" = "loguniform(1e-4, 1e-2)"
            "#,
        )
        .expect("parse_overlay succeeds");
        let cancel = Cancellation::new();
        let mut transitions = Vec::new();
        for which in [Arm::Default, Arm::Static, Arm::Perturb, Arm::Pb2] {
            let out = tmp.path().join(format!("{which:?}"));
            let spec = ArmSpec {
                episodes: 2,
                ..arm(which, 2)
            };
            let outcome = run_arm(&base, &space, &spec, &out, &cancel).expect("run_arm succeeds");
            let written: ArmOutcome = serde_json::from_str(
                &fs::read_to_string(out.join("outcome.json")).expect("read_to_string succeeds"),
            )
            .expect("from_str succeeds");
            assert_eq!(written, outcome);
            assert!(outcome.run_dir.starts_with(out.join("runs")));
            assert!(
                !outcome.curve.is_empty(),
                "{which:?} recorded no evaluation"
            );
            assert!(outcome.eval_return.is_some_and(f64::is_finite));
            assert_eq!(outcome.schedule.is_some(), which != Arm::Default);
            match which {
                Arm::Default | Arm::Static => assert_eq!(outcome.rounds, 0, "{which:?}"),
                Arm::Perturb | Arm::Pb2 => assert!(outcome.rounds >= 1, "{which:?}"),
            }
            transitions.push(outcome.transitions);
        }
        assert!(transitions[0].is_some_and(|count| count > 0));
        assert!(
            transitions.iter().all(|&count| count == transitions[0]),
            "arms collected different transitions: {transitions:?}"
        );
    }

    /// A real two-member CPU PPO population trains, deploys a member and exports its schedule.
    #[test]
    #[ignore = "trains a real Oniro run; run on a runtime host"]
    fn a_ppo_population_trains_and_exports_its_schedule() {
        let tmp = tempfile::tempdir().expect("tempdir succeeds");
        let mut config = oniro::RunConfig::default()
            .with_run_root(tmp.path().join("runs"))
            .with_steps(6)
            .with_tier(oniro::Tier::Cpu);
        config.train.algo = "ppo".to_owned();
        config.train.env = "cartpole".to_owned();
        config.run.num_envs = 2;
        config.ppo.hidden = 16;
        config.ppo.rollout_steps = 32;
        config.ppo.eval_every = 2;
        config.ppo.eval_episodes = 2;
        config.ppo.eval_max_steps = 100;
        let space = SpaceSchema::try_new([ParamSpec::try_new(
            "ppo.learning_rate",
            Distribution::try_new_with_log_float(1e-4, 1e-2)
                .expect("Distribution::try_new_with_log_float succeeds"),
        )
        .expect("ParamSpec::try_new succeeds")])
        .expect("SpaceSchema::try_new succeeds");
        let population = InRunPopulation::builder(space, 2)
            .seed(1)
            .build()
            .expect("build succeeds");
        let shared = SharedPopulation::new(
            AtunePopulation::try_new(population).expect("AtunePopulation::try_new succeeds"),
        );
        let observer = PopulationObserver::new(shared.clone(), |_: RunEvent<'_>| Ok(()));
        let result = oniro::run_training_with_observer(&config, None, observer)
            .expect("run_training_with_observer succeeds");
        assert!(
            result
                .run_dir()
                .join("checkpoints/population.json")
                .is_file()
        );
        let controller = shared.lock();
        assert!(controller.population().round() >= 1);
        let schedule = controller.schedule().expect("schedule succeeds");
        assert!(schedule.member < 2);
        assert!(
            schedule
                .steps
                .iter()
                .all(|step| step.values.contains_key("ppo.learning_rate"))
        );
    }
}
