//! The ambient per-run progress seam every trainer reports to: the thread-local observer hub,
//! its per-iteration and per-round ticks, live config updates and the in-run population.
//!
//! Trainers sit below the run orchestrator (`crate::run`), so the seam they call lives here, below
//! both, following [`crate::toolkit::transitions`]: CPU trainers, the shared model-based round loop
//! and the GPU-resident tier tick here without reaching up into `crate::run`. The run layer owns
//! only the installation: it builds the adapters (`run::observer`) and hands them to
//! [`install_observer_hub`] for the run's lifetime. Outside a managed run every function below is a
//! no-op.

use std::cell::RefCell;
use std::path::Path;

use crate::toolkit::checkpoint::PopulationRecord;
use crate::toolkit::health::Health;
#[cfg(test)]
use crate::toolkit::transitions::total as transitions_total;
use crate::toolkit::{checkpoint, transitions};
use crate::{RunConfig, RunEvent, RunObserver};
use std::collections::BTreeSet;
use std::mem;

/// Whether a run hosts an in-run population.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PopulationHosting {
    No,
    Yes,
    /// Only for a controller that opts in ([`crate::PopulationController::experimental`]): the
    /// population's benefit for this family is unmeasured.
    Experimental,
}

// ---- The ambient per-run observer. -------------------------------------------------------------
//
// Two things a long run needs that `Algo::train`'s signature does not carry:
//
// 1. an ABORT channel. `crate::run_training` is a single blocking call with no yield point, so a
//    Python caller (`crates/oniro_py`) cannot poll `Python::check_signals()` and Ctrl-C during
//    `oniro.train(...)` is merely queued until the (multi-minute) run returns. The caller's
//    [`crate::IterationHook`] is that yield point.
// 2. a partial curve that survives a process crash (appends are not fsync'd, so not power
//    loss). Every trainer materialises its `Vec<MetricEvent>` only after its loop finishes —
//    the per-algorithm event names and value keys are built by chunking accumulated `Vec<f32>`s
//    — so on its own a run interrupted (or failed in its end-of-run checkpoint save) would write
//    no `metrics.jsonl` at all, discarding a curve that had already been computed. Every trainer —
//    CPU and GPU-resident alike — therefore streams a GENERIC point per completed iteration/round
//    through here ([`iteration_tick`] / [`round_tick`] / [`resident_tick`]), and each CPU `run_*`
//    wrapper hands over the algorithm's OWN events through [`checkpoint_after_events`] the moment
//    it has chunked them — which is BEFORE its fallible end-of-run checkpoint save, so an ENOSPC
//    there cannot eat a finished run's curve. The resident wrappers have no such handover
//    point (they checkpoint INSIDE the trainer and their events are built afterwards, by
//    `wedge_algo::wedge_outcome`), so on that tier a failed save leaves the generic stream behind
//    rather than the algorithm's own events — still the whole curve, under the generic name.
//
// It is AMBIENT (a thread-local installed around `algo.train` and metric finalization) rather than a
// parameter because the parameter would have to be threaded through `Algo::train`, its six family
// impls, the ~20 tier-dispatch free fns behind them and every trainer entry point — a signature
// change across a dozen files to reach a dozen loop bodies. `run_training_impl` installs it on the
// thread that calls the trainer, which is the thread the training loop runs on; a trainer driven
// any other way (the direct library entry points, the browser `StepTrainer`, the wedge `*_browser`
// loops) finds no observer and every tick below is a no-op.

thread_local! {
    /// Observer adapters installed for the run in progress on this thread.
    static OBSERVER: RefCell<Option<ObserverHub>> = const { RefCell::new(None) };
}

/// Fan-out for the real run-observation seam. The filesystem, tracing, caller observer, and
/// iteration hook are independent adapters with one small event interface.
struct ObserverHub {
    observers: Vec<Box<dyn RunObserver>>,
    metrics_finalized: bool,
    live: LiveConfig,
    /// Each member's run config once the trainer has started its population
    /// ([`population_start`]); `None` for a run without one.
    population: Option<Vec<RunConfig>>,
}

impl ObserverHub {
    fn observe(&mut self, event: RunEvent<'_>) -> crate::Result<()> {
        if self.metrics_finalized && matches!(event, RunEvent::MetricsFinalized(_)) {
            return Ok(());
        }
        // The finalized curve keeps every applied live update after the algorithm's own events.
        let merged: Vec<crate::MetricEvent>;
        let event = match event {
            RunEvent::MetricsFinalized(events) if !self.live.log.is_empty() => {
                merged = events.iter().chain(&self.live.log).cloned().collect();
                RunEvent::MetricsFinalized(&merged)
            }
            event => event,
        };

        // Notify every adapter even when one rejects the event. This preserves the partial curve
        // and diagnostic trace before returning the first error that aborts training.
        let mut first_error = None;
        for observer in &mut self.observers {
            if let Err(error) = observer.observe(event)
                && first_error.is_none()
            {
                first_error = Some(error);
            }
        }

        if first_error.is_none() && matches!(event, RunEvent::MetricsFinalized(_)) {
            self.metrics_finalized = true;
        }

        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// Ask every observer for live config updates after `progress`, then apply, report and log
    /// them ([`LiveConfig::apply`]).
    fn collect_live_updates(&mut self, progress: &crate::MetricEvent) -> crate::Result<()> {
        let mut updates = Vec::new();
        for observer in &mut self.observers {
            updates.extend(observer.config_updates(progress)?);
        }
        if updates.is_empty() {
            return Ok(());
        }
        if self.population.is_some() {
            return Err(crate::OniroError::InvalidConfig(
                "a population run takes its members' config updates only from its population \
                 controller"
                    .into(),
            ));
        }
        let event = self.live.apply(progress.step(), &updates)?;
        self.observe(RunEvent::ConfigUpdated(&event))?;
        self.live.log.push(event);
        Ok(())
    }
}

// ---- Live config updates. ---------------------------------------------------
//
// After each completed iteration's progress event the hub asks every observer for config updates
// ([`RunObserver::config_updates`]). It checks each against the run's allow-list (the algorithm's
// `Algo::live_config_keys` at the resolved action space and tier: non-identity numeric keys the
// trainer re-reads at its next boundary; an integer field takes only a whole value), applies them to its copy of the run config, validates that
// copy, reports and logs them, and leaves them pending for the trainer's [`take_live_update`].

/// The run's live-update state: the allow-list, the run config with every applied update, the
/// keys the trainer has not yet taken, and the applied-update log.
pub(crate) struct LiveConfig {
    keys: &'static [&'static str],
    /// `None` outside a managed run (test hubs), which accepts no update.
    config: Option<RunConfig>,
    /// Why this run accepts no update, when `keys` is empty.
    refusal: String,
    pending: BTreeSet<&'static str>,
    log: Vec<crate::MetricEvent>,
    /// Whether the run's algorithm hosts an in-run population at its tier.
    hosts_population: PopulationHosting,
}

impl LiveConfig {
    pub(crate) fn none() -> Self {
        Self {
            keys: &[],
            config: None,
            refusal: "this run accepts no live config updates".to_string(),
            pending: BTreeSet::default(),
            log: Vec::new(),
            hosts_population: PopulationHosting::No,
        }
    }

    /// The live state of a managed run: its allow-list `keys`, its run `config`, the `refusal`
    /// given when `keys` is empty, and whether its algorithm hosts an in-run population at its
    /// tier. The run layer derives these from the registry (`run::observer::live_config_for_run`).
    pub(crate) fn new(
        keys: &'static [&'static str],
        config: &RunConfig,
        refusal: String,
        hosts_population: PopulationHosting,
    ) -> Self {
        Self {
            keys,
            config: Some(config.clone()),
            refusal,
            hosts_population,
            ..Self::none()
        }
    }

    /// Apply `updates` to a copy of the run config and validate it, returning the
    /// `config.update` event of the effective values. Nothing changes on refusal.
    fn apply(
        &mut self,
        step: u64,
        updates: &[crate::ConfigUpdate],
    ) -> crate::Result<crate::MetricEvent> {
        let Some(config) = self.config.as_ref().filter(|_| !self.keys.is_empty()) else {
            return Err(crate::OniroError::InvalidConfig(self.refusal.clone()));
        };
        let (revised, keys) = apply_updates(self.keys, config, updates)?;
        let event = update_event(step, &revised, &keys)?;
        self.pending.extend(keys);
        self.config = Some(revised);
        Ok(event)
    }
}

/// `config` with `updates` applied and validated, and the keys they set. Every key must be in
/// `allowed`, the run's allow-list.
fn apply_updates(
    allowed: &'static [&'static str],
    config: &RunConfig,
    updates: &[crate::ConfigUpdate],
) -> crate::Result<(RunConfig, Vec<&'static str>)> {
    let refuse = |message: String| Err(crate::OniroError::InvalidConfig(message));
    let mut table = toml::Table::try_from(config)?;
    let mut keys = Vec::with_capacity(updates.len());
    for update in updates {
        let Some(key) = allowed.iter().find(|key| **key == update.key()) else {
            return refuse(format!(
                "live config key {:?} is not updatable in this run (allowed: {})",
                update.key(),
                allowed.join(", ")
            ));
        };
        if !update.value().is_finite() {
            return refuse(format!("live config value of {key} must be finite"));
        }
        let (section, field) = key.split_once('.').expect("live keys are `section.field`");
        let section = table
            .get_mut(section)
            .and_then(toml::Value::as_table_mut)
            .expect("every live key's section serializes");
        // An integer field (a planner's horizon or sample count) takes only a whole value.
        let value = if section.get(field).is_some_and(toml::Value::is_integer) {
            let value = update.value();
            if value.fract() != 0.0 || !(0.0..=i64::MAX as f64).contains(&value) {
                return refuse(format!(
                    "live config value of {key} must be a non-negative whole number, not {value}"
                ));
            }
            toml::Value::Integer(value as i64)
        } else {
            toml::Value::Float(update.value())
        };
        section.insert(field.to_string(), value);
        keys.push(*key);
    }
    let revised: RunConfig = toml::Value::Table(table).try_into()?;
    revised.validate()?;
    Ok((revised, keys))
}

/// The `config.update` event at `step` of `keys`' effective values in `config` (an `f32` field
/// rounds, so the value is read back from the config).
fn update_event(
    step: u64,
    config: &RunConfig,
    keys: &[&'static str],
) -> crate::Result<crate::MetricEvent> {
    let effective = toml::Table::try_from(config)?;
    let mut event = crate::MetricEvent::new(step, "config", "config.update");
    for key in keys {
        let (section, field) = key.split_once('.').expect("live keys are `section.field`");
        if let Some(value) = effective
            .get(section)
            .and_then(|section| section.get(field))
            .and_then(|value| {
                value
                    .as_float()
                    .or_else(|| value.as_integer().map(|value| value as f64))
            })
        {
            event = event.with_value(*key, value);
        }
    }
    Ok(event)
}

/// Live configuration changes pending at the next trainer boundary.
pub(crate) struct LiveUpdate {
    /// The run configuration with all live updates applied.
    pub(crate) config: RunConfig,
    /// Keys updated since the previous call.
    pub(crate) keys: BTreeSet<&'static str>,
}

/// The run config with every live update applied so far, and the keys updated since the last
/// call, when any were; `None` otherwise and outside a managed run. A trainer whose algorithm
/// declares live keys calls this after each iteration tick and re-reads exactly those keys.
#[must_use]
pub(crate) fn take_live_update() -> Option<LiveUpdate> {
    with_observer(|observer| {
        let live = &mut observer.live;
        if live.pending.is_empty() {
            return None;
        }
        let config = live.config.clone()?;
        Some(LiveUpdate {
            config,
            keys: mem::take(&mut live.pending),
        })
    })
    .flatten()
}

// ---- In-run populations. -----------------------------------------------------
//
// One observer may offer a [`crate::PopulationController`]. The hub owns each member's run config
// (the run config with the member's live-key values applied through the allow-list and
// validation) and logs every change as a `config.update` event tagged with `member` (and `donor`
// for an exploit); the trainer owns the learners and applies the decisions.

impl ObserverHub {
    /// The one controller the observers offer, if any.
    fn controller(&mut self) -> crate::Result<Option<&mut dyn crate::PopulationController>> {
        let mut found = None;
        for observer in &mut self.observers {
            if let Some(controller) = observer.population() {
                if found.is_some() {
                    return Err(crate::OniroError::InvalidConfig(
                        "more than one run observer offers a population controller".into(),
                    ));
                }
                found = Some(controller);
            }
        }
        Ok(found)
    }

    /// Apply `updates` to `base` for `member`, then report and log the member's resulting value of
    /// every allow-listed key (an exploit's recipient inherits the donor's values it does not
    /// update).
    fn member_update(
        &mut self,
        step: u64,
        member: usize,
        donor: Option<usize>,
        base: &RunConfig,
        updates: &[crate::ConfigUpdate],
    ) -> crate::Result<RunConfig> {
        let (config, _) = apply_updates(self.live.keys, base, updates)?;
        let mut event =
            update_event(step, &config, self.live.keys)?.with_value("member", member as f64);
        if let Some(donor) = donor {
            event = event.with_value("donor", donor as f64);
        }
        self.observe(RunEvent::ConfigUpdated(&event))?;
        self.live.log.push(event);
        Ok(config)
    }
}

/// Refuse a population controller the run cannot host, before training starts.
pub(crate) fn admit_population(config: &RunConfig, tier: crate::Tier) -> crate::Result<()> {
    with_observer(|hub| {
        let hosts_population = hub.live.hosts_population;
        let Some(controller) = hub.controller()? else {
            return Ok(());
        };
        let members = controller.members();
        match hosts_population {
            PopulationHosting::No => {
                return Err(crate::OniroError::InvalidConfig(format!(
                    "train.algo {:?} at tier {tier:?} hosts no in-run population (CPU SAC and PPO \
                     do, and CPU Dreamer and TD-MPC2 as experiments)",
                    config.train.algo
                )));
            }
            PopulationHosting::Experimental if !controller.experimental() => {
                return Err(crate::OniroError::InvalidConfig(format!(
                    "an in-run population of train.algo {:?} is an unmeasured experiment; its \
                     controller must opt in (PopulationController::experimental)",
                    config.train.algo
                )));
            }
            _ => {}
        }
        if !(1..=crate::MAX_POPULATION_MEMBERS).contains(&members) {
            return Err(crate::OniroError::InvalidConfig(format!(
                "a population has 1 to {} members, not {members}",
                crate::MAX_POPULATION_MEMBERS
            )));
        }
        Ok(())
    })
    .unwrap_or(Ok(()))
}

/// The population size when the run hosts one; `None` otherwise and outside a managed run.
pub(crate) fn population_members() -> crate::Result<Option<usize>> {
    with_observer(|hub| Ok(hub.controller()?.map(|controller| controller.members())))
        .unwrap_or(Ok(None))
}

/// Restore the controller from a resumed checkpoint's snapshot, before [`population_start`].
fn population_restore(snapshot: &serde_json::Value) -> crate::Result<()> {
    with_observer(|hub| match hub.controller()? {
        Some(controller) => controller.restore(snapshot),
        None => Ok(()),
    })
    .unwrap_or(Ok(()))
}

/// The population record of a run that hosts a population and resumes the checkpoint directory
/// `checkpoints`, with the controller restored from it; `None` for a fresh run or one without a
/// population. A population resumes only a population checkpoint of its own size.
pub(crate) fn population_resume(
    checkpoints: Option<&Path>,
) -> crate::Result<Option<PopulationRecord>> {
    let (Some(members), Some(dir)) = (population_members()?, checkpoints) else {
        return Ok(None);
    };
    let record = checkpoint::load_population(dir)?.ok_or_else(|| {
        crate::OniroError::InvalidConfig(
            "a population run resumes only a population checkpoint".into(),
        )
    })?;
    if record.members != members {
        return Err(crate::OniroError::InvalidConfig(format!(
            "the checkpoint holds a population of {}, the controller {members}",
            record.members
        )));
    }
    population_restore(&record.controller)?;
    Ok(Some(record))
}

/// Start the run's population: each member's run config, logged at step 0; `None` for a run
/// without one.
pub(crate) fn population_start() -> crate::Result<Option<Vec<RunConfig>>> {
    with_observer(|hub| {
        let Some(controller) = hub.controller()? else {
            return Ok(None);
        };
        let params = (0..controller.members())
            .map(|member| controller.params(member))
            .collect::<crate::Result<Vec<_>>>()?;
        let Some(base) = hub.live.config.clone() else {
            return Err(crate::OniroError::InvalidConfig(
                "an in-run population needs a managed run".into(),
            ));
        };
        // Refuse any member before logging one, so a population refused at its start leaves no
        // event and therefore no run directory, whichever member is invalid.
        for updates in &params {
            apply_updates(hub.live.keys, &base, updates)?;
        }
        let members = params
            .iter()
            .enumerate()
            .map(|(member, updates)| hub.member_update(0, member, None, &base, updates))
            .collect::<crate::Result<Vec<_>>>()?;
        hub.population = Some(members.clone());
        Ok(Some(members))
    })
    .unwrap_or(Ok(None))
}

/// A validated and logged population exploit.
pub(crate) struct PopulationExploit {
    /// Member that receives the copied learning state.
    pub(crate) recipient: usize,
    /// Member whose learning state is copied.
    pub(crate) donor: usize,
    /// Run configuration for the recipient after the exploit.
    pub(crate) config: RunConfig,
}

/// Report every member at the evaluation boundary `step` and return the exploits in the
/// order the trainer applies them.
pub(crate) fn population_decide(
    step: u64,
    reports: &[crate::MemberReport],
) -> crate::Result<Vec<PopulationExploit>> {
    with_observer(|hub| {
        let Some(controller) = hub.controller()? else {
            return Ok(Vec::new());
        };
        let exploits = controller.decide(step, reports)?;
        let mut applied = Vec::with_capacity(exploits.len());
        for exploit in exploits {
            let members = hub.population.as_ref().map_or(0, Vec::len);
            let crate::MemberExploit {
                recipient,
                donor,
                updates,
            } = exploit;
            if recipient >= members || donor >= members || recipient == donor {
                return Err(crate::OniroError::InvalidConfig(format!(
                    "population exploit {donor} -> {recipient} is not a copy between two of \
                     the {members} members"
                )));
            }
            let base = hub.population.as_ref().expect("checked above")[donor].clone();
            let config = hub.member_update(step, recipient, Some(donor), &base, &updates)?;
            hub.population.as_mut().expect("checked above")[recipient] = config.clone();
            applied.push(PopulationExploit {
                recipient,
                donor,
                config,
            });
        }
        Ok(applied)
    })
    .unwrap_or(Ok(Vec::new()))
}

/// The member the controller would deploy; `None` without a population or a decision yet.
pub(crate) fn population_best() -> crate::Result<Option<usize>> {
    with_observer(|hub| {
        let members = hub.population.as_ref().map_or(0, Vec::len);
        match hub.controller()?.and_then(|controller| controller.best()) {
            Some(best) if best >= members => Err(crate::OniroError::InvalidConfig(format!(
                "the population controller names member {best} of {members} as its best"
            ))),
            best => Ok(best),
        }
    })
    .unwrap_or(Ok(None))
}

/// The controller's snapshot for the run's checkpoint; `None` without a population.
pub(crate) fn population_snapshot() -> crate::Result<Option<serde_json::Value>> {
    with_observer(|hub| {
        hub.controller()?
            .map(|controller| controller.snapshot())
            .transpose()
    })
    .unwrap_or(Ok(None))
}

/// Removes the observer hub again when training ends or unwinds.
pub(crate) struct InstalledObserver;

impl Drop for InstalledObserver {
    fn drop(&mut self) {
        OBSERVER.with(|slot| slot.borrow_mut().take());
        transitions::clear();
    }
}

/// Install `observers` as this thread's run observer hub, with the run's `live` config state, and
/// start counting its transitions; the returned guard removes both again.
#[must_use]
pub(crate) fn install_observer_hub(
    observers: Vec<Box<dyn RunObserver>>,
    live: LiveConfig,
) -> InstalledObserver {
    OBSERVER.with(|slot| {
        *slot.borrow_mut() = Some(ObserverHub {
            observers,
            metrics_finalized: false,
            live,
            population: None,
        });
    });
    transitions::install();
    InstalledObserver
}

/// Run a closure against the installed observer hub.
///
/// The hub is taken for the duration because adapters can execute foreign caller code. A re-entrant
/// Oniro call on the same thread therefore sees no ambient observer instead of panicking on a
/// second `RefCell` borrow; only its transition counts, kept outside the hub
/// ([`crate::toolkit::transitions`]), reach the run.
fn with_observer<T>(f: impl FnOnce(&mut ObserverHub) -> T) -> Option<T> {
    let mut observer = OBSERVER.with(|slot| slot.borrow_mut().take())?;
    let output = f(&mut observer);
    OBSERVER.with(|slot| *slot.borrow_mut() = Some(observer));
    Some(output)
}

/// Stream one generic completed-unit metric, then offer every caller its observation boundary.
fn curve_tick(
    index: u64,
    name: &str,
    loss: Option<f32>,
    eval_return: Option<f32>,
    health: Option<&Health>,
    values: &[(String, f64)],
) -> crate::Result<()> {
    with_observer(|observer| {
        let mut event = crate::MetricEvent::new(index, "train", name);
        if let Some(loss) = loss {
            event = event.with_value("loss", f64::from(loss));
        }
        if let Some(ret) = eval_return {
            event = event.with_value("return", f64::from(ret));
        }
        if let Some(health) = health {
            event = health.annotate(event);
        }
        for (key, value) in values {
            event = event.with_value(key.clone(), *value);
        }
        let stepped = transitions::take_since_progress();
        if stepped > 0 {
            event = event.with_value("transitions", stepped as f64);
        }
        observer.observe(RunEvent::Progress(&event))?;
        observer.collect_live_updates(&event)
    })
    .unwrap_or(Ok(()))
}

/// Per-iteration seam for CPU REINFORCE, PPO, and SAC trainers.
pub(crate) fn iteration_tick(
    iteration: u64,
    loss: f32,
    eval_return: Option<f32>,
) -> crate::Result<()> {
    curve_tick(iteration, "iteration", Some(loss), eval_return, None, &[])
}

/// [`iteration_tick`] carrying the update's `health.*` diagnostics and further
/// values (an in-run population's per-member returns and lead member).
pub(crate) fn iteration_tick_with_values(
    iteration: u64,
    loss: f32,
    eval_return: Option<f32>,
    health: &Health,
    values: &[(String, f64)],
) -> crate::Result<()> {
    curve_tick(
        iteration,
        "iteration",
        Some(loss),
        eval_return,
        Some(health),
        values,
    )
}

/// Per-round seam for model-based CPU trainers, carrying the round's `health.*` diagnostics when
/// the trainer records them and further values (an in-run population's
/// per-member returns and lead member).
pub(crate) fn round_tick(
    round: u64,
    loss: f32,
    eval_return: Option<f32>,
    health: Option<&Health>,
    values: &[(String, f64)],
) -> crate::Result<()> {
    curve_tick(round, "round", Some(loss), eval_return, health, values)
}

/// Per-iteration seam for GPU-resident trainers. Loss stays on device; optional evaluation return
/// is the only synchronized value.
#[cfg(feature = "wedge")]
pub(crate) fn resident_tick(iteration: u64, eval_return: Option<f32>) -> crate::Result<()> {
    curve_tick(iteration, "iteration", None, eval_return, None, &[])
}

/// Replace generic partial metrics with authoritative algorithm events.
///
/// CPU wrappers call this before fallible checkpoint persistence. The run orchestrator calls it
/// again after dispatch so resident paths finalize too; `ObserverHub` suppresses duplicates.
pub(crate) fn stream_events(events: &[crate::MetricEvent]) -> crate::Result<()> {
    with_observer(|observer| observer.observe(RunEvent::MetricsFinalized(events))).unwrap_or(Ok(()))
}

/// Finalize the authoritative curve before attempting a CPU adapter's checkpoint writes.
///
/// Every CPU family adapter uses this boundary. Keeping the order here prevents a new adapter or
/// an edited checkpoint sequence from silently reverting to save-before-metrics behavior.
pub(crate) fn checkpoint_after_events<T>(
    events: &[crate::MetricEvent],
    checkpoint: impl FnOnce() -> crate::Result<T>,
) -> crate::Result<T> {
    stream_events(events)?;
    checkpoint().map_err(|error| error.at_phase(crate::TrainerPhase::Checkpoint))
}

#[cfg(test)]
mod tests {
    use super::{LiveConfig, install_observer_hub, iteration_tick};
    use crate::toolkit::transitions;
    use crate::{RunEvent, RunObserver};
    use std::cell::RefCell;
    use std::rc::Rc;

    /// Records every progress event's `transitions` and counts `reentrant` transitions from inside
    /// each observation, while the hub is taken.
    struct ReentrantCounter {
        reentrant: usize,
        seen: Rc<RefCell<Vec<Option<f64>>>>,
    }

    impl RunObserver for ReentrantCounter {
        fn observe(&mut self, event: RunEvent<'_>) -> crate::Result<()> {
            if let RunEvent::Progress(metric) = event {
                self.seen
                    .borrow_mut()
                    .push(metric.values().get("transitions").copied());
                transitions::count(self.reentrant);
            }
            Ok(())
        }
    }

    #[test]
    fn transitions_counted_while_an_adapter_holds_the_hub_reach_the_next_progress_event() {
        let seen = Rc::new(RefCell::new(Vec::new()));
        let installed = install_observer_hub(
            vec![Box::new(ReentrantCounter {
                reentrant: 5,
                seen: Rc::clone(&seen),
            })],
            LiveConfig::none(),
        );
        transitions::count(3);
        iteration_tick(0, 0.0, None).expect("iteration_tick succeeds");
        transitions::count(2);
        iteration_tick(1, 0.0, None).expect("iteration_tick succeeds");
        assert_eq!(*seen.borrow(), vec![Some(3.0), Some(7.0)]);
        assert_eq!(super::transitions_total(), 15);
        drop(installed);
        transitions::count(4);
        assert_eq!(
            super::transitions_total(),
            0,
            "outside a run counting is a no-op"
        );
    }
}
