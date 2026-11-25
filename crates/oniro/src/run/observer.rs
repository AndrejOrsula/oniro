//! Run-side installation of the ambient observer hub: the managed run's observer adapters and
//! live config state, handed to [`crate::toolkit::progress`] for the run's lifetime. The hub
//! itself, and every seam trainers tick, live there, below the run layer.

#[cfg(test)]
use std::path::Path;

#[cfg(test)]
use super::artifacts::MetricsJsonlObserver;
use super::artifacts::RunArtifacts;
use crate::registry::{Algo, PopulationHosting};
use crate::runtime::RuntimeContext;
use crate::toolkit::progress;
pub(super) use crate::toolkit::progress::admit_population;
use crate::toolkit::progress::{InstalledObserver, LiveConfig};
use crate::{RunConfig, RunEvent, RunObserver, TracingObserver, registry};

/// The live config state of a managed run of `algo` at `tier`: the algorithm's live keys and
/// population hosting for the run env's action kind.
#[must_use]
pub(super) fn live_config_for_run(
    config: &RunConfig,
    algo: &dyn Algo,
    tier: crate::Tier,
) -> LiveConfig {
    let kind = registry::env_spec(&config.train.env).map(|spec| spec.kind);
    LiveConfig::new(
        kind.map_or(&[], |kind| algo.live_config_keys(kind, tier)),
        config,
        format!(
            "train.algo {:?} at tier {tier:?} accepts no live config updates",
            config.train.algo
        ),
        kind.map_or(PopulationHosting::No, |kind| {
            algo.hosts_population(kind, tier)
        }),
    )
}

/// Compatibility adapter for the original per-iteration callback.
struct IterationHookObserver {
    hook: crate::IterationHook,
}

impl RunObserver for IterationHookObserver {
    fn observe(&mut self, event: RunEvent<'_>) -> crate::Result<()> {
        match event {
            RunEvent::Progress(metric) => (self.hook)(metric.step()),
            RunEvent::MetricsFinalized(_) | RunEvent::ConfigUpdated(_) => Ok(()),
        }
    }
}

pub(super) fn install_run_observers(
    artifacts: &RunArtifacts,
    context: &mut RuntimeContext,
    live: LiveConfig,
) -> InstalledObserver {
    let sinks = context.take_cancellation_and_observer();
    let mut observers: Vec<Box<dyn RunObserver>> = vec![
        Box::new(artifacts.metrics_observer()),
        Box::new(TracingObserver),
    ];
    if let Some(observer) = sinks.observer {
        observers.push(observer);
    }
    if let Some(hook) = sinks.cancellation {
        observers.push(Box::new(IterationHookObserver { hook }));
    }
    progress::install_observer_hub(observers, live)
}

#[cfg(test)]
#[must_use]
pub(super) fn install_observer(
    metrics_path: &Path,
    hook: Option<crate::IterationHook>,
) -> InstalledObserver {
    let mut observers: Vec<Box<dyn RunObserver>> = vec![
        Box::new(
            MetricsJsonlObserver::for_path(metrics_path.to_path_buf())
                .expect("MetricsJsonlObserver::for_path succeeds"),
        ),
        Box::new(TracingObserver),
    ];
    if let Some(hook) = hook {
        observers.push(Box::new(IterationHookObserver { hook }));
    }
    progress::install_observer_hub(observers, LiveConfig::none())
}
