//! Trial shapes and their quantity ceilings: segment plans, learn floors and admission.
//!
//! A *segmented* trial trains its total step count as a chain of Oniro runs, each resuming the
//! previous run's checkpoint, and reports the objective at every cumulative boundary. Those
//! boundaries are the rungs ASHA prunes at and the intervals PBT forks at. Steps here are Oniro
//! iterations (`[run] steps`), the outer loop every family counts.

use crate::error::{Result, TuneError};
use crate::objective::FIDELITY_KEY;
use atune::scheduler::{Pb2, Pbt};
use atune::space::{ParamSpec, SpaceSchema};
use oniro::RunConfig;
use std::fmt;
use std::fmt::{Display, Formatter};
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// Most trials one invocation may run (including trials added on resume).
pub const MAX_TRIALS: u64 = 4_096;

/// Most Oniro operations (trainings plus evaluations) one invocation may start.
pub const MAX_TOTAL_OPERATIONS: u64 = 2_000_000;

/// Most segments one trial may chain.
pub const MAX_SEGMENTS: u64 = 4_096;

/// Most replicate seeds in either the tune or the test stage.
pub const MAX_SEEDS: u32 = 4_096;

/// Most concurrent worker processes.
pub const MAX_WORKERS: usize = 128;

/// Most evaluation episodes per operation (Oniro's own CPU ceiling is higher; this bounds cost).
pub const MAX_EPISODES: usize = 10_000;

/// Longest wall-clock budget one trial may have.
pub const MAX_TRIAL_DURATION: Duration = Duration::from_hours(168);

/// The config keys a checkpoint's resume identity is built from, plus [`FIDELITY_KEY`].
///
/// Oniro refuses to resume a checkpoint under a config whose identity differs (`RunIdentity` in
/// `oniro/src/run_metadata.rs`: family, environment, concrete tier, normalization flags and
/// epsilon, pixel side and the per-family architecture fingerprint). PBT must therefore never
/// perturb these keys, and a fork's length belongs to its lineage, so [`fork_safe_pbt`] freezes all
/// of them. A key added to Oniro's identity must be added here.
pub const RESUME_IDENTITY_KEYS: &[&str] = &[
    "train.algo",
    "train.env",
    "run.tier",
    "train.pixel",
    "train.normalize_obs",
    "train.normalize_reward",
    "train.normalize_epsilon",
    "train.hidden",
    "ppo.hidden",
    "sac.hidden",
    "reinforce_continuous.hidden",
    "tdmpc2.latent",
    "tdmpc2.hidden",
    "tdmpc2.num_q",
    "tdmpc2_continuous.latent",
    "tdmpc2_continuous.hidden",
    "tdmpc2_continuous.num_q",
    "world_model.rssm.hidden",
    "world_model.rssm.groups",
    "world_model.rssm.classes",
    "world_model.rssm.feature",
    "world_model.rssm.reward_bins",
    "dreamer.value_bins",
    FIDELITY_KEY,
];

/// One link of a segmented trial.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Segment {
    /// Zero-based position in the chain.
    pub index: u64,
    /// Steps this segment trains.
    pub steps: u64,
    /// Steps trained by the chain once this segment completes: its report step and rung.
    pub cumulative: u64,
}

/// A fixed stride over a trial's total steps; the last segment is ragged when the stride does not
/// divide the total.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentPlan {
    total_steps: u64,
    segment_steps: u64,
}

impl SegmentPlan {
    /// A plan of `total_steps` in segments of `segment_steps`.
    ///
    /// # Errors
    ///
    /// Returns [`TuneError::Segment`] if `segment_steps` is 0, `total_steps` is 0, or the plan
    /// would chain more than the maximum number of segments.
    pub fn try_new(total_steps: u64, segment_steps: u64) -> Result<Self> {
        if segment_steps == 0 {
            return Err(TuneError::Segment(
                "a segment must train at least one step: `segment_steps` is 0".to_owned(),
            ));
        }
        let plan = Self {
            total_steps,
            segment_steps,
        };
        plan.segments_for(total_steps)?;
        Ok(plan)
    }

    /// The default total of a trial.
    #[must_use]
    pub const fn total_steps(&self) -> u64 {
        self.total_steps
    }

    /// The stride.
    #[must_use]
    pub const fn segment_steps(&self) -> u64 {
        self.segment_steps
    }

    /// The segments of a trial that trains `total_steps` (a tuned fidelity may differ from the
    /// plan's default).
    ///
    /// # Errors
    ///
    /// Returns [`TuneError::Segment`] if `total_steps` is 0 or would chain more than the maximum
    /// number of segments.
    pub fn segments_for(&self, total_steps: u64) -> Result<Vec<Segment>> {
        if total_steps == 0 {
            return Err(TuneError::Segment(
                "a trial must train at least one step, got 0".to_owned(),
            ));
        }
        let count = total_steps.div_ceil(self.segment_steps);
        if count > MAX_SEGMENTS {
            return Err(TuneError::Segment(format!(
                "{total_steps} steps in segments of {} would chain {count} runs, more than the \
                 {MAX_SEGMENTS} a trial may: raise the segment stride",
                self.segment_steps
            )));
        }
        // A capacity hint only: `count` is at most `MAX_SEGMENTS`.
        let mut segments = Vec::with_capacity(usize::try_from(count).unwrap_or_default());
        let mut cumulative = 0_u64;
        for index in 0..count {
            let steps = self.segment_steps.min(total_steps - cumulative);
            cumulative += steps;
            segments.push(Segment {
                index,
                steps,
                cumulative,
            });
        }
        Ok(segments)
    }

    /// The cumulative report steps of a default-length trial.
    #[must_use]
    pub fn rungs(&self) -> Vec<u64> {
        self.segments_for(self.total_steps)
            .map(|segments| segments.iter().map(|segment| segment.cumulative).collect())
            .unwrap_or_default()
    }
}

/// How short a from-zero segment may be.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum RungFloor {
    /// Derive the floor from the trial config ([`learn_floor`]).
    #[default]
    Auto,
    /// A fixed floor in steps.
    Steps(u64),
    /// No floor check.
    Off,
}

impl Display for RungFloor {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Off => f.write_str("off"),
            Self::Steps(steps) => write!(f, "{steps}"),
        }
    }
}

impl FromStr for RungFloor {
    type Err = TuneError;

    fn from_str(text: &str) -> Result<Self> {
        match text {
            "auto" => Ok(Self::Auto),
            "off" => Ok(Self::Off),
            steps => steps.parse().map(Self::Steps).map_err(|_| {
                TuneError::Segment(format!(
                    "learn floor `{text}` is not `auto`, `off` or a step count"
                ))
            }),
        }
    }
}

/// Minimum `run.steps` length for SAC to reach its first gradient update.
///
/// SAC collects `max(warmup_steps, batch_size)` transitions before learning, `num_envs` per
/// iteration, and counts from zero in every process (its replay is not checkpointed). A segment
/// shorter than this performs no update at all and reports a flat curve. Other families learn
/// from their first iteration.
#[must_use]
pub fn learn_floor(config: &RunConfig) -> Option<u64> {
    if config.train.algo != "sac" {
        return None;
    }
    let gate = config.sac.warmup_steps.max(config.sac.batch_size) as u64;
    let envs = (config.run.num_envs as u64).max(1);
    Some(gate.div_ceil(envs))
}

/// Refuses a chain whose from-zero segments are shorter than the floor.
///
/// With resume on, only the first segment trains from zero in the learning sense, but SAC's replay
/// refills in every process, so every segment except a ragged tail of a resumed chain is checked.
pub(crate) fn check_floor(
    floor: RungFloor,
    config: &RunConfig,
    segments: &[Segment],
    resume: bool,
) -> Result<()> {
    let floor = match floor {
        RungFloor::Off => return Ok(()),
        RungFloor::Steps(steps) => steps,
        RungFloor::Auto => match learn_floor(config) {
            Some(floor) => floor,
            None => return Ok(()),
        },
    };
    let checkable = match segments.split_last() {
        Some((_, rest)) if resume && !rest.is_empty() => rest,
        _ => segments,
    };
    let Some(short) = checkable.iter().find(|segment| segment.steps < floor) else {
        return Ok(());
    };
    Err(TuneError::Segment(format!(
        "segment {} trains {} step(s), below this configuration's learn floor of {floor}: the \
         trainer would perform no gradient update and report a flat curve. Raise the segment \
         stride, lower `warmup_steps`/`batch_size`, or set the learn floor to `off`",
        short.index, short.steps
    )))
}

/// The space's parameters PBT must not perturb: those in [`RESUME_IDENTITY_KEYS`].
#[must_use]
pub fn resume_blocked_params(schema: &SpaceSchema) -> Vec<String> {
    schema
        .into_iter()
        .map(ParamSpec::name)
        .filter(|name| RESUME_IDENTITY_KEYS.contains(name))
        .map(str::to_owned)
        .collect()
}

/// A PBT scheduler forking every `interval` steps that never perturbs a resume-identity key.
///
/// `horizon` is the step every trial ends at, when they share one: a report there is terminal and
/// never forks, so the final segment can be reported.
///
/// # Errors
///
/// Returns an error if `interval` is 0.
pub fn fork_safe_pbt(interval: u64, schema: &SpaceSchema, horizon: Option<u64>) -> Result<Pbt> {
    let pbt = Pbt::try_new(interval)?.with_frozen(resume_blocked_params(schema));
    Ok(match horizon {
        Some(step) => pbt.with_horizon(step),
        None => pbt,
    })
}

/// A PB2 scheduler deciding every `interval` steps, with [`fork_safe_pbt`]'s frozen keys and
/// horizon. PB2 models and perturbs only scalar parameters; choices stay as the fork copied them.
///
/// # Errors
///
/// Returns an error if `interval` is 0.
pub fn fork_safe_pb2(interval: u64, schema: &SpaceSchema, horizon: Option<u64>) -> Result<Pb2> {
    let pb2 = Pb2::try_new(interval)?.with_frozen(resume_blocked_params(schema));
    Ok(match horizon {
        Some(step) => pb2.with_horizon(step),
        None => pb2,
    })
}

/// Invocation-wide operation admission, shared by every worker thread.
#[derive(Debug, Default)]
pub(crate) struct Admission {
    operations: AtomicU64,
}

impl Admission {
    /// Reserves `operations` more Oniro operations, or refuses past [`MAX_TOTAL_OPERATIONS`].
    pub(crate) fn reserve(&self, operations: u64) -> Result<()> {
        self.operations
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
                current
                    .checked_add(operations)
                    .filter(|&next| next <= MAX_TOTAL_OPERATIONS)
            })
            .map_err(|_| {
                TuneError::ResourceCap(format!(
                    "the invocation would exceed {MAX_TOTAL_OPERATIONS} Oniro operations"
                ))
            })?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Admission, MAX_SEGMENTS, MAX_TOTAL_OPERATIONS, RESUME_IDENTITY_KEYS, RungFloor, Segment,
        SegmentPlan, check_floor, fork_safe_pb2, fork_safe_pbt, learn_floor, resume_blocked_params,
    };
    use crate::config::BaseConfig;
    use atune::space::dsl;
    use oniro::RunConfig;
    use std::collections::BTreeMap;

    #[test]
    fn plans_are_bounded_and_keep_ragged_tails() {
        SegmentPlan::try_new(10, 0).expect_err("SegmentPlan::try_new is refused");
        SegmentPlan::try_new(0, 4).expect_err("SegmentPlan::try_new is refused");
        SegmentPlan::try_new(u64::MAX, 1).expect_err("SegmentPlan::try_new is refused");
        let plan = SegmentPlan::try_new(12, 5).expect("SegmentPlan::try_new succeeds");
        assert_eq!(
            plan.segments_for(12).expect("segments_for succeeds"),
            [
                Segment {
                    index: 0,
                    steps: 5,
                    cumulative: 5
                },
                Segment {
                    index: 1,
                    steps: 5,
                    cumulative: 10
                },
                Segment {
                    index: 2,
                    steps: 2,
                    cumulative: 12
                },
            ]
        );
        assert_eq!(plan.rungs(), [5, 10, 12]);
        assert_eq!(
            plan.segments_for(1).expect("segments_for succeeds").len(),
            1
        );
        let error = SegmentPlan::try_new(1, 1)
            .expect("SegmentPlan::try_new succeeds")
            .segments_for(MAX_SEGMENTS + 1)
            .expect_err("segments_for is refused")
            .to_string();
        assert!(error.contains("4096"), "{error}");
    }

    #[test]
    fn rung_floor_round_trips_text() {
        for floor in [RungFloor::Auto, RungFloor::Off, RungFloor::Steps(40)] {
            assert_eq!(
                floor
                    .to_string()
                    .parse::<RungFloor>()
                    .expect("the text parses"),
                floor
            );
        }
        "sometimes"
            .parse::<RungFloor>()
            .expect_err("parse is refused");
    }

    #[test]
    fn the_learn_floor_is_sac_and_env_count_aware() {
        let mut config = RunConfig::default();
        assert_eq!(learn_floor(&config), None);
        config.train.algo = "sac".to_owned();
        config.sac.warmup_steps = 1000;
        config.sac.batch_size = 256;
        config.run.num_envs = 3;
        assert_eq!(learn_floor(&config), Some(334));

        let plan = SegmentPlan::try_new(1000, 300).expect("SegmentPlan::try_new succeeds");
        let segments = plan.segments_for(1000).expect("segments_for succeeds");
        assert!(check_floor(RungFloor::Auto, &config, &segments, true).is_err());
        check_floor(RungFloor::Off, &config, &segments, true).expect("check_floor succeeds");
        assert!(check_floor(RungFloor::Steps(300), &config, &segments, false).is_err());
        let resumed = SegmentPlan::try_new(1000, 400)
            .expect("SegmentPlan::try_new succeeds")
            .segments_for(1000)
            .expect("segments_for succeeds");
        // 400, 400, 200: the ragged resumed tail is exempt, a from-zero chain is not.
        check_floor(RungFloor::Auto, &config, &resumed, true).expect("check_floor succeeds");
        assert!(check_floor(RungFloor::Auto, &config, &resumed, false).is_err());
    }

    #[test]
    fn resume_identity_parameters_are_frozen_for_pbt() {
        let dsl::GrowingSchema { schema, .. } = dsl::parse_schema_growing([
            ("ppo.hidden", "choice(64, 128)"),
            ("sac.hidden", "int(64, 256)"),
            ("sac.learning_rate", "loguniform(1e-4, 1e-3)"),
            ("tdmpc2.latent", "int(16, 64)"),
            ("train.normalize_epsilon", "loguniform(1e-8, 1e-4)"),
            ("world_model.rssm.feature", "int(16, 64)"),
            ("dreamer.actor_lr", "loguniform(1e-5, 1e-3)"),
            ("run.steps", "int(10, 20)"),
        ])
        .expect("parse_schema_growing succeeds");
        let mut frozen = resume_blocked_params(&schema);
        frozen.sort();
        assert_eq!(
            frozen,
            [
                "ppo.hidden",
                "run.steps",
                "sac.hidden",
                "tdmpc2.latent",
                "train.normalize_epsilon",
                "world_model.rssm.feature",
            ]
        );
        fork_safe_pbt(5, &schema, None).expect("fork_safe_pbt succeeds");
        fork_safe_pbt(0, &schema, None).expect_err("fork_safe_pbt is refused");
        assert_eq!(
            fork_safe_pbt(5, &schema, Some(20))
                .expect("fork_safe_pbt succeeds")
                .horizon(),
            Some(20)
        );
        let pb2 = fork_safe_pb2(5, &schema, Some(20)).expect("fork_safe_pb2 succeeds");
        assert_eq!(pb2.frozen().collect::<Vec<_>>(), frozen);
        assert_eq!((pb2.interval(), pb2.horizon()), (5, Some(20)));
        fork_safe_pb2(0, &schema, None).expect_err("fork_safe_pb2 is refused");
    }

    /// Every frozen key is a scalar of Oniro's config surface; `train.pixel` is the one optional
    /// key, absent from the default config and accepted once set.
    #[test]
    fn resume_identity_keys_are_real_config_keys() {
        let base = BaseConfig::default_config().expect("BaseConfig::default_config succeeds");
        let table = base.overlaid(&BTreeMap::new()).expect("overlaid succeeds");
        'keys: for key in RESUME_IDENTITY_KEYS {
            let mut node = toml::Value::Table(table.clone());
            for part in key.split('.') {
                let Some(child) = node.get(part).cloned() else {
                    assert_eq!(*key, "train.pixel", "`{key}` is not in Oniro's config");
                    continue 'keys;
                };
                node = child;
            }
            assert!(!node.is_table(), "`{key}` is a table, not a scalar");
        }
        let pixel = BTreeMap::from([("train.pixel".to_owned(), "16".to_owned())]);
        let table = base.overlaid(&pixel).expect("overlaid succeeds");
        let text = toml::to_string(&table).expect("to_string succeeds");
        let parsed: RunConfig = toml::from_str(&text).expect("from_str succeeds");
        assert_eq!(parsed.train.pixel, Some(16));
    }

    #[test]
    fn admission_is_capped() {
        let admission = Admission::default();
        admission
            .reserve(MAX_TOTAL_OPERATIONS - 1)
            .expect("reserve succeeds");
        admission.reserve(1).expect("reserve succeeds");
        assert!(admission.reserve(1).is_err());
        assert!(Admission::default().reserve(u64::MAX).is_err());
    }
}
