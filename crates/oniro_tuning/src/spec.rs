use crate::config::BaseConfig;
use crate::error::{Result, TuneError};
use crate::objective::{FIDELITY_KEY, Gate};
use crate::plan::{
    MAX_EPISODES, MAX_SEEDS, MAX_TRIAL_DURATION, MAX_TRIALS, MAX_WORKERS, RungFloor, SegmentPlan,
};
use crate::runtime::{MAX_CURVE_WINDOW, ObjectiveSource};
use crate::space::OverlaySpace;
use crate::{config, plan};
use atune::sampler::{Dehb, Random, Sampler, Tpe};
use atune::scheduler::AshaPruner;
use atune::seed_protocol::{Aggregate, Pairing, SeedProtocol};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

/// Version of the persisted `tuning.toml` spec.
pub const SPEC_VERSION: u32 = 1;

/// Most episodes Oniro's GPU-resident `evaluate_run` accepts in one call.
pub const MAX_GPU_EVAL_EPISODES: usize = 256;

/// The sampler that proposes configurations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default, ValueEnum)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum SamplerKind {
    /// Tree-structured Parzen estimator.
    #[default]
    Tpe,
    /// Uniform random search; the baseline TPE must beat.
    Random,
    /// Differential-evolution Hyperband: every trial is one cold run at a DEHB-chosen
    /// `run.steps` between `dehb_min_steps` and `total_steps`.
    Dehb,
}

/// The scheduler that prunes or forks segmented trials.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default, ValueEnum)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum SchedulerKind {
    /// Every trial runs to completion.
    #[default]
    None,
    /// Asynchronous successive halving: in-run rungs (`rung_steps`) prune one continuous run in
    /// place; segment rungs (`segment_steps`) prune a chain at its boundaries.
    Asha,
    /// Population-based training: underperformers fork a top trial's checkpoint and perturb its
    /// non-shape parameters at every segment boundary.
    Pbt,
    /// Population-based bandits (atune's PB2): PBT's fork at every segment boundary, but the
    /// perturbation maximizes a time-varying GP-UCB fit to the population's improvement rates.
    Pb2,
}

impl SchedulerKind {
    /// True for the population schedulers, which fork a top trial's checkpoint at segment
    /// boundaries.
    #[must_use]
    pub const fn forks(self) -> bool {
        matches!(self, Self::Pbt | Self::Pb2)
    }
}

/// How replicate values combine into one trial value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default, ValueEnum)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum AggregateKind {
    /// Interquartile mean (robust to one bad seed).
    #[default]
    Iqm,
    /// Arithmetic mean.
    Mean,
    /// Median.
    Median,
}

impl AggregateKind {
    #[must_use]
    const fn to_atune(self) -> Aggregate {
        match self {
            Self::Iqm => Aggregate::Iqm,
            Self::Mean => Aggregate::Mean,
            Self::Median => Aggregate::Median,
        }
    }
}

/// Whether replicate *j* uses the same seed in every trial.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum PairingKind {
    /// Common random numbers: configurations are compared under identical seeds.
    #[default]
    Paired,
    /// Fresh seeds per trial.
    Independent,
}

/// The complete, persisted description of a tuning invocation.
///
/// Defaults follow the multi-seed RL protocol: TPE, three paired tune seeds aggregated by IQM,
/// greedy evaluation, and the five best configurations re-ranked on five disjoint test seeds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct TuneSpec {
    /// Format version; must equal [`SPEC_VERSION`].
    pub version: u32,
    /// The study name inside the journal.
    pub name: String,
    /// The study seed every sampler draw and replicate seed derives from.
    pub seed: u64,
    /// The trial budget, counting trials already in the journal.
    pub trials: u64,
    /// Concurrent trials. `1` runs in this process unless `isolate` is set; more use one worker
    /// process per running operation.
    pub workers: usize,
    /// Run every operation in a worker process even when `workers` is 1.
    pub isolate: bool,
    /// The sampler.
    pub sampler: SamplerKind,
    /// The scheduler; anything but `none` needs one tune seed, PBT and PB2 need `segment_steps`
    /// and ASHA needs `rung_steps` or `segment_steps`.
    pub scheduler: SchedulerKind,
    /// What a trial value is measured from.
    pub objective: ObjectiveSource,
    /// Greedy evaluation episodes per measurement.
    pub episodes: usize,
    /// Trailing in-run evaluation points a curve objective is restricted to; the whole curve when
    /// unset.
    pub curve_window: Option<usize>,
    /// Tune replicates per trial.
    pub tune_seeds: u32,
    /// Held-out test replicates for the final re-ranking; `0` disables it.
    pub test_seeds: u32,
    /// How replicates combine.
    pub aggregate: AggregateKind,
    /// Whether replicate seeds are shared across trials.
    pub pairing: PairingKind,
    /// How many of the best tune-ranked trials are re-evaluated on the test seeds.
    pub top_k: usize,
    /// Held-out evaluation protocol.
    #[serde(default)]
    pub held_out: HeldOutKind,
    /// Export the recommended checkpoint after the study completes.
    #[serde(default)]
    pub export_policy: Option<PathBuf>,
    /// Full Oniro commit used to produce an exported policy.
    #[serde(default)]
    pub oniro_commit: Option<String>,
    /// Full Gymnasium-RS commit used to produce an exported policy.
    #[serde(default)]
    pub gymnasium_commit: Option<String>,
    /// Also evaluate the base config with only the space's fixed overrides on the test seeds, so
    /// the report compares the tuned winner against the untuned starting point.
    pub baseline: bool,
    /// Wall-clock budget of one trial (all of its segments), in seconds.
    pub trial_timeout_secs: u64,
    /// ASHA's first in-run rung in `run.steps`: each trial is one continuous run, reported and
    /// possibly pruned at `rung_steps · asha_eta^k` from its in-run evaluation curve.
    pub rung_steps: Option<u64>,
    /// The segment stride; enables segmented trials.
    pub segment_steps: Option<u64>,
    /// A trial's full training length in `run.steps`; defaults to the base config's.
    pub total_steps: Option<u64>,
    /// Whether segment *n+1* resumes segment *n*'s checkpoint (off: every segment trains cold).
    pub resume_segments: bool,
    /// The minimum segment length check: `auto`, `off` or a step count.
    #[serde(with = "floor_text")]
    pub learn_floor: RungFloor,
    /// ASHA's reduction factor.
    pub asha_eta: u32,
    /// DEHB's lowest fidelity in `run.steps`.
    pub dehb_min_steps: Option<u64>,
    /// DEHB's reduction factor.
    pub dehb_eta: u32,
    /// An optional cap on the summed `run.steps` reported by DEHB trials.
    pub fidelity_units: Option<u64>,
    /// The journal file inside the invocation: `study.atj`, or `study.db` with the `sqlite` feature.
    pub storage: String,
    /// Score targets and acceptance seed settings.
    pub gate: GateSpec,
}

/// Minimum scores for the best and last points on each run's evaluation curve. Tune runs pass at
/// `score >= minimum`; final checks require `score > minimum`.
///
/// Completed tune runs record their distance from each minimum. A trial meets its targets only
/// when every tune seed meets every set minimum.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields, default)]
pub struct GateSpec {
    /// Minimum score for the best in-run evaluation.
    pub best: Option<f64>,
    /// Minimum score for the last in-run evaluation.
    pub last: Option<f64>,
    /// Explicit `run.seed` values for final checks after the study. Each run must score above
    /// every set minimum.
    pub seeds: Vec<u64>,
    /// Stop starting trials after one trial meets every set minimum on all tune seeds.
    pub stop: bool,
    /// Maximum policy parameter count; violations are feasibility constraints.
    pub max_params: Option<usize>,
    /// Maximum policy multiply-add count; violations are feasibility constraints.
    pub max_macs: Option<usize>,
}

/// How held-out candidates are measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default, ValueEnum)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum HeldOutKind {
    /// Retrain each candidate on each held-out seed.
    #[default]
    Retrain,
    /// Evaluate each candidate's latest recorded checkpoint on each held-out seed.
    Checkpoints,
}

impl Default for TuneSpec {
    fn default() -> Self {
        Self {
            version: SPEC_VERSION,
            name: "oniro-tune".to_owned(),
            seed: 1,
            trials: 32,
            workers: 1,
            isolate: false,
            sampler: SamplerKind::Tpe,
            scheduler: SchedulerKind::None,
            objective: ObjectiveSource::Eval,
            episodes: 10,
            curve_window: None,
            tune_seeds: 3,
            test_seeds: 5,
            aggregate: AggregateKind::Iqm,
            pairing: PairingKind::Paired,
            top_k: 5,
            held_out: HeldOutKind::Retrain,
            export_policy: None,
            oniro_commit: None,
            gymnasium_commit: None,
            baseline: true,
            trial_timeout_secs: 7 * 24 * 60 * 60,
            rung_steps: None,
            segment_steps: None,
            total_steps: None,
            resume_segments: true,
            learn_floor: RungFloor::Auto,
            asha_eta: 3,
            dehb_min_steps: None,
            dehb_eta: 3,
            fidelity_units: None,
            storage: "study.atj".to_owned(),
            gate: GateSpec::default(),
        }
    }
}

mod floor_text {
    use crate::plan::RungFloor;
    use serde::{Deserialize, Deserializer, Serializer, de};

    pub(super) fn serialize<S: Serializer>(
        floor: &RungFloor,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.collect_str(floor)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<RungFloor, D::Error> {
        String::deserialize(deserializer)?
            .parse()
            .map_err(de::Error::custom)
    }
}

impl TuneSpec {
    /// The seed protocol this spec declares.
    #[must_use]
    pub const fn seed_protocol(&self) -> SeedProtocol {
        SeedProtocol::new()
            .with_tune_seeds(self.tune_seeds)
            .with_test_seeds(self.test_seeds)
            .with_aggregate(self.aggregate.to_atune())
            .with_pairing(match self.pairing {
                PairingKind::Paired => Pairing::Paired,
                PairingKind::Independent => Pairing::Independent,
            })
    }

    /// The per-trial wall-clock budget.
    #[must_use]
    pub const fn trial_timeout(&self) -> Duration {
        Duration::from_secs(self.trial_timeout_secs)
    }

    /// The acceptance score limits, when either minimum is set.
    #[must_use]
    pub(crate) fn floors(&self) -> Option<Gate> {
        (self.gate.best.is_some() || self.gate.last.is_some()).then_some(Gate {
            best: self.gate.best,
            last: self.gate.last,
        })
    }

    /// The search sampler: DEHB when it schedules fidelity, else TPE or random search. With score
    /// limits, TPE favors trials that meet every minimum on every tune seed.
    #[must_use]
    pub(crate) fn search_sampler(&self, dehb: Option<&Arc<Dehb>>) -> Arc<dyn Sampler> {
        match (dehb, self.sampler) {
            (Some(dehb), _) => dehb.clone(),
            (None, SamplerKind::Random) => Arc::new(Random::new()),
            (None, _) => Arc::new(Tpe::new().with_constraints(
                self.floors().is_some()
                    || self.gate.max_params.is_some()
                    || self.gate.max_macs.is_some(),
            )),
        }
    }

    /// A trial's full length: `total_steps`, else the base config's `run.steps`.
    #[must_use]
    pub fn full_steps(&self, base: &oniro::RunConfig) -> u64 {
        self.total_steps.unwrap_or(base.run.steps)
    }

    /// Checks every bound and every cross-field rule against the space and base config.
    ///
    /// # Errors
    ///
    /// Returns [`TuneError::Invocation`] for an unsupported spec version,
    /// [`TuneError::ResourceCap`] or [`TuneError::Protocol`] for a quantity outside its cap or an
    /// invalid choice or combination of settings, and an error if the base config does not
    /// materialize or the space fails a preflight against `base` (its cells, episodes, curve,
    /// segment plan, schedule or DEHB fidelity).
    pub fn validate(&self, space: &OverlaySpace, base: &BaseConfig) -> Result<()> {
        self.validate_bounds()?;
        let default = base.materialize_default()?;
        let full = self.full_steps(&default);
        preflight_combination(space, base)?;
        self.preflight_episodes(space, base)?;
        self.preflight_curve(space, base)?;
        let tunes_steps = space.schema().contains(FIDELITY_KEY);
        if let Some(stride) = self.segment_steps {
            let plan = SegmentPlan::try_new(full, stride)?;
            self.preflight_floor(space, base, plan)?;
        }
        self.validate_schedule(tunes_steps, full)?;
        if self.sampler == SamplerKind::Dehb {
            self.validate_dehb(tunes_steps, full)?;
        } else if self.fidelity_units.is_some() || self.dehb_min_steps.is_some() {
            return Err(TuneError::Protocol(
                "fidelity units and `dehb_min_steps` apply to the DEHB sampler only".to_owned(),
            ));
        }
        Ok(())
    }

    /// Checks the format version, every quantity cap and the storage and curve-window choices.
    pub(crate) fn validate_bounds(&self) -> Result<()> {
        let refuse = |message: String| Err(TuneError::Protocol(message));
        let cap = |message: String| Err(TuneError::ResourceCap(message));
        if self.version != SPEC_VERSION {
            return Err(TuneError::Invocation(format!(
                "tuning.toml version {} is not the supported version {SPEC_VERSION}",
                self.version
            )));
        }
        if self.name.is_empty() || self.name.len() > 256 {
            return refuse("the study name must be 1..=256 bytes".to_owned());
        }
        if !(1..=MAX_TRIALS).contains(&self.trials) {
            return cap(format!(
                "trials must be 1..={MAX_TRIALS}, got {}",
                self.trials
            ));
        }
        if !(1..=MAX_WORKERS).contains(&self.workers) {
            return cap(format!(
                "workers must be 1..={MAX_WORKERS}, got {}",
                self.workers
            ));
        }
        if !(1..=MAX_EPISODES).contains(&self.episodes) {
            return cap(format!(
                "episodes must be 1..={MAX_EPISODES}, got {}",
                self.episodes
            ));
        }
        if !(1..=MAX_SEEDS).contains(&self.tune_seeds) || self.test_seeds > MAX_SEEDS {
            return cap(format!(
                "tune seeds must be 1..={MAX_SEEDS} and test seeds 0..={MAX_SEEDS}, got {} and {}",
                self.tune_seeds, self.test_seeds
            ));
        }
        if self.trial_timeout_secs == 0 || self.trial_timeout() > MAX_TRIAL_DURATION {
            return cap(format!(
                "the trial timeout must be 1..={} seconds, got {}",
                MAX_TRIAL_DURATION.as_secs(),
                self.trial_timeout_secs
            ));
        }
        if !matches!(self.storage.as_str(), "study.atj" | "study.db") {
            return refuse(format!(
                "storage must be `study.atj` or `study.db`, got `{}`",
                self.storage
            ));
        }
        if self.storage == "study.db" && !cfg!(feature = "sqlite") {
            return refuse("`study.db` needs the `sqlite` feature".to_owned());
        }
        if let Some(window) = self.curve_window
            && (!self.objective.is_curve() || !(1..=MAX_CURVE_WINDOW).contains(&window))
        {
            return refuse(format!(
                "`curve_window` must be 1..={MAX_CURVE_WINDOW} and needs a curve objective, got \
                 {window} with {:?}",
                self.objective
            ));
        }
        self.validate_gate()
    }

    /// Checks score targets, final acceptance seeds, and early stopping.
    pub(crate) fn validate_gate(&self) -> Result<()> {
        let refuse = |message: String| Err(TuneError::Protocol(message));
        if [self.gate.best, self.gate.last]
            .into_iter()
            .flatten()
            .any(|floor| !floor.is_finite())
        {
            return refuse(
                "score targets in `gate.best` and `gate.last` must be finite".to_owned(),
            );
        }
        if self.floors().is_none() && (!self.gate.seeds.is_empty() || self.gate.stop) {
            return refuse(
                "`gate.seeds` and `--stop-on-gate` need a score target. Set `gate.best` and/or \
                 `gate.last`."
                    .to_owned(),
            );
        }
        if self.held_out == HeldOutKind::Checkpoints && self.tune_seeds != 1 {
            return refuse(
                "checkpoint held-out evaluation needs exactly one tune seed per trial".to_owned(),
            );
        }
        if self.held_out == HeldOutKind::Checkpoints && (self.test_seeds == 0 || self.top_k == 0) {
            return refuse(
                "checkpoint held-out evaluation needs test seeds and a positive top_k".to_owned(),
            );
        }
        if self.held_out == HeldOutKind::Checkpoints && self.gate.best.is_some() {
            return refuse(
                "checkpoint evaluation supports `gate.last` only; a saved checkpoint has no curve \
                 for `gate.best`"
                    .to_owned(),
            );
        }
        if self.export_policy.is_some() && self.held_out != HeldOutKind::Checkpoints {
            return refuse("policy export requires held-out checkpoint evaluation".to_owned());
        }
        if self.export_policy.is_none()
            && (self.oniro_commit.is_some() || self.gymnasium_commit.is_some())
        {
            return refuse("source commit provenance needs `export_policy`".to_owned());
        }
        if self.export_policy.is_some() && self.floors().is_some() && self.gate.seeds.is_empty() {
            return refuse(
                "policy export with score targets needs final acceptance runs; set `gate.seeds`"
                    .to_owned(),
            );
        }
        // Both commits are optional. Oniro checks a supplied one only when it exports, after the
        // study; checking here refuses a malformed commit before any trial trains.
        for (name, value) in [
            ("oniro_commit", self.oniro_commit.as_deref()),
            ("gymnasium_commit", self.gymnasium_commit.as_deref()),
        ] {
            if let Some(value) = value
                && (value.len() != 40
                    || !value
                        .bytes()
                        .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)))
            {
                return refuse(format!(
                    "`{name}` must be a full 40-character lowercase hexadecimal commit"
                ));
            }
        }
        if self.gate.seeds.len() > MAX_SEEDS as usize {
            return Err(TuneError::ResourceCap(format!(
                "`gate.seeds` must contain at most {MAX_SEEDS} run seeds, got {}",
                self.gate.seeds.len()
            )));
        }
        let mut seen = BTreeSet::new();
        for &seed in &self.gate.seeds {
            if seed != config::oniro_seed(seed) || !seen.insert(seed) {
                return refuse(format!(
                    "`gate.seeds` must contain distinct `run.seed` values from 0 through {}, got \
                     {seed} twice or out of range",
                    i64::MAX
                ));
            }
        }
        Ok(())
    }

    /// Checks that the scheduler, its rungs and the seed protocol agree.
    pub(crate) fn validate_schedule(&self, tunes_steps: bool, full: u64) -> Result<()> {
        let refuse = |message: String| Err(TuneError::Protocol(message));
        if self.scheduler == SchedulerKind::Asha && self.asha_eta < 2 {
            return refuse("ASHA's reduction factor must be at least 2".to_owned());
        }
        match (self.scheduler, self.segment_steps, self.rung_steps) {
            (_, Some(_), Some(_)) => {
                return refuse(
                    "`rung_steps` (in-run rungs) and `segment_steps` (segment rungs) are \
                     alternatives: set one"
                        .to_owned(),
                );
            }
            (SchedulerKind::Asha, None, Some(_)) => {
                if tunes_steps {
                    return refuse(format!(
                        "in-run rungs are fixed steps of a fixed-length run: remove \
                         `{FIDELITY_KEY}` from the space"
                    ));
                }
                self.asha(full)?;
            }
            (_, None, Some(_)) => {
                return refuse(
                    "`rung_steps` sets ASHA's in-run rungs: use the ASHA scheduler".to_owned(),
                );
            }
            (SchedulerKind::Asha, Some(_), None) => {
                self.asha(full)?;
            }
            (SchedulerKind::Asha, None, None) => {
                return refuse(
                    "ASHA needs rungs: set `rung_steps` (one run pruned in place) or \
                     `segment_steps` (a chain of runs)"
                        .to_owned(),
                );
            }
            (scheduler, None, None) if scheduler.forks() => {
                return refuse(format!(
                    "{scheduler:?} forks checkpoints at segment boundaries: set `segment_steps`"
                ));
            }
            _ => {}
        }
        if self.scheduler != SchedulerKind::None && self.tune_seeds != 1 {
            return refuse(format!(
                "the {:?} scheduler decides on one curve per trial; set tune seeds to 1 (test \
                 seeds still re-rank the best trials)",
                self.scheduler
            ));
        }
        if self.scheduler.forks() && !self.resume_segments {
            return refuse(format!(
                "{:?} forks checkpoints, so it needs `resume_segments`",
                self.scheduler
            ));
        }
        Ok(())
    }

    /// Applies the learn-floor check to the base config before anything is created, when no tuned
    /// parameter can move the floor or the segment lengths (otherwise each trial checks its own).
    pub(crate) fn preflight_floor(
        &self,
        space: &OverlaySpace,
        base: &BaseConfig,
        plan: SegmentPlan,
    ) -> Result<()> {
        const FLOOR_INPUTS: [&str; 5] = [
            "train.algo",
            "sac.warmup_steps",
            "sac.batch_size",
            "run.num_envs",
            FIDELITY_KEY,
        ];
        if tunes_any(space, &FLOOR_INPUTS) {
            return Ok(());
        }
        let config = space.fixed_config(base)?;
        let segments = plan.segments_for(plan.total_steps())?;
        plan::check_floor(self.learn_floor, &config, &segments, self.resume_segments)
    }

    /// The ASHA pruner over this spec's rungs (in-run or segment), when ASHA is the scheduler.
    pub(crate) fn asha(&self, full: u64) -> Result<Option<AshaPruner>> {
        if self.scheduler != SchedulerKind::Asha {
            return Ok(None);
        }
        let first = self.rung_steps.or(self.segment_steps).ok_or_else(|| {
            TuneError::Protocol("ASHA needs `rung_steps` or `segment_steps`".to_owned())
        })?;
        if first >= full {
            return Err(TuneError::Protocol(format!(
                "ASHA's first rung ({first} steps) must be below the trial length ({full} steps): \
                 lower `rung_steps`/`segment_steps` or raise `total_steps`"
            )));
        }
        Ok(Some(AshaPruner::try_new(first, full, self.asha_eta)?))
    }

    /// Refuses an evaluation episode count Oniro's GPU-resident evaluator cannot run, when every
    /// trial runs on the GPU tier: the space fixes the tier to `gpu`, or fixes it to `auto` along
    /// with the keys `auto` resolves from, and this build resolves that config to `gpu`.
    pub(crate) fn preflight_episodes(&self, space: &OverlaySpace, base: &BaseConfig) -> Result<()> {
        if self.objective != ObjectiveSource::Eval
            || self.episodes <= MAX_GPU_EVAL_EPISODES
            || tunes_any(space, &["run.tier"])
        {
            return Ok(());
        }
        let fixed = space.fixed_config(base)?;
        let gpu = match fixed.run.tier {
            oniro::Tier::Gpu => true,
            oniro::Tier::Cpu => false,
            // `auto`, and any tier a later Oniro adds, is whatever the fixed config resolves to.
            _ => {
                !tunes_any(space, &["train.algo", "train.env", "train.pixel"])
                    && fixed
                        .resolved_tier()
                        .map_err(|error| TuneError::Config(error.to_string()))?
                        == oniro::Tier::Gpu
            }
        };
        if gpu {
            return Err(TuneError::ResourceCap(format!(
                "GPU-resident evaluation accepts at most {MAX_GPU_EVAL_EPISODES} episodes, got {}",
                self.episodes
            )));
        }
        Ok(())
    }

    pub(crate) fn validate_dehb(&self, tunes_steps: bool, full: u64) -> Result<()> {
        let refuse = |message: String| Err(TuneError::Protocol(message));
        if self.segment_steps.is_some()
            || self.rung_steps.is_some()
            || self.scheduler != SchedulerKind::None
        {
            return refuse(
                "DEHB schedules each trial's fidelity itself: drop `segment_steps`, \
                 `rung_steps` and the scheduler"
                    .to_owned(),
            );
        }
        if self.tune_seeds != 1 {
            return refuse("DEHB compares one run per trial; set tune seeds to 1".to_owned());
        }
        if tunes_steps {
            return refuse(format!(
                "DEHB owns `{FIDELITY_KEY}`; remove it from the space"
            ));
        }
        let min = self
            .dehb_min_steps
            .ok_or_else(|| TuneError::Protocol("DEHB needs `dehb_min_steps`".to_owned()))?;
        Dehb::try_new_with_eta(min, full, self.dehb_eta)?;
        Ok(())
    }
}

/// Refuses an algorithm/environment pair Oniro cannot run, when the space fixes both.
fn preflight_combination(space: &OverlaySpace, base: &BaseConfig) -> Result<()> {
    if tunes_any(space, &["train.algo", "train.env", "train.pixel"]) {
        return Ok(());
    }
    let config = space.fixed_config(base)?;
    let train = &config.train;
    if oniro::can_run(&train.algo, &train.env, train.pixel.is_some()) {
        return Ok(());
    }
    Err(TuneError::Protocol(format!(
        "Oniro cannot run `{}` on `{}`{} in this build",
        train.algo,
        train.env,
        if train.pixel.is_some() {
            " with pixel observations"
        } else {
            ""
        }
    )))
}

impl TuneSpec {
    /// Refuses a curve objective or in-run rungs for a fixed run that streams no in-run evaluation:
    /// Oniro's CPU REINFORCE on a discrete environment (its curve is the collection returns, with no
    /// greedy evaluation). The resident REINFORCE trainer evaluates, so a GPU tier is accepted.
    pub(crate) fn preflight_curve(&self, space: &OverlaySpace, base: &BaseConfig) -> Result<()> {
        if !(self.objective.is_curve() || self.rung_steps.is_some() || self.floors().is_some())
            || tunes_any(
                space,
                &["train.algo", "train.env", "train.pixel", "run.tier"],
            )
        {
            return Ok(());
        }
        let config = space.fixed_config(base)?;
        if config.train.algo != "reinforce" {
            return Ok(());
        }
        let Some(env) = oniro::list_envs()
            .into_iter()
            .find(|env| env.name == config.train.env)
        else {
            return Ok(());
        };
        let tier = config
            .resolved_tier()
            .map_err(|error| TuneError::Config(error.to_string()))?;
        if tier == oniro::Tier::Cpu && env.action_kind == oniro::ActionKind::Discrete {
            return Err(TuneError::Protocol(format!(
                "CPU REINFORCE on `{}` records no in-run evaluation. Use the eval or train-metric \
                 objective with segment rungs for ASHA; do not set curve objectives, `rung_steps` \
                 or score targets",
                env.name
            )));
        }
        Ok(())
    }
}

/// Whether the space samples (rather than fixes) any of `keys`.
#[must_use]
pub(crate) fn tunes_any(space: &OverlaySpace, keys: &[&str]) -> bool {
    space
        .schema()
        .into_iter()
        .any(|spec| keys.contains(&spec.name()) && !spec.distribution().is_single_valued())
}

impl BaseConfig {
    /// The base config itself, validated as Oniro will see it.
    pub(crate) fn materialize_default(&self) -> Result<oniro::RunConfig> {
        oniro::RunConfig::from_toml_str(self.text())
            .map_err(|error| TuneError::Config(error.to_string()))
    }
}
