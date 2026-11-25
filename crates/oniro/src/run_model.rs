//! Domain results returned by run orchestration.
//!
//! These values describe completed work. Filesystem layout and serialized artifact formats live
//! outside this module so front-ends can consume results without depending on storage mechanics.

use crate::MetricEvent;
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// What a family's `run_*` entry point returns once its checkpoint set is written.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct FamilyRun {
    /// The run's metric events, in iteration order.
    pub events: Vec<MetricEvent>,
    /// Filenames of the checkpoint set, relative to the checkpoint directory.
    pub checkpoints: Vec<String>,
    /// The run's final metric: its last evaluation return, or its last collection return when
    /// the family does not evaluate.
    pub final_metric: f64,
}

/// Paths produced by a [`crate::run_training`] run.
///
/// The serialized form names each value after its accessor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RunResult {
    run_dir: PathBuf,
    config_path: PathBuf,
    metrics_path: PathBuf,
    run_metadata_path: PathBuf,
    checkpoint_set_dir: PathBuf,
    checkpoint_file_paths: Vec<PathBuf>,
    steps: u64,
}

impl RunResult {
    #[cfg(feature = "gymnasium")]
    pub(crate) const fn new(
        run_dir: PathBuf,
        config_path: PathBuf,
        metrics_path: PathBuf,
        run_metadata_path: PathBuf,
        checkpoint_set_dir: PathBuf,
        checkpoint_file_paths: Vec<PathBuf>,
        steps: u64,
    ) -> Self {
        Self {
            run_dir,
            config_path,
            metrics_path,
            run_metadata_path,
            checkpoint_set_dir,
            checkpoint_file_paths,
            steps,
        }
    }

    /// Directory containing this run's configuration, metrics, and committed checkpoints.
    #[must_use]
    pub fn run_dir(&self) -> &Path {
        &self.run_dir
    }

    /// Path to the configuration used for this run.
    #[must_use]
    pub fn config_path(&self) -> &Path {
        &self.config_path
    }

    /// Path to the run's metrics output.
    #[must_use]
    pub fn metrics_path(&self) -> &Path {
        &self.metrics_path
    }

    /// The committed generation's run metadata and completion marker,
    /// `<run_dir>/checkpoints/meta.json` ([`crate::RunMeta`]).
    #[must_use]
    pub fn run_metadata_path(&self) -> &Path {
        &self.run_metadata_path
    }

    /// The committed checkpoint-set directory, `<run_dir>/checkpoints`, holding the run
    /// metadata, the integrity manifest, and every trainer-reported checkpoint file.
    #[must_use]
    pub fn checkpoint_set_dir(&self) -> &Path {
        &self.checkpoint_set_dir
    }

    /// The trainer-reported checkpoint files of the committed set — weights plus family-owned
    /// trainer state, exactly [`crate::RunMeta::checkpoints`] resolved inside
    /// [`Self::checkpoint_set_dir`], in ledger order. Never includes the set's own `meta.json`
    /// or `manifest.json`.
    #[must_use]
    pub fn checkpoint_file_paths(&self) -> &[PathBuf] {
        &self.checkpoint_file_paths
    }

    /// Number of training steps completed by this run.
    #[must_use]
    pub const fn steps(&self) -> u64 {
        self.steps
    }
}

/// The outcome of [`crate::evaluate_run`]: per-episode greedy real-environment returns, their
/// mean, and the training run's final reported metric for comparison.
///
/// The serialized form names each value after its accessor. Every number in it is finite.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EvalReport {
    algo: String,
    env: String,
    episodes: usize,
    returns: Vec<f32>,
    mean_return: f64,
    train_final_metric: f64,
    evaluation_seed: u64,
    max_episode_steps: usize,
    evaluation_config_sha256: String,
    /// The evaluation's executed-action smoothness summary, present only when the run opted in
    /// with `[smoothing] measure = true` and its evaluation cell has a tap. Omitted from the
    /// serialized form otherwise, so an unmeasured report keeps its exact key set.
    #[serde(skip_serializing_if = "Option::is_none")]
    action_smoothness: Option<BTreeMap<String, f64>>,
    /// The same version 1 summary per evaluation episode, entry `i` describing the episode whose
    /// return is `returns[i]`. Present only alongside `action_smoothness` from a cell that
    /// accounts episodes; omitted from the serialized form otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    action_smoothness_episodes: Option<Vec<EpisodeActionSmoothness>>,
}

/// One evaluation episode's executed-action smoothness summary, the pairing unit of a per-episode
/// test.
///
/// `lane` is the evaluation's environment lane (always 0 on the CPU tier, which steps episodes
/// sequentially) and `episode` the episode's index within that lane; `values` carries the same keys
/// an `action.smoothness` event does, over this episode only.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EpisodeActionSmoothness {
    lane: u32,
    episode: u32,
    values: BTreeMap<String, f64>,
}

impl EpisodeActionSmoothness {
    #[cfg_attr(
        not(feature = "gymnasium"),
        expect(dead_code, reason = "only the `gymnasium` feature uses this item")
    )]
    pub(crate) const fn new(lane: u32, episode: u32, values: BTreeMap<String, f64>) -> Self {
        Self {
            lane,
            episode,
            values,
        }
    }

    /// The evaluation lane this episode ran on.
    #[must_use]
    pub const fn lane(&self) -> u32 {
        self.lane
    }

    /// The episode's index within its lane, from 0.
    #[must_use]
    pub const fn episode(&self) -> u32 {
        self.episode
    }

    /// The episode's summary, keyed like an `action.smoothness` metric event.
    #[must_use]
    pub const fn values(&self) -> &BTreeMap<String, f64> {
        &self.values
    }
}

#[cfg_attr(
    not(feature = "gymnasium"),
    expect(dead_code, reason = "only the `gymnasium` feature uses this item")
)]
pub(crate) struct EvalReportProvenance {
    pub(crate) requested_episodes: usize,
    pub(crate) evaluation_seed: u64,
    pub(crate) max_episode_steps: usize,
    pub(crate) evaluation_config_sha256: String,
}

impl EvalReport {
    #[cfg(feature = "gymnasium")]
    pub(crate) fn new(
        algo: String,
        env: String,
        returns: Vec<f32>,
        mean_return: f64,
        train_final_metric: f64,
        provenance: EvalReportProvenance,
    ) -> Self {
        Self {
            algo,
            env,
            episodes: provenance.requested_episodes,
            returns,
            mean_return,
            train_final_metric,
            evaluation_seed: provenance.evaluation_seed,
            max_episode_steps: provenance.max_episode_steps,
            evaluation_config_sha256: provenance.evaluation_config_sha256,
            action_smoothness: None,
            action_smoothness_episodes: None,
        }
    }

    /// Attach the evaluation smoothness summary (the `action.smoothness` value map).
    #[cfg(feature = "gymnasium")]
    pub(crate) fn with_action_smoothness(mut self, summary: Option<BTreeMap<String, f64>>) -> Self {
        self.action_smoothness = summary;
        self
    }

    /// Attach the per-episode summaries; the caller has aligned them with `returns`.
    #[cfg(feature = "gymnasium")]
    pub(crate) fn with_action_smoothness_episodes(
        mut self,
        episodes: Option<Vec<EpisodeActionSmoothness>>,
    ) -> Self {
        self.action_smoothness_episodes = episodes;
        self
    }

    /// Refuse a non-finite smoothness value, which JSON cannot carry. Returns, their mean and the
    /// training metric are already finite: evaluation and run-metadata validation refuse others.
    #[cfg(feature = "gymnasium")]
    pub(crate) fn ensure_finite_smoothness(self) -> crate::Result<Self> {
        let episodes = self
            .action_smoothness_episodes
            .iter()
            .flatten()
            .map(|episode| &episode.values);
        if let Some((key, value)) = self
            .action_smoothness
            .iter()
            .chain(episodes)
            .flatten()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(crate::OniroError::Component(format!(
                "evaluation smoothness value {key} is non-finite ({value})"
            )));
        }
        Ok(self)
    }

    /// Algorithm identifier recorded for the evaluated run.
    #[must_use]
    pub fn algo(&self) -> &str {
        &self.algo
    }

    /// Environment identifier used by the evaluation.
    #[must_use]
    pub fn env(&self) -> &str {
        &self.env
    }

    /// Per-episode greedy returns (length equals the requested episode count).
    #[must_use]
    pub fn returns(&self) -> &[f32] {
        &self.returns
    }

    /// Number of evaluation episodes requested for this report.
    #[must_use]
    pub const fn episodes(&self) -> usize {
        self.episodes
    }

    /// Arithmetic mean of the per-episode evaluation returns.
    #[must_use]
    pub const fn mean_return(&self) -> f64 {
        self.mean_return
    }

    /// Training metric recorded in `meta.json`. Its convention depends on algorithm, action
    /// space, and tier; see [`crate::RunMeta::final_metric`].
    #[must_use]
    pub const fn train_final_metric(&self) -> f64 {
        self.train_final_metric
    }

    /// Base run seed the evaluation ran with: the committed evaluation specification's, or the
    /// held-out override [`crate::evaluate_run_with_seed`] applied after verification.
    #[must_use]
    pub const fn evaluation_seed(&self) -> u64 {
        self.evaluation_seed
    }

    /// Configured upper real-environment step ceiling per evaluation episode in the bound config.
    /// An environment may terminate or apply its own truncation earlier.
    #[must_use]
    pub const fn max_episode_steps(&self) -> usize {
        self.max_episode_steps
    }

    /// SHA-256 of the canonical evaluation-relevant config committed with the checkpoint set.
    #[must_use]
    pub fn evaluation_config_sha256(&self) -> &str {
        &self.evaluation_config_sha256
    }

    /// The version 1 executed-action smoothness summary over all measured evaluation decisions.
    /// Resident summaries include trailing partial episodes that have no aligned per-episode
    /// record. Keys match an `action.smoothness` metric event (`version`, counts, per-dimension
    /// and mean metrics; an unavailable metric is absent, never 0). `None` unless the run opted in
    /// with `[smoothing] measure = true` and its evaluation cell has a tap.
    #[must_use]
    pub const fn action_smoothness(&self) -> Option<&BTreeMap<String, f64>> {
        self.action_smoothness.as_ref()
    }

    /// [`Self::action_smoothness`] per evaluation episode, the same length and order as
    /// [`Self::returns`] (entry `i` is the episode whose return is `returns()[i]`), each carrying
    /// its `lane` and `episode` index within that lane. `None` unless the summary is present and
    /// the evaluation cell accounts episodes.
    #[must_use]
    pub fn action_smoothness_episodes(&self) -> Option<&[EpisodeActionSmoothness]> {
        self.action_smoothness_episodes.as_deref()
    }
}

#[cfg(all(test, feature = "gymnasium"))]
mod tests {
    use super::{EpisodeActionSmoothness, EvalReport, EvalReportProvenance};
    use std::collections::BTreeMap;

    #[must_use]
    fn report() -> EvalReport {
        EvalReport::new(
            "reinforce".to_string(),
            "cartpole".to_string(),
            vec![1.0, 2.0],
            1.5,
            1.0,
            EvalReportProvenance {
                requested_episodes: 2,
                evaluation_seed: 0,
                max_episode_steps: 500,
                evaluation_config_sha256: format!("sha256:{}", "0".repeat(64)),
            },
        )
    }

    #[must_use]
    fn summary(spectral_sm: f64) -> BTreeMap<String, f64> {
        BTreeMap::from([
            ("version".to_string(), 1.0),
            ("spectral_sm".to_string(), spectral_sm),
        ])
    }

    /// An unmeasured report serializes one key per accessor and omits both smoothness keys.
    #[test]
    fn an_eval_report_serializes_under_its_accessor_names() {
        let value = serde_json::to_value(report()).expect("to_value succeeds");
        let mut keys: Vec<&str> = value
            .as_object()
            .expect("the report serializes as an object")
            .keys()
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            [
                "algo",
                "env",
                "episodes",
                "evaluation_config_sha256",
                "evaluation_seed",
                "max_episode_steps",
                "mean_return",
                "returns",
                "train_final_metric",
            ]
        );
    }

    /// `serde_json` writes a non-finite number as `null`, so the report refuses one instead.
    #[test]
    fn a_non_finite_smoothness_value_is_refused() {
        report()
            .with_action_smoothness(Some(summary(0.5)))
            .with_action_smoothness_episodes(Some(vec![EpisodeActionSmoothness::new(
                0,
                0,
                summary(0.5),
            )]))
            .ensure_finite_smoothness()
            .expect("finite smoothness values are accepted");
        let pooled = report()
            .with_action_smoothness(Some(summary(f64::NAN)))
            .ensure_finite_smoothness()
            .expect_err("a NaN pooled value is refused");
        assert!(pooled.to_string().contains("spectral_sm"), "{pooled}");
        let episode = report()
            .with_action_smoothness(Some(summary(0.5)))
            .with_action_smoothness_episodes(Some(vec![EpisodeActionSmoothness::new(
                0,
                0,
                summary(f64::INFINITY),
            )]))
            .ensure_finite_smoothness()
            .expect_err("an infinite episode value is refused");
        assert!(episode.to_string().contains("spectral_sm"), "{episode}");
    }
}
