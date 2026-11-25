//! Verified run evaluation and policy-export inputs.

use std::path::Path;

use super::artifacts;
use super::artifacts::{RunArtifacts, VerifiedArtifacts};
use crate::run_metadata::RunIdentity;
use crate::run_model::EvalReportProvenance;
use crate::runtime::{RunOutcome, RuntimeContext};
use crate::toolkit::smoothness;
use crate::{EvalReport, RunConfig, registry, run_metadata, validation};

/// Evaluate a trained checkpoint under `run_dir`.
#[must_use]
pub(crate) fn evaluate_impl(
    run_dir: &Path,
    episodes: usize,
    evaluation_seed: Option<u64>,
    mut context: RuntimeContext,
) -> RunOutcome<EvalReport> {
    if let Err(error) = validation::validate_episode_count(episodes) {
        return RunOutcome::Failed(error);
    }
    let span = tracing::info_span!(
        target: "oniro::run",
        "evaluate_run",
        run_dir = %run_dir.display(),
        episodes,
    );
    let _entered = span.enter();

    let result = evaluate_inner(run_dir, episodes, evaluation_seed, &mut context);
    match &result {
        Ok(report) => tracing::info!(target: "oniro::run",
            algo = report.algo(),
            env = report.env(),
            mean_return = report.mean_return(),
            "evaluation complete"
        ),
        Err(error) => tracing::debug!(target: "oniro::run", error = %error, "evaluation failed"),
    }
    RunOutcome::from_result(result)
}

/// Load the verified, committed actor checkpoint and config for the policy exporter.
/// This shares the same artifact-set and identity checks as `evaluate_run` without stepping an env;
/// `ensure_exportable` judges the validated config before any checkpoint file is read.
pub(crate) fn policy_export_inputs(
    run_dir: &Path,
    ensure_exportable: impl FnOnce(&RunConfig) -> crate::Result<()>,
) -> crate::Result<(RunConfig, Vec<u8>, Option<Vec<u8>>)> {
    let (mut config, verified) = load_verified_run(run_dir)?;
    ensure_archived_config_matches(&mut config, &verified)?;
    config.validate()?;
    ensure_exportable(&config)?;
    let (policy, normalization) = verified
        .snapshot
        .read_policy_export_files(config.train.normalize_obs)?;
    Ok((config, policy, normalization))
}

/// Load a committed run's archived config and verify its artifact set, in that order.
///
/// Malformed allocation/numeric inputs are rejected before touching checkpoint artifacts. Full
/// capability validation is left to the caller, after the manifest-verified concrete tier is
/// applied: archived TOML may legitimately record `auto`, which must not be re-resolved against
/// the current build.
fn load_verified_run(run_dir: &Path) -> crate::Result<(RunConfig, VerifiedArtifacts)> {
    let artifacts = RunArtifacts::at(run_dir);
    let config = artifacts.load_config_unvalidated()?;
    validation::validate_scalar_config(&config)?;
    let verified = artifacts.verify(None)?;
    Ok((config, verified))
}

/// Pin the archived config to the committed concrete tier, then require that it still derives
/// the recorded run identity, evaluation spec and observation layout.
fn ensure_archived_config_matches(
    config: &mut RunConfig,
    verified: &VerifiedArtifacts,
) -> crate::Result<()> {
    let recorded_identity = &verified.identity;
    config.run.tier = recorded_identity.concrete_tier;
    let archived_identity = RunIdentity::from_config(config, recorded_identity.concrete_tier)?;
    artifacts::ensure_identity_matches(
        "archived config identity verification failed",
        &archived_identity,
        recorded_identity,
    )?;
    verified
        .evaluation
        .ensure_matches(config, recorded_identity.concrete_tier)?;
    let layout = run_metadata::observation_layout(config, recorded_identity.concrete_tier)?;
    verified.meta.ensure_obs_layout_matches(layout.as_ref())
}

fn evaluate_inner(
    run_dir: &Path,
    episodes: usize,
    evaluation_seed: Option<u64>,
    context: &mut RuntimeContext,
) -> crate::Result<EvalReport> {
    let (mut config, verified) = load_verified_run(run_dir)?;
    // The committed concrete tier is authoritative. Archived TOML is mutable and may still say
    // `auto`; never let the current build re-resolve it into a different backend. The context
    // carries that verified tier to the family boundary.
    context.bind_resolved_tier(verified.identity.concrete_tier);
    ensure_archived_config_matches(&mut config, &verified)?;
    let VerifiedArtifacts {
        meta,
        identity: recorded_identity,
        evaluation: recorded_evaluation,
        snapshot,
        ..
    } = verified;
    // An admission refusal (`InvalidConfig`), deliberately not tagged with a trainer phase.
    registry::validate_compiled_tier(&recorded_identity.family, recorded_identity.concrete_tier)?;
    config.validate()?;

    // Keep the archived config intact for the artifact and identity checks above. A caller may
    // select a fresh environment seed for held-out scoring after those checks succeed.
    let mut evaluation_config = config.clone();
    if let Some(seed) = evaluation_seed {
        evaluation_config.run.seed = seed;
    }

    let algo = registry::find_algo(&recorded_identity.family).ok_or_else(|| {
        crate::OniroError::ArtifactCompatibility(format!(
            "checkpoint records unknown algorithm family {:?}",
            recorded_identity.family
        ))
    })?;
    // The opt-in also measures the evaluation's executed actions.
    let mut measured = Vec::new();
    let returns = algo
        .eval(
            &evaluation_config,
            &snapshot.checkpoint_dir(),
            episodes,
            config.smoothing.measure.then_some(&mut measured),
        )
        .map_err(|error| error.at_phase(crate::TrainerPhase::Evaluate))?;
    if returns.len() != episodes {
        return Err(crate::OniroError::Component(format!(
            "evaluation requested {episodes} episodes but the family returned {}",
            returns.len()
        )));
    }
    let smoothness = smoothness::split_evaluation_events(measured, returns.len())?;
    let action_smoothness_episodes = smoothness.episodes.map(|records| {
        records
            .into_iter()
            .map(|record| {
                crate::EpisodeActionSmoothness::new(record.lane, record.episode, record.values)
            })
            .collect()
    });
    let mean_return = mean_eval_return(&returns)?;
    EvalReport::new(
        recorded_identity.family,
        recorded_identity.environment,
        returns,
        mean_return,
        meta.final_metric,
        EvalReportProvenance {
            requested_episodes: episodes,
            evaluation_seed: evaluation_seed.unwrap_or(recorded_evaluation.seed),
            max_episode_steps: recorded_evaluation.max_episode_steps,
            evaluation_config_sha256: recorded_evaluation.config_sha256,
        },
    )
    .with_action_smoothness(smoothness.pooled)
    .with_action_smoothness_episodes(action_smoothness_episodes)
    .ensure_finite_smoothness()
}

fn mean_eval_return(returns: &[f32]) -> crate::Result<f64> {
    if returns.is_empty() {
        return Err(crate::OniroError::Component(
            "evaluation produced no episode returns".to_string(),
        ));
    }
    if let Some((index, value)) = returns
        .iter()
        .copied()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(crate::OniroError::Component(format!(
            "evaluation return {index} is non-finite ({value})"
        )));
    }
    Ok(returns.iter().map(|value| f64::from(*value)).sum::<f64>() / returns.len() as f64)
}

#[cfg(test)]
mod tests {
    use super::mean_eval_return;

    #[test]
    fn evaluation_never_reports_empty_or_non_finite_success() {
        let empty = mean_eval_return(&[]).expect_err("empty evaluation must fail");
        assert!(empty.to_string().contains("no episode returns"));

        let non_finite =
            mean_eval_return(&[1.0, f32::NAN]).expect_err("non-finite evaluation must fail");
        assert!(non_finite.to_string().contains("return 1 is non-finite"));

        assert_eq!(
            mean_eval_return(&[1.0, 3.0]).expect("mean_eval_return succeeds"),
            2.0
        );
    }
}
