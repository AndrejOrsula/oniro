//! Managed training dispatch and checkpoint commit orchestration.

use std::path::Path;

use super::artifacts::{RunArtifacts, VerifiedArtifacts};
use super::observer;
use crate::registry::TrainOutcome;
use crate::run_metadata::{RunIdentity, obs_layout_fingerprint};
use crate::runtime::{RunOutcome, RuntimeContext};
use crate::toolkit::backend;
use crate::toolkit::obs_layout::ObsLayout;
use crate::validation::ResolvedRunPlan;
use crate::{RunConfig, RunMeta, RunResult, registry, run_metadata};

#[must_use]
pub(crate) fn run_training_impl(
    config: &RunConfig,
    resume: Option<&Path>,
    mut context: RuntimeContext,
) -> RunOutcome<RunResult> {
    // Keep the validated values alive through orchestration. Public callers
    // already validate, but this private boundary also has tests and must not
    // rely on every future caller remembering that precondition.
    let plan = match ResolvedRunPlan::resolve(config) {
        Ok(plan) => plan,
        Err(error) => return RunOutcome::Failed(error),
    };
    // The context carries the run's resolved backend tier and authoritative seed from here on.
    context.bind_resolved_tier(plan.tier);
    let seed = context
        .seed()
        .expect("every public training entry point constructs the context via `for_training`");
    let resume_from = resume.map_or_else(|| "cold".to_string(), |path| path.display().to_string());
    let span = tracing::info_span!(
        target: "oniro::run",
        "training_run",
        algo = %config.train.algo,
        env = %config.train.env,
        seed = seed,
        steps = plan.steps,
        num_envs = plan.num_envs,
        requested_tier = ?config.run.tier,
        resume_from = %resume_from,
    );
    let _entered = span.enter();
    tracing::info!(target: "oniro::run", "training requested");

    let result = run_training_inner(config, &plan, resume, &mut context);
    match &result {
        Ok(output) => tracing::info!(target: "oniro::run",
            run_dir = %output.run_dir().display(),
            steps = output.steps(),
            "training complete"
        ),
        Err(error) => tracing::debug!(target: "oniro::run", error = %error, "training failed"),
    }
    RunOutcome::from_result(result)
}

/// Verify a resume ancestor against the requested run before any directory is claimed: its
/// path as text, its committed identity, recorded observation layout and resumability.
fn verify_ancestor(
    ancestor: &Path,
    identity: &RunIdentity,
    layout: Option<&ObsLayout>,
) -> crate::Result<VerifiedArtifacts> {
    if ancestor.to_str().is_none() {
        return Err(crate::OniroError::InvalidConfig(format!(
            "resume path {} is not valid UTF-8, so run metadata cannot record it",
            ancestor.display()
        )));
    }
    let verified = RunArtifacts::at(ancestor).verify(Some(identity))?;
    verified.meta.ensure_obs_layout_matches(layout)?;
    Ok(verified)
}

fn run_training_inner(
    config: &RunConfig,
    plan: &ResolvedRunPlan,
    resume: Option<&Path>,
    context: &mut RuntimeContext,
) -> crate::Result<RunResult> {
    // `validate()` ran in the public entry point. Resolve every fallible, read-only prerequisite
    // before claiming a run directory; rejected resume/config state must not consume a suffix.
    let algo = registry::find_algo(&config.train.algo).ok_or_else(|| {
        crate::OniroError::InvalidConfig(format!("unknown train.algo {:?}", config.train.algo))
    })?;
    let resolved_tier = context
        .resolved_tier()
        .expect("run_training_impl binds the plan's concrete tier before dispatch");
    let identity = RunIdentity::from_config(config, resolved_tier)?;
    let layout = run_metadata::observation_layout(config, resolved_tier)?;

    let verified_ancestor = resume
        .map(|ancestor| verify_ancestor(ancestor, &identity, layout.as_ref()))
        .transpose()?;
    let generation = verified_ancestor.as_ref().map_or(Ok(1), |verified| {
        verified.generation.checked_add(1).ok_or_else(|| {
            crate::OniroError::ArtifactCompatibility(
                "checkpoint generation counter exhausted".to_string(),
            )
        })
    })?;

    let mut artifacts = RunArtifacts::claim(config)?;

    tracing::info!(target: "oniro::run",
        run_dir = %artifacts.run_dir().display(),
        resolved_tier = ?resolved_tier,
        "training started"
    );

    if resolved_tier != crate::Tier::Gpu {
        let advice = backend::recommend_backend(
            &config.train.algo,
            algo.advisory_hidden(config),
            config.train.pixel.is_some(),
        );
        let compiled_backend = context.compiled_backend();
        if compiled_backend != advice.recommended {
            let gpu_feature = if advice.recommended == "gpu" {
                "enable"
            } else {
                "disable"
            };
            tracing::warn!(target: "oniro::run",
                compiled_backend = compiled_backend,
                recommended_backend = advice.recommended,
                reason = advice.reason,
                gpu_feature = gpu_feature,
                "backend recommendation differs from compiled backend"
            );
        }
    }

    // Keep adapters installed through authoritative metric finalization. CPU wrappers finalize
    // before checkpoint writes; the second call below is deduplicated. Resident paths finalize here.
    let installed = observer::install_run_observers(
        &artifacts,
        context,
        observer::live_config_for_run(config, algo, resolved_tier),
    );
    let verified_resume = verified_ancestor
        .as_ref()
        .map(|verified| verified.snapshot.run_dir());
    let outcome = observer::admit_population(config, resolved_tier)
        .and_then(|()| algo.train(config, artifacts.checkpoint_writer(), verified_resume));
    let TrainOutcome {
        events,
        checkpoints,
        final_metric,
    } = match outcome {
        Ok(outcome) => outcome,
        Err(error) => {
            drop(installed);
            artifacts.release_if_empty();
            return Err(error);
        }
    };

    if let Err(error) = super::stream_events(&events) {
        drop(installed);
        artifacts.release_if_empty();
        return Err(error);
    }
    drop(installed);

    let meta = RunMeta {
        schema_version: RunMeta::SCHEMA_VERSION,
        algo: config.train.algo.clone(),
        env: config.train.env.clone(),
        seed: config.run.seed,
        iterations: plan.steps as u64,
        resumed_from: resume.map(Path::to_path_buf),
        final_metric,
        checkpoints,
        resolved_tier,
        normalize_obs: config.train.normalize_obs,
        normalize_reward: config.train.normalize_reward,
        normalize_epsilon: config.train.normalize_epsilon,
        // Stamped at commit by the artifacts module: the manifest-schema declaration is a
        // checkpoint-set rule, owned where the manifest is assembled.
        artifact_manifest_schema: None,
        obs_layout_fingerprint: layout.as_ref().map(obs_layout_fingerprint),
    };
    artifacts.commit_generation(meta, identity, config, generation)?;
    tracing::info!(target: "oniro::run",
        final_metric = final_metric,
        checkpoint = %artifacts.meta_path().display(),
        "run artifacts committed"
    );

    Ok(artifacts.into_result(plan.steps as u64))
}
