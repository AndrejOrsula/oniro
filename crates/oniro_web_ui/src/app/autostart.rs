//! Applying a URL-driven [`Autostart`] to the controls, exactly or not at all.

use super::PlaygroundApp;
use super::requests::AutostartLaunch;
use crate::{Autostart, MAX_SHOWN_LANES, PolicyMode, RunOptions};

impl PlaygroundApp {
    /// Apply a URL-driven [`Autostart`] exactly. Returns what to launch only when the request is
    /// safe to queue; otherwise sets the rejection notice and changes no control. In particular, an
    /// unknown algorithm, unknown environment, or unsupported capability pair is an error — it must
    /// not train the constructor's default pair.
    #[expect(
        clippy::too_many_lines,
        reason = "each autostart refusal is checked in order before anything is queued"
    )]
    pub(super) fn apply_autostart(
        &mut self,
        a: Autostart,
        options: RunOptions,
    ) -> Option<AutostartLaunch> {
        let backend = &*self.backend;
        let controls = &mut self.controls;
        let notice = &mut self.requests.notice;
        if let Some(error) = a.error {
            *notice = Some(format!("autostart rejected: {error}"));
            return None;
        }
        if a.watch == Some(true) && a.policy_url.is_none() {
            *notice = Some("autostart rejected: watch mode requires a policy URL".to_string());
            return None;
        }
        if a.policy_url.is_some() && !backend.supports_policy_loading() {
            *notice = Some(
                "autostart rejected: policy loading is unavailable until this backend supports it"
                    .to_string(),
            );
            return None;
        }
        if options.smoothness && !backend.supports_smoothness() {
            *notice = Some(
                "autostart rejected: action smoothness is unavailable on this backend".to_string(),
            );
            return None;
        }

        let next_algo_idx = if let Some(name) = &a.algo {
            if let Some(index) = controls.algos.iter().position(|m| &m.name == name) {
                index
            } else {
                *notice = Some(format!(
                    "autostart rejected: algorithm {name:?} is not available on this page"
                ));
                return None;
            }
        } else {
            controls.algo_idx
        };
        let next_algo = controls
            .algos
            .get(next_algo_idx)
            .map_or("", |meta| meta.name.as_str());
        let next_envs = backend.envs_for(next_algo);
        if next_envs.is_empty() {
            *notice = Some(format!(
                "autostart rejected: algorithm {next_algo:?} has no supported environment on this page"
            ));
            return None;
        }
        let next_env_idx = if let Some(name) = &a.env {
            if let Some(index) = next_envs.iter().position(|env| &env.name == name) {
                index
            } else {
                *notice = Some(format!(
                    "autostart rejected: environment {name:?} is not supported for algorithm {next_algo:?}"
                ));
                return None;
            }
        } else if next_algo_idx != controls.algo_idx {
            0
        } else {
            controls.env_idx.min(next_envs.len().saturating_sub(1))
        };

        if matches!(a.iterations, Some(0)) {
            *notice = Some("autostart rejected: iterations must be greater than zero".to_string());
            return None;
        }
        if let Some(iterations) = a
            .iterations
            .filter(|&value| value > backend.max_iterations())
        {
            *notice = Some(format!(
                "autostart rejected: iterations must not exceed {} (received {iterations})",
                backend.max_iterations()
            ));
            return None;
        }
        if matches!(a.num_envs, Some(0)) {
            *notice = Some("autostart rejected: envs must be greater than zero".to_string());
            return None;
        }
        let max_num_envs = backend.max_num_envs(next_algo);
        if let Some(num_envs) = a.num_envs.filter(|&value| value > max_num_envs) {
            *notice = Some(format!(
                "autostart rejected: envs must not exceed {max_num_envs} for {next_algo:?} \
                 (received {num_envs})"
            ));
            return None;
        }
        if matches!(a.shown_lanes, Some(0)) {
            *notice = Some("autostart rejected: shown lanes must be greater than zero".to_string());
            return None;
        }
        if let Some(lanes) = a.shown_lanes.filter(|&value| value > MAX_SHOWN_LANES) {
            *notice = Some(format!(
                "autostart rejected: shown lanes must not exceed {MAX_SHOWN_LANES} (received {lanes})"
            ));
            return None;
        }

        let algo_changed = next_algo_idx != controls.algo_idx;
        controls.algo_idx = next_algo_idx;
        controls.prev_algo = next_algo_idx;
        // Select the algorithm defaults before applying URL overrides, so each URL-selected field
        // takes precedence.
        if algo_changed || a.algo.is_some() {
            controls.iterations = backend.default_iterations(next_algo);
            controls.num_envs = backend.default_num_envs(next_algo);
        }
        controls.env_idx = next_env_idx;
        if let Some(s) = a.seed {
            controls.seed = s;
        }
        if let Some(it) = a.iterations {
            controls.iterations = it;
        }
        if let Some(n) = a.num_envs {
            controls.num_envs = n;
        }
        if let Some(l) = a.shown_lanes {
            controls.shown_lanes = l;
        }
        if let Some(measure) = a.measure {
            controls.measure = measure;
        }
        *notice = None;
        Some(match a.policy_url {
            Some(url) => AutostartLaunch::Policy {
                url,
                mode: if a.watch == Some(true) {
                    PolicyMode::Watch
                } else {
                    PolicyMode::WarmStart
                },
            },
            None => AutostartLaunch::Train,
        })
    }
}
