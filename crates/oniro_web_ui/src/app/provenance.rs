//! Recipe details, policy provenance and demo links.

use super::PlaygroundApp;
use crate::PretrainedPolicy;
use eframe::egui;

/// Build a watch link if all fields can be used unescaped and the manifest path is same-origin.
#[must_use]
pub(super) fn watch_url(policy: &PretrainedPolicy) -> Option<String> {
    let plain = |value: &str, extra: &[u8]| {
        !value.is_empty()
            && value.bytes().all(|byte| {
                byte.is_ascii_alphanumeric() || b"_-".contains(&byte) || extra.contains(&byte)
            })
    };
    (plain(&policy.algo, b"")
        && plain(&policy.env, b"")
        && plain(&policy.manifest_url, b"./~")
        && crate::is_same_origin_policy_url(&policy.manifest_url))
    .then(|| {
        format!(
            "?algo={}&env={}&policy={}&watch=1&go=1",
            policy.algo, policy.env, policy.manifest_url
        )
    })
}

impl PlaygroundApp {
    pub(super) fn provenance(&self, ui: &mut egui::Ui) {
        ui.collapsing("Run details", |ui| self.run_details(ui));
        let curated = self.backend.try_these();
        if !curated.is_empty() {
            ui.horizontal_wrapped(|ui| {
                ui.label("Train a preset");
                for run in curated {
                    let url = format!(
                        "?algo={}&env={}&seed={}&iters={}&go=1",
                        run.algo, run.env, run.seed, run.iterations
                    );
                    if ui.button(run.label).clicked() {
                        self.backend.navigate_to(&url);
                    }
                }
            });
        }
        let pretrained: Vec<_> = if self.backend.supports_policy_loading() {
            self.backend
                .pretrained_policies()
                .iter()
                .filter_map(|policy| watch_url(policy).map(|url| (policy.label.clone(), url)))
                .collect()
        } else {
            Vec::new()
        };
        if !pretrained.is_empty() {
            ui.horizontal_wrapped(|ui| {
                ui.label("Watch pretrained");
                for (label, url) in pretrained {
                    if ui.button(label).clicked() {
                        self.backend.navigate_to(&url);
                    }
                }
            });
        }
    }

    fn run_details(&self, ui: &mut egui::Ui) {
        let recipe = self
            .controls
            .valid_envs(&*self.backend)
            .get(self.controls.env_idx)
            .map(|env| {
                self.backend
                    .recipe_card(self.controls.algo_name(), &env.name)
            });
        for card in recipe
            .into_iter()
            .chain(self.backend.loaded_policy_provenance())
        {
            ui.heading(card.title);
            for line in card.lines {
                ui.label(line);
            }
        }
    }
}
