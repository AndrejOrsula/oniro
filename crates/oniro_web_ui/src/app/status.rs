//! Run status, progress and autostart notices.

use super::PlaygroundApp;
use crate::RunSpec;
use eframe::egui::{self, Color32};

/// Use only bundled glyphs for the solve badge.
pub(super) const SOLVED_BADGE: &str = "SOLVED ✔";

impl PlaygroundApp {
    pub(super) fn status_line(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            let watching = self.backend.is_watching();
            let live = self.backend.is_running()
                || self.backend.is_paused()
                || self.backend.is_done()
                || watching;
            let pending = self
                .requests
                .queued_spec()
                .or_else(|| {
                    self.backend
                        .policy_loading()
                        .then(|| self.requests.active_policy_spec.clone())
                        .flatten()
                })
                .or_else(|| self.backend.pending_spec());
            self.render_status(ui, pending, watching, live);
            // Keep the reason for a rejected autostart visible.
            if let Some(notice) = &self.requests.notice {
                ui.separator();
                ui.colored_label(ui.visuals().warn_fg_color, notice.as_str());
            }
        });
    }

    fn render_status(
        &mut self,
        ui: &mut egui::Ui,
        pending: Option<RunSpec>,
        watching: bool,
        live: bool,
    ) {
        if let Some(spec) = pending {
            ui.spinner();
            if self.requests.policy.is_some() || self.backend.policy_loading() {
                ui.label(format!("loading policy · {} × {}…", spec.algo, spec.env));
                if ui.button("Cancel").clicked() {
                    self.cancel_policy_load();
                }
            } else {
                ui.label(format!(
                    "preparing {} × {} · seed {} · {} iterations · {} envs…",
                    spec.algo, spec.env, spec.seed, spec.iterations, spec.num_envs
                ));
            }
            return;
        }
        if let Some(msg) = self.backend.error() {
            ui.colored_label(ui.visuals().warn_fg_color, format!("error: {msg}"));
            return;
        }
        if self.render_warmup_status(ui) {
            return;
        }
        if live {
            self.render_live_status(ui, watching);
        } else {
            ui.label("Ready");
        }
    }

    fn render_warmup_status(&self, ui: &mut egui::Ui) -> bool {
        if self.backend.is_running()
            && self.backend.updates() == 0
            && let Some(hint) = self.backend.warmup_hint()
        {
            ui.spinner();
            ui.colored_label(ui.visuals().warn_fg_color, hint);
            true
        } else {
            false
        }
    }

    fn render_live_status(&self, ui: &mut egui::Ui, watching: bool) {
        let (returns, label) = if watching {
            ui.label("Watching policy");
            let returns = self.backend.watch_episode_returns();
            if !returns.is_empty() {
                ui.separator();
                ui.label(format!("recent episodes: {}", returns.len()));
            }
            (returns, "last return")
        } else {
            ui.label(format!(
                "update {} / {}",
                self.backend.updates(),
                self.backend.target()
            ));
            (self.backend.curve().values(), "mean return")
        };
        if let Some(&last) = returns.last() {
            ui.separator();
            ui.label(format!("{label} {last:.1}"));
            if let Some(bar) = self.backend.solved_threshold(self.backend.render_env())
                && last >= bar
            {
                ui.separator();
                ui.colored_label(Color32::from_rgb(0x2e, 0xa0, 0x43), SOLVED_BADGE);
            }
        }
        if self.backend.is_done() {
            ui.separator();
            ui.label("done");
        }
    }
}
