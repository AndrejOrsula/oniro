//! Shared browser playground for training, watching policies and plotting returns.
//! [`PlaygroundApp`] drives a [`PlaygroundBackend`] through [`controls`] and queued [`requests`].

mod autostart;
mod chart;
mod chrome;
mod controls;
mod provenance;
mod requests;
mod scene;
mod status;
#[cfg(test)]
mod tests;

use crate::{ParsedBrowserRequest, PlaygroundBackend, PolicyMode, RunOptions, kit, style};
use controls::Controls;
use eframe::egui::{self, Sense, Vec2};
use requests::{AutostartLaunch, PolicyRequest, RunRequest, RunRequests};
use std::fmt;
use std::fmt::{Debug, Formatter};

/// A lane, grid or curve-point count as a screen coordinate factor.
#[expect(
    clippy::cast_precision_loss,
    reason = "on-screen counts stay far below 2^24, where every integer is exact in f32"
)]
#[must_use]
const fn screen_count(count: usize) -> f32 {
    count as f32
}

/// Root eframe application shared by both browser binaries.
pub struct PlaygroundApp {
    backend: Box<dyn PlaygroundBackend>,
    /// The pickers and config row.
    controls: Controls,
    /// Queued starts and policy loads, the one-shot autostart and its rejection notice.
    requests: RunRequests,
    /// The app is the whole page with the demo kit loaded: its header carries the portfolio link and
    /// the scheme toggle, which an embedded demo leaves to its host.
    page_chrome: bool,
}

impl Debug for PlaygroundApp {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PlaygroundApp")
            .finish_non_exhaustive()
    }
}

impl PlaygroundApp {
    /// Build the app, apply shared styling, follow the demo kit's scheme, and cache the algorithms.
    /// Select `reinforce` by default when available, else the first algorithm.
    #[must_use]
    pub fn new(ctx: &egui::Context, backend: Box<dyn PlaygroundBackend>) -> Self {
        style::apply(ctx);
        kit::follow(ctx);
        let controls = Controls::new(&*backend);
        Self {
            backend,
            controls,
            requests: RunRequests::default(),
            page_chrome: kit::full_page(),
        }
    }

    /// Queue a parsed URL request to fire on the first frame (selects the algo/env, applies config
    /// overrides, clicks Train). Called by the binary crate after parsing `location.search`; a
    /// plain load, with no autostart request, stays idle.
    pub fn set_browser_request(&mut self, request: ParsedBrowserRequest) {
        if let Some(autostart) = request.autostart {
            self.requests.autostart = Some(RunRequest {
                request: autostart,
                options: request.options.unwrap_or_default(),
            });
        }
    }

    /// Request a (re)start: paint a "preparing" notice THIS frame and hand the captured run to the
    /// backend on a later frame (backend construction can block the single wasm thread — Dreamer
    /// bootstraps a policy curriculum). `request_repaint` guarantees that later frame runs promptly.
    fn request_start(&mut self, ctx: &egui::Context, options: RunOptions) {
        let spec = self.controls.take_spec(&*self.backend);
        self.requests.queue_start(spec, options);
        ctx.request_repaint();
    }

    /// Queue loading after the current frame paints its preparation status.
    fn request_policy(
        &mut self,
        ctx: &egui::Context,
        url: String,
        mode: PolicyMode,
        options: RunOptions,
    ) {
        let spec = self.controls.take_spec(&*self.backend);
        self.requests.queue_policy(PolicyRequest {
            url,
            mode,
            spec,
            options,
        });
        ctx.request_repaint();
    }

    /// Abandon a queued or in-flight policy load. Backend reset drops the load's result slot, so a
    /// fetch that settles later changes nothing.
    fn cancel_policy_load(&mut self) {
        self.backend.reset();
        self.requests.policy = None;
        self.requests.notice = None;
    }

    /// Hand the backend any request a previous frame painted as pending, before the pump, so the new
    /// run advances this same frame.
    fn dispatch_ready_requests(&mut self, frame: u64) {
        if let Some(start) = self.requests.take_ready_start(frame) {
            self.backend
                .start_with_options(&start.request, start.options);
        }
        if let Some(policy) = self.requests.take_ready_policy(frame) {
            self.requests.active_policy_spec = Some(policy.spec.clone());
            self.backend
                .request_policy(&policy.url, policy.mode, &policy.spec, policy.options);
        }
    }
}

impl eframe::App for PlaygroundApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let frame = ui.ctx().cumulative_frame_nr();
        self.controls.sanitize(&*self.backend);
        // Device loss can make the tier unavailable while its task still needs cleanup.
        if !self.backend.tier_available() {
            self.backend
                .tick(ui.ctx(), self.controls.rtf, self.controls.shown_lanes);
            self.tier_unavailable_screen(ui);
            self.requests.stamp(frame);
            return;
        }

        // URL-driven autostart (one-shot): select the algo/env, apply config overrides, click Train.
        // Like a click, it only queues the run, which a later frame builds. Setting
        // `prev_algo == algo_idx` suppresses the controls row's algo-change reseed that would
        // otherwise clobber the URL's `iters`/`envs` overrides.
        if let Some(autostart) = self.requests.autostart.take() {
            match self.apply_autostart(autostart.request, autostart.options) {
                Some(AutostartLaunch::Policy { url, mode }) => {
                    self.request_policy(ui.ctx(), url, mode, autostart.options);
                }
                Some(AutostartLaunch::Train) => self.request_start(ui.ctx(), autostart.options),
                None => {}
            }
        }

        self.dispatch_ready_requests(frame);

        // Advance the backend one frame (train + display on CPU; refresh mirrors on GPU).
        self.backend
            .tick(ui.ctx(), self.controls.rtf, self.controls.shown_lanes);
        if !self.backend.policy_loading() {
            self.requests.active_policy_spec = None;
        }

        egui::Frame::central_panel(ui.style())
            .inner_margin(egui::Margin::symmetric(16, 12))
            .show(ui, |ui| {
                // The footer stays at the bottom of the window, below the scrolling page.
                let footer = if self.page_chrome {
                    chrome::FOOTER_HEIGHT
                } else {
                    0.0
                };
                let viewport_height = (ui.available_height() - footer).max(0.0);
                egui::ScrollArea::vertical()
                    .auto_shrink([false; 2])
                    .max_height(viewport_height)
                    .show(ui, |ui| self.body(ui, viewport_height));
                self.demos_link(ui);
            });
        // Whatever this frame queued has now been painted as pending.
        self.requests.stamp(frame);
    }
}

impl PlaygroundApp {
    fn body(&mut self, ui: &mut egui::Ui, viewport_height: f32) {
        let top = ui.cursor().top();
        let controls_locked = self.requests.is_queued()
            || self.backend.policy_loading()
            || self.backend.pending_spec().is_some();
        self.header(ui);
        ui.add_space(10.0);

        ui.add_enabled_ui(!controls_locked, |ui| {
            ui.horizontal_wrapped(|ui| self.controls.ui(ui, &*self.backend));
        });

        ui.add_space(4.0);

        self.run_buttons(ui, controls_locked);
        self.provenance(ui);

        ui.add_space(6.0);

        self.status_line(ui);

        ui.add_space(8.0);

        let width = ui.available_width();
        let avail = viewport_height - (ui.cursor().top() - top);
        let curve_h = (avail * 0.30).clamp(120.0, 220.0);
        let scene_h = (avail - curve_h - 8.0 - ui.spacing().item_spacing.y).max(200.0);
        let (scene_rect, _s) = ui.allocate_at_least(Vec2::new(width, scene_h), Sense::hover());
        scene::draw_scene(ui, scene_rect, &*self.backend);
        ui.add_space(8.0);
        let (plot_rect, _p) = ui.allocate_at_least(Vec2::new(width, curve_h), Sense::hover());
        chart::draw_plot(ui, plot_rect, &*self.backend);
    }

    /// Train/Restart, then Pause|Resume or Stop and Reset while a run is live.
    fn run_buttons(&mut self, ui: &mut egui::Ui, controls_locked: bool) {
        ui.horizontal_wrapped(|ui| {
            let watching = self.backend.is_watching();
            let live = self.backend.is_running()
                || self.backend.is_paused()
                || self.backend.is_done()
                || watching;
            let train_label = if live { "Restart" } else { "Train" };
            // The page's main action, as the kit's primary button.
            let train = style::primary_button(train_label, ui.visuals());
            if ui.add_enabled(!controls_locked, train).clicked() {
                // A manual (re)start supersedes whatever the URL asked for, so an autostart-mismatch
                // notice no longer describes the run about to begin.
                self.requests.notice = None;
                self.request_start(ui.ctx(), RunOptions::default());
            }
            // A run is "live" if it is training, paused, or finished — a failed build is none of
            // these, so it shows only Train.
            if live {
                let running = self.backend.is_running();
                let done = self.backend.is_done();
                if self.backend.can_pause() {
                    if done {
                        ui.add_enabled(false, egui::Button::new("done"));
                    } else {
                        let paused = self.backend.is_paused();
                        let label = if paused { "Resume" } else { "Pause" };
                        if ui.button(label).clicked() {
                            self.backend.set_paused(!paused);
                            ui.ctx().request_repaint();
                        }
                    }
                } else if running || watching {
                    if ui.button("Stop").clicked() {
                        self.backend.stop();
                    }
                } else {
                    ui.add_enabled(false, egui::Button::new("done"));
                }
                if ui.button("Reset").clicked() {
                    self.backend.reset();
                    self.requests.clear_queued();
                    self.requests.notice = None;
                }
            }
        });
    }
}
