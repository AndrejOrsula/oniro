//! Training and playback controls.

use crate::{AlgoMeta, EnvMeta, MAX_SHOWN_LANES, PlaygroundBackend, RunSpec};
use eframe::egui;
use std::ops::RangeInclusive;

/// Playback speed as a multiple of real time.
pub(super) const RTF_RANGE: RangeInclusive<f32> = 0.1..=32.0;

/// Run settings and the backend’s algorithm list.
pub(super) struct Controls {
    /// Cached for the life of the backend.
    pub(super) algos: Vec<AlgoMeta>,
    pub(super) algo_idx: usize,
    /// Index in the selected algorithm’s environment list.
    pub(super) env_idx: usize,
    /// A selection change restores the new algorithm’s defaults.
    pub(super) prev_algo: usize,
    pub(super) seed: u64,
    pub(super) iterations: usize,
    pub(super) num_envs: usize,
    /// Playback speed for backends with independent rendering.
    pub(super) rtf: f32,
    /// Lanes visible in the grid or swarm.
    pub(super) shown_lanes: usize,
    /// URL autostart opts in once. The next start consumes this flag.
    pub(super) measure: bool,
}

impl Controls {
    /// Select REINFORCE if available, otherwise the first algorithm.
    pub(super) fn new(backend: &dyn PlaygroundBackend) -> Self {
        let algos = backend.algos();
        let algo_idx = algos
            .iter()
            .position(|a| a.name == "reinforce")
            .unwrap_or(0);
        let default_algo = algos.get(algo_idx).map_or("", |a| a.name.as_str());
        let iterations = backend.default_iterations(default_algo);
        let num_envs = backend.default_num_envs(default_algo);
        Self {
            algos,
            algo_idx,
            env_idx: 0,
            prev_algo: algo_idx,
            seed: 42,
            iterations,
            num_envs,
            rtf: 1.0,
            shown_lanes: 4,
            measure: false,
        }
    }

    #[must_use]
    pub(super) fn algo_name(&self) -> &str {
        self.algos
            .get(self.algo_idx)
            .map_or("", |a| a.name.as_str())
    }

    #[must_use]
    pub(super) fn valid_envs(&self, backend: &dyn PlaygroundBackend) -> Vec<EnvMeta> {
        backend.envs_for(self.algo_name())
    }

    #[must_use]
    fn env_name(&self, backend: &dyn PlaygroundBackend) -> String {
        self.valid_envs(backend)
            .get(self.env_idx)
            .map(|e| e.name.clone())
            .unwrap_or_default()
    }

    /// Clamp counts to the widget bounds. A zero backend cap becomes one.
    /// Clamp speed to [`RTF_RANGE`] and reset non-finite values to 1.
    pub(super) fn sanitize(&mut self, backend: &dyn PlaygroundBackend) {
        self.iterations = self.iterations.clamp(1, backend.max_iterations().max(1));
        let max_num_envs = backend.max_num_envs(self.algo_name()).max(1);
        self.num_envs = self.num_envs.clamp(1, max_num_envs);
        self.shown_lanes = self.shown_lanes.clamp(1, MAX_SHOWN_LANES);
        self.rtf = if self.rtf.is_finite() {
            self.rtf.clamp(*RTF_RANGE.start(), *RTF_RANGE.end())
        } else {
            1.0
        };
    }

    #[must_use]
    pub(super) fn spec(&self, backend: &dyn PlaygroundBackend) -> RunSpec {
        RunSpec {
            algo: self.algo_name().to_string(),
            env: self.env_name(backend),
            seed: self.seed,
            iterations: self.iterations,
            num_envs: self.num_envs,
            shown_lanes: self.shown_lanes,
            measure: self.measure,
        }
    }

    /// Apply bounds and consume the measurement flag for this run.
    pub(super) fn take_spec(&mut self, backend: &dyn PlaygroundBackend) -> RunSpec {
        self.sanitize(backend);
        let spec = self.spec(backend);
        self.measure = false;
        spec
    }

    pub(super) fn ui(&mut self, ui: &mut egui::Ui, backend: &dyn PlaygroundBackend) {
        let selected = self
            .algos
            .get(self.algo_idx)
            .map_or("", |algo| algo.label.as_str());
        egui::ComboBox::from_id_salt("algo")
            .selected_text(selected)
            .show_ui(ui, |ui| {
                for (i, algo) in self.algos.iter().enumerate() {
                    ui.selectable_value(&mut self.algo_idx, i, algo.label.as_str());
                }
            });

        if self.algo_idx != self.prev_algo {
            self.prev_algo = self.algo_idx;
            let algo = self.algo_name().to_string();
            self.iterations = backend.default_iterations(&algo);
            self.num_envs = backend.default_num_envs(&algo);
            self.env_idx = 0;
        }

        let env_metas = self.valid_envs(backend);
        if self.env_idx >= env_metas.len() {
            self.env_idx = 0;
        }
        egui::ComboBox::from_id_salt("env")
            .selected_text(
                env_metas
                    .get(self.env_idx)
                    .map(|e| e.label.clone())
                    .unwrap_or_default(),
            )
            .show_ui(ui, |ui| {
                for (i, e) in env_metas.iter().enumerate() {
                    ui.selectable_value(&mut self.env_idx, i, &e.label);
                }
            });

        ui.label("seed");
        ui.add(egui::DragValue::new(&mut self.seed).speed(1.0));
        ui.label("iterations");
        ui.add(
            egui::DragValue::new(&mut self.iterations)
                .range(1..=backend.max_iterations().max(1))
                .speed(10.0),
        );
        ui.label("envs");
        // The backend checks trainer-specific lane counts and memory before training.
        let max_num_envs = backend.max_num_envs(self.algo_name()).max(1);
        ui.add(
            egui::DragValue::new(&mut self.num_envs)
                .range(1..=max_num_envs)
                .speed(1.0),
        );

        if backend.supports_realtime_display() {
            // The slider, value and label must wrap together.
            let text = "speed ×";
            let spacing = ui.spacing();
            let needed = spacing.slider_width
                + 2.0 * spacing.interact_size.x
                + 2.0 * spacing.item_spacing.x
                + egui::WidgetText::from(text)
                    .into_galley(
                        ui,
                        Some(egui::TextWrapMode::Extend),
                        f32::INFINITY,
                        egui::TextStyle::Body,
                    )
                    .size()
                    .x;
            if ui.available_size_before_wrap().x < needed {
                ui.end_row();
            }
            ui.add(
                egui::Slider::new(&mut self.rtf, RTF_RANGE)
                    .logarithmic(true)
                    .text(text),
            );
        }
        // GPU swarm width is fixed by the trainer.
        if backend.supports_shown_lanes() {
            ui.add(
                egui::DragValue::new(&mut self.shown_lanes)
                    .range(1..=MAX_SHOWN_LANES)
                    .speed(1.0),
            );
            ui.label("show lanes");
        }
    }
}
