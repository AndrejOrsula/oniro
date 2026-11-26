use crate::Curve;
use eframe::egui;

/// One selectable algorithm in the picker (`name` is the registry key, `label` the display text).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AlgoMeta {
    /// Registry selector sent to the backend.
    pub name: String,
    /// Text shown in the picker.
    pub label: String,
}

/// One selectable environment compatible with the current algo.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnvMeta {
    /// Environment selector passed to the backend when this option is chosen.
    pub name: String,
    /// Text displayed for this environment in the picker.
    pub label: String,
}

/// A titled plain-text card in the run details: the selected cell's recipe or a loaded policy's
/// provenance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecipeCard {
    /// Heading displayed above the recipe details.
    pub title: String,
    /// Ordered plain-text details displayed beneath the heading.
    pub lines: Vec<String>,
}

impl RecipeCard {
    /// The recipe card for one cell's TOML overlay: its non-blank lines, or "Family defaults" when
    /// the overlay is empty and the cell trains the family's library defaults.
    #[must_use]
    pub fn from_recipe(recipe: &str) -> Self {
        let lines: Vec<String> = recipe
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .map(str::to_owned)
            .collect();
        Self {
            title: "Recipe".into(),
            lines: if lines.is_empty() {
                vec!["Family defaults".into()]
            } else {
                lines
            },
        }
    }
}

/// A curated autostart run offered by one browser backend.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CuratedRun {
    /// Link text displayed for this preset run.
    pub label: String,
    /// Algorithm registry selector encoded into the run URL.
    pub algo: String,
    /// Compatible environment selector encoded into the run URL.
    pub env: String,
    /// Random-number-generator seed encoded into the run URL.
    pub seed: u64,
    /// Target number of training updates encoded into the run URL.
    pub iterations: usize,
}

/// An exported policy shipped with one browser page and offered as a watch link.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PretrainedPolicy {
    /// Link text displayed for this exported policy.
    pub label: String,
    /// Registry selector of the algorithm supported by the policy.
    pub algo: String,
    /// Selector of the environment supported by the policy.
    pub env: String,
    /// Root-relative manifest URL, accepted by [`crate::is_same_origin_policy_url`].
    pub manifest_url: String,
}

/// The first sampled curve point that cleared its solve threshold and its actual training iteration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CurveCrossing {
    /// Zero-based index of the first curve sample at or above the solve threshold.
    pub point_index: usize,
    /// One-based training iteration represented by that sample.
    pub iteration: usize,
}

/// The knobs the shared UI collects and hands a backend on Train. A backend translates this into its
/// own config (an oniro `RunConfig` on CPU, a `ResidentConfig` on GPU).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunSpec {
    /// Registry selector identifying the algorithm to train.
    pub algo: String,
    /// Selector identifying the environment to train in.
    pub env: String,
    /// Seed used to initialize the run's random-number generators.
    pub seed: u64,
    /// Target number of training updates for the run.
    pub iterations: usize,
    /// Parallel collection width (vectorized envs on CPU; resident lanes on GPU).
    pub num_envs: usize,
    /// How many lanes the viewer wants to WATCH (grid cells on CPU, swarm ghosts on GPU). Distinct
    /// from `num_envs`: you can train thousands of lanes but only render a handful.
    pub shown_lanes: usize,
    /// Opt-in resident phase timing. The GPU backend admits only cells that implement both phase
    /// timing and observation-export suppression; CPU backends ignore it.
    pub measure: bool,
}

/// Most training iterations a browser run accepts.
pub const MAX_ITERATIONS: usize = 1_000_000;
/// Most parallel environments a browser run accepts; a family can accept fewer.
pub const MAX_NUM_ENVS: usize = 1024;
/// Most lanes a browser page draws.
pub const MAX_SHOWN_LANES: usize = 64;

impl RunSpec {
    /// The first page-wide bound the run breaks, as a message; `None` when it keeps them all.
    #[must_use]
    pub fn bounds_error(&self) -> Option<String> {
        if self.iterations == 0 {
            return Some("iterations must be greater than zero".to_string());
        }
        if self.iterations > MAX_ITERATIONS {
            return Some(format!("iterations must not exceed {MAX_ITERATIONS}"));
        }
        if self.num_envs == 0 {
            return Some("envs must be greater than zero".to_string());
        }
        if self.num_envs > MAX_NUM_ENVS {
            return Some(format!("envs must not exceed {MAX_NUM_ENVS}"));
        }
        if self.shown_lanes == 0 {
            return Some("shown lanes must be greater than zero".to_string());
        }
        if self.shown_lanes > MAX_SHOWN_LANES {
            return Some(format!("shown lanes must not exceed {MAX_SHOWN_LANES}"));
        }
        None
    }
}

/// Additive per-request options. These stay attached to a queued start and are never backend-global.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RunOptions {
    /// Emit bounded action-smoothness interval and terminal JSON records.
    pub smoothness: bool,
}

/// How a backend should use a loaded policy artifact.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PolicyMode {
    /// Run the loaded actor greedily and report completed episode returns.
    Watch,
    /// Initialize training from the loaded actor, then continue the selected run.
    #[default]
    WarmStart,
}

/// The pluggable half of the playground: how a run is started, advanced each frame, and read back
/// for display.
///
/// The [`crate::PlaygroundApp`] owns one `Box<dyn PlaygroundBackend>` and drives it. Getters return
/// borrows into plain backend fields the backend refreshes inside [`tick`](PlaygroundBackend::tick)
/// — so a backend whose live state sits behind an `Rc<RefCell<_>>` (the GPU async task) mirrors it
/// into those fields each frame rather than leaking a `RefCell` borrow across the trait boundary.
pub trait PlaygroundBackend {
    // --- Static identity + roster ---
    /// Compute-tier badge text, e.g. `"CPU only"` / `"WebGPU ✔"`.
    #[must_use]
    fn tier(&self) -> &'static str;
    /// Whether the compute tier is actually available (GPU: a WebGPU device came up). `false` makes
    /// the app show a tier-unavailable notice instead of the controls.
    #[must_use]
    fn tier_available(&self) -> bool {
        true
    }
    /// One-line subtitle under the heading.
    #[must_use]
    fn intro(&self) -> &'static str;
    /// The selected cell's recipe card; see [`RecipeCard::from_recipe`].
    #[must_use]
    fn recipe_card(&self, algo: &str, env: &str) -> RecipeCard;
    /// Curated runs that can be opened as autostart URLs.
    #[must_use]
    fn try_these(&self) -> Vec<CuratedRun>;
    /// Policies shipped with this page, offered as watch links when policy loading is supported.
    #[must_use]
    fn pretrained_policies(&self) -> Vec<PretrainedPolicy> {
        Vec::new()
    }
    /// Navigate this browser page to a curated URL.
    fn navigate_to(&self, url: &str);
    /// A specific device label to show beside the tier badge — e.g. the actual WebGPU adapter name
    /// (`"NVIDIA GeForce RTX 4090 (Vulkan)"`). `None` → show nothing extra.
    #[must_use]
    fn device_label(&self) -> Option<String> {
        None
    }
    /// A prominent warning banner shown under the intro when something needs the user's attention —
    /// e.g. WebGPU fell back to a SOFTWARE adapter, so "GPU" training is actually on the CPU. `None`
    /// → no banner. Kept as an owned `String` so backends can build it from runtime device info.
    #[must_use]
    fn warning(&self) -> Option<String> {
        None
    }
    /// A hint shown while a run is live but has produced ZERO updates so far. The WebGPU tier uses it
    /// to explain the long first-iteration wait (the browser JIT-compiles & autotunes every GPU
    /// kernel on first use — seconds to tens of seconds — before the first update lands), so a slow
    /// start reads as "warming up", not "hung". `None` → just show the normal `update 0 / N` line.
    #[must_use]
    fn warmup_hint(&self) -> Option<&'static str> {
        None
    }
    /// The algos this backend can run (already filtered to browser-ready ones).
    #[must_use]
    fn algos(&self) -> Vec<AlgoMeta>;
    /// Environments compatible with `algo`.
    #[must_use]
    fn envs_for(&self, algo: &str) -> Vec<EnvMeta>;
    /// A sensible default iteration budget for `algo`.
    #[must_use]
    fn default_iterations(&self, algo: &str) -> usize;
    /// A sensible default collection width for `algo`.
    #[must_use]
    fn default_num_envs(&self, algo: &str) -> usize;
    /// Largest iteration budget accepted by this backend's run boundary.
    #[must_use]
    fn max_iterations(&self) -> usize;
    /// Largest collection width `algo` accepts at this backend's run boundary: a family whose
    /// trainer runs fewer lanes than the managed run of the same config is capped, not trained on
    /// fewer lanes.
    #[must_use]
    fn max_num_envs(&self, algo: &str) -> usize;
    /// Approximate "solved" return for `env` (drives the SOLVED badge); `None` = no badge.
    #[must_use]
    fn solved_threshold(&self, env: &str) -> Option<f32>;
    /// Whether the real-time-factor slider applies (CPU decoupled display honors it; the GPU swarm is
    /// refreshed once per on-device iteration, so it doesn't).
    #[must_use]
    fn supports_realtime_display(&self) -> bool;
    /// Whether the "show lanes" control applies — i.e. whether [`tick`](PlaygroundBackend::tick)'s
    /// `shown_lanes` actually changes what gets rendered. The CPU display pool honors any width, so
    /// this defaults to `true`; the GPU swarm's width is fixed by the resident trainer's snapshot
    /// (`min(num_envs, 64)`), so that backend returns `false` and the app HIDES the control rather
    /// than offering an inert one — the same treatment
    /// [`supports_realtime_display`](Self::supports_realtime_display) gives the RTF slider. Pages
    /// draw at most [`MAX_SHOWN_LANES`] lanes.
    #[must_use]
    fn supports_shown_lanes(&self) -> bool {
        true
    }
    /// Whether this backend honors the action-smoothness console opt-in.
    #[must_use]
    fn supports_smoothness(&self) -> bool {
        false
    }
    /// Whether this backend can load a browser policy artifact. Resident GPU currently rejects it.
    #[must_use]
    fn supports_policy_loading(&self) -> bool {
        false
    }
    /// Whether a live run can be paused/resumed (CPU) vs only stopped (GPU async task).
    #[must_use]
    fn can_pause(&self) -> bool;

    // --- Lifecycle ---
    /// (Re)build and start a run from `spec` with `options` bound to this request. Any failure
    /// must be surfaced via [`error`](Self::error) rather than panicking; on error, leave the
    /// backend in a not-running, not-done state. The shared app requests an opt-in only when the
    /// backend reports support for it, such as [`supports_smoothness`](Self::supports_smoothness).
    fn start_with_options(&mut self, spec: &RunSpec, options: RunOptions);
    /// [`start_with_options`](Self::start_with_options) with every opt-in off.
    fn start(&mut self, spec: &RunSpec) {
        self.start_with_options(spec, RunOptions::default());
    }
    /// Begin loading and using a policy artifact. Implementations may fetch asynchronously and
    /// report progress through `policy_loading`; failures must be returned by `error`.
    /// `spec` and `options` are the exact page request to use for watch or warm-start training.
    fn request_policy(
        &mut self,
        _url: &str,
        _mode: PolicyMode,
        _spec: &RunSpec,
        _options: RunOptions,
    ) {
    }
    /// True while the backend is fetching or preparing a policy request.
    #[must_use]
    fn policy_loading(&self) -> bool {
        false
    }
    /// True while a loaded policy is acting greedily without training.
    #[must_use]
    fn is_watching(&self) -> bool {
        false
    }
    /// Episode returns completed by watch mode, in completion order.
    #[must_use]
    fn watch_episode_returns(&self) -> &[f32] {
        &[]
    }
    /// Provenance supplied by a loaded artifact, if available.
    #[must_use]
    fn loaded_policy_provenance(&self) -> Option<RecipeCard> {
        None
    }
    /// Advance one frame. Called once per App UI invocation, including when the tier is unavailable,
    /// so lifecycle cleanup continues after device loss and paused/done displays keep animating.
    /// `rtf`/`shown_lanes` are the live slider values. Must `ctx.request_repaint()` while
    /// there is anything still moving. A backend that trains synchronously does its step budget here;
    /// one that trains on an async task just refreshes its mirrored fields from shared state.
    fn tick(&mut self, ctx: &egui::Context, rtf: f32, shown_lanes: usize);
    /// Pause or resume a live run (no-op if `!can_pause`).
    fn set_paused(&mut self, paused: bool);
    /// Cooperatively stop a live run (used when `!can_pause`).
    fn stop(&mut self);
    /// Tear down the current run entirely, back to idle.
    fn reset(&mut self);
    /// Exact replacement request queued behind a still-stopping owner. The shared UI locks config
    /// controls and displays this spec until the backend accepts or rejects it.
    #[must_use]
    fn pending_spec(&self) -> Option<RunSpec> {
        None
    }

    // --- Live state (refreshed in `tick`) ---
    /// Whether a run is currently active or awaiting its cooperative stop.
    #[must_use]
    fn is_running(&self) -> bool;
    /// Whether a loaded run is held by [`Self::set_paused`], neither stepping nor done; a backend
    /// that cannot pause never reports it.
    #[must_use]
    fn is_paused(&self) -> bool;
    /// Whether the current run has finished, successfully or otherwise.
    #[must_use]
    fn is_done(&self) -> bool;
    /// Current run or policy-load failure text, if an operation has failed.
    #[must_use]
    fn error(&self) -> Option<&str>;
    /// Learning updates completed so far.
    #[must_use]
    fn updates(&self) -> usize;
    /// Target update count for the current run.
    #[must_use]
    fn target(&self) -> usize;
    /// The mean-return learning curve so far (one point per completed update/iteration).
    #[must_use]
    fn curve(&self) -> &Curve;
    /// First curve sample at or above `threshold`, which callers pass as the env's solved bar.
    /// Backends whose points are not one per iteration (CPU: several episode returns per update;
    /// resident: sparse points) report the point's actual training iteration; the default treats
    /// each sample as one iteration. A backend that records the crossing live against the run's
    /// solved bar (resident) may ignore `threshold`.
    #[must_use]
    fn first_threshold_crossing(&self, threshold: f32) -> Option<CurveCrossing> {
        first_curve_crossing(self.curve(), threshold)
    }
    /// Per-lane observation rows to visualize (`[lane][obs_dim]`). Empty → the scene falls back to
    /// [`live_obs`](Self::live_obs) or a hint.
    #[must_use]
    fn display_lanes(&self) -> &[Vec<f32>];
    /// The single live observation, if any — a fallback the scene draws when `display_lanes` is empty.
    #[must_use]
    fn live_obs(&self) -> Option<&[f32]>;
    /// The env name the current run trains on (for `scene_from_obs`); `""` before the first run.
    #[must_use]
    fn render_env(&self) -> &str;
}

#[must_use]
fn first_curve_crossing(curve: &Curve, threshold: f32) -> Option<CurveCrossing> {
    curve
        .first_at_or_above(threshold)
        .map(|point_index| CurveCrossing {
            point_index,
            iteration: point_index + 1,
        })
}

#[cfg(test)]
mod tests {
    use super::{
        MAX_ITERATIONS, MAX_NUM_ENVS, MAX_SHOWN_LANES, RecipeCard, RunSpec, first_curve_crossing,
    };
    use crate::Curve;

    #[test]
    fn a_recipe_card_lists_the_overlay_or_family_defaults() {
        let recipe = "[train]\nlearning_rate = 0.001\n\n[dqn]\nreplay_cap = 65536\n";
        assert_eq!(
            RecipeCard::from_recipe(recipe).lines,
            [
                "[train]",
                "learning_rate = 0.001",
                "[dqn]",
                "replay_cap = 65536"
            ],
            "a recipe shows its non-blank lines"
        );
        assert_eq!(
            RecipeCard::from_recipe(""),
            RecipeCard {
                title: "Recipe".into(),
                lines: vec!["Family defaults".into()],
            },
            "a cell without a recipe trains the family defaults"
        );
    }

    #[test]
    fn run_bounds_accept_the_limits_and_name_the_broken_knob() {
        let spec = RunSpec {
            algo: "ppo".into(),
            env: "cartpole".into(),
            seed: 0,
            iterations: MAX_ITERATIONS,
            num_envs: MAX_NUM_ENVS,
            shown_lanes: MAX_SHOWN_LANES,
            measure: false,
        };
        assert_eq!(spec.bounds_error(), None, "every limit itself is accepted");
        let broken = [
            (
                RunSpec {
                    iterations: 0,
                    ..spec.clone()
                },
                "iterations must be greater than zero",
            ),
            (
                RunSpec {
                    iterations: MAX_ITERATIONS + 1,
                    ..spec.clone()
                },
                "iterations must not exceed 1000000",
            ),
            (
                RunSpec {
                    num_envs: 0,
                    ..spec.clone()
                },
                "envs must be greater than zero",
            ),
            (
                RunSpec {
                    num_envs: MAX_NUM_ENVS + 1,
                    ..spec.clone()
                },
                "envs must not exceed 1024",
            ),
            (
                RunSpec {
                    shown_lanes: 0,
                    ..spec.clone()
                },
                "shown lanes must be greater than zero",
            ),
            (
                RunSpec {
                    shown_lanes: MAX_SHOWN_LANES + 1,
                    ..spec
                },
                "shown lanes must not exceed 64",
            ),
        ];
        for (spec, message) in broken {
            assert_eq!(spec.bounds_error().as_deref(), Some(message), "{spec:?}");
        }
    }

    #[test]
    fn default_curve_crossing_reports_the_sample_iteration() {
        assert_eq!(
            first_curve_crossing(&Curve::from(&[0.0, 2.0, 4.0, 9.0][..]), 4.0),
            Some(super::CurveCrossing {
                point_index: 2,
                iteration: 3,
            })
        );
        assert_eq!(
            first_curve_crossing(&Curve::from(&[0.0, 2.0][..]), 3.0),
            None
        );
    }
}
