use super::chrome::{self, NARROW_WIDTH};
use super::status::SOLVED_BADGE;
use super::{PlaygroundApp, chart, controls, provenance, requests};
use crate::{
    AlgoMeta, Autostart, CuratedRun, Curve, EnvMeta, MAX_ITERATIONS, MAX_NUM_ENVS, MAX_SHOWN_LANES,
    PlaygroundBackend, PolicyMode, PretrainedPolicy, RecipeCard, RunOptions, RunSpec, kit, style,
};
use eframe::egui::{Color32, FontId, Pos2, Rect, Shape, Vec2};
use requests::PolicyRequest;
use std::cell::{Cell, RefCell};
use std::fs;
use std::num::NonZeroUsize;
use std::path::Path;
use std::rc::Rc;

/// Whether each character of `text` is missing from every bundled face of the body family.
/// egui 0.37 draws such a character as the primary face's `.notdef` box natively and through
/// the browser's own fonts on the web (eframe's canvas glyph rasterizer), so it looks different
/// in every browser. `has_glyph` consults only the installed faces, never that rasterizer.
#[must_use]
fn missing_from_bundled_fonts(text: &str) -> Vec<bool> {
    let ctx = egui::Context::default();
    // No renderer takes the font atlas upload; egui 0.37 asserts that every delta is handled.
    ctx.run_ui(egui::RawInput::default(), |_| {})
        .textures_delta
        .clear();
    let body = FontId::new(16.0, egui::FontFamily::Proportional);
    ctx.fonts_mut(|fonts| text.chars().map(|c| !fonts.has_glyph(&body, c)).collect())
}

#[test]
fn solved_badge_renders_with_the_bundled_fonts() {
    assert!(
        missing_from_bundled_fonts("✓")
            .iter()
            .all(|&missing| missing)
    );
    assert!(
        missing_from_bundled_fonts(SOLVED_BADGE)
            .iter()
            .all(|&missing| !missing)
    );
}

/// Page text in these crates is drawn by egui, so a glyph missing from its bundled fonts
/// showed as a box in every browser (a Watch capture showed `Actor: 4 ◻ 8 ◻ 2`)
/// and since egui 0.37 falls back to each browser's own fonts.
#[test]
fn page_text_avoids_glyphs_missing_from_the_bundled_fonts() {
    const MISSING: [char; 2] = ['→', '⇒'];
    for glyph in MISSING {
        assert_eq!(
            missing_from_bundled_fonts(&glyph.to_string()),
            [true],
            "{glyph}"
        );
    }
    for used in ["·", "×", "…", "—", "⚠", "✔", "›"] {
        assert_eq!(missing_from_bundled_fonts(used), [false], "{used}");
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    for krate in ["oniro_web_ui", "oniro_web", "oniro_web_gpu"] {
        let mut files = vec![root.join(krate).join("src")];
        while let Some(path) = files.pop() {
            if path.is_dir() {
                files.extend(
                    fs::read_dir(&path)
                        .expect("read_dir succeeds")
                        .map(|e| e.expect("e is present").path()),
                );
                continue;
            }
            if path.extension().is_none_or(|ext| ext != "rs") {
                continue;
            }
            let text = fs::read_to_string(&path).expect("read_to_string succeeds");
            for (number, line) in text.lines().enumerate() {
                let code = line.trim_start();
                if code.starts_with("//") || code.contains("const MISSING") {
                    continue;
                }
                assert!(
                    !line.contains(MISSING),
                    "{}:{}: page text uses a glyph the bundled fonts lack",
                    path.display(),
                    number + 1
                );
            }
        }
    }
}

/// Keep each empty-chart state distinct and its recovery readable on a phone.
#[test]
fn empty_curve_prompt_distinguishes_a_finished_run_without_episodes() {
    let idle = chart::empty_curve_prompt(false, false, false);
    let training = chart::empty_curve_prompt(false, true, false);
    let finished = chart::empty_curve_prompt(false, true, true);
    let watching = chart::empty_curve_prompt(true, true, false);
    assert_eq!(idle, "No returns yet");
    assert!(training.contains("first episode"), "{training}");
    assert!(watching.contains("policy"), "{watching}");
    assert!(finished.contains("No episode finished"), "{finished}");
    assert!(
        finished.contains("Increase iterations") && finished.contains("Restart"),
        "{finished}"
    );
    let prompts = [idle, training, finished, watching];
    for (index, prompt) in prompts.iter().enumerate() {
        assert!(!prompts[..index].contains(prompt), "{prompt}");
        for line in prompt.lines() {
            assert!(line.len() <= 48, "prompt line too wide for a phone: {line}");
            assert!(
                missing_from_bundled_fonts(line)
                    .iter()
                    .all(|&missing| !missing),
                "{line}"
            );
        }
    }
    // The button that starts the next run is labelled Restart once a run has finished.
    assert!(!finished.contains("Train"));
}

#[test]
fn chart_paints_the_goal_and_scales_recorded_returns() {
    let paint = |curve: &'static [f32]| {
        let ctx = egui::Context::default();
        let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(300.0, 100.0));
        let backend = CpuLikeBackend {
            curve: Curve::from(curve),
            ..Default::default()
        };
        let mut output = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(rect),
                ..Default::default()
            },
            |ui| {
                chart::draw_plot(ui, rect, &backend);
            },
        );
        output.textures_delta.clear();
        output
    };
    let idle = paint(&[]);
    let labels = painted_texts(&idle);
    for expected in ["No returns yet", "goal -110"] {
        assert!(
            labels.iter().any(|(text, _)| text == expected),
            "{labels:?}"
        );
    }
    let mut dashes: Vec<_> = idle
        .shapes
        .iter()
        .filter_map(|shape| match &shape.shape {
            Shape::LineSegment { points, .. } => Some(*points),
            _ => None,
        })
        .collect();
    dashes.sort_by(|a, b| a[0].x.total_cmp(&b[0].x));
    assert_eq!(dashes.len(), 24);
    assert_eq!(dashes[0], [Pos2::new(8.0, 50.0), Pos2::new(15.0, 50.0)]);
    assert_eq!(dashes[1][0], Pos2::new(20.0, 50.0));
    assert_eq!(dashes[23], [Pos2::new(284.0, 50.0), Pos2::new(291.0, 50.0)]);

    let plot = paint(&[-120.0, -110.0, -100.0]);
    let points = plot
        .shapes
        .iter()
        .find_map(|shape| match &shape.shape {
            Shape::Path(path) if (path.stroke.width - 2.0).abs() < f32::EPSILON => {
                Some(&path.points)
            }
            _ => None,
        })
        .expect("recorded returns are connected");
    assert_eq!(
        points,
        &[
            Pos2::new(8.0, 92.0),
            Pos2::new(150.0, 50.0),
            Pos2::new(292.0, 8.0)
        ]
    );
}

#[test]
fn chart_draws_long_curves_per_pixel_column() {
    let ctx = egui::Context::default();
    let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(300.0, 100.0));
    let values: Vec<f32> = (0..10_000_u16)
        .map(|index| f32::from(index % 100) - 150.0)
        .collect();
    let backend = CpuLikeBackend {
        curve: Curve::from(values.as_slice()),
        ..Default::default()
    };
    let mut output = ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(rect),
            ..Default::default()
        },
        |ui| {
            chart::draw_plot(ui, rect, &backend);
        },
    );
    output.textures_delta.clear();
    let points = output
        .shapes
        .iter()
        .find_map(|shape| match &shape.shape {
            Shape::Path(path) if (path.stroke.width - 2.0).abs() < f32::EPSILON => {
                Some(&path.points)
            }
            _ => None,
        })
        .expect("the curve is drawn as one line");
    // The plot is 284 pixels wide inside its 8-pixel inset: two points per column at most.
    assert!(
        points.len() > 284 && points.len() <= 2 * 284,
        "{} points for 284 columns",
        points.len()
    );
    assert!(
        points.windows(2).all(|pair| pair[0].x <= pair[1].x),
        "columns run left to right"
    );
    assert!(
        points.iter().all(|point| (8.0..=92.0).contains(&point.y)),
        "every point stays inside the plot: {points:?}"
    );
    let labels = painted_texts(&output);
    for expected in ["max -51", "min -150"] {
        assert!(
            labels.iter().any(|(text, _)| text == expected),
            "the labels report the whole curve's range: {labels:?}"
        );
    }
}

/// Whether `apply_autostart` accepted the request.
fn accepts(app: &mut PlaygroundApp, autostart: Autostart, options: RunOptions) -> bool {
    app.apply_autostart(autostart, options).is_some()
}

struct RecordingBackend {
    available: Rc<Cell<bool>>,
    calls: Rc<RefCell<Vec<&'static str>>>,
}

/// An empty curve for backends that never record one.
fn no_curve() -> &'static Curve {
    thread_local! {
        static EMPTY: &'static Curve = Box::leak(Box::new(Curve::new()));
    }
    EMPTY.with(|curve| *curve)
}

impl PlaygroundBackend for RecordingBackend {
    fn tier(&self) -> &'static str {
        "test tier"
    }
    fn tier_available(&self) -> bool {
        self.available.get()
    }
    fn intro(&self) -> &'static str {
        "test backend"
    }
    fn recipe_card(&self, _algo: &str, _env: &str) -> RecipeCard {
        RecipeCard::from_recipe("")
    }
    fn try_these(&self) -> Vec<CuratedRun> {
        Vec::new()
    }
    fn navigate_to(&self, _url: &str) {}
    fn algos(&self) -> Vec<AlgoMeta> {
        vec![AlgoMeta {
            name: "reinforce".into(),
            label: "reinforce".into(),
        }]
    }
    fn envs_for(&self, _algo: &str) -> Vec<EnvMeta> {
        vec![EnvMeta {
            name: "cartpole".into(),
            label: "cartpole".into(),
        }]
    }
    fn default_iterations(&self, _algo: &str) -> usize {
        1
    }
    fn default_num_envs(&self, _algo: &str) -> usize {
        1
    }
    fn max_iterations(&self) -> usize {
        MAX_ITERATIONS
    }
    fn max_num_envs(&self, _algo: &str) -> usize {
        MAX_NUM_ENVS
    }
    fn solved_threshold(&self, _env: &str) -> Option<f32> {
        None
    }
    fn supports_realtime_display(&self) -> bool {
        false
    }
    fn can_pause(&self) -> bool {
        false
    }
    fn start_with_options(&mut self, _spec: &RunSpec, _options: RunOptions) {
        self.calls.borrow_mut().push("start");
    }
    fn tick(&mut self, _ctx: &egui::Context, _rtf: f32, _shown_lanes: usize) {
        self.calls.borrow_mut().push("tick");
    }
    fn set_paused(&mut self, _paused: bool) {
        self.calls.borrow_mut().push("pause");
    }
    fn stop(&mut self) {
        self.calls.borrow_mut().push("stop");
    }
    fn reset(&mut self) {
        self.calls.borrow_mut().push("reset");
    }
    fn is_running(&self) -> bool {
        false
    }
    fn is_paused(&self) -> bool {
        false
    }
    fn is_done(&self) -> bool {
        false
    }
    fn error(&self) -> Option<&str> {
        None
    }
    fn updates(&self) -> usize {
        0
    }
    fn target(&self) -> usize {
        1
    }
    fn curve(&self) -> &Curve {
        no_curve()
    }
    fn display_lanes(&self) -> &[Vec<f32>] {
        &[]
    }
    fn live_obs(&self) -> Option<&[f32]> {
        None
    }
    fn render_env(&self) -> &'static str {
        ""
    }
}

fn render_once(app: &mut PlaygroundApp, ctx: &egui::Context) -> egui::FullOutput {
    render_at(app, ctx, Vec2::new(1024.0, 768.0))
}

/// One `App::ui` call on a `size` screen, returning what egui painted.
fn render_at(app: &mut PlaygroundApp, ctx: &egui::Context, size: Vec2) -> egui::FullOutput {
    render_with_events(app, ctx, size, Vec::new())
}

fn render_with_events(
    app: &mut PlaygroundApp,
    ctx: &egui::Context,
    size: Vec2,
    events: Vec<egui::Event>,
) -> egui::FullOutput {
    use eframe::App;
    ctx.options_mut(|options| options.max_passes = NonZeroUsize::MIN);
    let mut frame = eframe::Frame::_new_kittest();
    let mut invocations = 0;
    let mut output = ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
            events,
            ..Default::default()
        },
        |ui| {
            invocations += 1;
            app.ui(ui, &mut frame);
        },
    );
    assert_eq!(invocations, 1, "the oracle covers exactly one App::ui call");
    // The oracle reads shapes only; no renderer applies the texture deltas, which egui 0.37
    // asserts are handled before they drop.
    output.textures_delta.clear();
    output
}

/// The CPU page's controls and texts: the real-time slider, the lane count, pause, curated
/// runs, pretrained policies, the WebGPU probe's adapter name and a long recipe line.
/// `preparing` holds the run a Train click queued, for the "preparing…" status.
#[derive(Default)]
struct CpuLikeBackend {
    preparing: Option<RunSpec>,
    curve: Curve,
    watched_returns: Option<&'static [f32]>,
    running: bool,
    paused: bool,
    done: bool,
    updates: usize,
    warmup: Option<&'static str>,
}

impl PlaygroundBackend for CpuLikeBackend {
    fn tier(&self) -> &'static str {
        "CPU · WebGPU available"
    }
    fn device_label(&self) -> Option<String> {
        Some(
            "ANGLE (NVIDIA, NVIDIA GeForce RTX 4070 (0x00002786) Direct3D11 vs_5_0 ps_5_0, D3D11)"
                .into(),
        )
    }
    fn intro(&self) -> &'static str {
        "Train an agent on your CPU."
    }
    fn recipe_card(&self, _algo: &str, _env: &str) -> RecipeCard {
        RecipeCard::from_recipe("[ppo]\nlearning_rate = 0.001\n")
    }
    fn try_these(&self) -> Vec<CuratedRun> {
        ["PPO · CartPole", "PPO · Acrobot", "SAC · Pendulum"]
            .into_iter()
            .map(|label| CuratedRun {
                label: label.into(),
                algo: "ppo".into(),
                env: "cartpole".into(),
                seed: 0,
                iterations: 300,
            })
            .collect()
    }
    fn pretrained_policies(&self) -> Vec<PretrainedPolicy> {
        ["REINFORCE · CartPole", "PPO · Acrobot", "SAC · Pendulum"]
            .into_iter()
            .map(|label| PretrainedPolicy {
                label: label.into(),
                algo: "ppo".into(),
                env: "cartpole".into(),
                manifest_url: "/policies/cartpole.policy.json".into(),
            })
            .collect()
    }
    fn supports_policy_loading(&self) -> bool {
        true
    }
    fn navigate_to(&self, _url: &str) {}
    fn algos(&self) -> Vec<AlgoMeta> {
        ["reinforce", "ppo", "sac", "dreamer"]
            .into_iter()
            .map(|name| AlgoMeta {
                name: name.into(),
                label: name.into(),
            })
            .collect()
    }
    fn envs_for(&self, _algo: &str) -> Vec<EnvMeta> {
        vec![EnvMeta {
            name: "mountaincar".into(),
            label: "mountaincar".into(),
        }]
    }
    fn default_iterations(&self, _algo: &str) -> usize {
        300
    }
    fn default_num_envs(&self, _algo: &str) -> usize {
        64
    }
    fn max_iterations(&self) -> usize {
        MAX_ITERATIONS
    }
    fn max_num_envs(&self, _algo: &str) -> usize {
        MAX_NUM_ENVS
    }
    fn solved_threshold(&self, _env: &str) -> Option<f32> {
        Some(-110.0)
    }
    fn supports_realtime_display(&self) -> bool {
        true
    }
    fn can_pause(&self) -> bool {
        true
    }
    fn start_with_options(&mut self, _spec: &RunSpec, _options: RunOptions) {}
    fn tick(&mut self, _ctx: &egui::Context, _rtf: f32, _shown_lanes: usize) {}
    fn set_paused(&mut self, _paused: bool) {}
    fn stop(&mut self) {}
    fn reset(&mut self) {}
    fn is_running(&self) -> bool {
        self.running
    }
    fn is_paused(&self) -> bool {
        self.paused
    }
    fn is_done(&self) -> bool {
        self.done
    }
    fn error(&self) -> Option<&str> {
        None
    }
    fn updates(&self) -> usize {
        self.updates
    }
    fn target(&self) -> usize {
        300
    }
    fn curve(&self) -> &Curve {
        &self.curve
    }
    fn display_lanes(&self) -> &[Vec<f32>] {
        &[]
    }
    fn live_obs(&self) -> Option<&[f32]> {
        None
    }
    fn render_env(&self) -> &'static str {
        "mountaincar"
    }
    fn warmup_hint(&self) -> Option<&'static str> {
        self.warmup
    }
    fn is_watching(&self) -> bool {
        self.watched_returns.is_some()
    }
    fn watch_episode_returns(&self) -> &[f32] {
        self.watched_returns.unwrap_or_default()
    }
    fn loaded_policy_provenance(&self) -> Option<RecipeCard> {
        self.watched_returns.map(|_| RecipeCard {
            title: "Loaded policy".into(),
            lines: vec!["Evaluation report abc123".into()],
        })
    }
    fn pending_spec(&self) -> Option<RunSpec> {
        self.preparing.clone()
    }
}

/// The left and right edges of everything painted, clipped or not: content past the screen's
/// edges is content a phone visitor cannot reach.
#[must_use]
fn painted_x_range(output: &egui::FullOutput) -> (f32, f32) {
    output
        .shapes
        .iter()
        .map(|clipped| clipped.shape.visual_bounding_rect())
        .filter(Rect::is_positive)
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(left, right), rect| {
            (left.min(rect.min.x), right.max(rect.max.x))
        })
}

/// Every text egui painted, with its color (a widget's own text color stands in for the
/// placeholder of text that sets none).
#[must_use]
fn painted_texts(output: &egui::FullOutput) -> Vec<(String, Color32)> {
    output
        .shapes
        .iter()
        .filter_map(|clipped| match &clipped.shape {
            Shape::Text(text) => {
                let color = text
                    .galley
                    .job
                    .sections
                    .first()
                    .map_or(Color32::PLACEHOLDER, |section| section.format.color);
                let color = if color == Color32::PLACEHOLDER {
                    text.fallback_color
                } else {
                    color
                };
                Some((text.galley.text().to_owned(), color))
            }
            _ => None,
        })
        .collect()
}

fn painted_labels(app: &mut PlaygroundApp, ctx: &egui::Context) -> Vec<String> {
    painted_texts(&render_at(app, ctx, Vec2::new(1280.0, 800.0)))
        .into_iter()
        .map(|(text, _)| text)
        .collect()
}

fn assert_painted_labels(labels: &[String], present: &[&str], absent: &[&str]) {
    for label in present {
        assert!(
            labels.iter().any(|text| text.as_str() == *label),
            "missing {label:?}: {labels:?}"
        );
    }
    for label in absent {
        assert!(
            labels.iter().all(|text| text.as_str() != *label),
            "unexpected {label:?}: {labels:?}"
        );
    }
}

#[test]
fn run_details_reveal_the_recipe_and_loaded_policy_on_click() {
    let ctx = egui::Context::default();
    let backend = CpuLikeBackend {
        watched_returns: Some(&[]),
        ..Default::default()
    };
    let mut app = PlaygroundApp::new(&ctx, Box::new(backend));
    ctx.all_styles_mut(|style| style.animation_time = 0.0);
    let size = Vec2::new(1280.0, 800.0);
    let details = ["Recipe", "Loaded policy", "Evaluation report abc123"];
    assert_painted_labels(
        &painted_labels(&mut app, &ctx),
        &["Run details", "Train a preset", "Watch pretrained"],
        &details,
    );
    let pos = render_at(&mut app, &ctx, size)
        .shapes
        .into_iter()
        .find(|s| matches!(&s.shape, Shape::Text(t) if t.galley.text() == "Run details"))
        .expect("run details control")
        .shape
        .visual_bounding_rect()
        .center();
    for pressed in [true, false] {
        let button = egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        render_with_events(
            &mut app,
            &ctx,
            size,
            vec![egui::Event::PointerMoved(pos), button],
        );
    }
    assert_painted_labels(&painted_labels(&mut app, &ctx), &details, &[]);
}

#[test]
fn finished_run_prompt_fits_below_the_controls() {
    let ctx = egui::Context::default();
    let mut app = PlaygroundApp::new(
        &ctx,
        Box::new(CpuLikeBackend {
            done: true,
            updates: 1,
            ..Default::default()
        }),
    );
    app.page_chrome = true;
    for size in [Vec2::new(1280.0, 800.0), Vec2::new(390.0, 844.0)] {
        let output = render_at(&mut app, &ctx, size);
        let [notice, recovery] = [
            "No episode finished.",
            "Increase iterations, then select Restart.",
        ]
        .map(|line| {
            output
                .shapes
                .iter()
                .find(|s| matches!(&s.shape, Shape::Text(t) if t.galley.text() == line))
                .expect("finished run message line")
        });
        let message = notice
            .shape
            .visual_bounding_rect()
            .union(recovery.shape.visual_bounding_rect());
        let viewport = notice.clip_rect.intersect(recovery.clip_rect);
        assert!(viewport.contains_rect(message), "{message:?} on {size:?}");
        let chart = output
            .shapes
            .iter()
            .rev()
            .find_map(|s| match &s.shape {
                Shape::Rect(panel)
                    if panel.rect.top() > viewport.top() && panel.rect.contains_rect(message) =>
                {
                    Some(panel.rect)
                }
                _ => None,
            })
            .expect("chart around the finished run message");
        assert!(
            (chart.bottom() - viewport.bottom()).abs() <= 1.0,
            "chart {chart:?} should end at the bottom of {viewport:?} on {size:?}"
        );
    }
}

#[test]
fn watching_shows_the_latest_return_once() {
    for (returns, solved) in [(&[12.0, -110.0][..], true), (&[12.0, -110.1][..], false)] {
        let ctx = egui::Context::default();
        let backend = CpuLikeBackend {
            watched_returns: Some(returns),
            ..Default::default()
        };
        let mut app = PlaygroundApp::new(&ctx, Box::new(backend));
        let frame = render_at(&mut app, &ctx, Vec2::new(1280.0, 800.0));
        let texts = painted_texts(&frame);
        let latest = format!("last return {:.1}", returns[1]);
        assert_eq!(
            texts.iter().filter(|(text, _)| text == &latest).count(),
            1,
            "latest watched return should appear once: {texts:?}"
        );
        assert!(texts.iter().any(|(text, _)| text == "Watching policy"));
        assert!(texts.iter().any(|(text, _)| text == "recent episodes: 2"));
        assert_eq!(
            texts.iter().any(|(text, _)| text == SOLVED_BADGE),
            solved,
            "threshold badge mismatch: {texts:?}"
        );
    }
}

#[test]
fn run_status_tracks_warmup_progress_pause_and_completion() {
    const WARMUP: &str = "Compiling kernels";
    let running = |updates| CpuLikeBackend {
        running: true,
        updates,
        warmup: Some(WARMUP),
        ..Default::default()
    };
    let paused = CpuLikeBackend {
        paused: true,
        updates: 1,
        ..Default::default()
    };
    let complete = CpuLikeBackend {
        done: true,
        updates: 300,
        ..Default::default()
    };
    let cases: [(CpuLikeBackend, &[&str], &[&str]); 4] = [
        (running(0), &[WARMUP], &["update 0 / 300", "Ready"]),
        (running(1), &["update 1 / 300"], &[WARMUP, "Ready"]),
        (paused, &["Resume", "update 1 / 300"], &["Ready", "done"]),
        (
            complete,
            &["update 300 / 300", "done", "Restart"],
            &["Ready"],
        ),
    ];
    for (backend, visible, hidden) in cases {
        let ctx = egui::Context::default();
        let mut app = PlaygroundApp::new(&ctx, Box::new(backend));
        assert_painted_labels(&painted_labels(&mut app, &ctx), visible, hidden);
    }
}

#[test]
fn queued_policy_load_paints_loading_and_cancel() {
    let ctx = egui::Context::default();
    let mut app = PlaygroundApp::new(&ctx, Box::new(CpuLikeBackend::default()));
    let spec = app.controls.spec(&*app.backend);
    app.requests.queue_policy(PolicyRequest {
        url: "/policies/ppo.policy.json".into(),
        mode: PolicyMode::Watch,
        spec,
        options: RunOptions::default(),
    });

    let labels = painted_labels(&mut app, &ctx);
    assert_painted_labels(
        &labels,
        &["loading policy · reinforce × mountaincar…", "Cancel"],
        &["Ready", "Watching policy", "update 0 / 300"],
    );
}

#[test]
fn phones_are_narrow_and_desktops_are_not() {
    assert!(chrome::is_narrow(390.0 - 32.0));
    assert!(chrome::is_narrow(NARROW_WIDTH - 1.0));
    assert!(!chrome::is_narrow(NARROW_WIDTH));
    assert!(!chrome::is_narrow(1280.0 - 32.0));
}

/// The kit's colors rule: the primary button (Train) fills with the accent and puts the
/// on-accent color on it, in both schemes.
#[test]
fn train_is_the_kits_primary_button_in_both_schemes() {
    let ctx = egui::Context::default();
    let mut app = PlaygroundApp::new(&ctx, Box::new(CpuLikeBackend::default()));
    for (theme, tokens) in [
        (egui::Theme::Light, &style::LIGHT),
        (egui::Theme::Dark, &style::DARK),
    ] {
        ctx.set_theme(theme);
        let output = render_at(&mut app, &ctx, Vec2::new(1280.0, 800.0));
        let texts = painted_texts(&output);
        assert!(
            texts.contains(&("Train".to_owned(), tokens.on_accent)),
            "{theme:?}: {texts:?}"
        );
        let filled = output.shapes.iter().any(
            |clipped| matches!(&clipped.shape, Shape::Rect(rect) if rect.fill == tokens.accent),
        );
        assert!(filled, "{theme:?}: no accent-filled button");
        // Secondary buttons keep the control fill.
        assert!(
            texts.contains(&("PPO · CartPole".to_owned(), tokens.text)),
            "{theme:?}: {texts:?}"
        );
    }
}

/// The kit's way back: a full page has the footer link to the demo index; an embedded demo
/// (or one without the kit) leaves it to its host.
#[test]
fn the_footer_links_the_demo_index_only_on_a_full_page() {
    for page_chrome in [false, true] {
        let ctx = egui::Context::default();
        let mut app = PlaygroundApp::new(&ctx, Box::new(CpuLikeBackend::default()));
        app.page_chrome = page_chrome;
        for size in [Vec2::new(1280.0, 800.0), Vec2::new(390.0, 844.0)] {
            let output = render_at(&mut app, &ctx, size);
            // Painted inside the window, below the scrolling page.
            let footer: Vec<Rect> = output
                .shapes
                .iter()
                .filter_map(|clipped| match &clipped.shape {
                    Shape::Text(text) if text.galley.text() == kit::DEMOS_LABEL => {
                        Some(clipped.shape.visual_bounding_rect())
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(footer.len(), usize::from(page_chrome), "{size:?}");
            for rect in footer {
                assert!(rect.bottom() <= size.y - 12.0, "{rect:?} on {size:?}");
            }
        }
    }
}

/// The kit's small-screen rule: the CPU page works from 390 px wide without horizontal
/// scrolling, as a full page (header link, toggle and footer) and in every status the
/// controls can reach without a run; and it still fits a desktop window.
#[test]
fn a_390_px_screen_fits_the_whole_page() {
    let preparing = RunSpec {
        algo: "reinforce".into(),
        env: "mountaincar".into(),
        seed: 42,
        iterations: 300,
        num_envs: 64,
        shown_lanes: 4,
        measure: false,
    };
    let notice = "autostart rejected: environment mountaincarcontinuous is not on this page";
    let sizes = [Vec2::new(390.0, 844.0), Vec2::new(1280.0, 800.0)];
    let cases = sizes.into_iter().flat_map(|size| {
        [
            (size, (None, None)),
            (size, (Some(preparing.clone()), Some(notice))),
        ]
    });
    for (size, (preparing, notice)) in cases {
        let ctx = egui::Context::default();
        let mut app = PlaygroundApp::new(
            &ctx,
            Box::new(CpuLikeBackend {
                preparing,
                ..Default::default()
            }),
        );
        app.page_chrome = true;
        app.requests.notice = notice.map(str::to_owned);
        // A few passes, so layouts that settle on the previous frame's sizes have settled.
        for _ in 0..3 {
            let (left, right) = painted_x_range(&render_at(&mut app, &ctx, size));
            assert!(
                left >= 0.0 && right <= size.x,
                "painted x = {left}..{right} on a {} px screen",
                size.x
            );
        }
    }
}

#[test]
fn unavailable_host_frame_pumps_cleanup_without_starting_pending_work() {
    let ctx = egui::Context::default();
    let available = Rc::new(Cell::new(false));
    let calls = Rc::new(RefCell::new(Vec::new()));
    let mut app = PlaygroundApp::new(
        &ctx,
        Box::new(RecordingBackend {
            available: available.clone(),
            calls: calls.clone(),
        }),
    );
    let spec = app.controls.spec(&*app.backend);
    app.requests.queue_start(spec, RunOptions::default());
    render_once(&mut app, &ctx);
    assert_eq!(*calls.borrow(), ["tick"]);
    assert!(app.requests.start.is_some());

    available.set(true);
    render_once(&mut app, &ctx);
    assert_eq!(*calls.borrow(), ["tick", "start", "tick"]);
    assert!(app.requests.start.is_none());
}

/// An autostart, like a click, only queues its run: the first frame paints "preparing…" without
/// building, and the next frame builds before the pump.
#[test]
fn available_host_autostart_builds_on_the_next_frame_and_device_loss_keeps_pumping() {
    let ctx = egui::Context::default();
    let available = Rc::new(Cell::new(true));
    let calls = Rc::new(RefCell::new(Vec::new()));
    let mut app = PlaygroundApp::new(
        &ctx,
        Box::new(RecordingBackend {
            available: available.clone(),
            calls: calls.clone(),
        }),
    );
    app.set_browser_request(crate::parse_browser_request("?go=1"));
    let output = render_once(&mut app, &ctx);
    assert_eq!(*calls.borrow(), ["tick"]);
    assert!(app.requests.autostart.is_none());
    assert!(app.requests.start.is_some());
    assert!(
        painted_texts(&output)
            .iter()
            .any(|(text, _)| text.starts_with("preparing reinforce × cartpole")),
        "the queuing frame paints the pending run"
    );
    render_once(&mut app, &ctx);
    assert_eq!(*calls.borrow(), ["tick", "start", "tick"]);
    assert!(app.requests.start.is_none());

    available.set(false);
    render_once(&mut app, &ctx);
    assert_eq!(*calls.borrow(), ["tick", "start", "tick", "tick"]);
    render_once(&mut app, &ctx);
    assert_eq!(*calls.borrow(), ["tick", "start", "tick", "tick", "tick"]);
}

/// A Train click queues the run in the frame that handles it; that frame returns without building,
/// and the next one builds before the pump.
#[test]
fn a_train_click_builds_on_a_later_frame() {
    let ctx = egui::Context::default();
    let calls = Rc::new(RefCell::new(Vec::new()));
    let mut app = PlaygroundApp::new(
        &ctx,
        Box::new(RecordingBackend {
            available: Rc::new(Cell::new(true)),
            calls: calls.clone(),
        }),
    );
    render_once(&mut app, &ctx);
    // Queued from inside a frame, as the button does.
    ctx.run_ui(egui::RawInput::default(), |ui| {
        app.request_start(ui.ctx(), RunOptions::default());
        app.requests.stamp(ui.ctx().cumulative_frame_nr());
    })
    .textures_delta
    .clear();
    assert_eq!(*calls.borrow(), ["tick"]);
    render_once(&mut app, &ctx);
    assert_eq!(*calls.borrow(), ["tick", "start", "tick"]);
}

#[test]
fn review_autostart_rejects_values_above_cpu_backend_caps() {
    let ctx = egui::Context::default();
    let available = Rc::new(Cell::new(true));
    let calls = Rc::new(RefCell::new(Vec::new()));
    let mut app = PlaygroundApp::new(&ctx, Box::new(RecordingBackend { available, calls }));

    assert!(!accepts(
        &mut app,
        Autostart {
            iterations: Some(1_000_001),
            ..Default::default()
        },
        RunOptions::default(),
    ));
    assert!(!accepts(
        &mut app,
        Autostart {
            num_envs: Some(1_025),
            ..Default::default()
        },
        RunOptions::default(),
    ));

    let spec = app.controls.spec(&*app.backend);
    assert_eq!(spec.iterations, 1);
    assert_eq!(spec.num_envs, 1);
    assert!(app.requests.notice.is_some());

    assert!(accepts(
        &mut app,
        Autostart {
            iterations: Some(1_000_000),
            num_envs: Some(1_024),
            ..Default::default()
        },
        RunOptions::default(),
    ));
    let spec = app.controls.spec(&*app.backend);
    assert_eq!(spec.iterations, 1_000_000);
    assert_eq!(spec.num_envs, 1_024);
    assert!(app.requests.notice.is_none());

    // The URL's shown-lane count takes the slider's cap, not an unbounded render width.
    assert!(!accepts(
        &mut app,
        Autostart {
            shown_lanes: Some(MAX_SHOWN_LANES + 1),
            ..Default::default()
        },
        RunOptions::default(),
    ));
    assert!(app.requests.notice.is_some());
    assert!(accepts(
        &mut app,
        Autostart {
            shown_lanes: Some(MAX_SHOWN_LANES),
            ..Default::default()
        },
        RunOptions::default(),
    ));
    assert_eq!(app.controls.shown_lanes, MAX_SHOWN_LANES);
}

#[test]
fn smoothness_requests_stay_atomic_and_unsupported_backends_fail_closed() {
    let ctx = egui::Context::default();
    let available = Rc::new(Cell::new(true));
    let calls = Rc::new(RefCell::new(Vec::new()));
    let mut app = PlaygroundApp::new(
        &ctx,
        Box::new(RecordingBackend {
            available,
            calls: calls.clone(),
        }),
    );

    let parsed = crate::parse_browser_request("?smoothness=1&go=1");
    app.set_browser_request(parsed);
    render_once(&mut app, &ctx);
    assert_eq!(*calls.borrow(), ["tick"]);
    assert!(app.requests.start.is_none());
    assert!(
        app.requests
            .notice
            .as_deref()
            .is_some_and(|notice| { notice.contains("smoothness is unavailable") })
    );

    app.request_start(&ctx, RunOptions::default());
    assert_eq!(
        app.requests
            .start
            .as_ref()
            .map(|start| start.request.options),
        Some(RunOptions::default()),
        "manual starts must keep the opt-in disabled"
    );
}

#[test]
fn a_measured_url_run_does_not_arm_later_manual_starts() {
    let ctx = egui::Context::default();
    let mut app = PlaygroundApp::new(
        &ctx,
        Box::new(RecordingBackend {
            available: Rc::new(Cell::new(true)),
            calls: Rc::new(RefCell::new(Vec::new())),
        }),
    );
    let autostart = crate::parse_browser_request("?measure=1&go=1")
        .autostart
        .expect("opt-in query");
    assert!(accepts(&mut app, autostart, RunOptions::default()));
    app.request_start(&ctx, RunOptions::default());
    assert_eq!(
        app.requests
            .start
            .take()
            .map(|start| start.request.request.measure),
        Some(true)
    );

    app.request_start(&ctx, RunOptions::default());
    assert_eq!(
        app.requests
            .start
            .take()
            .map(|start| start.request.request.measure),
        Some(false),
        "a manual restart inherited the URL run's measurement"
    );
}

#[test]
fn rejected_smoothness_query_cannot_arm_a_later_manual_start() {
    let ctx = egui::Context::default();
    let available = Rc::new(Cell::new(true));
    let calls = Rc::new(RefCell::new(Vec::new()));
    let mut app = PlaygroundApp::new(
        &ctx,
        Box::new(RecordingBackend {
            available,
            calls: calls.clone(),
        }),
    );
    app.set_browser_request(crate::parse_browser_request("?smoothness=maybe&go=1"));
    render_once(&mut app, &ctx);
    assert!(app.requests.start.is_none());
    assert!(app.requests.notice.is_some());
    app.request_start(&ctx, RunOptions::default());
    assert_eq!(
        app.requests
            .start
            .as_ref()
            .map(|start| start.request.options),
        Some(RunOptions::default())
    );
}

#[test]
fn policy_query_fails_closed_until_backend_can_load_actor_bytes() {
    let ctx = egui::Context::default();
    let mut app = PlaygroundApp::new(
        &ctx,
        Box::new(RecordingBackend {
            available: Rc::new(Cell::new(true)),
            calls: Rc::new(RefCell::new(Vec::new())),
        }),
    );
    let request =
        crate::parse_browser_request("?policy=%2Fpolicies%2Fppo.policy.json&watch=1&go=1")
            .autostart
            .expect("autostart is present");
    assert!(!accepts(&mut app, request, RunOptions::default()));
    assert!(
        app.requests
            .notice
            .as_deref()
            .expect("as_deref succeeds")
            .contains("policy loading")
    );
    assert!(app.requests.start.is_none());
}

#[test]
fn watch_autostart_without_policy_is_rejected_without_training_fallback() {
    let ctx = egui::Context::default();
    let mut app = PlaygroundApp::new(
        &ctx,
        Box::new(RecordingBackend {
            available: Rc::new(Cell::new(true)),
            calls: Rc::new(RefCell::new(Vec::new())),
        }),
    );
    let request = crate::parse_browser_request("?watch=1&go=1")
        .autostart
        .expect("autostart is present");
    assert!(!accepts(&mut app, request, RunOptions::default()));
    assert!(app.requests.start.is_none());
    assert!(
        app.requests
            .notice
            .as_deref()
            .is_some_and(|notice| { notice.contains("watch mode requires a policy URL") })
    );
}

#[test]
fn pretrained_watch_links_round_trip_through_the_request_parser() {
    let policy = |manifest_url: &str| PretrainedPolicy {
        label: "SAC · Pendulum".into(),
        algo: "sac".into(),
        env: "pendulum".into(),
        manifest_url: manifest_url.into(),
    };
    let url = provenance::watch_url(&policy("/site/oniro/policies/sac-pendulum.policy.json"))
        .expect("watch_url succeeds");
    let request = crate::parse_browser_request(&url)
        .autostart
        .expect("autostart is present");
    assert_eq!(request.error, None);
    assert_eq!(request.algo.as_deref(), Some("sac"));
    assert_eq!(request.env.as_deref(), Some("pendulum"));
    assert_eq!(
        request.policy_url.as_deref(),
        Some("/site/oniro/policies/sac-pendulum.policy.json")
    );
    assert_eq!(request.watch, Some(true));
    for unsafe_url in [
        "policies/relative.policy.json",
        "/a b/policy.json",
        "/a&go=0/policy.json",
        "/a/../policy.json",
        "/a%2e/policy.json",
    ] {
        assert_eq!(
            provenance::watch_url(&policy(unsafe_url)),
            None,
            "{unsafe_url}"
        );
    }
}

#[test]
fn cancelling_a_policy_load_resets_the_backend_and_unlocks_controls() {
    let ctx = egui::Context::default();
    let calls = Rc::new(RefCell::new(Vec::new()));
    let mut app = PlaygroundApp::new(
        &ctx,
        Box::new(RecordingBackend {
            available: Rc::new(Cell::new(true)),
            calls: calls.clone(),
        }),
    );
    let spec = app.controls.spec(&*app.backend);
    app.requests.queue_policy(PolicyRequest {
        url: "/policies/ppo.policy.json".into(),
        mode: PolicyMode::Watch,
        spec,
        options: RunOptions::default(),
    });
    app.requests.notice = Some("stale".into());
    app.cancel_policy_load();
    assert!(app.requests.policy.is_none());
    assert!(app.requests.notice.is_none());
    assert_eq!(calls.borrow().last(), Some(&"reset"));
}

/// A backend with zero iteration and env caps and every control shown, recording what reaches it.
struct HostileCapsBackend {
    ticks: Rc<RefCell<Vec<(f32, usize)>>>,
    starts: Rc<RefCell<Vec<RunSpec>>>,
    curve: Curve,
}

impl PlaygroundBackend for HostileCapsBackend {
    fn tier(&self) -> &'static str {
        "test tier"
    }
    fn intro(&self) -> &'static str {
        "test backend"
    }
    fn recipe_card(&self, _algo: &str, _env: &str) -> RecipeCard {
        RecipeCard {
            title: "Recipe".into(),
            lines: Vec::new(),
        }
    }
    fn try_these(&self) -> Vec<CuratedRun> {
        Vec::new()
    }
    fn navigate_to(&self, _url: &str) {}
    fn algos(&self) -> Vec<AlgoMeta> {
        Vec::new()
    }
    fn envs_for(&self, _algo: &str) -> Vec<EnvMeta> {
        Vec::new()
    }
    fn default_iterations(&self, _algo: &str) -> usize {
        0
    }
    fn default_num_envs(&self, _algo: &str) -> usize {
        usize::MAX
    }
    fn max_iterations(&self) -> usize {
        0
    }
    fn max_num_envs(&self, _algo: &str) -> usize {
        0
    }
    fn solved_threshold(&self, _env: &str) -> Option<f32> {
        Some(f32::NAN)
    }
    fn supports_realtime_display(&self) -> bool {
        true
    }
    fn can_pause(&self) -> bool {
        true
    }
    fn start_with_options(&mut self, spec: &RunSpec, _options: RunOptions) {
        self.starts.borrow_mut().push(spec.clone());
    }
    fn tick(&mut self, _ctx: &egui::Context, rtf: f32, shown_lanes: usize) {
        self.ticks.borrow_mut().push((rtf, shown_lanes));
    }
    fn set_paused(&mut self, _paused: bool) {}
    fn stop(&mut self) {}
    fn reset(&mut self) {}
    fn is_running(&self) -> bool {
        true
    }
    fn is_paused(&self) -> bool {
        false
    }
    fn is_done(&self) -> bool {
        false
    }
    fn error(&self) -> Option<&str> {
        None
    }
    fn updates(&self) -> usize {
        usize::MAX
    }
    fn target(&self) -> usize {
        0
    }
    fn curve(&self) -> &Curve {
        &self.curve
    }
    fn display_lanes(&self) -> &[Vec<f32>] {
        &[]
    }
    fn live_obs(&self) -> Option<&[f32]> {
        Some(&[f32::NAN, f32::INFINITY])
    }
    fn render_env(&self) -> &'static str {
        "not-an-env"
    }
}

/// Out-of-range control values (as a typed or dragged value, or a backend's own defaults,
/// could leave them) are clamped to the ranges the widgets show before they reach the backend, and
/// a backend with an empty roster and zero caps renders without panicking.
#[test]
fn hostile_control_values_are_clamped_before_they_reach_the_backend() {
    let ctx = egui::Context::default();
    let ticks = Rc::new(RefCell::new(Vec::new()));
    let starts = Rc::new(RefCell::new(Vec::new()));
    let mut app = PlaygroundApp::new(
        &ctx,
        Box::new(HostileCapsBackend {
            ticks: ticks.clone(),
            starts: starts.clone(),
            curve: Curve::from(&[f32::MAX, f32::MIN, 0.0][..]),
        }),
    );
    for (rtf, lanes) in [
        (f32::NAN, 0),
        (f32::INFINITY, usize::MAX),
        (f32::NEG_INFINITY, MAX_SHOWN_LANES + 1),
        (-1.0, 1),
        (1e9, 64),
    ] {
        app.controls.rtf = rtf;
        app.controls.shown_lanes = lanes;
        app.controls.iterations = 0;
        app.controls.num_envs = usize::MAX;
        app.controls.algo_idx = usize::MAX;
        app.controls.env_idx = usize::MAX;
        for size in [Vec2::new(390.0, 844.0), Vec2::new(1280.0, 800.0)] {
            render_at(&mut app, &ctx, size);
        }
        let &(seen_rtf, seen_lanes) = ticks.borrow().last().expect("a frame ticks the backend");
        assert!(
            seen_rtf.is_finite() && controls::RTF_RANGE.contains(&seen_rtf),
            "{rtf} reached the backend as {seen_rtf}"
        );
        assert!((1..=MAX_SHOWN_LANES).contains(&seen_lanes), "{lanes}");
        assert_eq!(app.controls.iterations, 1);
        assert_eq!(app.controls.num_envs, 1);
    }
    assert!(starts.borrow().is_empty());
    app.controls.iterations = usize::MAX;
    app.request_start(&ctx, RunOptions::default());
    render_once(&mut app, &ctx);
    render_once(&mut app, &ctx);
    let started = starts.borrow();
    let spec = started.last().expect("the queued run starts");
    assert_eq!((spec.iterations, spec.num_envs), (1, 1));
    assert!((1..=MAX_SHOWN_LANES).contains(&spec.shown_lanes));
}

/// Every hostile page URL ends as a visible rejection notice or an exact queued run on the
/// app, never a panic or a silent fallback.
#[test]
fn hostile_page_urls_end_as_a_notice_or_an_exact_run() {
    for query in [
        "?%",
        "?go=%FF",
        "?algo=%E2%82&go=1",
        "?iters=18446744073709551616&go=1",
        "?iters=0&go=1",
        "?envs=1025&go=1",
        "?lanes=65&go=1",
        "?measure=yes&go=1",
        "?measure=1&measure=1&go=1",
        "?measure=1",
        "?algo=nope&go=1",
        "?env=nope&go=1",
        "?policy=//evil/p.json&go=1",
        "?watch=1&go=1",
        "?smoothness=1&go=1",
        "?&&&=&go=1",
    ] {
        let ctx = egui::Context::default();
        let calls = Rc::new(RefCell::new(Vec::new()));
        let mut app = PlaygroundApp::new(
            &ctx,
            Box::new(RecordingBackend {
                available: Rc::new(Cell::new(true)),
                calls: calls.clone(),
            }),
        );
        app.set_browser_request(crate::parse_browser_request(query));
        let output = render_once(&mut app, &ctx);
        render_once(&mut app, &ctx);
        let notice = app.requests.notice.clone();
        assert!(notice.is_some(), "{query}: no notice");
        assert!(!calls.borrow().contains(&"start"), "{query}: started a run");
        let notice = notice.unwrap_or_default();
        assert!(
            painted_texts(&output)
                .iter()
                .any(|(text, _)| *text == notice),
            "{query}: the notice {notice:?} is not on the page"
        );
    }
}

/// `?measure=1` arms measurement for exactly the URL's run, which reaches the backend.
#[test]
fn a_measure_query_reaches_the_backend_once() {
    let ctx = egui::Context::default();
    let calls = Rc::new(RefCell::new(Vec::new()));
    let mut app = PlaygroundApp::new(
        &ctx,
        Box::new(RecordingBackend {
            available: Rc::new(Cell::new(true)),
            calls: calls.clone(),
        }),
    );
    app.set_browser_request(crate::parse_browser_request("?measure=1&go=1"));
    render_once(&mut app, &ctx);
    assert_eq!(
        app.requests
            .start
            .as_ref()
            .map(|start| start.request.request.measure),
        Some(true)
    );
    assert!(!app.controls.measure, "the queued run consumed the opt-in");
    render_once(&mut app, &ctx);
    assert_eq!(*calls.borrow(), ["tick", "start", "tick"]);
    assert!(app.requests.notice.is_none());
}
