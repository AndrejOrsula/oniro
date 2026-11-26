//! Playground header, footer and device setup screen.

use super::PlaygroundApp;
use crate::{kit, style};
use eframe::egui::{self, Color32, Sense, Stroke, StrokeKind, Vec2};
use std::f32::consts;

/// Header width in points below which the tier badge and portfolio link wrap.
pub(super) const NARROW_WIDTH: f32 = 640.0;
/// Footer height in points below the scrolling page.
pub(super) const FOOTER_HEIGHT: f32 = 36.0;

#[must_use]
pub(super) fn is_narrow(width: f32) -> bool {
    width < NARROW_WIDTH
}

/// The kit saves the theme and updates egui through `demo-theme`.
fn theme_toggle(ui: &mut egui::Ui) -> egui::Response {
    let theme = ui.ctx().theme();
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(28.0), Sense::click());
    let tokens = style::tokens(ui.visuals());
    let color = if response.hovered() {
        tokens.muted
    } else {
        tokens.text
    };
    let painter = ui.painter();
    let center = rect.center();
    match theme {
        // Overlap two discs to draw the crescent.
        egui::Theme::Light => {
            painter.circle_filled(center, 7.0, color);
            painter.circle_filled(center + Vec2::new(3.5, -3.0), 6.0, tokens.bg);
        }
        egui::Theme::Dark => {
            painter.circle_filled(center, 3.5, color);
            for ray in 0..8_u8 {
                let direction = Vec2::angled(f32::from(ray) * consts::FRAC_PI_4);
                painter.line_segment(
                    [center + direction * 5.5, center + direction * 7.5],
                    Stroke::new(1.5, color),
                );
            }
        }
    }
    if response.has_focus() {
        ui.painter().rect_stroke(
            rect,
            6.0,
            Stroke::new(2.0, tokens.accent),
            StrokeKind::Outside,
        );
    }
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, "Toggle theme"));
    let response = response
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text("Toggle theme");
    if response.clicked() {
        kit::set(kit::toggled(theme));
    }
    response
}

impl PlaygroundApp {
    /// Keep the theme toggle beside the title at both widths.
    pub(super) fn header(&self, ui: &mut egui::Ui) {
        let narrow = is_narrow(ui.available_width());
        ui.horizontal(|ui| {
            ui.heading("Learning playground");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if self.page_chrome {
                    theme_toggle(ui);
                }
                if !narrow {
                    self.portfolio_link(ui);
                    self.tier_badge(ui);
                }
            });
        });
        if narrow {
            ui.horizontal_wrapped(|ui| {
                self.tier_badge(ui);
                self.portfolio_link(ui);
            });
        }
        ui.label(self.backend.intro());
        if let Some(warn) = self.backend.warning() {
            ui.add_space(4.0);
            let banner = style::warning_banner(ui.visuals());
            egui::Frame::group(ui.style())
                .fill(banner.fill)
                .stroke(Stroke::new(1.0, banner.border))
                .inner_margin(egui::Margin::symmetric(8, 6))
                .show(ui, |ui| {
                    ui.colored_label(banner.text, warn);
                });
        }
    }

    /// Put the training device to the left of its tier in either layout direction.
    fn tier_badge(&self, ui: &mut egui::Ui) {
        let tier = self.backend.tier();
        let col = if self.backend.tier_available() && tier.contains("WebGPU") {
            style::accent(ui.visuals())
        } else {
            ui.visuals().weak_text_color()
        };
        let device = self.backend.device_label();
        let weak = ui.visuals().weak_text_color();
        if ui.layout().main_dir() == egui::Direction::RightToLeft {
            ui.colored_label(col, tier);
            if let Some(dev) = device {
                ui.colored_label(weak, dev);
            }
        } else {
            // Wrap whole labels. Truncate an adapter name wider than the page.
            let label = |ui: &mut egui::Ui, color: Color32, text: String| {
                ui.add(
                    egui::Label::new(egui::RichText::new(text).color(color))
                        .wrap_mode(egui::TextWrapMode::Truncate),
                );
            };
            if let Some(dev) = device {
                label(ui, weak, dev);
            }
            label(ui, col, tier.to_owned());
        }
    }

    /// Portfolio link for standalone demos with the kit loaded.
    fn portfolio_link(&self, ui: &mut egui::Ui) {
        if self.page_chrome {
            let right_to_left = ui.layout().main_dir() == egui::Direction::RightToLeft;
            if !right_to_left {
                ui.add_space(4.0);
            }
            ui.hyperlink_to("Andrej Orsula", kit::PORTFOLIO_URL);
            if right_to_left {
                ui.add_space(4.0);
            }
        }
    }

    /// Demo index link for standalone demos with the kit loaded.
    pub(super) fn demos_link(&self, ui: &mut egui::Ui) {
        if self.page_chrome {
            ui.separator();
            ui.hyperlink_to(kit::DEMOS_LABEL, kit::DEMOS_URL);
        }
    }

    /// Device setup error and recovery instructions.
    pub(super) fn tier_unavailable_screen(&self, ui: &mut egui::Ui) {
        // Cover eframe’s translucent background with the panel color.
        ui.painter()
            .rect_filled(ui.max_rect(), 0.0, ui.visuals().panel_fill);
        if self.page_chrome {
            ui.add_space(12.0);
            ui.horizontal(|ui| {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.add_space(16.0);
                    theme_toggle(ui);
                    self.portfolio_link(ui);
                });
            });
        }
        ui.vertical_centered(|ui| {
            ui.add_space(ui.available_height() * 0.3);
            ui.heading("WebGPU experiment");
            ui.add_space(12.0);
            if let Some(error) = self.backend.error() {
                ui.colored_label(
                    ui.visuals().warn_fg_color,
                    format!("WebGPU setup failed: {error}"),
                );
                ui.add_space(10.0);
            }
            ui.colored_label(
                ui.visuals().weak_text_color(),
                "Enable hardware acceleration and reload, or use the CPU demo.",
            );
            self.demos_link(ui);
        });
    }
}
