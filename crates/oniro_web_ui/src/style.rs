//! Visual style from the portfolio's demo kit v1: its token values (`demo-kit/tokens.css`, a
//! byte-identical copy of the kit's file) copied into both egui styles, and a matching text-size
//! scale.
//!
//! Shared by both browser binaries via this crate; [`crate::kit`] picks the scheme.

use eframe::egui::{self, Color32, FontFamily, FontId, Stroke, TextStyle, Theme, Visuals};

/// One scheme's demo-kit tokens (`--demo-*` in `demo-kit/tokens.css`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Tokens {
    /// Page and panel background fill.
    pub bg: Color32,
    /// Window and ordinary widget surface fill.
    pub surface: Color32,
    /// Raised surface fill used for code and interactive widget backgrounds.
    pub surface_2: Color32,
    /// Outline color for windows and widget borders.
    pub border: Color32,
    /// Standard foreground color for labels and inactive controls.
    pub text: Color32,
    /// Emphasized foreground color for active and hovered controls.
    pub text_strong: Color32,
    /// Secondary text color, such as egui's weak text.
    pub muted: Color32,
    /// Scheme highlight used for links, selections, and primary actions.
    pub accent: Color32,
    /// Foreground color legible on an accent-filled surface.
    pub on_accent: Color32,
}

/// The kit's light scheme.
pub const LIGHT: Tokens = Tokens {
    bg: Color32::from_rgb(0xff, 0xff, 0xff),
    surface: Color32::from_rgb(0xf0, 0xf0, 0xf0),
    surface_2: Color32::from_rgb(0xe7, 0xe7, 0xe7),
    border: Color32::from_rgb(0xd7, 0xd7, 0xd7),
    text: Color32::from_rgb(0x22, 0x22, 0x26),
    text_strong: Color32::from_rgb(0x31, 0x33, 0x33),
    muted: Color32::from_rgb(0x5b, 0x5b, 0x65),
    accent: Color32::from_rgb(0x53, 0x69, 0xc1),
    on_accent: Color32::from_rgb(0xff, 0xff, 0xff),
};

/// The kit's dark scheme.
pub const DARK: Tokens = Tokens {
    bg: Color32::from_rgb(0x1f, 0x1f, 0x1f),
    surface: Color32::from_rgb(0x2f, 0x2f, 0x2f),
    surface_2: Color32::from_rgb(0x3c, 0x3c, 0x3c),
    border: Color32::from_rgb(0x4a, 0x4a, 0x4a),
    text: Color32::from_rgb(0xd4, 0xd4, 0xd4),
    text_strong: Color32::from_rgb(0xec, 0xee, 0xef),
    muted: Color32::from_rgb(0xb0, 0xb0, 0xb0),
    accent: Color32::from_rgb(0x7c, 0x91, 0xd9),
    on_accent: Color32::from_rgb(0x1f, 0x1f, 0x1f),
};

/// The tokens of the scheme `visuals` draws.
#[must_use]
pub const fn tokens(visuals: &Visuals) -> &'static Tokens {
    if visuals.dark_mode { &DARK } else { &LIGHT }
}

/// The kit accent of the scheme `visuals` draws, for the curve and the WebGPU tier badge.
#[must_use]
pub const fn accent(visuals: &Visuals) -> Color32 {
    tokens(visuals).accent
}

/// The kit's primary button, for the one main action.
///
/// It has the scheme's accent fill with on-accent text and no visible border (the stroke keeps the
/// other buttons' width, in the fill's color, so the button keeps their size).
pub fn primary_button(text: &str, visuals: &Visuals) -> egui::Button<'static> {
    let tokens = tokens(visuals);
    let border = visuals.widgets.inactive.bg_stroke.width;
    egui::Button::new(egui::RichText::new(text).color(tokens.on_accent))
        .fill(tokens.accent)
        .stroke(Stroke::new(border, tokens.accent))
}

/// Colors for the warning banner shown when a problem needs the user's attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct WarningBanner {
    /// Background fill color of the banner frame.
    pub fill: Color32,
    /// Border stroke color of the banner frame.
    pub border: Color32,
    /// Foreground text color inside the banner.
    pub text: Color32,
}

/// Colors of the banner for a problem the user must see (a software WebGPU adapter), an amber that
/// reads on either scheme.
#[must_use]
pub const fn warning_banner(visuals: &Visuals) -> WarningBanner {
    if visuals.dark_mode {
        WarningBanner {
            fill: Color32::from_rgb(0x3a, 0x2a, 0x12),
            border: Color32::from_rgb(0xd8, 0x9a, 0x3c),
            text: Color32::from_rgb(0xf0, 0xc6, 0x7a),
        }
    } else {
        WarningBanner {
            fill: Color32::from_rgb(0xfd, 0xf3, 0xe1),
            border: Color32::from_rgb(0xd8, 0x9a, 0x3c),
            text: Color32::from_rgb(0x7a, 0x4f, 0x0e),
        }
    }
}

/// Apply the shared text scale to every theme and the kit tokens to the light and dark styles.
pub fn apply(ctx: &egui::Context) {
    ctx.all_styles_mut(|style| {
        style.text_styles = [
            (
                TextStyle::Small,
                FontId::new(12.0, FontFamily::Proportional),
            ),
            (TextStyle::Body, FontId::new(16.0, FontFamily::Proportional)),
            (
                TextStyle::Button,
                FontId::new(16.0, FontFamily::Proportional),
            ),
            (
                TextStyle::Heading,
                FontId::new(28.0, FontFamily::Proportional),
            ),
            (
                TextStyle::Monospace,
                FontId::new(14.0, FontFamily::Monospace),
            ),
        ]
        .into();
    });
    ctx.style_mut_of(Theme::Light, |style| {
        apply_tokens(&mut style.visuals, &LIGHT);
    });
    ctx.style_mut_of(Theme::Dark, |style| {
        apply_tokens(&mut style.visuals, &DARK);
    });
}

/// Copy one scheme's tokens into egui's visuals: page and panels, text, controls and the kit's
/// selected state (accent fill, on-accent text).
fn apply_tokens(visuals: &mut Visuals, tokens: &Tokens) {
    visuals.panel_fill = tokens.bg;
    visuals.window_fill = tokens.surface;
    visuals.window_stroke.color = tokens.border;
    visuals.faint_bg_color = tokens.surface;
    visuals.extreme_bg_color = tokens.surface;
    visuals.code_bg_color = tokens.surface_2;
    visuals.hyperlink_color = tokens.accent;
    visuals.weak_text_color = Some(tokens.muted);
    visuals.selection.bg_fill = tokens.accent;
    visuals.selection.stroke = Stroke::new(1.0, tokens.on_accent);

    let widgets = &mut visuals.widgets;
    widgets.noninteractive.bg_fill = tokens.bg;
    widgets.noninteractive.weak_bg_fill = tokens.surface;
    widgets.noninteractive.bg_stroke.color = tokens.border;
    widgets.noninteractive.fg_stroke.color = tokens.text;
    for state in [&mut widgets.inactive, &mut widgets.open] {
        state.bg_fill = tokens.surface_2;
        state.weak_bg_fill = tokens.surface_2;
        state.bg_stroke.color = tokens.border;
        state.fg_stroke.color = tokens.text;
    }
    for state in [&mut widgets.hovered, &mut widgets.active] {
        state.bg_fill = tokens.surface_2;
        state.weak_bg_fill = tokens.surface_2;
        state.bg_stroke = Stroke::new(1.0, tokens.accent);
        state.fg_stroke.color = tokens.text_strong;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The value of `--demo-<name>` in the given block of the kit's `tokens.css` copy.
    #[must_use]
    fn css_token(block: &str, name: &str) -> Color32 {
        let key = format!("--demo-{name}:");
        let hex = block
            .lines()
            .find_map(|line| line.trim().strip_prefix(&key))
            .unwrap_or_else(|| panic!("tokens.css lacks {key}"))
            .trim()
            .trim_end_matches(';');
        Color32::from_hex(hex).unwrap_or_else(|_| panic!("{key} is not a hex color: {hex}"))
    }

    #[must_use]
    fn css_tokens(block: &str) -> Tokens {
        Tokens {
            bg: css_token(block, "bg"),
            surface: css_token(block, "surface"),
            surface_2: css_token(block, "surface-2"),
            border: css_token(block, "border"),
            text: css_token(block, "text"),
            text_strong: css_token(block, "text-strong"),
            muted: css_token(block, "muted"),
            accent: css_token(block, "accent"),
            on_accent: css_token(block, "on-accent"),
        }
    }

    /// The egui constants stay equal to the kit copy the pages load, so the canvas and the page
    /// around it share one look in both schemes.
    #[test]
    fn tokens_match_the_kit_copy() {
        let css = include_str!("../demo-kit/tokens.css");
        let block = |selector: &str| {
            let (_, rest) = css.split_once(selector).expect("selector in tokens.css");
            rest.split_once('}').expect("closing brace").0
        };
        assert_eq!(css_tokens(block(":root {")), LIGHT);
        assert_eq!(css_tokens(block(":root[data-theme='dark'] {")), DARK);
    }

    #[test]
    fn each_theme_draws_its_own_kit_scheme() {
        let ctx = egui::Context::default();
        apply(&ctx);
        for (theme, tokens) in [(Theme::Light, &LIGHT), (Theme::Dark, &DARK)] {
            ctx.set_theme(theme);
            let style = ctx.global_style();
            assert_eq!(style.visuals.panel_fill, tokens.bg);
            assert_eq!(style.visuals.text_color(), tokens.text);
            assert_eq!(style.visuals.weak_text_color(), tokens.muted);
            assert_eq!(accent(&style.visuals), tokens.accent);
            assert_eq!(style.visuals.selection.bg_fill, tokens.accent);
            assert_eq!(
                style.text_styles[&TextStyle::Heading],
                FontId::new(28.0, FontFamily::Proportional)
            );
        }
    }
}
