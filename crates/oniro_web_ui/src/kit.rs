//! The portfolio demo kit's color scheme.
//!
//! The pages load the kit's `theme.js` (a byte-identical copy in `demo-kit/`), which picks the
//! scheme: the embedding portfolio page's, else a `#light` or `#dark` fragment, else the visitor's
//! saved choice (localStorage `theme`), else dark. egui follows it through `window.demoTheme()` and
//! the `demo-theme` event, and the header toggle changes it with `window.demoSetTheme(scheme)`, so
//! the page around the canvas switches too. Off the web (native tests) there is no kit: egui keeps
//! its own theme and the header shows no toggle.

use eframe::egui::{self, Theme};

/// The portfolio, linked from the header of a full-page demo.
pub const PORTFOLIO_URL: &str = "https://andrejorsula.github.io/";

/// The portfolio's demo index, linked from the footer of a full-page demo with the kit's label
/// [`DEMOS_LABEL`].
pub const DEMOS_URL: &str = "https://andrejorsula.github.io/demos/";

/// The kit's label for the footer link to [`DEMOS_URL`].
pub const DEMOS_LABEL: &str = "More demos";

/// The kit's name for a scheme.
#[must_use]
pub const fn scheme_name(theme: Theme) -> &'static str {
    match theme {
        Theme::Dark => "dark",
        Theme::Light => "light",
    }
}

/// The theme a kit scheme name selects, or `None` for anything else.
#[must_use]
pub fn parse_scheme(scheme: &str) -> Option<Theme> {
    match scheme {
        "dark" => Some(Theme::Dark),
        "light" => Some(Theme::Light),
        _ => None,
    }
}

/// The scheme the header toggle switches to.
#[must_use]
pub const fn toggled(theme: Theme) -> Theme {
    match theme {
        Theme::Dark => Theme::Light,
        Theme::Light => Theme::Dark,
    }
}

#[cfg(target_arch = "wasm32")]
mod web {
    use super::{Theme, parse_scheme, scheme_name};
    use eframe::wasm_bindgen::JsValue;
    use eframe::wasm_bindgen::closure::Closure;
    use eframe::web_sys::js_sys;
    use eframe::{egui, web_sys};
    use js_sys::Reflect;

    /// `window[name]` when it is a function, i.e. when `theme.js` has run.
    #[must_use]
    fn kit_function(name: &str) -> Option<(web_sys::Window, js_sys::Function)> {
        use eframe::wasm_bindgen::JsCast as _;

        let window = web_sys::window()?;
        let function = Reflect::get(&window, &name.into())
            .ok()?
            .dyn_into::<js_sys::Function>()
            .ok()?;
        Some((window, function))
    }

    /// The kit's scheme from `window.demoTheme()`, or `None` without the kit.
    #[must_use]
    fn kit_theme() -> Option<Theme> {
        let (window, demo_theme) = kit_function("demoTheme")?;
        parse_scheme(&demo_theme.call0(&window).ok()?.as_string()?)
    }

    pub(super) fn follow(ctx: &egui::Context) {
        use eframe::wasm_bindgen::JsCast as _;

        let Some(window) = web_sys::window() else {
            return;
        };
        let apply = {
            let ctx = ctx.clone();
            move || {
                if let Some(theme) = kit_theme() {
                    ctx.set_theme(theme);
                    ctx.request_repaint();
                }
            }
        };
        apply();
        let on_theme = Closure::<dyn Fn()>::new(apply);
        if window
            .add_event_listener_with_callback("demo-theme", on_theme.as_ref().unchecked_ref())
            .is_ok()
        {
            on_theme.forget();
        }
    }

    #[must_use]
    pub(super) fn full_page() -> bool {
        let embedded = web_sys::window()
            .and_then(|window| window.document())
            .and_then(|document| document.document_element())
            .is_none_or(|root| root.has_attribute("data-embedded"));
        !embedded && kit_function("demoSetTheme").is_some()
    }

    pub(super) fn set(theme: Theme) {
        if let Some((window, demo_set_theme)) = kit_function("demoSetTheme") {
            let _ = demo_set_theme.call1(&window, &JsValue::from_str(scheme_name(theme)));
        }
    }
}

/// Set egui's theme to the kit's scheme now and on every `demo-theme` event, which `theme.js` fires
/// when the scheme changes (toggle, portfolio switcher in another tab, embedding page, fragment).
///
/// Without the kit egui keeps its own theme.
#[cfg_attr(
    not(target_arch = "wasm32"),
    expect(
        clippy::missing_const_for_fn,
        reason = "the native stub is trivially const; the wasm body calls into the page"
    )
)]
pub fn follow(ctx: &egui::Context) {
    #[cfg(target_arch = "wasm32")]
    web::follow(ctx);
    #[cfg(not(target_arch = "wasm32"))]
    let _ = ctx;
}

/// Whether the app is the whole page with the kit loaded, so its header shows the scheme toggle and
/// the portfolio link and its footer the demo index link.
///
/// An embedded demo follows its host, and the kit hides all three there.
#[cfg_attr(
    not(target_arch = "wasm32"),
    expect(
        clippy::missing_const_for_fn,
        reason = "the native stub is trivially const; the wasm body calls into the page"
    )
)]
#[must_use]
pub fn full_page() -> bool {
    #[cfg(target_arch = "wasm32")]
    {
        web::full_page()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        false
    }
}

/// Switch the page to `theme` through the kit, which saves the choice, drops a `#light`/`#dark`
/// fragment and fires `demo-theme`, which [`follow`] turns into egui's theme.
#[cfg_attr(
    not(target_arch = "wasm32"),
    expect(
        clippy::missing_const_for_fn,
        reason = "the native stub is trivially const; the wasm body calls into the page"
    )
)]
pub fn set(theme: Theme) {
    #[cfg(target_arch = "wasm32")]
    web::set(theme);
    #[cfg(not(target_arch = "wasm32"))]
    let _ = theme;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str;

    #[test]
    fn scheme_names_round_trip_and_reject_others() {
        for theme in [Theme::Light, Theme::Dark] {
            assert_eq!(parse_scheme(scheme_name(theme)), Some(theme));
        }
        for other in ["", "Dark", "system", "auto"] {
            assert_eq!(parse_scheme(other), None);
        }
    }

    /// `window.demoTheme()` is page input (any script can redefine it), so every string other
    /// than the kit's two names, however long or odd, selects nothing and keeps egui's theme.
    #[test]
    fn hostile_kit_scheme_strings_select_nothing() {
        let long = "dark".repeat(100_000);
        for hostile in [
            " dark",
            "dark ",
            "dark\0",
            "DARK",
            "light\n",
            "dαrk",
            "\u{1F319}",
            "null",
            "undefined",
            "{}",
            long.as_str(),
        ] {
            assert_eq!(parse_scheme(hostile), None, "{hostile:?}");
        }
    }

    #[test]
    fn the_toggle_switches_to_the_other_scheme() {
        assert_eq!(toggled(Theme::Dark), Theme::Light);
        assert_eq!(toggled(Theme::Light), Theme::Dark);
    }

    /// Without the kit (native tests) the header has no toggle or portfolio link.
    #[test]
    fn no_kit_means_no_page_chrome() {
        assert!(!full_page());
    }

    /// The kit's way back: a header link to `/` and a footer link to `/demos/` on the portfolio.
    #[test]
    fn the_footer_link_is_the_portfolios_demo_index() {
        assert_eq!(DEMOS_URL, format!("{PORTFOLIO_URL}demos/"));
        assert_eq!(DEMOS_LABEL, "More demos");
    }

    const THEME_JS: &[u8] = include_bytes!("../demo-kit/theme.js");
    const TOKENS_CSS: &[u8] = include_bytes!("../demo-kit/tokens.css");

    /// FIPS 180-4 SHA-256. The crate has no hashing dependency and the digests are pinned only here,
    /// so a short std-only implementation beats a new dev-dependency.
    #[expect(
        clippy::many_single_char_names,
        reason = "FIPS 180-4 names the eight working variables a to h"
    )]
    #[must_use]
    fn sha256_hex(data: &[u8]) -> String {
        use std::fmt::Write as _;

        #[rustfmt::skip]
        const K: [u32; 64] = [
            0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1,
            0x923f_82a4, 0xab1c_5ed5, 0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3,
            0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174, 0xe49b_69c1, 0xefbe_4786,
            0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
            0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7, 0xc6e0_0bf3, 0xd5a7_9147,
            0x06ca_6351, 0x1429_2967, 0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13,
            0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85, 0xa2bf_e8a1, 0xa81a_664b,
            0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
            0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a,
            0x5b9c_ca4f, 0x682e_6ff3, 0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208,
            0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
        ];
        let mut state: [u32; 8] = [
            0x6a09_e667,
            0xbb67_ae85,
            0x3c6e_f372,
            0xa54f_f53a,
            0x510e_527f,
            0x9b05_688c,
            0x1f83_d9ab,
            0x5be0_cd19,
        ];
        let mut message = data.to_vec();
        message.push(0x80);
        while message.len() % 64 != 56 {
            message.push(0);
        }
        let bits = u64::try_from(data.len()).expect("test input length fits u64") * 8;
        message.extend_from_slice(&bits.to_be_bytes());
        for block in message.chunks_exact(64) {
            let mut w = [0_u32; 64];
            let word_bytes = w.iter_mut().zip(block.chunks_exact(4));
            for (word, bytes) in word_bytes {
                *word = u32::from_be_bytes(bytes.try_into().expect("four-byte chunk"));
            }
            for t in 16..64 {
                let s0 = w[t - 15].rotate_right(7) ^ w[t - 15].rotate_right(18) ^ (w[t - 15] >> 3);
                let s1 = w[t - 2].rotate_right(17) ^ w[t - 2].rotate_right(19) ^ (w[t - 2] >> 10);
                w[t] = w[t - 16]
                    .wrapping_add(s0)
                    .wrapping_add(w[t - 7])
                    .wrapping_add(s1);
            }
            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
            for (k, word) in K.iter().zip(w) {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let choice = (e & f) ^ (!e & g);
                let t1 = h
                    .wrapping_add(s1)
                    .wrapping_add(choice)
                    .wrapping_add(*k)
                    .wrapping_add(word);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let majority = (a & b) ^ (a & c) ^ (b & c);
                let t2 = s0.wrapping_add(majority);
                h = g;
                g = f;
                f = e;
                e = d.wrapping_add(t1);
                d = c;
                c = b;
                b = a;
                a = t1.wrapping_add(t2);
            }
            for (slot, value) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
                *slot = slot.wrapping_add(value);
            }
        }
        let mut hex = String::with_capacity(64);
        for word in state {
            write!(hex, "{word:08x}").expect("writing to a String cannot fail");
        }
        hex
    }

    #[test]
    fn sha256_matches_the_fips_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    /// The copies in `demo-kit/` stay byte-identical to the kit: refreshing
    /// them from the kit's `static/demo-kit/v1/` must update these digests in the same change.
    #[test]
    fn the_demo_kit_copies_match_their_recorded_digests() {
        assert_eq!(
            sha256_hex(THEME_JS),
            "f4fbec7f0ac721f498451ed395ae8d8d553711e0731e99313b750146879bbc3f",
            "demo-kit/theme.js differs from the recorded kit copy"
        );
        assert_eq!(
            sha256_hex(TOKENS_CSS),
            "ce241c3377d7c6803a9489c1c2b035af7e855caabfdb69a70b0d5bae2688d5d2",
            "demo-kit/tokens.css differs from the recorded kit copy"
        );
    }

    /// The scheme `theme.js`'s `apply()` sets, mirrored from the pinned script: the embedding page's
    /// `data-theme`, else the `location.hash` fragment, else this page's choice, else the saved
    /// localStorage `theme`, else dark. Each source counts only when it names a kit scheme.
    #[must_use]
    fn kit_pick(
        host: Option<&str>,
        hash: &str,
        chosen: Option<&str>,
        saved: Option<&str>,
    ) -> Theme {
        let fragment = hash.strip_prefix('#').unwrap_or_default();
        [host, Some(fragment), chosen, saved]
            .into_iter()
            .flatten()
            .find_map(parse_scheme)
            .unwrap_or(Theme::Dark)
    }

    #[test]
    fn the_light_fragment_selects_the_light_scheme() {
        let script = str::from_utf8(THEME_JS).expect("theme.js is UTF-8");
        // The order `kit_pick` mirrors, and the same two-name scheme filter as `parse_scheme`.
        assert!(script.contains(
            "hostTheme() || scheme(window.location.hash.slice(1)) || chosen || saved() || \"dark\""
        ));
        assert!(script.contains("value === \"light\" || value === \"dark\" ? value : null"));

        assert_eq!(kit_pick(None, "#light", None, None), Theme::Light);
        // The fragment outranks the visitor's earlier choice and the saved scheme.
        assert_eq!(
            kit_pick(None, "#light", Some("dark"), Some("dark")),
            Theme::Light
        );
        // Only the embedding portfolio page outranks it.
        assert_eq!(kit_pick(Some("dark"), "#light", None, None), Theme::Dark);
        assert_eq!(kit_pick(None, "#dark", None, Some("light")), Theme::Dark);
        // Anything else falls through to the saved scheme, then dark.
        for hash in ["", "#", "#Light", "#light-mode", "light"] {
            assert_eq!(kit_pick(None, hash, None, Some("light")), Theme::Light);
            assert_eq!(kit_pick(None, hash, None, None), Theme::Dark);
        }
    }
}
