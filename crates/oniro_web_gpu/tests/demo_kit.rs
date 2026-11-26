//! The portfolio demo kit's scheme, as both pages load it: the byte-identical `theme.js` and
//! `tokens.css` copies in `oniro_web_ui/demo-kit/`, and the shared UI's `oniro_web_ui::kit`, which
//! makes egui follow the kit's scheme and draws the header toggle.
//!
//! These run in a real browser because the kit is a page script: they load the copies into the test
//! page (a full page, not a frame) and into a same-origin frame (an embedded demo), then check the
//! scheme precedence (embedding page, then `#light`/`#dark`, then the saved localStorage `theme`,
//! then dark, whatever the system prefers), the toggle (a click flips the scheme, saves it and drops
//! the fragment; hidden when embedded) and egui following every change. They live in this crate
//! because it has a browser test target; `oniro_web_ui` runs natively.
#![cfg(target_arch = "wasm32")]

use eframe::egui::{self, Theme};
use oniro_web_ui::kit;
use wasm_bindgen::JsValue;
use wasm_bindgen_futures::JsFuture;
use wasm_bindgen_test::wasm_bindgen_test;
use web_sys::{Document, Element, HtmlElement, HtmlIFrameElement, Window};

wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

const THEME_JS: &str = include_str!("../../oniro_web_ui/demo-kit/theme.js");
const TOKENS_CSS: &str = include_str!("../../oniro_web_ui/demo-kit/tokens.css");
/// The kit's toggle markup, as a full-page HTML header carries it.
const TOGGLE: &str = r#"<button type="button" class="demo-theme-toggle" data-demo-theme-toggle aria-label="Toggle dark mode" title="Toggle dark/light mode"></button>"#;

macro_rules! assert_theme {
    ($document:expr, $expected:literal, $message:literal) => {
        assert_eq!(root_theme($document).as_deref(), Some($expected), $message)
    };
}

macro_rules! assert_display {
    ($window:expr, $element:expr, $expected:literal, $message:literal) => {
        assert_eq!(display($window, $element), $expected, $message)
    };
}

macro_rules! assert_hash {
    ($expected:literal, $message:literal) => {
        assert_eq!(
            window().location().hash().expect("hash"),
            $expected,
            $message
        )
    };
}

macro_rules! assert_toggle_state {
    ($toggle:expr, $expected:literal, $message:literal) => {
        assert_eq!(
            $toggle.get_attribute("aria-pressed").as_deref(),
            Some($expected),
            $message
        )
    };
}

macro_rules! assert_page_marked_embedded {
    ($root:expr) => {
        assert!(
            $root.has_attribute("data-embedded"),
            "embedded marker is present"
        )
    };
}

#[must_use]
fn window() -> Window {
    web_sys::window().expect("window")
}

#[must_use]
fn document() -> Document {
    window().document().expect("document")
}

#[must_use]
fn root_theme(document: &Document) -> Option<String> {
    document
        .document_element()
        .expect("root element")
        .get_attribute("data-theme")
}

#[must_use]
fn saved_theme() -> Option<String> {
    window()
        .local_storage()
        .expect("storage access")
        .expect("storage")
        .get_item("theme")
        .expect("read theme")
}

fn save_theme(scheme: &str) {
    window()
        .local_storage()
        .expect("storage access")
        .expect("storage")
        .set_item("theme", scheme)
        .expect("save theme");
}

/// Set the page's fragment without navigating and tell the kit, as a link or the user would.
fn set_fragment(fragment: &str) {
    let window = window();
    let location = window.location();
    let url = format!(
        "{}{}{fragment}",
        location.pathname().expect("pathname"),
        location.search().expect("search")
    );
    window
        .history()
        .expect("history")
        .replace_state_with_url(&JsValue::NULL, "", Some(&url))
        .expect("replace state");
    let hashchange = web_sys::Event::new("hashchange").expect("event");
    window.dispatch_event(&hashchange).expect("dispatch");
}

/// Run the kit's script and style in `document`, as the pages' `<head>` does.
fn load_kit(document: &Document) {
    let head = document.head().expect("head");
    let style = document.create_element("style").expect("style");
    style.set_text_content(Some(TOKENS_CSS));
    head.append_child(&style).expect("append style");
    let script = document.create_element("script").expect("script");
    script.set_text_content(Some(THEME_JS));
    head.append_child(&script).expect("append script");
}

#[must_use]
fn display(window: &Window, element: &Element) -> String {
    window
        .get_computed_style(element)
        .expect("computed style")
        .expect("style declaration")
        .get_property_value("display")
        .expect("display")
}

/// Let pending microtasks (the kit's `MutationObserver`) run.
async fn settle() {
    JsFuture::from(js_sys::Promise::resolve(&JsValue::NULL))
        .await
        .expect("settle");
}

#[wasm_bindgen_test]
async fn kit_scheme_precedence_toggle_and_egui_follow() {
    use wasm_bindgen::JsCast as _;
    let document = document();
    assert!(
        window()
            .parent()
            .ok()
            .flatten()
            .is_none_or(|parent| parent == window()),
        "the test page must be a full page"
    );
    // Without the kit the header has no toggle, and egui keeps its own theme.
    assert!(!kit::full_page(), "kit starts inactive");

    // No fragment and no saved choice: dark, even when the system prefers light.
    window()
        .local_storage()
        .expect("storage access")
        .expect("storage")
        .remove_item("theme")
        .expect("clear theme");
    set_fragment("");
    load_kit(&document);
    assert_theme!(&document, "dark", "no saved choice defaults dark");
    assert!(kit::full_page(), "loaded full page is recognized");
    let ctx = egui::Context::default();
    ctx.set_theme(Theme::Light);
    kit::follow(&ctx);
    assert_eq!(ctx.theme(), Theme::Dark, "egui starts on the kit's scheme");

    // A saved choice beats the default; a fragment beats the saved choice. egui follows each.
    save_theme("light");
    set_fragment("");
    assert_theme!(&document, "light", "saved choice wins");
    assert_eq!(ctx.theme(), Theme::Light, "egui follows saved theme");
    set_fragment("#dark");
    assert_theme!(&document, "dark", "fragment wins");
    assert_eq!(ctx.theme(), Theme::Dark, "egui follows fragment theme");

    // A click on the toggle flips the scheme, saves it and drops the fragment that outranked it.
    let body = document.body().expect("body");
    body.insert_adjacent_html("beforeend", TOGGLE)
        .expect("insert toggle");
    let toggle = document
        .query_selector("[data-demo-theme-toggle]")
        .expect("query")
        .expect("toggle")
        .dyn_into::<HtmlElement>()
        .expect("toggle element");
    assert_display!(
        &window(),
        &toggle,
        "inline-flex",
        "full-page toggle appears"
    );
    toggle.click();
    assert_theme!(&document, "light", "click selects light");
    assert_eq!(saved_theme().as_deref(), Some("light"), "click saves light");
    assert_hash!("", "toggle clears hash");
    assert_toggle_state!(&toggle, "false", "light is unpressed");
    assert_eq!(ctx.theme(), Theme::Light, "egui follows the toggle");

    // The egui header toggle goes through the same kit call.
    kit::set(kit::toggled(ctx.theme()));
    assert_theme!(&document, "dark", "header selects dark");
    assert_eq!(saved_theme().as_deref(), Some("dark"), "header saves dark");
    assert_toggle_state!(&toggle, "true", "dark is pressed");
    assert_eq!(ctx.theme(), Theme::Dark, "egui follows header toggle");

    // Embedded: the host's scheme beats a saved choice and is followed live; the toggle is hidden.
    kit::set(Theme::Light);
    save_theme("dark");
    let frame = document
        .create_element("iframe")
        .expect("iframe")
        .dyn_into::<HtmlIFrameElement>()
        .expect("iframe element");
    frame.set_srcdoc(&format!(
        "<!DOCTYPE html><html><head><style>{TOKENS_CSS}</style><script>{THEME_JS}</script></head>\
         <body>{TOGGLE}</body></html>"
    ));
    let loaded = js_sys::Promise::new(&mut |resolve, _| frame.set_onload(Some(&resolve)));
    body.append_child(&frame).expect("append frame");
    JsFuture::from(loaded).await.expect("frame load");
    let frame_window = frame.content_window().expect("frame window");
    let frame_document = frame_window.document().expect("frame document");
    let frame_root = frame_document.document_element().expect("frame root");
    assert_page_marked_embedded!(&frame_root);
    assert_theme!(&frame_document, "light", "frame follows host");
    let frame_toggle = frame_document
        .query_selector("[data-demo-theme-toggle]")
        .expect("query")
        .expect("frame toggle");
    assert_display!(
        &frame_window,
        &frame_toggle,
        "none",
        "embedded toggle is hidden"
    );
    kit::set(Theme::Dark);
    settle().await;
    assert_theme!(&frame_document, "dark", "frame follows updated host");
    frame.remove();
}
