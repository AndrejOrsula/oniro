//! Start a browser page and show a reload notice when a WebAssembly panic stops the demo.
//!
//! A failed CubeCL timing read can panic during WebGPU autotuning. Write the notice to the DOM
//! before the module aborts. Ordinary read failures reach the app as run errors.

#[cfg(target_arch = "wasm32")]
use crate::{PlaygroundApp, PlaygroundBackend, parse_browser_request};
#[cfg(target_arch = "wasm32")]
use eframe::web_sys;
#[cfg(target_arch = "wasm32")]
use std::panic;

/// Run the module's wasm static constructors once, from the page's start function.
///
/// Dependencies such as `pliron`, the IR framework under CubeCL, register types from static
/// constructors on wasm. Calling `__wasm_call_ctors` explicitly gives the module reactor linkage,
/// so `wasm-ld` does not rerun every constructor before each export call. Expand it only at the
/// top of the binary's `#[wasm_bindgen(start)]` function, which wasm-bindgen runs once per
/// instance. The expansion is empty in the binary's test builds: wasm-bindgen-test does not run the
/// start function, so tests keep command linkage and run the constructors before each export.
#[macro_export]
macro_rules! run_static_constructors {
    () => {
        #[cfg(not(test))]
        {
            unsafe extern "C" {
                fn __wasm_call_ctors();
            }
            // SAFETY: `wasm-ld` synthesizes `__wasm_call_ctors` for every non-relocatable module.
            // The start function is its only caller and runs once per instance before any other
            // export, so each constructor runs exactly once.
            unsafe { __wasm_call_ctors() };
        }
    };
}

/// The id of the canvas element both pages' `index.html` give eframe.
pub const CANVAS_ELEMENT_ID: &str = "egui_canvas";

/// Attach a [`PlaygroundApp`] to the page's canvas and apply the page URL's run request.
///
/// `backend` builds the tier's backend once eframe owns the canvas. The URL request is a one-shot
/// exact autostart, such as `?algo=ppo&env=cartpole&iters=200&go=1`; malformed, duplicate, unknown
/// or unsupported input is shown as a rejection and never falls back to picker state.
///
/// # Errors
///
/// Returns a message when the page has no canvas element or eframe fails to start.
#[cfg(target_arch = "wasm32")]
pub async fn run_playground(
    backend: impl FnOnce(&eframe::CreationContext<'_>) -> Box<dyn PlaygroundBackend> + 'static,
) -> Result<(), String> {
    use eframe::wasm_bindgen::JsCast as _;

    let document = web_sys::window()
        .ok_or("no window")?
        .document()
        .ok_or("no document")?;
    let canvas = document
        .get_element_by_id(CANVAS_ELEMENT_ID)
        .ok_or_else(|| format!("missing #{CANVAS_ELEMENT_ID} element"))?
        .dyn_into::<web_sys::HtmlCanvasElement>()
        .map_err(|_| format!("#{CANVAS_ELEMENT_ID} is not a canvas"))?;
    eframe::WebRunner::new()
        .start(
            canvas,
            eframe::WebOptions::default(),
            Box::new(move |cc| {
                let mut app = PlaygroundApp::new(&cc.egui_ctx, backend(cc));
                if let Some(search) =
                    web_sys::window().and_then(|window| window.location().search().ok())
                {
                    app.set_browser_request(parse_browser_request(&search));
                }
                Ok(Box::new(app))
            }),
        )
        .await
        .map_err(|error| format!("failed to start eframe: {error:?}"))
}

/// The id of the page element the notice fills; both pages' `index.html` carry it, hidden.
pub const PANIC_ELEMENT_ID: &str = "wasm-panic";

/// The longest panic message the notice quotes, in characters; the console keeps the whole one.
const MAX_MESSAGE_CHARS: usize = 600;

/// The notice text for a panic `message`: what happened and what to do, then the message, cut at a
/// character boundary to its first 600 characters (`MAX_MESSAGE_CHARS`).
#[must_use]
pub fn panic_notice_text(message: &str) -> String {
    let mut quoted: String = message.chars().take(MAX_MESSAGE_CHARS).collect();
    if message.chars().nth(MAX_MESSAGE_CHARS).is_some() {
        quoted.push('…');
    }
    format!("The demo stopped after an internal error. Reload the page.\n\n{quoted}")
}

/// Install the panic notice in front of the panic hook already installed.
///
/// Call it after `console_error_panic_hook` and before `eframe::WebRunner::new`, whose own hook
/// chains in front of this one. Off the web it does nothing.
#[cfg_attr(
    not(target_arch = "wasm32"),
    expect(
        clippy::missing_const_for_fn,
        reason = "the native stub is trivially const; the wasm body installs a panic hook"
    )
)]
pub fn install_panic_notice() {
    #[cfg(target_arch = "wasm32")]
    {
        let previous = panic::take_hook();
        panic::set_hook(Box::new(move |info| {
            show(&panic_notice_text(&info.to_string()));
            previous(info);
        }));
    }
}

/// Fill and unhide the notice element. Every step is fallible and skipped on failure: a panic hook
/// must not panic.
#[cfg(target_arch = "wasm32")]
fn show(text: &str) {
    let Some(element) = web_sys::window()
        .and_then(|window| window.document())
        .and_then(|document| document.get_element_by_id(PANIC_ELEMENT_ID))
    else {
        return;
    };
    element.set_text_content(Some(text));
    let _ = element.remove_attribute("hidden");
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::{Path, PathBuf};

    #[test]
    fn the_notice_says_what_happened_and_quotes_the_message() {
        let text = panic_notice_text("panicked at timings.rs:507: Failed to map buffer");
        assert!(text.starts_with("The demo stopped after an internal error"));
        assert!(text.contains("Reload the page"));
        assert!(text.ends_with("panicked at timings.rs:507: Failed to map buffer"));
    }

    /// A long or multi-byte message is cut at a character boundary, never inside a code point.
    #[test]
    fn long_messages_are_cut_at_a_character_boundary() {
        for unit in ["x", "é", "\u{1F600}"] {
            let message = unit.repeat(MAX_MESSAGE_CHARS + 10);
            let text = panic_notice_text(&message);
            assert!(text.ends_with('…'), "{unit}");
            let quoted = text.rsplit("\n\n").next().unwrap_or_default();
            assert_eq!(quoted.chars().count(), MAX_MESSAGE_CHARS + 1, "{unit}");
        }
        let exact = "y".repeat(MAX_MESSAGE_CHARS);
        assert!(panic_notice_text(&exact).ends_with(&exact));
        assert!(panic_notice_text("").ends_with("\n\n"));
    }

    #[test]
    fn both_pages_declare_their_language() {
        for page in PAGES {
            let html = read(&crates_dir().join(page).join("index.html"));
            assert!(html.contains(r#"<html lang="en">"#), "{page}/index.html");
        }
    }

    #[test]
    fn both_pages_carry_the_hidden_notice_element() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        for page in ["oniro_web", "oniro_web_gpu"] {
            let html = fs::read_to_string(root.join(page).join("index.html")).unwrap_or_default();
            assert!(
                html.contains(&format!(r#"id="{PANIC_ELEMENT_ID}" role="alert" hidden"#)),
                "{page}/index.html lacks the hidden #{PANIC_ELEMENT_ID} element"
            );
        }
    }

    // both pages carry a Content-Security-Policy that refuses inline scripts, and nothing in
    // them or in the loader Trunk injects needs one. The pages are static (GitHub Pages sends no
    // CSP header), so the policy is a `<meta>` element, which governs only what follows it. Trunk's
    // default loader is an inline module script; each page's `Trunk.toml` replaces it with a tag
    // loading the shared `page/loader.js`.

    const PAGES: [&str; 2] = ["oniro_web", "oniro_web_gpu"];

    #[must_use]
    fn crates_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
    }

    #[must_use]
    fn read(path: &Path) -> String {
        fs::read_to_string(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
    }

    /// The page's CSP `<meta>` content and the text before the element.
    #[must_use]
    fn csp_meta(html: &str) -> (&str, &str) {
        let marker = r#"<meta http-equiv="Content-Security-Policy" content=""#;
        assert_eq!(html.matches(marker).count(), 1, "exactly one CSP meta");
        let (before, rest) = html.split_once(marker).expect("split_once succeeds");
        let (content, _) = rest.split_once('"').expect("split_once succeeds");
        (before, content)
    }

    #[must_use]
    fn directives(policy: &str) -> BTreeMap<&str, Vec<&str>> {
        policy
            .split(';')
            .filter_map(|directive| {
                let mut parts = directive.split_whitespace();
                Some((parts.next()?, parts.collect()))
            })
            .collect()
    }

    #[test]
    fn both_pages_set_a_csp_that_refuses_inline_scripts() {
        for page in PAGES {
            let html = read(&crates_dir().join(page).join("index.html"));
            let (before, policy) = csp_meta(&html);
            // A meta CSP covers only the elements after it, so it precedes every script and style.
            for element in ["<script", "<link", "<style"] {
                assert!(
                    !before.contains(element),
                    "{page}: a {element} precedes the CSP meta"
                );
            }
            let directives = directives(policy);
            let script_src = &directives["script-src"];
            assert!(
                !script_src.contains(&"'unsafe-inline'"),
                "{page}: script-src allows inline scripts: {policy}"
            );
            for refused in ["'unsafe-eval'", "*", "data:", "blob:", "http:", "https:"] {
                assert!(
                    !script_src.contains(&refused),
                    "{page}: script-src allows {refused}"
                );
            }
            // WebAssembly compilation, and nothing broader.
            assert_eq!(*script_src, ["'self'", "'wasm-unsafe-eval'"], "{page}");
            assert!(
                !directives["style-src"].contains(&"'unsafe-inline'"),
                "{page}: style-src allows inline styles"
            );
            assert_eq!(directives["default-src"], ["'self'"], "{page}");
            assert_eq!(directives["object-src"], ["'none'"], "{page}");
            // Same-origin policy and asset fetches only.
            assert_eq!(directives["connect-src"], ["'self'"], "{page}");
            // Ignored in a meta element; embedding stays the portfolio's choice.
            assert!(!directives.contains_key("frame-ancestors"), "{page}");
        }
    }

    #[test]
    fn both_pages_hold_no_inline_script_or_style() {
        for page in PAGES {
            let html = read(&crates_dir().join(page).join("index.html"));
            let mut scripts = 0;
            let mut rest = html.as_str();
            while let Some((_, after)) = rest.split_once("<script") {
                let (attributes, body) = after.split_once('>').expect("split_once succeeds");
                assert!(
                    attributes.contains(" src=\""),
                    "{page}: inline script {attributes}"
                );
                assert!(
                    body.starts_with("</script>"),
                    "{page}: script with a body: {attributes}"
                );
                scripts += 1;
                rest = body;
            }
            assert_eq!(scripts, 2, "{page}: the kit's theme.js and webgl_check.js");
            assert!(!html.contains("<style"), "{page}: inline <style>");
            assert!(!html.contains(" style="), "{page}: inline style attribute");
            for handler in [" onload=", " onerror=", " onclick=", "javascript:"] {
                assert!(!html.contains(handler), "{page}: {handler}");
            }
            for asset in ["page.css", "loader.js", "webgl_check.js"] {
                let copy = format!(
                    r#"<link data-trunk rel="copy-file" href="../oniro_web_ui/page/{asset}" data-target-path="page" />"#
                );
                assert!(html.contains(&copy), "{page}: does not copy page/{asset}");
            }
            assert!(html.contains(r#"<link rel="stylesheet" href="./page/page.css" />"#));
            assert!(html.contains(r#"<script src="./page/webgl_check.js"></script>"#));
        }
    }

    #[test]
    fn trunk_loads_the_wasm_through_the_external_loader() {
        let pattern = r#"pattern_script = '<script type="module" src="{base}page/loader.js" data-oniro-js="{base}{js}" data-oniro-wasm="{base}{wasm}"></script>'"#;
        for page in PAGES {
            let config = read(&crates_dir().join(page).join("Trunk.toml"));
            assert!(
                config.contains(pattern),
                "{page}/Trunk.toml does not replace Trunk's inline loader"
            );
            assert!(!config.contains("pattern_preload"), "{page}");
        }
        let page_dir = crates_dir().join("oniro_web_ui").join("page");
        let loader = read(&page_dir.join("loader.js"));
        for needed in [
            "script[data-oniro-js][data-oniro-wasm]",
            "tag.dataset.oniroJs",
            "tag.dataset.oniroWasm",
            "await import(jsUrl)",
            "module_or_path: wasmUrl",
            "window.wasmBindings = bindings;",
            r#"new CustomEvent("TrunkApplicationStarted", { detail: { wasm } })"#,
        ] {
            assert!(loader.contains(needed), "loader.js lacks {needed}");
        }
        for refused in ["eval(", "new Function", "innerHTML", "document.write"] {
            assert!(!loader.contains(refused), "loader.js uses {refused}");
        }
        let check = read(&page_dir.join("webgl_check.js"));
        assert!(check.contains(r#"getContext("webgl2")"#));
        assert!(read(&page_dir.join("page.css")).contains("#wasm-panic[hidden]"));
    }
}
