//! CPU browser playground: Oniro's byte-exact Flex [`oniro::StepTrainer`]s run on the browser's
//! main thread in WebAssembly.
//! The shared [`oniro_web_ui::PlaygroundApp`] draws the scene and learning curve with WebGL2.
//! `webgpu-probe` shows the adapter; training stays on CPU. The separate `oniro_web_gpu` binary
//! trains on WebGPU. Run `trunk serve` here to start the demo locally.

mod backend;
mod config;
mod observability;
#[cfg(target_arch = "wasm32")]
mod policy_fetch;

#[cfg(target_arch = "wasm32")]
use oniro_web_ui::page;
/// Fetch and validate a same-origin policy manifest and its weights in the browser.
#[cfg(target_arch = "wasm32")]
pub use policy_fetch::load_policy_from_url;
#[cfg(target_arch = "wasm32")]
use std::cell::RefCell;
#[cfg(target_arch = "wasm32")]
use std::rc::Rc;

/// WASM entry point — Trunk calls this on page load. Attaches the eframe runner to the
/// `egui_canvas` element and drives the shared [`oniro_web_ui::PlaygroundApp`] (with the CPU-tier
/// backend) on the browser's main thread (no worker).
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
fn wasm_start() {
    oniro_web_ui::run_static_constructors!();
    console_error_panic_hook::set_once();
    // Chained in front of the console hook, and behind eframe's runner hook: a panic aborts the
    // module, so the page shows the message in place of a silently frozen canvas.
    page::install_panic_notice();
    #[cfg(debug_assertions)]
    let _ = eframe::WebLogger::init(log::LevelFilter::Debug);
    #[cfg(not(debug_assertions))]
    let _ = eframe::WebLogger::init(log::LevelFilter::Info);
    // This binary's ONE tracing bridge, installed immediately after the console sink it
    // feeds. It forwards oniro's structured signals into the same `log` facade `WebLogger` drains
    // rather than opening a second console writer; `install_console_bridge` cannot double-install.
    // `false` only when an earlier start already installed it, which leaves nothing to do.
    let _installed = observability::install_console_bridge();

    wasm_bindgen_futures::spawn_local(async {
        if let Err(error) = page::run_playground(|cc| {
            // Start the Flex UI immediately. WebGPU is informational on this page, so a separate
            // read-only adapter probe updates the badge after eframe already owns the canvas;
            // device creation failure or delay cannot block CPU training.
            let probe = Rc::new(RefCell::new(None));
            let backend = Box::new(backend::CpuBackend::new_with_probe(probe.clone()));
            let repaint = cc.egui_ctx.clone();
            wasm_bindgen_futures::spawn_local(async move {
                *probe.borrow_mut() = oniro::probe_webgpu().await;
                repaint.request_repaint();
            });
            backend
        })
        .await
        {
            log::error!("{error}");
        }
    });
}
