//! GPU-resident training in the browser.
//!
//! The CPU demo uses Flex. Both pages render controls with WebGL2; this page also requires a WebGPU
//! adapter to train. Run `trunk serve` here to start the demo locally.

#[cfg(target_arch = "wasm32")]
use oniro_web_ui::page;
mod backend;
mod observability;

/// WASM entry point — Trunk calls this on page load. Brings up the browser's WebGPU device ASYNC
/// (the only wasm-safe path — sync init panics on wasm), then attaches the eframe runner to the
/// `egui_canvas` element and drives the shared [`oniro_web_ui::PlaygroundApp`] (with the WebGPU-tier
/// backend) on the browser's main thread (no worker). The [`oniro::WebGpuReady`] token (or `None`
/// when there is no adapter) is handed to the backend, which allows training only when a device is
/// available.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
fn wasm_start() {
    oniro_web_ui::run_static_constructors!();
    console_error_panic_hook::set_once();
    // Chained in front of the console hook, and behind eframe's runner hook: a panic aborts the
    // module, so the page shows the message in place of a silently frozen canvas.
    page::install_panic_notice();
    // Log at Info even in RELEASE: cubecl-wgpu logs the chosen adapter via `log::info!` ("Using
    // adapter …" / "Created wgpu compute server on device …"), so this makes the actual training
    // device visible in the browser console for release builds too — the primary way to confirm
    // whether WebGPU landed on real hardware or a software (CPU) adapter. Debug bumps to Debug.
    #[cfg(debug_assertions)]
    let _ = eframe::WebLogger::init(log::LevelFilter::Debug);
    #[cfg(not(debug_assertions))]
    let _ = eframe::WebLogger::init(log::LevelFilter::Info);
    // This binary's tracing bridge is installed immediately after the console sink it
    // feeds. Oniro's `oniro::webgpu` device signal and `oniro::runtime` admission signals land in
    // the same console stream as cubecl's adapter lines; it cannot double-install.
    // `false` only when an earlier start already installed it, which leaves nothing to do.
    let _installed = observability::install_console_bridge();

    wasm_bindgen_futures::spawn_local(async {
        // Bring up the WebGPU device through the typed fallible transaction. Adapter absence and
        // device-request failure both render in the app; neither traps before eframe starts.
        let ready = oniro::try_init_webgpu().await;
        if let Err(error) = page::run_playground(move |_| {
            Box::new(backend::GpuBackend::new_with_init_result(ready))
        })
        .await
        {
            log::error!("{error}");
        }
    });
}
