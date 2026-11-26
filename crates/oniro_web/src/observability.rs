//! Forward core `tracing` events through `log` to this binary's `eframe::WebLogger` sink.
//!
//! The shared UI crate depends on neither `oniro` nor `log`, so each host binary owns this bridge.
//! It keeps core and host events in one console stream. Existing `tracing` and `log` dependencies
//! handle forwarding without adding subscriber or filtering crates.

/// Console verbosity for the bridged core signals. Matches this binary's existing
/// `WebLogger::init` choice exactly, so one knob governs the whole console.
#[cfg(target_arch = "wasm32")]
const BRIDGE_LEVEL: oniro::SignalLevel = if cfg!(debug_assertions) {
    oniro::SignalLevel::Debug
} else {
    oniro::SignalLevel::Info
};

/// Forward one core signal into the `log` facade `WebLogger` drains.
///
/// A plain `fn`, not a closure: the core takes a function pointer so it never has to own or box a
/// host callback, and this keeps the whole bridge allocation-free.
#[cfg(target_arch = "wasm32")]
fn forward_to_log(level: oniro::SignalLevel, target: &str, message: &str) {
    let level = match level {
        oniro::SignalLevel::Error => log::Level::Error,
        oniro::SignalLevel::Warn => log::Level::Warn,
        oniro::SignalLevel::Info => log::Level::Info,
        oniro::SignalLevel::Debug => log::Level::Debug,
        oniro::SignalLevel::Trace => log::Level::Trace,
    };
    log::log!(target: target, level, "{message}");
}

/// Install this binary's single console bridge.
///
/// Returns `true` when this call installed it. It cannot double-install: `tracing`'s global
/// subscriber slot is write-once for the life of the process, so a second call — from a later
/// `wasm_start`, a test, or any future component — is refused and returns `false` rather than
/// stacking a second console writer.
#[cfg(target_arch = "wasm32")]
#[must_use]
pub(crate) fn install_console_bridge() -> bool {
    oniro::install_signal_bridge(BRIDGE_LEVEL, forward_to_log)
}

#[cfg(all(test, target_arch = "wasm32"))]
mod tests {
    use crate::backend::CpuBackend;
    use eframe::egui::Context;
    use oniro_web_ui::{PlaygroundBackend, RunSpec};
    use std::sync::Mutex;
    use wasm_bindgen_test::wasm_bindgen_test;

    /// Everything `WebLogger` would have shown the console, captured instead. `log`'s global logger
    /// slot is write-once exactly like `tracing`'s, so this is installed once for the whole module.
    static CONSOLE: Mutex<Vec<(log::Level, String, String)>> = Mutex::new(Vec::new());

    struct CapturingConsole;

    impl log::Log for CapturingConsole {
        fn enabled(&self, _metadata: &log::Metadata<'_>) -> bool {
            true
        }

        fn log(&self, record: &log::Record<'_>) {
            CONSOLE.lock().expect("console capture").push((
                record.level(),
                record.target().to_string(),
                record.args().to_string(),
            ));
        }

        fn flush(&self) {}
    }

    static CAPTURING_CONSOLE: CapturingConsole = CapturingConsole;

    #[must_use]
    fn console() -> Vec<(log::Level, String, String)> {
        CONSOLE.lock().expect("console capture").clone()
    }

    #[must_use]
    fn console_has(target: &str, needle: &str) -> bool {
        console_count(target, needle) > 0
    }

    #[must_use]
    fn console_count(target: &str, needle: &str) -> usize {
        console()
            .iter()
            .filter(|(_, t, message)| t == target && message.contains(needle))
            .count()
    }

    /// Take and release the process runtime while a second caller asks for it, producing exactly
    /// ONE core admission-refusal event.
    fn provoke_one_admission_refusal() {
        let held = oniro::try_acquire_runtime_lease().expect("test owns the core runtime");
        let refused = oniro::try_acquire_runtime_lease();
        assert!(refused.is_err(), "a second lease must be refused");
        drop(refused);
        drop(held);
    }

    #[must_use]
    fn spec() -> RunSpec {
        RunSpec {
            algo: "reinforce".to_string(),
            env: "cartpole".to_string(),
            seed: 11,
            iterations: 2,
            num_envs: 1,
            shown_lanes: 1,
            measure: false,
        }
    }

    /// The CPU-browser contract in one test: one console sink, one bridge installed
    /// once, and both halves of the story — the CORE's structured signals and this HOST's own
    /// lifecycle signals — arriving in that single stream.
    ///
    /// It has to be one test. `log`'s logger slot and `tracing`'s subscriber slot are both
    /// write-once per process and `wasm-bindgen-test` runs the whole module in one instance, so a
    /// second test could neither install nor isolate itself.
    #[wasm_bindgen_test]
    async fn the_cpu_host_observes_core_and_host_signals_through_one_bridge() {
        log::set_logger(&CAPTURING_CONSOLE).expect("this module owns the log facade");
        log::set_max_level(log::LevelFilter::Trace);

        // --- NO DUPLICATE SUBSCRIBERS, measured rather than assumed. --------------------------
        // Provoke one core signal with NO bridge installed to establish how many copies reach the
        // console without one, then provoke the same signal again with the bridge in place. The
        // delta must be exactly one: the bridge must ADD a delivery path, never a second copy of
        // one that already existed.
        provoke_one_admission_refusal();
        let unbridged = console_count("oniro::runtime", "run admission refused");

        assert!(
            super::install_console_bridge(),
            "the binary's bridge must install"
        );
        assert!(
            !super::install_console_bridge(),
            "a second install must be refused: exactly one subscriber per binary"
        );

        provoke_one_admission_refusal();
        assert_eq!(
            console_count("oniro::runtime", "run admission refused") - unbridged,
            1,
            "one bridge must deliver each core signal exactly once \
             (unbridged baseline was {unbridged}): {:?}",
            console()
        );

        // --- CORE signal: DEVICE errors. NOT asserted here, and deliberately so. `oniro::webgpu`
        //     emits its verdict from `webgpu::try_init()`, which this page does not compile (it takes
        //     only `webgpu-probe`) and a harness could not call: under the
        //     Node runner `wasm-bindgen-test` uses, wgpu 29 aborted inside
        //     `wgpu-29.0.4/src/backend/webgpu.rs:1507` with "Accessing the GPU is only supported on
        //     the main thread or from a dedicated worker" — measured, not assumed. The signal sits
        //     on the same bridge as everything asserted above and needs no separate wiring; what is
        //     missing is a harness that can run it in a real browser.
        // --- CORE signal: run admission pressure, reached through this page's own entry point. ---
        let held = oniro::try_acquire_runtime_lease().expect("test owns the core runtime");
        let mut backend = CpuBackend::new(None);
        backend.start(&spec());
        assert!(
            backend.error().is_some(),
            "a refused run must surface an error in the UI"
        );
        drop(held);

        // --- HOST signals: this backend's own lifecycle. ---
        let ctx = Context::default();
        backend.start(&spec());
        assert!(
            backend.error().is_none(),
            "a valid spec must start: {:?}",
            backend.error()
        );
        backend.tick(&ctx, 1.0, 1);
        backend.stop();
        backend.reset();
        backend.start(&spec());
        backend.reset();

        for needle in [
            // The admitted memory-preflight estimate, reported once per `start` before
            // anything is constructed. `spec()` fits the budget, so this is the success-path
            // resource signal — the refusal half rides the existing `run refused` line.
            "memory preflight admitted",
            "run started",
            "run cancelled",
            "run reset",
        ] {
            assert!(
                console_has("oniro_web::backend", needle),
                "the CPU host must report {needle:?} to the console: {:?}",
                console()
            );
        }
    }
}
