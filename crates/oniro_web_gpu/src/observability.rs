//! Forward core `tracing` events through `log` to this binary's `eframe::WebLogger` sink.
//!
//! The shared UI crate depends on neither `oniro` nor `log`, so each host binary owns this bridge.
//! Release logging stays at `Info` so CubeCL's adapter line and Oniro's device signal share one
//! console stream. Existing `tracing` and `log` dependencies handle forwarding without extra crates.

/// Console verbosity for the bridged core signals, matching this binary's `WebLogger::init` choice.
#[cfg(target_arch = "wasm32")]
const BRIDGE_LEVEL: oniro::SignalLevel = if cfg!(debug_assertions) {
    oniro::SignalLevel::Debug
} else {
    oniro::SignalLevel::Info
};

/// Forward one core signal into the `log` facade `WebLogger` drains. A plain `fn`, so the bridge
/// stays allocation-free and the core never owns a host closure.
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
/// Returns `true` when this call installed it. `tracing`'s global subscriber slot is write-once for
/// the life of the process, so a second call is refused rather than stacking a second writer.
#[cfg(target_arch = "wasm32")]
#[must_use]
pub(crate) fn install_console_bridge() -> bool {
    oniro::install_signal_bridge(BRIDGE_LEVEL, forward_to_log)
}
