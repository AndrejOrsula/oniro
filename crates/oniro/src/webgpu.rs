//! Async WebGPU setup for browser resident training.
//!
//! On wasm, Oniro requests an adapter and device through raw `wgpu`, builds Burn/CubeCL's public
//! `WgpuSetup`, then registers it on one `WgpuDeviceKind::Existing` selector. This avoids
//! CubeCL's panic-only default-device request. Setup is ready only after registration, so resident
//! tensors and Gymnasium environments use the same selector. Concurrent callers share the setup.
//! If setup is cancelled, a waiting or later caller retries it. The process reuses the first
//! successful wasm setup so existing and new tensors share a device.
//!
//! `webgpu-probe` enables read-only [`probe`](crate::webgpu::probe) and
//! [`WebGpuCapability`](crate::webgpu::WebGpuCapability) through raw `wgpu`. It leaves out Burn's
//! Wgpu backend, which adds every CubeCL kernel to the wasm bundle even when no Wgpu device is used.
//! The CPU browser page needs only the probe. `wedge` adds device setup (`try_init` and
//! `WebGpuReady`) for resident trainers, which train on Wgpu.

#[cfg(feature = "wedge")]
use burn::backend::wgpu::graphics::{AutoGraphicsApi, GraphicsApi};
// `init_device` by name: a `wgpu` module import would hide the `wgpu` crate used below.
#[cfg(all(target_arch = "wasm32", feature = "wedge"))]
use burn::backend::wgpu::{WgpuDevice, WgpuSetup, init_device};
#[cfg(feature = "wedge")]
use std::future;
#[cfg(feature = "wedge")]
use std::mem;
#[cfg(feature = "wedge")]
use std::sync::MutexGuard;
#[cfg(feature = "wedge")]
use std::sync::{Arc, Mutex};
#[cfg(feature = "wedge")]
use std::task::{Poll, Waker};

/// Readiness information for resident-trainer constructors.
///
/// On wasm, available after asynchronous WebGPU setup completes. Native [`try_init`] only probes
/// the adapter. Burn creates the device on first use.
///
/// Includes the adapter name returned by [`try_init`] so a UI can identify the training device and
/// warn when it is a software adapter running compute on the CPU.
#[cfg(feature = "wedge")]
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct WebGpuReady {
    /// The chosen WebGPU adapter's identity, such as `"NVIDIA GeForce RTX 4090 (Vulkan)"` or
    /// `"llvmpipe (Vulkan)"`. A UI can display this name to identify the training device.
    pub adapter_name: String,
    /// `true` when WebGPU compute runs on a software rasterizer.
    ///
    /// The probe checks `device_type == Cpu` and known software names such as SwiftShader,
    /// llvmpipe, WARP and "Microsoft Basic". A UI can use this to tell users training runs on
    /// the CPU.
    pub is_software: bool,
    /// Largest single buffer allocation the selected adapter advertises. Browser memory preflight
    /// uses this before any resident model or replay tensor is allocated.
    pub max_buffer_size: u64,
    /// Largest storage-buffer binding the selected adapter advertises. Resident tensors are storage
    /// buffers, so their conservative component estimates must fit this limit as well.
    pub max_storage_buffer_binding_size: u64,
}

#[cfg(feature = "wedge")]
impl WebGpuReady {
    /// First asynchronous device-loss or uncaptured-device error reported on wasm.
    /// Returns `None` natively or when no failure has been reported. Stored messages are bounded.
    #[must_use]
    #[cfg_attr(
        not(target_arch = "wasm32"),
        expect(
            clippy::missing_const_for_fn,
            reason = "the wasm32 build reads the process device's health, which is not const"
        )
    )]
    pub fn health_error(&self) -> Option<String> {
        #[cfg(target_arch = "wasm32")]
        {
            return INITIALIZED
                .get()
                .filter(|initialized| initialized.ready.adapter_name == self.adapter_name)
                .and_then(|initialized| {
                    lock(&initialized.health.failure, "device health").clone()
                });
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            None
        }
    }
}

/// Adapter information from a read-only probe.
///
/// The CPU/Flex page uses this to check capabilities without creating a device or Burn runtime.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WebGpuCapability {
    /// Adapter name and backend, formatted for display; falls back to the backend name if needed.
    pub adapter_name: String,
    /// Whether this adapter is a software implementation that runs compute on the CPU.
    pub is_software: bool,
    /// Largest single buffer allocation advertised by the adapter, in bytes.
    pub max_buffer_size: u64,
    /// Largest storage-buffer binding advertised by the adapter, in bytes.
    pub max_storage_buffer_binding_size: u64,
}

/// Error returned when WebGPU setup cannot complete. No adapter is reported separately as `Ok(None)`.
#[cfg(feature = "wedge")]
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum WebGpuInitError {
    /// An adapter was found, but its device request failed.
    #[error("WebGPU device request failed for {adapter}: {reason}")]
    DeviceRequest {
        /// Adapter name included in the failed device request.
        adapter: String,
        /// Backend-provided reason the device could not be requested.
        reason: String,
    },
}

#[cfg(feature = "wedge")]
type InitResult = Result<Option<WebGpuReady>, WebGpuInitError>;

#[cfg(all(target_arch = "wasm32", feature = "wedge"))]
struct DeviceHealth {
    failure: Mutex<Option<String>>,
}

#[cfg(all(target_arch = "wasm32", feature = "wedge"))]
struct InitializedWebGpu {
    device: WgpuDevice,
    ready: WebGpuReady,
    health: Arc<DeviceHealth>,
}

/// The one selector registered with Burn/CubeCL in a wasm process. Published synchronously only
/// after raw device acquisition and `init_device` both complete.
#[cfg(all(target_arch = "wasm32", feature = "wedge"))]
static INITIALIZED: std::sync::OnceLock<InitializedWebGpu> = std::sync::OnceLock::new();

/// Selected resident device. The toolkit backend and every resident environment constructor use
/// this on wasm so handles never cross CubeCL device registries.
#[cfg(all(target_arch = "wasm32", feature = "wedge"))]
#[must_use]
pub(crate) fn selected_device() -> Option<WgpuDevice> {
    INITIALIZED
        .get()
        .map(|initialized| initialized.device.clone())
}

/// Read-only adapter probe for the CPU browser page. Does not request or register a device.
#[must_use]
pub async fn probe() -> Option<WebGpuCapability> {
    let (instance, adapter) = request_adapter().await?;
    let capability = describe_adapter(&adapter);
    drop(adapter);
    drop(instance);
    Some(capability)
}

/// Initialize WebGPU and preserve device-request errors.
///
/// # Errors
///
/// Returns [`WebGpuInitError::DeviceRequest`] when an adapter is found but its device request fails,
/// so callers can report the reason or retry. A poisoned lifecycle lock also returns this error
/// and remains unusable for the process. No adapter is `Ok(None)`.
///
/// Concurrent calls share setup and receive its result. If setup is cancelled, a waiting or later
/// caller retries. Wasm caches its first successful setup. Native calls probe the adapter.
/// Burn creates the device on first use.
#[cfg(feature = "wedge")]
pub async fn try_init() -> Result<Option<WebGpuReady>, WebGpuInitError> {
    loop {
        // Join the in-flight initialization if one exists, else open one and drive it. The slot
        // lock guards exactly this decision and is never held across an await.
        let role = {
            let mut slot = try_lock(&IN_FLIGHT, "in-flight registry")?;
            if let Some(flight) = slot.as_ref() {
                Role::Follow(flight.clone())
            } else {
                let flight = Arc::new(Flight {
                    state: Mutex::new(FlightState {
                        outcome: None,
                        wakers: Vec::new(),
                    }),
                });
                *slot = Some(flight.clone());
                Role::Drive(DriverGuard {
                    flight,
                    published: None,
                })
            }
        };
        match role {
            Role::Drive(mut guard) => {
                // DRIVER: run the real initialization; the guard publishes the outcome to every
                // parked follower (and vacates the slot) on scope exit. The same `Drop` path also
                // turns a mid-flight cancellation of THIS future into `Abandoned` instead of a
                // wedged slot every later caller would park on forever.
                let result = run_init().await;
                guard.published = Some(FlightOutcome::Done(result.clone()));
                return result;
            }
            Role::Follow(flight) => {
                // FOLLOWER: park until the driver publishes, then resolve with the driver's own
                // result — strictly AFTER the underlying setup completed.
                #[cfg(test)]
                instrument::follower_joined();
                let outcome = future::poll_fn(|cx| {
                    let mut st = try_lock(&flight.state, "in-flight state")?;
                    if let Some(outcome) = &st.outcome {
                        Poll::Ready(Ok(outcome.clone()))
                    } else {
                        if !st.wakers.iter().any(|w| w.will_wake(cx.waker())) {
                            st.wakers.push(cx.waker().clone());
                        }
                        Poll::Pending
                    }
                })
                .await?;
                match outcome {
                    FlightOutcome::Done(result) => return result,
                    // The driving future was dropped before completing: restart the loop. Some
                    // caller — possibly this one — opens and drives a fresh flight.
                    FlightOutcome::Abandoned => {}
                }
            }
        }
    }
}

/// The at-most-one IN-FLIGHT initialization: `Some` from the moment a driving [`try_init`] call
/// opens a [`Flight`] until that flight publishes or is abandoned, so every overlapping caller
/// finds and joins it instead of running [`run_init`] itself. Vacated on publication. Followers
/// keep a finished flight alive through their own `Arc`s after the slot is cleared. Successful
/// wasm setup is cached separately in `INITIALIZED`; failures are retryable. On wasm this is
/// single-threaded state behind an uncontended `Mutex`; natively it is the real cross-thread guard.
#[cfg(feature = "wedge")]
static IN_FLIGHT: Mutex<Option<Arc<Flight>>> = Mutex::new(None);

/// One shared execution of [`run_init`]: the outcome slot plus the followers to wake when it lands.
#[cfg(feature = "wedge")]
struct Flight {
    state: Mutex<FlightState>,
}

#[cfg(feature = "wedge")]
struct FlightState {
    /// `None` while the driver is still running; written exactly once, by `DriverGuard`'s `Drop`.
    outcome: Option<FlightOutcome>,
    /// Overlapping callers parked on this flight.
    wakers: Vec<Waker>,
}

/// What a finished flight tells its followers.
#[cfg(feature = "wedge")]
#[derive(Clone)]
enum FlightOutcome {
    /// [`run_init`] ran to completion; every follower resolves with this same result.
    Done(InitResult),
    /// The DRIVING future was dropped before [`run_init`] completed (its caller was cancelled).
    /// Followers must not mint a readiness verdict from this; they restart the join-or-drive loop.
    Abandoned,
}

/// A caller's role for one pass of [`try_init`]'s loop: drive the initialization, or follow the one
/// already in flight.
#[cfg(feature = "wedge")]
enum Role {
    Drive(DriverGuard),
    Follow(Arc<Flight>),
}

/// Held by the DRIVING caller for exactly the duration of its [`run_init`]. Publication runs in
/// `Drop` so it happens on BOTH exits: normal completion (the driver stored
/// [`FlightOutcome::Done`] first) and cancellation of the driving future mid-await (nothing
/// stored, so followers get [`FlightOutcome::Abandoned`] and restart). Without the cancellation
/// arm, a dropped driver would leave [`IN_FLIGHT`] occupied forever and every later `try_init()`
/// would park on a flight nobody is driving.
#[cfg(feature = "wedge")]
struct DriverGuard {
    flight: Arc<Flight>,
    /// Set by the driver on the normal path, immediately before the guard drops.
    published: Option<FlightOutcome>,
}

#[cfg(feature = "wedge")]
impl Drop for DriverGuard {
    fn drop(&mut self) {
        let outcome = self.published.take().unwrap_or(FlightOutcome::Abandoned);
        // One synchronization protocol owns BOTH halves of completion. Keep the global slot locked
        // while publishing the old flight's outcome, then release that exact flight from the slot.
        // A new caller can therefore observe either an in-flight owner or a fully published old
        // outcome, never an empty-slot/unpublished-outcome window.
        // A poisoned registry is neither read nor cleared (later callers get a typed error from it),
        // but this flight's followers wait on the flight's own lock, so they still get its outcome.
        let slot = IN_FLIGHT.lock();
        let wakers = {
            let Ok(mut st) = self.flight.state.lock() else {
                // Its wakers sit behind the poisoned lock, so none can be woken without reading it;
                // a follower that polls again reports the poison.
                return;
            };
            st.outcome = Some(outcome);
            mem::take(&mut st.wakers)
        };
        #[cfg(test)]
        instrument::publication_boundary();
        if let Ok(mut slot) = slot {
            if slot
                .as_ref()
                .is_some_and(|current| Arc::ptr_eq(current, &self.flight))
            {
                *slot = None;
            }
            drop(slot);
        }
        for waker in wakers {
            waker.wake();
        }
    }
}

/// Fallible lock helper for lifecycle state used by the WebGPU initialization result path.
#[cfg(feature = "wedge")]
fn try_lock<'a, T>(
    mutex: &'a Mutex<T>,
    name: &'static str,
) -> Result<MutexGuard<'a, T>, WebGpuInitError> {
    mutex.lock().map_err(|_| WebGpuInitError::DeviceRequest {
        adapter: name.to_owned(),
        reason: format!("{name} mutex poisoned: thread panicked while holding it"),
    })
}

#[cfg(all(feature = "wedge", any(target_arch = "wasm32", test)))]
fn lock<'a, T>(mutex: &'a Mutex<T>, name: &'static str) -> MutexGuard<'a, T> {
    mutex.lock().unwrap_or_else(|_| {
        panic!("WebGPU {name} mutex poisoned: thread panicked while holding it")
    })
}

/// Request the adapter on [`adapter_backends`]. `None` is the normal no-adapter case; no
/// panic-only CubeCL path is entered here.
#[must_use]
async fn request_adapter() -> Option<(wgpu::Instance, wgpu::Adapter)> {
    let backends = adapter_backends();
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        })
        .await
        .ok()?;
    Some((instance, adapter))
}

/// The graphics APIs the adapter request may use: Burn's automatic choice when its Wgpu backend is
/// linked, so the device `try_init` registers is the one Burn would pick.
#[cfg(feature = "wedge")]
#[must_use]
fn adapter_backends() -> wgpu::Backends {
    wgpu::Backends::from(AutoGraphicsApi::backend())
}

/// Probe-only builds have no Burn Wgpu backend to ask. On wasm they request browser WebGPU, the
/// whole of CubeCL 0.11's automatic chain there (`cubecl-wgpu` `AutoGraphicsApi::chain`), so the
/// CPU page reports the adapter the GPU page would select; native probes take wgpu's primary APIs.
#[cfg(not(feature = "wedge"))]
#[must_use]
const fn adapter_backends() -> wgpu::Backends {
    if cfg!(target_family = "wasm") {
        wgpu::Backends::BROWSER_WEBGPU
    } else {
        wgpu::Backends::PRIMARY
    }
}

#[must_use]
fn describe_adapter(adapter: &wgpu::Adapter) -> WebGpuCapability {
    capability_from(&adapter.get_info(), &adapter.limits())
}

/// Classify an adapter from what it reports: its display name, whether it is a software
/// rasterizer, and the buffer limits memory preflight reads. Pure, so every probe outcome is
/// unit-testable without a real adapter.
#[must_use]
fn capability_from(info: &wgpu::AdapterInfo, limits: &wgpu::Limits) -> WebGpuCapability {
    let adapter_name = if info.name.is_empty() {
        format!("{:?}", info.backend)
    } else {
        format!("{} ({:?})", info.name, info.backend)
    };
    let name = info.name.to_ascii_lowercase();
    let is_software = info.device_type == wgpu::DeviceType::Cpu
        || name.contains("swiftshader")
        || name.contains("llvmpipe")
        || name.contains("software")
        || name.contains("warp")
        || name.contains("microsoft basic");
    WebGpuCapability {
        adapter_name,
        is_software,
        max_buffer_size: limits.max_buffer_size,
        max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
    }
}

#[cfg(feature = "wedge")]
impl WebGpuReady {
    /// The readiness token for a device created on the probed adapter: it carries the adapter's
    /// identity and buffer limits unchanged. The `From<WebGpuCapability>` impl delegates here.
    #[must_use]
    pub fn from_capability(capability: WebGpuCapability) -> Self {
        Self {
            adapter_name: capability.adapter_name,
            is_software: capability.is_software,
            max_buffer_size: capability.max_buffer_size,
            max_storage_buffer_binding_size: capability.max_storage_buffer_binding_size,
        }
    }
}

#[cfg(feature = "wedge")]
impl From<WebGpuCapability> for WebGpuReady {
    fn from(capability: WebGpuCapability) -> Self {
        Self::from_capability(capability)
    }
}

#[cfg(all(target_arch = "wasm32", feature = "wedge"))]
fn record_device_failure(health: &DeviceHealth, message: String) {
    const MAX_DEVICE_ERROR_CHARS: usize = 1024;
    let bounded: String = message.chars().take(MAX_DEVICE_ERROR_CHARS).collect();
    lock(&health.failure, "device health").get_or_insert(bounded);
}

/// The underlying one-shot initialization body. Native builds retain their read-only probe and lazy
/// default-device behavior. Wasm performs the complete fallible request/register transaction.
#[cfg(feature = "wedge")]
#[expect(
    clippy::too_many_lines,
    reason = "initializes browser webgpu runtime and reports capability state"
)]
async fn run_init() -> InitResult {
    // Acceptance seam (test builds only): count this body run and let the overlap test hold
    // the body open so a second caller provably overlaps.
    #[cfg(test)]
    instrument::body_entered().await;

    #[cfg(target_arch = "wasm32")]
    if let Some(initialized) = INITIALIZED.get() {
        #[cfg(test)]
        instrument::body_completed();
        return Ok(Some(initialized.ready.clone()));
    }

    let Some((instance, adapter)) = request_adapter().await else {
        #[cfg(feature = "observability")]
        tracing::warn!(
            target: "oniro::webgpu",
            backend = ?AutoGraphicsApi::backend(),
            "webgpu device unavailable: the compute backend exposes no adapter"
        );
        #[cfg(test)]
        instrument::body_completed();
        return Ok(None);
    };
    let capability = describe_adapter(&adapter);
    let ready = WebGpuReady::from(capability);

    #[cfg(target_arch = "wasm32")]
    {
        let adapter_name = ready.adapter_name.clone();
        let required_features = adapter
            .features()
            .difference(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS);
        let required_limits = adapter.limits();
        let requested = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("oniro resident WebGPU device"),
                required_features,
                required_limits,
                memory_hints: wgpu::MemoryHints::MemoryUsage,
                trace: wgpu::Trace::Off,
                // SAFETY: CubeCL's WGSL backend enables this token for passthrough shaders. Oniro
                // requests the identical feature set and hands the resulting device to that
                // backend.
                experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
            })
            .await
            .map_err(|error| {
                let error = WebGpuInitError::DeviceRequest {
                    adapter: adapter_name,
                    reason: error.to_string(),
                };
                #[cfg(feature = "observability")]
                tracing::warn!(
                    target: "oniro::webgpu",
                    error = %error,
                    "webgpu device unavailable"
                );
                error
            })?;
        let (device, queue) = requested;
        let health = Arc::new(DeviceHealth {
            failure: Mutex::new(None),
        });
        let uncaptured_health = health.clone();
        device.on_uncaptured_error(Arc::new(move |error| {
            record_device_failure(
                &uncaptured_health,
                format!("WebGPU uncaptured device error: {error}"),
            );
        }));
        let lost_health = health.clone();
        device.set_device_lost_callback(move |reason, message| {
            record_device_failure(
                &lost_health,
                format!("WebGPU device lost ({reason:?}): {message}"),
            );
        });
        let selector = init_device(
            WgpuSetup {
                instance,
                adapter,
                device,
                queue,
                backend: AutoGraphicsApi::backend(),
            },
            Default::default(),
        );
        let initialized = InitializedWebGpu {
            device: selector,
            ready: ready.clone(),
            health,
        };
        // The flight admits one driver, and INITIALIZED was checked before the first await. A
        // failed set would therefore indicate an internal protocol violation, not a recoverable
        // host error.
        if INITIALIZED.set(initialized).is_err() {
            let existing = INITIALIZED
                .get()
                .expect("initialized WebGPU state disappeared");
            #[cfg(test)]
            instrument::body_completed();
            return Ok(Some(existing.ready.clone()));
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        drop(adapter);
        drop(instance);
    }

    // The readiness half of the device signal. `is_software` is the field that turns a silent
    // "trains but the GPU is idle" run into an observable one; `adapter` is bounded by the host's
    // hardware, not by run length.
    #[cfg(feature = "observability")]
    tracing::info!(
        target: "oniro::webgpu",
        adapter = %ready.adapter_name,
        software = ready.is_software,
        max_buffer_size = ready.max_buffer_size,
        "webgpu device ready"
    );
    #[cfg(test)]
    instrument::body_completed();
    Ok(Some(ready))
}

#[cfg(test)]
mod probe_tests {
    use super::{WebGpuCapability, capability_from};

    #[must_use]
    fn classify(name: &str, device_type: wgpu::DeviceType) -> WebGpuCapability {
        let mut info = wgpu::AdapterInfo::new(device_type, wgpu::Backend::Vulkan);
        info.name = name.to_owned();
        let limits = wgpu::Limits {
            max_buffer_size: 1 << 30,
            max_storage_buffer_binding_size: 1 << 28,
            ..wgpu::Limits::downlevel_defaults()
        };
        capability_from(&info, &limits)
    }

    #[test]
    fn hardware_adapter_is_named_with_its_backend_and_keeps_its_limits() {
        assert_eq!(
            classify("NVIDIA GeForce RTX 4070", wgpu::DeviceType::DiscreteGpu),
            WebGpuCapability {
                adapter_name: "NVIDIA GeForce RTX 4070 (Vulkan)".to_owned(),
                is_software: false,
                max_buffer_size: 1 << 30,
                max_storage_buffer_binding_size: 1 << 28,
            }
        );
        assert!(
            !classify("Intel(R) Arc(TM) Graphics", wgpu::DeviceType::IntegratedGpu).is_software
        );
    }

    #[test]
    fn unnamed_adapter_falls_back_to_its_backend() {
        let info =
            wgpu::AdapterInfo::new(wgpu::DeviceType::DiscreteGpu, wgpu::Backend::BrowserWebGpu);
        let capability = capability_from(&info, &wgpu::Limits::downlevel_defaults());
        assert_eq!(capability.adapter_name, "BrowserWebGpu");
        assert!(!capability.is_software);
    }

    #[test]
    fn cpu_device_type_is_software_whatever_its_name() {
        assert!(classify("Some Adapter", wgpu::DeviceType::Cpu).is_software);
        assert!(classify("", wgpu::DeviceType::Cpu).is_software);
    }

    #[test]
    fn known_software_rasterizer_names_are_software_case_insensitively() {
        for name in [
            "SwiftShader Device (Subzero)",
            "llvmpipe (LLVM 17.0.6, 256 bits)",
            "LLVMPIPE",
            "Software Adapter",
            "Microsoft Basic Render Driver",
            "WARP",
        ] {
            let capability = classify(name, wgpu::DeviceType::IntegratedGpu);
            assert!(capability.is_software, "{name} must classify as software");
            assert_eq!(capability.adapter_name, format!("{name} (Vulkan)"));
        }
    }

    #[cfg(feature = "wedge")]
    #[test]
    fn readiness_token_carries_the_probed_capability() {
        let capability = classify("llvmpipe", wgpu::DeviceType::Cpu);
        let ready = super::WebGpuReady::from_capability(capability.clone());
        assert_eq!(
            (
                ready.adapter_name,
                ready.is_software,
                ready.max_buffer_size,
                ready.max_storage_buffer_binding_size
            ),
            (
                capability.adapter_name,
                capability.is_software,
                capability.max_buffer_size,
                capability.max_storage_buffer_binding_size
            )
        );
    }
}

/// Crate-private instrumentation seam for the overlap regression test: counters plus a hold-point
/// that let the test PROVE "one shared underlying initialization, completed before any caller
/// resolved" from a ledger instead of timing assumptions. Compiled only into this crate's own
/// unit-test build (`cfg(test)`); the production rlib (and therefore every integration test and
/// downstream consumer) never contains it.
#[cfg(all(test, feature = "wedge"))]
pub(crate) mod instrument {
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::task::Poll;
    use std::{future, thread};

    /// Times the underlying initialization BODY (adapter probe + wasm hand-off) was ENTERED.
    pub(crate) static BODY_RUNS: AtomicU32 = AtomicU32::new(0);
    /// Times that body ran to COMPLETION. Bumped BEFORE the result is published or returned, so
    /// a caller resolving while this counter recorded no completion is a false-readiness defect.
    pub(crate) static BODY_DONE: AtomicU32 = AtomicU32::new(0);
    /// Callers that PARKED on an already-in-flight initialization instead of starting their own.
    pub(crate) static FOLLOWERS_JOINED: AtomicU32 = AtomicU32::new(0);
    /// While `true`, [`body_entered`] parks its caller at the top of the body, holding the
    /// initialization provably IN FLIGHT while the test lines up an overlapping caller.
    pub(crate) static HOLD: AtomicBool = AtomicBool::new(false);
    /// Hold a polled driver in `Pending` so cancellation is deterministic and adapter-independent.
    pub(crate) static HOLD_ASYNC: AtomicBool = AtomicBool::new(false);
    /// Holds a driver's drop at the transition between result publication and slot release. The
    /// regression test reads the old flight at this exact interleaving.
    pub(crate) static HOLD_PUBLICATION_BOUNDARY: AtomicBool = AtomicBool::new(false);
    /// Confirms the driver reached [`publication_boundary`].
    pub(crate) static AT_PUBLICATION_BOUNDARY: AtomicBool = AtomicBool::new(false);

    /// Body entry: count the run, then park while the test holds the body open. The park is a
    /// yield-spin on [`HOLD`] — synchronization on a flag the test flips, not a sleep.
    pub(crate) async fn body_entered() {
        BODY_RUNS.fetch_add(1, Ordering::SeqCst);
        while HOLD.load(Ordering::SeqCst) {
            thread::yield_now();
        }
        future::poll_fn(|_| {
            if HOLD_ASYNC.load(Ordering::SeqCst) {
                Poll::Pending
            } else {
                Poll::Ready(())
            }
        })
        .await;
    }

    /// Body completion: bumped before the result is handed to ANY caller.
    pub(crate) fn body_completed() {
        BODY_DONE.fetch_add(1, Ordering::SeqCst);
    }

    /// A caller joined the in-flight initialization as a FOLLOWER (shared-state shape).
    pub(crate) fn follower_joined() {
        FOLLOWERS_JOINED.fetch_add(1, Ordering::SeqCst);
    }

    pub(crate) fn publication_boundary() {
        AT_PUBLICATION_BOUNDARY.store(true, Ordering::SeqCst);
        while HOLD_PUBLICATION_BOUNDARY.load(Ordering::SeqCst) {
            thread::yield_now();
        }
        AT_PUBLICATION_BOUNDARY.store(false, Ordering::SeqCst);
    }
}

#[cfg(all(test, feature = "wedge"))]
pub(crate) mod tests {
    use super::{
        DriverGuard, Flight, FlightOutcome, FlightState, IN_FLIGHT, WebGpuInitError, WebGpuReady,
        instrument, lock, try_init, try_lock,
    };
    use crate::test_serial::{SerialGuard, SerialLock};
    use std::future::Future;
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Mutex};
    use std::task::{Context, Poll, Waker};
    use std::thread;
    use std::time::{Duration, Instant};

    /// Native setup only probes the adapter, so it never returns a device-request error.
    fn ready() -> Option<WebGpuReady> {
        pollster::block_on(try_init()).expect("native setup only probes the adapter")
    }

    /// Serialize everything in a test binary that drives [`try_init`]: callers share the
    /// process-global [`instrument`] counters (and the in-flight state), so parallel execution
    /// would read each other's deltas. `wedge::test_webgpu_ready` takes this lock too.
    #[must_use]
    pub(crate) fn serial() -> SerialGuard {
        static SERIAL: SerialLock = SerialLock::new();
        SERIAL.lock()
    }

    /// Yield-spin until `pred` holds. Only POSITIVE events are waited on (events the code under
    /// test must produce on every correct or incorrect path this test exercises); the generous
    /// deadline exists so a defect fails loudly instead of hanging the suite. It is a liveness
    /// bail-out, not part of the correctness proof — that reads the [`instrument`] ledger, never
    /// the clock.
    fn wait_for(what: &str, pred: impl Fn() -> bool) {
        let deadline = Instant::now() + Duration::from_mins(1);
        while !pred() {
            assert!(Instant::now() < deadline, "gave up waiting for: {what}");
            thread::yield_now();
        }
    }

    /// Overlapping [`try_init`] callers must share ONE underlying initialization, receive the SAME
    /// result, and none may resolve before that shared initialization completed. Proven through
    /// the crate-private [`instrument`] seam (a run/completion ledger plus a hold-point), never
    /// timing: the test parks the first caller INSIDE the initialization body, so the second
    /// caller provably overlaps, then releases the hold and judges the ledger.
    #[test]
    fn overlapping_callers_share_one_init_and_none_resolves_early() {
        let _serial = serial();
        let runs0 = instrument::BODY_RUNS.load(Ordering::SeqCst);
        let done0 = instrument::BODY_DONE.load(Ordering::SeqCst);
        let followers0 = instrument::FOLLOWERS_JOINED.load(Ordering::SeqCst);

        // Park the first caller inside the initialization body, holding it provably in flight.
        instrument::HOLD.store(true, Ordering::SeqCst);
        let first = thread::spawn(|| {
            let result = ready();
            // Captured AT RESOLUTION: how many completed initializations this caller could see
            // the moment its readiness verdict existed.
            (result, instrument::BODY_DONE.load(Ordering::SeqCst))
        });
        wait_for("the first caller to enter the initialization body", || {
            instrument::BODY_RUNS.load(Ordering::SeqCst) == runs0 + 1
        });

        // Line up the second caller while the first is still mid-initialization.
        let second = thread::spawn(|| {
            let result = ready();
            (result, instrument::BODY_DONE.load(Ordering::SeqCst))
        });
        // The second caller parks on the in-flight initialization (FOLLOWERS_JOINED). Wait for
        // caller 2 to engage with try_init(), then release the hold.
        wait_for("the second caller to engage with try_init()", || {
            instrument::FOLLOWERS_JOINED.load(Ordering::SeqCst) == followers0 + 1
                || instrument::BODY_RUNS.load(Ordering::SeqCst) == runs0 + 2
        });
        instrument::HOLD.store(false, Ordering::SeqCst);

        let (a, a_done_at_resolve) = first.join().expect("first try_init() caller panicked");
        let (b, b_done_at_resolve) = second
            .join()
            .expect("overlapping try_init() caller panicked");

        // No caller resolved before the underlying initialization had completed at least once ...
        assert!(
            a_done_at_resolve > done0,
            "caller 1 resolved before any initialization completed"
        );
        assert!(
            b_done_at_resolve > done0,
            "caller 2 resolved before any initialization completed"
        );
        // ... and there was exactly ONE underlying initialization. Together with the two checks
        // above, that proves the one SHARED initialization completed BEFORE either caller
        // resolved, without a single timing assumption.
        assert_eq!(
            instrument::BODY_RUNS.load(Ordering::SeqCst) - runs0,
            1,
            "overlapping try_init() callers must share one in-flight initialization"
        );
        assert_eq!(
            instrument::BODY_DONE.load(Ordering::SeqCst) - done0,
            1,
            "the one shared initialization must complete exactly once"
        );

        // Both callers received the SAME result.
        match (&a, &b) {
            (None, None) => {}
            (Some(x), Some(y)) => {
                assert_eq!(
                    x.adapter_name, y.adapter_name,
                    "adapter identity must be shared"
                );
                assert_eq!(
                    x.is_software, y.is_software,
                    "software verdict must be shared"
                );
                assert_eq!(
                    x.max_buffer_size, y.max_buffer_size,
                    "limits must be shared"
                );
                assert_eq!(
                    x.max_storage_buffer_binding_size, y.max_storage_buffer_binding_size,
                    "limits must be shared"
                );
            }
            _ => panic!(
                "overlapping callers got different readiness verdicts: {} vs {}",
                a.is_some(),
                b.is_some()
            ),
        }
    }

    /// At the one release interleaving, the old flight must already contain its outcome.
    /// Otherwise a new caller can observe an empty global slot while followers still see an
    /// unpublished old flight and open a second concurrent initialization.
    #[test]
    fn flight_outcome_is_published_before_ownership_is_released() {
        let _serial = serial();
        let flight = Arc::new(Flight {
            state: Mutex::new(FlightState {
                outcome: None,
                wakers: Vec::new(),
            }),
        });
        *lock(&IN_FLIGHT, "in-flight registry") = Some(flight.clone());
        instrument::HOLD_PUBLICATION_BOUNDARY.store(true, Ordering::SeqCst);
        let driver = DriverGuard {
            flight: flight.clone(),
            published: Some(FlightOutcome::Done(Ok(None))),
        };
        let dropping = thread::spawn(move || drop(driver));
        wait_for("driver publication boundary", || {
            instrument::AT_PUBLICATION_BOUNDARY.load(Ordering::SeqCst)
        });
        let published_at_release = lock(&flight.state, "in-flight state").outcome.is_some();
        instrument::HOLD_PUBLICATION_BOUNDARY.store(false, Ordering::SeqCst);
        dropping.join().expect("driver drop panicked");
        assert!(
            published_at_release,
            "the flight outcome must be visible before IN_FLIGHT ownership is released"
        );
        assert!(lock(&IN_FLIGHT, "in-flight registry").is_none());
    }

    /// Cancelling the driver publishes only abandonment. A later call must execute a new body;
    /// it cannot inherit a pre-await completion claim and mint false readiness.
    #[test]
    fn cancelled_driver_is_abandoned_and_a_later_call_retries_the_whole_body() {
        let _serial = serial();
        assert!(lock(&IN_FLIGHT, "in-flight registry").is_none());
        let runs0 = instrument::BODY_RUNS.load(Ordering::SeqCst);
        let done0 = instrument::BODY_DONE.load(Ordering::SeqCst);
        instrument::HOLD_ASYNC.store(true, Ordering::SeqCst);

        let mut driver = Box::pin(try_init());
        let mut context = Context::from_waker(Waker::noop());
        assert!(matches!(driver.as_mut().poll(&mut context), Poll::Pending));
        let abandoned = lock(&IN_FLIGHT, "in-flight registry")
            .as_ref()
            .expect("driver must own an in-flight transaction")
            .clone();
        drop(driver);

        assert!(lock(&IN_FLIGHT, "in-flight registry").is_none());
        assert!(matches!(
            &lock(&abandoned.state, "in-flight state").outcome,
            Some(FlightOutcome::Abandoned)
        ));
        assert_eq!(instrument::BODY_RUNS.load(Ordering::SeqCst), runs0 + 1);
        assert_eq!(instrument::BODY_DONE.load(Ordering::SeqCst), done0);

        instrument::HOLD_ASYNC.store(false, Ordering::SeqCst);
        let _ = pollster::block_on(try_init());
        assert_eq!(instrument::BODY_RUNS.load(Ordering::SeqCst), runs0 + 2);
        assert_eq!(instrument::BODY_DONE.load(Ordering::SeqCst), done0 + 1);
    }

    #[test]
    fn device_request_failure_is_typed() {
        let error = WebGpuInitError::DeviceRequest {
            adapter: "adapter".to_string(),
            reason: "request rejected".to_string(),
        };
        assert_eq!(
            error.to_string(),
            "WebGPU device request failed for adapter: request rejected"
        );
    }

    #[test]
    fn poisoned_lifecycle_lock_is_a_typed_error() {
        let mutex = Arc::new(Mutex::new(()));
        let holder = Arc::clone(&mutex);
        let panicked = thread::spawn(move || {
            let _guard = holder.lock().expect("test lock before poison");
            panic!("poison WebGPU lifecycle lock");
        })
        .join();
        assert!(
            panicked.is_err(),
            "holder thread must panic while holding lock"
        );

        let error = try_lock(&mutex, "test lifecycle").expect_err("poison must be terminal");
        assert_eq!(
            error.to_string(),
            "WebGPU device request failed for test lifecycle: test lifecycle mutex poisoned: thread panicked while holding it"
        );

        let holder = Arc::clone(&mutex);
        assert!(
            thread::spawn(move || {
                let _guard = lock(&holder, "test lifecycle");
            })
            .join()
            .is_err(),
            "infallible lock access must panic on poisoned state"
        );
    }

    #[test]
    fn cancellation_sensitive_claim_before_await_path_is_absent() {
        let source = include_str!("webgpu.rs");
        assert!(!source.contains(&["static ", "HANDED_OFF"].concat()));
        assert!(!source.contains(&["init_setup_async", "::<"].concat()));
    }

    /// The graceful contract: [`try_init`] COMPLETES without panicking, whatever the adapter
    /// situation. It returns `None` on a machine with no WebGPU/Vulkan adapter (headless CI — the
    /// browser's no-WebGPU case) and `Some` where one exists (a GPU dev box). Either is fine; a
    /// PANIC would break the browser's CPU-tier fallback. Run natively; `pollster` drives the
    /// future since this native test has no async runtime.
    ///
    /// The SECOND call is the regression guard: this test shares its lib-test binary with
    /// `wedge::*`'s `test_webgpu_ready()` under `--features wedge`, and with every CPU-tier
    /// trainer test in any `--features gpu` build (where `device()` is Wgpu over the same default
    /// device), so repeated calls must not panic on duplicate initialization.
    #[test]
    fn try_init_is_graceful_and_repeatable() {
        let _serial = serial();
        // The point is that we got HERE (no panic). `is_some()` is adapter-dependent; assert only
        // the well-formedness of the Option — both arms satisfy the "never panic" contract.
        let first = ready().is_some();
        let again = ready();
        assert_eq!(
            again.is_some(),
            first,
            "try_init must be repeatable: the second call sees the same adapter, never a panic"
        );
    }
}
