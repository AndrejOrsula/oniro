//! `train` releases the GIL for the whole run (see `gil_release.rs`), and that is exactly what makes
//! Ctrl-C undeliverable: CPython dispatches signal handlers between bytecodes on the MAIN thread, and
//! the main thread is inside Rust for the duration. So the run has to poll for signals itself — this
//! is the proof that it does, i.e. that a `KeyboardInterrupt` reaches the caller DURING the run
//! rather than after it.
//!
//! This test has its own binary, like `gil_release.rs` is: the check below trips
//! the interpreter's SIGINT flag and expects the very next `oniro` call to consume it, so any other
//! test sharing this process could either eat the flag first or be killed by one it never set.

#[cfg(feature = "auto-initialize")]
use pyo3::exceptions::PyKeyboardInterrupt;
#[cfg(feature = "auto-initialize")]
use pyo3::ffi::PyErr_SetInterrupt;
#[cfg(feature = "auto-initialize")]
use std::{env, fs, process};
/// Trip SIGINT the way CPython's own `_thread.interrupt_main` does, then run a training config that
/// would otherwise complete, and require the call to raise `KeyboardInterrupt`.
///
/// `PyErr_SetInterrupt` rather than a real `kill(SIGINT)`: pyo3 initializes the interpreter WITHOUT
/// installing the C-level SIGINT handler, so an actual signal would terminate the test process
/// instead of being queued. It does mean the Python-level handler has to be installed by hand first
/// — `PyErr_CheckSignals` skips a signal whose handler is still the `SIG_DFL` sentinel — which is
/// what the `signal.signal(...)` line below is for.
///
/// The run is deliberately long enough (200 REINFORCE updates) that finishing it would take orders of
/// magnitude longer than aborting at the first iteration: a run that never polled for signals would
/// return a complete run result and surface the interrupt only afterwards.
#[cfg(feature = "auto-initialize")]
#[test]
fn train_raises_keyboard_interrupt_from_inside_the_run() {
    use pyo3::types::PyAnyMethods;

    let run_root = env::temp_dir().join(format!("oniro_py_interrupt_{}", process::id()));
    let config_toml = format!(
        "[run]\nroot = {run_root:?}\nslug = \"interrupt-probe\"\nsteps = 200\nseed = 0\n\n\
         [train]\nalgo = \"reinforce\"\nenv = \"cartpole\"\n"
    );

    pyo3::Python::initialize();
    pyo3::Python::attach(|py| {
        // Make SIGINT a PYTHON-level handler again (see the doc comment): with only the `SIG_DFL`
        // sentinel installed, `PyErr_CheckSignals` would silently skip the tripped signal and the
        // test would prove nothing.
        py.run(
            c"import signal; signal.signal(signal.SIGINT, signal.default_int_handler)",
            None,
            None,
        )
        .expect("install the Python-level SIGINT handler");

        let module = pyo3::wrap_pymodule!(_oniro::_oniro)(py);
        let train = module.bind(py).getattr("train").expect("getattr succeeds");

        // SAFETY: `PyErr_SetInterrupt` is the documented C API for simulating a SIGINT; it only sets
        // the interpreter's tripped-signal flag and is called here with the GIL held.
        unsafe { PyErr_SetInterrupt() };

        let err = train
            .call1((config_toml,))
            .expect_err("a tripped SIGINT must abort the run, not be queued until it finishes");
        assert!(
            err.is_instance_of::<PyKeyboardInterrupt>(py),
            "the interrupt must surface as KeyboardInterrupt, not as the generic RuntimeError \
             every other Rust error maps to — got {err}"
        );
    });
    let _ = fs::remove_dir_all(&run_root);
}
