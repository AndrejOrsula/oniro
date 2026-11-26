//! `train` blocks for as long as the run takes, so it MUST hand the GIL back for the duration — while
//! it is held, no other Python thread can execute a single bytecode, so a caller's progress printer,
//! logging handler or UI loop is frozen for the whole (potentially multi-minute) run.
//!
//! This test has its own binary: the check below concludes "the GIL was
//! released" from a second thread getting in, and ANY other test sharing the binary would release the
//! GIL too (merely creating a module runs Python code and yields), which would make the probe pass
//! vacuously. One test per process keeps this thread the only other GIL holder.

#[cfg(feature = "auto-initialize")]
use std::time::Duration;
#[cfg(feature = "auto-initialize")]
use std::{env, fs, process, thread};
/// Park a second thread inside `Python::attach` while this thread holds the GIL, then call `train`:
/// the parked thread can only proceed if the GIL is genuinely handed back mid-call. The flag is read
/// while this thread holds the GIL again, so a thread that only gets in AFTER `train` returned cannot
/// flip it — the check is a before/after fact, not a timing race. The module and the `train` attribute
/// are looked up BEFORE the probe starts, because building a module yields the GIL by itself and would
/// otherwise flip the flag before the call under test even begins.
#[cfg(feature = "auto-initialize")]
#[test]
fn train_releases_the_gil_while_the_run_blocks() {
    use pyo3::types::PyAnyMethods;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, mpsc};

    // A real but tiny REINFORCE/cartpole run (as in tests/test_oniro.py): 3 updates keep the test
    // cheap (tens of milliseconds) while leaving the released-GIL window orders of magnitude longer
    // than the hand-off a parked thread needs. The trainer is always compiled in — the `oniro`
    // dependency edge requests its default `gymnasium` feature — so this is the same path a user's
    // `oniro.train(...)` takes.
    let run_root = env::temp_dir().join(format!("oniro_py_gil_probe_{}", process::id()));
    let config_toml = format!(
        "[run]\nroot = {run_root:?}\nslug = \"gil-probe\"\nsteps = 3\nseed = 0\n\n\
         [train]\nalgo = \"reinforce\"\nenv = \"cartpole\"\n"
    );

    pyo3::Python::initialize();
    let attached_during_run = Arc::new(AtomicBool::new(false));
    pyo3::Python::attach(|py| {
        let module = pyo3::wrap_pymodule!(_oniro::_oniro)(py);
        let train = module.bind(py).getattr("train").expect("getattr succeeds");

        let flag = Arc::clone(&attached_during_run);
        let (ready_tx, ready_rx) = mpsc::channel();
        let probe = thread::spawn(move || {
            ready_tx.send(()).expect("the receiver is alive");
            pyo3::Python::attach(|_| flag.store(true, Ordering::SeqCst));
        });
        // Wait until the probe is about to attach, then give it a moment to actually block on the GIL
        // this thread holds — so a `false` below can only mean "the GIL was never released".
        ready_rx.recv().expect("the sender is alive");
        thread::sleep(Duration::from_millis(50));
        assert!(
            !attached_during_run.load(Ordering::SeqCst),
            "probe attached while this thread holds the GIL — the probe itself is broken"
        );

        let result = train.call1((config_toml,)).expect("call1 succeeds");
        assert!(
            attached_during_run.load(Ordering::SeqCst),
            "train() never released the GIL — no other Python thread could run during the run"
        );
        assert!(result.contains("run_dir").expect("contains succeeds"));
        probe.join().expect("the thread does not panic");
    });
    let _ = fs::remove_dir_all(&run_root);
}
