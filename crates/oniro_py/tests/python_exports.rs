//! Check the compiled module from Rust: build `oniro._oniro` inside an EMBEDDED interpreter and
//! call it. The crate is linked as an `rlib` here (see Cargo.toml `[lib]`), and the pymodule entry
//! point is `_oniro::_oniro` — the lib name doubles as the extern crate name. The tests need the
//! `auto-initialize` feature, which starts the embedded interpreter.
//!
//! Everything here is cheap: read-only metadata, one training call that fails before it can create
//! anything, and one short train -> resume -> evaluate chain that writes into a temporary
//! directory it removes. The two expensive/hostile probes live in their own test binaries for
//! reasons documented there: `gil_release.rs` (needs to be the only other GIL holder) and
//! `interrupt.rs` (trips the interpreter's SIGINT flag).

#[cfg(feature = "auto-initialize")]
use pyo3::exceptions::{PyKeyboardInterrupt, PyRuntimeError};
#[cfg(feature = "auto-initialize")]
use std::{env, fs, process};
#[cfg(feature = "auto-initialize")]
static PY_TRAIN_GUARD: test_serial::SerialLock = test_serial::SerialLock::new();

#[cfg(feature = "auto-initialize")]
#[must_use]
fn py_train_guard() -> test_serial::SerialGuard {
    PY_TRAIN_GUARD.lock()
}

/// The JSON form of a value the module returned, written by Python's own `json` module.
#[cfg(feature = "auto-initialize")]
#[must_use]
fn json_of(value: &pyo3::Bound<'_, pyo3::PyAny>) -> serde_json::Value {
    use pyo3::types::PyAnyMethods;
    let text: String = value
        .py()
        .import("json")
        .expect("import succeeds")
        .call_method1("dumps", (value,))
        .expect("the module returns JSON-compatible objects")
        .extract()
        .expect("dumps returns a str");
    serde_json::from_str(&text).expect("from_str succeeds")
}

#[cfg(feature = "auto-initialize")]
mod test_serial {
    //! A test serialization lock that a failing test cannot poison.

    use std::sync::{Condvar, Mutex};

    pub(crate) struct SerialLock {
        busy: Mutex<bool>,
        free: Condvar,
    }

    impl SerialLock {
        pub(crate) const fn new() -> Self {
            Self {
                busy: Mutex::new(false),
                free: Condvar::new(),
            }
        }

        #[must_use]
        pub(crate) fn lock(&'static self) -> SerialGuard {
            let busy = self
                .busy
                .lock()
                .expect("serial lock poisoned: it is never held across a test");
            let mut busy = self
                .free
                .wait_while(busy, |busy| *busy)
                .expect("serial lock poisoned: it is never held across a test");
            *busy = true;
            SerialGuard { lock: self }
        }
    }

    impl Default for SerialLock {
        fn default() -> Self {
            Self::new()
        }
    }

    pub(crate) struct SerialGuard {
        lock: &'static SerialLock,
    }

    impl Drop for SerialGuard {
        fn drop(&mut self) {
            let mut busy = self
                .lock
                .busy
                .lock()
                .expect("serial lock poisoned: it is never held across a test");
            *busy = false;
            self.lock.free.notify_one();
        }
    }
}

#[cfg(feature = "auto-initialize")]
#[test]
fn python_extension_exports_rust_core_helpers() {
    use pyo3::types::PyAnyMethods;

    pyo3::Python::initialize();
    pyo3::Python::attach(|py| {
        let module = pyo3::wrap_pymodule!(_oniro::_oniro)(py);
        let module = module.bind(py);
        assert!(module.hasattr("__version__").expect("hasattr succeeds"));
        assert!(
            module
                .hasattr("default_config_toml")
                .expect("hasattr succeeds")
        );

        let config = module
            .getattr("default_config_toml")
            .expect("getattr succeeds")
            .call0()
            .expect("call0 succeeds")
            .extract::<String>()
            .expect("extract succeeds");
        assert!(config.contains("[run]"));
    });
}

/// Python metadata fixture: the metadata Python sees is the registry's typed capability source,
/// serialized verbatim — sorted family inventory carrying browser applicability/default fields,
/// and env records carrying dimensions + solved bars. The native `capability_matrix.rs` fixture
/// pins the values; this pins that Python serves the same source.
#[cfg(feature = "auto-initialize")]
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "checks sorted algorithm and environment capability metadata"
)]
fn python_metadata_serves_the_sorted_capability_source() {
    use pyo3::types::PyAnyMethods;

    pyo3::Python::initialize();
    pyo3::Python::attach(|py| {
        let module = pyo3::wrap_pymodule!(_oniro::_oniro)(py);
        let module = module.bind(py);

        let algos = json_of(
            &module
                .getattr("algos")
                .expect("getattr succeeds")
                .call0()
                .expect("call0 succeeds"),
        );
        let names: Vec<&str> = algos
            .as_array()
            .expect("the value is an array")
            .iter()
            .map(|a| a["name"].as_str().expect("the value is a string"))
            .collect();
        assert_eq!(
            names,
            [
                "dqn",
                "dreamer",
                "ppo",
                "q_learning",
                "reinforce",
                "sac",
                "tdmpc2"
            ],
            "algos must serve the sorted family inventory"
        );
        for algo in algos.as_array().expect("the value is an array") {
            for field in [
                "supports",
                "compiled_supports",
                "pixel_supports",
                "compiled_pixel_supports",
                "web_spaces",
                "config_sections",
                "browser_cpu_default_iterations",
                "browser_cpu_default_num_envs",
                "browser_cpu_max_num_envs",
                "browser_resident_default_iterations",
                "resident_browser_cells",
            ] {
                assert!(
                    !algo[field].is_null(),
                    "{}: field {field:?} missing from the capability record",
                    algo["name"]
                );
            }
        }
        let q_learning = algos
            .as_array()
            .expect("the value is an array")
            .iter()
            .find(|algo| algo["name"] == "q_learning")
            .expect("q_learning family present");
        assert_eq!(
            q_learning["allowed_environments"],
            serde_json::json!(["taxi"])
        );
        assert_eq!(
            q_learning["supports"],
            serde_json::json!([["discrete", "cpu"]])
        );
        assert_eq!(q_learning["web_enabled"], false);
        assert_eq!(
            q_learning["config_sections"],
            serde_json::json!(["q_learning"])
        );
        let dqn = algos
            .as_array()
            .expect("the value is an array")
            .iter()
            .find(|algo| algo["name"] == "dqn")
            .expect("dqn family present");
        assert_eq!(dqn["supports"], serde_json::json!([["discrete", "gpu"]]));
        assert_eq!(
            dqn["compiled_supports"],
            serde_json::json!([]),
            "the Python extension is built without wedge, so static DQN support is not executable"
        );
        assert_eq!(
            dqn["pixel_supports"],
            serde_json::json!([["discrete", "gpu"]])
        );
        assert_eq!(dqn["compiled_pixel_supports"], serde_json::json!([]));

        let envs = json_of(
            &module
                .getattr("envs")
                .expect("getattr succeeds")
                .call0()
                .expect("call0 succeeds"),
        );
        let cartpole = envs
            .as_array()
            .expect("the value is an array")
            .iter()
            .find(|e| e["name"] == "cartpole")
            .expect("cartpole present");
        assert_eq!(cartpole["obs_dim"], 4);
        assert_eq!(cartpole["action_dim"], 2);
        assert_eq!(cartpole["solved_threshold"], 475.0);
    });
}

/// The compiled module's `schemas` must carry the `dqn` and `q_learning` sections, and `algos`
/// must declare their `config_sections` ownership. This binary builds with DEFAULT
/// features plus `auto-initialize` (no `wedge`), so it also pins that describing a section never
/// requires the feature that runs it. The pydantic-model leg lives in `tests/test_oniro.py`.
#[cfg(feature = "auto-initialize")]
#[test]
fn python_config_schemas_carry_dqn_and_q_learning_sections() {
    use pyo3::types::PyAnyMethods;

    pyo3::Python::initialize();
    pyo3::Python::attach(|py| {
        let module = pyo3::wrap_pymodule!(_oniro::_oniro)(py);
        let module = module.bind(py);

        let schemas = json_of(
            &module
                .getattr("schemas")
                .expect("getattr succeeds")
                .call0()
                .expect("call0 succeeds"),
        );
        let dqn = &schemas["dqn"];
        assert!(
            dqn.is_object(),
            "schemas must carry a dqn section without the wedge feature"
        );
        let mut fields: Vec<&str> = dqn["properties"]
            .as_object()
            .expect("dqn schema has properties")
            .keys()
            .map(String::as_str)
            .collect();
        fields.sort_unstable();
        assert_eq!(
            fields,
            [
                "batch_size",
                "collect_steps",
                "epsilon",
                "eval_every",
                "eval_num_envs",
                "eval_steps",
                "replay_cap",
                "target_update_every",
                "updates_per_iter",
            ],
            "the dqn section serves exactly the nine resident knobs"
        );

        let algos = json_of(
            &module
                .getattr("algos")
                .expect("getattr succeeds")
                .call0()
                .expect("call0 succeeds"),
        );
        let dqn_algo = algos
            .as_array()
            .expect("the value is an array")
            .iter()
            .find(|a| a["name"] == "dqn")
            .expect("dqn family present");
        assert_eq!(
            dqn_algo["config_sections"],
            serde_json::json!(["dqn"]),
            "the registry must declare dqn's section ownership to Python"
        );

        let q_learning = &schemas["q_learning"];
        assert!(
            q_learning.is_object(),
            "schemas must carry q_learning without the wedge feature"
        );
        let q_learning_algo = algos
            .as_array()
            .expect("the value is an array")
            .iter()
            .find(|algo| algo["name"] == "q_learning")
            .expect("q_learning family present");
        assert_eq!(
            q_learning_algo["config_sections"],
            serde_json::json!(["q_learning"]),
            "the registry must declare q_learning's section ownership to Python"
        );
    });
}

/// The FAILURE arm of `train`'s three-way outcome: an ordinary training failure reaches Python as
/// `oniro.OniroError` (a `RuntimeError` subclass), carrying the core error's message unchanged and
/// its `kind`/`phase`.
///
/// The other two arms already had fixtures: `gil_release.rs` pins completion (the run result
/// comes back) and `interrupt.rs` pins cancellation (`KeyboardInterrupt`, explicitly "not the generic
/// `RuntimeError`"). This is the third, and together they are why the core's crate-private `RunOutcome`
/// needs no Python-visible form: the outcome is fully determined by the exception TYPE (see the
/// decision recorded on `train` in `src/lib.rs`). It therefore also asserts what the failure is NOT —
/// a failure that arrived as `KeyboardInterrupt` would mean the interrupt slot had leaked into a run
/// nobody cancelled.
///
/// The failure is deliberately POST-validation: `[run] root` points at a regular FILE, which
/// `RunConfig::from_toml_str` accepts (nothing validates the root) and the run-directory claim then
/// rejects — before any environment, model, or training work. That is what makes this exercise
/// `run_detached`'s error arm, where a stashed interrupt would otherwise take precedence. This is
/// not the config-parse `map_err(to_py)` in front of it; and it costs milliseconds and writes nothing.
///
/// The expected message is taken from the core rather than spelled out here, so the assertion pins
/// "Python reports exactly what the core said" instead of one platform's `errno` text.
#[cfg(feature = "auto-initialize")]
#[test]
fn train_surfaces_an_ordinary_failure_as_runtime_error_carrying_the_core_message() {
    use pyo3::types::PyAnyMethods;

    let _guard = py_train_guard();

    let blocker = env::temp_dir().join(format!("oniro_py_unclaimable_root_{}", process::id()));
    fs::write(
        &blocker,
        b"a regular file, so no run directory can be claimed under it",
    )
    .expect("create the blocking file");
    let config_toml = format!(
        "[run]\nroot = {blocker:?}\nslug = \"failure-probe\"\nsteps = 3\nseed = 0\n\n\
         [train]\nalgo = \"reinforce\"\nenv = \"cartpole\"\n"
    );

    let config = oniro_core::RunConfig::from_toml_str(&config_toml)
        .expect("an unclaimable run root is still a VALID config — the claim is what rejects it");
    let core_message = oniro_core::run_training(&config)
        .map(|_| ())
        .expect_err("claiming a run directory under a regular file must fail")
        .to_string();

    pyo3::Python::initialize();
    pyo3::Python::attach(|py| {
        let module = pyo3::wrap_pymodule!(_oniro::_oniro)(py);
        let train = module.bind(py).getattr("train").expect("getattr succeeds");

        let err = train
            .call1((config_toml,))
            .expect_err("the run cannot claim its directory, so train() must raise");
        assert!(
            err.is_instance_of::<PyRuntimeError>(py),
            "a training failure must surface as RuntimeError — got {err}"
        );
        assert!(
            !err.is_instance_of::<PyKeyboardInterrupt>(py),
            "nothing cancelled this run; a KeyboardInterrupt here would mean the stashed-interrupt \
             slot leaked into an ordinary failure — got {err}"
        );
        let message: String = err
            .value(py)
            .str()
            .expect("the exception renders")
            .extract()
            .expect("str() is a Python str");
        assert_eq!(
            message, core_message,
            "the RuntimeError must carry the core error's own message, not a rewritten one"
        );
        assert!(
            err.is_instance_of::<_oniro::OniroError>(py),
            "a training failure must surface as oniro.OniroError — got {err}"
        );
        let value = err.value(py);
        let kind: String = value
            .getattr("kind")
            .expect("getattr succeeds")
            .extract()
            .expect("extract succeeds");
        let phase: Option<String> = value
            .getattr("phase")
            .expect("getattr succeeds")
            .extract()
            .expect("extract succeeds");
        assert_eq!(
            (kind.as_str(), phase),
            ("io", None),
            "claiming under a regular file is an untagged I/O failure — got {err}"
        );
    });
    let _ = fs::remove_file(&blocker);
}

/// Exercise the module's `train` -> `train(resume_from=...)` -> `evaluate` chain end to end.
///
/// The assertions are the ones a caller depends on and a refactor could quietly break: a resume
/// lands in its OWN run directory (never writing back into the one it read), the resumed run's
/// metadata names the ancestor it warm-started from, and `evaluate` reports exactly the requested
/// number of episodes for the algo/env the run recorded, under the requested seed. Paths are passed
/// as `pathlib.Path` objects. `evaluate`'s failure arm is
/// asserted alongside, because it has only two (there is no cancellation) and a caller
/// distinguishes them by exception type alone.
#[cfg(feature = "auto-initialize")]
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one sequential scenario; each expectation states its reason on its own line"
)]
fn train_resume_and_evaluate_chain_through_the_module() {
    use pyo3::types::{PyAnyMethods, PyDict, PyDictMethods};

    let _guard = py_train_guard();

    let root = env::temp_dir().join(format!("oniro_py_resume_chain_{}", process::id()));
    let config = |slug: &str, steps: u64| {
        format!(
            "[run]\nroot = {root:?}\nslug = {slug:?}\nsteps = {steps}\nseed = 0\n\n\
             [train]\nalgo = \"reinforce\"\nenv = \"cartpole\"\n"
        )
    };

    pyo3::Python::initialize();
    pyo3::Python::attach(|py| {
        let module = pyo3::wrap_pymodule!(_oniro::_oniro)(py);
        let module = module.bind(py);
        let path = py
            .import("pathlib")
            .expect("import succeeds")
            .getattr("Path")
            .expect("getattr succeeds");

        let base = json_of(
            &module
                .getattr("train")
                .expect("getattr succeeds")
                .call1((config("base", 3),))
                .expect("the base run trains"),
        );
        let base_dir = base["run_dir"]
            .as_str()
            .expect("run_dir is a path")
            .to_string();
        assert_eq!(base["steps"], 3);

        let resume = PyDict::new(py);
        resume
            .set_item(
                "resume_from",
                path.call1((base_dir.as_str(),)).expect("call1 succeeds"),
            )
            .expect("set_item succeeds");
        let resumed = json_of(
            &module
                .getattr("train")
                .expect("getattr succeeds")
                .call((config("resumed", 2),), Some(&resume))
                .expect("the resume warm-starts from the base run"),
        );
        let resumed_dir = resumed["run_dir"].as_str().expect("run_dir is a path");
        assert_ne!(
            resumed_dir, base_dir,
            "a resume must claim its own run directory, not write back into the one it read"
        );
        assert_eq!(resumed["steps"], 2);

        // The run metadata records provenance.
        let meta: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(
                resumed["run_metadata_path"]
                    .as_str()
                    .expect("the value is a string"),
            )
            .expect("the resumed run wrote its metadata"),
        )
        .expect("from_str succeeds");
        assert_eq!(
            meta["resumed_from"].as_str(),
            Some(base_dir.as_str()),
            "the resumed run's metadata must name the run it warm-started from"
        );

        let seed = PyDict::new(py);
        seed.set_item("seed", 3).expect("set_item succeeds");
        let report = json_of(
            &module
                .getattr("evaluate")
                .expect("getattr succeeds")
                .call(
                    (path.call1((resumed_dir,)).expect("call1 succeeds"), 2usize),
                    Some(&seed),
                )
                .expect("the resumed run evaluates"),
        );
        assert_eq!(report["algo"], "reinforce");
        assert_eq!(report["env"], "cartpole");
        assert_eq!(report["episodes"], 2);
        assert_eq!(
            report["returns"].as_array().map(Vec::len),
            Some(2),
            "evaluate must report exactly the episodes it was asked for"
        );
        assert_eq!(
            report["evaluation_seed"], 3,
            "the seed replaces the recorded one"
        );

        // `evaluate`'s other arm: no run there, so a `RuntimeError` rather than an empty report.
        let err = module
            .getattr("evaluate")
            .expect("getattr succeeds")
            .call1((
                root.join("nonesuch")
                    .to_str()
                    .expect("the path is valid UTF-8"),
                1usize,
            ))
            .expect_err("evaluating a directory that holds no run must raise");
        assert!(
            err.is_instance_of::<PyRuntimeError>(py),
            "a failed evaluation must surface as RuntimeError — got {err}"
        );
        assert!(
            err.is_instance_of::<_oniro::OniroError>(py),
            "a failed evaluation must surface as oniro.OniroError — got {err}"
        );
        let value = err.value(py);
        let kind: String = value
            .getattr("kind")
            .expect("getattr succeeds")
            .extract()
            .expect("extract succeeds");
        let phase: Option<String> = value
            .getattr("phase")
            .expect("getattr succeeds")
            .extract()
            .expect("extract succeeds");
        assert_eq!(
            (kind.as_str(), phase),
            ("artifact_compatibility", None),
            "a directory that holds no run fails artifact verification — got {err}"
        );
    });
    let _ = fs::remove_dir_all(&root);
}
