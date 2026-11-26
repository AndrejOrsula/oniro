//! Python bindings for Oniro registries, schemas, training, and evaluation.

use std::cell::Cell;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use pyo3::PyTypeCheck;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::{
    Bound, FromPyObject, PyAnyMethods, PyErr, PyModule, PyModuleMethods, PyResult, Python,
    pyfunction, pymodule, wrap_pyfunction,
};
use pyo3::types::{PyDict, PyDictMethods, PyList};
use std::collections::BTreeMap;
use std::fmt::Display;

/// How often training checks Python signals while the calling thread runs without the GIL.
const SIGNAL_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Return the default run config as editable TOML.
#[pyfunction]
fn default_config_toml() -> PyResult<String> {
    oniro_core::RunConfig::default()
        .to_toml_string()
        .map_err(to_py)
}

/// Return sorted algorithms, config sections, and build capabilities.
#[pyfunction]
fn algos(py: Python<'_>) -> PyResult<Bound<'_, PyList>> {
    loads(py, serde_json::to_string(&oniro_core::list_algos()))
}

/// Return supported environments.
#[pyfunction]
fn envs(py: Python<'_>) -> PyResult<Bound<'_, PyList>> {
    loads(py, serde_json::to_string(&oniro_core::list_envs()))
}

/// Return JSON Schemas keyed by config section.
#[pyfunction]
fn schemas(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let map: BTreeMap<_, _> = oniro_core::config_schemas()
        .into_iter()
        .map(|section| (section.name, section.schema))
        .collect();
    loads(py, serde_json::to_string(&map))
}

/// Check whether an algorithm, environment and pixel-mode combination is supported.
#[pyfunction]
fn can_run(algo: &str, env: &str, pixel: bool) -> bool {
    oniro_core::can_run(algo, env, pixel)
}

/// Load the JSON form of a core value as Python objects of type `T`.
fn loads<T: PyTypeCheck>(
    py: Python<'_>,
    json: serde_json::Result<String>,
) -> PyResult<Bound<'_, T>> {
    let text = json.map_err(to_py)?;
    Ok(py
        .import("json")?
        .call_method1("loads", (text,))?
        .cast_into::<T>()?)
}

/// A run config as TOML text or as a dict of config sections.
#[derive(FromPyObject)]
enum ConfigInput<'py> {
    #[pyo3(annotation = "str")]
    Toml(String),
    #[pyo3(annotation = "dict")]
    Sections(Bound<'py, PyDict>),
}

impl ConfigInput<'_> {
    /// Decode the config strictly: unknown keys and mistyped values fail as they do in TOML.
    /// A dict travels as JSON; NaN and infinity are refused rather than encoded.
    fn decode(self) -> PyResult<oniro_core::RunConfig> {
        match self {
            Self::Toml(text) => oniro_core::RunConfig::from_toml_str(&text).map_err(to_py),
            Self::Sections(sections) => {
                let py = sections.py();
                let options = PyDict::new(py);
                options.set_item("allow_nan", false)?;
                options.set_item("default", py.import("os")?.getattr("fspath")?)?;
                let text: String = py
                    .import("json")?
                    .call_method("dumps", (sections,), Some(&options))?
                    .extract()?;
                // Decoding through a value keeps JSON line and column numbers out of messages.
                serde_json::from_str::<serde_json::Value>(&text)
                    .and_then(serde_json::from_value)
                    .map_err(|error| to_py(oniro_core::OniroError::Json(error)))
            }
        }
    }
}

/// Run training without the GIL and check Python signals at iteration boundaries.
fn run_detached(
    py: Python<'_>,
    config: oniro_core::RunConfig,
    resume_from: Option<PathBuf>,
) -> PyResult<Bound<'_, PyDict>> {
    let interrupt: Arc<Mutex<Option<PyErr>>> = Arc::new(Mutex::new(None));
    let raised = Arc::clone(&interrupt);
    let result = py.detach(move || {
        // Check on the first iteration so an earlier Ctrl-C is not delayed by the poll interval.
        let last_poll: Cell<Option<Instant>> = Cell::new(None);
        oniro_core::run_training_interruptible(
            &config,
            resume_from.as_deref(),
            Box::new(move |iteration| {
                if last_poll
                    .get()
                    .is_some_and(|at| at.elapsed() < SIGNAL_POLL_INTERVAL)
                {
                    return Ok(());
                }
                last_poll.set(Some(Instant::now()));
                #[expect(
                    clippy::redundant_closure_for_method_calls,
                    reason = "the method path is not general enough over the GIL lifetime; the closure is"
                )]
                let signal_check = Python::attach(|py| py.check_signals());
                signal_check.map_err(|err| {
                    *raised.lock().expect("interrupt slot") = Some(err);
                    oniro_core::OniroError::Interrupted(iteration)
                })
            }),
        )
    });
    match result {
        Ok(result) => loads(py, serde_json::to_string(&result)),
        Err(err) => Err(interrupt
            .lock()
            .expect("interrupt slot")
            .take()
            .unwrap_or_else(|| to_py(err))),
    }
}

/// Train from TOML text or a dict of config sections and return the run's paths and steps.
///
/// `resume_from` names a run directory to continue with its full state. Releases the GIL.
/// Main-thread training checks Ctrl-C at iteration boundaries and raises the handler's exception
/// (usually `KeyboardInterrupt`). Worker threads cannot receive it. Interrupted runs keep their
/// artifacts. Rust failures raise [`OniroError`] with `kind` and `phase`.
#[pyfunction]
#[pyo3(signature = (config, *, resume_from=None))]
fn train<'py>(
    py: Python<'py>,
    config: ConfigInput<'py>,
    resume_from: Option<PathBuf>,
) -> PyResult<Bound<'py, PyDict>> {
    let config = config.decode()?;
    run_detached(py, config, resume_from)
}

/// Evaluate a completed run and return episode returns, settings and metrics.
///
/// `seed` replaces the evaluation seed the run recorded. Includes an action-smoothness summary
/// when enabled. Evaluation releases the GIL and runs to completion. Rust failures raise
/// [`OniroError`].
#[pyfunction]
#[pyo3(signature = (run_dir, episodes=10, *, seed=None))]
fn evaluate(
    py: Python<'_>,
    run_dir: PathBuf,
    episodes: usize,
    seed: Option<u64>,
) -> PyResult<Bound<'_, PyDict>> {
    let report = py
        .detach(move || match seed {
            Some(seed) => oniro_core::evaluate_run_with_seed(&run_dir, episodes, seed),
            None => oniro_core::evaluate_run(&run_dir, episodes),
        })
        .map_err(to_py)?;
    loads(py, serde_json::to_string(&report))
}

pyo3::create_exception!(
    oniro,
    OniroError,
    PyRuntimeError,
    "Raised on Rust failures as a RuntimeError. `str(exc)` is the core message; `kind` is the \
     snake_case error name; `phase` is the snake_case trainer phase or None."
);

/// Stable Python error fields documented by `docs/api_policy.md` (`error:python-oniro-error`):
/// `kind` names the core error variant and `phase` identifies its trainer phase, when attributed.
trait ErrorKindExt: Display {
    fn kind(&self) -> &'static str;
    fn phase(&self) -> Option<&'static str> {
        None
    }
}

impl ErrorKindExt for oniro_core::OniroError {
    /// A phase-attributed error ([`oniro_core::OniroError::Phase`]) reports the kind of its
    /// innermost `error`, so a failure keeps its kind whichever phase it occurred in.
    fn kind(&self) -> &'static str {
        match self {
            Self::InvalidConfig(_) => "invalid_config",
            Self::Busy => "busy",
            Self::ArtifactCompatibility(_) => "artifact_compatibility",
            Self::PolicyNotExportable { .. } => "policy_not_exportable",
            Self::Phase { error, .. } => error.kind(),
            Self::Component(_) => "component",
            Self::Interrupted(_) => "interrupted",
            Self::BackendAdapter(_) => "backend_adapter",
            Self::Replay(_) => "replay",
            Self::Json(_) => "json",
            Self::Io(_) => "io",
            Self::TomlDecode(_) => "toml_decode",
            Self::TomlEncode(_) => "toml_encode",
            // `OniroError` is `#[non_exhaustive]`; a variant added in the core before it is mapped
            // here surfaces as "other" rather than failing to build.
            _ => "other",
        }
    }

    fn phase(&self) -> Option<&'static str> {
        use oniro_core::TrainerPhase as P;
        self.phase().map(|phase| match phase {
            P::Collect => "collect",
            P::UpdateWorldModel => "update_world_model",
            P::UpdateActorValuePlanner => "update_actor_value_planner",
            P::Evaluate => "evaluate",
            P::Checkpoint => "checkpoint",
            // `TrainerPhase` is `#[non_exhaustive]`; a phase added in the core before it is named
            // here surfaces as "other", as an unmapped error kind does.
            _ => "other",
        })
    }
}

/// Result serialization inside this extension (the JSON form each result passes through).
impl ErrorKindExt for serde_json::Error {
    fn kind(&self) -> &'static str {
        "json"
    }
}

/// Map a Rust error into [`OniroError`]: `str(exc)` is exactly the error's `Display` string, and
/// the instance carries `kind` and `phase` attributes ([`ErrorKindExt`]).
#[expect(
    clippy::needless_pass_by_value,
    reason = "callers pass it as `map_err(to_py)`, which hands over the error by value"
)]
#[must_use]
fn to_py<E: ErrorKindExt>(err: E) -> PyErr {
    Python::attach(|py| {
        let exc = OniroError::new_err(err.to_string());
        let value = exc.value(py);
        match value
            .setattr("kind", err.kind())
            .and_then(|()| value.setattr("phase", ErrorKindExt::phase(&err)))
        {
            Ok(()) => exc,
            Err(setattr_failed) => setattr_failed,
        }
    })
}

/// Initialize `oniro._oniro`, re-exported by the pure-Python `oniro` package.
///
/// # Errors
///
/// Returns an error if module attributes or functions cannot be registered.
#[pymodule]
pub fn _oniro(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("OniroError", m.py().get_type::<OniroError>())?;
    m.add_function(wrap_pyfunction!(default_config_toml, m)?)?;
    m.add_function(wrap_pyfunction!(algos, m)?)?;
    m.add_function(wrap_pyfunction!(envs, m)?)?;
    m.add_function(wrap_pyfunction!(schemas, m)?)?;
    m.add_function(wrap_pyfunction!(can_run, m)?)?;
    m.add_function(wrap_pyfunction!(train, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::ErrorKindExt;
    use oniro_core::{OniroError as E, TrainerPhase as P};
    use std::io;

    /// Every core variant has its documented `snake_case` `kind`; only `Phase` carries a `phase`,
    /// and it reports the `kind` of its innermost `error`.
    #[test]
    fn each_core_error_variant_maps_to_its_documented_kind_and_phase() {
        let io = || io::Error::other("disk");
        let json = || serde_json::from_str::<u8>("x").expect_err("from_str is refused");
        let cases: Vec<(E, &str)> = vec![
            (E::InvalidConfig("bad".into()), "invalid_config"),
            (E::Busy, "busy"),
            (
                E::ArtifactCompatibility("old".into()),
                "artifact_compatibility",
            ),
            (
                E::PolicyNotExportable {
                    family: "dreamer".into(),
                    reason: "no actor".into(),
                },
                "policy_not_exportable",
            ),
            (E::Component("c".into()), "component"),
            (E::Interrupted(3), "interrupted"),
            (E::BackendAdapter("b".into()), "backend_adapter"),
            (E::Replay("r".into()), "replay"),
            (E::Json(json()), "json"),
            (E::Io(io()), "io"),
            // The core's own TOML parse failure; `TomlEncode` has no cheap trigger.
            (
                oniro_core::RunConfig::from_toml_str("[run\n")
                    .expect_err("RunConfig::from_toml_str is refused"),
                "toml_decode",
            ),
        ];
        for (err, kind) in cases {
            assert_eq!(err.kind(), kind, "{err}");
            assert_eq!(ErrorKindExt::phase(&err), None, "{err}");
        }
        assert_eq!(json().kind(), "json");
        assert_eq!(ErrorKindExt::phase(&json()), None);

        for (phase, name) in [
            (P::Collect, "collect"),
            (P::UpdateWorldModel, "update_world_model"),
            (P::UpdateActorValuePlanner, "update_actor_value_planner"),
            (P::Evaluate, "evaluate"),
            (P::Checkpoint, "checkpoint"),
        ] {
            let err = E::Phase {
                phase,
                error: Box::new(E::Io(io())),
            };
            assert_eq!(err.kind(), "io", "{err}");
            assert_eq!(ErrorKindExt::phase(&err), Some(name));
        }

        // A configuration error inside nested phases still reports `invalid_config`; `phase` names
        // the outer phase.
        let nested = E::Phase {
            phase: P::Collect,
            error: Box::new(E::Phase {
                phase: P::Evaluate,
                error: Box::new(E::InvalidConfig("bad".into())),
            }),
        };
        assert_eq!(nested.kind(), "invalid_config", "{nested}");
        assert_eq!(ErrorKindExt::phase(&nested), Some("collect"));
    }
}
