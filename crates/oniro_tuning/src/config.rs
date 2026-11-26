//! Trial configuration: the validated base [`RunConfig`], dotted-key overrides, run identity, and
//! the invocation's on-disk artifacts.
//!
//! A trial config is built in one direction only: the base config's TOML table, then each sampled
//! value set at its dotted key (coerced to the base value's type), then the run identity
//! (`[run] seed/root/timestamp/slug`), and finally [`RunConfig::from_toml_str`], which applies
//! Oniro's strict serde surface *and* its semantic validation. Nothing reaches a trainer without
//! passing Oniro's validation.

use crate::error::{Result, TuneError};
use oniro::RunConfig;
use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};
use std::str::FromStr;
use std::{fs, process};

/// Largest overlay, base config or materialized trial config accepted, in bytes.
///
/// Equal to the bound [`RunConfig::load`] applies, so every config the tuner writes can be loaded
/// back by `oniro` itself.
pub const MAX_CONFIG_BYTES: usize = 256 * 1024;

/// Refuses text larger than [`MAX_CONFIG_BYTES`].
pub(crate) fn check_size(what: &str, len: usize) -> Result<()> {
    if len > MAX_CONFIG_BYTES {
        return Err(TuneError::ResourceCap(format!(
            "{what} is {len} bytes, above the {MAX_CONFIG_BYTES}-byte limit"
        )));
    }
    Ok(())
}

/// Reduces an atune 64-bit replicate seed to the seed written to `[run] seed`.
///
/// Oniro's TOML surface carries integers as signed 64-bit values, so the top bit is cleared. The
/// map is deterministic and keeps paired replicates paired: equal atune seeds stay equal.
#[must_use]
pub const fn oniro_seed(seed: u64) -> u64 {
    seed & (i64::MAX as u64)
}

/// The base [`RunConfig`] every trial starts from, as a validated TOML table.
#[derive(Debug, Clone)]
pub struct BaseConfig {
    table: toml::Table,
    text: String,
}

impl BaseConfig {
    /// Oniro's default config (what `oniro default-config` prints).
    ///
    /// # Errors
    ///
    /// Returns an error if Oniro's default config fails to serialize to TOML, or
    /// [`TuneError::Config`] if that serialization does not parse back.
    pub fn default_config() -> Result<Self> {
        Self::from_run_config(&RunConfig::default())
    }

    /// Parses and validates a base config.
    ///
    /// The text must be accepted by [`RunConfig::from_toml_str`]; the stored form is Oniro's own
    /// re-serialization, so every defaulted field is explicit and typed for override coercion.
    ///
    /// # Errors
    ///
    /// Returns [`TuneError::ResourceCap`] if `text` exceeds the config size limit,
    /// [`TuneError::Config`] if Oniro refuses it or its re-serialization does not parse back, and
    /// an error if that re-serialization fails.
    pub fn from_toml_str(text: &str) -> Result<Self> {
        check_size("the base config", text.len())?;
        let config = RunConfig::from_toml_str(text)
            .map_err(|error| TuneError::Config(format!("the base config is invalid: {error}")))?;
        Self::from_run_config(&config)
    }

    fn from_run_config(config: &RunConfig) -> Result<Self> {
        let text = config.to_toml_string()?;
        let table = toml::from_str(&text).map_err(|error| {
            TuneError::Config(format!("Oniro's own serialization did not parse: {error}"))
        })?;
        Ok(Self { table, text })
    }

    /// The normalized base config text, persisted as the invocation's `base.toml`.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// The base config with `overrides` applied at their dotted keys.
    ///
    /// Each rendered value is coerced to the type of the base value at its key (an integer key
    /// refuses `0.5`); a key absent from the base (an unset optional such as `train.pixel`) takes
    /// the first of integer, float, bool and string that parses.
    ///
    /// # Errors
    ///
    /// Returns [`TuneError::Config`] if an override key has an empty segment or descends through
    /// a non-table value, if its value does not parse as the type of the base value at that key,
    /// or if that base value is not a scalar.
    pub fn overlaid(&self, overrides: &BTreeMap<String, String>) -> Result<toml::Table> {
        let mut table = self.table.clone();
        for (key, raw) in overrides {
            set_dotted(&mut table, key, raw)?;
        }
        Ok(table)
    }

    /// The base config with `overrides` applied, validated by Oniro.
    pub(crate) fn validated(&self, overrides: &BTreeMap<String, String>) -> Result<RunConfig> {
        validate(&self.overlaid(overrides)?)
    }

    /// Materializes one trial config: overrides, then the run identity, then Oniro validation.
    pub(crate) fn materialize(
        &self,
        overrides: &BTreeMap<String, String>,
        identity: &RunIdentity,
    ) -> Result<RunConfig> {
        let mut table = self.overlaid(overrides)?;
        let run = table
            .entry("run")
            .or_insert_with(|| toml::Value::Table(toml::Table::new()))
            .as_table_mut()
            .ok_or_else(|| TuneError::Config("`run` is not a table".to_owned()))?;
        let root = identity.root.to_str().ok_or_else(|| {
            TuneError::Config(format!("run root {} is not UTF-8", identity.root.display()))
        })?;
        let seed = i64::try_from(oniro_seed(identity.seed))
            .map_err(|_| TuneError::Config("the reduced seed does not fit i64".to_owned()))?;
        run.insert("seed".to_owned(), toml::Value::Integer(seed));
        run.insert("root".to_owned(), toml::Value::String(root.to_owned()));
        run.insert(
            "timestamp".to_owned(),
            toml::Value::String(identity.timestamp.clone()),
        );
        run.insert(
            "slug".to_owned(),
            toml::Value::String(identity.slug.clone()),
        );
        if let Some(steps) = identity.steps {
            let steps = i64::try_from(steps)
                .map_err(|_| TuneError::Config(format!("{steps} steps do not fit i64")))?;
            run.insert("steps".to_owned(), toml::Value::Integer(steps));
        }
        // The span is the trial shape's, never a base config's.
        run.remove("schedule_steps");
        run.remove("schedule_offset");
        if let Some(ScheduleSlice { offset, horizon }) = identity.schedule {
            for (key, value) in [("schedule_offset", offset), ("schedule_steps", horizon)] {
                let value = i64::try_from(value)
                    .map_err(|_| TuneError::Config(format!("{key} {value} does not fit i64")))?;
                run.insert(key.to_owned(), toml::Value::Integer(value));
            }
        }
        validate(&table)
    }
}

/// Renders a config table as TOML within [`MAX_CONFIG_BYTES`].
pub(crate) fn render(table: &toml::Table) -> Result<String> {
    let text = toml::to_string(table)
        .map_err(|error| TuneError::Config(format!("could not serialize: {error}")))?;
    check_size("the materialized trial config", text.len())?;
    Ok(text)
}

/// Parses a config table with Oniro's strict serde surface and semantic validation.
fn validate(table: &toml::Table) -> Result<RunConfig> {
    RunConfig::from_toml_str(&render(table)?).map_err(|error| TuneError::Config(error.to_string()))
}

impl FromStr for BaseConfig {
    type Err = TuneError;

    fn from_str(text: &str) -> Result<Self> {
        Self::from_toml_str(text)
    }
}

/// Where and as what one Oniro run is written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RunIdentity {
    /// `[run] root`: the invocation's `runs/` directory.
    pub root: PathBuf,
    /// `[run] timestamp`: the trial component, `t<number>`.
    pub timestamp: String,
    /// `[run] slug`: the seed and segment component.
    pub slug: String,
    /// The atune seed; reduced with [`oniro_seed`].
    pub seed: u64,
    /// `[run] steps` when the trial shape fixes it (a segment or a fidelity).
    pub steps: Option<u64>,
    /// `[run] schedule_offset` and `schedule_steps` of a segment that resumes a chain, so the
    /// run-length schedules span the whole trial; `None` leaves the run its own schedule.
    pub schedule: Option<ScheduleSlice>,
}

/// Where one segment of a resumed chain sits on its trial's schedules.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ScheduleSlice {
    /// Steps the chain trained before this segment.
    pub offset: u64,
    /// The trial's total steps.
    pub horizon: u64,
}

impl RunIdentity {
    /// The identity of segment `segment` of trial `trial` under `seed`.
    pub(crate) fn for_operation(
        root: &Path,
        trial: u64,
        seed: u64,
        segment: u64,
        steps: Option<u64>,
    ) -> Self {
        Self {
            root: root.to_path_buf(),
            timestamp: format!("t{trial:05}"),
            slug: format!("s{}-g{segment}", oniro_seed(seed)),
            seed,
            steps,
            schedule: None,
        }
    }

    /// This identity positioned on a resumed chain's schedules.
    pub(crate) const fn with_schedule(mut self, schedule: ScheduleSlice) -> Self {
        self.schedule = Some(schedule);
        self
    }
}

fn set_dotted(table: &mut toml::Table, key: &str, raw: &str) -> Result<()> {
    let segments: Vec<&str> = key.split('.').collect();
    if segments.iter().any(|segment| segment.is_empty()) {
        return Err(TuneError::Config(format!(
            "`{key}` is not a dotted config key (it has an empty segment)"
        )));
    }
    let (leaf, parents) = segments
        .split_last()
        .ok_or_else(|| TuneError::Config("an empty config key".to_owned()))?;
    let mut current = table;
    for (depth, segment) in parents.iter().enumerate() {
        let entry = current
            .entry((*segment).to_owned())
            .or_insert_with(|| toml::Value::Table(toml::Table::new()));
        current = entry.as_table_mut().ok_or_else(|| {
            TuneError::Config(format!(
                "`{key}`: `{}` is a value, not a table",
                segments[..=depth].join(".")
            ))
        })?;
    }
    let value = coerce(key, raw, current.get(*leaf))?;
    current.insert((*leaf).to_owned(), value);
    Ok(())
}

fn coerce(key: &str, raw: &str, existing: Option<&toml::Value>) -> Result<toml::Value> {
    let mismatch = |kind: &str| {
        TuneError::Config(format!(
            "`{key}` holds {kind} in the base config, which `{raw}` is not"
        ))
    };
    match existing {
        Some(toml::Value::Integer(_)) => raw
            .parse::<i64>()
            .map(toml::Value::Integer)
            .map_err(|_| mismatch("an integer")),
        Some(toml::Value::Float(_)) => raw
            .parse::<f64>()
            .map(toml::Value::Float)
            .map_err(|_| mismatch("a float")),
        Some(toml::Value::Boolean(_)) => raw
            .parse::<bool>()
            .map(toml::Value::Boolean)
            .map_err(|_| mismatch("a bool")),
        Some(toml::Value::String(_)) => Ok(toml::Value::String(raw.to_owned())),
        Some(other) => Err(TuneError::Config(format!(
            "`{key}` holds a {} in the base config; only scalar keys can be tuned",
            other.type_str()
        ))),
        None => Ok(raw
            .parse::<i64>()
            .map(toml::Value::Integer)
            .or_else(|_| raw.parse::<f64>().map(toml::Value::Float))
            .or_else(|_| raw.parse::<bool>().map(toml::Value::Boolean))
            .unwrap_or_else(|_| toml::Value::String(raw.to_owned()))),
    }
}

/// Writes `contents` to a path that must not exist yet: a temporary sibling is written and
/// synced, then hard-linked into place, which fails rather than replacing an existing file.
pub(crate) fn write_create_new(path: &Path, contents: &str) -> Result<()> {
    use std::io::Write;
    let parent = path.parent().ok_or_else(|| {
        TuneError::Invocation(format!("{} has no parent directory", path.display()))
    })?;
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| TuneError::Invocation(format!("{} has no UTF-8 name", path.display())))?;
    let temporary = parent.join(format!(".{name}.{}.tmp", process::id()));
    let result = (|| {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)?;
        file.write_all(contents.as_bytes())?;
        file.sync_all()?;
        fs::hard_link(&temporary, path)
    })();
    let _ = fs::remove_file(&temporary);
    result.map_err(|error| {
        TuneError::Invocation(format!("could not publish {}: {error}", path.display()))
    })?;
    if let Ok(directory) = File::open(parent) {
        let _ = directory.sync_all();
    }
    Ok(())
}

/// Reads a regular UTF-8 file of at most `limit` bytes. Anything else is refused before opening,
/// because opening a FIFO blocks until a writer appears and the byte cap cannot bound that.
pub(crate) fn read_bounded(path: &Path, limit: usize) -> Result<String> {
    use std::io::Read as _;
    let metadata = fs::metadata(path).map_err(|error| {
        TuneError::Invocation(format!("could not open {}: {error}", path.display()))
    })?;
    if !metadata.is_file() {
        return Err(TuneError::Invocation(format!(
            "{} is not a regular file",
            path.display()
        )));
    }
    let file = File::open(path).map_err(|error| {
        TuneError::Invocation(format!("could not open {}: {error}", path.display()))
    })?;
    let mut bytes = Vec::new();
    file.take(u64::try_from(limit).unwrap_or(u64::MAX).saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err(TuneError::ResourceCap(format!(
            "{} exceeds the {limit}-byte read limit",
            path.display()
        )));
    }
    String::from_utf8(bytes)
        .map_err(|_| TuneError::Invocation(format!("{} is not UTF-8", path.display())))
}

/// Renders a run directory inside `root` as the relative reference recorded as a checkpoint.
pub(crate) fn checkpoint_reference(root: &Path, run_dir: &Path) -> Result<String> {
    let relative = run_dir.strip_prefix(root).map_err(|_| {
        TuneError::Invocation(format!(
            "run directory {} is outside the invocation {}",
            run_dir.display(),
            root.display()
        ))
    })?;
    relative
        .to_str()
        .map(str::to_owned)
        .ok_or_else(|| TuneError::Invocation(format!("{} is not UTF-8", relative.display())))
}

/// Resolves a recorded checkpoint reference to a run directory that is provably inside `root`.
///
/// A reference must be relative, made of normal components only, resolve (through symlinks) to a
/// directory under the canonical `root`, and hold a completed run (`checkpoints/meta.json`) whose
/// `checkpoints` directory also resolves inside that run.
pub(crate) fn resolve_checkpoint(root: &Path, reference: &str) -> Result<PathBuf> {
    let relative = Path::new(reference);
    if reference.is_empty()
        || !relative
            .components()
            .all(|component| matches!(component, Component::Normal(_)))
    {
        return Err(TuneError::Invocation(format!(
            "checkpoint reference `{reference}` is not a relative path inside the invocation"
        )));
    }
    let canonical_root = root.canonicalize()?;
    let resolved = canonical_root
        .join(relative)
        .canonicalize()
        .map_err(|error| {
            TuneError::Invocation(format!(
                "checkpoint reference `{reference}` does not resolve: {error}"
            ))
        })?;
    if !resolved.starts_with(&canonical_root) {
        return Err(TuneError::Invocation(format!(
            "checkpoint reference `{reference}` escapes the invocation directory"
        )));
    }
    // The run's own `checkpoints` directory must not lead back out of the invocation either. A
    // missing one means an incomplete run; any other failure to resolve it is reported as itself.
    let checkpoints = match resolved.join("checkpoints").canonicalize() {
        Ok(checkpoints) => Some(checkpoints),
        Err(error) if error.kind() == ErrorKind::NotFound => None,
        Err(error) => {
            return Err(TuneError::Invocation(format!(
                "checkpoint reference `{reference}` has a `checkpoints` directory that does not \
                 resolve: {error}"
            )));
        }
    };
    if checkpoints
        .as_ref()
        .is_some_and(|checkpoints| !checkpoints.starts_with(&resolved))
    {
        return Err(TuneError::Invocation(format!(
            "checkpoint reference `{reference}` escapes the invocation directory"
        )));
    }
    let completed = match checkpoints.map(|checkpoints| checkpoints.join("meta.json").metadata()) {
        None => false,
        Some(Ok(meta)) => meta.is_file(),
        Some(Err(error)) if error.kind() == ErrorKind::NotFound => false,
        Some(Err(error)) => {
            return Err(TuneError::Invocation(format!(
                "checkpoint reference `{reference}` has a `checkpoints/meta.json` that cannot be \
                 read: {error}"
            )));
        }
    };
    if !completed {
        return Err(TuneError::Invocation(format!(
            "checkpoint reference `{reference}` holds no completed run (`checkpoints/meta.json`)"
        )));
    }
    Ok(resolved)
}

#[cfg(test)]
mod tests {
    use super::{
        BaseConfig, RunIdentity, ScheduleSlice, checkpoint_reference, oniro_seed,
        resolve_checkpoint, write_create_new,
    };
    use std::collections::BTreeMap;
    #[cfg(unix)]
    use std::os::unix::fs as unix_fs;
    use std::path::Path;
    use std::process::Command;
    use std::sync::mpsc;
    use std::time::Duration;
    use std::{fs, thread};

    #[must_use]
    fn overrides(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
            .collect()
    }

    /// A resumed segment's schedule span comes from the trial shape alone: a base config's span is
    /// dropped, and a span the identity carries is written.
    #[test]
    fn materialization_owns_the_schedule_span() {
        let base = BaseConfig::from_toml_str(
            "[run]\nsteps = 30\nschedule_steps = 90\nschedule_offset = 60\n",
        )
        .expect("BaseConfig::from_toml_str succeeds");
        let identity = RunIdentity::for_operation(Path::new("/tmp/x/runs"), 0, 1, 1, Some(10));
        let cold = base
            .materialize(&BTreeMap::new(), &identity)
            .expect("materialize succeeds");
        assert_eq!(
            (cold.run.schedule_steps, cold.run.schedule_offset),
            (None, 0)
        );
        let spanned = base
            .materialize(
                &BTreeMap::new(),
                &identity.with_schedule(ScheduleSlice {
                    offset: 10,
                    horizon: 40,
                }),
            )
            .expect("materialize succeeds");
        assert_eq!(
            (spanned.run.schedule_steps, spanned.run.schedule_offset),
            (Some(40), 10)
        );
    }

    #[test]
    fn materialization_coerces_to_the_base_type_and_validates() {
        let base = BaseConfig::default_config().expect("BaseConfig::default_config succeeds");
        let identity =
            RunIdentity::for_operation(Path::new("/tmp/x/runs"), 3, u64::MAX, 1, Some(7));
        let config = base
            .materialize(
                &overrides(&[
                    ("train.algo", "ppo"),
                    ("ppo.learning_rate", "0.001"),
                    ("ppo.epochs", "8"),
                    ("train.normalize_obs", "false"),
                ]),
                &identity,
            )
            .expect("materialize succeeds");
        assert_eq!(config.train.algo, "ppo");
        assert_eq!(config.ppo.epochs, 8);
        assert_eq!(config.run.seed, oniro_seed(u64::MAX));
        assert_eq!(config.run.seed, i64::MAX as u64);
        assert_eq!(config.run.steps, 7);
        assert_eq!(config.run.timestamp, "t00003");
        assert_eq!(config.run.slug, format!("s{}-g1", i64::MAX));
        assert_eq!(config.run.root, Path::new("/tmp/x/runs"));
    }

    #[test]
    fn invalid_overrides_fail_before_any_run() {
        let base = BaseConfig::default_config().expect("BaseConfig::default_config succeeds");
        let identity = RunIdentity::for_operation(Path::new("runs"), 0, 1, 0, None);
        for bad in [
            ("ppo.epochs", "0.5"),
            ("train.normalize_obs", "maybe"),
            ("train.algo.inner", "x"),
            ("ppo", "3"),
            ("nope.key", "1"),
            ("train..algo", "ppo"),
            ("train.algo", "no_such_family"),
        ] {
            assert!(
                base.materialize(&overrides(&[bad]), &identity).is_err(),
                "{bad:?} was accepted"
            );
        }
    }

    #[test]
    fn unset_optional_keys_infer_their_type() {
        let base = BaseConfig::default_config().expect("BaseConfig::default_config succeeds");
        let table = base
            .overlaid(&overrides(&[("train.pixel", "32")]))
            .expect("overlaid succeeds");
        assert_eq!(
            table["train"]["pixel"],
            toml::Value::Integer(32),
            "an absent optional integer must not be written as a string"
        );
    }

    #[test]
    fn an_invalid_base_is_refused() {
        BaseConfig::from_toml_str("[ppo]\nhiden = 3\n")
            .expect_err("BaseConfig::from_toml_str is refused");
        BaseConfig::from_toml_str("[run]\nsteps = 0\n")
            .expect_err("BaseConfig::from_toml_str is refused");
        let base = BaseConfig::from_toml_str("[train]\nalgo = \"ppo\"\n")
            .expect("BaseConfig::from_toml_str succeeds");
        assert!(base.text().contains("algo = \"ppo\""));
    }

    #[test]
    fn create_new_never_replaces() {
        let dir = tempfile::tempdir().expect("tempdir succeeds");
        let path = dir.path().join("a.toml");
        write_create_new(&path, "x = 1\n").expect("write_create_new succeeds");
        assert!(write_create_new(&path, "x = 2\n").is_err());
        assert_eq!(
            fs::read_to_string(&path).expect("read_to_string succeeds"),
            "x = 1\n"
        );
        assert_eq!(
            fs::read_dir(dir.path()).expect("read_dir succeeds").count(),
            1
        );
    }

    #[test]
    fn bounded_reads_refuse_a_fifo_instead_of_blocking() {
        let dir = tempfile::tempdir().expect("tempdir succeeds");
        let fifo = dir.path().join("config.toml");
        assert!(
            Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .expect("status succeeds")
                .success()
        );
        let (finished, outcome) = mpsc::channel();
        thread::spawn(move || {
            finished
                .send(super::read_bounded(&fifo, 16).map_err(|error| error.to_string()))
                .expect("the receiver is alive");
        });
        let error = outcome
            .recv_timeout(Duration::from_secs(10))
            .expect("opening a FIFO with no writer must not block")
            .expect_err("expect is refused");
        assert!(error.contains("not a regular file"), "{error}");
    }

    #[test]
    fn checkpoint_references_stay_inside_the_invocation() {
        let dir = tempfile::tempdir().expect("tempdir succeeds");
        let root = dir.path().canonicalize().expect("canonicalize succeeds");
        let run = root.join("runs").join("t00001-s1-g0");
        fs::create_dir_all(run.join("checkpoints")).expect("create_dir_all succeeds");
        fs::write(run.join("checkpoints").join("meta.json"), "{}").expect("write succeeds");
        let reference = checkpoint_reference(&root, &run).expect("checkpoint_reference succeeds");
        assert_eq!(reference, "runs/t00001-s1-g0");
        assert_eq!(
            resolve_checkpoint(&root, &reference).expect("resolve_checkpoint succeeds"),
            run
        );

        for escaped in ["", "/etc", "../x", "runs/../../x", "runs/./t"] {
            assert!(resolve_checkpoint(&root, escaped).is_err(), "{escaped}");
        }
        let stale = root.join("runs").join("t00002-s1-g0");
        fs::create_dir_all(&stale).expect("create_dir_all succeeds");
        resolve_checkpoint(&root, "runs/t00002-s1-g0").expect_err("resolve_checkpoint is refused");
        resolve_checkpoint(&root, "runs/missing").expect_err("resolve_checkpoint is refused");

        let outside = tempfile::tempdir().expect("tempdir succeeds");
        fs::create_dir_all(outside.path().join("checkpoints")).expect("create_dir_all succeeds");
        fs::write(outside.path().join("checkpoints").join("meta.json"), "{}")
            .expect("write succeeds");
        #[cfg(unix)]
        {
            unix_fs::symlink(outside.path(), root.join("runs").join("link"))
                .expect("symlink succeeds");
            let error = resolve_checkpoint(&root, "runs/link")
                .expect_err("resolve_checkpoint is refused")
                .to_string();
            assert!(error.contains("escapes"), "{error}");

            let linked = root.join("runs").join("t00003-s1-g0");
            fs::create_dir_all(&linked).expect("create_dir_all succeeds");
            unix_fs::symlink(
                outside.path().join("checkpoints"),
                linked.join("checkpoints"),
            )
            .expect("symlink succeeds");
            let error = resolve_checkpoint(&root, "runs/t00003-s1-g0")
                .expect_err("resolve_checkpoint is refused")
                .to_string();
            assert!(error.contains("escapes"), "{error}");

            // A `checkpoints` link that cannot resolve reports why, not a merely incomplete run.
            let looped = root.join("runs").join("t00004-s1-g0");
            fs::create_dir_all(&looped).expect("create_dir_all succeeds");
            unix_fs::symlink("checkpoints", looped.join("checkpoints")).expect("symlink succeeds");
            let error = resolve_checkpoint(&root, "runs/t00004-s1-g0")
                .expect_err("resolve_checkpoint is refused")
                .to_string();
            assert!(
                error.contains("`checkpoints` directory that does not resolve"),
                "{error}"
            );

            // Likewise a `meta.json` that cannot be read is not a merely incomplete run.
            let unreadable = root.join("runs").join("t00005-s1-g0");
            fs::create_dir_all(unreadable.join("checkpoints")).expect("create_dir_all succeeds");
            unix_fs::symlink("meta.json", unreadable.join("checkpoints/meta.json"))
                .expect("symlink succeeds");
            let error = resolve_checkpoint(&root, "runs/t00005-s1-g0")
                .expect_err("resolve_checkpoint is refused")
                .to_string();
            assert!(error.contains("cannot be read"), "{error}");
        }
        let error = resolve_checkpoint(&root, "runs/t00002-s1-g0")
            .expect_err("resolve_checkpoint is refused")
            .to_string();
        assert!(error.contains("holds no completed run"), "{error}");
        checkpoint_reference(&root, outside.path()).expect_err("checkpoint_reference is refused");
    }
}
