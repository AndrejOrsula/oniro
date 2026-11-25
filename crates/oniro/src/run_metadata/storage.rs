#[cfg(test)]
thread_local! {
    /// Labels of this thread's successful [`WriteDirectory::sync`] calls, oldest first.
    pub(crate) static DIRECTORY_SYNCS: RefCell<Vec<String>> =
        const { RefCell::new(Vec::new()) };
    /// One-shot failure of this thread's next [`WriteDirectory::sync`] carrying this label.
    pub(crate) static DIRECTORY_SYNC_FAILURE: Cell<Option<&'static str>> =
        const { Cell::new(None) };
}

/// Concrete retained native authority. The caller protects setup/first-open and artifact leaf
/// entries; later replacement of an ambient ancestor cannot redirect operations through this handle.
#[derive(Clone, Debug)]
pub(crate) struct WriteDirectory {
    #[cfg(not(target_family = "wasm"))]
    handle: Arc<File>,
}

impl WriteDirectory {
    #[cfg_attr(
        not(any(feature = "gymnasium", test)),
        expect(dead_code, reason = "only `gymnasium` and tests use this item")
    )]
    pub(crate) fn open(path: &Path, label: &str) -> crate::Result<Self> {
        #[cfg(not(target_family = "wasm"))]
        return Ok(Self {
            handle: open_directory_nofollow(path, label)?.into(),
        });
        #[cfg(target_family = "wasm")]
        {
            let _ = path;
            Err(filesystem_unavailable(label).into())
        }
    }

    pub(crate) fn file(&self, name: impl AsRef<Path>) -> crate::Result<StableWriteTarget> {
        let name = name.as_ref();
        let mut components = name.components();
        if !matches!(components.next(), Some(Component::Normal(part)) if part == name.as_os_str())
            || components.next().is_some()
        {
            return Err(crate::OniroError::Component(
                "artifact target must be one leaf name".into(),
            ));
        }
        Ok(StableWriteTarget {
            directory: self.clone(),
            name: name.as_os_str().to_owned(),
        })
    }

    pub(crate) fn sync(&self, label: &str) -> crate::Result<()> {
        #[cfg(test)]
        if DIRECTORY_SYNC_FAILURE.with(|failure| {
            let armed = failure.get() == Some(label);
            if armed {
                failure.set(None);
            }
            armed
        }) {
            return Err(crate::OniroError::Component(format!(
                "{label} parent directory sync failed: injected"
            )));
        }
        #[cfg(not(target_family = "wasm"))]
        {
            // An O_PATH capability cannot itself be synced. Reopen `.` beneath the retained
            // handle with read rights, without returning to the ambient path.
            let mut options = cap_fs::OpenOptions::new();
            options.read(true);
            let directory = cap_fs::open(&self.handle, Path::new("."), &options)?;
            directory.sync_all().map_err(|error| {
                crate::OniroError::Component(format!(
                    "{label} parent directory sync failed: {error}"
                ))
            })?;
            #[cfg(test)]
            DIRECTORY_SYNCS.with(|syncs| syncs.borrow_mut().push(label.to_owned()));
            Ok(())
        }
        #[cfg(target_family = "wasm")]
        Err(filesystem_unavailable(label).into())
    }
}

impl WriteDirectory {
    /// Open an existing directory by traversing every component without following symlinks.
    pub(crate) fn open_all(path: &Path, label: &str) -> crate::Result<Self> {
        #[cfg(not(target_family = "wasm"))]
        {
            use std::path::Component;

            let _ = label;
            let absolute = path::absolute(path)?;
            let mut anchor = PathBuf::new();
            let mut pending = Vec::new();
            for component in absolute.components() {
                match component {
                    Component::Prefix(_) | Component::RootDir => anchor.push(component),
                    _ => pending.push(component),
                }
            }
            let root = cap_fs::open_ambient_dir(&anchor, ambient_authority())?;
            let mut held = vec![root];
            for component in pending {
                match component {
                    Component::CurDir => {}
                    Component::ParentDir => {
                        if held.len() > 1 {
                            held.pop();
                        }
                    }
                    Component::Normal(name) => {
                        let parent = held.last().expect("root capability remains held");
                        held.push(cap_fs::open_dir_nofollow(parent, Path::new(name))?);
                    }
                    _ => unreachable!("prefix/root were selected before traversal"),
                }
            }
            Ok(Self {
                handle: held.pop().expect("root capability remains held").into(),
            })
        }
        #[cfg(target_family = "wasm")]
        {
            let _ = path;
            Err(filesystem_unavailable(label).into())
        }
    }
}

#[cfg(feature = "gymnasium")]
impl WriteDirectory {
    /// Create missing ancestors component by component from the initial filesystem root.
    /// `absolute` selects the caller's current directory once; `..` walks the held stack.
    pub(crate) fn create_all(path: &Path) -> io::Result<Self> {
        #[cfg(not(target_family = "wasm"))]
        {
            use std::path::Component;
            let absolute = path::absolute(path)?;
            let mut anchor = PathBuf::new();
            let mut pending = Vec::new();
            for component in absolute.components() {
                match component {
                    Component::Prefix(_) | Component::RootDir => anchor.push(component),
                    _ => pending.push(component),
                }
            }
            let root = cap_fs::open_ambient_dir(&anchor, ambient_authority())?;
            let mut held = vec![root];
            for component in pending {
                match component {
                    Component::CurDir => {}
                    Component::ParentDir => {
                        if held.len() > 1 {
                            held.pop();
                        }
                    }
                    Component::Normal(name) => {
                        let parent = held.last().expect("root capability remains held");
                        let name = Path::new(name);
                        let child = match cap_fs::open_dir_nofollow(parent, name) {
                            Ok(child) => child,
                            Err(error) if error.kind() == ErrorKind::NotFound => {
                                match cap_fs::create_dir(parent, name, &cap_fs::DirOptions::new()) {
                                    Ok(()) => {}
                                    Err(error)
                                        if error.kind() == ErrorKind::AlreadyExists => {}
                                    Err(error) => return Err(error),
                                }
                                cap_fs::open_dir_nofollow(parent, name)?
                            }
                            Err(error) => return Err(error),
                        };
                        held.push(child);
                    }
                    _ => unreachable!("prefix/root were selected before traversal"),
                }
            }
            Ok(Self {
                handle: held.pop().expect("root capability remains held").into(),
            })
        }
        #[cfg(target_family = "wasm")]
        {
            let _ = path;
            Err(filesystem_unavailable("artifact directories"))
        }
    }

    pub(crate) fn create_dir(&self, name: &Path) -> io::Result<Self> {
        self.file(name).map_err(io::Error::other)?;
        #[cfg(not(target_family = "wasm"))]
        {
            cap_fs::create_dir(&self.handle, name, &cap_fs::DirOptions::new())?;
            Ok(Self {
                handle: cap_fs::open_dir_nofollow(&self.handle, name)?.into(),
            })
        }
        #[cfg(target_family = "wasm")]
        Err(filesystem_unavailable("artifact directory claim"))
    }

    pub(crate) fn open_dir(&self, name: &Path) -> io::Result<Self> {
        self.file(name).map_err(io::Error::other)?;
        #[cfg(not(target_family = "wasm"))]
        return Ok(Self {
            handle: cap_fs::open_dir_nofollow(&self.handle, name)?.into(),
        });
        #[cfg(target_family = "wasm")]
        Err(filesystem_unavailable("artifact directory"))
    }

    pub(crate) fn entries(&self) -> io::Result<Vec<OsString>> {
        #[cfg(not(target_family = "wasm"))]
        return cap_fs::read_base_dir(&self.handle)?
            .map(|entry| entry.map(|entry| entry.file_name()))
            .collect();
        #[cfg(target_family = "wasm")]
        Err(filesystem_unavailable("artifact directory enumeration"))
    }

    pub(crate) fn exists(&self, name: &Path) -> io::Result<bool> {
        self.file(name).map_err(io::Error::other)?;
        #[cfg(not(target_family = "wasm"))]
        return match cap_fs::stat(&self.handle, name, cap_fs::FollowSymlinks::No) {
            Ok(_) => Ok(true),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(false),
            Err(error) => Err(error),
        };
        #[cfg(target_family = "wasm")]
        Err(filesystem_unavailable("artifact directory stat"))
    }

    /// Refuse a generation entry already replaced since setup. Concurrent mutation after this
    /// check is excluded by the trusted leaf-namespace contract, not made atomic by this check.
    pub(crate) fn ensure_entry_matches(&self, name: &Path, expected: &Self) -> crate::Result<()> {
        self.file(name)?;
        #[cfg(not(target_family = "wasm"))]
        {
            let actual = cap_fs::stat(&self.handle, name, cap_fs::FollowSymlinks::No)?;
            let expected = cap_fs::Metadata::from_file(&expected.handle)?;
            #[cfg(unix)]
            let same = {
                use cap_fs::MetadataExt;
                actual.is_dir() && actual.dev() == expected.dev() && actual.ino() == expected.ino()
            };
            #[cfg(windows)]
            let same = {
                use cap_fs::_WindowsByHandle;
                actual.is_dir()
                    && actual.volume_serial_number().is_some()
                    && actual.file_index().is_some()
                    && actual.volume_serial_number() == expected.volume_serial_number()
                    && actual.file_index() == expected.file_index()
            };
            #[cfg(not(any(unix, windows)))]
            let same = false;
            if same {
                return Ok(());
            }
            Err(crate::OniroError::Component(
                "checkpoint staging directory entry was replaced or cannot be identified".into(),
            ))
        }
        #[cfg(target_family = "wasm")]
        {
            let _ = expected;
            Err(filesystem_unavailable("artifact directory identity").into())
        }
    }

    /// Remove this opened directory using the capability implementation. Final directory-entry
    /// removal still relies on the trusted leaf-namespace precondition.
    pub(crate) fn remove_all(self) -> io::Result<()> {
        self.remove_directory(true)
    }

    pub(crate) fn remove_empty(self) -> io::Result<()> {
        self.remove_directory(false)
    }

    fn remove_directory(self, recursive: bool) -> io::Result<()> {
        #[cfg(not(target_family = "wasm"))]
        {
            let handle = match Arc::try_unwrap(self.handle) {
                Ok(handle) => handle,
                // A live diagnostic observer can retain a second handle. Unix removal permits
                // this; on Windows it may fail, which remains best-effort rollback.
                Err(handle) => handle.try_clone()?,
            };
            if recursive {
                cap_fs::remove_open_dir_all(handle)
            } else {
                cap_fs::remove_open_dir(handle)
            }
        }
        #[cfg(target_family = "wasm")]
        {
            let _ = recursive;
            Err(filesystem_unavailable("artifact directory cleanup"))
        }
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn clone_handle(&self) -> io::Result<File> {
        self.handle.try_clone()
    }
}

#[derive(Clone, Debug)]
pub(crate) struct StableWriteTarget {
    directory: WriteDirectory,
    name: OsString,
}

impl StableWriteTarget {
    fn open_all(path: &Path, label: &str) -> crate::Result<Self> {
        let name = path
            .file_name()
            .ok_or_else(|| crate::OniroError::Component(format!("{label} path has no filename")))?;
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        WriteDirectory::open_all(parent, label)?.file(name)
    }

    #[cfg(test)]
    pub(crate) fn open(path: &Path, label: &str) -> crate::Result<Self> {
        let name = path
            .file_name()
            .ok_or_else(|| crate::OniroError::Component(format!("{label} path has no filename")))?;
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        WriteDirectory::open(parent, label)?.file(name)
    }

    fn staging_sibling(&self) -> Self {
        Self {
            directory: self.directory.clone(),
            name: staging_path(Path::new(&self.name)).into_os_string(),
        }
    }

    pub(crate) fn rename_from(&self, staged: &Self, label: &str) -> crate::Result<()> {
        #[cfg(not(target_family = "wasm"))]
        return cap_fs::rename(
            &staged.directory.handle,
            Path::new(&staged.name),
            &self.directory.handle,
            Path::new(&self.name),
        )
        .map_err(|error| {
            crate::OniroError::Component(format!("{label} commit rename failed: {error}"))
        });
        #[cfg(target_family = "wasm")]
        {
            let _ = staged;
            Err(filesystem_unavailable(label).into())
        }
    }

    pub(crate) fn remove(&self) {
        #[cfg(not(target_family = "wasm"))]
        let _ = cap_fs::remove_file(&self.directory.handle, Path::new(&self.name));
    }

    pub(crate) fn create_new(&self, label: &str) -> crate::Result<File> {
        #[cfg(not(target_family = "wasm"))]
        {
            let mut options = cap_fs::OpenOptions::new();
            options.write(true).create_new(true);
            options._cap_fs_ext_follow(cap_fs::FollowSymlinks::No);
            cap_fs::open(&self.directory.handle, Path::new(&self.name), &options).map_err(|error| {
                crate::OniroError::Component(format!("{label} create-new failed: {error}"))
            })
        }
        #[cfg(target_family = "wasm")]
        Err(filesystem_unavailable(label).into())
    }
}

#[cfg(target_family = "wasm")]
#[must_use]
fn filesystem_unavailable(label: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::Unsupported,
        format!("{label} filesystem writes are unavailable on wasm"),
    )
}

#[cfg(not(target_family = "wasm"))]
fn open_directory_nofollow(path: &Path, label: &str) -> crate::Result<File> {
    if path == Path::new(".") || path.parent().is_none() {
        return cap_fs::open_ambient_dir(path, ambient_authority()).map_err(|error| {
            crate::OniroError::Component(format!(
                "{label} parent directory is unavailable: {error}"
            ))
        });
    }
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let name = path.file_name().ok_or_else(|| {
        crate::OniroError::Component(format!("{label} parent path has no directory name"))
    })?;
    let parent = cap_fs::open_ambient_dir(parent, ambient_authority()).map_err(|error| {
        crate::OniroError::Component(format!("{label} parent directory is unavailable: {error}"))
    })?;
    cap_fs::open_dir_nofollow(&parent, Path::new(name)).map_err(|error| {
        crate::OniroError::Component(format!(
            "{label} parent directory is unavailable or is a symlink: {error}"
        ))
    })
}

fn injected_failure(
    label: &str,
    fail_at: Option<AtomicWritePoint>,
    point: AtomicWritePoint,
) -> crate::Result<()> {
    if fail_at == Some(point) {
        return Err(crate::OniroError::Component(format!(
            "{label} injected failure after {point:?}"
        )));
    }
    Ok(())
}

/// The observation layout a managed run of `config` sees on `concrete_tier`, derived from
/// environment facts rather than configuration (`toolkit/obs_layout.rs`).
///
/// A vector observation is one `State` component as wide as the environment table's observation
/// (`environment_metadata::ENVS`, pinned to the real environments by `tests/capability_matrix.rs`).
/// A CPU pixel run (`train.pixel = n`) is `PixelCartPole`'s stacked `2 × n × n` image. A
/// GPU-resident pixel run is its resident environment's frame stack, read from the environment
/// type through `RESIDENT_PIXEL_ENVS`; a build without `wedge` cannot run one and gives `None`.
#[cfg(feature = "gymnasium")]
pub(crate) fn observation_layout(
    config: &crate::RunConfig,
    concrete_tier: Tier,
) -> crate::Result<Option<ObsLayout>> {
    if concrete_tier == Tier::Auto {
        return Err(crate::OniroError::InvalidConfig(
            "observation layout requires a concrete Cpu/Gpu tier, not Auto".to_string(),
        ));
    }
    if let Some(side) = config.train.pixel {
        if concrete_tier == Tier::Gpu {
            #[cfg(feature = "wedge")]
            return (exec::resident_pixel_env(&config.train.env)?.obs_layout)()
                .map(Some);
            #[cfg(not(feature = "wedge"))]
            return Ok(None);
        }
        return ObsLayout::pixels(2, side, side).map(Some);
    }
    let env = registry::env_spec(&config.train.env).ok_or_else(|| {
        crate::OniroError::InvalidConfig(format!(
            "cannot derive the observation layout of unknown environment {:?}",
            config.train.env
        ))
    })?;
    ObsLayout::state(env.dims.0).map(Some)
}

/// `sha256:` digest of the layout's canonical JSON: the persisted `obs_layout_fingerprint`.
#[cfg(feature = "gymnasium")]
#[must_use]
pub(crate) fn obs_layout_fingerprint(layout: &ObsLayout) -> String {
    sha256_prefixed(layout.canonical_json().as_bytes())
}

/// Checkpoint metadata written as `checkpoints/meta.json` inside a manifest-committed generation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RunMeta {
    /// Version of this metadata schema; currently [`RunMeta::SCHEMA_VERSION`].
    pub schema_version: u32,
    /// Algorithm identifier used for the run.
    pub algo: String,
    /// Environment identifier used for the run.
    pub env: String,
    /// Random seed configured for the run.
    pub seed: u64,
    /// Training iterations performed by this run, not the cumulative warm-restart chain length.
    pub iterations: u64,
    /// Run directory this run warm-started from, or `None` for a cold run.
    pub resumed_from: Option<PathBuf>,
    /// Final training metric. Its convention depends on algorithm, action space, and compute tier.
    pub final_metric: f64,
    /// Checkpoint filenames written under `checkpoints/`.
    pub checkpoints: Vec<String>,
    /// Compute tier selected by registry resolution, not merely the requested tier.
    pub resolved_tier: Tier,
    /// Observation-normalization provenance used by resume validation.
    pub normalize_obs: bool,
    /// Reward-normalization provenance used by resume validation.
    pub normalize_reward: bool,
    /// Normalization epsilon recorded for provenance.
    pub normalize_epsilon: f64,
    /// Required artifact-manifest schema for every accepted generation.
    pub artifact_manifest_schema: Option<u32>,
    /// `sha256:` digest of the run's canonical observation layout (`ObsLayout::canonical_json`;
    /// `docs/api_policy.md`, "Observation-layout fingerprint"). `None`, with the key omitted, only
    /// for a run whose observation has no layout. Resume, evaluation and policy export refuse a
    /// value that differs from the current layout's, and a missing one when a layout exists.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub obs_layout_fingerprint: Option<String>,
}

#[cfg_attr(
    not(any(feature = "gymnasium", test)),
    expect(dead_code, reason = "only `gymnasium` and tests use this item")
)]
impl RunMeta {
    /// The only metadata schema this build reads and writes. It requires the digest manifest and
    /// binds its evaluation specification. Every other version is refused: metadata without that
    /// binding cannot be distinguished from a downgraded generation without an external trust
    /// anchor.
    pub const SCHEMA_VERSION: u32 = 6;

    pub(crate) fn from_slice(bytes: &[u8]) -> crate::Result<Self> {
        // Check the raw version before deserializing, so serde defaults never fill in fields for
        // a file of another schema. Accepting only schema 6 keeps the digest manifest mandatory: a
        // writer cannot rewrite the file into a form that skips the digest ledger.
        let meta: Self = parse_versioned_json(bytes, "run metadata", &[Self::SCHEMA_VERSION])?;
        meta.validate()?;
        Ok(meta)
    }

    fn validate(&self) -> crate::Result<()> {
        self.validate_manifest_requirement()?;
        self.validate_checkpoint_ledger()?;
        self.validate_final_metric()?;
        if let Some(fingerprint) = &self.obs_layout_fingerprint {
            validate_sha256("run metadata obs_layout_fingerprint", fingerprint)?;
        }
        Ok(())
    }

    /// Refuse a checkpoint whose recorded observation-layout fingerprint differs from `current`,
    /// the layout [`observation_layout`] derives for the run now. A missing fingerprint matches
    /// only a run without a layout, and a recorded one with no current layout is refused, because
    /// the observation it was trained on is no longer the one described.
    #[cfg(feature = "gymnasium")]
    pub(crate) fn ensure_obs_layout_matches(
        &self,
        current: Option<&ObsLayout>,
    ) -> crate::Result<()> {
        let Some(recorded) = self.obs_layout_fingerprint.as_deref() else {
            return match current {
                None => Ok(()),
                Some(layout) => Err(crate::OniroError::ArtifactCompatibility(format!(
                    "observation layout fingerprint missing for env {:?}: meta.json records none, \
                     but the current layout is {} ({})",
                    self.env,
                    layout.canonical_json(),
                    obs_layout_fingerprint(layout)
                ))),
            };
        };
        let current = match current {
            Some(layout) => {
                let fingerprint = obs_layout_fingerprint(layout);
                if fingerprint == recorded {
                    return Ok(());
                }
                format!("{} ({fingerprint})", layout.canonical_json())
            }
            None => "undescribed".to_string(),
        };
        Err(crate::OniroError::ArtifactCompatibility(format!(
            "observation layout fingerprint mismatch for env {:?}: meta.json records {recorded}, \
             but the current layout is {current}",
            self.env
        )))
    }

    pub(crate) fn validate_manifest_requirement(&self) -> crate::Result<()> {
        match (self.schema_version, self.artifact_manifest_schema) {
            (Self::SCHEMA_VERSION, Some(ArtifactManifest::SCHEMA_VERSION)) => Ok(()),
            (Self::SCHEMA_VERSION, recorded) => {
                Err(crate::OniroError::ArtifactCompatibility(format!(
                    "run metadata schema {} requires artifact manifest schema {}, recorded {recorded:?}",
                    Self::SCHEMA_VERSION,
                    ArtifactManifest::SCHEMA_VERSION
                )))
            }
            (version, _) => Err(crate::OniroError::ArtifactCompatibility(format!(
                "unsupported run metadata schema {version} (supported: {})",
                Self::SCHEMA_VERSION
            ))),
        }
    }

    /// Refuse to PERSIST a non-finite `final_metric` — a diverged run must fail loudly here rather
    /// than leave an unloadable run directory behind.
    ///
    /// `final_metric` is a plain `f64` and `serde_json` writes NaN and ±inf as `null`. Without this
    /// check the write SUCCEEDS, and because `meta.json` is the completion marker (see
    /// `run/artifacts.rs`) the run then LOOKS complete — while every later read of it fails, since
    /// `from_slice` deserializes `null` into `f64` and errors. The failure therefore surfaces far
    /// from its cause, as a file-format problem, on resume or eval rather than on the run that
    /// diverged.
    ///
    /// It is not only Oniro that is misled. Downstream readers interpret this field as
    /// `serde_json::from_str(..).ok()` and report `None` as "no `final_metric` in `<path>`" — i.e.
    /// as a missing key, when the key is present and null. Refusing at the producer converts that
    /// into an error naming divergence, at the point where the divergence happened.
    pub(crate) fn validate_final_metric(&self) -> crate::Result<()> {
        if !self.final_metric.is_finite() {
            return Err(crate::OniroError::ArtifactCompatibility(format!(
                "run metadata final_metric must be finite, got {}; the run diverged (a non-finite \
                 metric serializes to JSON null, which no later read can load)",
                self.final_metric
            )));
        }
        Ok(())
    }

    pub(crate) fn validate_checkpoint_ledger(&self) -> crate::Result<()> {
        if self.checkpoints.is_empty() {
            return Err(crate::OniroError::ArtifactCompatibility(
                "run metadata checkpoint ledger must not be empty".to_string(),
            ));
        }
        if self.checkpoints.len() >= MAX_ARTIFACT_FILES {
            return Err(crate::OniroError::ArtifactCompatibility(format!(
                "run metadata lists {} checkpoint files, maximum is {} because meta.json occupies one manifest entry",
                self.checkpoints.len(),
                MAX_ARTIFACT_FILES - 1
            )));
        }
        let mut seen = BTreeSet::new();
        for file in &self.checkpoints {
            validate_artifact_filename(file)?;
            if file == "meta.json" || !seen.insert(file) {
                return Err(crate::OniroError::ArtifactCompatibility(format!(
                    "run metadata contains duplicate or reserved checkpoint filename {file:?}"
                )));
            }
        }
        Ok(())
    }

    #[cfg(feature = "gymnasium")]
    pub(crate) fn save_to(&self, target: &StableWriteTarget) -> crate::Result<()> {
        self.validate()?;
        target.atomic_write(&serde_json::to_vec_pretty(self)?, "run metadata")
    }

    /// Serialize this metadata through the same atomic write adapter as run orchestration.
    ///
    /// Native saves retain the parent resolved at entry through create, rename, sync and cleanup.
    /// Callers must prevent directory replacement until that initial open and untrusted concurrent
    /// edits of artifact leaf names. This API cannot recover a directory claimed by an earlier call.
    ///
    /// # Errors
    ///
    /// Returns an artifact-compatibility error if the metadata fails validation (schema version,
    /// manifest requirement, checkpoint ledger or a non-finite `final_metric`), a serialization
    /// error if it cannot be encoded, and an error if the atomic write to `path` fails.
    pub fn save(&self, path: impl AsRef<Path>) -> crate::Result<()> {
        self.validate()?;
        StableWriteTarget::open_all(path.as_ref(), "run metadata")?
            .atomic_write(&serde_json::to_vec_pretty(self)?, "run metadata")
    }
}
