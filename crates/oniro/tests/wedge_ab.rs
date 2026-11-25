//! Ignored, operator-run capture and comparison for GPU-resident training.
//!
//! Capture a baseline before a change, then compare after it on the same machine, adapter and
//! driver. Captures live in `target/wedge_ab/<source-id>/`; the source ID seals the Oniro Git
//! revision and tracked/untracked worktree input. `Cargo.lock` is hashed separately to identify
//! resolved package versions, registry checksums, and Git revisions; the enabled `wedge` feature is
//! recorded as the build selection. This does not hash the bytes of a dirty path dependency, so
//! capture and comparison require the same dependency sources and configuration.
//! Capture and comparison selectors are ignored GPU tests; ordinary runs use only pure tests here.

#![cfg(feature = "wedge")]

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::ffi::{CString, OsStr};
use std::io::{self, Error, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Barrier, Mutex, PoisonError};
use std::{env, fs, thread};

const SCHEMA: u32 = 1;
const FIXTURE_ROOT: &str = "target/wedge_ab";
const BASELINE_ENV: &str = "ONIRO_WEDGE_AB_BASELINE";
const MAX_TRAIN_ATTEMPTS: usize = 2;
static GPU_LOCK: Mutex<()> = Mutex::new(());

#[derive(Clone, Copy)]
struct TrainerSpec {
    name: &'static str,
    algo: &'static str,
    env: &'static str,
    pixel: Option<usize>,
    num_envs: usize,
    steps: u64,
    expected_points: usize,
}

// Six registered algorithm families, intersected with the resident trainer entry points in
// crates/oniro/src/wedge/{dqn,pixel,dreamer,dreamer_continuous,ppo,reinforce,sac,tdmpc2,
// tdmpc2_continuous}.rs. Keep names aligned with config and metrics output.
const TRAINERS: [TrainerSpec; 12] = [
    TrainerSpec {
        name: "reinforce_discrete",
        algo: "reinforce",
        env: "cartpole",
        pixel: None,
        num_envs: 32,
        steps: 4,
        expected_points: 4,
    },
    TrainerSpec {
        name: "reinforce_pixel",
        algo: "reinforce",
        env: "cartpole",
        pixel: Some(16),
        num_envs: 32,
        steps: 3,
        expected_points: 3,
    },
    TrainerSpec {
        name: "dqn_discrete",
        algo: "dqn",
        env: "cartpole",
        pixel: None,
        num_envs: 32,
        steps: 4,
        expected_points: 2,
    },
    TrainerSpec {
        name: "dqn_pixel",
        algo: "dqn",
        env: "cartpole",
        pixel: Some(16),
        num_envs: 32,
        steps: 3,
        expected_points: 2,
    },
    TrainerSpec {
        name: "ppo_discrete",
        algo: "ppo",
        env: "cartpole",
        pixel: None,
        num_envs: 32,
        steps: 4,
        expected_points: 4,
    },
    TrainerSpec {
        name: "ppo_continuous",
        algo: "ppo",
        env: "pendulum",
        pixel: None,
        num_envs: 32,
        steps: 4,
        expected_points: 4,
    },
    TrainerSpec {
        name: "sac_discrete",
        algo: "sac",
        env: "cartpole",
        pixel: None,
        num_envs: 32,
        steps: 4,
        expected_points: 2,
    },
    TrainerSpec {
        name: "sac_continuous",
        algo: "sac",
        env: "pendulum",
        pixel: None,
        num_envs: 32,
        steps: 4,
        expected_points: 2,
    },
    TrainerSpec {
        name: "tdmpc2_discrete",
        algo: "tdmpc2",
        env: "cartpole",
        pixel: None,
        num_envs: 32,
        steps: 4,
        expected_points: 2,
    },
    TrainerSpec {
        name: "tdmpc2_continuous",
        algo: "tdmpc2",
        env: "pendulum",
        pixel: None,
        num_envs: 32,
        steps: 4,
        expected_points: 2,
    },
    TrainerSpec {
        name: "dreamer_discrete",
        algo: "dreamer",
        env: "cartpole",
        pixel: None,
        num_envs: 32,
        steps: 4,
        expected_points: 2,
    },
    TrainerSpec {
        name: "dreamer_continuous",
        algo: "dreamer",
        env: "pendulum",
        pixel: None,
        num_envs: 32,
        steps: 4,
        expected_points: 2,
    },
];

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct BuildSource {
    revision: String,
    worktree_sha256: String,
    cargo_lock_sha256: String,
    feature_set: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct DeviceIdentity {
    host: String,
    adapter_name: String,
    adapter_backend: String,
    adapter_device_type: String,
    adapter_vendor: u32,
    adapter_device: u32,
    adapter_pci_bus_id: String,
    adapter_driver: String,
    adapter_driver_info: String,
    software: bool,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Capture {
    schema: u32,
    trainer: String,
    config_sha256: String,
    build_source: BuildSource,
    device: DeviceIdentity,
    seed: u64,
    trace_sha256: String,
    curve: Vec<f64>,
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crate manifest lives under workspace root")
        .to_path_buf()
}

fn bytes_hex(data: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(data.len() * 2);
    for byte in data {
        out.push(char::from(HEX[usize::from(byte >> 4)]));
        out.push(char::from(HEX[usize::from(byte & 15)]));
    }
    out
}

fn hash_part(hash: &mut Sha256, bytes: &[u8]) {
    hash.update((bytes.len() as u64).to_le_bytes());
    hash.update(bytes);
}

fn source_worktree_hash(root: &Path) -> Result<String, String> {
    let diff = git(
        root,
        &[
            "diff",
            "--binary",
            "--no-ext-diff",
            "--no-textconv",
            "HEAD",
            "--",
        ],
    )?;
    let paths = git(root, &["ls-files", "--others", "--exclude-standard", "-z"])?;
    let mut paths: Vec<&[u8]> = paths.split(|b| *b == 0).filter(|p| !p.is_empty()).collect();
    paths.sort_unstable();
    let mut hash = Sha256::new();
    hash.update(b"oniro-wedge-ab-worktree-v1\0");
    hash_part(&mut hash, &diff);
    for raw in paths {
        #[cfg(unix)]
        let path = {
            use std::os::unix::ffi::OsStrExt;
            root.join(OsStr::from_bytes(raw))
        };
        #[cfg(not(unix))]
        let path = root.join(std::str::from_utf8(raw).map_err(|e| format!("non-UTF-8 path: {e}"))?);
        let meta =
            fs::symlink_metadata(&path).map_err(|e| format!("inspect {}: {e}", path.display()))?;
        hash_part(&mut hash, raw);
        if meta.file_type().is_symlink() {
            hash.update(b"symlink\0");
            let target = fs::read_link(&path)
                .map_err(|e| format!("read symlink {}: {e}", path.display()))?;
            #[cfg(unix)]
            {
                use std::os::unix::ffi::OsStrExt;
                hash_part(&mut hash, target.as_os_str().as_bytes());
            }
            #[cfg(not(unix))]
            hash_part(&mut hash, target.to_string_lossy().as_bytes());
        } else if meta.is_file() {
            hash.update(b"file\0");
            hash_part(
                &mut hash,
                &fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?,
            );
        } else {
            return Err(format!("unsupported untracked path {}", path.display()));
        }
    }
    Ok(bytes_hex(&hash.finalize()))
}

fn git(root: &Path, args: &[&str]) -> Result<Vec<u8>, String> {
    let out = Command::new("git")
        .args(args)
        .current_dir(root)
        .output()
        .map_err(|e| format!("run git {}: {e}", args.join(" ")))?;
    if !out.status.success() {
        return Err(format!(
            "git {} failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(out.stdout)
}

fn build_source() -> Result<BuildSource, String> {
    let root = workspace_root();
    let revision = String::from_utf8(git(&root, &["rev-parse", "HEAD"])?)
        .map_err(|e| e.to_string())?
        .trim()
        .to_owned();
    let lock = fs::read(root.join("Cargo.lock")).map_err(|e| format!("read Cargo.lock: {e}"))?;
    Ok(BuildSource {
        revision,
        worktree_sha256: source_worktree_hash(&root)?,
        cargo_lock_sha256: bytes_hex(&Sha256::digest(lock)),
        feature_set: vec!["wedge".to_owned()],
    })
}

fn same_build_source(before: &BuildSource, now: &BuildSource) -> bool {
    before == now
}

fn config(spec: TrainerSpec, root: &Path) -> oniro::RunConfig {
    let mut config = oniro::RunConfig::default()
        .with_run_root(root.join("runs"))
        .with_slug(spec.name)
        .with_timestamp("2000-01-01T00-00-00Z")
        .with_steps(spec.steps);
    spec.algo.clone_into(&mut config.train.algo);
    spec.env.clone_into(&mut config.train.env);
    config.train.pixel = spec.pixel;
    config.run.num_envs = spec.num_envs;
    config.run.tier = oniro::Tier::Gpu;
    config.run.seed = seed(spec);
    config
}

fn effective_config_hash(config: &oniro::RunConfig) -> String {
    let mut config = config.clone();
    config.run.root = PathBuf::from("<artifact-root>");
    bytes_hex(&Sha256::digest(
        serde_json::to_vec(&config).expect("RunConfig serializes"),
    ))
}

fn device_identity() -> Result<DeviceIdentity, String> {
    let host = env::var("HOSTNAME")
        .or_else(|_| env::var("COMPUTERNAME"))
        .map_err(|_| {
            "set HOSTNAME or COMPUTERNAME so capture and compare can verify the machine".to_owned()
        })?;
    if host.trim().is_empty() {
        return Err("HOSTNAME or COMPUTERNAME is empty".to_owned());
    }
    let adapter = pollster::block_on(async {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
                apply_limit_buckets: false,
            })
            .await
            .ok()
    })
    .ok_or_else(|| "no physical WebGPU adapter available".to_owned())?;
    let info = adapter.get_info();
    let training_adapter = pollster::block_on(oniro::try_init_webgpu())
        .map_err(|error| format!("Oniro WebGPU initialization failed: {error}"))?
        .ok_or_else(|| "Oniro WebGPU initialization found no adapter".to_owned())?;
    let adapter_name = if info.name.is_empty() {
        format!("{:?}", info.backend)
    } else {
        format!("{} ({:?})", info.name, info.backend)
    };
    if adapter_name != training_adapter.adapter_name {
        return Err(format!(
            "adapter probe selected {:?}, Oniro selected {:?}",
            adapter_name, training_adapter.adapter_name
        ));
    }
    if info.name.trim().is_empty()
        || info.driver.trim().is_empty()
        || info.driver_info.trim().is_empty()
        || info.device_pci_bus_id.is_empty()
    {
        return Err(format!(
            "adapter does not report enough identity to guarantee same-device/driver comparison: {info:?}"
        ));
    }
    let software = info.device_type == wgpu::DeviceType::Cpu || training_adapter.is_software;
    if software {
        return Err(format!(
            "A/B capture requires a physical GPU; found {info:?}"
        ));
    }
    Ok(DeviceIdentity {
        host,
        adapter_name,
        adapter_backend: format!("{:?}", info.backend),
        adapter_device_type: format!("{:?}", info.device_type),
        adapter_vendor: info.vendor,
        adapter_device: info.device,
        adapter_pci_bus_id: info.device_pci_bus_id,
        adapter_driver: info.driver,
        adapter_driver_info: info.driver_info,
        software,
    })
}

fn ensure_same_device(before: &DeviceIdentity, now: &DeviceIdentity) -> Result<(), String> {
    if before == now {
        Ok(())
    } else {
        Err(format!(
            "capture device differs: before={before:?}, now={now:?}"
        ))
    }
}

fn seed(spec: TrainerSpec) -> u64 {
    // Stable per-trainer seed derived from one fixed seed and trainer name; no platform RNG.
    let digest =
        Sha256::digest([b"oniro-wedge-ab-seed-v1\0".as_slice(), spec.name.as_bytes()].concat());
    u64::from_le_bytes(digest[..8].try_into().expect("8-byte seed"))
}

fn trace_hash(curve: &[f64]) -> String {
    let mut hash = Sha256::new();
    hash.update(b"oniro-wedge-ab-trace-f64-v1\0");
    hash_part(&mut hash, &(curve.len() as u64).to_le_bytes());
    for value in curve {
        hash.update(value.to_bits().to_le_bytes());
    }
    bytes_hex(&hash.finalize())
}

fn run_curve(spec: TrainerSpec, root: &Path) -> Result<Vec<f64>, String> {
    retry_training(|attempt| {
        let attempt_root = root.join(format!("attempt-{attempt}"));
        let config = config(spec, &attempt_root);
        match oniro::run_training(&config) {
            Ok(result) => {
                let raw = fs::read_to_string(result.metrics_path())
                    .map_err(|e| format!("read metrics: {e}"))?;
                let curve = raw
                    .lines()
                    .filter(|line| !line.trim().is_empty())
                    .map(|line| {
                        let event: oniro::MetricEvent =
                            serde_json::from_str(line).map_err(|e| format!("parse metric: {e}"))?;
                        event
                            .values()
                            .get("return")
                            .copied()
                            .ok_or_else(|| "metric lacks return".to_owned())
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(curve)
            }
            Err(error) => Err(error.to_string()),
        }
    })
    .map_err(|error| format!("training failed after {MAX_TRAIN_ATTEMPTS} attempts: {error}"))
}

fn retry_training<T>(mut attempt: impl FnMut(usize) -> Result<T, String>) -> Result<T, String> {
    let mut last_error = String::new();
    for index in 0..MAX_TRAIN_ATTEMPTS {
        match attempt(index) {
            Ok(value) => return Ok(value),
            Err(error) => last_error = error,
        }
    }
    Err(last_error)
}

fn fixture_dir(source: &BuildSource) -> PathBuf {
    workspace_root().join(FIXTURE_ROOT).join(source_id(source))
}

fn source_id(source: &BuildSource) -> String {
    let mut hash = Sha256::new();
    hash.update(serde_json::to_vec(source).expect("build source serializes"));
    bytes_hex(&hash.finalize())
}

fn valid_selector(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 64
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

fn publish_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = path
        .parent()
        .ok_or_else(|| "fixture path has no parent".to_owned())?;
    fs::create_dir_all(parent).map_err(|e| format!("create fixture directory: {e}"))?;
    let mut file = tempfile::Builder::new()
        .prefix(".wedge-ab-")
        .tempfile_in(parent)
        .map_err(|e| format!("create staging fixture: {e}"))?;
    file.write_all(bytes)
        .map_err(|e| format!("write fixture: {e}"))?;
    file.as_file()
        .sync_all()
        .map_err(|e| format!("sync fixture: {e}"))?;
    file.persist_noclobber(path)
        .map_err(|e| format!("publish fixture {}: {}", path.display(), e.error))?;
    Ok(())
}

fn publish_fixture_slot(
    final_slot: &Path,
    produce: impl FnOnce(&Path) -> Result<(), String>,
) -> Result<(), String> {
    ensure_fixture_absent(final_slot)?;
    let parent = final_slot
        .parent()
        .ok_or_else(|| "fixture slot has no parent".to_owned())?;
    fs::create_dir_all(parent).map_err(|e| format!("create fixture slot parent: {e}"))?;
    let staging = tempfile::Builder::new()
        .prefix(".wedge-ab-staging-")
        .tempdir_in(parent)
        .map_err(|e| format!("create fixture staging directory: {e}"))?;
    produce(staging.path())?;
    ensure_fixture_absent(final_slot)?;
    rename_directory_noreplace(staging.path(), final_slot)
        .map_err(|e| format!("publish fixture slot {}: {e}", final_slot.display()))
}

fn ensure_fixture_absent(path: &Path) -> Result<(), String> {
    match fs::symlink_metadata(path) {
        Ok(_) => Err(format!("fixture slot {} already exists", path.display())),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(format!("inspect fixture slot {}: {error}", path.display())),
    }
}

#[cfg(any(
    target_os = "linux",
    target_os = "android",
    target_os = "freebsd",
    target_os = "redox"
))]
fn rename_directory_noreplace(from: &Path, to: &Path) -> io::Result<()> {
    use std::os::unix::ffi::OsStrExt;
    let from = CString::new(from.as_os_str().as_bytes())
        .map_err(|_| Error::from(ErrorKind::InvalidInput))?;
    let to = CString::new(to.as_os_str().as_bytes())
        .map_err(|_| Error::from(ErrorKind::InvalidInput))?;
    // renameat2(RENAME_NOREPLACE) makes publication atomic and refuses to replace even an empty
    // destination directory created after the second absence check.
    // SAFETY: both paths are live NUL-terminated C strings for the call; AT_FDCWD and the flag
    // are valid arguments, and renameat2 does not retain either pointer.
    let result = unsafe {
        libc::renameat2(
            libc::AT_FDCWD,
            from.as_ptr(),
            libc::AT_FDCWD,
            to.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    };
    if result == 0 {
        Ok(())
    } else {
        Err(Error::last_os_error())
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn rename_directory_noreplace(from: &Path, to: &Path) -> io::Result<()> {
    use std::os::unix::ffi::OsStrExt;
    let from = CString::new(from.as_os_str().as_bytes())
        .map_err(|_| Error::from(ErrorKind::InvalidInput))?;
    let to = CString::new(to.as_os_str().as_bytes())
        .map_err(|_| Error::from(ErrorKind::InvalidInput))?;
    // renamex_np(RENAME_EXCL) has the same no-clobber property on Apple platforms.
    // SAFETY: both paths are live NUL-terminated C strings for the call, and renamex_np does not
    // retain either pointer.
    let result = unsafe { libc::renamex_np(from.as_ptr(), to.as_ptr(), libc::RENAME_EXCL) };
    if result == 0 {
        Ok(())
    } else {
        Err(Error::last_os_error())
    }
}

#[cfg(windows)]
fn rename_directory_noreplace(from: &Path, to: &Path) -> std::io::Result<()> {
    use std::iter;
    use std::os::windows::ffi::OsStrExt;

    #[link(name = "Kernel32")]
    unsafe extern "system" {
        #[link_name = "MoveFileW"]
        fn move_file_w(existing: *const u16, new: *const u16) -> i32;
    }

    let from: Vec<u16> = from
        .as_os_str()
        .encode_wide()
        .chain(iter::once(0))
        .collect();
    let to: Vec<u16> = to.as_os_str().encode_wide().chain(iter::once(0)).collect();
    // SAFETY: both paths are live NUL-terminated UTF-16 buffers for the call. MoveFileW does not
    // retain either pointer and fails rather than replacing an existing destination.
    let result = unsafe { move_file_w(from.as_ptr(), to.as_ptr()) };
    if result != 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "redox",
    windows
)))]
fn rename_directory_noreplace(_from: &Path, _to: &Path) -> std::io::Result<()> {
    Err(Error::new(
        ErrorKind::Unsupported,
        "atomic no-clobber directory publication is unsupported on this platform",
    ))
}

#[test]
#[ignore = "GPU capture; run before the change, then use the resulting source-id directory as ONIRO_WEDGE_AB_BASELINE"]
fn capture_resident_ab_baseline() {
    let _gpu_guard = GPU_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let source = build_source().unwrap_or_else(|e| panic!("identify build source: {e}"));
    let device = device_identity().unwrap_or_else(|e| panic!("identify GPU: {e}"));
    let directory = fixture_dir(&source);
    eprintln!(
        "wedge_ab: capture source-id {}",
        directory
            .file_name()
            .expect("source slot has a final path component")
            .to_string_lossy()
    );
    let tmp = tempfile::tempdir().expect("temporary run directory");
    publish_fixture_slot(&directory, |staging| {
        for spec in TRAINERS {
            let config = config(spec, tmp.path());
            let curve = run_curve(spec, tmp.path()).map_err(|e| format!("{}: {e}", spec.name))?;
            let capture = Capture {
                schema: SCHEMA,
                trainer: spec.name.to_owned(),
                config_sha256: effective_config_hash(&config),
                build_source: source.clone(),
                device: device.clone(),
                seed: seed(spec),
                trace_sha256: trace_hash(&curve),
                curve,
            };
            let path = staging.join(format!("{}.json", spec.name));
            let json = serde_json::to_vec_pretty(&capture)
                .map_err(|e| format!("{}: serialize capture: {e}", spec.name))?;
            publish_atomic(&path, &json).map_err(|e| format!("{}: {e}", spec.name))?;
        }
        Ok(())
    })
    .unwrap_or_else(|e| panic!("publish capture directory: {e}"));
}

#[test]
#[ignore = "GPU comparison; set ONIRO_WEDGE_AB_BASELINE to the capture directory name"]
fn compare_resident_ab_against_baseline() {
    let _gpu_guard = GPU_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let selected = env::var(BASELINE_ENV)
        .expect("set ONIRO_WEDGE_AB_BASELINE to captured source-id directory");
    assert!(valid_selector(&selected), "invalid baseline selector");
    let baseline_dir = workspace_root().join(FIXTURE_ROOT).join(&selected);
    let source = build_source().unwrap_or_else(|e| panic!("identify build source: {e}"));
    let device = device_identity().unwrap_or_else(|e| panic!("identify GPU: {e}"));
    let tmp = tempfile::tempdir().expect("temporary run directory");
    for spec in TRAINERS {
        let raw = fs::read(baseline_dir.join(format!("{}.json", spec.name)))
            .unwrap_or_else(|e| panic!("{}: read baseline: {e}", spec.name));
        let before: Capture = serde_json::from_slice(&raw)
            .unwrap_or_else(|e| panic!("{}: parse baseline: {e}", spec.name));
        assert_eq!(
            fixture_dir(&before.build_source).file_name(),
            Some(OsStr::new(&selected)),
            "{}: fixture directory does not match captured source identity",
            spec.name
        );
        assert_eq!(before.schema, SCHEMA, "{}: fixture schema", spec.name);
        assert_eq!(before.trainer, spec.name, "{}: trainer", spec.name);
        assert_eq!(
            before.config_sha256,
            effective_config_hash(&config(spec, tmp.path())),
            "{}: config fingerprint",
            spec.name
        );
        assert_eq!(before.seed, seed(spec), "{}: seed", spec.name);
        assert_eq!(
            before.trace_sha256,
            trace_hash(&before.curve),
            "{}: stored trace checksum",
            spec.name
        );
        ensure_same_device(&before.device, &device)
            .unwrap_or_else(|e| panic!("{}: {e}", spec.name));
        assert!(
            !same_build_source(&before.build_source, &source),
            "{}: capture and comparison use identical build source; refusing self-comparison",
            spec.name
        );
        assert!(
            before.curve.iter().all(|point| point.is_finite()),
            "{}: baseline curve contains non-finite points",
            spec.name
        );
        let after = run_curve(spec, tmp.path()).unwrap_or_else(|e| panic!("{}: {e}", spec.name));
        assert!(
            after.iter().all(|point| point.is_finite()),
            "{}: comparison curve contains non-finite points",
            spec.name
        );
        if let Some(divergence) = first_divergence(&before.curve, &after) {
            panic!(
                "{}: first trace divergence at {}: before={:?}, after={:?}, ULP={}",
                spec.name, divergence.index, divergence.before, divergence.after, divergence.ulps
            );
        }
        assert_eq!(
            before.curve.len(),
            after.len(),
            "{}: trace length",
            spec.name
        );
    }
}

#[test]
#[ignore = "physical GPU regression check; run explicitly with wedge_ab selectors"]
fn resident_curves_are_finite_and_expected_length() {
    let _gpu_guard = GPU_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let tmp = tempfile::tempdir().expect("temporary run directory");
    for spec in TRAINERS {
        let curve = run_curve(spec, tmp.path()).unwrap_or_else(|e| panic!("{}: {e}", spec.name));
        assert_eq!(
            curve.len(),
            spec.expected_points,
            "{}: return curve length",
            spec.name
        );
        assert!(
            curve.iter().all(|point| point.is_finite()),
            "{}: return curve contains a non-finite point",
            spec.name
        );
    }
}

struct Divergence {
    index: usize,
    before: f64,
    after: f64,
    ulps: u64,
}
fn first_divergence(before: &[f64], after: &[f64]) -> Option<Divergence> {
    before
        .iter()
        .zip(after)
        .enumerate()
        .find(|(_, (a, b))| a.to_bits() != b.to_bits() && !(a.is_nan() && b.is_nan()))
        .map(|(index, (&before, &after))| {
            let ulps = if before.is_nan()
                || after.is_nan()
                || before.is_sign_negative() != after.is_sign_negative()
            {
                u64::MAX
            } else {
                before.to_bits().abs_diff(after.to_bits())
            };
            Divergence {
                index,
                before,
                after,
                ulps,
            }
        })
}

#[test]
fn pure_wedge_ab_contracts() {
    assert_eq!(
        TRAINERS.len(),
        12,
        "resident trainer matrix has twelve cells"
    );
    assert!(
        TRAINERS
            .iter()
            .all(|s| s.steps > 0 && s.expected_points > 0),
        "every resident trainer has a nonempty run and expected curve"
    );
    assert!(
        valid_selector("fixture-01_A"),
        "portable source-id selector is accepted"
    );
    assert!(
        !valid_selector("../private"),
        "path traversal selector is refused"
    );
    let source = BuildSource {
        revision: "r1".into(),
        worktree_sha256: "w1".into(),
        cargo_lock_sha256: "l1".into(),
        feature_set: vec!["wedge".into()],
    };
    assert!(
        same_build_source(&source, &source),
        "identical source inputs compare equal"
    );
    assert!(
        !same_build_source(
            &source,
            &BuildSource {
                revision: "r2".into(),
                ..source.clone()
            }
        ),
        "different source revisions do not compare equal"
    );
    assert_eq!(
        source_id(&source).len(),
        64,
        "source slot ID is a SHA-256 digest"
    );
    assert_ne!(
        source_id(&source),
        source_id(&BuildSource {
            cargo_lock_sha256: "l2".into(),
            ..source.clone()
        }),
        "lockfile identity contributes to the fixture slot"
    );
    assert!(
        ensure_same_device(&device("host-a", "driver-a"), &device("host-a", "driver-a")).is_ok(),
        "matching reported device identities are accepted"
    );
    assert!(
        ensure_same_device(&device("host-a", "driver-a"), &device("host-b", "driver-a")).is_err(),
        "a host mismatch is refused"
    );
    assert!(
        ensure_same_device(&device("host-a", "driver-a"), &device("host-a", "driver-b")).is_err(),
        "a driver mismatch is refused"
    );
    let mut other_adapter = device("host-a", "driver-a");
    other_adapter.adapter_pci_bus_id = "0000:02:00.0".into();
    assert!(
        ensure_same_device(&device("host-a", "driver-a"), &other_adapter).is_err(),
        "a PCI adapter mismatch is refused"
    );
    assert!(
        first_divergence(&[1.0, 2.0], &[1.0, 2.0]).is_none(),
        "equal return traces have no divergence"
    );
    assert_eq!(
        first_divergence(&[1.0], &[f64::from_bits(1.0f64.to_bits() + 1)])
            .expect("one-bit divergence is found")
            .ulps,
        1,
        "one-bit return difference reports one ULP"
    );
    assert_ne!(
        seed(TRAINERS[0]),
        seed(TRAINERS[1]),
        "trainer seeds are independently derived"
    );
    assert_eq!(
        trace_hash(&[1.0]),
        trace_hash(&[1.0]),
        "identical traces have equal digests"
    );
    assert_ne!(
        trace_hash(&[1.0]),
        trace_hash(&[2.0]),
        "changed traces have different digests"
    );
}

fn device(host: &str, driver: &str) -> DeviceIdentity {
    DeviceIdentity {
        host: host.into(),
        adapter_name: "fixture GPU".into(),
        adapter_backend: "Vulkan".into(),
        adapter_device_type: "DiscreteGpu".into(),
        adapter_vendor: 1,
        adapter_device: 2,
        adapter_pci_bus_id: "0000:01:00.0".into(),
        adapter_driver: driver.into(),
        adapter_driver_info: "fixture".into(),
        software: false,
    }
}

#[test]
fn non_utf8_worktree_path_bytes_are_supported_on_unix() {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        use std::os::unix::fs::OpenOptionsExt;
        let temp = tempfile::tempdir().expect("temporary repository");
        assert!(
            Command::new("git")
                .args(["init", "--quiet"])
                .current_dir(temp.path())
                .status()
                .expect("git init starts")
                .success(),
            "temporary Git repository initializes"
        );
        assert!(
            Command::new("git")
                .args([
                    "-c",
                    "user.name=Test",
                    "-c",
                    "user.email=test@example.invalid",
                    "commit",
                    "--allow-empty",
                    "-m",
                    "init"
                ])
                .current_dir(temp.path())
                .status()
                .expect("test commit starts")
                .success(),
            "temporary Git baseline commit succeeds"
        );
        let path = OsStr::from_bytes(b"bad-\xff-name");
        let file_path = temp.path().join(path);
        fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(file_path)
            .expect("create non-UTF-8 test file")
            .write_all(b"fixture")
            .expect("write non-UTF-8 test file");
        assert_eq!(
            source_worktree_hash(temp.path())
                .expect("Git worktree hashing accepts non-UTF-8 path")
                .len(),
            64,
            "non-UTF-8 untracked path hashes successfully"
        );
    }
}

#[test]
fn atomic_publish_refuses_to_replace_existing_fixture() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let path = tmp.path().join("capture.json");
    publish_atomic(&path, b"first").expect("first fixture publication succeeds");
    assert!(
        publish_atomic(&path, b"second").is_err(),
        "existing fixture file cannot be replaced"
    );
    assert_eq!(
        fs::read(path).expect("read first fixture"),
        b"first",
        "existing fixture bytes remain unchanged"
    );
}

#[test]
fn slot_publication_cleans_failed_stage_then_retries_complete_set() {
    let root = tempfile::tempdir().expect("tempdir");
    let final_slot = root.path().join("neutral-source-slot");
    let error = publish_fixture_slot(&final_slot, |staging| {
        fs::write(staging.join("partial.json"), b"partial").map_err(|e| e.to_string())?;
        Err("injected producer failure".to_owned())
    })
    .expect_err("failed producer must not publish");
    assert!(
        error.contains("injected producer failure"),
        "producer failure is surfaced"
    );
    assert!(
        fs::symlink_metadata(&final_slot).is_err(),
        "failed capture leaves no final slot"
    );
    assert_eq!(
        fs::read_dir(root.path())
            .expect("list failed stage parent")
            .count(),
        0,
        "failed stage is cleaned up"
    );

    publish_fixture_slot(&final_slot, |staging| {
        fs::write(staging.join("first.json"), b"first").map_err(|e| e.to_string())?;
        fs::write(staging.join("second.json"), b"second").map_err(|e| e.to_string())?;
        Ok(())
    })
    .expect("retry publishes complete slot");
    assert_eq!(
        fs::read(final_slot.join("first.json")).expect("read first slot member"),
        b"first",
        "retry publishes first member"
    );
    assert_eq!(
        fs::read(final_slot.join("second.json")).expect("read second slot member"),
        b"second",
        "retry publishes second member"
    );
    assert_eq!(
        fs::read_dir(root.path())
            .expect("list successful slot parent")
            .count(),
        1,
        "successful slot has no leftover stage"
    );
}

#[test]
fn slot_publication_refuses_existing_empty_and_nonempty_directories() {
    let root = tempfile::tempdir().expect("tempdir");
    let final_slot = root.path().join("neutral-source-slot");
    fs::create_dir(&final_slot).expect("create empty collision slot");
    let empty_error =
        publish_fixture_slot(&final_slot, |_| Ok(())).expect_err("empty collision refused");
    assert!(
        empty_error.contains("already exists"),
        "empty existing directory is a collision"
    );
    assert_eq!(
        fs::read_dir(&final_slot)
            .expect("list empty collision slot")
            .count(),
        0,
        "empty collision directory remains unchanged"
    );

    fs::write(final_slot.join("existing.json"), b"original")
        .expect("create occupied collision fixture");
    let occupied_error =
        publish_fixture_slot(&final_slot, |_| Ok(())).expect_err("occupied collision refused");
    assert!(
        occupied_error.contains("already exists"),
        "nonempty existing directory is a collision"
    );
    assert_eq!(
        fs::read(final_slot.join("existing.json")).expect("read occupied fixture"),
        b"original"
    );
    assert_eq!(
        fs::read_dir(root.path())
            .expect("list collision slot parent")
            .count(),
        1,
        "collision leaves no staging directory"
    );
}

#[test]
fn slot_publication_refuses_empty_directory_created_during_capture() {
    let root = tempfile::tempdir().expect("tempdir");
    let final_slot = root.path().join("neutral-source-slot");
    let producer_target = final_slot.clone();
    let error = publish_fixture_slot(&final_slot, move |_| {
        fs::create_dir(&producer_target).map_err(|e| e.to_string())?;
        Ok(())
    })
    .expect_err("directory created during production must survive");
    assert!(
        error.contains("already exists"),
        "producer-created empty directory is rejected"
    );
    assert!(
        final_slot.is_dir(),
        "producer-created destination survives refusal"
    );
    assert_eq!(
        fs::read_dir(&final_slot)
            .expect("list producer-created slot")
            .count(),
        0,
        "destination remains empty"
    );
    assert_eq!(
        fs::read_dir(root.path())
            .expect("list producer-created slot parent")
            .count(),
        1,
        "staging directory is removed after collision"
    );
}

#[test]
fn concurrent_slot_publication_has_one_winner_and_never_replaces_it() {
    let root = tempfile::tempdir().expect("tempdir");
    let final_slot = root.path().join("neutral-source-slot");
    let barrier = Arc::new(Barrier::new(2));
    let mut workers = Vec::new();
    for payload in [b"first".as_slice(), b"second".as_slice()] {
        let target = final_slot.clone();
        let barrier = barrier.clone();
        let payload = payload.to_vec();
        workers.push(thread::spawn(move || {
            publish_fixture_slot(&target, |staging| {
                fs::write(staging.join("payload"), payload).map_err(|e| e.to_string())?;
                barrier.wait();
                Ok(())
            })
        }));
    }
    let outcomes = workers
        .into_iter()
        .map(|worker| worker.join().expect("publisher thread joins"))
        .collect::<Vec<_>>();
    assert_eq!(
        outcomes.iter().filter(|result| result.is_ok()).count(),
        1,
        "one capture publishes the slot"
    );
    assert_eq!(
        outcomes.iter().filter(|result| result.is_err()).count(),
        1,
        "concurrent collision is refused"
    );
    let payload = fs::read(final_slot.join("payload")).expect("read winning slot payload");
    assert!(
        payload == b"first" || payload == b"second",
        "published directory belongs to one complete producer"
    );
    assert_eq!(
        fs::read_dir(root.path())
            .expect("list concurrent slot parent")
            .count(),
        1,
        "losing stage is cleaned up"
    );
}

#[test]
fn retry_policy_reaches_success_and_bounds_failures() {
    let mut count = 0;
    assert_eq!(
        retry_training(|_| {
            count += 1;
            if count == 1 {
                Err("transient".to_owned())
            } else {
                Ok(7)
            }
        }),
        Ok(7),
        "a transient training failure retries successfully"
    );
    assert_eq!(
        count, MAX_TRAIN_ATTEMPTS,
        "successful retry count is bounded"
    );
    count = 0;
    assert_eq!(
        retry_training(|_| {
            count += 1;
            Err::<usize, String>("failed".to_owned())
        }),
        Err("failed".to_owned()),
        "persistent training error is returned"
    );
    assert_eq!(count, MAX_TRAIN_ATTEMPTS, "failure retry count is bounded");
}
