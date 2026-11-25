//! Design probes, not a production security guarantee. A retained directory capability
//! protects later operations; it cannot identify what `mkdirat` created before the first open.

use crate::run_metadata;
use crate::run_metadata::{StableWriteTarget, WriteDirectory};
use cap_primitives::fs as cap_fs;
use std::fs;
use std::fs::File;
use std::os::unix::fs::MetadataExt;
use std::path::Path;

fn write_with_retained_authority(directory: File, name: &str) {
    use std::io::Write;
    let staged_name = format!("{name}-tmp");
    let target = StableWriteTarget {
        directory: WriteDirectory {
            handle: directory.into(),
        },
        name: staged_name.clone().into(),
    };
    let mut file = target
        .create_new("design probe")
        .expect("design probe creates a temporary artifact");
    file.write_all(b"owned artifact")
        .expect("design probe writes its artifact");
    file.sync_all().expect("design probe syncs its artifact");
    cap_fs::rename(
        &target.directory.handle,
        Path::new(&staged_name),
        &target.directory.handle,
        Path::new(name),
    )
    .expect("design probe renames within its retained directory");
    let mut options = cap_fs::OpenOptions::new();
    options.read(true);
    cap_fs::open(&target.directory.handle, Path::new("."), &options)
        .expect("design probe reopens its retained directory")
        .sync_all()
        .expect("design probe syncs its retained directory");
}

#[test]
fn retained_handle_keeps_writes_on_the_opened_directory_after_replacement() {
    let root = tempfile::tempdir().expect("tempdir succeeds");
    let path = root.path().join("run");
    fs::create_dir(&path).expect("create_dir succeeds");
    let handle = run_metadata::open_directory_nofollow(&path, "design probe")
        .expect("open_directory_nofollow succeeds");
    let original = root.path().join("original-run");
    fs::rename(&path, &original).expect("rename succeeds");
    fs::create_dir(&path).expect("create_dir succeeds");
    fs::write(path.join("sentinel"), b"replacement").expect("write succeeds");

    write_with_retained_authority(handle, "config.toml");
    assert_eq!(
        fs::read(original.join("config.toml")).expect("read succeeds"),
        b"owned artifact"
    );
    assert!(!path.join("config.toml").exists());
    assert_eq!(
        fs::read(path.join("sentinel")).expect("read succeeds"),
        b"replacement"
    );
}

#[test]
fn create_then_open_cannot_authenticate_the_created_run_or_staging_directory() {
    for (name, artifact) in [
        ("run", "config.toml"),
        (".checkpoints-staging", "policy.safetensors"),
    ] {
        let root = tempfile::tempdir().expect("tempdir succeeds");
        let parent_path = root.path().join("selected-parent");
        fs::create_dir(&parent_path).expect("create_dir succeeds");
        let parent = cap_fs::open_ambient_dir(&parent_path, cap_primitives::ambient_authority())
            .expect("open_ambient_dir succeeds");
        let external = root.path().join("external");
        fs::create_dir(&external).expect("create_dir succeeds");
        fs::write(external.join("sentinel"), b"external directory").expect("write succeeds");
        if name == "run" {
            fs::create_dir(external.join(".checkpoints-staging")).expect("create_dir succeeds");
        }
        let external_inode = fs::metadata(&external).expect("metadata succeeds").ino();

        cap_fs::create_dir(&parent, Path::new(name), &cap_fs::DirOptions::new())
            .expect("create_dir succeeds");
        let claimed = parent_path.join(name);
        let original = root.path().join("actually-created");
        // Deterministic adversarial scheduling between the two real capability syscalls.
        fs::rename(&claimed, &original).expect("rename succeeds");
        fs::rename(&external, &claimed).expect("rename succeeds");
        // Even a stat/open identity comparison accepts this substitution if the adversary
        // wins before the first stat. The create call returned no inode/handle to compare.
        let observed_before_open = fs::symlink_metadata(&claimed)
            .expect("symlink_metadata succeeds")
            .ino();
        let opened = cap_fs::open_dir_nofollow(&parent, Path::new(name))
            .expect("open_dir_nofollow succeeds");
        assert_eq!(
            opened.metadata().expect("metadata succeeds").ino(),
            external_inode
        );
        assert_eq!(
            opened.metadata().expect("metadata succeeds").ino(),
            observed_before_open
        );

        write_with_retained_authority(opened, artifact);
        assert!(!original.join(artifact).exists());
        assert_eq!(
            fs::read(claimed.join(artifact)).expect("read succeeds"),
            b"owned artifact"
        );
        assert_eq!(
            fs::read(claimed.join("sentinel")).expect("read succeeds"),
            b"external directory"
        );
    }
}
