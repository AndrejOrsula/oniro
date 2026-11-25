#[cfg(test)]
/// Write `meta.json` using the checkpoint layer's staged commit. Metadata is the completion marker,
/// so a failed write cannot truncate an older valid marker in place.
fn save_meta(meta: &RunMeta, path: &Path) -> crate::Result<()> {
    meta.save(path)
}

fn read_bounded_file(input: fs::File, max_bytes: usize, label: &str) -> crate::Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(max_bytes.min(8 * 1024));
    input
        .take(u64::try_from(max_bytes).expect("artifact read limit fits u64") + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > max_bytes {
        return Err(crate::OniroError::ArtifactCompatibility(format!(
            "{label} exceeds the {max_bytes}-byte read limit"
        )));
    }
    Ok(bytes)
}

#[expect(
    clippy::case_sensitive_file_extension_comparisons,
    reason = "Checkpoint limits preserve the historical lowercase suffix classification; no API promises case-insensitive artifact extensions."
)]
#[must_use]
fn checkpoint_file_limit(file: &str) -> u64 {
    match file {
        "meta.json" => u64::try_from(MAX_RUN_META_BYTES).expect("metadata limit fits u64"),
        "replay.json" => MAX_JSON_REPLAY_BYTES,
        _ if file.ends_with(".json") => MAX_SMALL_JSON_ARTIFACT_BYTES,
        _ => MAX_CHECKPOINT_FILE_BYTES,
    }
}

fn digest_checkpoint_file(
    mut input: fs::File,
    mut output: Option<&mut fs::File>,
    generation: u64,
    file: &str,
    total_bytes: &mut u64,
) -> crate::Result<String> {
    let file_limit = checkpoint_file_limit(file);
    let declared_bytes = input.metadata()?.len();
    if declared_bytes > file_limit {
        return Err(crate::OniroError::ArtifactCompatibility(format!(
            "checkpoint generation {generation} file {file:?} exceeds its {file_limit}-byte read limit"
        )));
    }
    if declared_bytes > MAX_CHECKPOINT_SET_BYTES.saturating_sub(*total_bytes) {
        return Err(crate::OniroError::ArtifactCompatibility(format!(
            "checkpoint generation {generation} exceeds the {MAX_CHECKPOINT_SET_BYTES}-byte aggregate read limit"
        )));
    }

    #[cfg(test)]
    tests::CHECKPOINT_DIGEST_PASSES.with(|passes| passes.set(passes.get() + 1));
    let mut digest = Sha256::new();
    let mut buffer = vec![0_u8; 64 * 1024];
    let mut file_bytes = 0_u64;
    loop {
        let read = input.read(&mut buffer).map_err(|error| {
            crate::OniroError::ArtifactCompatibility(format!(
                "checkpoint integrity failed for generation {generation} file {file:?}: {error}"
            ))
        })?;
        if read == 0 {
            break;
        }
        let read = u64::try_from(read).expect("checkpoint read chunk fits u64");
        file_bytes = file_bytes.checked_add(read).ok_or_else(|| {
            crate::OniroError::ArtifactCompatibility(format!(
                "checkpoint generation {generation} file {file:?} byte count overflowed"
            ))
        })?;
        if file_bytes > file_limit {
            return Err(crate::OniroError::ArtifactCompatibility(format!(
                "checkpoint generation {generation} file {file:?} exceeds its {file_limit}-byte read limit"
            )));
        }
        *total_bytes = total_bytes.checked_add(read).ok_or_else(|| {
            crate::OniroError::ArtifactCompatibility(format!(
                "checkpoint generation {generation} aggregate byte count overflowed"
            ))
        })?;
        if *total_bytes > MAX_CHECKPOINT_SET_BYTES {
            return Err(crate::OniroError::ArtifactCompatibility(format!(
                "checkpoint generation {generation} exceeds the {MAX_CHECKPOINT_SET_BYTES}-byte aggregate read limit"
            )));
        }
        let read = usize::try_from(read).expect("checkpoint read chunk originated as usize");
        digest.update(&buffer[..read]);
        if let Some(output) = output.as_deref_mut() {
            output.write_all(&buffer[..read])?;
        }
    }
    if let Some(output) = output {
        output.flush()?;
    }
    Ok(format!("sha256:{}", lower_hex(&digest.finalize())))
}

fn copy_and_sha256_file(
    input: fs::File,
    destination: &Path,
    generation: u64,
    file: &str,
    total_bytes: &mut u64,
) -> crate::Result<String> {
    let mut output = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(destination)?;
    digest_checkpoint_file(input, Some(&mut output), generation, file, total_bytes)
}

fn snapshot_required_files(
    source_dir: &Path,
    generation: u64,
    required_files: &[String],
    expected_sha256: &BTreeMap<String, String>,
) -> crate::Result<CheckpointSnapshot> {
    let context = format!("checkpoint generation {generation}");
    let source_dir = ArtifactDirectory::open(source_dir, &context)?;
    let snapshot = CheckpointSnapshot::try_new()?;
    let destination_dir = snapshot.checkpoint_dir();
    let mut total_bytes = 0;
    for file in required_files {
        let input = source_dir.open_required_file(&context, file)?;
        let actual = copy_and_sha256_file(
            input,
            &destination_dir.join(file),
            generation,
            file,
            &mut total_bytes,
        )?;
        let expected = expected_sha256
            .get(file)
            .expect("manifest validation established one digest per required file");
        if actual != *expected {
            return Err(crate::OniroError::ArtifactCompatibility(format!(
                "checkpoint integrity failed for generation {generation} file {file:?}: SHA-256 digest mismatch (expected {expected}, found {actual})"
            )));
        }
    }
    Ok(snapshot)
}

fn bind_manifest_files(
    dir: &ArtifactDirectory,
    manifest: &ArtifactManifest,
) -> crate::Result<ArtifactManifest> {
    manifest.validate_draft()?;
    let context = format!("checkpoint generation {}", manifest.generation);
    let mut file_sha256 = BTreeMap::new();
    let mut total_bytes = 0;
    for file in &manifest.required_files {
        let input = dir.open_required_file(&context, file)?;
        file_sha256.insert(
            file.clone(),
            digest_checkpoint_file(input, None, manifest.generation, file, &mut total_bytes)?,
        );
    }
    manifest.clone().with_file_sha256(file_sha256)
}

#[expect(
    clippy::unnecessary_debug_formatting,
    reason = "the quoted Debug form of the file name is the established message text"
)]
fn reject_transient_files(dir: &WriteDirectory) -> crate::Result<()> {
    for name in dir.entries()? {
        if name.to_string_lossy().contains("-tmp") {
            return Err(crate::OniroError::ArtifactCompatibility(format!(
                "checkpoint generation contains uncommitted staging file {name:?}"
            )));
        }
    }
    Ok(())
}
