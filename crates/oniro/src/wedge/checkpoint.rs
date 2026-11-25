use crate::run_metadata::WriteDirectory;
use crate::toolkit::{self, checkpoint};
use burn::module::Module;
use burn::optim::ModuleOptimizer;
use burn::store::ModuleSnapshot;
#[cfg(test)]
use std::collections::BTreeMap;
#[cfg(test)]
use std::fs;
use std::path::Path;

/// Save a resident trainer's FULL state to `ckpt_dir`: the portable name-keyed inference
/// artefact (`policy.safetensors`, what `eval` reloads) PLUS the id-preserving module record
/// (`policy_state`) and the Adam optimiser moments (`policy_optim`) — the two a full-state
/// resume needs to continue training warm. Consumes `module` (the record save takes it by
/// value). Returns the saved filenames (empty when `ckpt_dir` is `None`).
///
/// Takes the optimiser, not its record: Burn 0.22's `ModuleOptimizer::to_record` reads every
/// moment back to host synchronously, which panics on wasm, so the record is built only once a
/// checkpoint directory exists. The browser adapters pass `None` and never read the moments.
pub(super) fn save_full_state<M>(
    module: M,
    optim: &ModuleOptimizer,
    ckpt_dir: Option<&WriteDirectory>,
) -> crate::Result<Vec<String>>
where
    M: Module + ModuleSnapshot,
{
    let Some(dir) = ckpt_dir else {
        return Ok(Vec::new());
    };
    toolkit::save_module_to::<_>(&module, &dir.file("policy.safetensors")?)?;
    checkpoint::save_record_to(optim.to_record(), &dir.file("policy_optim.bpk")?)?;
    checkpoint::save_module_record_to(module, &dir.file("policy_state.bpk")?)?;
    Ok(vec![
        "policy.safetensors".to_string(),
        "policy_state.bpk".to_string(),
        "policy_optim.bpk".to_string(),
    ])
}

/// Warm-resume — the inverse of [`save_full_state`]: reload `module`'s weights (the name-keyed
/// safetensors as a shape guard, then the id-preserving record so the optimiser's `ParamId` keys
/// realign) and restore the Adam moments into `optim`, from `checkpoint_dir`. Returns the
/// reloaded `(module, optim)` ready to continue training warm. See the [`checkpoint`] module header
/// for why the module is reloaded from BOTH artefacts. Its scope is ONE optimised module: a trainer
/// that carries more (SAC's twin Q, its moments and the Polyak target) restores those ALONGSIDE this
/// call — see `sac::load_critic_state` — rather than letting them restart fresh, since a warm actor
/// paired with a cold critic is worse than either being cold.
pub(super) fn load_full_state<M>(
    mut module: M,
    optim: ModuleOptimizer,
    checkpoint_dir: &Path,
) -> crate::Result<(M, ModuleOptimizer)>
where
    M: Module + ModuleSnapshot,
{
    toolkit::load_module::<_>(&mut module, &checkpoint_dir.join("policy.safetensors"))?;
    module = checkpoint::load_module_record(module, &checkpoint_dir.join("policy_state"))?;
    let optim = optim.load_record(checkpoint::load_record(
        &checkpoint_dir.join("policy_optim"),
    )?);
    Ok((module, optim))
}

/// Save a resident trainer's EMA target as `file` in `ckpt_dir` (an EMA net is never optimised, so
/// its name-keyed weights are its whole state; [`resume_ema_target`] restores it). Returns the
/// saved name, or `None` when there is no checkpoint directory.
pub(super) fn save_ema_target<M>(
    target: &M,
    file: &str,
    ckpt_dir: Option<&WriteDirectory>,
) -> crate::Result<Option<String>>
where
    M: ModuleSnapshot,
{
    let Some(dir) = ckpt_dir else {
        return Ok(None);
    };
    toolkit::save_module_to::<_>(target, &dir.file(file)?)?;
    Ok(Some(file.to_string()))
}

/// The EMA target a resident trainer continues with, a value copy of the (already reloaded)
/// `live` net, overwritten by the target saved as `file` in the `checkpoints` dir `ck` when that
/// file exists. A cold start has no `ck`; a checkpoint without `file` keeps that live copy, the
/// only target state it holds, so it still loads. Call it after any lazy initialisation of `live`.
pub(super) fn resume_ema_target<M>(live: &M, ck: Option<&Path>, file: &str) -> crate::Result<M>
where
    M: Module + ModuleSnapshot,
{
    let mut target = live.clone();
    if let Some(path) = ck.map(|ck| ck.join(file)).filter(|path| path.is_file()) {
        toolkit::load_module::<_>(&mut target, &path)?;
    }
    Ok(target)
}

/// A safetensors file's tensors as `name -> (dtype, shape, bytes)`, ignoring the header's
/// `__metadata__` map, whose key order is not stable across saves.
#[cfg(test)]
#[must_use]
pub(super) fn safetensors_tensors(path: &Path) -> BTreeMap<String, (String, Vec<u64>, Vec<u8>)> {
    let bytes = fs::read(path).expect("safetensors file");
    let header_len = usize::try_from(u64::from_le_bytes(
        bytes[..8].try_into().expect("the conversion fits"),
    ))
    .expect("try_from succeeds");
    let header: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&bytes[8..8 + header_len]).expect("safetensors header");
    let data = &bytes[8 + header_len..];
    header
        .into_iter()
        .filter(|(name, _)| name != "__metadata__")
        .map(|(name, entry)| {
            let offsets: Vec<usize> =
                serde_json::from_value(entry["data_offsets"].clone()).expect("from_value succeeds");
            let shape: Vec<u64> =
                serde_json::from_value(entry["shape"].clone()).expect("from_value succeeds");
            let dtype = entry["dtype"]
                .as_str()
                .expect("the value is a string")
                .to_string();
            (name, (dtype, shape, data[offsets[0]..offsets[1]].to_vec()))
        })
        .collect()
}
