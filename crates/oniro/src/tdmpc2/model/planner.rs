use burn::tensor::{Int, Tensor, TensorData};

use crate::toolkit::backend::Device;
use crate::toolkit::nets::{GaussianParameters, LatentModel, QEnsemble, TanhGaussianPolicy};
use crate::toolkit::{backend, nets};
use burn::tensor::activation;

/// Per-row maximum over actions of the element-wise minimum over a Q-ensemble's outputs, returned
/// host-side as `[rows]` — for the discrete TD target, which is assembled host-side from the
/// window's reward / done arrays. Over ALL members, like [`nets::ensemble_min`] (see its note on
/// the canonical random-2-subset min).
///
/// Both reductions run on the device and only the row maxima cross to the host, in ONE export.
/// For non-NaN values this is bit-identical to the former host path (export every member, fold
/// `f32::min` over members in order, then `fold(f32::MIN, f32::max)` over actions): `min_pair`
/// replaces the running minimum only where the next member is strictly lower, `max_dim` keeps the
/// first of equal maxima (Flex's argmax replaces only on strictly greater), and the host
/// `f32::MIN.max` restores the sequential fold's seed: an all-`-inf` row yields `f32::MIN`.
/// The one exception is a tie between `+0.0` and `-0.0`, whose winner `f32::min`/`f32::max` leave
/// unspecified: on Flex both paths keep the earlier operand on x86-64, while aarch64's `fminnm`
/// and `fmaxnm` order `-0.0` below `+0.0`, and Wgpu's `max_dim` (`gpu`) returns `+0.0`.
/// NaN differs: the sequential folds skip every NaN entry, while a NaN in member 0 survives
/// `min_pair` and a NaN minimum in action 0 survives `max_dim`; the seed then floors it to
/// `f32::MIN`.
pub(super) fn ensemble_min_max_host(members: &[Tensor<2>]) -> crate::Result<Vec<f32>> {
    let members: Vec<Tensor<2>> = members
        .iter()
        .map(|member| member.clone().inner())
        .collect();
    Ok(
        backend::host_vec::<f32, _, _>(nets::ensemble_min(&members).max_dim(1), "q")?
            .into_iter()
            .map(|row_max| f32::MIN.max(row_max))
            .collect(),
    )
}

/// WORK budget for the enumerated discrete planner: the largest number of candidate sequences it
/// will roll through the latent model on one plan. Every candidate costs `horizon` forward passes
/// of the dynamics/reward/continuation heads plus one terminal Q read, and a plan happens on EVERY
/// env step, so this is the per-step compute bound. `2^20` also stops the two ways the count itself
/// goes wrong: `usize::pow` PANICS on overflow in debug and WRAPS in release (`2^64` wraps to
/// exactly `0` — an EMPTY table the planner would then index), and well below that the enumeration
/// is simply intractable.
///
/// It is NOT an allocation bound — see `MAX_PLAN_TABLE_BYTES`, which is the other half of the
/// planner budget. Shared with the GPU-resident twin (`crate::wedge::tdmpc2`), whose
/// `PlannerTables::new` callers cannot all return `Result`.
pub(crate) const MAX_PLAN_SEQUENCES: usize = 1 << 20;

/// ALLOCATION budget for the enumerated discrete planner's precomputed tables.
///
/// `MAX_PLAN_SEQUENCES` bounds the candidate COUNT and is blind to the two other factors the
/// tables scale in: [`plan_table_bytes`] grows like `n_seq · (horizon + horizon · n_actions)`, so
/// configurations the count cap admits can still ask for hundreds of megabytes. Measured at the
/// count cap on a binary-action env (`n_actions = 2`, `horizon = 20`, i.e. exactly `2^20`
/// sequences): 364,904,448 estimated bytes, of which the host `Vec<Vec<usize>>` half alone occupies
/// a measured 200 MiB of RSS once the allocator's 176-byte bin for each 160-byte row is counted.
/// That is the "discrete MPC remains exponential under a cap" finding this budget closes.
///
/// **64 MiB, derived from the tightest tier the enumerated planner ships to.** Discrete TD-MPC2 runs
/// in BOTH browsers (`AlgoInfo::web_spaces` admits Discrete for the CPU page; the resident page runs
/// the `wedge` twin), so the tables must fit in wasm32 linear memory alongside the model, the
/// replay, the lanes and the UI. The browser tiers budget 512 MiB in total
/// (`oniro_web_gpu`'s adapter default and `oniro_web`'s wasm-memory default), and the planner table
/// is ONE of those four claimants: one eighth of the page's whole budget is the documented split.
/// It is a POLICY number, not a measurement of any device.
///
/// Nothing shipped is affected: every config in the repository plans at `horizon = 5`
/// (`TdMpc2Config::default`, `TdMpc2Section::default`, `TdMpc2ResidentConfig::default`,
/// `examples/tdmpc2.toml`), which estimates 3,456 bytes. The budget narrows the *reachable* part of
/// the `#[param(range(1..=20))]` schema hint for `horizon` — on a 64-bit host a binary-action env
/// now plans up to `horizon = 17` (37.50 MiB) and a 3-action env up to `horizon = 11` (41.90 MiB) —
/// which is the same env-dependent narrowing `MAX_PLAN_SEQUENCES` already imposed, applied to the
/// quantity that actually runs the machine out of memory.
///
/// Those reachable horizons are POINTER-WIDTH dependent, deliberately: [`plan_table_bytes`] uses the
/// target's real `size_of`, so wasm32 (12-byte `Vec` headers, 4-byte `usize`) estimates the same
/// `n_actions = 2, horizon = 18` table at 58.00 MiB and admits it where a 64-bit host estimates
/// 79.00 MiB and refuses it. That is not an inconsistency between the two planner FACES — both faces
/// on a given target share this one estimator — it is the footprint genuinely being smaller in the
/// browser, and bounding the true footprint is what a memory budget is for.
pub(crate) const MAX_PLAN_TABLE_BYTES: u64 = 64 << 20;

/// Conservative bound for tables plus the largest live tensor set of one enumerated planning
/// call. Unlike `MAX_PLAN_TABLE_BYTES`, this prices the executable batch
/// `num_envs × sequences` and the model widths that determine transient tensors.
pub(crate) const MAX_PLAN_PEAK_BYTES: u64 = 256 << 20;

/// Host-memory ceiling for one resident TD-MPC2 planned evaluation.
///
/// The rollout issues two batched device reads (reward and `first`). At the conversion peak, every
/// mapped column and both decoded column sets remain live while `episode_returns_from` grows its
/// result. [`planned_eval_host_budget`] prices that actual ownership shape: four columns
/// per step, fixed conservative descriptor/allocation rounding, a two-times logical-capacity
/// allowance for the growing result `Vec`, then 25% allocator/runtime reserve.
///
/// 768 MiB preserves the existing largest validated shape (`256 × 100_000`): its modelled peak is
/// 640,000,000 bytes and the reserved total is 800,000,000 bytes. The detached resident browser
/// still applies its tighter 512 MiB whole-session limit around this component. This is a policy
/// bound, not a claim about physical free memory.
pub(crate) const MAX_PLANNED_EVAL_HOST_BYTES: u64 = 768 << 20;

const PLANNED_EVAL_TRANSFER_COUNT: u64 = 2;
const PLANNED_EVAL_COLUMN_KINDS: u64 = 4;
const PLANNED_EVAL_COLUMN_DESCRIPTOR_BYTES: u64 = 64;
const PLANNED_EVAL_ALLOCATION_QUANTUM_BYTES: u64 = 64;
const PLANNED_EVAL_RESULT_CAPACITY_FACTOR: u64 = 2;

/// Checked host allocation/transfer profile for one resident TD-MPC2 planned evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlannedEvalHostBudget {
    pub(crate) device_to_host_transfers: u64,
    pub(crate) mapped_column_allocations: u64,
    pub(crate) decoded_column_allocations: u64,
    pub(crate) live_column_buffers: u64,
    pub(crate) column_payload_bytes: u64,
    pub(crate) column_descriptor_bytes: u64,
    pub(crate) return_capacity_bytes: u64,
    pub(crate) estimated_peak_bytes: u64,
    pub(crate) reserve_bytes: u64,
    pub(crate) required_bytes: u64,
    pub(crate) largest_allocation_bytes: u64,
}

#[must_use]
const fn round_planned_eval_allocation(bytes: u64) -> Option<u64> {
    let remainder = bytes % PLANNED_EVAL_ALLOCATION_QUANTUM_BYTES;
    if remainder == 0 {
        Some(bytes)
    } else {
        bytes.checked_add(PLANNED_EVAL_ALLOCATION_QUANTUM_BYTES - remainder)
    }
}

#[must_use]
fn refuse_planned_eval(detail: String) -> String {
    tracing::warn!(
        target: "oniro::tdmpc2",
        host_byte_budget = MAX_PLANNED_EVAL_HOST_BYTES,
        "planned evaluation host budget refused: {detail}"
    );
    detail
}

/// Price and enforce the complete host-side accumulation of a resident planned evaluation.
///
/// `read_async` produces one mapped allocation for every reward/`first` step column. Converting
/// those values produces another allocation per column without dropping the mapped sources. The
/// 64-byte descriptor allowance covers the current `cubecl_common::Bytes`/`Vec<T>` owner plus
/// allocator bookkeeping; each payload is rounded to the same quantum. The result allowance is
/// twice its maximum logical length because `episode_returns_from` grows a `Vec` geometrically.
/// Every multiplication and sum is checked before the environment, device, or model is built.
pub(crate) fn planned_eval_host_budget(
    num_envs: usize,
    steps: usize,
) -> Result<PlannedEvalHostBudget, String> {
    if num_envs == 0 || steps == 0 {
        return Err(refuse_planned_eval(format!(
            "planned evaluation dimensions must be nonzero, got num_envs={num_envs}, steps={steps}"
        )));
    }
    let lanes = u64::try_from(num_envs).map_err(|_| {
        refuse_planned_eval(format!(
            "planned evaluation num_envs={num_envs} does not fit its u64 host-byte model"
        ))
    })?;
    let steps_u64 = u64::try_from(steps).map_err(|_| {
        refuse_planned_eval(format!(
            "planned evaluation steps={steps} does not fit its u64 host-byte model"
        ))
    })?;
    let overflow = |part: &str| {
        refuse_planned_eval(format!(
            "planned evaluation shape num_envs={num_envs} × steps={steps} overflows {part}"
        ))
    };

    let rows = lanes
        .checked_mul(steps_u64)
        .ok_or_else(|| overflow("the row count"))?;
    let one_column_payload = lanes
        .checked_mul(size_of::<f32>() as u64)
        .and_then(round_planned_eval_allocation)
        .ok_or_else(|| overflow("one rounded column allocation"))?;
    let mapped_column_allocations = steps_u64
        .checked_mul(2)
        .ok_or_else(|| overflow("the mapped-column allocation count"))?;
    let decoded_column_allocations = mapped_column_allocations;
    let live_column_buffers = steps_u64
        .checked_mul(PLANNED_EVAL_COLUMN_KINDS)
        .ok_or_else(|| overflow("the live-column allocation count"))?;
    let column_payload_bytes = one_column_payload
        .checked_mul(live_column_buffers)
        .ok_or_else(|| overflow("the mapped and decoded column payload"))?;
    let column_descriptor_bytes = live_column_buffers
        .checked_mul(PLANNED_EVAL_COLUMN_DESCRIPTOR_BYTES)
        .ok_or_else(|| overflow("the column descriptor allowance"))?;
    let return_capacity_bytes = rows
        .checked_mul(PLANNED_EVAL_RESULT_CAPACITY_FACTOR)
        .and_then(|values| values.checked_mul(size_of::<f32>() as u64))
        .and_then(round_planned_eval_allocation)
        .ok_or_else(|| overflow("the return-vector capacity allowance"))?;
    let estimated_peak_bytes = column_payload_bytes
        .checked_add(column_descriptor_bytes)
        .and_then(|bytes| bytes.checked_add(return_capacity_bytes))
        .ok_or_else(|| overflow("the live host peak"))?;
    let reserve_bytes = estimated_peak_bytes.div_ceil(4);
    let required_bytes = estimated_peak_bytes
        .checked_add(reserve_bytes)
        .ok_or_else(|| overflow("the live peak plus safety reserve"))?;
    let largest_allocation_bytes = one_column_payload.max(return_capacity_bytes);

    if required_bytes > MAX_PLANNED_EVAL_HOST_BYTES {
        return Err(refuse_planned_eval(format!(
            "planned evaluation shape num_envs={num_envs} × steps={steps} needs an estimated \
             {estimated_peak_bytes} host bytes plus a {reserve_bytes}-byte safety reserve \
             ({required_bytes} bytes required), above the {MAX_PLANNED_EVAL_HOST_BYTES}-byte \
             host budget"
        )));
    }

    tracing::debug!(
        target: "oniro::tdmpc2",
        num_envs,
        steps,
        device_to_host_transfers = PLANNED_EVAL_TRANSFER_COUNT,
        mapped_column_allocations,
        decoded_column_allocations,
        live_column_buffers,
        column_payload_bytes,
        column_descriptor_bytes,
        return_capacity_bytes,
        estimated_peak_bytes,
        reserve_bytes,
        required_bytes,
        host_byte_budget = MAX_PLANNED_EVAL_HOST_BYTES,
        "planned evaluation host budget admitted"
    );
    Ok(PlannedEvalHostBudget {
        device_to_host_transfers: PLANNED_EVAL_TRANSFER_COUNT,
        mapped_column_allocations,
        decoded_column_allocations,
        live_column_buffers,
        column_payload_bytes,
        column_descriptor_bytes,
        return_capacity_bytes,
        estimated_peak_bytes,
        reserve_bytes,
        required_bytes,
        largest_allocation_bytes,
    })
}

/// Estimated bytes the enumerated planner's PRECOMPUTED tables occupy, or `None` on any overflow.
///
/// One estimator serves both discrete faces, so a config admitted by one is admitted by the other.
/// The four terms, in the order the constructors allocate them
/// ([`TdMpc2Model::new`](super::TdMpc2Model::new) and `crate::wedge::tdmpc2::PlannerTables::new`):
///
/// 1. `n_seq · size_of::<Vec<usize>>()` — the outer `Vec<Vec<usize>>`'s row headers (24 B each on a
///    64-bit host, 12 B on wasm32).
/// 2. `n_seq · horizon · size_of::<usize>()` — each row's action digits.
/// 3. `horizon · n_seq · n_actions · size_of::<f32>()` — the `horizon` one-hot `[n_seq, n_actions]`
///    tensors both faces precompute so the planner never rebuilds them per step.
/// 4. `n_seq · size_of::<i32>()` — the resident face's device `[n_seq]` first-action lookup. The CPU
///    face has no such table, so the estimate is deliberately CONSERVATIVE there by 4 B/sequence
///    rather than being split into two divergent estimators.
///
/// Allocator bin rounding and tensor padding are NOT modelled, so the true footprint is at least
/// this (measured: +16 MiB on the `2^20 × 20` host table under glibc). An estimate that can only be
/// optimistic by a constant factor is the right shape for a fail-closed budget.
#[must_use]
pub(crate) fn plan_table_bytes(
    n_sequences: usize,
    n_actions: usize,
    horizon: usize,
) -> Option<u64> {
    let n_sequences = u64::try_from(n_sequences).ok()?;
    let n_actions = u64::try_from(n_actions).ok()?;
    let horizon = u64::try_from(horizon).ok()?;
    let row_headers = n_sequences.checked_mul(size_of::<Vec<usize>>() as u64)?;
    let digits = n_sequences
        .checked_mul(horizon)?
        .checked_mul(size_of::<usize>() as u64)?;
    let onehots = horizon
        .checked_mul(n_sequences)?
        .checked_mul(n_actions)?
        .checked_mul(size_of::<f32>() as u64)?;
    let first_actions = n_sequences.checked_mul(size_of::<i32>() as u64)?;
    row_headers
        .checked_add(digits)?
        .checked_add(onehots)?
        .checked_add(first_actions)
}

/// Estimated live tensor bytes for one enumerated planning call.
///
/// Per planner row this conservatively retains three latent-width tensors (current latent,
/// transition input/output), two hidden activations, the action block, all Q-member outputs plus
/// their reduction, and eight scalar work columns (score, survival, reward, continuation, terminal
/// value, and expression temporaries). Burn may reuse storage, but admission never relies on that.
#[must_use]
pub(crate) fn plan_runtime_bytes(
    n_sequences: usize,
    n_actions: usize,
    num_envs: usize,
    latent: usize,
    hidden: usize,
    num_q: usize,
) -> Option<u64> {
    let rows = u64::try_from(num_envs)
        .ok()?
        .checked_mul(u64::try_from(n_sequences).ok()?)?;
    let latent_values = u64::try_from(latent).ok()?.checked_mul(3)?;
    let hidden_values = u64::try_from(hidden).ok()?.checked_mul(2)?;
    let q_values = u64::try_from(num_q)
        .ok()?
        .checked_add(2)?
        .checked_mul(u64::try_from(n_actions).ok()?)?;
    let values_per_row = latent_values
        .checked_add(hidden_values)?
        .checked_add(u64::try_from(n_actions).ok()?)?
        .checked_add(q_values)?
        .checked_add(8)?;
    rows.checked_mul(values_per_row)?
        .checked_mul(size_of::<f32>() as u64)
}

/// The candidate count and estimated table bytes of one enumerated-planner configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlanBudget {
    pub(crate) sequences: usize,
    pub(crate) table_bytes: u64,
    pub(crate) runtime_bytes: u64,
    pub(crate) peak_bytes: u64,
}

/// The SHARED planner-budget decision for both discrete faces, taken BEFORE anything is
/// enumerated or allocated, and reported to whatever host bridge is installed.
///
/// `Err` carries the refusal detail — which always names the ESTIMATE and the BUDGET it broke — so
/// each face can wrap it in its own error vocabulary (`tdmpc2: …` for the CPU config validator,
/// `resident.tdmpc2.plan_horizon …` for the resident one) while the numbers and the verdict stay
/// identical. Every arithmetic step is `checked_*`: a refusal cannot be bypassed by wrapping, and in
/// particular a count that would wrap `usize::pow` is refused here rather than becoming an empty
/// table the planner indexes.
///
/// Telemetry emits one `oniro::tdmpc2` event per DECISION. A run takes a fixed
/// handful — the CPU face decides once, in `TdMpc2Config::validate_planner`; the resident face
/// decides once at `validate_resident_config` and once more inside `PlannerTables::new`, which keeps
/// its own last-ditch check because not all of its callers can return `Result`. The target is static
/// and the fields are call-site names carrying config-derived numbers, so nothing here is per-step,
/// per-episode or per-run-directory.
pub(crate) fn plan_budget(
    n_actions: usize,
    horizon: usize,
    num_envs: usize,
    latent: usize,
    hidden: usize,
    num_q: usize,
) -> Result<PlanBudget, String> {
    if n_actions == 0 || horizon == 0 || num_envs == 0 || latent == 0 || hidden == 0 || num_q == 0 {
        return Err(refuse_plan(format!(
            "planner dimensions must be nonzero, got actions={n_actions}, horizon={horizon}, \
             num_envs={num_envs}, latent={latent}, hidden={hidden}, num_q={num_q}"
        )));
    }
    let Ok(exponent) = u32::try_from(horizon) else {
        return Err(refuse_plan(format!(
            "horizon {horizon} does not fit the planner exponent type, so its \
             {n_actions}-action sequence count cannot be computed"
        )));
    };
    let Some(sequences) = n_actions.checked_pow(exponent) else {
        return Err(refuse_plan(format!(
            "horizon {horizon} on a {n_actions}-action env overflows the planner sequence count \
             past usize::MAX (usize::pow WRAPS in release, so the count is refused before any \
             table is built)"
        )));
    };
    if sequences > MAX_PLAN_SEQUENCES {
        return Err(refuse_plan(format!(
            "horizon {horizon} on a {n_actions}-action env enumerates {sequences} planner \
             sequences per plan, above the {MAX_PLAN_SEQUENCES}-sequence planner work budget"
        )));
    }
    let Some(table_bytes) = plan_table_bytes(sequences, n_actions, horizon) else {
        return Err(refuse_plan(format!(
            "horizon {horizon} on a {n_actions}-action env overflows the estimated plan-table size \
             for {sequences} sequences"
        )));
    };
    if table_bytes > MAX_PLAN_TABLE_BYTES {
        return Err(refuse_plan(format!(
            "horizon {horizon} on a {n_actions}-action env enumerates {sequences} planner \
             sequences needing an estimated {table_bytes} bytes of plan tables, above the \
             {MAX_PLAN_TABLE_BYTES}-byte planner memory budget"
        )));
    }
    let Some(runtime_bytes) =
        plan_runtime_bytes(sequences, n_actions, num_envs, latent, hidden, num_q)
    else {
        return Err(refuse_plan(format!(
            "runtime planner shape num_envs={num_envs} × sequences={sequences} × latent={latent} \
             (hidden={hidden}, actions={n_actions}, num_q={num_q}) overflows its byte estimate"
        )));
    };
    let Some(peak_bytes) = table_bytes.checked_add(runtime_bytes) else {
        return Err(refuse_plan(format!(
            "planner table estimate {table_bytes} plus runtime estimate {runtime_bytes} overflows"
        )));
    };
    if peak_bytes > MAX_PLAN_PEAK_BYTES {
        return Err(refuse_plan(format!(
            "runtime planner shape num_envs={num_envs} × sequences={sequences} × latent={latent} \
             (hidden={hidden}, actions={n_actions}, num_q={num_q}) needs an estimated \
             {runtime_bytes} runtime bytes and {peak_bytes} peak bytes including tables, above the \
             {MAX_PLAN_PEAK_BYTES}-byte planner peak budget"
        )));
    }
    tracing::debug!(
        target: "oniro::tdmpc2",
        sequences,
        table_bytes,
        runtime_bytes,
        peak_bytes,
        sequence_budget = MAX_PLAN_SEQUENCES,
        table_byte_budget = MAX_PLAN_TABLE_BYTES,
        peak_byte_budget = MAX_PLAN_PEAK_BYTES,
        "planner budget admitted"
    );
    Ok(PlanBudget {
        sequences,
        table_bytes,
        runtime_bytes,
        peak_bytes,
    })
}

/// Report one planner-budget refusal and hand the detail back to the caller's error vocabulary.
#[must_use]
fn refuse_plan(detail: String) -> String {
    tracing::warn!(
        target: "oniro::tdmpc2",
        sequence_budget = MAX_PLAN_SEQUENCES,
        table_byte_budget = MAX_PLAN_TABLE_BYTES,
        peak_byte_budget = MAX_PLAN_PEAK_BYTES,
        "planner budget refused: {detail}"
    );
    detail
}

/// The discrete planner's tables: every `n_actions ^ horizon` sequence and, per horizon step, its
/// one-hot action tensor `[n_sequences, n_actions]`, precomputed once so the on-device planner
/// never rebuilds them from host data each step.
#[must_use]
pub(super) fn plan_tables(
    n_actions: usize,
    horizon: usize,
    device: &Device,
) -> (Vec<Vec<usize>>, Vec<Tensor<2>>) {
    let plan_actions = enumerate_sequences(n_actions, horizon);
    let plan_onehots = (0..horizon)
        .map(|t| {
            let acts: Vec<usize> = plan_actions.iter().map(|seq| seq[t]).collect();
            onehot_batch(&acts, n_actions, device)
        })
        .collect();
    (plan_actions, plan_onehots)
}

/// All `n_actions ^ horizon` action sequences (row i = the base-`n_actions` digits of
/// i, length `horizon`) — the discrete planner's enumeration table.
#[must_use]
fn enumerate_sequences(n_actions: usize, horizon: usize) -> Vec<Vec<usize>> {
    let total = n_actions.pow(horizon as u32);
    (0..total)
        .map(|i| {
            let mut rem = i;
            (0..horizon)
                .map(|_| {
                    let d = rem % n_actions;
                    rem /= n_actions;
                    d
                })
                .collect()
        })
        .collect()
}

/// One-hot encode a batch of action indices into `[batch, n_actions]`.
#[must_use]
fn onehot_batch(actions: &[usize], n_actions: usize, device: &Device) -> Tensor<2> {
    let n = actions.len();
    let mut data = vec![0.0f32; n * n_actions];
    for (i, &a) in actions.iter().enumerate() {
        data[i * n_actions + a] = 1.0;
    }
    Tensor::from_data(TensorData::new(data, [n, n_actions]), device)
}

/// Enumerated-MPC planning over a batch of latents — the single backend-generic core the CPU
/// trainer ([`TdMpc2Model::plan_from_obs`](super::TdMpc2Model::plan_from_obs)) and the
/// GPU-resident twin (`crate::wedge::tdmpc2`) both call, replacing two hand-maintained faithful
/// ports. Expands `z0 [n_env, latent]` to
/// `[n_env·n_seq, latent]` (env-major: env `i`'s latent paired with every enumerated sequence `j` at
/// row `i·n_seq + j`), rolls all candidates through the `model` accumulating discounted
/// survival-weighted predicted reward, adds the terminal ensemble-min Q bootstrap, and returns each
/// env's best sequence INDEX `[n_env]` (the caller maps it to a first action via its lookup table).
/// RNG-free → deterministic. `onehots[t]` is the `[n_seq, n_actions]` one-hot block for horizon step
/// `t`; the caller passes exactly `horizon` of them. The callers run this on tensors without
/// autodiff (planning does forward passes only), so no `detach` is needed here — on a plain
/// [`Device`] there is no autodiff graph to prune (byte-identical to an explicit `.detach()`).
///
/// `model` is TD-MPC2's concrete deterministic [`LatentModel`]: the planner rolls candidates through
/// its `step` / `predict_reward` / `cont_logit` (it receives an already-encoded `z0`, so `encode` is
/// not needed here). Dreamer's recurrent-generative RSSM is a different shape, consumed by
/// imagination rather than a planner, so it is never searched by this core.
#[must_use]
pub(crate) fn enumerated_plan_batch(
    model: &LatentModel,
    q: &QEnsemble,
    onehots: &[Tensor<2>],
    z0: &Tensor<2>,
    gamma: f32,
    n_seq: usize,
) -> Tensor<1, Int> {
    let [n_env, latent] = z0.dims();
    let device = z0.device();
    // [n_env, latent] -> [n_env, n_seq, latent] -> [n_env·n_seq, latent]; row i·n_seq+j = z0[i].
    let mut z = z0
        .clone()
        .reshape([n_env, 1, latent])
        .repeat_dim(1, n_seq)
        .reshape([n_env * n_seq, latent]);
    let mut score = Tensor::<2>::zeros([n_env * n_seq, 1], &device);
    let mut survival = Tensor::<2>::ones([n_env * n_seq, 1], &device);
    let mut discount = 1.0f32;
    for onehot in onehots {
        // [n_seq, na] -> [n_env·n_seq, na] (block-repeated N times: row i·n_seq+j = seq j).
        let onehot = onehot.clone().repeat_dim(0, n_env);
        let reward = model.predict_reward(z.clone(), onehot.clone());
        let cont = activation::sigmoid(model.cont_logit(z.clone(), onehot.clone()));
        score = score + survival.clone().mul(reward).mul_scalar(discount);
        survival = survival.mul(cont);
        z = model.step(z, onehot);
        discount *= gamma;
    }
    // Terminal value: max over actions of the ensemble-min Q at the final latent.
    let vmax = nets::ensemble_min(&q.forward_all(z)).max_dim(1); // [n_env·n_seq, 1]
    score = score + survival.mul(vmax).mul_scalar(discount);
    score.reshape([n_env, n_seq]).argmax(1).reshape([n_env])
}

/// Squash a pre-tanh action `x:[b, act_dim]` into an env action box `a = mid + half * tanh(x)`,
/// broadcasting the `[1, act_dim]` box tensors over the batch. Device-agnostic, so ONE definition
/// serves the CPU agent and the GPU-resident continuous TD-MPC2 (`crate::wedge`), on autodiff and
/// plain devices alike.
#[must_use]
pub(crate) fn squash_action(x: Tensor<2>, mid: &Tensor<2>, half: &Tensor<2>) -> Tensor<2> {
    mid.clone() + half.clone().mul(activation::tanh(x))
}

/// The policy's squashed MEAN action for a latent batch (the TD target's next action + the planner's
/// terminal value). Backend-generic; shared by the CPU agent and the resident (see `squash_action`).
#[must_use]
pub(crate) fn policy_mean_squashed(
    policy: &TanhGaussianPolicy,
    z: Tensor<2>,
    mid: &Tensor<2>,
    half: &Tensor<2>,
) -> Tensor<2> {
    let GaussianParameters { mean, .. } = policy.forward(z);
    squash_action(mean, mid, half)
}
