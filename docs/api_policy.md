# Oniro API and file-format policy

This guide describes compatibility promises of the current source. See the
[main guide](../README.md), [Python guide](../crates/oniro_py/README.md),
[browser guide](../crates/oniro_web/README.md) and [tuning guide](../crates/oniro_tuning/README.md)
for user workflows.

## API guarantees

| Tier | Entry points | Guarantees |
| --- | --- | --- |
| Managed runs | `run_training`, `run_training_resume`, `run_training_interruptible`, `run_training_with_observer`, `evaluate_run`, `evaluate_run_with_seed` | Root validation, exclusive run access, claimed run directories, transactional checkpoints and manifests, observer finalization, versioned metadata |
| Expert family APIs | Public `train_*`, `run_*`, `eval_*` functions, including resident trainers | Family validation, runtime checks and exclusive access, typed errors, family checkpoints when a path is supplied; callers manage root artifacts and run identity |
| Realtime | `realtime::train_realtime_sac` | Validation, exclusive access, bounded queues and cooperative shutdown |
| Step sessions | `build_step_trainer`; resident-browser sessions | A runtime context is retained for the stepper lifetime; browser resident sessions require a caller-acquired runtime lease |

Managed APIs create the run directory and own `config.toml`, `metrics.jsonl`, metadata, observers,
resume and evaluation identity. Lower-level APIs do not provide that complete lifecycle.

## Saving and validating artifacts

Managed writes use checked directory handles. Same-user processes can still modify files, so
consumers that need publisher identity must verify it separately. Identity and evaluation digests
bind the model and configuration. Record compiler, features, backend, device and dependency
revisions alongside artifacts when reproducibility matters.

Readers validate version markers before reading fields or checkpoints. Unknown or incompatible
versions are refused; readers do not guess formats or migrate data. Most compatibility failures
use `OniroError::ArtifactCompatibility`; callers should branch on the typed error, not its display
text.

| Artifact | Accepted version | Refusal and compatibility rule |
| --- | --- | --- |
| `checkpoints/meta.json` | 6, with manifest schema 3 | Every other version is refused; only version 6 binds the digest manifest and evaluation specification. Missing or non-integer `schema_version` is invalid. |
| `checkpoints/manifest.json` | 3, with run identity schema 1 and evaluation specification schema 2 | Every other manifest, run identity or evaluation specification version is refused. Schema-6 metadata requires a manifest. |
| Checkpoint family state: progress, population, SAC replay, PPO/SAC scalars, Q-learning trainer/recipe and normalization | 1 | Other versions are from another build; the manifest digest binds the committed bytes. |
| CLI `--json` result | 1 | Oniro writes schema 1 and does not read result envelopes. Keys may be added within version 1; incompatible changes require a version bump. Consumers must reject unknown versions. |
| Exported policy manifest | `oniro.policy/0-draft`, `/1-draft`, `/2-draft` | Unknown schemas, inputs, preprocessing or action contracts are refused. These drafts are not stable interchange formats. |

### Versioned artifact refusal

Metadata with an unsupported schema is refused with `unsupported run metadata schema <n> (supported: [6])`.
Metadata with a missing or non-integer `schema_version` is refused with
`run metadata has no valid integer schema_version`. Schema-6 metadata with a missing manifest or
the wrong manifest marker is refused.

Schema-6 run metadata records `obs_layout_fingerprint`, `sha256:` plus 64 lowercase hexadecimal
digits over canonical observation-layout JSON, for every run with an observation layout. The
environment defines the layout: vectors contain one `state` component at the observation width;
CPU pixels contain one `pixels` component of `2 × n × n`; resident pixel observations use the
environment frame stack (CartPole `2 × 16 × 16`, Flappy `4 × 16 × 16`). Resume derives the layout
from the requested configuration; evaluation and export use archived configuration. A mismatch,
a malformed value, or a missing value for a run with a layout fails.
CartPole's vector layout is `{"schema_version":1,"components":[{"kind":"state","dim":4}]}`.

## Process-wide behavior

Oniro allows one active managed run or evaluation per process. A concurrent Oniro entry point
returns `OniroError::Busy`. Embedding applications must also avoid reseeding Burn concurrently:
the backend RNG is process-wide, and concurrent draws would interleave. `install_signal_bridge`
installs a tracing subscriber once; subsequent calls do not replace it. Native GPU applications
using the `gpu` feature should call `release_gpu_devices` after runs finish and GPU tensors drop;
it shuts down the recorded devices and can affect other users of those devices in the process.

## Browser measurement output

The CPU browser's `smoothness=1` autostart option emits console JSON using protocol
`oniro.action-smoothness`, schema version 1. Consumers may ignore unknown keys but must reject an
unknown protocol or version. Disabled measurement adds no random draws, transfers, records or
memory estimate.
Rejected starts and page unloads may end without a summary. See the
[browser guide](../crates/oniro_web/README.md).

## Stability and API inventory

Breaking changes to `supported` surfaces require a migration for CLI, Python, browser and Rust
consumers as applicable.

| Inventory ID | Surface | Classification |
| --- | --- | --- |
| `selector:resident-families` | Resident-browser families: `dqn`, `dreamer`, `ppo`, `reinforce`, `sac`, `tdmpc2` | supported |
| `convention:selector-only-probe` | Selector errors precede environment errors; `resident_browser_selector_error` is the selector-only query | unstable |
| `feature:webgpu-probe` | Raw Wgpu adapter capability probe used by the CPU browser badge | unstable |
| `hatch:bench_support` | `oniro::bench_support` (`bench` feature) | unstable |
| `hatch:lanes_support` | Hidden lane and search-space helpers; normalization checkpoint payloads are versioned state | unstable |
| `hatch:runtime-lease` | `oniro::try_acquire_runtime_lease` | unstable |
| `hatch:browser-memory-support` | `browser_plan_budget`, `browser_planned_eval_host_budget` and their result types | unstable |
| `hatch:browser-smoothness-reporter` | `oniro::browser_measurement` and `StepTrainer::take_smoothness_event()` | unstable |
| `hatch:resident-browser-admitted` | Hidden lease-gated resident trainer entry points | unstable |
| `hatch:live-config-updates` | `RunObserver::config_updates`, `ConfigUpdate`, `RunEvent::ConfigUpdated` | unstable |
| `hatch:in-run-population` | In-run population API and reports for CPU SAC/PPO and experimental CPU Dreamer/TD-MPC2 | unstable |
| `hatch:release-gpu-devices` | `oniro::release_gpu_devices`; shuts down recorded devices and returns the count | unstable |
| `hatch:browser-recipes` | Browser recipe and page configuration APIs | unstable |
| `hatch:browser-policy-query` | Browser autostart parsing and same-origin draft-policy URL checks | unstable |
| `hatch:browser-policy-fetch` | CPU-browser same-origin draft manifest and weights loader | unstable |
| `lifecycle:managed-run` | Managed `run_training*` and `evaluate_run` lifecycle | supported |
| `lifecycle:expert-family` | Public family and resident `train_*`, `run_*`, `eval_*` functions | supported |
| `lifecycle:expert-realtime` | `oniro::realtime::train_realtime_sac` | supported |
| `error:trainer-phase` | `OniroError::Phase`, `OniroError::phase`, `TrainerPhase` | supported |
| `error:policy-not-exportable` | Typed refusal when a policy lacks an exportable actor-only MLP | supported |
| `helper:run_training` | `oniro::run_training` | supported |
| `helper:run_training_interruptible` | `oniro::run_training_interruptible` | supported |
| `helper:run_training_with_observer` | `oniro::run_training_with_observer` | supported |
| `helper:run_training_resume` | `oniro::run_training_resume` | supported |
| `helper:evaluate_run` | `oniro::evaluate_run` | supported |
| `helper:evaluate_run_with_seed` | `oniro::evaluate_run_with_seed` | supported |
| `helper:policy-export` | `export_policy`, policy-cost estimation types and `oniro export-policy` | supported |
| `protocol:policy-export-draft` | Actor-only `oniro.policy/0-draft` | unstable |
| `protocol:policy-export-flappy-draft` | Flappy actor-only `oniro.policy/1-draft` and pixel preprocessing contract | unstable |
| `protocol:policy-export-taxi-draft` | Taxi Q-learning `oniro.policy/2-draft` and one-hot preprocessing contract | unstable |
| `hatch:policy-loaded-actor` | `LoadedPolicy::{from_bytes, act}` draft validation and greedy inference | unstable |
| `hatch:cpu-policy-warm-start` | `build_step_trainer_with_policy`, `LoadedPolicy::warm_start_for_config` | unstable |
| `hatch:cpu-policy-watcher` | CPU policy watcher APIs for greedy inference without training | unstable |
| `field:eval-action-smoothness` | Rust, CLI and Python evaluation action-smoothness summaries, map version 1 | supported |
| `helper:config_schemas` | `oniro::config_schemas` | supported |
| `helper:build_step_trainer` | `oniro::build_step_trainer` | supported |
| `helper:registry-views` | Registry and capability views, including `list_algos`, `list_envs` and `can_run` | supported |
| `helper:resolved-tier` | `RunConfig::resolved_tier()` | supported |
| `helper:estimate_resources` | Resource estimates and `oniro estimate` | supported |
| `helper:compiled-backend` | `oniro::compiled_backend()` returns `cpu` or `gpu` | supported |
| `helper:host-signal-bridge` | `oniro::install_signal_bridge` and `SignalLevel` (`observability` feature) | supported |
| `protocol:cli-json-result` | `oniro --json` result envelope, schema version 1 | supported |
| `reexport:resident-envs` | `oniro::wedge` resident-environment type reexports | supported |
| `surface:python-package` | Installed `oniro` package exports, typing marker and stub; keyword names are contractual | supported |
| `error:python-oniro-error` | Python `OniroError`, its `RuntimeError` base, `kind` and optional `phase` fields | supported |
| `surface:oniro-tuning` | `oniro_tuning`, `oniro-tune`, study files and worker protocol | unstable |

Supported APIs and protocols evolve additively unless the versioned rules above say otherwise.
Unstable APIs may change with their features or consumers and make no cross-version promise.
Python `OniroError.kind` uses snake-case error variants including `invalid_config`, `busy`,
`artifact_compatibility`, `policy_not_exportable`, `component`, `interrupted`, `backend_adapter`,
`replay`, `json`, `io`, `toml_decode`, `toml_encode` and `other` for an unmapped future core error.
A phase-attributed error reports the kind of its innermost underlying error, and `phase` is then
`collect`, `update_world_model`, `update_actor_value_planner`, `evaluate` or `checkpoint`; it is
`None` for other errors.

Draft policy formats are actor-only. Flappy draft 1 specifies
`gymnasium.flappy_pixels_v1` preprocessing (256 raw values to 6 model values). Taxi draft 2 uses
`gymnasium.taxi_one_hot_v1` preprocessing (4 raw values to 500 model values). Draft 0 takes raw
observations. These draft protocols do not promise general learner warm-start
compatibility. Flappy consumers apply the shared environment encoder before `LoadedPolicy::act`;
the actor expects six model values.

Each policy manifest carries its schema and action contract; its weight SHA-256 binds the weights.
Consumers must validate the manifest, digest, preprocessing and action rule before inference.
`env_options`, when present, records resolved environment row options. Current exports use
CartPole `{action=discrete, task=balance}`, Lander `{action=discrete, dynamics=fixed}`, Acrobot and
MountainCar `{action=discrete}`, and MountainCarContinuous `{action=continuous}` on the MountainCar
row. A manifest without `env_options` loads only when its `env_id` names a single row. Options do
not change environment slugs, run metadata, actor tensors or observation fingerprints.

Categorical SAC exports use bare policy tensors and greedy `argmax`, like discrete PPO and
REINFORCE; continuous SAC retains its `net.` tensor namespace and continuous action rule. Taxi
Q-learning exports are actor-only draft 2 and require the Taxi one-hot encoder before calling
`LoadedPolicy::act`. They do not warm-start a learner, and the browser watch adapter refuses them.
Every manifest records the exporting `oniro_version`. The provenance keys `oniro_commit`,
`gymnasium_commit`, `report_sha256`, `held_out_return`, `eval_seeds` and `solve_bar` are always
written; the first three are `null` unless the exporter supplies them and are validated when
present. Provenance identifies inputs but does not certify training quality.

Taxi Q-learning runs only on CPU, with one lane, raw observations and rewards. It refuses pixels,
normalization, smoothness measurement, multiple lanes, resident execution and browser training.
`run.steps` caps an invocation at 2,000,000 transitions; Taxi episodes are limited to 200 steps.
Checkpoints retain the Q table, versioned recipe, cumulative transition and schedule positions, and
next reset index. Resume restores the schedule and reseeds exploration, but environment and
exploration trajectories continue from new resets rather than the old sequence. The exported Taxi
actor uses `in_out` weights in linear layers 500→6 and 6→6, with no activation and zero biases.

The CLI's schema-1 JSON envelope is one newline-terminated object on stdout with
`schema_version`, `kind`, `status`, `working_directory`, `result` and `error`; logs go to stderr.
Human output and JSON mode are exclusive. On success `error` is null; on failure `result` is null.
Results use the Rust names: `run` carries the `RunResult` keys, `eval` the `EvalReport` keys plus
`run_dir`, and `estimate` the `ResourceEstimate` keys. Python `train` returns the `RunResult` keys
and `evaluate` the `EvalReport` keys. The library refuses non-finite metrics, so no result carries
JSON `null` in place of a number.

Python `str(err)` preserves the core message. New `OniroError` kinds and phases may be added, but
renaming an existing value or dropping the `RuntimeError` base requires a compatibility migration.

## Removal policy

Absence of in-repository call sites does not establish that a public API is unused. Change
unstable APIs together with their consumers. Versioned files and protocols need explicit
compatibility handling.
