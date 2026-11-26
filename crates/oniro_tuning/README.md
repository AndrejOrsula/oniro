# Oniro tuning

`oniro-tune` searches training configurations. Study files and the worker protocol are unstable and
may change between versions.

## Run trials

From `crates/oniro_tuning/`, validate and run 32 PPO CartPole trials:

```sh
cargo run --release -- check --space spaces/ppo_cartpole.toml
cargo run --release -- tune --space spaces/ppo_cartpole.toml --out tuning/ppo --trials 32
cargo run --release -- report tuning/ppo
```

Resume with `cargo run --release -- resume tuning/ppo --trials 48` to raise the total to 48.
For SQLite, pass `--features sqlite` before Cargo's `--` and `--storage study.db` after `tune`.
Use `--features wedge` for GPU training.

## Search spaces

Each `[space]` key selects a config field. One choice fixes it; a distribution samples it. Omitted
fields use `--base` or defaults.

```toml
[space]
"train.algo"        = "choice(ppo)"
"ppo.learning_rate" = "loguniform(1e-5, 1e-2)"
"ppo.epochs"        = "int(1, 20)"
```

The tuner assigns trial seeds and output paths. Invalid samples fail. Default scoring averages 10
greedy episodes; `--objective eval` supports GPU-resident spaces. Retest top trials on separate
seeds.

## Schedules and populations

Use ASHA with `--scheduler asha --rung-steps N` to stop weak trials early. Segment runs with
`--segment-steps N`; add `--no-resume-segments` to restart each segment. PBT and PB2 copy settings
at segment boundaries. In-run ASHA requires one tune seed and `eval_every` no greater than `N`.
Resident SAC and TD-MPC2 segments start with empty replay; resident TD-MPC2 segments also repeat
random prefill.

`oniro-tune population --space S --arm ARM --out DIR` trains one run of the base config and writes
`DIR/outcome.json`. The space's single values apply to every arm; its other keys, each a float or
integer live key, span the population. The `perturb` (PBT) and `pb2` arms train 2–16 members
(`--members`, default 4) that copy better members and explore that space; `static` never copies,
and `default` trains without a population. Every arm collects the same environment transitions, so
outcomes compare directly. A population arm's outcome includes the deployed member's schedule. CPU
SAC and PPO accept populations, and PPO members must divide `run.num_envs`; Dreamer and TD-MPC2
require `--experimental`.

## Acceptance

- `--gate-best F` and `--gate-last F` set per-seed minimums; `--stop-on-gate` stops new trials once
  met.
- `--gate-seeds` requires every score to exceed its minimum. Checkpoint evaluation supports only
  `--gate-last`.
- Failed acceptance checks keep the report and exit 4. `--export-policy DIR` requires checkpoint
  evaluation, one tune seed and at least one test seed. `--oniro-commit` and `--gymnasium-commit`
  optionally record full commit IDs in the export's provenance.

One worker runs in-process; multiple workers or `--isolate` use child processes and write `logs/`.
The first interrupt stops with a report; the second kills workers. Limits: 4,096 trials or seeds,
128 workers, 10,000 evaluation episodes, 4,096 curve points and 168 hours per trial.

See the [API policy](../../docs/api_policy.md#stability-and-api-inventory) and
[release checklist](../../docs/release_checklist.md).
