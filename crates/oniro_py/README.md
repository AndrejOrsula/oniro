# Oniro for Python

Train, resume and evaluate Oniro runs from Python 3.10+.

The extension trains on the CPU. GPU tiers and DQN need the `wedge` feature, and Lander and Pusher
need `gymnasium_rapier`; use the Rust crate or the CLI for them.

## Install

From the repository root, build the extension with Rust 1.95 or later.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install maturin==1.16.0 pydantic==2.14.4
maturin develop --release
```

Without `--release`, Maturin builds Oniro's own crates unoptimized, which slows training.

## Train and evaluate

```python
import oniro

config = oniro.config(run={"steps": 5}, train={"algo": "reinforce", "env": "cartpole"})
run = oniro.train(config)
report = oniro.evaluate(run["run_dir"], episodes=5)
print(report["mean_return"])
```

`train` takes a dict of config sections or TOML text and returns the run's paths and steps.
`oniro.train(config, resume_from=run["run_dir"])` continues a run in a new directory. `evaluate`
returns the episode returns and settings; `seed=` replaces the seed the run recorded. Evaluation
permits up to 100,000 episodes. Paths may be strings or `pathlib.Path` objects.

## Configs and errors

`oniro.algos()`, `oniro.envs()` and `oniro.schemas()` list choices, defaults and bounds.
`oniro.config_model("sac")` creates a Pydantic model, and `oniro.config` accepts its instances as
sections. For continuous TD-MPC2, use `oniro.config_model("tdmpc2", space="continuous")`.

Rust failures raise `oniro.OniroError`, a `RuntimeError` with `kind` and optional `phase`. A dict
with unknown keys or mistyped values raises kind `json`. `oniro.config` and `oniro.config_model`
reject arguments they cannot use with `KeyError`, `TypeError` or `ValueError`. Ctrl-C during
main-thread training raises `KeyboardInterrupt`; evaluation runs to completion.

See the [main guide](https://github.com/AndrejOrsula/oniro#readme),
[API policy](https://github.com/AndrejOrsula/oniro/blob/main/docs/api_policy.md) and
[release checklist](https://github.com/AndrejOrsula/oniro/blob/main/docs/release_checklist.md).
