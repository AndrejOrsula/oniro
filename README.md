# Oniro

Reinforcement learning in Rust, built on [Burn](https://burn.dev) and
[gymnasium_rs](https://github.com/AndrejOrsula/gymnasium_rs).

![Six training runs in Oniro, replayed in sync until each environment is solved: CartPole and Pendulum from Python, PointMass in WebAssembly, and Taxi, Lander and MountainCarContinuous from Rust.](https://raw.githubusercontent.com/AndrejOrsula/oniro/main/docs/banner.svg)

**[Train an agent in WASM](https://andrejorsula.github.io/oniro/cpu/)** ·
[WebGPU](https://andrejorsula.github.io/oniro/gpu/)

| Algorithm | CPU | GPU | WASM |
| --- | --- | --- | --- |
| PPO | discrete, continuous | discrete, continuous | discrete, continuous |
| SAC | discrete, continuous | discrete, continuous | discrete, continuous |
| TD-MPC2 | discrete, continuous | discrete, continuous | discrete, continuous |
| Dreamer | discrete, continuous | discrete, continuous | discrete, continuous |
| REINFORCE | discrete, continuous | discrete | discrete |
| DQN | | discrete | discrete |
| Q-learning | tabular | | |

## Rust

```toml
[dependencies]
oniro = "0.1" # GPU: features = ["wedge"]
```

```rust
let config = oniro::RunConfig::from_toml_str(
    r#"
    [run]
    steps = 300
    num_envs = 4

    [train]
    algo = "ppo"
    env = "cartpole"

    [ppo]
    learning_rate = 0.001
    "#,
)?;
let run = oniro::run_training(&config)?;
let report = oniro::evaluate_run(run.run_dir(), 10)?;
println!("mean return: {}", report.mean_return()); // 500
```

## Python

```python
import oniro

config = oniro.config(
    run={"steps": 300, "num_envs": 4},
    train={"algo": "ppo", "env": "cartpole"},
    ppo={"learning_rate": 0.001},
)
run = oniro.train(config)
print(oniro.evaluate(run["run_dir"], episodes=10)["mean_return"])
```

## CLI

```sh
cargo run --release -p oniro_cli -- run --config examples/cartpole_ppo.toml
```

[Examples] · [Python] · [Tuning] · [WASM]

[examples]: https://github.com/AndrejOrsula/oniro/tree/main/examples
[python]: https://github.com/AndrejOrsula/oniro/blob/main/crates/oniro_py/README.md
[tuning]: https://github.com/AndrejOrsula/oniro/blob/main/crates/oniro_tuning/README.md
[wasm]: https://github.com/AndrejOrsula/oniro/blob/main/crates/oniro_web/README.md
