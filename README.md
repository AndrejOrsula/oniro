# Oniro

Reinforcement learning in Rust, built on [Burn](https://burn.dev): REINFORCE, PPO, SAC, DQN, Q-learning,
TD-MPC2 and Dreamer, from Rust, Python or WebAssembly, on CPU or GPU.

![Six training runs in Oniro, replayed in sync until each environment is solved: CartPole and Pendulum from Python, PointMass in WebAssembly, and Taxi, Lander and MountainCarContinuous from Rust.](docs/banner.svg)

**[Train an agent in your browser](https://andrejorsula.github.io/oniro/cpu/)** ·
[WebGPU version](https://andrejorsula.github.io/oniro/gpu/)

| Algorithm | CPU | GPU | Browser |
| --- | --- | --- | --- |
| REINFORCE | discrete, continuous | discrete | discrete |
| PPO | discrete, continuous | discrete, continuous | discrete, continuous |
| SAC | discrete, continuous | discrete, continuous | discrete, continuous |
| DQN | | discrete | discrete |
| Q-learning | tabular | | |
| TD-MPC2 | discrete, continuous | discrete, continuous | discrete, continuous |
| Dreamer | discrete, continuous | discrete, continuous | discrete, continuous |

The CPU column covers Rust, the CLI and Python; GPU training needs the `wedge` feature. DQN and
REINFORCE on the GPU, and TD-MPC2 and Dreamer on the CPU, also learn from pixels. Environments come
from [gymnasium_rs](https://github.com/AndrejOrsula/gymnasium_rs): `cartpole`, `acrobot`, `mountaincar`,
`mountaincarcontinuous`, `pendulum`, `pointmass`, `flappy` and `taxi`, plus `lander` and `pusher`
with the `gymnasium_rapier` feature.

## Rust

```toml
[dependencies]
oniro = "0.1"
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
println!("mean return: {}", report.mean_return()); // 500, the CartPole maximum
```

The same from the command line, with more configs in [`examples/`](examples):

```sh
cargo run --release -p oniro_cli -- run --config examples/cartpole_ppo.toml
cargo run --release -p oniro_cli -- eval --run-dir RUN_DIR --episodes 10
```

`oniro default-config` prints the default configuration, and
[`oniro-tune`](crates/oniro_tuning/README.md) searches hyperparameters.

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

The extension trains on the CPU. Build it with maturin: [Python guide](crates/oniro_py/README.md).

## WASM

```rust
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct Trainer(Box<dyn oniro::StepTrainer>);

#[wasm_bindgen]
impl Trainer {
    #[wasm_bindgen(constructor)]
    pub fn new(config_toml: &str) -> Result<Trainer, JsError> {
        let config = oniro::RunConfig::from_toml_str(config_toml)?;
        Ok(Self(oniro::build_step_trainer(&config)?))
    }

    /// Advances training one increment; returns the mean return when an update completes.
    pub fn step(&mut self) -> Result<Option<f32>, JsError> {
        Ok(self.0.step()?.map(|update| update.mean_return))
    }

    pub fn finished(&self) -> bool {
        self.0.finished()
    }
}
```

```js
const trainer = new Trainer(configToml);
while (!trainer.finished()) {
  const meanReturn = trainer.step();
  if (meanReturn !== undefined) console.log(meanReturn);
}
```

## GPU features

| Cargo feature | Effect |
| --- | --- |
| `gpu` | wgpu tensors with CPU environments |
| `wedge` | GPU-resident training on Gymnasium's on-device environments; the default `tier = "auto"` uses it where an environment supports it |

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT), at your option.
