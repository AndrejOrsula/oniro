# Oniro browser demos

[CPU demo](https://andrejorsula.github.io/oniro/cpu/) · [GPU demo](https://andrejorsula.github.io/oniro/gpu/)

The CPU demo trains with Flex and renders with WebGL2. The GPU demo trains with WebGPU. The CPU
page's WebGPU badge only reports adapter availability.

## Run locally

Use Rust 1.95+, the `wasm32-unknown-unknown` target and Trunk 0.22.2. Trunk installation needs Rust
1.96.1. From either browser crate directory, run:

```sh
rustup target add wasm32-unknown-unknown
rustup toolchain install 1.96.1 --profile minimal
cargo +1.96.1 install --locked trunk --version 0.22.2
trunk serve
```

Open the local URL printed by Trunk. Cargo must be able to resolve the release's registry packages.

## Controls

Select **Train**; **Run details** shows the recipe and policy. CPU controls also include pause,
resume, playback speed and lanes.

| Action | URL query |
| --- | --- |
| Start seeded PPO | `?algo=ppo&env=cartpole&seed=1&iters=200&go=1` |
| Measure action smoothness | Add `&smoothness=1` to a supported autostart URL |
| Measure GPU phases | Add `&measure=1` for DQN or PPO on CartPole |

See the [versioned smoothness protocol](../../docs/api_policy.md#browser-measurement-output).

## Limits and policies

Training yields to rendering about every 8 ms; an update may take longer. Playback caps at 30 steps
per frame. Limits are 1,000,000 iterations, 1,024 environments and an estimated 512 MiB; an
algorithm may use lower limits.

[Watch PPO on Acrobot](https://andrejorsula.github.io/oniro/cpu/?algo=ppo&env=acrobot&policy=%2Foniro%2Fcpu%2Fpolicies%2Facrobot.policy.json&watch=1&go=1).
Policy paths must be same-origin. Watch uses saved normalization and hidden width; warm-start needs
identity normalization and the learner's hidden width. See the [policy manifests](policies/).
