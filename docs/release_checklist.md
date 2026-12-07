# Maintainer release checklist

Use this checklist to verify a source change or prepare a release. Rust 1.95 is the workspace
toolchain.

## Before building

- Read the relevant crate README and inspect the exact diff.
- Keep build output out of commits and source archives. `git status --short` lists changed and
  untracked files; `git clean -ndX` lists ignored files without deleting them.

## Lockfiles

The root, CPU browser, GPU browser, shared browser UI and tuning workspaces each commit a
`Cargo.lock`. Every check runs Cargo with `--locked`, so a missing or outdated lockfile fails the
check instead of being regenerated. Check all five first:

```sh
scripts/check_workspace.sh
```

Change a lockfile only to update dependencies: edit the manifest, run `cargo update -p <crate>` in
each affected workspace, review the lockfile diff and commit the manifests and lockfiles together.
Dependabot updates only the pinned GitHub Actions, except patch releases of
`taiki-e/install-action`: update that pin by hand together with the tool versions it installs.

## Checks

Each job in `.github/workflows/rust.yml` runs `scripts/ci.sh <job>`. Run the same jobs from the
repository root: the jobs a change affects, and every job before a release. The workflow runs its
jobs only in a public repository.

| Job | Checks | Tools besides Rust 1.95 |
| --- | --- | --- |
| `policy` | cargo-deny and cargo-machete for all five workspaces, stable and style-guide formatting, whitespace | cargo-deny 0.22.1, cargo-machete 0.10.1, the nightly rustfmt named in `scripts/check_rustfmt_guide.sh` |
| `tests` | Workspace tests and doctests, the minimal core, Rapier tasks and a CLI run of `examples/run.toml` | Python 3 for PyO3 |
| `clippy` | Clippy across the `oniro` feature matrix and strict rustdoc | None |
| `python` | Python bindings, `pytest` suite and an installed release wheel | The virtual environment below |
| `oniro_web` | Node tests for `scripts/*.test.mjs`, WebAssembly Clippy and tests, release Trunk bundle | `wasm32-unknown-unknown` target, Node, wasm-bindgen-test-runner 0.2.130, Trunk 0.22.2, Chrome and ChromeDriver |
| `oniro_web_gpu` | WebAssembly Clippy and tests, release Trunk bundle | As for `oniro_web` |
| `oniro_web_ui` | WebAssembly Clippy and native tests | `wasm32-unknown-unknown` target |
| `tuning` | Clippy without features, with `sqlite` and with `wedge`; rustdoc and tests | None |
| `model_based` | Four ignored release-mode learning checks; slow, so CI runs them weekly | None |

The browser crates' Cargo configuration sets a test runner, not a default build target, so their
commands pass `--target wasm32-unknown-unknown`. Headless Chrome runs the CPU browser's
`model_based_link` test, in release mode to exercise the optimized WebAssembly link, and the GPU
browser's backend unit tests and `demo_kit` test. The other WebAssembly tests run in Node.

## Physical GPU release check

Qualify the registry-resolved GPU dependencies on a physical GPU before release. Confirm the
selected adapter is physical, then verify mapped buffer readback, successful retry after a
transient readback failure, and clean device shutdown. Compile-only or software-adapter results do
not qualify. Record the registry package versions, adapter and outcome.

These Oniro selectors cover the existing bridge/readback, initialization retry and teardown paths:

```sh
cargo test --locked -p oniro --features wedge --test burn_cubecl_bridge -- --test-threads=1
cargo test --locked -p oniro --features wedge --test burn_cubecl_wedge -- --test-threads=1
cargo test --locked -p oniro --features wedge --lib cancelled_driver_is_abandoned_and_a_later_call_retries_the_whole_body
cargo test --locked -p oniro --features wedge --test gpu_teardown -- --test-threads=1
```

The retry selector covers initialization after cancellation; release evidence must also confirm
recovery from a transient mapped-readback failure on the selected registry provider. The teardown
test runs on Linux. State unavailable hardware checks explicitly in release notes.

The GPU-resident tier's learning checks take minutes and run separately:

```sh
cargo test --locked -p oniro --features wedge --test wedge_solves -- --ignored
```

## Python package

The `python` job needs an activated virtual environment with Python 3.10 or later and the pinned
test tools. From the repository root:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install maturin==1.16.0 pytest==9.2.0 pydantic==2.14.4
scripts/ci.sh python
```

The job builds a release wheel, installs it into the environment and runs
`crates/oniro_py/tests/test_oniro.py`, a smoke script that exercises training, resume and
evaluation. Build a source archive with `maturin sdist` when packaging metadata or archive
inclusion rules change.

## Release review

- Confirm the README and crate guides describe behavior implemented by the release.
- Keep every link and image of the root README absolute. crates.io shows that README for `oniro`,
  `oniro_cli` and `oniro_derive` and resolves a relative path against the crate's directory;
  the `release_gate` test checks it.
- Check links between user guides and the API policy.
- Confirm both license texts are included in source and binary package metadata.
- Review the crates.io file lists with `cargo package --list -p <crate>` for `oniro`, `oniro_cli`
  and `oniro_derive`. `oniro_py` ships only as a Python package.
- Run `.github/workflows/rust.yml` for the release commit and review failed or skipped jobs; a
  skipped job or hardware check is not evidence of a pass.
- Publish a GitHub release tagged `v<version>`. The workflow then runs on the tag and, once its
  jobs pass, `scripts/ci.sh publish` publishes `oniro_derive`, `oniro` and `oniro_cli` to crates.io
  with the repository secret `CARGO_REGISTRY_TOKEN`.
- Record version, source revision, resolved dependency versions and lockfile checksums, toolchain
  and verification results in the release record.

See the [API and compatibility policy](api_policy.md), [Python guide](../crates/oniro_py/README.md),
[browser guide](../crates/oniro_web/README.md) and [tuning guide](../crates/oniro_tuning/README.md).
