#!/usr/bin/env bash
# Run the checks of one CI job. `.github/workflows/rust.yml` runs every job on GitHub Actions, and
# docs/release_checklist.md runs the same jobs locally.
#
# Usage: scripts/ci.sh JOB
#
#   policy         dependency policy, formatting and whitespace
#   tests          Rust tests, doctests and a CLI training run
#   clippy         Clippy and rustdoc across the oniro feature matrix
#   python         Python bindings, package tests and an installed release wheel
#   oniro_web      CPU browser: Node tests, WebAssembly tests and the Trunk bundle
#   oniro_web_gpu  GPU browser: WebAssembly tests and the Trunk bundle
#   oniro_web_ui   shared browser UI
#   tuning         tuning crate
#   model_based    slow model-based learning checks in release mode
#   publish        crates.io release of oniro_derive, oniro and oniro_cli; only the workflow runs it
#
# Run scripts/check_workspace.sh first. Each job expects its tools on PATH; the release checklist
# lists them.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export RUSTDOCFLAGS="-D warnings"

job_policy() {
    scripts/check_supply_chain.sh
    cargo fmt --all --check
    for crate in oniro_web oniro_web_gpu oniro_web_ui oniro_tuning; do
        (cd "crates/${crate}" && cargo fmt -p "${crate}" --check)
    done
    scripts/check_rustfmt_guide.sh
    git diff --check "$(git hash-object -t tree /dev/null)" -- . ':(exclude)crates/oniro/tests/fixtures'
}

job_tests() {
    cargo test --locked --workspace --all-targets
    cargo test --locked --workspace --doc
    cargo test --locked -p oniro --all-targets --no-default-features
    cargo test --locked -p oniro --features gymnasium_rapier --lib --test capability_matrix --test registry_validation
    cargo run --locked -p oniro_cli -- run --config examples/run.toml
}

job_clippy() {
    cargo clippy --locked --workspace --all-targets --exclude oniro_py -- -D warnings
    cargo clippy --locked --workspace --all-targets --all-features --exclude oniro_py -- -D warnings
    cargo clippy --locked -p oniro --all-targets --no-default-features -- -D warnings
    cargo clippy --locked -p oniro --all-targets --no-default-features --features gpu -- -D warnings
    cargo clippy --locked -p oniro --all-targets --features wedge -- -D warnings
    cargo doc --locked -p oniro --no-deps --document-private-items --no-default-features
    cargo doc --locked -p oniro --no-deps --document-private-items
    cargo doc --locked -p oniro --no-deps --document-private-items --features wedge
    cargo doc --locked -p oniro --no-deps --document-private-items --all-features
}

job_python() {
    cargo test --locked -p oniro_py --features auto-initialize -- --nocapture
    cargo clippy --locked -p oniro_py --all-targets --features auto-initialize -- -D warnings
    ONIRO_REQUIRE_MATURIN=1 python -m pytest tests -q
    local wheel_dir wheel
    wheel_dir="$(mktemp -d)"
    maturin build --release --locked --out "${wheel_dir}"
    wheel="$(find "${wheel_dir}" -maxdepth 1 -name 'oniro-*.whl' -print -quit)"
    test -n "${wheel}"
    python -m pip install --force-reinstall --no-deps "${wheel}"
    python crates/oniro_py/tests/test_oniro.py
    rm -rf -- "${wheel_dir}"
}

job_oniro_web() {
    node --test scripts/*.test.mjs
    cd crates/oniro_web
    cargo clippy --locked --target wasm32-unknown-unknown --all-targets -- -D warnings
    WASM_BINDGEN_TEST_TIMEOUT=180 cargo test --locked --target wasm32-unknown-unknown
    WASM_BINDGEN_TEST_TIMEOUT=180 cargo test --locked --release --target wasm32-unknown-unknown --test model_based_link
    trunk build --release --locked
}

job_oniro_web_gpu() {
    cd crates/oniro_web_gpu
    cargo clippy --locked --target wasm32-unknown-unknown --all-targets -- -D warnings
    cargo test --locked --target wasm32-unknown-unknown
    trunk build --release --locked
}

job_oniro_web_ui() {
    cd crates/oniro_web_ui
    cargo clippy --locked --target wasm32-unknown-unknown --all-targets -- -D warnings
    cargo test --locked
}

job_tuning() {
    cd crates/oniro_tuning
    cargo clippy --locked --all-targets -- -D warnings
    cargo clippy --locked --all-targets --features sqlite -- -D warnings
    cargo clippy --locked --all-targets --features wedge -- -D warnings
    cargo doc --locked --no-deps
    cargo test --locked
    cargo test --locked --features sqlite --lib
}

# Run one ignored release-mode test. Fail unless the filter selects exactly one test, so a renamed
# test cannot pass by running nothing.
run_ignored() {
    local command=(cargo test --locked -p oniro --features gymnasium --release "$@")
    local listed count
    listed="$("${command[@]}" -- --ignored --list)" || return 1
    count="$(grep -c ': test$' <<< "${listed}")" || true
    if [[ "${count}" -ne 1 ]]; then
        echo "ci.sh: '$*' selects ${count} ignored tests instead of 1" >&2
        return 1
    fi
    "${command[@]}" -- --ignored --nocapture
}

# Run every learning check, then fail if any failed.
job_model_based() {
    local status=0
    run_ignored --test tdmpc2_continuous continuous_tdmpc2_solves_pendulum || status=1
    run_ignored --lib dreamer_continuous_pendulum_solves || status=1
    run_ignored --test tdmpc2 tdmpc2_learns_to_control_cartpole || status=1
    run_ignored --test world_model dreamer_learns_to_control_cartpole || status=1
    return "${status}"
}

# Publish the crates of the release tag in dependency order. Cargo reads CARGO_REGISTRY_TOKEN.
job_publish() {
    local id
    id=$(cargo pkgid --locked -p oniro)
    if [[ "${RELEASE_TAG:-}" != "v${id##*[#@]}" ]]; then
        echo "release tag '${RELEASE_TAG:-}' is not v${id##*[#@]}, the version of the crates" >&2
        return 1
    fi
    cargo publish --locked -p oniro_derive -p oniro -p oniro_cli
}

JOBS="policy tests clippy python oniro_web oniro_web_gpu oniro_web_ui tuning model_based publish"
if [[ $# -ne 1 || " ${JOBS} " != *" $1 "* ]]; then
    echo "usage: scripts/ci.sh JOB, where JOB is one of: ${JOBS}" >&2
    exit 2
fi
set -x
"job_$1"
