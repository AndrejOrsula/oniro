#!/usr/bin/env bash
# Formats Oniro's Rust code with the Google Rust Style Guide's rustfmt options.
#
# Usage: scripts/check_rustfmt_guide.sh [--write] [DOMAIN...]
#
# DOMAIN is one of `root` (oniro, oniro_cli, oniro_derive, oniro_py), `oniro_web`,
# `oniro_web_ui`, `oniro_web_gpu` or `oniro_tuning`; the default is all five. Without `--write`
# the script only checks, and fails if any file would change.
#
# The guide's import, hex-literal and macro-matcher rules are rustfmt options that only nightly
# rustfmt implements, so the script runs the pinned nightly below; stable `cargo fmt --check` must
# keep passing on the result, and CI runs both. Each domain is formatted by package (`-p`), so its
# package boundary stays explicit.
set -euo pipefail

NIGHTLY="nightly-2026-11-24"
OPTIONS="imports_granularity=Module,hex_literal_case=Lower,format_macro_matchers=true"

mode=(--check)
domains=()
for arg in "$@"; do
    case "${arg}" in
        --write) mode=() ;;
        root | oniro_web | oniro_web_ui | oniro_web_gpu | oniro_tuning) domains+=("${arg}") ;;
        *)
            echo "check_rustfmt_guide: unknown argument ${arg}" >&2
            exit 2
            ;;
    esac
done
((${#domains[@]})) || domains=(root oniro_web oniro_web_ui oniro_web_gpu oniro_tuning)

# Stable `cargo fmt` drives the pinned nightly rustfmt binary through `RUSTFMT`, so no `cargo +`
# toolchain proxy is needed (CI may put a plain toolchain directory on PATH).
rustfmt="$(rustup which --toolchain "${NIGHTLY}" rustfmt 2>/dev/null || true)"
if [[ -z "${rustfmt}" || ! -x "${rustfmt}" ]]; then
    echo "check_rustfmt_guide: install the pinned rustfmt first:" >&2
    echo "  rustup toolchain install ${NIGHTLY} --profile minimal --component rustfmt" >&2
    exit 2
fi
version="$("${rustfmt}" --version)"
if [[ "${version}" != *nightly* ]]; then
    echo "check_rustfmt_guide: ${rustfmt} is not a nightly rustfmt (${version})" >&2
    exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."
status=0
for domain in "${domains[@]}"; do
    if [[ "${domain}" == root ]]; then
        dir=.
        packages=(-p oniro -p oniro_cli -p oniro_derive -p oniro_py)
    else
        dir="crates/${domain}"
        packages=(-p "${domain}")
    fi
    if (cd "${dir}" && RUSTFMT="${rustfmt}" cargo fmt "${packages[@]}" -- "${mode[@]}" --config "${OPTIONS}"); then
        echo "check_rustfmt_guide: ${domain} ok"
    else
        echo "check_rustfmt_guide: ${domain} is not formatted; run scripts/check_rustfmt_guide.sh --write ${domain}" >&2
        status=1
    fi
done
exit "${status}"
