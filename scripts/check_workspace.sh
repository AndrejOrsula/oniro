#!/usr/bin/env bash
# Check that each of the five Cargo workspaces has a committed lockfile that resolves under
# `cargo metadata --locked`. See docs/release_checklist.md.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DOMAINS=(
    "."
    "crates/oniro_web"
    "crates/oniro_web_gpu"
    "crates/oniro_web_ui"
    "crates/oniro_tuning"
)
status=0

for domain in "${DOMAINS[@]}"; do
    if [[ ! -f "${REPO_ROOT}/${domain}/Cargo.lock" ]]; then
        echo "FAIL: ${domain}/Cargo.lock is missing"
        status=1
    elif metadata_err="$( { cd "${REPO_ROOT}/${domain}" && cargo metadata --locked --format-version 1; } 2>&1 > /dev/null )"; then
        echo "ok: ${domain}"
    else
        echo "FAIL: ${domain}"
        printf '      %s\n' "${metadata_err//$'\n'/$'\n'      }"
        status=1
    fi
done

if [[ "${status}" -ne 0 ]]; then
    echo "RESULT: FAIL. Every workspace needs an up-to-date Cargo.lock; see docs/release_checklist.md."
    exit "${status}"
fi
echo "RESULT: OK. All ${#DOMAINS[@]} lockfiles resolve under --locked."
