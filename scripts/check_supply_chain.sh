#!/usr/bin/env bash
# Check advisories, licenses, sources and unused dependencies in all five Cargo workspaces with
# cargo-deny (policy in deny.toml) and cargo-machete.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DOMAINS=(
    "."
    "crates/oniro_web"
    "crates/oniro_web_gpu"
    "crates/oniro_web_ui"
    "crates/oniro_tuning"
)

# A fresh database prevents an interrupted clone from breaking later runs.
# cargo-deny reads its database path from the config file.
advisory_root="$(mktemp -d "${TMPDIR:-/tmp}/oniro-advisory.XXXXXX")"
trap 'rm -rf -- "${advisory_root}"' EXIT
deny_config="${advisory_root}/deny.toml"
if [[ "$(grep -c '^\[advisories\]$' "${REPO_ROOT}/deny.toml")" -ne 1 ]]; then
    echo "deny.toml must contain exactly one [advisories] table" >&2
    exit 1
fi
awk -v db_path="${advisory_root}/advisory-dbs" \
    '{ print } $0 == "[advisories]" { print "db-path = \"" db_path "\"" }' \
    "${REPO_ROOT}/deny.toml" > "${deny_config}"

for domain in "${DOMAINS[@]}"; do
    echo "== supply chain: ${domain} =="
    cargo deny --manifest-path "${REPO_ROOT}/${domain}/Cargo.toml" --config "${deny_config}" \
        --locked --all-features check
    cargo machete "${REPO_ROOT}/${domain}"
done
