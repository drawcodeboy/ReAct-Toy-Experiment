#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

export WIKIPEDIA_USER_AGENT="$(cat ../.secrets/wikipedia_user_agent)"

exec python test.py "$@"
