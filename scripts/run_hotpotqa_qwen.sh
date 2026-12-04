#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$script_dir/run_hotpotqa.sh" --model "Qwen/Qwen3-8B" --seed 233 --limit 30 "$@"
