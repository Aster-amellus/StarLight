#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export STARLIGHT_SKIP_FLOAT=0
exec "$ROOT/scripts/run-functional-nonfloat.sh" "${1:-$ROOT/temp_result/functional-all}"
