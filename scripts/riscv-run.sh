#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/riscv-env.sh"

if [[ $# -lt 1 ]]; then
  echo "usage: scripts/riscv-run.sh <elf> [args...]" >&2
  exit 2
fi

elf="$1"
shift

exec "$QEMU_RISCV64" -L "$RISCV_SYSROOT" "$elf" "$@"
