#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/riscv-env.sh"

if [[ $# -lt 2 ]]; then
  echo "usage: scripts/riscv-link.sh <input.s> <output-elf> [extra-gcc-args...]" >&2
  exit 2
fi

input="$1"
output="$2"
shift 2

"$RISCV_GCC" \
  -B "$RISCV_BINUTILS_DIR/" \
  -march="$RISCV_MARCH" \
  -mabi="$RISCV_MABI" \
  "$input" \
  "$ROOT/compiler2025-main/libsysy_riscv.a" \
  -o "$output" \
  "$@"
