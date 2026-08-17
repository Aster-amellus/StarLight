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
runtime_archive="${STARLIGHT_SYSY_RUNTIME:-$("$ROOT/scripts/build-sysy-runtime.sh")}"

if [[ ! -f "$runtime_archive" ]]; then
  echo "missing SysY runtime archive: $runtime_archive" >&2
  exit 127
fi

"$RISCV_GCC" \
  -B "$RISCV_BINUTILS_DIR/" \
  -march="$RISCV_MARCH" \
  -mabi="$RISCV_MABI" \
  "$input" \
  "$runtime_archive" \
  -o "$output" \
  "$@"
