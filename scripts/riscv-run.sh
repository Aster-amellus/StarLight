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

qemu_args=()
if [[ -n "${QEMU_RISCV64_CPU:-}" ]]; then
  qemu_args+=("-cpu" "$QEMU_RISCV64_CPU")
fi
if [[ -n "${QEMU_RISCV64_ARGS:-}" ]]; then
  while IFS= read -r arg; do
    if [[ -n "$arg" ]]; then
      qemu_args+=("$arg")
    fi
  done <<<"$QEMU_RISCV64_ARGS"
fi

exec "$QEMU_RISCV64" "${qemu_args[@]}" -L "$RISCV_SYSROOT" "$elf" "$@"
