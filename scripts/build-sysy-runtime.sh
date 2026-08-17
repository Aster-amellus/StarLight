#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/riscv-env.sh"

source_dir="$ROOT/runtime/sysy"
runtime_root="${STARLIGHT_SYSY_RUNTIME_DIR:-$ROOT/target/sysy-runtime}"

if [[ ! -x "$RISCV_AR" ]]; then
  echo "missing executable RISCV_AR=$RISCV_AR" >&2
  exit 127
fi

runtime_identity="$(
  {
    sha256sum "$source_dir/sylib.c" "$source_dir/sylib.h"
    sha256sum "$RISCV_GCC" "$RISCV_AR"
    "$RISCV_GCC" --version | sed -n '1p'
    printf 'march=%s\nmabi=%s\n' "$RISCV_MARCH" "$RISCV_MABI"
  } | sha256sum | awk '{print $1}'
)"
output_dir="$runtime_root/$runtime_identity"
archive="$output_dir/libsysy_riscv.a"

if [[ ! -f "$archive" ]]; then
  mkdir -p "$runtime_root"
  build_dir="$(mktemp -d "$runtime_root/.build.XXXXXX")"
  trap 'rm -rf "$build_dir"' EXIT
  "$RISCV_GCC" \
    -std=gnu11 \
    -O2 \
    -march="$RISCV_MARCH" \
    -mabi="$RISCV_MABI" \
    -I "$source_dir" \
    -c "$source_dir/sylib.c" \
    -o "$build_dir/sylib.o"
  "$RISCV_AR" rcsD "$build_dir/libsysy_riscv.a" "$build_dir/sylib.o"
  mkdir -p "$output_dir"
  mv "$build_dir/libsysy_riscv.a" "$archive"
fi

printf '%s\n' "$archive"
