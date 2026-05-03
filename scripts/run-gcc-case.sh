#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/riscv-env.sh"

if [[ $# -lt 1 ]]; then
  echo "usage: scripts/run-gcc-case.sh <case.sy> [workdir] [gcc-opt]" >&2
  exit 2
fi

case_path="$1"
workdir="${2:-/tmp/starlight-gcc-case}"
gcc_opt="${3:-${GCC_OPT:--O2}}"
mkdir -p "$workdir"

base="$(basename "$case_path" .sy)"
gcc_src="$workdir/$base.gcc.c"
asm="$workdir/$base.gcc.s"
elf="$workdir/$base.gcc.elf"
stdout_file="$workdir/$base.gcc.stdout"
stderr_file="$workdir/$base.gcc.stderr"

awk -f "$ROOT/scripts/sysy-to-gcc.awk" "$case_path" >"$gcc_src"

"$RISCV_GCC" \
  -B "$RISCV_BINUTILS_DIR/" \
  -x c \
  -std=gnu11 \
  -include "$ROOT/scripts/gcc-sysy.h" \
  -Wno-implicit-function-declaration \
  -Wno-incompatible-pointer-types \
  -Wno-int-conversion \
  -march="$RISCV_MARCH" \
  -mabi="$RISCV_MABI" \
  "$gcc_opt" \
  -S "$gcc_src" \
  -o "$asm"

"$ROOT/scripts/riscv-link.sh" "$asm" "$elf"

input_file="${case_path%.sy}.in"
set +e
if [[ -f "$input_file" ]]; then
  "$ROOT/scripts/riscv-run.sh" "$elf" <"$input_file" >"$stdout_file" 2>"$stderr_file"
else
  "$ROOT/scripts/riscv-run.sh" "$elf" >"$stdout_file" 2>"$stderr_file"
fi
status=$?
set -e

if [[ -s "$stdout_file" ]]; then
  last_byte="$(tail -c 1 "$stdout_file" | od -An -tx1 | tr -d ' \n')"
  if [[ "$last_byte" != "0a" ]]; then
    printf '\n' >>"$stdout_file"
  fi
fi
printf '%s\n' "$status" >>"$stdout_file"

cat "$stdout_file"
