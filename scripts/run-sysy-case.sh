#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ $# -lt 1 ]]; then
  echo "usage: scripts/run-sysy-case.sh <case.sy> [workdir]" >&2
  exit 2
fi

case_path="$1"
workdir="${2:-/tmp/starlight-riscv-case}"
mkdir -p "$workdir"

base="$(basename "$case_path" .sy)"
hir="$workdir/$base.hir"
mir="$workdir/$base.mir"
asm="$workdir/$base.s"
elf="$workdir/$base.elf"
stdout_file="$workdir/$base.stdout"
stderr_file="$workdir/$base.stderr"
asm_mode=("-S")
if [[ "${STARLIGHT_BACKEND:-ast}" == "mir" ]]; then
  asm_mode=("--emit-mir-asm")
fi

if [[ -n "${COMPILER_BIN:-}" ]]; then
  "$COMPILER_BIN" "$case_path" --emit-hir -o "$hir"
  "$COMPILER_BIN" "$case_path" --emit-mir -o "$mir"
  "$COMPILER_BIN" "$case_path" "${asm_mode[@]}" -o "$asm"
else
  cargo run --quiet --manifest-path "$ROOT/Cargo.toml" -- "$case_path" --emit-hir -o "$hir"
  cargo run --quiet --manifest-path "$ROOT/Cargo.toml" -- "$case_path" --emit-mir -o "$mir"
  cargo run --quiet --manifest-path "$ROOT/Cargo.toml" -- "$case_path" "${asm_mode[@]}" -o "$asm"
fi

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

# SysY judging treats the main return value as observable output.
if [[ -s "$stdout_file" ]]; then
  last_byte="$(tail -c 1 "$stdout_file" | od -An -tx1 | tr -d ' \n')"
  if [[ "$last_byte" != "0a" ]]; then
    printf '\n' >>"$stdout_file"
  fi
fi
printf '%s\n' "$status" >>"$stdout_file"

cat "$stdout_file"
