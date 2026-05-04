#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CASES_DIR="${CASES_DIR:-$ROOT/Test_Cases/functional}"
OUT_ROOT="${1:-$ROOT/temp_result/functional-nonfloat}"
SUMMARY="$OUT_ROOT/summary.tsv"
SKIP_FLOAT="${STARLIGHT_SKIP_FLOAT:-1}"

mkdir -p "$OUT_ROOT"

if [[ -z "${COMPILER_BIN:-}" ]]; then
  cargo build --release --quiet --manifest-path "$ROOT/Cargo.toml"
  export COMPILER_BIN="$ROOT/target/release/compiler"
fi

source "$ROOT/scripts/riscv-env.sh"

{
  printf 'compiler=%s\n' "${COMPILER_BIN:-cargo run}"
  printf 'backend=%s\n' "${STARLIGHT_BACKEND:-ast}"
  "$RISCV_GCC" --version | sed -n '1p'
  "$QEMU_RISCV64" --version | sed -n '1p'
  printf 'sysroot=%s\n' "$RISCV_SYSROOT"
  printf 'march=%s\n' "$RISCV_MARCH"
  printf 'mabi=%s\n' "$RISCV_MABI"
} >"$OUT_ROOT/toolchain.txt"

: >"$SUMMARY"
passed=0
failed=0
skipped=0

for case_path in "$CASES_DIR"/*.sy; do
  base="$(basename "$case_path" .sy)"
  case_dir="$OUT_ROOT/$base"
  expected="${case_path%.sy}.out"
  mkdir -p "$case_dir"

  if [[ "$SKIP_FLOAT" != "0" ]] && grep -Eq '(^|[^[:alnum:]_])float([^[:alnum:]_]|$)|getfloat|getfarray|putfloat|putfarray' "$case_path"; then
    printf 'SKIP\t%s\tfloat-related\n' "$base" | tee -a "$SUMMARY"
    skipped=$((skipped + 1))
    continue
  fi

  if [[ -f "$expected" ]]; then
    cp "$expected" "$case_dir/expected.out"
  else
    : >"$case_dir/expected.out"
  fi

  if "$ROOT/scripts/run-sysy-case.sh" "$case_path" "$case_dir" >"$case_dir/actual.out" 2>"$case_dir/run.err"; then
    if diff -u "$case_dir/expected.out" "$case_dir/actual.out" >"$case_dir/diff.txt"; then
      printf 'PASS\t%s\n' "$base" | tee -a "$SUMMARY"
      passed=$((passed + 1))
    else
      printf 'FAIL\t%s\toutput-mismatch\t%s\n' "$base" "$case_dir/diff.txt" | tee -a "$SUMMARY"
      failed=$((failed + 1))
    fi
  else
    printf 'FAIL\t%s\tcompile-link-run-error\t%s\n' "$base" "$case_dir/run.err" | tee -a "$SUMMARY"
    failed=$((failed + 1))
  fi
done

printf 'SUMMARY\tpassed=%s\tfailed=%s\tskipped=%s\twork=%s\n' "$passed" "$failed" "$skipped" "$OUT_ROOT" | tee -a "$SUMMARY"
