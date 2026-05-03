#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/riscv-env.sh"

CASES_DIR="${1:-$ROOT/Test_Cases/RISCV-1}"
OUT_ROOT="${2:-$ROOT/temp_result/bench-vs-gcc}"
GCC_OPT="${GCC_OPT:--O2}"
RUNS="${RUNS:-1}"
TIMEOUT="${TIMEOUT:-20s}"
SUMMARY="$OUT_ROOT/summary.tsv"

mkdir -p "$OUT_ROOT"
cargo build --release --quiet --manifest-path "$ROOT/Cargo.toml"
COMPILER_BIN="${COMPILER_BIN:-$ROOT/target/release/compiler}"

{
  printf 'cases_dir=%s\n' "$CASES_DIR"
  printf 'runs=%s\n' "$RUNS"
  printf 'timeout=%s\n' "$TIMEOUT"
  printf 'gcc_opt=%s\n' "$GCC_OPT"
  printf 'compiler=%s\n' "$COMPILER_BIN"
  "$RISCV_GCC" --version | sed -n '1p'
  "$QEMU_RISCV64" --version | sed -n '1p'
  printf 'sysroot=%s\n' "$RISCV_SYSROOT"
  printf 'march=%s\n' "$RISCV_MARCH"
  printf 'mabi=%s\n' "$RISCV_MABI"
} >"$OUT_ROOT/toolchain.txt"

printf 'case\tstatus\tgcc_sec\tstarlight_sec\tscore\tgcc_asm\tstarlight_asm\tdiff\n' >"$SUMMARY"

total_score=0
scored_count=0
pass_count=0
fail_count=0

run_timed() {
  local elf="$1"
  local input_file="$2"
  local stdout_prefix="$3"
  local stderr_prefix="$4"
  local time_prefix="$5"
  local best_time=""
  local best_run=1

  for run in $(seq 1 "$RUNS"); do
    local stdout_file="${stdout_prefix}.run${run}"
    local stderr_file="${stderr_prefix}.run${run}"
    local time_file="${time_prefix}.run${run}"
    local elapsed_file="${time_prefix}.elapsed.run${run}"
    local status_file="${time_prefix}.status.run${run}"
    local start_ns
    local end_ns
    local elapsed_ns
    start_ns="$(date +%s%N)"
    set +e
    if [[ -f "$input_file" ]]; then
      timeout "$TIMEOUT" "$ROOT/scripts/riscv-run.sh" "$elf" <"$input_file" >"$stdout_file" 2>"$stderr_file"
    else
      timeout "$TIMEOUT" "$ROOT/scripts/riscv-run.sh" "$elf" >"$stdout_file" 2>"$stderr_file"
    fi
    local status=$?
    set -e
    end_ns="$(date +%s%N)"
    elapsed_ns=$((end_ns - start_ns))
    printf 'start_ns=%s\nend_ns=%s\nelapsed_ns=%s\nstatus=%s\n' "$start_ns" "$end_ns" "$elapsed_ns" "$status" >"$time_file"
    printf '%s\n' "$status" >"$status_file"
    if [[ -s "$stdout_file" ]]; then
      local last_byte
      last_byte="$(tail -c 1 "$stdout_file" | od -An -tx1 | tr -d ' \n')"
      if [[ "$last_byte" != "0a" ]]; then
        printf '\n' >>"$stdout_file"
      fi
    fi
    printf '%s\n' "$status" >>"$stdout_file"
    local elapsed
    elapsed="$(awk -v ns="$elapsed_ns" 'BEGIN { printf "%.6f", ns / 1000000000 }')"
    printf '%s\n' "$elapsed" >"$elapsed_file"
    if [[ -z "$best_time" ]] || awk -v a="$elapsed" -v b="$best_time" 'BEGIN { exit !(a < b) }'; then
      best_time="$elapsed"
      best_run="$run"
    fi
  done

  cp "${stdout_prefix}.run${best_run}" "${stdout_prefix}.best"
  cp "${stderr_prefix}.run${best_run}" "${stderr_prefix}.best"
  cp "${time_prefix}.run${best_run}" "${time_prefix}.raw.best"
  cp "${time_prefix}.elapsed.run${best_run}" "${time_prefix}.best"
  cp "${time_prefix}.status.run${best_run}" "${time_prefix}.status.best"
  cat "${time_prefix}.best"
}

for case_path in "$CASES_DIR"/*.sy; do
  base="$(basename "$case_path" .sy)"
  case_dir="$OUT_ROOT/$base"
  gcc_dir="$case_dir/gcc"
  starlight_dir="$case_dir/starlight"
  mkdir -p "$gcc_dir" "$starlight_dir"

  expected="${case_path%.sy}.out"
  input_file="${case_path%.sy}.in"
  gcc_src="$gcc_dir/$base.gcc.c"
  gcc_asm="$gcc_dir/$base.gcc.s"
  gcc_elf="$gcc_dir/$base.gcc.elf"
  starlight_asm="$starlight_dir/$base.starlight.s"
  starlight_elf="$starlight_dir/$base.starlight.elf"
  diff_file="$case_dir/diff.txt"
  status="PASS"
  score="NA"
  gcc_sec="NA"
  starlight_sec="NA"

  awk -f "$ROOT/scripts/sysy-to-gcc.awk" "$case_path" >"$gcc_src"

  if ! "$RISCV_GCC" \
    -B "$RISCV_BINUTILS_DIR/" \
    -x c \
    -std=gnu11 \
    -include "$ROOT/scripts/gcc-sysy.h" \
    -Wno-implicit-function-declaration \
    -Wno-incompatible-pointer-types \
    -Wno-int-conversion \
    -march="$RISCV_MARCH" \
    -mabi="$RISCV_MABI" \
    "$GCC_OPT" \
    -S "$gcc_src" \
    -o "$gcc_asm" >"$gcc_dir/compile.stdout" 2>"$gcc_dir/compile.stderr"; then
    status="GCC_COMPILE_FAIL"
  elif ! "$ROOT/scripts/riscv-link.sh" "$gcc_asm" "$gcc_elf" >"$gcc_dir/link.stdout" 2>"$gcc_dir/link.stderr"; then
    status="GCC_LINK_FAIL"
  elif ! "$COMPILER_BIN" "$case_path" -S -o "$starlight_asm" >"$starlight_dir/compile.stdout" 2>"$starlight_dir/compile.stderr"; then
    status="STARLIGHT_COMPILE_FAIL"
  elif ! "$ROOT/scripts/riscv-link.sh" "$starlight_asm" "$starlight_elf" >"$starlight_dir/link.stdout" 2>"$starlight_dir/link.stderr"; then
    status="STARLIGHT_LINK_FAIL"
  else
    gcc_sec="$(run_timed "$gcc_elf" "$input_file" "$gcc_dir/stdout" "$gcc_dir/stderr" "$gcc_dir/time")"
    starlight_sec="$(run_timed "$starlight_elf" "$input_file" "$starlight_dir/stdout" "$starlight_dir/stderr" "$starlight_dir/time")"
    gcc_run_status="$(cat "$gcc_dir/time.status.best")"
    starlight_run_status="$(cat "$starlight_dir/time.status.best")"
    cp "$gcc_dir/stdout.best" "$gcc_dir/actual.out"
    cp "$starlight_dir/stdout.best" "$starlight_dir/actual.out"
    cp "$gcc_dir/stderr.best" "$gcc_dir/run.stderr"
    cp "$starlight_dir/stderr.best" "$starlight_dir/run.stderr"

    if [[ "$gcc_run_status" == "124" ]]; then
      status="GCC_TIMEOUT"
    elif [[ "$starlight_run_status" == "124" ]]; then
      status="STARLIGHT_TIMEOUT"
    fi

    if [[ -f "$expected" ]]; then
      cp "$expected" "$case_dir/expected.out"
      gcc_output_ok=1
      starlight_output_ok=1
      if ! diff -u "$expected" "$gcc_dir/actual.out" >"$gcc_dir/diff.txt"; then
        gcc_output_ok=0
      else
        : >"$gcc_dir/diff.txt"
      fi
      if ! diff -u "$expected" "$starlight_dir/actual.out" >"$starlight_dir/diff.txt"; then
        starlight_output_ok=0
      else
        : >"$starlight_dir/diff.txt"
      fi

      if [[ "$status" == "PASS" && "$gcc_output_ok" -eq 0 ]]; then
        status="GCC_OUTPUT_FAIL"
      elif [[ "$status" == "PASS" && "$starlight_output_ok" -eq 0 ]]; then
        status="STARLIGHT_OUTPUT_FAIL"
      fi
    fi

    diff -u "$gcc_dir/actual.out" "$starlight_dir/actual.out" >"$diff_file" || true
    if [[ "$status" == "PASS" ]]; then
      score="$(awk -v g="$gcc_sec" -v s="$starlight_sec" 'BEGIN { if (s > 0) printf "%.4f", (g / s) * 100; else print "NA" }')"
      total_score="$(awk -v t="$total_score" -v x="$score" 'BEGIN { printf "%.6f", t + x }')"
      scored_count=$((scored_count + 1))
      pass_count=$((pass_count + 1))
    fi
  fi

  if [[ "$status" != "PASS" ]]; then
    fail_count=$((fail_count + 1))
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$base" "$status" "$gcc_sec" "$starlight_sec" "$score" "$gcc_asm" "$starlight_asm" "$diff_file" | tee -a "$SUMMARY"
done

avg_score="NA"
if [[ "$scored_count" -gt 0 ]]; then
  avg_score="$(awk -v t="$total_score" -v n="$scored_count" 'BEGIN { printf "%.4f", t / n }')"
fi
printf 'AVERAGE\tSCORED_ONLY\tNA\tNA\t%s\tNA\tNA\tNA\n' "$avg_score" | tee -a "$SUMMARY"
printf 'SUMMARY\tpass=%s\tfail=%s\tscored=%s\tavg_score=%s\twork=%s\n' "$pass_count" "$fail_count" "$scored_count" "$avg_score" "$OUT_ROOT" | tee -a "$SUMMARY"
