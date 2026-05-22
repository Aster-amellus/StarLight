#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:-help}"
OUT_ROOT="${2:-temp_result/docker-hotspots-$MODE}"

usage() {
  cat <<'USAGE'
usage: scripts/docker-hotspot-suite.sh <smoke|code-size|arith|loop-address|all-hotspots> [out_root]

Runs small benchmark/correctness subsets chosen for the current optimization
work, instead of benchmarking every high-scoring case on every iteration.

modes:
  smoke         targeted functional cases for default backend correctness
  code-size     huge global/zero-data and emitted-assembly size hotspots
  arith         strength-reduction, div/rem, call-heavy arithmetic hotspots
  loop-address  loop, array indexing, matrix/sort memory-traffic hotspots
  all-hotspots  union of the benchmark hotspot groups

Common knobs are forwarded to scripts/docker-test.sh:
  STARLIGHT_DOCKER_BUILD=0
  STARLIGHT_DOCKER_PROXY=127.0.0.1:7890
  RUNS=5 BENCH_ITERATIONS=3 BENCH_WARMUP_RUNS=1 TIMEOUT=60s
USAGE
}

run_functional_subset() {
  local cases="$1"
  local cases_dir
  local out
  cases_dir="$(container_path "$ROOT/Test_Cases/functional")"
  out="$(container_path "$2")"
  FUNCTIONAL_CASES="$cases" "$ROOT/scripts/docker-test.sh" functional "$cases_dir" "$out"
}

run_bench_subset() {
  local cases_dir
  local cases="$2"
  local out
  cases_dir="$(container_path "$1")"
  out="$(container_path "$3")"
  BENCH_CASES="$cases" "$ROOT/scripts/docker-test.sh" bench "$cases_dir" "$out"
}

container_path() {
  local path="$1"
  if [[ "$path" == "$ROOT" ]]; then
    printf '.\n'
  elif [[ "$path" == "$ROOT/"* ]]; then
    printf '%s\n' "${path#"$ROOT/"}"
  else
    printf '%s\n' "$path"
  fi
}

overall_status=0

run_step() {
  "$@" || {
    local status=$?
    if [[ "$overall_status" -eq 0 ]]; then
      overall_status="$status"
    fi
  }
}

case "$MODE" in
  smoke)
    run_functional_subset \
      "00_main 03_arr_defn2 25_while_if 28_while_test3 38_op_priority4 66_exgcd 81_skip_spaces 87_many_params 99_matrix_tran" \
      "$OUT_ROOT/functional"
    ;;
  code-size)
    run_step run_bench_subset "Test_Cases/RISCV-1" \
      "crypto-1 crypto-2 crypto-3 gameoflife-oscillator gameoflife-p61glidergun" \
      "$OUT_ROOT/riscv-1"
    run_step run_bench_subset "Test_Cases/h_functional" \
      "29_long_line 30_many_dimensions" \
      "$OUT_ROOT/h_functional"
    exit "$overall_status"
    ;;
  arith)
    run_bench_subset "Test_Cases/RISCV-1" \
      "crypto-1 crypto-2 crypto-3 h-1-03 h-4-03 fft1" \
      "$OUT_ROOT/riscv-1"
    ;;
  loop-address)
    run_step run_bench_subset "Test_Cases/RISCV-1" \
      "01_mm1 01_mm2 01_mm3 03_sort2 sort_search transpose2 matmul2 fft1" \
      "$OUT_ROOT/riscv-1"
    run_step run_bench_subset "Test_Cases/RISCV-2" \
      "2025-PDZ-59 2025-N3A-33 2025-EQV-46 2025-18P-6 2025-HB2-9" \
      "$OUT_ROOT/riscv-2"
    exit "$overall_status"
    ;;
  all-hotspots)
    run_step "$ROOT/scripts/docker-hotspot-suite.sh" smoke "$OUT_ROOT/smoke"
    run_step "$ROOT/scripts/docker-hotspot-suite.sh" code-size "$OUT_ROOT/code-size"
    run_step "$ROOT/scripts/docker-hotspot-suite.sh" arith "$OUT_ROOT/arith"
    run_step "$ROOT/scripts/docker-hotspot-suite.sh" loop-address "$OUT_ROOT/loop-address"
    exit "$overall_status"
    ;;
  help|-h|--help)
    usage
    ;;
  *)
    echo "unknown hotspot mode: $MODE" >&2
    usage >&2
    exit 2
    ;;
esac
