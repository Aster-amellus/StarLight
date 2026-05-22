#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/riscv-env.sh"

usage() {
  cat <<'USAGE'
usage: scripts/bench-external.sh <compiler> <test_set> [out_dir]
  compiler:  gcc | java | goat | sl
  test_set:  RISCV-1 | RISCV-2
  out_dir:   output directory (default: temp_result/external-bench/<compiler>-<test_set>)
  GCC_OPT:   GCC baseline optimization flag, default -O2; run again with GCC_OPT=-O3 for the O3 comparison
USAGE
}

COMPILER_NAME="${1:-}"
TEST_SET="${2:-}"
OUT_ROOT="${3:-$ROOT/temp_result/external-bench/${COMPILER_NAME}-${TEST_SET}}"
RUNS=3
TIMEOUT_SEC=60
BENCH_ITERATIONS=1
GCC_OPT="${GCC_OPT:--O2}"

if [[ -z "$COMPILER_NAME" || -z "$TEST_SET" ]]; then
  usage >&2
  exit 2
fi

case "$COMPILER_NAME" in
  gcc)
    COMPILER_BIN="$ROOT/../compilers/T202510006206148-1184/build/compiler"
    COMPILER_CMD=("$COMPILER_BIN" "-S" "-O1" "-o")
    LABEL="GeeCeeCee"
    ;;
  java)
    COMPILER_BIN=""
    COMPILER_CMD=(java -cp "$ROOT/../compilers/T202510284206538-834/build/classes" Compiler)
    LABEL="SystemF"
    JAVA_STDIN=1
    ;;
  goat)
    COMPILER_BIN="$ROOT/../compilers/goat_compiler_2025/build/sysc"
    COMPILER_CMD=("$COMPILER_BIN" "-O1" "-S" "-o")
    LABEL="Goat"
    ;;
  sl)
    COMPILER_BIN="$ROOT/target/release/compiler"
    COMPILER_CMD=("$COMPILER_BIN" "-O1" "-S" "-o")
    LABEL="StarLight"
    ;;
  *)
    echo "unknown compiler: $COMPILER_NAME" >&2
    exit 2
    ;;
esac

CASES_DIR="$ROOT/Test_Cases/$TEST_SET"
if [[ ! -d "$CASES_DIR" ]]; then
  echo "test set not found: $CASES_DIR" >&2
  exit 2
fi

mkdir -p "$OUT_ROOT"
SUMMARY="$OUT_ROOT/summary.tsv"

echo "=== External Benchmark ==="
echo "Compiler: $LABEL ($COMPILER_NAME)"
echo "Test set: $TEST_SET"
echo "Output:   $OUT_ROOT"
echo ""

# collect cases
declare -a CASE_PATHS=()
for f in "$CASES_DIR"/*.sy; do
  CASE_PATHS+=("$f")
done
echo "Found ${#CASE_PATHS[@]} test cases"

# write header
{
  printf 'case\tstatus\tgcc_sec\ttarget_sec\tgcc_spread\ttarget_spread\tscore\n'
} >"$SUMMARY"

TOTAL_SCORE=0
SCORED_COUNT=0
PASS_COUNT=0
FAIL_COUNT=0
SKIP_COUNT=0

for case_path in "${CASE_PATHS[@]}"; do
  base="$(basename "$case_path" .sy)"
  case_dir="$OUT_ROOT/$base"
  gcc_dir="$case_dir/gcc"
  my_dir="$case_dir/$COMPILER_NAME"
  mkdir -p "$gcc_dir" "$my_dir"

  input_file="$CASES_DIR/$base.in"
  expected_file="$CASES_DIR/$base.out"
  diff_file="$case_dir/diff.txt"

  gcc_src="$gcc_dir/$base.gcc.c"
  gcc_asm="$gcc_dir/$base.gcc.s"
  gcc_elf="$gcc_dir/$base.gcc.elf"
  my_asm="$my_dir/$base.s"
  my_elf="$my_dir/$base.elf"

  status="PASS"
  gcc_sec="NA"
  my_sec="NA"
  gcc_spread="NA"
  my_spread="NA"
  score="NA"

  # STEP 1: convert .sy to GCC .c and compile with GCC
  awk -f "$ROOT/scripts/sysy-to-gcc.awk" "$case_path" >"$gcc_src" 2>/dev/null
  if ! "$RISCV_GCC" \
    -B "$RISCV_BINUTILS_DIR/" \
    -x c -std=gnu11 \
    -include "$ROOT/scripts/gcc-sysy.h" \
    -Wno-implicit-function-declaration \
    -Wno-incompatible-pointer-types \
    -Wno-int-conversion \
    -march="$RISCV_MARCH" -mabi="$RISCV_MABI" \
    "$GCC_OPT" -S "$gcc_src" -o "$gcc_asm" \
    >"$gcc_dir/compile.stdout" 2>"$gcc_dir/compile.stderr"; then
    status="GCC_COMPILE_FAIL"
  elif ! "$ROOT/scripts/riscv-link.sh" "$gcc_asm" "$gcc_elf" \
    >"$gcc_dir/link.stdout" 2>"$gcc_dir/link.stderr"; then
    status="GCC_LINK_FAIL"
  fi

  # STEP 2: compile with target compiler
  if [[ "$status" == "PASS" ]]; then
    if [[ -n "${JAVA_STDIN:-}" ]]; then
      if ! "${COMPILER_CMD[@]}" "$case_path" -o "$my_asm" >"$my_dir/compile.stdout" 2>"$my_dir/compile.stderr" </dev/null; then
        status="$( [[ "$status" == "PASS" ]] && echo "${COMPILER_NAME^^}_COMPILE_FAIL" || echo "$status+${COMPILER_NAME^^}_COMPILE_FAIL")"
      fi
    else
      if ! "${COMPILER_CMD[@]}" "$my_asm" "$case_path" >"$my_dir/compile.stdout" 2>"$my_dir/compile.stderr"; then
        status="$( [[ "$status" == "PASS" ]] && echo "${COMPILER_NAME^^}_COMPILE_FAIL" || echo "$status+${COMPILER_NAME^^}_COMPILE_FAIL")"
      fi
    fi
    if [[ "$status" == "PASS" ]]; then
      if ! grep -q '^\s*\.' "$my_asm" 2>/dev/null && ! grep -q '^\s*[a-z]' "$my_asm" 2>/dev/null; then
        status="${COMPILER_NAME^^}_NO_ASM"
      elif ! "$ROOT/scripts/riscv-link.sh" "$my_asm" "$my_elf" \
        >"$my_dir/link.stdout" 2>"$my_dir/link.stderr"; then
        status="$( [[ "$status" == "PASS" ]] && echo "${COMPILER_NAME^^}_LINK_FAIL" || echo "$status+${COMPILER_NAME^^}_LINK_FAIL")"
      fi
    fi
  fi

  # STEP 3: run GCC binary and measure time
  if [[ "$status" == "PASS" ]]; then
    gcc_stdout_prefix="$gcc_dir/stdout"
    gcc_stderr_prefix="$gcc_dir/stderr"
    gcc_time_prefix="$gcc_dir/time"

    : >"${gcc_time_prefix}.times.tsv"
    for run in $(seq 1 "$RUNS"); do
      start_ns="$(date +%s%N)"
      out_file="${gcc_stdout_prefix}.run${run}"
      err_file="${gcc_stderr_prefix}.run${run}"
      set +e
      if [[ -f "$input_file" ]]; then
        timeout "$TIMEOUT_SEC" "$ROOT/scripts/riscv-run.sh" "$gcc_elf" <"$input_file" >"$out_file" 2>"$err_file"
      else
        timeout "$TIMEOUT_SEC" "$ROOT/scripts/riscv-run.sh" "$gcc_elf" >"$out_file" 2>"$err_file"
      fi
run_status=$?
      set -e
      end_ns="$(date +%s%N)"
      elapsed_ns=$((end_ns - start_ns))
      elapsed="$(awk -v ns="$elapsed_ns" 'BEGIN { printf "%.9f", ns / 1000000000 }')"
      printf '%s\t%s\t%s\t%s\n' "$run" "$elapsed" "$elapsed_ns" "$run_status" >>"${gcc_time_prefix}.times.tsv"
      if [[ "$run_status" == "124" ]]; then
        status="$( [[ "$status" == "PASS" ]] && echo "GCC_TIMEOUT" || echo "$status+GCC_TIMEOUT")"
        gcc_sec="TIMEOUT"
        cp "$out_file" "${gcc_stdout_prefix}.best"
        break
      fi
      if [[ "$run" -eq "$RUNS" ]]; then
        cp "$out_file" "${gcc_stdout_prefix}.best"
      fi
    done

    if [[ "$gcc_sec" != "TIMEOUT" ]]; then
      gcc_sec="$(sort -k2,2n "${gcc_time_prefix}.times.tsv" | awk -v n="$RUNS" '{
        a[NR]=$2
      } END {
        if (n % 2 == 1) print a[int((n+1)/2)]
        else print (a[n/2] + a[n/2+1]) / 2
      }')"
      gcc_spread="0"
    fi
  fi

  # STEP 4: run target compiler binary and measure time
  if [[ "$status" == "PASS" || "$status" == *"COMPILE"* || "$status" == *"LINK"* ]]; then
    my_stdout_prefix="$my_dir/stdout"
    my_stderr_prefix="$my_dir/stderr"
    my_time_prefix="$my_dir/time"

    if [[ -f "$my_elf" ]]; then
      : >"${my_time_prefix}.times.tsv"
      for run in $(seq 1 "$RUNS"); do
        start_ns="$(date +%s%N)"
        out_file="${my_stdout_prefix}.run${run}"
        err_file="${my_stderr_prefix}.run${run}"
        set +e
        if [[ -f "$input_file" ]]; then
          timeout "$TIMEOUT_SEC" "$ROOT/scripts/riscv-run.sh" "$my_elf" <"$input_file" >"$out_file" 2>"$err_file"
        else
          timeout "$TIMEOUT_SEC" "$ROOT/scripts/riscv-run.sh" "$my_elf" >"$out_file" 2>"$err_file"
        fi
        run_status=$?
        set -e
        end_ns="$(date +%s%N)"
        elapsed_ns=$((end_ns - start_ns))
        elapsed="$(awk -v ns="$elapsed_ns" 'BEGIN { printf "%.9f", ns / 1000000000 }')"
        printf '%s\t%s\t%s\t%s\n' "$run" "$elapsed" "$elapsed_ns" "$run_status" >>"${my_time_prefix}.times.tsv"
        if [[ "$run_status" == "124" ]]; then
          status="$( [[ "$status" == "PASS" ]] && echo "${COMPILER_NAME^^}_TIMEOUT" || echo "$status+${COMPILER_NAME^^}_TIMEOUT")"
          my_sec="TIMEOUT"
          cp "$out_file" "${my_stdout_prefix}.best"
          break
        fi
        if [[ "$run" -eq "$RUNS" ]]; then
          cp "$out_file" "${my_stdout_prefix}.best"
        fi
      done

      if [[ "$my_sec" != "TIMEOUT" ]]; then
        my_sec="$(sort -k2,2n "${my_time_prefix}.times.tsv" | awk -v n="$RUNS" '{
          a[NR]=$2
        } END {
          if (n % 2 == 1) print a[int((n+1)/2)]
          else print (a[n/2] + a[n/2+1]) / 2
        }')"
        my_spread="0"
      fi
    fi

    # STEP 5: compare outputs (use GCC as oracle)
    if [[ "$status" == "PASS" || "$status" == "${COMPILER_NAME^^}_TIMEOUT" ]]; then
      if [[ -f "${gcc_stdout_prefix}.best" && -f "${my_stdout_prefix}.best" ]]; then
        diff -u "${gcc_stdout_prefix}.best" "${my_stdout_prefix}.best" >"$diff_file" 2>/dev/null || true
        if [[ -s "$diff_file" ]]; then
          status="${status}+OUTPUT_MISMATCH"
        fi
      fi
    fi
  fi

  # compute score
  if [[ "$status" == "PASS" && "$gcc_sec" != "NA" && "$gcc_sec" != "TIMEOUT" && "$my_sec" != "NA" && "$my_sec" != "TIMEOUT" ]]; then
    score="$(awk -v g="$gcc_sec" -v m="$my_sec" 'BEGIN { if (m > 0) printf "%.2f", (g / m) * 100; else print "NA" }')"
    TOTAL_SCORE="$(awk -v t="$TOTAL_SCORE" -v s="$score" 'BEGIN { printf "%.9f", t + s }')"
    SCORED_COUNT=$((SCORED_COUNT + 1))
    PASS_COUNT=$((PASS_COUNT + 1))
  elif [[ "$status" != "PASS" ]]; then
    FAIL_COUNT=$((FAIL_COUNT + 1))
  fi

  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$base" "$status" "$gcc_sec" "$my_sec" "$gcc_spread" "$my_spread" "$score" | tee -a "$SUMMARY"
done

AVG_SCORE="NA"
if [[ "$SCORED_COUNT" -gt 0 ]]; then
  AVG_SCORE="$(awk -v t="$TOTAL_SCORE" -v n="$SCORED_COUNT" 'BEGIN { printf "%.2f", t / n }')"
fi

printf 'AVERAGE\tSCORED_ONLY\tNA\tNA\tNA\tNA\t%s\n' "$AVG_SCORE" | tee -a "$SUMMARY"
printf 'SUMMARY\tpass=%s\tfail=%s\tscored=%s\tavg_score=%s\twork=%s\n' "$PASS_COUNT" "$FAIL_COUNT" "$SCORED_COUNT" "$AVG_SCORE" "$OUT_ROOT" | tee -a "$SUMMARY"

echo ""
echo "=== Done: $LABEL on $TEST_SET ==="
echo "Pass: $PASS_COUNT  Fail: $FAIL_COUNT  Scored: $SCORED_COUNT  Avg: $AVG_SCORE"
