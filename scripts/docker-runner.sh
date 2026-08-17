#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEST_CASES_ROOT="${STARLIGHT_TEST_CASES_ROOT:-$ROOT/Test_Cases}"
SYSY_CORPUS_MANIFEST="$ROOT/fuzz/corpora/sysy-contest-200-v1.json"
RISCV_ENV_LOADED=0

refuse_existing_output() {
  local output="$1"
  if [[ -e "$output" ]]; then
    echo "refusing to overwrite existing result directory: $output" >&2
    return 2
  fi
  mkdir -p "$output"
}

sha256_file() {
  sha256sum "$1" | awk '{print $1}'
}

seconds_from_ns() {
  local elapsed_ns="$1"
  awk -v ns="$elapsed_ns" 'BEGIN { printf "%.9f", ns / 1000000000 }'
}

validate_timeout_limit() {
  local value="$1"
  local label="$2"
  if [[ ! "$value" =~ ^[0-9]+([.][0-9]+)?[smhd]?$ ]]; then
    echo "$label must be a positive GNU timeout duration using s, m, h, or d: $value" >&2
    return 2
  fi
  local numeric="${value%[smhd]}"
  if ! awk -v value="$numeric" 'BEGIN { exit !(value > 0) }'; then
    echo "$label must be greater than zero: $value" >&2
    return 2
  fi
}

repo_relative_path() {
  local path="$1"
  if [[ "$path" == "$ROOT"/* ]]; then
    printf '%s\n' "${path#"$ROOT"/}"
  else
    printf '%s\n' "$path"
  fi
}

usage() {
  cat <<'USAGE'
usage: scripts/docker-runner.sh <all|check|correctness|functional|functional-nonfloat|neo-functional|bench|case> [args...]
USAGE
}

run_all_suite() {
  local summary="$1"
  local name="$2"
  local out_path="$3"
  shift 3
  local start_ns
  local end_ns
  local elapsed_ns
  local status

  printf 'RUN\t%s\t%s\tNA\tstarted\n' "$name" "$out_path" | tee -a "$summary"
  start_ns="$(date +%s%N)"
  set +e
  "$@"
  status=$?
  set -e
  end_ns="$(date +%s%N)"
  elapsed_ns=$((end_ns - start_ns))

  if [[ "$status" -eq 0 ]]; then
    printf 'PASS\t%s\t%s\t%s\tstatus=0\n' "$name" "$out_path" "$(seconds_from_ns "$elapsed_ns")" | tee -a "$summary"
  else
    printf 'FAIL\t%s\t%s\t%s\tstatus=%s\n' "$name" "$out_path" "$(seconds_from_ns "$elapsed_ns")" "$status" | tee -a "$summary"
  fi

  return "$status"
}

skip_all_suite() {
  local summary="$1"
  local name="$2"
  local reason="$3"

  printf 'SKIP\t%s\tNA\tNA\t%s\n' "$name" "$reason" | tee -a "$summary"
}

ensure_riscv_env() {
  if [[ "$RISCV_ENV_LOADED" -eq 0 ]]; then
    source "$ROOT/scripts/riscv-env.sh"
    RISCV_ENV_LOADED=1
  fi
}

ensure_runtime_lib() {
  ensure_riscv_env
  STARLIGHT_SYSY_RUNTIME="${STARLIGHT_SYSY_RUNTIME:-$("$ROOT/scripts/build-sysy-runtime.sh")}"
  if [[ ! -f "$STARLIGHT_SYSY_RUNTIME" ]]; then
    echo "missing generated SysY runtime archive: $STARLIGHT_SYSY_RUNTIME" >&2
    exit 127
  fi
  export STARLIGHT_SYSY_RUNTIME
}

ensure_compiler() {
  if [[ -z "${COMPILER_BIN:-}" ]]; then
    cargo build --release --locked --offline --quiet --manifest-path "$ROOT/Cargo.toml"
    COMPILER_BIN="$ROOT/target/release/compiler"
  fi
  export COMPILER_BIN
}

compiler_opt_args() {
  local default_opt="${1:-}"
  local opt="${STARLIGHT_OPT-$default_opt}"

  if [[ -n "${STARLIGHT_COMPILER_ARGS:-}" ]]; then
    printf '%s\n' "$STARLIGHT_COMPILER_ARGS" | sed '/^$/d'
  elif [[ -n "$opt" ]]; then
    printf '%s\n' "$opt"
  fi
}

compiler_opt_label() {
  local default_opt="${1:-}"
  local opt="${STARLIGHT_OPT-$default_opt}"
  local structured="${STARLIGHT_COMPILER_ARGS:-}"

  if [[ -n "$structured" ]]; then
    printf '%s\n' "$(printf '%s' "$structured" | tr '\n' ' ' | sed 's/[[:space:]]*$//')"
  elif [[ -n "$opt" ]]; then
    printf '%s\n' "$opt"
  else
    printf 'none\n'
  fi
}

normalize_sysy_output() {
  local stdout_file="$1"
  local status="$2"

  if [[ -s "$stdout_file" ]]; then
    local last_byte
    last_byte="$(tail -c 1 "$stdout_file" | od -An -tx1 | tr -d ' \n')"
    if [[ "$last_byte" != "0a" ]]; then
      printf '\n' >>"$stdout_file"
    fi
  fi
  printf '%s\n' "$status" >>"$stdout_file"
}

has_unexpected_runtime_stderr() {
  local stderr_file="$1"
  [[ -s "$stderr_file" ]] || return 1
  awk '
    /^Timer@[0-9]+-[0-9]+: [0-9]+H-[0-9]+M-[0-9]+S-[0-9]+us$/ { next }
    /^TOTAL: [0-9]+H-[0-9]+M-[0-9]+S-[0-9]+us$/ { next }
    { unexpected = 1 }
    END { exit unexpected ? 0 : 1 }
  ' "$stderr_file"
}

select_case_paths() {
  local cases_dir="$1"
  local filter="${2:-}"
  local -n out_ref="$3"

  out_ref=()
  if [[ -z "$filter" ]]; then
    out_ref=("$cases_dir"/*.sy)
    return
  fi

  filter="${filter//,/ }"
  local item
  for item in $filter; do
    local path
    if [[ "$item" == *.sy ]]; then
      if [[ "$item" == /* ]]; then
        path="$item"
      else
        path="$ROOT/$item"
      fi
    else
      path="$cases_dir/$item.sy"
    fi

    if [[ -f "$path" ]]; then
      out_ref+=("$path")
    else
      echo "selected case not found: $item (looked for $path)" >&2
      return 2
    fi
  done
}

case_in_list() {
  local case_path="$1"
  local list="$2"
  local base
  base="$(basename "$case_path" .sy)"
  list="${list//,/ }"

  local item
  for item in $list; do
    local item_base
    item_base="$(basename "$item" .sy)"
    if [[ "$base" == "$item_base" || "$case_path" == "$item" || "$case_path" == "$ROOT/$item" ]]; then
      return 0
    fi
  done
  return 1
}

default_bench_skip_cases() {
  local cases_dir="$1"
  local selected_cases="$2"
  local profile="${STARLIGHT_BENCH_PROFILE:-local}"

  if [[ "$profile" == "full" || -n "$selected_cases" ]]; then
    return
  fi

  case "$(basename "$cases_dir")" in
    RISCV-1)
      # These are not useful in the local Docker/QEMU loop:
      # 03_sort1 crashes in both GCC and StarLight locally after spending a long
      # time in StarLight; 03_sort2 has a 133 MiB input and commonly times out.
      printf '03_sort1 03_sort2\n'
      ;;
  esac
}

filter_bench_skips() {
  local cases_dir="$1"
  local selected_cases="$2"
  local -n cases_ref="$3"
  local -n skipped_ref="$4"
  local skip_cases="${BENCH_SKIP_CASES:-}"
  local default_skips

  default_skips="$(default_bench_skip_cases "$cases_dir" "$selected_cases")"
  skip_cases="${skip_cases}${skip_cases:+ }${default_skips}"
  skipped_ref=()
  if [[ -z "$skip_cases" ]]; then
    return
  fi

  local kept=()
  local case_path
  for case_path in "${cases_ref[@]}"; do
    if case_in_list "$case_path" "$skip_cases"; then
      skipped_ref+=("$case_path")
    else
      kept+=("$case_path")
    fi
  done
  cases_ref=("${kept[@]}")
}

sysy_seconds_from_stderr() {
  local stderr_file="$1"
  awk '
    /^TOTAL:/ {
      line = $0
      sub(/^TOTAL:[[:space:]]*/, "", line)
      if (line ~ /^[0-9]+H-[0-9]+M-[0-9]+S-[0-9]+us$/) {
        gsub(/H-|M-|S-|us/, " ", line)
        split(line, parts)
        h = parts[1]
        m = parts[2]
        s = parts[3]
        us = parts[4]
        found = 1
      }
    }
    END {
      if (!found) {
        exit 1
      }
      printf "%.9f\n", h * 3600 + m * 60 + s + us / 1000000
    }
  ' "$stderr_file"
}

is_float_related() {
  local case_path="$1"
  grep -Eq '(^|[^[:alnum:]_])float([^[:alnum:]_]|$)|getfloat|getfarray|putfloat|putfarray' "$case_path"
}

write_toolchain_report() {
  local out_root="$1"
  local default_opt="${2:-}"
  ensure_riscv_env
  local compiler_path="${COMPILER_BIN:-}"
  local runtime_archive="${STARLIGHT_SYSY_RUNTIME:-$("$ROOT/scripts/build-sysy-runtime.sh")}"
  local git_head="${STARLIGHT_GIT_HEAD:-$(git -C "$ROOT" rev-parse HEAD)}"
  local git_status="${STARLIGHT_GIT_STATUS_SHORT:-}"
  if [[ -z "${STARLIGHT_GIT_STATUS_SHORT+x}" ]]; then
    if [[ -n "$(git -C "$ROOT" status --short)" ]]; then
      git_status="dirty"
    else
      git_status="clean"
    fi
  fi
  {
    printf 'git_head=%s\n' "$git_head"
    printf 'git_status_short=%s\n' "$git_status"
    printf 'compiler_path=%s\n' "$compiler_path"
    printf 'compiler_sha256=%s\n' "$(sha256_file "$compiler_path")"
    printf 'rust_version=%s\n' "$(rustc --version)"
    printf 'riscv_gcc_path=%s\n' "$RISCV_GCC"
    printf 'riscv_gcc_version=%s\n' "$("$RISCV_GCC" --version | sed -n '1p')"
    printf 'riscv_gcc_sha256=%s\n' "$(sha256_file "$RISCV_GCC")"
    printf 'qemu_path=%s\n' "$QEMU_RISCV64"
    printf 'qemu_cpu=%s\n' "${QEMU_RISCV64_CPU:-}"
    printf 'qemu_args=%s\n' "$(printf '%s' "${QEMU_RISCV64_ARGS:-}" | tr '\n' ' ' | sed 's/[[:space:]]*$//')"
    printf 'qemu_version=%s\n' "$("$QEMU_RISCV64" --version | sed -n '1p')"
    printf 'qemu_sha256=%s\n' "$(sha256_file "$QEMU_RISCV64")"
    printf 'runtime_archive_path=%s\n' "$runtime_archive"
    printf 'runtime_archive_sha256=%s\n' "$(sha256_file "$runtime_archive")"
    printf 'docker_image_id=%s\n' "${STARLIGHT_DOCKER_IMAGE_ID:-host}"
    printf 'starlight_opt=%s\n' "$(compiler_opt_label "$default_opt")"
    printf 'starlight_compiler_args=%s\n' "$(printf '%s' "${STARLIGHT_COMPILER_ARGS:-}" | tr '\n' ' ' | sed 's/[[:space:]]*$//')"
    printf 'compile_timeout=%s\n' "${COMPILE_TIMEOUT:-300s}"
    printf 'runtime_timeout=%s\n' "${TIMEOUT:-60s}"
    printf 'march=%s\n' "$RISCV_MARCH"
    printf 'mabi=%s\n' "$RISCV_MABI"
  } >"$out_root/toolchain.txt"
}

finish_toolchain_report() {
  local out_root="$1"
  local digest
  # The protocol digest intentionally excludes candidate identity and selected
  # population. It binds the runner/toolchain settings that must be identical
  # when two immutable result directories are compared.
  digest="$(
    awk -F= '
      $1 !~ /^(git_head|git_status_short|compiler_path|compiler_sha256|cases_dir|bench_case_filter|bench_skip_cases|functional_)/ {
        print
      }
    ' "$out_root/toolchain.txt" | LC_ALL=C sort | sha256sum | awk '{print $1}'
  )"
  printf 'toolchain_protocol_sha256=%s\n' "$digest" >>"$out_root/toolchain.txt"
}

run_checks() {
  cargo fmt --all --check
  cargo clippy --workspace --all-targets --all-features --locked --offline -- -D warnings
  cargo test --workspace --all-features --locked --offline
}

run_case() {
  local case_path="$1"
  local workdir="$2"
  local input_file="${3:-}"
  local base
  local hir
  local mir
  local asm
  local elf
  local stdout_file
  local stderr_file
  local timeout_limit="${TIMEOUT:-60s}"
  local compile_timeout="${COMPILE_TIMEOUT:-300s}"
  local opt_args=()

  validate_timeout_limit "$compile_timeout" COMPILE_TIMEOUT || return $?
  validate_timeout_limit "$timeout_limit" TIMEOUT || return $?
  ensure_compiler
  ensure_riscv_env
  ensure_runtime_lib

  mkdir -p "$workdir"
  base="$(basename "$case_path" .sy)"
  hir="$workdir/$base.hir"
  mir="$workdir/$base.mir"
  asm="$workdir/$base.s"
  elf="$workdir/$base.elf"
  stdout_file="$workdir/$base.stdout"
  stderr_file="$workdir/$base.stderr"

  while IFS= read -r opt; do
    opt_args+=("$opt")
  done < <(compiler_opt_args)

  timeout --kill-after=5s "$compile_timeout" \
    "$COMPILER_BIN" "$case_path" "${opt_args[@]}" --emit-hir -o "$hir" || return $?
  timeout --kill-after=5s "$compile_timeout" \
    "$COMPILER_BIN" "$case_path" "${opt_args[@]}" --emit-mir -o "$mir" || return $?
  timeout --kill-after=5s "$compile_timeout" \
    "$COMPILER_BIN" "$case_path" "${opt_args[@]}" -S -o "$asm" || return $?

  timeout --kill-after=5s "$compile_timeout" \
    "$ROOT/scripts/riscv-link.sh" "$asm" "$elf" || return $?

  set +e
  if [[ -n "$input_file" && -f "$input_file" ]]; then
    LC_ALL=C timeout --verbose --kill-after=5s "$timeout_limit" \
      "$ROOT/scripts/riscv-run.sh" "$elf" <"$input_file" >"$stdout_file" 2>"$stderr_file"
  else
    LC_ALL=C timeout --verbose --kill-after=5s "$timeout_limit" \
      "$ROOT/scripts/riscv-run.sh" "$elf" >"$stdout_file" 2>"$stderr_file"
  fi
  local status=$?
  set -e

  normalize_sysy_output "$stdout_file" "$status"
  cat "$stdout_file"
  if grep -Eq '^timeout: (sending signal|failed to run command)' "$stderr_file" || \
    is_runtime_signal_status "$status" "$stderr_file"; then
    cat "$stderr_file" >&2
    return "$status"
  fi
  if has_unexpected_runtime_stderr "$stderr_file"; then
    echo "unexpected RISC-V runtime diagnostic:" >&2
    cat "$stderr_file" >&2
    if [[ "$status" -eq 0 ]]; then
      return 1
    fi
    return "$status"
  fi
  return 0
}

run_functional() {
  local cases_dir="${1:-$TEST_CASES_ROOT/functional}"
  local out_root="${2:-$ROOT/temp_result/docker-functional-all}"
  local summary="$out_root/summary.tsv"
  local skip_float="${STARLIGHT_SKIP_FLOAT:-0}"
  local sources_dir="$cases_dir"
  local layout="flat"
  local case_paths=()
  local passed=0
  local failed=0
  local skipped=0

  if [[ -d "$cases_dir/sources" && -d "$cases_dir/outputs" ]]; then
    layout="neo"
    sources_dir="$cases_dir/sources"
  fi

  refuse_existing_output "$out_root" || return $?
  ensure_compiler
  write_toolchain_report "$out_root"
  : >"$summary"

  select_case_paths "$sources_dir" "${FUNCTIONAL_CASES:-${CASES:-}}" case_paths
  if [[ "${#case_paths[@]}" -eq 0 ]]; then
    echo "no SysY cases found in $sources_dir" >&2
    exit 2
  fi

  local population_file="$out_root/.functional-population"
  local population_csv=""
  local case_path
  for case_path in "${case_paths[@]}"; do
    basename "$case_path" .sy
  done | sort >"$population_file"
  population_csv="$(paste -sd, "$population_file")"
  {
    printf 'functional_cases_dir=%s\n' "$(repo_relative_path "$cases_dir")"
    printf 'functional_case_filter=%s\n' "${FUNCTIONAL_CASES:-${CASES:-}}"
    printf 'functional_population=%s\n' "$population_csv"
    printf 'functional_population_count=%s\n' "${#case_paths[@]}"
    printf 'functional_population_sha256=%s\n' "$(sha256_file "$population_file")"
  } >>"$out_root/toolchain.txt"
  finish_toolchain_report "$out_root"
  rm "$population_file"

  for case_path in "${case_paths[@]}"; do
    local base
    local case_dir
    local expected
    local input_file

    base="$(basename "$case_path" .sy)"
    case_dir="$out_root/$base"
    mkdir -p "$case_dir"

    if [[ "$layout" == "neo" ]]; then
      expected="$cases_dir/outputs/$base.out"
      input_file="$cases_dir/inputs/$base.in"
    else
      expected="${case_path%.sy}.out"
      input_file="${case_path%.sy}.in"
    fi

    if [[ "$skip_float" != "0" ]] && is_float_related "$case_path"; then
      printf 'SKIP\t%s\tfloat-related\n' "$base" | tee -a "$summary"
      skipped=$((skipped + 1))
      continue
    fi

    if [[ ! -f "$expected" ]]; then
      printf 'SKIP\t%s\texpected-missing\n' "$base" | tee -a "$summary"
      skipped=$((skipped + 1))
      continue
    fi

    cp "$expected" "$case_dir/expected.out"

    if run_case "$case_path" "$case_dir" "$input_file" >"$case_dir/actual.out" 2>"$case_dir/run.err"; then
      if diff -u "$case_dir/expected.out" "$case_dir/actual.out" >"$case_dir/diff.txt"; then
        printf 'PASS\t%s\n' "$base" | tee -a "$summary"
        passed=$((passed + 1))
      else
        printf 'FAIL\t%s\toutput-mismatch\t%s\n' "$base" "$case_dir/diff.txt" | tee -a "$summary"
        failed=$((failed + 1))
      fi
    else
      printf 'FAIL\t%s\tcompile-link-run-error\t%s\n' "$base" "$case_dir/run.err" | tee -a "$summary"
      failed=$((failed + 1))
    fi
  done

  printf 'SUMMARY\tpassed=%s\tfailed=%s\tskipped=%s\twork=%s\n' "$passed" "$failed" "$skipped" "$out_root" | tee -a "$summary"
  if [[ "$failed" -gt 0 || ( "${STARLIGHT_REQUIRE_NO_SKIP:-0}" != "0" && "$skipped" -gt 0 ) ]]; then
    return 1
  fi
}

run_official_correctness_suite() {
  local suite="$1"
  local opt="$2"
  local out_root="$3"

  STARLIGHT_OPT="$opt" \
    STARLIGHT_COMPILER_ARGS= \
    STARLIGHT_SKIP_FLOAT=0 \
    STARLIGHT_REQUIRE_NO_SKIP=1 \
    FUNCTIONAL_CASES= \
    CASES= \
    TIMEOUT="${TIMEOUT:-120s}" \
    COMPILE_TIMEOUT="${COMPILE_TIMEOUT:-300s}" \
    run_functional "$TEST_CASES_ROOT/$suite" "$out_root"
}

run_correctness() {
  local out_root="${1:-$ROOT/temp_result/docker-correctness-200}"
  local summary="$out_root/summary.tsv"
  local failed=0

  refuse_existing_output "$out_root" || return $?
  python3 "$ROOT/scripts/verify-sysy-corpus.py" \
    --root "$TEST_CASES_ROOT" \
    --manifest "$SYSY_CORPUS_MANIFEST" \
    --profile official-200 \
    >"$out_root/corpus.json"
  printf 'event\tname\tpath\tseconds\tstatus_or_reason\n' >"$summary"

  local opt
  local opt_label
  local suite
  for opt in "" "-O1"; do
    if [[ -n "$opt" ]]; then
      opt_label="o1"
    else
      opt_label="o0"
    fi
    for suite in functional h_functional performance; do
      local suite_out="$out_root/$opt_label/$suite"
      run_all_suite "$summary" "$opt_label-$suite" "$suite_out" \
        run_official_correctness_suite "$suite" "$opt" "$suite_out" || failed=$((failed + 1))
    done
  done

  if [[ "$failed" -gt 0 ]]; then
    printf 'SUMMARY\tfailed=%s\twork=%s\n' "$failed" "$out_root" | tee -a "$summary"
    return 1
  fi
  printf 'SUMMARY\tfailed=0\twork=%s\n' "$out_root" | tee -a "$summary"
}

run_neo_functional() {
  local neo_root="${NEO_ROOT:-/neo-compiler}"
  local cases_dir="${1:-$neo_root/src/test/resources/functional}"
  local out_root="${2:-$ROOT/temp_result/docker-neo-functional}"

  if [[ ! -d "$cases_dir/sources" || ! -d "$cases_dir/outputs" ]]; then
    echo "missing neo functional resources: $cases_dir" >&2
    echo "set NEO_HOST_ROOT on the host or NEO_ROOT inside the container" >&2
    exit 2
  fi

  run_functional "$cases_dir" "$out_root"
}

bench_default_runs() {
  if [[ "${STARLIGHT_BENCH_PROFILE:-local}" == "full" ]]; then
    printf '5\n'
  else
    printf '3\n'
  fi
}

bench_default_iterations() {
  if [[ "${STARLIGHT_BENCH_PROFILE:-local}" == "full" ]]; then
    printf '3\n'
  else
    printf '1\n'
  fi
}

bench_default_warmup_runs() {
  if [[ "${STARLIGHT_BENCH_PROFILE:-local}" == "full" ]]; then
    printf '1\n'
  else
    printf '0\n'
  fi
}

run_timed() {
  local elf="$1"
  local input_file="$2"
  local stdout_prefix="$3"
  local stderr_prefix="$4"
  local time_prefix="$5"
  local runs="${RUNS:-$(bench_default_runs)}"
  local iterations="${BENCH_ITERATIONS:-$(bench_default_iterations)}"
  local warmup_runs="${BENCH_WARMUP_RUNS:-$(bench_default_warmup_runs)}"
  local timeout_limit="${TIMEOUT:-60s}"
  local time_mode="${BENCH_TIME_MODE:-median}"
  local time_source="${BENCH_TIME_SOURCE:-wall}"
  local times_file="${time_prefix}.times.tsv"
  local sorted_file="${time_prefix}.times.sorted.tsv"
  local warmup

  for warmup in $(seq 1 "$warmup_runs"); do
    local warmup_status
    set +e
    if [[ -n "$input_file" && -f "$input_file" ]]; then
      timeout "$timeout_limit" "$ROOT/scripts/riscv-run.sh" "$elf" <"$input_file" >"${stdout_prefix}.warmup${warmup}" 2>"${stderr_prefix}.warmup${warmup}"
    else
      timeout "$timeout_limit" "$ROOT/scripts/riscv-run.sh" "$elf" >"${stdout_prefix}.warmup${warmup}" 2>"${stderr_prefix}.warmup${warmup}"
    fi
    warmup_status=$?
    set -e
    if [[ "$warmup_status" == "124" ]]; then
      normalize_sysy_output "${stdout_prefix}.warmup${warmup}" "$warmup_status"
      cp "${stdout_prefix}.warmup${warmup}" "${stdout_prefix}.best"
      cp "${stderr_prefix}.warmup${warmup}" "${stderr_prefix}.best"
      printf 'NA\n' >"${time_prefix}.best"
      printf '%s\n' "$warmup_status" >"${time_prefix}.status.best"
      printf 'NA\n' >"${time_prefix}.spread_pct"
      {
        printf 'runs=%s\n' "$runs"
        printf 'iterations=%s\n' "$iterations"
        printf 'warmup_runs=%s\n' "$warmup_runs"
        printf 'time_mode=%s\n' "$time_mode"
        printf 'selected_run=warmup%s\n' "$warmup"
        printf 'selected_sec=NA\n'
        printf 'min_sec=NA\n'
        printf 'median_sec=NA\n'
        printf 'max_sec=NA\n'
        printf 'spread_pct=NA\n'
        printf 'timeout_during=warmup\n'
      } >"${time_prefix}.stats"
      cat "${time_prefix}.best"
      return 0
    fi
  done

  : >"$times_file"
  for run in $(seq 1 "$runs"); do
    local stdout_file="${stdout_prefix}.run${run}"
    local stderr_file="${stderr_prefix}.run${run}"
    local time_file="${time_prefix}.run${run}"
    local elapsed_file="${time_prefix}.elapsed.run${run}"
    local status_file="${time_prefix}.status.run${run}"
    local start_ns
    local end_ns
    local elapsed_ns
    local elapsed
    local iteration
    local attempted_iterations=0
    local last_status=0
    local batch_status=0
    local statuses=""
    local sysy_total_sec="0"
    local sysy_count=0

    start_ns="$(date +%s%N)"
    for iteration in $(seq 1 "$iterations"); do
      attempted_iterations="$iteration"
      local iter_stdout="${stdout_file}.iter${iteration}"
      local iter_stderr="${stderr_file}.iter${iteration}"
      local iter_sysy_sec=""
      set +e
      if [[ -n "$input_file" && -f "$input_file" ]]; then
        timeout "$timeout_limit" "$ROOT/scripts/riscv-run.sh" "$elf" <"$input_file" >"$iter_stdout" 2>"$iter_stderr"
      else
        timeout "$timeout_limit" "$ROOT/scripts/riscv-run.sh" "$elf" >"$iter_stdout" 2>"$iter_stderr"
      fi
      last_status=$?
      set -e
      if [[ "$last_status" != "124" ]]; then
        if iter_sysy_sec="$(sysy_seconds_from_stderr "$iter_stderr")"; then
          sysy_total_sec="$(awk -v total="$sysy_total_sec" -v iter="$iter_sysy_sec" 'BEGIN { printf "%.9f", total + iter }')"
          sysy_count=$((sysy_count + 1))
        fi
      fi
      cp "$iter_stdout" "$stdout_file"
      cp "$iter_stderr" "$stderr_file"
      statuses="${statuses}${statuses:+,}${last_status}"
      if [[ "$last_status" == "124" ]]; then
        batch_status=124
        break
      fi
    done
    end_ns="$(date +%s%N)"
    elapsed_ns=$((end_ns - start_ns))

    if [[ "$batch_status" != "124" ]]; then
      batch_status="$last_status"
    fi
    if [[ "$attempted_iterations" -eq 0 ]]; then
      attempted_iterations=1
    fi

    printf 'start_ns=%s\nend_ns=%s\nelapsed_ns=%s\niterations=%s\nplanned_iterations=%s\nper_run_ns=%.0f\ntime_source=%s\nsysy_count=%s\nsysy_total_sec=%s\nstatus=%s\nstatuses=%s\n' \
      "$start_ns" \
      "$end_ns" \
      "$elapsed_ns" \
      "$attempted_iterations" \
      "$iterations" \
      "$(awk -v ns="$elapsed_ns" -v it="$attempted_iterations" 'BEGIN { print ns / it }')" \
      "$time_source" \
      "$sysy_count" \
      "$sysy_total_sec" \
      "$batch_status" \
      "$statuses" >"$time_file"
    printf '%s\n' "$batch_status" >"$status_file"
    normalize_sysy_output "$stdout_file" "$last_status"
    elapsed="$(awk -v ns="$elapsed_ns" -v it="$attempted_iterations" 'BEGIN { printf "%.9f", ns / it / 1000000000 }')"
    if [[ "$batch_status" != "124" ]]; then
      if [[ "$time_source" == "sysy" ]]; then
        if [[ "$sysy_count" -ne "$attempted_iterations" ]]; then
          printf 'missing SysY TOTAL timer in %s\n' "$stderr_file" >&2
          return 2
        fi
        elapsed="$(awk -v total="$sysy_total_sec" -v count="$sysy_count" 'BEGIN { printf "%.9f", total / count }')"
      elif [[ "$time_source" == "auto" && "$sysy_count" -eq "$attempted_iterations" ]]; then
        elapsed="$(awk -v total="$sysy_total_sec" -v count="$sysy_count" 'BEGIN { printf "%.9f", total / count }')"
      fi
    fi
    printf '%s\n' "$elapsed" >"$elapsed_file"
    printf '%s\t%s\t%s\t%s\n' "$run" "$elapsed" "$elapsed_ns" "$batch_status" >>"$times_file"
    if [[ "$batch_status" == "124" ]]; then
      cp "$stdout_file" "${stdout_prefix}.best"
      cp "$stderr_file" "${stderr_prefix}.best"
      cp "$time_file" "${time_prefix}.raw.best"
      cp "$elapsed_file" "${time_prefix}.best"
      cp "$status_file" "${time_prefix}.status.best"
      printf '0\n' >"${time_prefix}.spread_pct"
      {
        printf 'runs=%s\n' "$runs"
        printf 'iterations=%s\n' "$iterations"
        printf 'warmup_runs=%s\n' "$warmup_runs"
        printf 'time_mode=%s\n' "$time_mode"
        printf 'selected_run=%s\n' "$run"
        printf 'selected_sec=%s\n' "$elapsed"
        printf 'min_sec=%s\n' "$elapsed"
        printf 'median_sec=%s\n' "$elapsed"
        printf 'max_sec=%s\n' "$elapsed"
        printf 'spread_pct=0\n'
        printf 'timeout_during=run\n'
      } >"${time_prefix}.stats"
      cat "${time_prefix}.best"
      return 0
    fi
  done

  sort -k2,2n "$times_file" >"$sorted_file"
  local metrics
  local min_sec
  local median_sec
  local max_sec
  local spread_pct
  local median_run
  local selected_run
  local selected_time
  metrics="$(awk '
    {
      n += 1;
      run[n] = $1;
      sec[n] = $2;
    }
    END {
      if (n == 0) {
        exit 1;
      }
      min = sec[1];
      max = sec[n];
      if (n % 2 == 1) {
        mid = int((n + 1) / 2);
        median = sec[mid];
        median_run = run[mid];
      } else {
        mid = int(n / 2);
        median = (sec[mid] + sec[mid + 1]) / 2;
        median_run = run[mid];
      }
      spread = median > 0 ? ((max - min) / median) * 100 : 0;
      printf "%.9f %.9f %.9f %.6f %s", min, median, max, spread, median_run;
    }
  ' "$sorted_file")"
  read -r min_sec median_sec max_sec spread_pct median_run <<<"$metrics"
  if [[ "$time_mode" == "best" ]]; then
    selected_run="$(awk 'NR == 1 { print $1 }' "$sorted_file")"
    selected_time="$min_sec"
  else
    selected_run="$median_run"
    selected_time="$median_sec"
  fi

  cp "${stdout_prefix}.run${selected_run}" "${stdout_prefix}.best"
  cp "${stderr_prefix}.run${selected_run}" "${stderr_prefix}.best"
  cp "${time_prefix}.run${selected_run}" "${time_prefix}.raw.best"
  printf '%s\n' "$selected_time" >"${time_prefix}.best"
  cp "${time_prefix}.status.run${selected_run}" "${time_prefix}.status.best"
  {
    printf 'runs=%s\n' "$runs"
    printf 'iterations=%s\n' "$iterations"
    printf 'warmup_runs=%s\n' "$warmup_runs"
    printf 'time_mode=%s\n' "$time_mode"
    printf 'selected_run=%s\n' "$selected_run"
    printf 'selected_sec=%s\n' "$selected_time"
    printf 'min_sec=%s\n' "$min_sec"
    printf 'median_sec=%s\n' "$median_sec"
    printf 'max_sec=%s\n' "$max_sec"
    printf 'spread_pct=%s\n' "$spread_pct"
  } >"${time_prefix}.stats"
  printf '%s\n' "$spread_pct" >"${time_prefix}.spread_pct"
  cat "${time_prefix}.best"
}

append_status() {
  local current="$1"
  local next="$2"

  if [[ "$current" == "PASS" ]]; then
    printf '%s\n' "$next"
  elif [[ "$current" == *"$next"* ]]; then
    printf '%s\n' "$current"
  else
    printf '%s+%s\n' "$current" "$next"
  fi
}

is_runtime_signal_status() {
  local status="$1"
  local stderr_file="$2"

  [[ "$status" =~ ^[0-9]+$ ]] || return 1
  [[ "$status" -ge 128 ]] || return 1
  [[ -f "$stderr_file" ]] || return 1
  grep -Eq 'dumped core|core dumped|Segmentation fault|Illegal instruction|Bus error|Floating point exception' "$stderr_file"
}

gcc_opt_suffix() {
  local opt="$1"
  opt="${opt#-}"
  opt="${opt//[^A-Za-z0-9_.+-]/_}"
  printf '%s\n' "$opt"
}

collect_gcc_opts() {
  if [[ -n "${GCC_OPTS:-}" ]]; then
    tr ', ' '\n\n' <<<"$GCC_OPTS" | sed '/^$/d'
  elif [[ -n "${GCC_OPT+x}" ]]; then
    printf '%s\n' "$GCC_OPT"
  else
    printf '%s\n' "-O2" "-O3"
  fi
}

run_bench() {
  local cases_dir="${1:-$TEST_CASES_ROOT/h_functional}"
  local out_root="${2:-$ROOT/temp_result/docker-bench-vs-gcc}"
  local gcc_opts=()

  while IFS= read -r opt; do
    gcc_opts+=("$opt")
  done < <(collect_gcc_opts)

  if [[ "${#gcc_opts[@]}" -eq 0 ]]; then
    echo "no GCC opts selected" >&2
    exit 2
  fi

  if [[ "${#gcc_opts[@]}" -eq 1 ]]; then
    run_bench_once "$cases_dir" "$out_root" "${gcc_opts[0]}"
    return $?
  fi

  refuse_existing_output "$out_root" || return $?
  printf 'baseline\tcase\tstatus\tgcc_sec\tstarlight_sec\tgcc_spread_pct\tstarlight_spread_pct\tscore\tgcc_asm\tstarlight_asm\tdiff\n' >"$out_root/summary.tsv"

  local failed=0
  for gcc_opt in "${gcc_opts[@]}"; do
    local suffix
    local sub_out
    suffix="$(gcc_opt_suffix "$gcc_opt")"
    sub_out="$out_root/gcc-$suffix"
    if ! run_bench_once "$cases_dir" "$sub_out" "$gcc_opt"; then
      failed=1
    fi
    awk -v baseline="$gcc_opt" 'BEGIN { FS = OFS = "\t" } NR > 1 { print baseline, $0 }' \
      "$sub_out/summary.tsv" >>"$out_root/summary.tsv"
  done

  if [[ "$failed" -ne 0 ]]; then
    return 1
  fi
}

run_compiler_timed() {
  local report="$1"
  local case_name="$2"
  shift 2
  local start_ns
  local end_ns
  local elapsed_ns
  local status

  start_ns="$(date +%s%N)"
  set +e
  "$@"
  status=$?
  set -e
  end_ns="$(date +%s%N)"
  elapsed_ns=$((end_ns - start_ns))
  if [[ "$elapsed_ns" -le 0 ]]; then
    elapsed_ns=1
  fi
  if [[ "$status" -eq 0 ]]; then
    printf '%s\tPASS\t%s\t%.9f\n' \
      "$case_name" "$elapsed_ns" "$(seconds_from_ns "$elapsed_ns")" \
      >>"$report"
  else
    printf '%s\tFAIL\t%s\t%.9f\n' \
      "$case_name" "$elapsed_ns" "$(seconds_from_ns "$elapsed_ns")" \
      >>"$report"
  fi
  return "$status"
}

run_bench_once() {
  local cases_dir="${1:-$TEST_CASES_ROOT/h_functional}"
  local out_root="${2:-$ROOT/temp_result/docker-bench-vs-gcc}"
  local gcc_opt="${3:-${GCC_OPT:--O2}}"
  local summary="$out_root/summary.tsv"
  local total_score=0
  local contest_total_score=0
  local scored_count=0
  local pass_count=0
  local fail_count=0
  local skip_count=0
  local opt_args=()
  local precision="${SCORE_PRECISION:-9}"
  local case_paths=()
  local skipped_case_paths=()
  local selected_cases="${BENCH_CASES:-${CASES:-}}"
  local case_count=0
  local case_max_score="NA"
  local compile_report="$out_root/compile-times.tsv"

  refuse_existing_output "$out_root" || return $?
  ensure_compiler
  cp "$COMPILER_BIN" "$out_root/compiler.bin"
  chmod 0755 "$out_root/compiler.bin"
  COMPILER_BIN="$out_root/compiler.bin"
  export COMPILER_BIN
  ensure_riscv_env
  ensure_runtime_lib
  write_toolchain_report "$out_root" "-O1"
  {
    printf 'cases_dir=%s\n' "$cases_dir"
    printf 'runs=%s\n' "${RUNS:-$(bench_default_runs)}"
    printf 'bench_iterations=%s\n' "${BENCH_ITERATIONS:-$(bench_default_iterations)}"
    printf 'bench_warmup_runs=%s\n' "${BENCH_WARMUP_RUNS:-$(bench_default_warmup_runs)}"
    printf 'bench_time_mode=%s\n' "${BENCH_TIME_MODE:-median}"
    printf 'bench_time_source=%s\n' "${BENCH_TIME_SOURCE:-wall}"
    printf 'bench_output_oracle=%s\n' "${BENCH_OUTPUT_ORACLE:-auto}"
    printf 'bench_profile=%s\n' "${STARLIGHT_BENCH_PROFILE:-local}"
    printf 'bench_case_filter=%s\n' "$selected_cases"
    printf 'bench_skip_cases=%s\n' "${BENCH_SKIP_CASES:-}"
    printf 'timeout=%s\n' "${TIMEOUT:-60s}"
    printf 'gcc_opt=%s\n' "$gcc_opt"
    printf 'score_precision=%s\n' "$precision"
  } >>"$out_root/toolchain.txt"

  while IFS= read -r opt; do
    opt_args+=("$opt")
  done < <(compiler_opt_args "-O1")

  printf 'case\tstatus\tgcc_sec\tstarlight_sec\tgcc_spread_pct\tstarlight_spread_pct\tscore\tgcc_asm\tstarlight_asm\tdiff\n' >"$summary"
  printf 'case\tstatus\telapsed_ns\telapsed_sec\n' >"$compile_report"

  select_case_paths "$cases_dir" "$selected_cases" case_paths
  if [[ "${#case_paths[@]}" -eq 0 ]]; then
    echo "no SysY cases found in $cases_dir" >&2
    exit 2
  fi
  filter_bench_skips "$cases_dir" "$selected_cases" case_paths skipped_case_paths
  case_count="${#case_paths[@]}"
  if [[ "$case_count" -gt 0 ]]; then
    case_max_score="$(awk -v n="$case_count" -v p="$precision" 'BEGIN { printf "%.*f", p, 100 / n }')"
  fi
  {
    printf 'legacy_score_formula=(gcc_sec/starlight_sec)*100\n'
    printf 'contest_score_case_count=%s\n' "$case_count"
    printf 'contest_score_case_max=%s\n' "$case_max_score"
    printf 'contest_score_formula=min(gcc_sec,starlight_sec)/starlight_sec*(100/contest_score_case_count)\n'
  } >>"$out_root/toolchain.txt"
  finish_toolchain_report "$out_root"

  for case_path in "${skipped_case_paths[@]}"; do
    local base
    base="$(basename "$case_path" .sy)"
    skip_count=$((skip_count + 1))
    printf '%s\tSKIP\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tlocal-bench-skip\tNA\n' "$base" | tee -a "$summary"
  done

  for case_path in "${case_paths[@]}"; do
    local base
    local case_dir
    local gcc_dir
    local starlight_dir
    local expected
    local input_file
    local gcc_src
    local gcc_asm
    local gcc_elf
    local starlight_asm
    local starlight_elf
    local diff_file
    local output_oracle="${BENCH_OUTPUT_ORACLE:-auto}"
    local status="PASS"
    local score="NA"
    local contest_score="NA"
    local contest_score_raw="NA"
    local gcc_sec="NA"
    local starlight_sec="NA"
    local gcc_spread_pct="NA"
    local starlight_spread_pct="NA"

    base="$(basename "$case_path" .sy)"
    case_dir="$out_root/$base"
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
      "$gcc_opt" \
      -S "$gcc_src" \
      -o "$gcc_asm" >"$gcc_dir/compile.stdout" 2>"$gcc_dir/compile.stderr"; then
      status="GCC_COMPILE_FAIL"
    elif ! "$ROOT/scripts/riscv-link.sh" "$gcc_asm" "$gcc_elf" >"$gcc_dir/link.stdout" 2>"$gcc_dir/link.stderr"; then
      status="GCC_LINK_FAIL"
    elif ! run_compiler_timed "$compile_report" "$base" \
      "$COMPILER_BIN" "$case_path" "${opt_args[@]}" -S -o "$starlight_asm" \
      >"$starlight_dir/compile.stdout" 2>"$starlight_dir/compile.stderr"; then
      status="STARLIGHT_COMPILE_FAIL"
    elif ! "$ROOT/scripts/riscv-link.sh" "$starlight_asm" "$starlight_elf" >"$starlight_dir/link.stdout" 2>"$starlight_dir/link.stderr"; then
      status="STARLIGHT_LINK_FAIL"
    else
      gcc_sec="$(run_timed "$gcc_elf" "$input_file" "$gcc_dir/stdout" "$gcc_dir/stderr" "$gcc_dir/time")"
      starlight_sec="$(run_timed "$starlight_elf" "$input_file" "$starlight_dir/stdout" "$starlight_dir/stderr" "$starlight_dir/time")"
      gcc_spread_pct="$(cat "$gcc_dir/time.spread_pct")"
      starlight_spread_pct="$(cat "$starlight_dir/time.spread_pct")"
      local gcc_run_status
      local starlight_run_status
      gcc_run_status="$(cat "$gcc_dir/time.status.best")"
      starlight_run_status="$(cat "$starlight_dir/time.status.best")"
      cp "$gcc_dir/stdout.best" "$gcc_dir/actual.out"
      cp "$starlight_dir/stdout.best" "$starlight_dir/actual.out"
      cp "$gcc_dir/stderr.best" "$gcc_dir/run.stderr"
      cp "$starlight_dir/stderr.best" "$starlight_dir/run.stderr"

      if [[ "$gcc_run_status" == "124" ]]; then
        status="$(append_status "$status" "GCC_TIMEOUT")"
      elif is_runtime_signal_status "$gcc_run_status" "$gcc_dir/run.stderr"; then
        status="$(append_status "$status" "GCC_RUNTIME_FAIL")"
      fi
      if [[ "$starlight_run_status" == "124" ]]; then
        status="$(append_status "$status" "STARLIGHT_TIMEOUT")"
      elif is_runtime_signal_status "$starlight_run_status" "$starlight_dir/run.stderr"; then
        status="$(append_status "$status" "STARLIGHT_RUNTIME_FAIL")"
      fi

      if [[ -f "$expected" ]]; then
        cp "$expected" "$case_dir/expected.out"
        diff -u "$expected" "$gcc_dir/actual.out" >"$gcc_dir/diff.txt" || true
        diff -u "$expected" "$starlight_dir/actual.out" >"$starlight_dir/diff.txt" || true
      fi

      if [[ "$output_oracle" == "auto" ]]; then
        if [[ -f "$expected" && ! -s "$starlight_dir/diff.txt" ]]; then
          output_oracle="expected"
        else
          output_oracle="gcc"
        fi
      fi

      if [[ "$output_oracle" == "expected" && ! -f "$expected" ]]; then
        status="$(append_status "$status" "EXPECTED_MISSING")"
      elif [[ "$output_oracle" == "expected" ]]; then
        if [[ -s "$starlight_dir/diff.txt" ]]; then
          status="$(append_status "$status" "STARLIGHT_OUTPUT_FAIL")"
        fi
      fi

      if ! diff -u "$gcc_dir/actual.out" "$starlight_dir/actual.out" >"$diff_file"; then
        if [[ "$output_oracle" == "gcc" ]]; then
          status="$(append_status "$status" "OUTPUT_MISMATCH")"
        fi
      fi

      if [[ "$status" == "PASS" ]]; then
        score="$(awk -v g="$gcc_sec" -v s="$starlight_sec" -v p="$precision" 'BEGIN { if (s > 0) printf "%.*f", p, (g / s) * 100; else print "NA" }')"
        total_score="$(awk -v t="$total_score" -v x="$score" 'BEGIN { printf "%.9f", t + x }')"

        # The faster compiler defines the per-case maximum. Using best/current
        # keeps a slower result below that maximum; current/best would invert it.
        read -r contest_score contest_score_raw <<<"$(awk -v g="$gcc_sec" -v s="$starlight_sec" -v n="$case_count" -v p="$precision" '
          BEGIN {
            best = g < s ? g : s
            points = (best / s) * (100 / n)
            printf "%.*f %.17g", p, points, points
          }
        ')"
        contest_total_score="$(awk -v t="$contest_total_score" -v x="$contest_score_raw" 'BEGIN { printf "%.17g", t + x }')"
        scored_count=$((scored_count + 1))
        pass_count=$((pass_count + 1))
      fi
    fi

    if [[ "$status" != "PASS" ]]; then
      fail_count=$((fail_count + 1))
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$base" "$status" "$gcc_sec" "$starlight_sec" "$gcc_spread_pct" "$starlight_spread_pct" "$score" "$gcc_asm" "$starlight_asm" "$diff_file" | tee -a "$summary"
  done

  local avg_score="NA"
  if [[ "$scored_count" -gt 0 ]]; then
    avg_score="$(awk -v t="$total_score" -v n="$scored_count" -v p="$precision" 'BEGIN { printf "%.*f", p, t / n }')"
  fi
  local contest_final_score="NA"
  if [[ "$case_count" -gt 0 ]]; then
    contest_final_score="$(awk -v t="$contest_total_score" -v p="$precision" 'BEGIN { printf "%.*f", p, t }')"
  fi
  printf 'AVERAGE\tSCORED_ONLY\tNA\tNA\tNA\tNA\t%s\tNA\tNA\tNA\n' "$avg_score" | tee -a "$summary"
  printf 'TOTAL\tALL_CASES\tNA\tNA\tNA\tNA\t%s\tNA\tNA\tNA\n' "$contest_final_score" | tee -a "$summary"
  printf 'SUMMARY\tpass=%s\tfail=%s\tskip=%s\tscored=%s\tavg_score=%s\tcontest_cases=%s\tcontest_case_max_score=%s\tcontest_total_score=%s\tcontest_max_score=100\twork=%s\n' \
    "$pass_count" "$fail_count" "$skip_count" "$scored_count" "$avg_score" "$case_count" "$case_max_score" "$contest_final_score" "$out_root" | tee -a "$summary"
  if [[ "$fail_count" -gt 0 ]]; then
    return 1
  fi
}

run_all() {
  local out_root="${STARLIGHT_ALL_OUT_ROOT:-$ROOT/temp_result/docker-all}"
  local summary="$out_root/summary.tsv"
  local failed=0
  local neo_cases="${NEO_ROOT:-/neo-compiler}/src/test/resources/functional"

  mkdir -p "$out_root"
  printf 'event\tname\tpath\tseconds\tstatus_or_reason\n' >"$summary"

  run_all_suite "$summary" "rust-checks" "$ROOT/target" run_checks || failed=$((failed + 1))
  run_all_suite "$summary" "functional" "$ROOT/temp_result/docker-functional-all" \
    run_functional "$TEST_CASES_ROOT/functional" "$ROOT/temp_result/docker-functional-all" || failed=$((failed + 1))

  if [[ "${STARLIGHT_SKIP_NEO:-0}" == "1" ]]; then
    skip_all_suite "$summary" "neo-functional" "STARLIGHT_SKIP_NEO=1"
  elif [[ -d "$neo_cases/sources" && -d "$neo_cases/outputs" ]]; then
    run_all_suite "$summary" "neo-functional" "$ROOT/temp_result/docker-neo-functional" \
      run_neo_functional "$neo_cases" "$ROOT/temp_result/docker-neo-functional" || failed=$((failed + 1))
  else
    skip_all_suite "$summary" "neo-functional" "missing $neo_cases"
  fi

  if [[ "${STARLIGHT_SKIP_BENCH:-0}" == "1" ]]; then
    skip_all_suite "$summary" "bench-h-functional" "STARLIGHT_SKIP_BENCH=1"
    skip_all_suite "$summary" "bench-riscv-1" "STARLIGHT_SKIP_BENCH=1"
    skip_all_suite "$summary" "bench-riscv-2" "STARLIGHT_SKIP_BENCH=1"
  else
    run_all_suite "$summary" "bench-h-functional" "$ROOT/temp_result/docker-bench-vs-gcc/h_functional" \
      run_bench "$TEST_CASES_ROOT/h_functional" "$ROOT/temp_result/docker-bench-vs-gcc/h_functional" || failed=$((failed + 1))
    run_all_suite "$summary" "bench-riscv-1" "$ROOT/temp_result/docker-bench-vs-gcc/riscv-1" \
      run_bench "$TEST_CASES_ROOT/RISCV-1" "$ROOT/temp_result/docker-bench-vs-gcc/riscv-1" || failed=$((failed + 1))
    run_all_suite "$summary" "bench-riscv-2" "$ROOT/temp_result/docker-bench-vs-gcc/riscv-2" \
      run_bench "$TEST_CASES_ROOT/RISCV-2" "$ROOT/temp_result/docker-bench-vs-gcc/riscv-2" || failed=$((failed + 1))
  fi

  if [[ "$failed" -gt 0 ]]; then
    printf 'SUMMARY\tfailed=%s\twork=%s\n' "$failed" "$out_root" | tee -a "$summary"
    return 1
  fi

  printf 'SUMMARY\tfailed=0\twork=%s\n' "$out_root" | tee -a "$summary"
}

main() {
  local command="${1:-all}"
  shift || true

  case "$command" in
    all)
      run_all
      ;;
    check)
      run_checks
      ;;
    correctness)
      run_correctness "${1:-$ROOT/temp_result/docker-correctness-200}"
      ;;
    functional)
      run_functional "${1:-$TEST_CASES_ROOT/functional}" "${2:-$ROOT/temp_result/docker-functional-all}"
      ;;
    functional-nonfloat)
      STARLIGHT_SKIP_FLOAT=1 run_functional "${1:-$TEST_CASES_ROOT/functional}" "${2:-$ROOT/temp_result/docker-functional-nonfloat}"
      ;;
    neo-functional)
      run_neo_functional "${1:-}" "${2:-}"
      ;;
    bench)
      run_bench "${1:-$TEST_CASES_ROOT/h_functional}" "${2:-$ROOT/temp_result/docker-bench-vs-gcc}"
      ;;
    case)
      if [[ $# -lt 1 ]]; then
        echo "usage: scripts/docker-test.sh case <case.sy> [workdir]" >&2
        exit 2
      fi
      run_case "$1" "${2:-$ROOT/temp_result/docker-case/$(basename "$1" .sy)}" "${1%.sy}.in"
      ;;
    -h|--help)
      usage
      ;;
    *)
      usage >&2
      exit 2
      ;;
  esac
}

main "$@"
