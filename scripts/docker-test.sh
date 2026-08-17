#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${STARLIGHT_DOCKER_IMAGE:-starlight-rv64gc-test}"
COMMAND="${1:-all}"

usage() {
  cat <<'USAGE'
usage: scripts/docker-test.sh [all|check|correctness|functional|functional-nonfloat|neo-functional|bench|case|shell] [args...]

default:
  all (Rust checks, functional tests, neo functional if mounted, and all local GCC -O2/-O3 benchmark suites)

common examples:
  scripts/docker-test.sh
  STARLIGHT_DOCKER_PROXY=127.0.0.1:7890 scripts/docker-test.sh
  scripts/docker-test.sh functional Test_Cases/functional temp_result/docker-functional-all
  STARLIGHT_TEST_CASES_HOST_ROOT=/path/to/Test_Cases scripts/docker-test.sh correctness
  scripts/docker-test.sh neo-functional
  RUNS=5 BENCH_ITERATIONS=5 TIMEOUT=60s scripts/docker-test.sh bench Test_Cases/RISCV-1 temp_result/docker-bench-vs-gcc
  BENCH_CASES="crypto-1 crypto-2 crypto-3" scripts/docker-test.sh bench Test_Cases/RISCV-1 temp_result/docker-bench-hotspots/crypto
  scripts/docker-test.sh case Test_Cases/functional/00_main.sy temp_result/docker-case/00_main

bench scoring:
  score preserves the legacy (gcc_time / starlight_time) * 100 rule and AVERAGE
  contest_score splits 100 points across n non-skipped cases and reports TOTAL:
    min(gcc_time, starlight_time) / starlight_time * (100 / n)
  failed cases contribute zero to contest_score. Set GCC_OPT=-O3 for only GCC O3.

environment:
  STARLIGHT_DOCKER_IMAGE    Docker image tag, default starlight-rv64gc-test
  STARLIGHT_DOCKER_PROXY    proxy host:port or URL, e.g. 127.0.0.1:7890
  STARLIGHT_DOCKER_BUILD    set to 0 to skip docker build
  STARLIGHT_TEST_CASES_HOST_ROOT
                            host path to the locked 200-case SysY corpus
  STARLIGHT_OPT             compiler optimization flag override; functional/case default none, bench default -O1
  STARLIGHT_COMPILER_ARGS   newline-delimited complete compiler argument list; overrides STARLIGHT_OPT and defaults
  STARLIGHT_MIR_MAX_PASSES  run only the first N MIR O1 passes, for bisection
  STARLIGHT_SKIP_BENCH      set to 1 to skip all GCC bench suites in all mode
  STARLIGHT_SKIP_NEO        set to 1 to skip neo functional in all mode
  NEO_HOST_ROOT             host path mounted as /neo-compiler, default ~/neo-compiler
  RUNS                      measured timing batches, default local=3, full=5
  BENCH_ITERATIONS          qemu executions per measured batch, default local=1, full=3
  BENCH_WARMUP_RUNS         untimed warmup executions, default local=0, full=1
  BENCH_TIME_MODE           median or best, default median
  BENCH_TIME_SOURCE         wall, auto, or sysy; default wall matches the local runner process time
  BENCH_OUTPUT_ORACLE       auto, gcc, or expected; default auto accepts matching expected .out, else compares with GCC
  STARLIGHT_BENCH_PROFILE   local or full, default local; local uses quick timing and skips known-bad cases
  SCORE_PRECISION           score and contest_score decimal places, default 9
  FUNCTIONAL_CASES          whitespace/comma separated functional case names or .sy paths
  BENCH_CASES               whitespace/comma separated benchmark case names or .sy paths
  BENCH_SKIP_CASES          whitespace/comma separated benchmark case names or .sy paths to skip
  GCC_OPT                   single GCC baseline optimization flag, e.g. -O2 or -O3
  GCC_OPTS                  multi-baseline GCC flags, default "-O2 -O3"
  RISCV_MARCH               GCC architecture string, e.g. rv64gcv
  RISCV_MABI                GCC ABI string, default lp64d
  QEMU_RISCV64_CPU          value passed as qemu-riscv64 -cpu
  QEMU_RISCV64_ARGS         newline-delimited additional qemu-riscv64 arguments
  COMPILE_TIMEOUT           timeout for each compiler invocation, default 300s
USAGE
}

if [[ "$COMMAND" == "-h" || "$COMMAND" == "--help" ]]; then
  usage
  exit 0
fi
shift || true

proxy="${STARLIGHT_DOCKER_PROXY:-${DOCKER_PROXY:-}}"
build_args=(-t "$IMAGE")
run_args=(
  --rm
  -v "$ROOT:/w"
  -w /w
  --user "$(id -u):$(id -g)"
  -e HOME=/tmp
  -e CARGO_HOME=/cargo-home
)

test_cases_host="${STARLIGHT_TEST_CASES_HOST_ROOT:-$ROOT/Test_Cases}"
if [[ -d "$test_cases_host" ]]; then
  test_cases_host="$(cd "$test_cases_host" && pwd)"
  run_args+=(
    -v "$test_cases_host:/w/Test_Cases:ro"
    -e STARLIGHT_TEST_CASES_ROOT=/w/Test_Cases
  )
elif [[ "$COMMAND" == "correctness" || "$COMMAND" == "all" || "$COMMAND" == "check" ]]; then
  echo "missing locked SysY corpus directory: $test_cases_host" >&2
  echo "set STARLIGHT_TEST_CASES_HOST_ROOT to the directory containing functional, h_functional, and performance" >&2
  exit 2
fi

if [[ -n "${COMPILER_BIN+x}" ]]; then
  if [[ "$COMPILER_BIN" != /w/* ]]; then
    echo "COMPILER_BIN must refer to a compiler under /w" >&2
    exit 2
  fi
  host_compiler="$ROOT/${COMPILER_BIN#/w/}"
  if [[ ! -f "$host_compiler" || ! -x "$host_compiler" ]]; then
    echo "COMPILER_BIN does not resolve to an executable workspace file: $COMPILER_BIN" >&2
    exit 2
  fi
  run_args+=(-e "COMPILER_BIN=$COMPILER_BIN")
fi

git_head="$(git -C "$ROOT" rev-parse HEAD)"
if [[ -n "$(git -C "$ROOT" status --short)" ]]; then
  git_status_short="dirty"
else
  git_status_short="clean"
fi
run_args+=(
  -e "STARLIGHT_GIT_HEAD=$git_head"
  -e "STARLIGHT_GIT_STATUS_SHORT=$git_status_short"
)

for var in \
  STARLIGHT_MIR_MAX_PASSES \
  STARLIGHT_SKIP_BENCH \
  STARLIGHT_SKIP_NEO \
  STARLIGHT_SKIP_FLOAT \
  BENCH_CASES_DIR \
  BENCH_OUT_ROOT \
  RUNS \
  BENCH_ITERATIONS \
  BENCH_WARMUP_RUNS \
  BENCH_TIME_MODE \
  BENCH_TIME_SOURCE \
  BENCH_OUTPUT_ORACLE \
  STARLIGHT_BENCH_PROFILE \
  SCORE_PRECISION \
  FUNCTIONAL_CASES \
  CASES \
  BENCH_CASES \
  BENCH_SKIP_CASES \
  TIMEOUT \
  COMPILE_TIMEOUT \
  STARLIGHT_OPT \
  STARLIGHT_COMPILER_ARGS \
  GCC_OPT \
  GCC_OPTS \
  RISCV_MARCH \
  RISCV_MABI \
  QEMU_RISCV64_CPU \
  QEMU_RISCV64_ARGS
do
  if [[ -n "${!var+x}" ]]; then
    run_args+=(-e "$var=${!var}")
  fi
done

if [[ -n "$proxy" ]]; then
  case "$proxy" in
    http://*|https://*) proxy_url="$proxy" ;;
    *) proxy_url="http://$proxy" ;;
  esac
  build_args+=(
    --network host
    --build-arg "http_proxy=$proxy_url"
    --build-arg "https_proxy=$proxy_url"
    --build-arg "HTTP_PROXY=$proxy_url"
    --build-arg "HTTPS_PROXY=$proxy_url"
  )
  run_args+=(
    --network host
    -e "http_proxy=$proxy_url"
    -e "https_proxy=$proxy_url"
    -e "HTTP_PROXY=$proxy_url"
    -e "HTTPS_PROXY=$proxy_url"
  )
fi

neo_host="${NEO_HOST_ROOT:-$HOME/neo-compiler}"
if [[ -d "$neo_host" ]]; then
  run_args+=(-v "$neo_host:/neo-compiler:ro" -e NEO_ROOT=/neo-compiler)
fi

if [[ "${STARLIGHT_DOCKER_BUILD:-1}" != "0" ]]; then
  docker build "${build_args[@]}" "$ROOT"
fi

docker_image_id="$(docker image inspect "$IMAGE" --format '{{.Id}}')"
run_args+=(-e "STARLIGHT_DOCKER_IMAGE_ID=$docker_image_id")

if [[ "$COMMAND" == "shell" ]]; then
  exec docker run -it "${run_args[@]}" "$IMAGE" bash
fi

exec docker run "${run_args[@]}" "$IMAGE" bash scripts/docker-runner.sh "$COMMAND" "$@"
