#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${STARLIGHT_DOCKER_IMAGE:-starlight-rv64gc-test}"
COMMAND="${1:-pr}"

usage() {
  cat <<'USAGE'
usage: scripts/docker-fuzz.sh [pr|nightly|weekly|shell] [out-dir]

examples:
  scripts/docker-fuzz.sh pr temp_result/fuzz-pr
  scripts/docker-fuzz.sh nightly temp_result/fuzz-nightly
  STARLIGHT_DOCKER_BUILD=0 scripts/docker-fuzz.sh weekly temp_result/fuzz-weekly
USAGE
}

if [[ "$COMMAND" == "-h" || "$COMMAND" == "--help" ]]; then
  usage
  exit 0
fi
shift || true

manifest=""
default_out=""
case "$COMMAND" in
  pr)
    manifest="fuzz/manifests/pr.json"
    default_out="temp_result/fuzz-pr"
    ;;
  nightly)
    manifest="fuzz/manifests/nightly.json"
    default_out="temp_result/fuzz-nightly"
    ;;
  weekly)
    manifest="fuzz/manifests/weekly.json"
    default_out="temp_result/fuzz-weekly"
    ;;
  shell)
    manifest=""
    default_out=""
    ;;
  *)
    echo "unknown fuzz command: $COMMAND" >&2
    usage >&2
    exit 2
    ;;
esac

out="${1:-$default_out}"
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

for var in CSMITH YARPGEN CREDUCE CSMITH_INCLUDE RISCV_SYSROOT RISCV_GCC QEMU_RISCV64; do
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

if [[ "${STARLIGHT_DOCKER_BUILD:-1}" != "0" ]]; then
  docker build "${build_args[@]}" "$ROOT"
fi

if [[ "$COMMAND" == "shell" ]]; then
  exec docker run -it "${run_args[@]}" "$IMAGE" bash
fi

exec docker run "${run_args[@]}" "$IMAGE" \
  python3 scripts/fuzz-runner.py run --manifest "$manifest" --out "$out"
