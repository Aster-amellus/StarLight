#!/usr/bin/env bash
set -euo pipefail

if [[ -n "${BASH_SOURCE[0]:-}" ]]; then
  script_path="${BASH_SOURCE[0]}"
else
  script_path="${(%):-%N}"
fi
ROOT="$(cd "$(dirname "$script_path")/.." && pwd)"
TOOLCHAIN_ROOT="${STARLIGHT_RISCV_TOOLCHAIN:-$ROOT/.toolchains/contest-riscv64-gcc13}"

# Keep the RISC-V runtime independent of PATH. The workspace also has an older
# /usr/local/bin/qemu-riscv64 that traps on the current sysroot's startup code.
export QEMU_RISCV64="${QEMU_RISCV64:-/usr/bin/qemu-riscv64}"
if [[ -x "$TOOLCHAIN_ROOT/usr/bin/riscv64-linux-gnu-gcc-13" ]]; then
  export RISCV_SYSROOT="${RISCV_SYSROOT:-$TOOLCHAIN_ROOT/usr/riscv64-linux-gnu}"
  export RISCV_GCC="${RISCV_GCC:-$TOOLCHAIN_ROOT/usr/bin/riscv64-linux-gnu-gcc-13}"
else
  export RISCV_SYSROOT="${RISCV_SYSROOT:-/usr/riscv64-linux-gnu}"
  export RISCV_GCC="${RISCV_GCC:-/usr/bin/riscv64-linux-gnu-gcc}"
fi
export RISCV_BINUTILS_DIR="${RISCV_BINUTILS_DIR:-/usr/riscv64-linux-gnu/bin}"
export RISCV_AR="${RISCV_AR:-$RISCV_BINUTILS_DIR/ar}"
export RISCV_MARCH="${RISCV_MARCH:-rv64gc}"
export RISCV_MABI="${RISCV_MABI:-lp64d}"

if [[ ! -x "$QEMU_RISCV64" ]]; then
  echo "missing executable QEMU_RISCV64=$QEMU_RISCV64" >&2
  exit 127
fi

if [[ ! -x "$RISCV_GCC" ]]; then
  echo "missing executable RISCV_GCC=$RISCV_GCC" >&2
  exit 127
fi

if [[ ! -d "$RISCV_BINUTILS_DIR" ]]; then
  echo "missing RISCV_BINUTILS_DIR=$RISCV_BINUTILS_DIR" >&2
  exit 127
fi

if [[ ! -e "$RISCV_SYSROOT/lib/ld-linux-riscv64-lp64d.so.1" ]]; then
  echo "missing RISC-V loader in RISCV_SYSROOT=$RISCV_SYSROOT" >&2
  exit 127
fi
