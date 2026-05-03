# StarLight Compiler

Initial Rust 1.85 / Edition 2024 SysY compiler scaffold targeting RV64GC assembly.

The executable follows the contest CLI shape:

```sh
compiler testcase.sy -S -o testcase.s
compiler testcase.sy -S -o testcase.s -O1
```

The first implementation focuses on a correct, reviewable baseline:

- no third-party crates;
- Cargo-standard `src/lib.rs` plus `src/main.rs`;
- no `mod.rs` files;
- handwritten lexer/parser and a simple RV64GC backend;
- room for TIR/MIR passes without committing to heavy abstractions too early.

Current backend coverage:

- supported: integer globals, local variables, constants, arrays, functions, calls,
  control flow, short-circuit logic, `starttime`/`stoptime` lowering, and RV64GC
  assembly accepted by `riscv64-linux-gnu-gcc`;
- not yet supported: float lowering, SIMD/RVV, real TIR/MIR pass pipelines,
  MemorySSA, and optimized register allocation.

Validation:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
```

RISC-V local run:

```sh
scripts/run-sysy-case.sh Test_Cases/functional/00_main.sy
scripts/run-functional-nonfloat.sh
scripts/run-functional-all.sh
```

The functional batch runners write real comparison artifacts under
`temp_result/functional-nonfloat/` or `temp_result/functional-all/`: each case
directory contains the generated assembly (`*.s`), linked ELF, `expected.out`,
`actual.out`, `diff.txt`, and runtime logs. Future IR dumps should be placed
beside the assembly in the same case directory.

The scripts prefer the workspace-local contest-style toolchain at
`.toolchains/contest-riscv64-gcc13` when present:

- GCC: Ubuntu `riscv64-linux-gnu-gcc-13` 13.3.0;
- sysroot: Ubuntu 24.04 RISC-V cross libc;
- QEMU: `/usr/bin/qemu-riscv64`, not the older `/usr/local/bin/qemu-riscv64`.

Override with `RISCV_GCC`, `RISCV_SYSROOT`, `RISCV_BINUTILS_DIR`, or
`QEMU_RISCV64` when needed.

Next-phase IR and backend design notes are in `docs/next-design.md`.
