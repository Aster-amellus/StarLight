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

- supported: integer and float globals, local variables, constants, arrays,
  functions, calls, control flow, short-circuit logic, `starttime`/`stoptime`
  lowering, SysY runtime I/O calls, and RV64GC assembly accepted by
  `riscv64-linux-gnu-gcc`;
- not yet supported: SIMD/RVV, real HIR/MIR pass pipelines, MemorySSA, and
  optimized register allocation.

Validation:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
```

RISC-V local run:

```sh
scripts/run-sysy-case.sh Test_Cases/functional/00_main.sy
scripts/run-gcc-case.sh Test_Cases/functional/00_main.sy
scripts/run-functional-nonfloat.sh
scripts/run-functional-all.sh
scripts/bench-vs-gcc.sh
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

GCC baseline comparison:

- `scripts/run-gcc-case.sh` compiles one SysY file as C with the contest GCC
  and writes GCC assembly plus run output into the selected work directory.
- `scripts/bench-vs-gcc.sh` compares StarLight runtime against GCC `-O2` under
  QEMU and writes per-case GCC/StarLight assembly, output, diffs, and timing
  into `temp_result/bench-vs-gcc/`.
- The score is `gcc_seconds / starlight_seconds * 100`, so GCC is the 100-point
  baseline and higher is better. `summary.tsv` includes an `AVERAGE` row whose
  `score` column averages scored `PASS` cases. Timings are measured with
  nanosecond wall-clock deltas and printed with microsecond precision. Set
  `TIMEOUT=20s` or `RUNS=3` when a slower, more stable run is acceptable.
- GCC baseline input is lightly normalized by `scripts/sysy-to-gcc.awk` so
  simple SysY integer constants can be used as C file-scope array bounds. The
  normalized C copy is saved as `*.gcc.c` beside `*.gcc.s`.

Next-phase IR and backend design notes:

- `docs/typed-hir.md`
- `docs/next-design.md`
- `docs/ir-design.md`
- `docs/ir-migration.md`
- `docs/ir-text-format.md`

Typed HIR is currently implemented as a side path for semantic checking and
stable dumps. Library users can call `build_typed_hir(source)` or
`compile_to_hir_dump(source)`; assembly generation still uses the existing
AST-to-RV64GC backend.
