# StarLight Compiler

Rust 1.85 / Edition 2024 SysY compiler targeting RV64GC assembly.

The executable follows the contest CLI shape:

```sh
compiler testcase.sy -S -o testcase.s
compiler testcase.sy -S -o testcase.s -O1
compiler testcase.sy --emit-hir -o testcase.hir
compiler testcase.sy --emit-mir -o testcase.mir
compiler testcase.sy --emit-mir-asm -o testcase.s
```

The implementation focuses on a correct, reviewable baseline:

- no third-party crates;
- Cargo-standard `src/lib.rs` plus `src/main.rs`;
- no `mod.rs` files;
- handwritten lexer/parser and a simple RV64GC backend;
- room for HIR/MIR passes without committing to heavy abstractions too early.

Current backend coverage:

- default `-S`: typed HIR to CFG MIR to RV64GC backend;
- `--emit-mir-asm`: explicit MIR-to-RV64GC assembly output for debugging;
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
directory contains the generated HIR (`*.hir`), generated assembly (`*.s`),
generated MIR (`*.mir`), linked ELF, `expected.out`, `actual.out`, `diff.txt`,
and runtime logs.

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

Architecture reading path:

- `docs/compiler-architecture.md`: current end-to-end architecture, data flow,
  key data structures, backend bottlenecks, and optimization entry points.
- `docs/frontend-ast.md`
- `docs/typed-hir.md`
- `docs/cfg-mir.md`
- `docs/ir-design.md`
- `docs/ir-migration.md`
- `docs/ir-text-format.md`
- `docs/next-design.md`

Typed HIR is available for semantic checking and stable dumps. Library users
can call `build_typed_hir(source)` or
`compile_to_hir_dump(source)`. CFG MIR is the default lowering input for
assembly generation through `compile_to_asm(source, options)`, and can still be
inspected through `build_mir(source)` and `compile_to_mir_dump(source)`.
The old direct AST assembly backend has been removed.
