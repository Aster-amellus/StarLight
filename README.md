# StarLight Compiler

Rust 1.85 / Edition 2024 SysY compiler targeting RV64GC assembly.

The executable follows the contest CLI shape:

```sh
compiler testcase.sy -S -o testcase.s
compiler testcase.sy -S -o testcase.s -O1
compiler testcase.sy --emit-hir -o testcase.hir
compiler testcase.sy --emit-mir -o testcase.mir
compiler testcase.sy --emit-ssa -o testcase.ssa
compiler testcase.sy --emit-lir -o testcase.lir
```

The implementation focuses on a correct, reviewable baseline:

- no third-party crates;
- Cargo-standard `src/lib.rs` plus `src/main.rs`;
- no `mod.rs` files;
- handwritten lexer/parser and an LIR-to-Machine RV64GC backend;
- room for HIR/MIR passes without committing to heavy abstractions too early.

Current backend coverage:

- default `-S`: typed HIR to CFG MIR, required pre-SSA lowering, MirSSA,
  SSA-to-LIR, Machine IR, GreedyRA, frame finalization and RV64GC emission;
- `-S -O1`: MIR O1, SSA cleanup, SSA-to-LIR lowering, LIR cleanup, then
  RV64GC emission;
- `--emit-ssa`: scalar SSA dump after MIR construction and optional O1 passes;
- `--emit-lir`: backend LIR dump from the same path used by default assembly;
- supported: integer and float globals, local variables, constants, arrays,
  functions, calls, control flow, short-circuit logic, `starttime`/`stoptime`
  lowering, SysY runtime I/O calls, and RV64GC assembly accepted by
  `riscv64-linux-gnu-gcc`;
- not yet supported: SIMD/RVV, full MemorySSA, general live-range splitting in
  GreedyRA, and advanced loop-nest transformations.
- GreedyRA has a conservative first call-boundary split for single-block
  call-crossing intervals when it avoids a whole-interval spill.

Docker validation is the primary path. It fixes the build and runtime
environment to Rust 1.85, RV64GC GCC/sysroot, and `qemu-riscv64` inside the
container:

```sh
scripts/docker-test.sh
```

Use the local proxy when Docker image build or package download is slow:

```sh
STARLIGHT_DOCKER_PROXY=127.0.0.1:7890 scripts/docker-test.sh
```

The default Docker run performs:

1. `cargo fmt --all --check`
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings`
3. `cargo test --workspace --all-features`
4. functional correctness under QEMU, writing
   `temp_result/docker-functional-all/`
5. neo functional correctness, if `~/neo-compiler` is mounted by the wrapper,
   writing `temp_result/docker-neo-functional/`
6. GCC `-O2` and `-O3` baseline comparisons for every local benchmark suite:
   `Test_Cases/h_functional`, `Test_Cases/RISCV-1`, and `Test_Cases/RISCV-2`,
   writing per-suite output under `temp_result/docker-bench-vs-gcc/`

The top-level all-run summary is written to:

```text
temp_result/docker-all/summary.tsv
```

The all runner continues after a suite failure so later suites still produce
artifacts, then exits non-zero if any required suite failed.

Useful Docker subcommands:

```sh
scripts/docker-test.sh functional Test_Cases/functional temp_result/docker-functional-all
scripts/docker-test.sh neo-functional
scripts/docker-test.sh case Test_Cases/functional/00_main.sy temp_result/docker-case/00_main
RUNS=5 BENCH_ITERATIONS=5 TIMEOUT=60s scripts/docker-test.sh bench Test_Cases/RISCV-1 temp_result/docker-bench-vs-gcc
BENCH_CASES="crypto-1 crypto-2 crypto-3" scripts/docker-test.sh bench Test_Cases/RISCV-1 temp_result/docker-bench-hotspots/crypto
scripts/docker-hotspot-suite.sh loop-address temp_result/docker-hotspots-loop-address
scripts/bench-hotspots.sh temp_result/docker-bench-vs-gcc/riscv-1/gcc-O2/summary.tsv
scripts/bench-hotspots.sh temp_result/docker-bench-vs-gcc/riscv-1/gcc-O3/summary.tsv
STARLIGHT_SKIP_BENCH=1 scripts/docker-test.sh
STARLIGHT_SKIP_NEO=1 scripts/docker-test.sh
```

Pipeline debugging flags:

```sh
compiler testcase.sy -S -O1 -o testcase.s --verify-each
compiler testcase.sy -S -O1 -o testcase.s --verify-mir-each
compiler testcase.sy --emit-ssa -O1 -o testcase.ssa --verify-ssa-each
compiler testcase.sy --emit-lir -O1 -o testcase.lir --verify-lir
compiler testcase.sy -S -O1 -o testcase.s --dump-before simplify-cfg --dump-after simplify-cfg
compiler testcase.sy -S -O1 -o testcase.s --print-pass-stats --time-passes
```

These flags enable verification or print diagnostics to stderr. They do not change the output file.

The functional runner writes real comparison artifacts under
`temp_result/docker-functional-all/`: each case directory contains generated
HIR (`*.hir`), generated MIR (`*.mir`), generated assembly (`*.s`), linked ELF,
`expected.out`, `actual.out`, `diff.txt`, and runtime logs. SSA/LIR dumps are
available through `--emit-ssa` and `--emit-lir`, but the functional runner does
not save them automatically.

Inside Docker, the RISC-V toolchain is fixed to:

- GCC: Ubuntu 24.04 `riscv64-linux-gnu-gcc`;
- sysroot: `/usr/riscv64-linux-gnu`;
- QEMU: `/usr/bin/qemu-riscv64`.

GCC baseline comparison:

- `scripts/docker-test.sh bench` compares StarLight runtime against GCC `-O2`
  and `-O3` under QEMU and writes per-case GCC/StarLight assembly, output,
  diffs, and timing into `temp_result/docker-bench-vs-gcc/`.
- QEMU timing is only a local trend signal for optimization work. The contest
  RISC-V performance target is BOOM v3 on FPGA, so hardware timings from the
  platform are authoritative.
- Default `all` writes per-suite benchmark roots under
  `temp_result/docker-bench-vs-gcc/h_functional/`,
  `temp_result/docker-bench-vs-gcc/riscv-1/`, and
  `temp_result/docker-bench-vs-gcc/riscv-2/`; each root contains separate
  `gcc-O2/summary.tsv` and `gcc-O3/summary.tsv` files. Set `GCC_OPT=-O2` or
  `GCC_OPT=-O3` to force the older single-baseline layout.
- The score is `gcc_seconds / starlight_seconds * 100`, so GCC is the 100-point
  baseline and higher is better. `summary.tsv` includes an `AVERAGE` row whose
  `score` column averages scored `PASS` cases.
- By default, benchmark output uses `BENCH_OUTPUT_ORACLE=auto`: existing `.out`
  files are accepted when StarLight matches them, otherwise StarLight is compared
  against GCC output because local performance `.out` files can be stale. Use
  `BENCH_OUTPUT_ORACLE=expected` for a strict expected-output check.
  The runner appends the SysY `main` return value to `actual.out`, so a non-zero
  return value is judged by the output diff rather than treated as a process
  failure. Compile failures, link failures, output mismatches, and timeouts keep
  their artifacts but have `score=NA`.
- Local-profile timings default to 3 measured QEMU runs per compiler
  (`RUNS=3`, `BENCH_ITERATIONS=1`, no warmup). Use
  `STARLIGHT_BENCH_PROFILE=full` or set `RUNS`/`BENCH_ITERATIONS` explicitly
  when you need the older heavier sampling. `gcc_sec` and `starlight_sec` are
  selected per-run average seconds, defaulting to the median batch.
- Precision knobs: `BENCH_TIME_MODE` defaults to `median`, and
  `SCORE_PRECISION` to `9`. `RUNS`, `BENCH_ITERATIONS`, and
  `BENCH_WARMUP_RUNS` use the local/full profile defaults unless explicitly set.
- Very small programs are still dominated by QEMU process startup. Use
  `Test_Cases/h_functional` or `Test_Cases/RISCV-1` for useful speed signals;
  if `*_spread_pct` is high, increase `RUNS`/`BENCH_ITERATIONS` or rerun on a
  quieter host.
- GCC baseline input is lightly normalized by `scripts/sysy-to-gcc.awk` so
  simple SysY integer constants can be used as C file-scope array bounds. The
  normalized C copy is saved as `*.gcc.c` beside `*.gcc.s`.
- `scripts/bench-hotspots.sh` reads existing `summary.tsv` files and ranks the
  lowest-scoring `PASS` cases without rerunning Docker/QEMU. It adds assembly
  line/instruction ratios plus simple StarLight instruction-mix counts for
  load/store, frame access, stack adjustment, div/rem, call, branch, move, and
  immediate/address materialization hotspots.
- `scripts/perf-dashboard.py` is the standard read-only performance report for
  optimization work. It accepts either combined or per-baseline `summary.tsv`
  files, normalizes `-O2`/`gcc-O2` and `-O3`/`gcc-O3`, and prints O2/O3
  geomeans, family geomeans, worst cases, high-spread cases, and static
  assembly mix totals. Use `--diff before.tsv after.tsv` for PR evidence; the
  diff mode refuses mismatched case sets unless `--allow-case-mismatch` is
  explicit.
- Iteration should use targeted suites instead of full benchmark runs.
  `BENCH_CASES` and `FUNCTIONAL_CASES` select whitespace/comma separated case
  names or `.sy` paths. `scripts/docker-hotspot-suite.sh` wraps the common
  subsets: `smoke`, `code-size`, `arith`, `loop-address`, and `all-hotspots`.

Architecture reading path:

- `docs/onboarding.md`: two-day newcomer path, commands, IR reading order,
  hotspot workflow, and handoff checklist.
- `docs/compiler-architecture.md`: current end-to-end architecture, data flow,
  key data structures, backend bottlenecks, and optimization entry points.
- `docs/compiler-comparison.md`: detailed comparison with the three local
  compilers under `~/compilers` and the GCC baseline.
- `docs/optimization-principles.md`: optimization invariants, discrete-math
  models, and BOOM v3 hardware implications.
- `docs/maintainer-guide.md`: code ownership boundaries, pass-writing rules,
  refactor rules, and validation matrix.
- `docs/roadmap.md`: current future-work plan, non-goals, and validation gates.
- `docs/frontend-ast.md`
- `docs/typed-hir.md`
- `docs/cfg-mir.md`
- `docs/ssa.md`
- `docs/lir.md`
- `docs/ir-design.md`
- `docs/ir-text-format.md`

Typed HIR is available for semantic checking and stable dumps. Library users
can call `build_typed_hir(source)` or
`compile_to_hir_dump(source)`. LIR is the default lowering input for assembly
generation through `compile_to_asm(source, options)`, and the default emitter is
the Machine GreedyRA backend under `src/codegen/riscv/machine/`. CFG MIR can
still be inspected through `build_mir(source)` and `compile_to_mir_dump(source)`.
The old direct AST assembly backend, MIR-to-RISC-V emitter, and LIR string
emitter have been removed.
