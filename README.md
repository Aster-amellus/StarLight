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
compiler testcase.c --language-profile common-c -S -o testcase.s
compiler testcase.c --language-profile common-c --common-c-features typedefs -S -o testcase.s
compiler testcase.c --language-profile common-c --type-features aliases,scalar-floats --type-spec types.json -S -o testcase.s
compiler vector.c --language-profile common-c --type-features scalar-integers,rvv-vector-intrinsics --target rvv10-scalable:128 -S -o vector.s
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
- `--language-profile sysy2022|common-c`: parse as the selected source
  language profile. The default is `sysy2022`; `common-c` enables the
  compatibility syntax implemented by the shared parser, including `for`
  declarations, `do while`, `switch`, bitwise operators, compound assignments,
  ternary expressions, and prefix/postfix `++`/`--`;
- `--common-c-features <csv|types|all>`: enable individually gated CommonC
  type extensions. The set is empty by default and requires
  `--language-profile common-c`;
- `--type-features <csv|all>` and `--type-spec <json-path>`: enable
  source type features and load an executable type specification. The supported
  gates are `aliases`, `scalar-integers`, `scalar-floats`, and
  `rvv-vector-intrinsics`; schema v1 JSON descriptors configure aliases only.
  Non-empty type features require
  `--language-profile common-c`, and a spec containing aliases requires
  `--type-features aliases`. An alias targeting `double` additionally requires
  `--type-features scalar-floats`. The compiler validates the feature/spec
  combination even when the config is built programmatically;
- supported: integer and float globals, local variables, constants, arrays,
  functions, calls, control flow, short-circuit logic, `starttime`/`stoptime`
  lowering, SysY runtime I/O calls, and RV64GC assembly accepted by
  `riscv64-linux-gnu-gcc`;
- not yet supported: general vectorization beyond the documented RVV subset,
  full MemorySSA, general live-range splitting in GreedyRA, and advanced
  loop-nest transformations.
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
STARLIGHT_TEST_CASES_HOST_ROOT=/absolute/path/to/Test_Cases scripts/docker-test.sh correctness temp_result/docker-correctness-200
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

The `correctness` subcommand is the fail-closed contest-corpus gate. The corpus
is about 59 MiB and remains an external read-only input, while
`fuzz/corpora/sysy-contest-200-v1.json` locks every byte of its 510 files. The
mounted directory must contain the exact `functional` (100 sources),
`h_functional` (40), and `performance` (60) snapshot; missing inputs, changed
outputs, extra files, symlinks, and partial populations are rejected before
compilation. In particular, the locked performance snapshot includes
`performance/crc1.in`.

The gate runs every one of the 200 sources at both O0 and O1, for 400 complete
source-to-QEMU comparisons. A skipped case is a failure. Each compiler
invocation is limited by `COMPILE_TIMEOUT` (default `300s`) and each execution
by `TIMEOUT` (the formal gate defaults to `120s`). `corpus.json` records the
corpus identity and byte counts; the six bucket summaries and all HIR, MIR,
assembly, ELF, output, and diff artifacts are kept below the chosen result
directory. If `Test_Cases` is not inside the checkout, set
`STARLIGHT_TEST_CASES_HOST_ROOT` to its absolute host path. The SysY runtime is
built deterministically from `runtime/sysy/` with the selected RISC-V compiler,
so the gate does not depend on an ignored prebuilt archive.

Pipeline debugging flags:

```sh
compiler testcase.sy -S -O1 -o testcase.s --verify-each
compiler testcase.sy -S -O1 -o testcase.s --verify-mir-each
compiler testcase.sy --emit-ssa -O1 -o testcase.ssa --verify-ssa-each
compiler testcase.sy --emit-lir -O1 -o testcase.lir --verify-lir
compiler testcase.sy -S -O1 -o testcase.s --dump-before simplify-cfg --dump-after simplify-cfg
compiler testcase.sy -S -O1 -o testcase.s --print-pass-stats --time-passes
compiler testcase.c -S -o testcase.s --language-profile common-c
compiler testcase.c -S -o testcase.s --language-profile common-c --common-c-features typedefs
compiler testcase.c -S -o testcase.s --language-profile common-c --type-features aliases,scalar-floats --type-spec types.json
```

These flags enable verification or print diagnostics to stderr. They do not change the output file.

Source type spec schema v1 is JSON. `aliases` maps explicit source spellings to
trusted built-in source types and chooses whether the spelling behaves like a
contextual typedef name or like a reserved profile keyword:

```json
{
  "schema_version": 1,
  "aliases": [
    { "name": "INT", "target": "int", "binding": "contextual" },
    { "name": "REAL", "target": "float", "binding": "contextual" },
    { "name": "REAL64", "target": "double", "binding": "contextual" },
    { "name": "VOID", "target": "void", "binding": "reserved" }
  ]
}
```

Valid alias targets are `void`, `int`, `float`, and `double`; a `double` target
also requires `--type-features scalar-floats`. Valid bindings are `contextual`
and `reserved`. Contextual aliases enter the ordinary typedef
namespace and may be shadowed by inner ordinary declarations. Reserved aliases
may be used as type specifiers but may not be redeclared or reused in other
identifier positions such as tags, members, enum constants, variables,
parameters, function names, member access, or designators.

Compiler fuzzing uses checked-in PR corpus and manifest-driven nightly/weekly
generator runs:

```sh
python3 scripts/fuzz-runner.py run --manifest fuzz/manifests/pr.json --out temp_result/fuzz-pr
scripts/docker-fuzz.sh pr temp_result/docker-fuzz-pr
```

Nightly Csmith/YARPGen and weekly C-Reduce runs are described in
`fuzz/README.md`. Missing external generator or reducer tools are recorded as
explicit `SKIP` rows in `summary.tsv`.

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

- A multi-argument compiler configuration is passed as one argument per line
  in `STARLIGHT_COMPILER_ARGS`; when present it replaces both
  `STARLIGHT_OPT` and the runner's default optimization flag. `RISCV_MARCH` and
  `RISCV_MABI` select the linker target. `QEMU_RISCV64_CPU` is passed through
  `qemu-riscv64 -cpu`, and `QEMU_RISCV64_ARGS` accepts one additional QEMU
  argument per line. For example, an RVV capability check can be run with:

  ```sh
  STARLIGHT_COMPILER_ARGS=$'-O1\n--target\nrvv10-scalable:128\n--require-vector' \
  RISCV_MARCH=rv64gcv \
  QEMU_RISCV64_CPU='rv64,v=true,vlen=128,elen=64' \
  scripts/docker-test.sh bench Test_Cases/RISCV-1 temp_result/docker-bench-rvv
  ```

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
- `docs/superpowers/plans/2026-06-22-hotspot-optimization.md`: current
  optimization execution plan, hotspot evidence, invariants, and validation
  gates.
- `docs/maintainer-guide.md`: code ownership boundaries, pass-writing rules,
  refactor rules, and validation matrix.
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

Library entry points default to the `SysY2022` language profile for source
compatibility. Use `CompilerConfig::new().with_language_profile(LanguageProfile::CommonC)`
with the `*_with_config` APIs when compiling the CommonC compatibility profile;
the same config-aware path is available for HIR, MIR, SSA, LIR, and assembly
outputs.

Machine modulo scheduling is also opt-in and requires `-O1`/`optimize: true`.
The default configuration emits the
existing scalar loop because RV64GC ISA support alone does not determine a
processor's latency, issue width, or execution-unit capacity. A calibrated
caller can enable the correctness-first scheduler through
`CompilerConfig::with_modulo_scheduler`:

```rust
use starlight_compiler::{
    CompilerConfig, RiscvInstructionTiming, RiscvModuloSchedulerConfig,
    RiscvSchedResource,
};
use starlight_compiler::codegen::riscv::machine::{MachineOpcode, RvOpcode};

let config = CompilerConfig::new()
    .with_optimize(true)
    .with_modulo_scheduler(
        RiscvModuloSchedulerConfig::enabled(2, 2, 1)
            .with_max_search_states(100_000)
            .with_opcode_timing(
                MachineOpcode::Rv(RvOpcode::Lw),
                RiscvInstructionTiming::single_resource(
                    3,
                    1,
                    RiscvSchedResource::LoadStore,
                    1,
                ),
            ),
    );
```

The pass accepts only strictly proven zero-based, unit-step signed-i32 counted
natural loops. A loop body may span a single-entry chain of basic blocks;
unconditional block boundaries are linearized into one iteration DAG. Pure,
total integer conditional reductions may enter that DAG after MIR
if-conversion. A condition that still needs two machine CFG successors remains
on the scalar path because scalar RV64GC has no general predication.

An entry-tested `if (iv == constant) break` whose break edge reaches the same
final loop exit is normalized to the exact effective bound
`min(original_bound, constant)` before scheduling. Other data-dependent breaks,
distinct cleanup exits, calls, volatile/atomic effects, unmodeled opcodes, and
unproved CFG shapes fail closed. The generated CFG keeps a short-trip scalar
path and restores scalar live-outs from the final drained register bank.

SSA pointer provenance is carried through LIR and Machine instructions as a
known frame/global object or unknown. Accesses to two different known objects
are no-alias; unknown or same-object accesses retain conservative dependence
edges. Placement uses recurrence-aware Swing ordering (SCC, ASAP/ALAP,
mobility, and forward/backward placement), with the bounded exact search kept
as a small-DAG fallback. Up to four verified schedules are expanded on
isolated clones, passed through the real GreedyRA/frame pipeline, and selected
by a stable spill/reload/split/save/frame/post-RA score. If no candidate is no
worse than the scalar allocation boundary, the pass rolls back. SIMD/RVV
instructions remain scheduling boundaries in this version.

RISC-V vector emission is explicit and defaults to the existing scalar
`RV64GC` path. Library callers select a built-in descriptor with
`CompilerConfig::with_builtin_target(BuiltinProfile::Rvv10Fixed { ... })` or
`BuiltinProfile::Rvv10Scalable { ... }`. A pre-validated `ExecutableSpec` can
instead be supplied with `with_executable_target`; the descriptor fields are
the source of truth for vector width, operations, register model, tail/mask
policy, ABI, and cost information. Custom predicated descriptors can be
validated, but compilation rejects them until a matching executable backend
adapter exists.

### CommonC scalar types

`--type-features scalar-integers,scalar-floats` enables the target's LP64D
scalar model. The integer spellings are `_Bool`, `char`, signed/unsigned
`char`, `short`, `int`, `long`, and `long long`, including unsigned variants.
`double` is IEEE-754 binary64 with 8-byte size/alignment and unsuffixed CommonC
floating constants have type `double`; `f`/`F` constants remain `float`.
Arithmetic conversions, arrays, pointers, scalar function arguments/returns,
integer conversions, 8-byte loads/stores/spills, and the hard-float LP64D ABI
are lowered through HIR, MIR, LIR, and RV64D machine instructions at O0 and O1.

The target is RV64GC (the standard `G` base includes I, M, A, F, and D, with C
compression) using LP64D. `long double` and `l`/`L` floating constants are
rejected explicitly because binary128 storage and ABI lowering are not
implemented; they are never silently narrowed to `double`.

### Explicit RVV source subset

`--type-features scalar-integers,rvv-vector-intrinsics` enables a correctness-
first source subset for RVV 1.0 integer e8/e16/e32/e64 with LMUL 1. It works at both O0 and O1.
Explicit intrinsics never fall back to scalar code: a scalar target or a
disabled backend capability is an error.

```c
unsigned long i = 0;
while (i < n) {
    unsigned long vl = __riscv_vsetvl_e32m1(n - i);
    vint32m1_t a = __riscv_vle32_v_i32m1(lhs[i], vl);
    vint32m1_t b = __riscv_vle32_v_i32m1(rhs[i], vl);
    vint32m1_t c = __riscv_vadd_vv_i32m1(a, b, vl);
    __riscv_vse32_v_i32m1(dst[i], c, vl);
    i += vl;
}
```

The same spelling pattern applies to the other widths. Predication is explicit:

```c
vbool32_t equal = __riscv_vmseq_vv_i32m1_b32(a, b, vl);
__riscv_vse32_v_i32m1_m(equal, dst[i], result, vl);
```

`vl` means the active element count selected at runtime. It must be passed to
every vector operation, so the same binary is correct for unknown hardware VLEN
and for the final partial iteration. In load/store calls, a bare `int *` or
`int[]` names its start address; an indexed `int` lvalue such as `lhs[i]` means
the address of that element.

The value types are `vint8m1_t`, `vint16m1_t`, `vint32m1_t`, and `vint64m1_t`.
They have signed integer elements, LMUL 1, and scalable minimum lane counts of
16, 8, 4, and 2. All four support set-VL, unit-stride load/store, scalar
broadcast, and vector-vector add, subtract, multiply, bitwise AND, OR, and XOR.
Equality comparison produces the corresponding `vbool8_t`, `vbool16_t`,
`vbool32_t`, or `vbool64_t` predicate, which can control a masked store.
Scalable vector and predicate values must remain local SSA values; globals,
arrays, record fields, address-taking, function parameters/returns, and register
spills are rejected precisely.

The target descriptor remains a complete ISA contract even when a contest
machine exposes only part of the currently usable SIMD surface. Library users
restrict emission independently with `RvvBackendCapabilities` and
`CompilerConfig::with_rvv_backend_capabilities`; a restriction may remove an
implemented integer m1 operation but cannot claim a shape or instruction absent
from the compiled backend adapter. A missing capability rejects only a plan
that actually needs it. In optional-vector mode the top-level assembly path
then reruns the untouched scalar O1 pipeline; with `--require-vector` it is an
error. Machine verification, register-allocation invariants, and emitter
failures are internal errors and are never converted into scalar fallback.

The CLI equivalents are `--target scalar-rv64gc`,
`--target rvv10-fixed:<bits>`, and
`--target rvv10-scalable:<minimum-bits>`. Add `--require-vector` with `-S` when
the build must fail unless at least one loop or straight-line SLP region is
emitted with real vector instructions. RVV VLEN values must be powers of two
from 128 through 65536 bits. `-O1` uses a vector-aware loop pipeline that
retains proven indexed accesses for vector planning while the default scalar
target keeps the existing cursor-strength-reduction pipeline. The current
executable RVV subset is deliberately narrow and fail-closed: canonical
zero-based signed-`<` i32 map
loops and independent straight-line i32 SLP packs, unit-stride global
loads/stores, e32/m1 arithmetic, and active-VL tail handling. Unsupported loop
or SLP shapes, ambiguous bindings, calls or early exits inside a loop, aliasing
that cannot be disproved, and unsupported target capabilities remain scalar
unless `--require-vector` requests an error.
