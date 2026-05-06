# StarLight IR Migration Status

The IR migration is complete for the default compiler path. The current public
assembly pipeline is:

```text
source -> AST -> typed HIR -> CFG MIR -> RV64GC assembly
```

The removed path was:

```text
source -> AST -> direct RV64GC assembly
```

`src/codegen/riscv.rs`, `--emit-ast-asm`, and `STARLIGHT_BACKEND=ast` are no
longer part of the project.

## Completed Milestones

## Step 1: Typed HIR Design And Data Structures

Typed HIR lives under:

```text
src/hir/lib.rs
src/hir/types.rs
src/hir/symbol.rs
src/hir/tree.rs
src/hir/builder.rs
src/hir/dump.rs
```

It owns semantic checks, symbol IDs, type information, explicit casts, const
evaluation, and normalized initializers.

## Step 2: AST To Typed HIR

`build_typed_hir(source)` parses source into AST and builds `HirProgram`.

The builder:

- installs SysY runtime signatures;
- collects user function signatures before lowering bodies;
- resolves names with lexical scopes;
- evaluates const scalars and array dimensions;
- inserts explicit scalar casts;
- normalizes aggregate initializers.

## Step 3: HIR Artifact Output

The CLI can emit stable HIR text:

```sh
compiler testcase.sy --emit-hir -o testcase.hir
```

Functional runners write `<case>.hir` beside generated assembly and real output
artifacts under `temp_result/`.

## Step 4: CFG MIR Design And Implementation

CFG MIR lives under:

```text
src/mir/lib.rs
src/mir/tree.rs
src/mir/builder.rs
src/mir/dump.rs
```

MIR owns explicit basic blocks, locals, places, operands, rvalues, statements,
and terminators. It lowers structured HIR control flow, including `if`,
`while`, `break`, `continue`, and short-circuit `&&` / `||`, into block edges.

## Step 5: MIR Artifact Output

The CLI can emit stable MIR text:

```sh
compiler testcase.sy --emit-mir -o testcase.mir
```

The dump lists globals, function locals, basic blocks, statements, and
terminators in deterministic order.

## Step 6: MIR To RV64GC Backend

Default assembly generation consumes MIR:

```sh
compiler testcase.sy -S -o testcase.s
```

The debug alias also consumes MIR:

```sh
compiler testcase.sy --emit-mir-asm -o testcase.s
```

Both modes use `codegen::mir_riscv::MirRiscvCodegen`.

Acceptance for the completed migration:

- generated assembly links with the contest GCC 13.3 RV64GC sysroot;
- `scripts/run-functional-all.sh` reports `passed=100 failed=0 skipped=0`;
- old AST assembly backend entry points are absent from CLI, scripts, and code.

## Current Validation Gate

Before changing IR or backend behavior, run:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
scripts/run-functional-all.sh temp_result/functional-all
```

Expected functional summary:

```text
SUMMARY passed=100 failed=0 skipped=0
```

## Next Phase: O1 Optimization

The next phase should add a real MIR pass pipeline, not another IR layer.

Recommended first module:

```text
src/mir/passes.rs
```

Recommended public entry:

```rust
pub trait MirPass {
    fn name(&self) -> &'static str;
    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError>;
}

pub fn run_o1_passes(program: &mut MirProgram) -> Result<(), CompileError>;
```

`CompileOptions.optimize` should select this pass pipeline between MIR
construction and RISC-V lowering:

```text
build_mir -> run_o1_passes -> MirRiscvCodegen
```

First low-risk passes:

- simplify empty blocks and redundant gotos;
- constant fold MIR integer rvalues;
- remove unreachable blocks;
- remove dead temporary assignments with no side effects.

Backend work should be target-specific and local, for example immediate-form
instruction selection and reducing stack traffic for obviously dead temps.

Do not add SSA, global register allocation, MemorySSA, or broad alias analysis
before the MIR pass pipeline and benchmark comparison are stable.
