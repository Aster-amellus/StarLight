# StarLight IR Design

StarLight now uses an explicit IR pipeline for default assembly generation:

```text
AST -> typed HIR -> CFG MIR -> RISC-V lowering
```

The purpose of this split is correctness first: name resolution, typing,
constant evaluation, aggregate initialization, and ABI lowering should each
have one owner instead of being inferred inside the final assembly emitter.

## Current Baseline

The current compiler already has an end-to-end correctness baseline:

- language coverage: SysY integer and float scalar values, arrays, constants,
  functions, calls, control flow, short-circuit logic, and runtime I/O calls;
- initialization: shape-aware aggregate initialization and implicit zero-fill;
- target: RV64GC with hard-float ABI, linked by GCC 13.3 against the contest
  sysroot and run with `/usr/bin/qemu-riscv64 -L <sysroot>`;
- regression suite: `scripts/run-functional-all.sh` currently passes all
  functional cases with `passed=100 failed=0 skipped=0`.

This baseline is the oracle for later MIR pass and backend work. No optimizer
or lowering change is accepted unless this result remains true.

## Frontend AST Boundary

The parser AST is documented in `docs/frontend-ast.md`. It is the direct
structured syntax tree produced by `Parser::parse_program` and intentionally
does not perform semantic lowering.

AST owns source shape:

- declarations, functions, blocks, statements, expressions, and initializer
  lists;
- source names as strings;
- integer literal values and float literal spelling;
- parser-level syntax validation.

AST does not own final types, name resolution, const evaluation, cast
insertion, initializer normalization, CFG construction, or backend lowering.
Typed HIR starts at that boundary.

## Shared Types

Use one canonical type model across HIR, MIR, and backend lowering:

```text
Type = Void | I32 | F32 | Ptr { pointee: ScalarType }
ScalarType = I32 | F32
```

Mapping from frontend syntax:

- `int` lowers to `I32`.
- `float` lowers to `F32`.
- `void` is valid only as a function return type.
- array objects keep element type plus dimensions in symbol metadata.
- array parameters lower to pointer-like values; the first dimension is not a
  runtime length, and later dimensions are compile-time strides.

Use one constant representation:

```text
ConstValue = Int(i32) | Float(f32)
```

Rules:

- integer constants are truncated to `i32` when materialized;
- float constants are materialized as IEEE-754 single precision `f32`;
- hexadecimal float literals are parsed before HIR construction;
- implicit conversions are represented explicitly as casts after HIR typing.

## Typed HIR

Typed HIR is the semantic form of the parsed AST. It should keep structured
syntax but make all semantic decisions explicit.

HIR owns:

- global and local name resolution;
- lexical scopes and shadowing;
- function signatures, including runtime library signatures;
- const scalar evaluation;
- expression typing;
- insertion of explicit casts;
- array dimension evaluation;
- aggregate initializer normalization.

HIR must not own:

- register allocation;
- stack layout;
- target ABI register selection;
- instruction selection;
- CFG-level optimization.

Recommended HIR shape:

```text
HirProgram {
  globals: Vec<HirGlobal>,
  functions: Vec<HirFunction>,
}

HirFunction {
  symbol: SymbolId,
  ret: HirType,
  params: Vec<HirParam>,
  body: HirBlock,
}

HirExpr {
  ty: ValueType,
  kind: HirExprKind,
}
```

Important expression kinds:

- `Const(ConstValue)`
- `Place(HirPlace)`
- `Call { callee, args }`
- `Unary { op, expr }`
- `Binary { op, lhs, rhs }`
- `Cast { expr, to }`

HIR places should describe source-level memory locations:

```text
HirPlace { base: SymbolId, indices: Vec<HirExpr>, result: PlaceType }
```

The HIR builder must reject or diagnose:

- undefined names;
- assigning to const scalar bindings;
- using `void` as a value;
- wrong function argument count;
- non-scalar array indices;
- too many array indices.

The detailed first-version Typed HIR specification is in `docs/typed-hir.md`.
HIR is now part of the default assembly path:

```text
parse -> AST -> typed HIR -> CFG MIR -> RISC-V backend
```

The CLI can write HIR and MIR side-path artifacts:

```sh
compiler testcase.sy --emit-hir -o testcase.hir
compiler testcase.sy --emit-mir -o testcase.mir
compiler testcase.sy --emit-mir-asm -o testcase.s
```

The default assembly backend must continue to pass the full functional suite
after every MIR change.

## Aggregate Initialization

Aggregate initialization should be normalized before MIR.

For each array object, HIR should produce:

```text
NormalizedInit {
  element_ty: ScalarType,
  dims: Vec<usize>,
  elements: Vec<Option<HirExpr>>,
}
```

Rules:

- `elements.len() == product(dims)`.
- `None` means implicit zero-fill.
- nested brace lists advance by child aggregate size.
- scalar entries advance by one element.
- an empty list leaves all entries as `None`.
- const global initializers are converted to `Vec<ConstValue>` immediately.
- local runtime initializers keep `Option<HirExpr>` so MIR can emit stores only
  for explicit non-zero or dynamic values after zero-fill.

This keeps the already-fixed SysY/C initializer behavior out of the backend.

## CFG MIR

MIR is the first control-flow graph form. It is lower-level than HIR:

- no nested expressions;
- every temporary has a concrete type;
- each function is a list of basic blocks;
- each basic block has statements and exactly one terminator.

Recommended MIR shape:

```text
MirFunction {
  symbol: SymbolId,
  sig: FunctionSig,
  locals: Arena<LocalDecl>,
  blocks: Arena<BasicBlock>,
  entry: BasicBlockId,
}

BasicBlock {
  statements: Vec<Statement>,
  terminator: Terminator,
}
```

Core MIR concepts:

```text
Operand = Const(ConstValue) | Copy(Box<Place>) | Move(Box<Place>)
Place = Local(LocalId) | Global(SymbolId) | Deref(LocalId) | Index { base, index, stride }
Rvalue = Use(Operand) | Unary | Binary | Cast | AddressOf(Place) | Load(Place)
```

Statements:

- `Assign { place, rvalue }`
- `Store { address, value, ty }`
- `ZeroInit { place, elements, element }`

Terminators:

- `Goto(BlockId)`
- `SwitchBool { discr, false_target, true_target }`
- `Call { callee, args, destination, target }`
- `Return(Option<Operand>)`
- `Unreachable`

`break`, `continue`, `if`, `while`, and short-circuit operators are lowered to
explicit block edges. Function calls are MIR terminators so argument evaluation
and return destination are visible to later passes.

The complete first CFG MIR design contract is in `docs/cfg-mir.md`. That
document defines the intended module layout, IDs, locals, places, operands,
rvalues, statements, terminators, builder interface, dump interface, and
lowering rules.

## Backend Boundary

RISC-V lowering consumes MIR, not HIR or AST.

The RISC-V backend owns:

- mapping MIR types to integer or float register classes;
- RV64GC hard-float ABI assignment for arguments and returns;
- stack frame layout;
- local spill slots;
- global object emission;
- instruction selection.

The backend must not redo:

- name resolution;
- expression typing;
- implicit cast insertion;
- aggregate initializer shape handling;
- constant folding beyond target materialization.

The old direct AST assembly emitter has been removed. New backend work should
target MIR or later target-specific peephole emission.

## Module Layout

Keep this as a single Cargo package. Add logical modules under `src/`:

```text
src/hir/lib.rs
src/mir/lib.rs
src/codegen/mir_riscv.rs
```

If typed IDs or arenas become useful, add them under:

```text
src/collection.rs
```

Do not create workspace crates for the first IR migration.

Typed HIR is already organized as a directory module with `src/hir/lib.rs` as
its entry point:

```text
src/hir/lib.rs
src/hir/types.rs
src/hir/symbol.rs
src/hir/tree.rs
src/hir/builder.rs
src/hir/dump.rs
```

Do not use `mod.rs`.
