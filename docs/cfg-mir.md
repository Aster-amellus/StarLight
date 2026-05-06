# CFG MIR Design

CFG MIR is StarLight's first explicit control-flow graph IR. It can be built
and dumped for inspection, and the default `-S` assembly path lowers through
MIR before RV64GC code generation.

The intended pipeline is:

```text
source -> AST -> typed HIR -> CFG MIR -> RISC-V lowering
```

## Goals

MIR exists to make control flow, evaluation order, temporaries, and memory
writes explicit before target lowering.

CFG MIR owns:

- basic block construction;
- explicit branch edges for `if`, `while`, `break`, and `continue`;
- short-circuit lowering for `&&` and `||`;
- expression flattening into typed locals and operands;
- call evaluation order and return destinations;
- local variable and temporary declarations;
- local aggregate zero-fill and explicit stores;
- the stable text format consumed by tests and review.

CFG MIR must not own:

- source name resolution;
- expression type inference;
- implicit cast insertion;
- array shape normalization;
- RISC-V ABI register assignment;
- stack frame layout;
- instruction selection;
- register allocation.

Those first four belong to HIR. The target-specific decisions belong to the
RISC-V backend.

## Module Layout

MIR is one logical module under the existing single Cargo package:

```text
src/
  lib.rs
  mir/
    lib.rs
    builder.rs
    dump.rs
    tree.rs
```

This mirrors the current HIR module style and avoids `mod.rs`. The root library
exposes it through `#[path = "mir/lib.rs"] pub mod mir;`.

## Type Model

MIR reuses HIR's canonical target-independent type model:

```rust
pub enum ScalarType {
    I32,
    F32,
}

pub enum MirType {
    Void,
    I32,
    F32,
    Pointer { pointee: ScalarType },
}
```

Arrays are not first-class MIR values. Array objects appear as local or global
allocations with element type and dimensions in declaration metadata. Places
and address operands describe indexing.

## IDs

MIR should use typed IDs from `src/collection.rs`:

```rust
pub type LocalId = Id<LocalDecl>;
pub type BasicBlockId = Id<BasicBlock>;
```

IDs are stable within one function. Dump output should print locals as `%0`,
`%1`, and blocks as `bb0`, `bb1` in allocation order.

## Program And Functions

MIR keeps globals separate from function bodies:

```rust
pub struct MirProgram {
    pub symbols: SymbolTable,
    pub globals: Vec<MirGlobal>,
    pub functions: Vec<MirFunction>,
}

pub struct MirGlobal {
    pub symbol: SymbolId,
    pub ty: MirObjectType,
    pub init: GlobalInit,
}

pub struct MirFunction {
    pub symbol: SymbolId,
    pub sig: FunctionSig,
    pub locals: Arena<LocalDecl>,
    pub blocks: Arena<BasicBlock>,
    pub entry: BasicBlockId,
}
```

Function signatures can reuse HIR `FunctionSig`. MIR lowering must not mutate
the HIR symbol table; it should copy or reference the symbol information it
needs.

## Locals

Every parameter, source local, compiler temporary, and optional return slot is a
local:

```rust
pub enum LocalKind {
    Param,
    Source,
    Temp,
    ReturnSlot,
}

pub struct LocalDecl {
    pub name: Option<String>,
    pub ty: MirType,
    pub object: Option<MirObjectType>,
    pub kind: LocalKind,
}

pub struct MirObjectType {
    pub element: ScalarType,
    pub dims: Vec<usize>,
}
```

Scalar locals have `object = None`. Array locals have pointer-like addressable
storage represented through `object = Some(...)`; their value type is not copied
as a scalar.

## Places

MIR places describe readable or writable storage:

```rust
pub enum Place {
    Local(LocalId),
    Global(SymbolId),
    Deref(LocalId),
    Index {
        base: Box<Place>,
        index: Operand,
        stride: usize,
        element: ScalarType,
    },
}
```

Rules:

- `Place::Local` may refer to a scalar, pointer, or aggregate object;
- `Place::Global` is addressable storage for global objects;
- `Place::Deref` uses a pointer-typed local as memory;
- `Index` is row-major and carries a compile-time stride in elements;
- address computation is target-independent at MIR level.

## Operands And Rvalues

Operands are already evaluated values:

```rust
pub enum Operand {
    Const(ConstValue),
    Copy(Box<Place>),
    Move(Box<Place>),
}
```

Rvalues compute a value or address:

```rust
pub enum Rvalue {
    Use(Operand),
    Unary {
        op: MirUnaryOp,
        arg: Operand,
    },
    Binary {
        op: MirBinaryOp,
        lhs: Operand,
        rhs: Operand,
    },
    Cast {
        arg: Operand,
        from: ScalarType,
        to: ScalarType,
    },
    AddressOf(Place),
    Load(Place),
}
```

Operators should be typed by their operands and destination. Ambiguous dump
names must carry suffixes such as `add.i32`, `add.f32`, and `cast.i32.f32`.

## Statements

Statements have no control-flow edge:

```rust
pub enum Statement {
    Assign {
        place: Place,
        rvalue: Rvalue,
    },
    Store {
        address: Operand,
        value: Operand,
        ty: ScalarType,
    },
    ZeroInit {
        place: Place,
        elements: usize,
        element: ScalarType,
    },
}
```

Use `Assign` for locals and direct places when the destination is known. Use
`Store` when lowering through computed addresses is clearer for the backend.
The first MIR implementation can keep both forms and simplify once RISC-V
lowering exposes the cleaner boundary.

## Terminators

Every basic block ends with exactly one terminator:

```rust
pub struct BasicBlock {
    pub statements: Vec<Statement>,
    pub terminator: Terminator,
}

pub enum Terminator {
    Goto(BasicBlockId),
    SwitchBool {
        discr: Operand,
        false_target: BasicBlockId,
        true_target: BasicBlockId,
    },
    Call {
        callee: SymbolId,
        args: Vec<Operand>,
        destination: Option<Place>,
        target: BasicBlockId,
    },
    Return(Option<Operand>),
    Unreachable,
}
```

Function calls are terminators so the backend sees the full ABI boundary and
the successor block in one node.

`SwitchBool` branches on SysY truth values. HIR does not lower `f32` conditions
as integer casts; MIR lowering must create compare-against-zero operands before
using `SwitchBool`.

## Builder Interface

The lowering API should be explicit:

```rust
pub struct MirBuilder;

impl MirBuilder {
    pub fn new() -> Self;
    pub fn build(self, hir: &HirProgram) -> Result<MirProgram, CompileError>;
}

pub trait LowerHirToMir {
    fn lower_to_mir(&self) -> Result<MirProgram, CompileError>;
}
```

Dumping should be a separate interface:

```rust
pub trait MirDump {
    fn dump_mir(&self, out: &mut String);
}

pub fn dump_mir(program: &MirProgram) -> String;
```

Simple MIR passes can share a later trait:

```rust
pub trait MirPass {
    fn name(&self) -> &'static str;
    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError>;
}
```

Do not add pass infrastructure until at least one real MIR pass exists. The
first pass module should live beside the builder and dump modules, for example
`src/mir/passes.rs`, and should keep target-independent cleanup separate from
RISC-V peephole emission.

## Lowering Rules

HIR statements lower as follows:

```text
HirStmt::Block      -> nested declaration lowering in current function context
HirStmt::Empty      -> no statements
HirStmt::Expr       -> lower expression and discard operand
HirStmt::Assign     -> lower target place, lower value, assign/store
HirStmt::If         -> condition block plus then/else/join blocks
HirStmt::While      -> head/body/exit blocks
HirStmt::Break      -> goto innermost loop exit
HirStmt::Continue   -> goto innermost loop head
HirStmt::Return     -> lower return operand, Return
```

HIR expressions lower as follows:

```text
Const               -> Operand::Const
Place scalar        -> Operand::Copy(place)
Place array/pointer -> AddressOf(place) into temp when needed
Unary/Binary/Cast   -> lower operands, assign rvalue to temp
Call                -> lower args, Terminator::Call, optional temp destination
```

Short-circuit `&&` and `||` must lower to blocks, not eager binary operations.

## Initializers

HIR has already normalized aggregate initializers. MIR should lower local array
initialization as:

```text
zero_init place, element_count
store explicit non-zero or dynamic initializer elements
```

Global initializer words stay outside function MIR and are emitted as global
data by the backend.

## Backend Boundary

The RISC-V backend consumes MIR after this phase. It should be able to answer
all target-specific questions without consulting AST:

- which local needs stack storage;
- which value is integer or float;
- where calls happen;
- which operands are passed to calls;
- which block labels are branch targets;
- which globals need data emission.

The backend may still consult symbol names for labels and external runtime
calls, but it must not redo semantic checks.

## Current Acceptance

The current MIR implementation includes data structures, HIR lowering, dumps,
and default RISC-V lowering. It is accepted when:

- MIR builds for every `Test_Cases/functional/*.sy`;
- selected MIR snapshots cover scalar expressions, arrays, calls, loops, and
  short-circuit logic;
- `compiler testcase.sy --emit-mir -o testcase.mir` writes deterministic text;
- `compiler testcase.sy -S -o testcase.s` writes MIR backend assembly;
- `scripts/run-functional-all.sh` still reports the established passing
  functional summary.
