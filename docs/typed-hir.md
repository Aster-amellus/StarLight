# Typed HIR Design

Typed HIR is StarLight's first semantic IR after parsing. It keeps the source
program structured, but makes name resolution, typing, casts, constants, array
shapes, and initializer layout explicit before any control-flow or backend
lowering happens.

Typed HIR is now both a dumpable artifact and the semantic input for the
default assembly path:

```text
parse -> AST -> typed HIR check/dump
parse -> AST -> typed HIR -> CFG MIR -> RISC-V backend
```

The old direct AST assembly backend has been removed, so `compile_to_asm`
lowers through HIR and MIR.

## Module Layout

Typed HIR is one logical module under the existing single Cargo package:

```text
src/
  lib.rs
  collection.rs
  hir/
    lib.rs
    types.rs
    symbol.rs
    tree.rs
    builder.rs
    dump.rs
```

`src/hir/lib.rs` is the HIR module entry point. Do not use `mod.rs`, and do not
split HIR into a separate Cargo crate for this phase.

The root library exposes HIR through:

```rust
pub mod collection;

#[path = "hir/lib.rs"]
pub mod hir;

pub fn build_typed_hir(source: &str) -> Result<hir::HirProgram, CompileError>;
pub fn compile_to_hir_dump(source: &str) -> Result<String, CompileError>;
```

## Responsibilities

Typed HIR owns:

- global, function, runtime, parameter, and local name resolution;
- lexical scopes and shadowing;
- function signatures and argument checking;
- expression type checking and explicit cast insertion;
- const scalar evaluation;
- array dimension evaluation;
- aggregate initializer normalization;
- stable text dumps for review and tests.

Typed HIR does not own:

- CFG construction;
- register allocation;
- stack layout;
- ABI register assignment;
- instruction selection;
- target-specific peephole optimization.

Those later responsibilities belong to MIR and the RISC-V backend.

## AST To HIR Lowering

HIR is built from `frontend::ast::Program` after parsing succeeds. The AST
keeps source structure; HIR resolves that structure into semantic objects.

Lowering map:

```text
ast::Program         -> HirProgram
ast::Item::Decl      -> HirGlobal or HirDecl, selected by scope
ast::Function        -> HirFunction and a Function symbol
ast::Param           -> Param symbol plus ParamSig
ast::Block           -> HirBlock with lexical scope
ast::Stmt            -> HirStmt with typed children
ast::Expr            -> HirExpr with ValueType
ast::LValue          -> HirPlace with SymbolId and PlaceType
ast::Init            -> HirInit or GlobalInit
```

Important semantic changes during lowering:

- source names become stable `SymbolId` values;
- source `int`, `float`, and `void` become HIR scalar, value, and function
  return types;
- runtime library functions are inserted before user symbols;
- `starttime()` and `stoptime()` calls gain the implicit `i32:0` argument used
  by the contest runtime;
- integer literals become `i32` values when materialized;
- float literal spelling becomes single-precision IEEE-754 bits;
- implicit numeric conversions become explicit `Cast` nodes;
- array dimensions become checked `usize` values;
- aggregate initializer lists become normalized row-major entries.

See `docs/frontend-ast.md` for the parser AST boundary and
`docs/compiler-architecture.md` for the full pipeline context.

## Type Model

HIR uses target-independent SysY value types:

```rust
pub enum ScalarType {
    I32,
    F32,
}

pub enum HirType {
    Void,
    I32,
    F32,
    Pointer { pointee: ScalarType },
}

pub enum ValueType {
    Void,
    Scalar(ScalarType),
    Pointer { pointee: ScalarType },
}

pub struct ArrayType {
    pub element: ScalarType,
    pub dims: Vec<usize>,
}
```

Rules:

- `int` maps to `i32`.
- `float` maps to `f32`.
- `void` is valid only as a function return type.
- array objects are represented by `ArrayType` on the symbol.
- array parameters are pointer-like values; the first dimension is omitted and
  later dimensions remain as stride metadata.
- array decay is explicit in call argument typing: a place with remaining array
  rank can be passed to a pointer parameter.

Constants use a representation that is stable for dumps:

```rust
pub enum ConstValue {
    I32(i32),
    F32(u32),
}
```

`F32` stores the IEEE-754 bit pattern. Dumps print it as `f32:0x<8 hex>` to
avoid decimal formatting drift.

## Symbols

All named entities receive a stable `SymbolId`.

```rust
pub enum SymbolKind {
    ConstScalar,
    GlobalObject,
    LocalObject,
    Param,
    Function,
    RuntimeFunction,
}

pub struct Symbol {
    pub id: SymbolId,
    pub name: String,
    pub kind: SymbolKind,
    pub ty: HirType,
    pub array: Option<ArrayType>,
    pub is_const: bool,
    pub const_value: Option<ConstValue>,
    pub signature: Option<FunctionSig>,
}

pub struct FunctionSig {
    pub ret: HirType,
    pub params: Vec<ParamSig>,
}

pub struct ParamSig {
    pub ty: HirType,
    pub array: Option<ArrayType>,
}
```

The builder owns a scope stack. The global scope contains runtime functions,
user function declarations, and globals. Each function creates a parameter scope
and nested block scopes. Reusing a name in the same scope is an error; shadowing
an outer scope is allowed.

## HIR Tree

The program keeps symbols and structured declarations:

```rust
pub struct HirProgram {
    pub symbols: SymbolTable,
    pub globals: Vec<HirGlobal>,
    pub functions: Vec<HirFunction>,
}

pub struct HirFunction {
    pub symbol: SymbolId,
    pub ret: HirType,
    pub params: Vec<HirParam>,
    pub body: HirBlock,
}

pub struct HirBlock {
    pub items: Vec<HirBlockItem>,
}
```

Statements remain source-structured:

```rust
pub enum HirStmt {
    Block(HirBlock),
    Empty,
    Expr(HirExpr),
    Assign { target: HirPlace, value: HirExpr },
    If { cond: HirExpr, then_branch: Box<HirStmt>, else_branch: Option<Box<HirStmt>> },
    While { cond: HirExpr, body: Box<HirStmt> },
    Break,
    Continue,
    Return(Option<HirExpr>),
}
```

Expressions always carry their final type:

```rust
pub struct HirExpr {
    pub ty: ValueType,
    pub kind: HirExprKind,
}

pub enum HirExprKind {
    Const(ConstValue),
    Place(HirPlace),
    Call { callee: SymbolId, args: Vec<HirExpr> },
    Unary { op: HirUnaryOp, expr: Box<HirExpr> },
    Binary { op: HirBinaryOp, lhs: Box<HirExpr>, rhs: Box<HirExpr> },
    Cast { expr: Box<HirExpr>, to: ScalarType },
}
```

A place describes a source-level memory location:

```rust
pub struct HirPlace {
    pub base: SymbolId,
    pub indices: Vec<HirExpr>,
    pub result: PlaceType,
}
```

`PlaceType` tells whether a place denotes a scalar element, a still-aggregate
array object, or a pointer-like array parameter.

## Cast and Operator Rules

For arithmetic and comparison:

- if either operand is `f32`, both operands are converted to `f32`;
- otherwise both operands are `i32`;
- `%` is only valid for `i32`;
- comparison results are `i32`;
- logical `&&`, `||`, and `!` results are `i32`;
- `void` cannot participate in any value expression.

Implicit SysY conversions are represented as:

```rust
HirExprKind::Cast { expr, to }
```

Truth conversion for control flow is not represented as an integer cast because
`f32 -> bool` is not the same as `fcvt.w.s`; MIR lowering will lower scalar
conditions to typed compare-against-zero logic.

## Initializers

Array initializers are normalized before MIR:

```rust
pub struct NormalizedInit {
    pub element: ScalarType,
    pub dims: Vec<usize>,
    pub elements: Vec<Option<HirExpr>>,
}

pub enum GlobalInit {
    Zero,
    ConstWords(Vec<u32>),
}
```

Rules:

- `elements.len() == product(dims)`;
- `None` means implicit zero-fill;
- scalar initializer entries advance by one element;
- nested initializer lists advance by the child aggregate size;
- an empty list leaves all entries as `None`;
- global initializers must const-evaluate to words;
- local initializers keep typed `HirExpr` entries for runtime lowering later.

## Builder Interface

The public builder API is:

```rust
pub struct HirBuilder;

impl HirBuilder {
    pub fn new() -> Self;
    pub fn build(self, ast: &frontend::ast::Program) -> Result<HirProgram, CompileError>;
}

pub fn build_typed_hir(ast: &frontend::ast::Program) -> Result<HirProgram, CompileError>;
```

Useful traits:

```rust
pub trait TypeOf {
    fn value_type(&self) -> ValueType;
}

pub trait SymbolLookup {
    fn resolve(&self, name: &str) -> Option<SymbolId>;
}

pub trait HirDump {
    fn dump_hir(&self, out: &mut String);
}
```

## Runtime Functions

The HIR builder installs SysY runtime signatures before user code:

```text
getint() -> i32
getch() -> i32
getfloat() -> f32
getarray(*i32) -> i32
getfarray(*f32) -> i32
putint(i32) -> i32
putch(i32) -> i32
putfloat(f32) -> i32
putarray(i32, *i32) -> i32
putfarray(i32, *f32) -> i32
starttime(i32) -> void
stoptime(i32) -> void
```

Source calls to `starttime()` and `stoptime()` are rewritten in HIR as calls
with an implicit `i32:0` argument to match the current backend behavior.

## Dump Format

HIR dumps are deterministic ASCII text and do not use Rust `Debug` output.

The CLI can write HIR directly:

```sh
compiler testcase.sy --emit-hir -o testcase.hir
```

The functional runners also place HIR dumps beside generated assembly and real
output comparison artifacts:

```text
temp_result/functional-all/<case>/<case>.hir
temp_result/functional-all/<case>/<case>.s
temp_result/functional-all/<case>/expected.out
temp_result/functional-all/<case>/actual.out
temp_result/functional-all/<case>/diff.txt
```

`--emit-hir` is mutually exclusive with `-S`. `-O1` is accepted for CLI
compatibility but has no effect on the HIR dump.

Example:

```text
hir module

global const n: i32 = i32:4
global var a: [i32; 4] = [i32:1, zero, zero, i32:4]

fn main() -> i32 {
  let x: f32 = cast<i32 -> f32>(i32:2): f32
  return cast<f32 -> i32>(x): i32
}
```

Conventions:

- source names are printed where available;
- expression output includes final type at statement boundaries;
- casts are explicit;
- flattened array initializers print `zero` for implicit zero-fill;
- float constants print as bit patterns;
- symbol iteration follows insertion order, not map order.

## Diagnostics

The first implementation reuses `CompileError`. Because the current AST does
not attach spans to every node, HIR diagnostics may be spanless. The builder
must diagnose:

- duplicate definitions in the same scope;
- undefined names;
- assignment to const scalar bindings;
- void values in expressions or arguments;
- wrong function argument count;
- invalid scalar conversions;
- non-scalar array indices;
- too many array indices;
- non-positive array dimensions;
- non-constant global initializers.

Span-rich HIR diagnostics can be added after AST nodes carry source spans.
