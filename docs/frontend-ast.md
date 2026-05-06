# Frontend AST Design

The frontend AST is the direct output of parsing SysY source. It preserves the
program's structured syntax and source spelling where later semantic phases
still need it. It is intentionally not typed and not lowered.

The current pipeline is:

```text
source -> lexer tokens -> parser AST
AST -> typed HIR builder/dump
AST -> typed HIR -> CFG MIR -> RV64GC backend
```

The AST is the parser/semantic-analysis boundary. The default assembly path no
longer lowers directly from AST.

## Module Layout

The frontend is one logical module under the existing single Cargo package:

```text
src/
  lib.rs
  frontend.rs
  frontend/
    ast.rs
    lexer.rs
    parser.rs
```

`src/frontend.rs` is the module entry point:

```rust
pub mod ast;
pub mod lexer;
pub mod parser;
```

This keeps the project in the standard `src/lib.rs` plus `src/*.rs` layout and
does not use `mod.rs`.

## Ownership

The AST owns:

- top-level declaration and function structure;
- source-level block, statement, expression, and initializer nesting;
- source names as strings;
- literal spelling for float tokens;
- parsed integer literal values;
- parser-level syntax errors.

The AST must not own:

- name resolution;
- lexical scope validation beyond syntactic structure;
- final expression types;
- implicit casts;
- const evaluation;
- array initializer flattening;
- control-flow graph construction;
- target ABI or register decisions.

Those semantic responsibilities begin in typed HIR.

## Parser Interface

The parser API is deliberately small:

```rust
pub struct Parser;

impl Parser {
    pub fn new(source: &str) -> Result<Self, CompileError>;
    pub fn parse_program(&mut self) -> Result<ast::Program, CompileError>;
}
```

The parser consumes all tokens up to EOF. It returns `CompileError` for invalid
syntax, unsupported `void` variables, assignment to non-lvalues, unterminated
blocks, and token-level lexical errors passed through from the lexer.

## Program Shape

The root AST keeps source order:

```rust
pub struct Program {
    pub items: Vec<Item>,
}

pub enum Item {
    Decl(Decl),
    Function(Function),
}
```

Top-level declarations and functions are not resolved against each other in the
AST. Duplicate definitions, undefined names, and function signature checks are
HIR builder responsibilities.

## Types

The AST type enum mirrors source keywords:

```rust
pub enum Type {
    Void,
    Int,
    Float,
}
```

Rules at this layer:

- `void` is allowed in `Function.ret`;
- `void` variables are rejected by the parser;
- `int` and `float` keep source-level spelling and are mapped to HIR `i32` and
  `f32` later.

## Declarations And Initializers

Declarations are grouped exactly as parsed:

```rust
pub struct Decl {
    pub is_const: bool,
    pub ty: Type,
    pub defs: Vec<VarDef>,
}

pub struct VarDef {
    pub name: String,
    pub dims: Vec<Expr>,
    pub init: Option<Init>,
}

pub enum Init {
    Expr(Expr),
    List(Vec<Init>),
}
```

The AST does not evaluate dimensions or normalize initializer lists. Examples:

- `int a[2][3]` stores two dimension expressions;
- `int a[4] = {1, {2}, 3}` keeps the nested brace shape;
- empty initializer lists are represented as `Init::List(Vec::new())`.

HIR lowers this to concrete array shapes and flattened row-major initializers.

## Functions And Parameters

Functions keep their source signature and structured body:

```rust
pub struct Function {
    pub ret: Type,
    pub name: String,
    pub params: Vec<Param>,
    pub body: Block,
}

pub struct Param {
    pub ty: Type,
    pub name: String,
    pub dims: Vec<Option<Expr>>,
}
```

Array parameters use `None` for the omitted first dimension:

```text
int a[]        -> dims = [None]
int a[][4][5]  -> dims = [None, Some(4), Some(5)]
```

The AST does not decide pointer type, stride metadata, or whether an argument
can decay to a pointer. HIR performs those checks.

## Blocks And Statements

Blocks and statements are source-structured:

```rust
pub struct Block {
    pub items: Vec<BlockItem>,
}

pub enum BlockItem {
    Decl(Decl),
    Stmt(Stmt),
}

pub enum Stmt {
    Block(Block),
    Empty,
    Expr(Expr),
    Assign { target: LValue, value: Expr },
    If { cond: Expr, then_branch: Box<Stmt>, else_branch: Option<Box<Stmt>> },
    While { cond: Expr, body: Box<Stmt> },
    Break,
    Continue,
    Return(Option<Expr>),
}
```

The parser resolves the syntactic ambiguity between expression statements and
assignments by first parsing an expression. If `=` follows, the parsed
expression must be `Expr::LValue`.

The AST does not validate whether `break` or `continue` appears inside a loop.
That belongs to the HIR/MIR lowering boundary once loop context is explicit.

## Expressions

Expressions preserve parsed precedence as a tree:

```rust
pub enum Expr {
    Int(i64),
    Float(String),
    LValue(LValue),
    Call { name: String, args: Vec<Expr> },
    Unary { op: UnaryOp, expr: Box<Expr> },
    Binary { op: BinaryOp, left: Box<Expr>, right: Box<Expr> },
}
```

Operators are source-level:

```rust
pub enum UnaryOp {
    Pos,
    Neg,
    Not,
}

pub enum BinaryOp {
    Or,
    And,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Add,
    Sub,
    Mul,
    Div,
    Rem,
}
```

Expression rules:

- `Expr::Float(String)` keeps the token spelling so hexadecimal float literals
  can be interpreted exactly during semantic lowering;
- integer literals are parsed into `i64` first and later materialized as `i32`
  where SysY requires it;
- no AST expression has a final type;
- short-circuit operators remain ordinary binary syntax until MIR lowers them
  into block edges.

## LValues

LValues are name plus index expressions:

```rust
pub struct LValue {
    pub name: String,
    pub indices: Vec<Expr>,
}
```

The AST does not know whether the name is a scalar, array, pointer parameter, or
function. HIR resolves the base symbol and computes the final place type after
applying indices.

## AST To HIR Lowering

The lowering contract is:

```text
ast::Program         -> HirProgram
ast::Item::Decl      -> HirGlobal or HirDecl, depending on scope
ast::Function        -> HirFunction plus FunctionSig symbol
ast::Param           -> Param symbol plus ParamSig
ast::Block           -> HirBlock with pushed lexical scope
ast::Stmt            -> HirStmt with typed subexpressions
ast::Expr            -> HirExpr with ValueType
ast::LValue          -> HirPlace with SymbolId and PlaceType
ast::Init            -> HirInit or GlobalInit
```

Important conversion points:

- source names become `SymbolId`;
- source `Type` becomes `HirType`, `ScalarType`, or `ValueType`;
- float literal strings become IEEE-754 single-precision bits;
- implicit SysY conversions become explicit HIR casts;
- array dimensions become checked `usize` values;
- aggregate initializers become `NormalizedInit` or `GlobalInit`.

## Dump Policy

There is no AST dump CLI in the current plan. The AST is an implementation
boundary, while HIR and MIR dumps are intended review artifacts. If an AST dump
is needed later, it should be added only as a parser debugging tool and should
not become the canonical semantic output.
