# 前端 AST 设计

前端 AST 是解析 SysY 源码的直接输出。它保留程序的结构化语法和
源码拼写，以供后续语义阶段仍需使用的内容。它有意不做类型检查也不做降级。

当前流水线为：

```text
source -> lexer tokens -> parser AST
AST -> typed HIR builder/dump
AST -> typed HIR -> CFG MIR -> LIR -> RV64GC backend
```

AST 是解析器/语义分析边界。默认汇编路径不再直接从 AST 降级。
`-O1` 会在 MIR 之后运行优化，并可能按函数选择 SSA-to-LIR 路径；
这不改变 AST 的纯语法职责。

## 模块布局

前端是现有单一 Cargo package 下的一个逻辑模块：

```text
src/
  lib.rs
  frontend.rs
  frontend/
    ast.rs
    lexer.rs
    parser.rs
```

`src/frontend.rs` 是模块入口点：

```rust
pub mod ast;
pub mod lexer;
pub mod parser;
```

这保持项目在标准的 `src/lib.rs` 加 `src/*.rs` 布局中，不使用 `mod.rs`。

## 职责

AST 拥有：

- 顶层声明和函数结构；
- 源码级块、语句、表达式和初始化列表的嵌套；
- 以字符串形式保留的源码名称；
- 浮点 token 的字面量拼写；
- 已解析的整型字面值；
- 解析器级语法错误。

AST 不得拥有：

- 名称解析；
- 超出语法结构的词法作用域验证；
- 最终表达式类型；
- 隐式转换；
- 常量求值；
- 数组初始化列表展平；
- 控制流图构建；
- 目标 ABI 或寄存器决策。

这些语义职责从类型化 HIR 开始。

## Parser 接口

解析器 API 刻意保持简洁：

```rust
pub struct Parser;

impl Parser {
    pub fn new(source: &str) -> Result<Self, CompileError>;
    pub fn parse_program(&mut self) -> Result<ast::Program, CompileError>;
}
```

解析器消费所有 token 直到 EOF。它对无效语法、不支持的 `void` 变量、
对非左值赋值、未终止的代码块以及从词法分析器传递过来的 token 级
词法错误返回 `CompileError`。

## Program 形态

根 AST 保持源码顺序：

```rust
pub struct Program {
    pub items: Vec<Item>,
}

pub enum Item {
    Decl(Decl),
    Function(Function),
}
```

顶层声明和函数在 AST 中不互相解析。重复定义、未定义名称和
函数签名检查是 HIR 构建器的职责。

## 类型

AST 类型枚举镜像源码关键字：

```rust
pub enum Type {
    Void,
    Int,
    Float,
}
```

此层的规则：

- `void` 允许在 `Function.ret` 中使用；
- `void` 变量被解析器拒绝；
- `int` 和 `float` 保留源码级拼写，后续映射为 HIR 的 `i32` 和 `f32`。

## 声明和初始化列表

声明完全按照解析时的分组：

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

AST 不求值维度，也不规范化初始化列表。示例：

- `int a[2][3]` 存储两个维度表达式；
- `int a[4] = {1, {2}, 3}` 保留嵌套大括号形状；
- 空初始化列表表示为 `Init::List(Vec::new())`。

HIR 将其降级为具体的数组形状和展平的行优先初始化列表。

## 函数和参数

函数保留其源码签名和结构化函数体：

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

数组参数对省略的第一维使用 `None`：

```text
int a[]        -> dims = [None]
int a[][4][5]  -> dims = [None, Some(4), Some(5)]
```

AST 不决定指针类型、跨步元数据或参数能否退化为指针。HIR 执行这些检查。

## 基本块和语句

基本块和语句是源码结构化的：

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

解析器通过先解析表达式来解决表达式语句和赋值之间的语法歧义。
如果后面跟着 `=`，则已解析的表达式必须是 `Expr::LValue`。

AST 不验证 `break` 或 `continue` 是否出现在循环内。
这属于 HIR/MIR 降级边界，一旦循环上下文显式化后处理。

## 表达式

表达式以树结构保留解析时的优先级：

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

运算符是源码级的：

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

表达式规则：

- `Expr::Float(String)` 保留 token 拼写，以便在语义降级时精确解释
  十六进制浮点字面量；
- 整型字面量首先解析为 `i64`，后续在 SysY 要求处具体化为 `i32`；
- 没有任何 AST 表达式具有最终类型；
- 短路运算符保持普通二元语法，直到 MIR 将其降级为基本块边。

## LValue

LValue 是名称加上索引表达式：

```rust
pub struct LValue {
    pub name: String,
    pub indices: Vec<Expr>,
}
```

AST 不知道名称是标量、数组、指针参数还是函数。
HIR 解析基符号并在应用索引后计算最终的 Place 类型。

## AST 到 HIR 降级

降级契约为：

```text
ast::Program         -> HirProgram
ast::Item::Decl      -> HirGlobal 或 HirDecl，取决于作用域
ast::Function        -> HirFunction 加上 FunctionSig 符号
ast::Param           -> Param 符号加上 ParamSig
ast::Block           -> 带有压入的词法作用域的 HirBlock
ast::Stmt            -> 带有类型子表达式的 HirStmt
ast::Expr            -> 带有 ValueType 的 HirExpr
ast::LValue          -> 带有 SymbolId 和 PlaceType 的 HirPlace
ast::Init            -> HirInit 或 GlobalInit
```

重要转换点：

- 源码名称变为 `SymbolId`；
- 源码 `Type` 变为 `HirType`、`ScalarType` 或 `ValueType`；
- 浮点字面量字符串变为 IEEE-754 单精度位模式；
- 隐式 SysY 转换变为显式 HIR 转换；
- 数组维度变为经检查的 `usize` 值；
- 聚合初始化列表变为 `NormalizedInit` 或 `GlobalInit`。

## 转储策略

当前计划中没有 AST 转储 CLI。AST 是实现边界，
而 HIR 和 MIR 转储是预期的审查产物。如果以后需要 AST 转储，
应仅作为解析器调试工具添加，而不应成为规范的语义输出。
