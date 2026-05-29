# 类型化 HIR 设计

类型化 HIR 是 StarLight 解析后的第一个语义 IR。它保持源程序的结构化，
但在任何控制流或后端降级发生之前，将名称解析、类型检查、转换、
常量、数组形状和初始化布局显式化。

类型化 HIR 现在既是可转储的产物，也是默认汇编路径的语义输入：

```text
parse -> AST -> typed HIR check/dump
parse -> AST -> typed HIR -> CFG MIR -> SSA -> LIR -> RISC-V backend
```

旧的 AST 直出汇编后端已删除，因此 `compile_to_asm` 通过 HIR、MIR、
SSA 和 LIR 降级。`-O1` 会在 MIR 后运行优化，并在 SSA/LIR 上继续做
标量和后端前清理。

## 模块布局

类型化 HIR 是现有单一 Cargo package 下的一个逻辑模块：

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

`src/hir/lib.rs` 是 HIR 模块入口点。不要使用 `mod.rs`，
并且在此阶段不要将 HIR 拆分为独立的 Cargo crate。

根库通过以下方式暴露 HIR：

```rust
pub mod collection;

#[path = "hir/lib.rs"]
pub mod hir;

pub fn build_typed_hir(source: &str) -> Result<hir::HirProgram, CompileError>;
pub fn compile_to_hir_dump(source: &str) -> Result<String, CompileError>;
```

## 职责

类型化 HIR 拥有：

- 全局、函数、运行时、参数和局部名称解析；
- 词法作用域和名称遮蔽；
- 函数签名和参数检查；
- 表达式类型检查和显式转换插入；
- 常量标量求值；
- 数组维度求值；
- 聚合初始化规范化；
- 用于审查和测试的稳定文本转储。

类型化 HIR 不拥有：

- CFG 构建；
- CFG 优化；
- SSA 构造和 phi copy 降级；
- 寄存器分配；
- 栈布局；
- ABI 寄存器分配；
- 指令选择；
- 目标特定窥孔优化。

这些后续职责属于 MIR、SSA/LIR 和 RISC-V 后端。

## AST 到 HIR 降级

HIR 从 `frontend::ast::Program` 构建，在解析成功之后。AST
保留源码结构；HIR 将该结构解析为语义对象。

降级映射：

```text
ast::Program         -> HirProgram
ast::Item::Decl      -> HirGlobal 或 HirDecl，按作用域选择
ast::Function        -> HirFunction 和一个 Function 符号
ast::Param           -> Param 符号加上 ParamSig
ast::Block           -> 带词法作用域的 HirBlock
ast::Stmt            -> 带类型子节点的 HirStmt
ast::Expr            -> 带 ValueType 的 HirExpr
ast::LValue          -> 带 SymbolId 和 PlaceType 的 HirPlace
ast::Init            -> HirInit 或 GlobalInit
```

降级过程中的重要语义变化：

- 源码名称变为稳定的 `SymbolId` 值；
- 源码 `int`、`float` 和 `void` 变为 HIR 标量、值和函数返回类型；
- 运行时库函数在用户符号之前插入；
- `starttime()` 和 `stoptime()` 调用获得竞赛运行时使用的隐式 `i32:0` 参数；
- 整型字面量具体化时变为 `i32` 值；
- 浮点字面量拼写变为单精度 IEEE-754 位模式；
- 隐式数值转换变为显式 `Cast` 节点；
- 数组维度变为经检查的 `usize` 值；
- 聚合初始化列表变为规范化的行优先条目。

参见 `docs/frontend-ast.md` 了解解析器 AST 边界，
`docs/compiler-architecture.md` 了解完整的流水线上下文。

## 类型模型

HIR 使用目标无关的 SysY 值类型：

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

规则：

- `int` 映射为 `i32`。
- `float` 映射为 `f32`。
- `void` 仅作为函数返回类型有效。
- 数组对象由符号上的 `ArrayType` 表示。
- 数组参数是类指针值；第一维被省略，后续维度保留为跨步元数据。
- 数组退化在调用参数类型检查中是显式的：具有剩余数组秩的位置可以
  传递给指针参数。

常量使用对转储稳定的表示：

```rust
pub enum ConstValue {
    I32(i32),
    F32(u32),
}
```

`F32` 存储 IEEE-754 位模式。转储将其输出为 `f32:0x<8位十六进制>`
以避免十进制格式化偏差。

## 符号

所有命名实体获得稳定的 `SymbolId`。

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

构建器拥有一个作用域栈。全局作用域包含运行时函数、用户函数声明
和全局变量。每个函数创建一个参数作用域和嵌套的块作用域。
在同一作用域中重复使用名称是错误；遮蔽外部作用域是允许的。

## HIR 树

Program 持有符号和结构化声明：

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

语句保持源码结构化：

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

表达式始终携带其最终类型：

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

Place 描述源码级内存位置：

```rust
pub struct HirPlace {
    pub base: SymbolId,
    pub indices: Vec<HirExpr>,
    pub result: PlaceType,
}
```

`PlaceType` 表示一个位置是标量元素、仍为聚合的数组对象还是类指针的数组参数。

## 转换和运算符规则

对于算术和比较：

- 如果任一操作数是 `f32`，两个操作数都转换为 `f32`；
- 否则两个操作数都是 `i32`；
- `%` 仅对 `i32` 有效；
- 比较结果为 `i32`；
- 逻辑 `&&`、`||` 和 `!` 结果为 `i32`；
- `void` 不能参与任何值表达式。

隐式 SysY 转换表示为：

```rust
HirExprKind::Cast { expr, to }
```

控制流的真值转换不作为整型转换表示，因为 `f32 -> bool` 不同于
`fcvt.w.s`；MIR 降级将把标量条件降级为带类型的与零比较逻辑。

## 初始化列表

数组初始化列表在 MIR 之前规范化：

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

规则：

- `elements.len() == product(dims)`；
- `None` 表示隐式零填充；
- 标量初始器条目前进一个元素；
- 嵌套初始器列表按子聚合大小前进；
- 空列表将所有条目设为 `None`；
- 全局初始器必须能常量求值为字值；
- 局部初始器保留带类型的 `HirExpr` 条目供后续运行时降级。

## Builder 接口

公开的构建器 API 为：

```rust
pub struct HirBuilder;

impl HirBuilder {
    pub fn new() -> Self;
    pub fn build(self, ast: &frontend::ast::Program) -> Result<HirProgram, CompileError>;
}

pub fn build_typed_hir(ast: &frontend::ast::Program) -> Result<HirProgram, CompileError>;
```

有用的 trait：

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

## 运行时函数

HIR 构建器在用户代码之前安装 SysY 运行时签名：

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

源码中对 `starttime()` 和 `stoptime()` 的调用在 HIR 中被重写为
带有隐式 `i32:0` 参数的调用，以匹配当前后端行为。

## 转储格式

HIR 转储是确定性的 ASCII 文本，不使用 Rust `Debug` 输出。

CLI 可直接写入 HIR：

```sh
compiler testcase.sy --emit-hir -o testcase.hir
```

功能性运行器也会在生成的汇编和实际输出对比产物旁边放置 HIR 转储：

```text
temp_result/docker-functional-all/<case>/<case>.hir
temp_result/docker-functional-all/<case>/<case>.s
temp_result/docker-functional-all/<case>/expected.out
temp_result/docker-functional-all/<case>/actual.out
temp_result/docker-functional-all/<case>/diff.txt
```

`--emit-hir` 与 `-S` 互斥。`-O1` 为 CLI 兼容性而接受，
但对 HIR 转储无影响。

示例：

```text
hir module

global const n: i32 = i32:4
global var a: [i32; 4] = [i32:1, zero, zero, i32:4]

fn main() -> i32 {
  let x: f32 = cast<i32 -> f32>(i32:2): f32
  return cast<f32 -> i32>(x): i32
}
```

约定：

- 尽可能输出源码名称；
- 表达式输出在语句边界包含最终类型；
- 转换是显式的；
- 展平的数组初始化列表对隐式零填充输出 `zero`；
- 浮点常量输出为位模式；
- 符号迭代遵循插入顺序，而非映射顺序。

## 诊断

首个实现复用 `CompileError`。由于当前 AST 未为每个节点附加源码位置，
HIR 诊断可能没有位置信息。构建器必须诊断：

- 同一作用域中的重复定义；
- 未定义的名称；
- 对 const 标量绑定赋值；
- 表达式或参数中的 void 值；
- 函数参数数量错误；
- 无效的标量转换；
- 非标量数组索引；
- 数组索引过多；
- 非正数数组维度；
- 非常量全局初始化列表。

带源码位置的 HIR 诊断可在 AST 节点携带源码位置后添加。
