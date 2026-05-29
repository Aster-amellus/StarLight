# CFG MIR 设计

CFG MIR 是 StarLight 的第一个显式控制流图 IR。它可以被构建并转储以供检查，
默认的 `-S` 汇编路径在 RV64GC 代码生成之前通过 MIR 降级。

当前流水线是：

```text
source -> AST -> typed HIR -> CFG MIR -> MirSSA -> LIR -> RISC-V lowering
```

`-O1` 会先运行 MIR 目标无关优化，再构造 SSA、执行 SSA cleanup、降到
LIR 并运行 LIR cleanup。MIR 不再直接发射汇编，也不再保留 direct
MIR-to-LIR 候选路径。

## 目标

MIR 的存在是为了在目标降级之前将控制流、求值顺序、临时变量和
内存写入显式化。

CFG MIR 拥有：

- 基本块构建；
- `if`、`while`、`break` 和 `continue` 的显式分支边；
- `&&` 和 `||` 的短路降级；
- 将表达式展平为带类型的局部变量和操作数；
- 调用求值顺序和返回目标；
- 局部变量和临时变量声明；
- 局部聚合零填充和显式存储；
- 内部优化可插入目标无关的整型 `bitand`、`shl`、`shr` 右值，用于
  strength reduction；这些 op 不对应 SysY 源码语法；
- 用于测试和审查的稳定文本格式。

CFG MIR 不得拥有：

- 源码名称解析；
- 表达式类型推断；
- 隐式转换插入；
- 数组形状规范化；
- RISC-V ABI 寄存器分配；
- 栈帧布局；
- 指令选择；
- 寄存器分配。

前四项属于 HIR。目标特定决策属于 RISC-V 后端。

## 模块布局

MIR 是现有单一 Cargo package 下的一个逻辑模块：

```text
src/
  lib.rs
  mir/
    lib.rs
    analysis/lib.rs
    builder.rs
    dump.rs
    passes/lib.rs
    tree.rs
```

这与当前 HIR 模块风格一致，且避免使用 `mod.rs`。根库通过
`#[path = "mir/lib.rs"] pub mod mir;` 暴露它。

## 类型模型

MIR 复用 HIR 的规范化、目标无关类型模型：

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

数组不是一等 MIR 值。数组对象以局部或全局分配的形式出现，
在声明元数据中带有元素类型和维度。位置和地址操作数描述索引。

## ID

MIR 应使用 `src/collection.rs` 中的类型化 ID：

```rust
pub type LocalId = Id<LocalDecl>;
pub type BasicBlockId = Id<BasicBlock>;
```

ID 在一个函数内是稳定的。转储输出应按分配顺序将局部变量输出为
`%0`、`%1`，将基本块输出为 `bb0`、`bb1`。

## Program 和 Function

MIR 将全局变量与函数体分离：

```rust
pub struct MirProgram {
    pub symbols: SymbolTable,
    pub globals: Vec<MirGlobal>,
    pub functions: Vec<MirFunction>,
}

pub struct MirGlobal {
    pub symbol: SymbolId,
    pub ty: MirType,
    pub object: Option<MirObjectType>,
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

函数签名可复用 HIR 的 `FunctionSig`。MIR 降级不得修改 HIR 符号表；
它应复制或引用所需的符号信息。

## 局部变量

每个参数、源码局部变量、编译器临时变量和可选的返回槽都是局部变量：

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

标量局部变量 `object = None`。数组局部变量通过 `object = Some(...)`
表示为类指针的可寻址存储；它们的值类型不作为标量复制。

## Place

MIR Place 描述可读或可写的存储位置：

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

规则：

- `Place::Local` 可引用标量、指针或聚合对象；
- `Place::Global` 是全局对象的可寻址存储；
- `Place::Deref` 将指针类型局部变量用作内存；
- `Index` 按行优先排列，携带编译时跨步（以元素计）；
- 地址计算在 MIR 层面是目标无关的。

## Operand 和 Rvalue

Operand 是已求值的值：

```rust
pub enum Operand {
    Const(ConstValue),
    Copy(Box<Place>),
    Move(Box<Place>),
}
```

Rvalue 计算值或地址：

```rust
pub enum Rvalue {
    Use(Operand),
    Unary {
        op: MirUnaryOp,
        arg: Operand,
        ty: ScalarType,
    },
    Binary {
        op: MirBinaryOp,
        lhs: Operand,
        rhs: Operand,
        ty: ScalarType,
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

运算符应按其操作数和目标带类型标记。歧义转储名称必须带后缀，
例如 `add.i32`、`add.f32` 和 `cast.i32.f32`。

## Statement

语句没有控制流边：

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

当目标已知时，对局部变量和直接位置使用 `Assign`。当通过计算地址降级
对后端更清晰时使用 `Store`。首个 MIR 实现可保留两种形式，
待 RISC-V 降级暴露更清晰的边界后再简化。

## Terminator

每个基本块恰好以一个终结指令结束：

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

函数调用是终结指令，以便后端在一个节点中看到完整的 ABI 边界
和后续基本块。

`SwitchBool` 按 SysY 真值分支。HIR 不将 `f32` 条件作为整型转换降级；
MIR 降级必须在使用 `SwitchBool` 之前创建与零比较的操作数。

## Builder 接口

降级 API 是显式的：

```rust
pub struct MirBuilder;

impl MirBuilder {
    pub fn new() -> Self;
    pub fn build(self, hir: &HirProgram) -> Result<MirProgram, CompileError>;
}

pub fn build_mir(hir: &HirProgram) -> Result<MirProgram, CompileError>;
```

转储应是独立的接口：

```rust
pub trait MirDump {
    fn dump_mir(&self, out: &mut String);
}

pub fn dump_mir(program: &MirProgram) -> String;
```

MIR pass 基础设施已经存在于 `src/mir/passes/`：

```rust
pub trait MirPass {
    fn info(&self) -> PassInfo;
    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError>;
    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError>;
}

pub fn run_o1_passes(program: &mut MirProgram) -> Result<(), CompileError>;
```

`run_o1_passes` 只应包含目标无关或明确 MIR 级的优化。RISC-V 指令选择、
寄存器分配、frame layout 和后端 peephole 仍属于 LIR/RISC-V 后端。

## 降级规则

HIR 语句降级如下：

```text
HirStmt::Block      -> 当前函数上下文中的嵌套声明降级
HirStmt::Empty      -> 无语句
HirStmt::Expr       -> 降级表达式并丢弃操作数
HirStmt::Assign     -> 降级目标位置，降级值，assign/store
HirStmt::If         -> 条件块加上 then/else/join 块
HirStmt::While      -> head/body/exit 块
HirStmt::Break      -> goto 最内层循环出口
HirStmt::Continue   -> goto 最内层循环头部
HirStmt::Return     -> 降级返回值，Return
```

HIR 表达式降级如下：

```text
Const               -> Operand::Const
Place scalar        -> Operand::Copy(place)
Place array/pointer -> AddressOf(place) 到临时变量（需要时）
Unary/Binary/Cast   -> 降级操作数，将 rvalue 赋给临时变量
Call                -> 降级参数，Terminator::Call，可选的临时变量目标
```

短路 `&&` 和 `||` 必须降级为基本块，而非急切的二元运算。

## Initializer

HIR 已经规范化了聚合初始器。MIR 应将局部数组初始化降级为：

```text
zero_init place, element_count
为显式的非零或动态初始器元素发出 store
```

全局初始器字值在函数 MIR 之外，由后端作为全局数据发射。

## LIR/后端边界

默认 RISC-V 后端在此阶段之后消费 LIR，而不是直接消费 MIR。MIR 应能在
不查阅 AST 的情况下回答所有目标无关问题，LIR 再把标量 vreg、frame
object、call、branch 和 machine-shaped place 显式化：

- 哪些局部变量需要栈存储；
- 哪些值是整型或浮点型；
- 调用发生在哪里；
- 哪些操作数被传递给调用；
- 哪些块标签是分支目标；
- 哪些全局变量需要数据发射。

LIR/RISC-V 后端仍可查阅符号名称用于标签和外部运行时调用，
但不得重做语义检查。

## 当前验收标准

当前 MIR 实现包括数据结构、HIR 降级、转储、MIR O1 pass 入口以及
默认 LIR 降级。验收条件：

- MIR 可为每个 `Test_Cases/functional/*.sy` 构建；
- 选定的 MIR 快照覆盖标量表达式、数组、调用、循环和短路逻辑；
- `compiler testcase.sy --emit-mir -o testcase.mir` 写入确定性文本；
- `compiler testcase.sy -S -o testcase.s` 写入 LIR 后端汇编；
- `scripts/docker-test.sh functional Test_Cases/functional
  temp_result/docker-functional-all` 仍报告已确立的通过功能汇总。
