# StarLight Compiler Architecture

本文是 StarLight 的主架构文档。它面向第一次接手这个项目的人，目标是让读者知道每一层为什么存在、每个关键数据结构负责什么、当前代码为什么正确但慢，以及后续优化应该从哪里下手。

如果你是第一次接手，请先读 `docs/onboarding.md`；如果你要设计优化，
同时读 `docs/optimization-principles.md`；如果你要对照其他队伍的编译器，
读 `docs/compiler-comparison.md`；如果你要动代码结构，读
`docs/maintainer-guide.md`。

当前默认编译路径是：

```text
source.sy
  -> frontend::lexer
  -> frontend::parser
  -> frontend::ast::Program
  -> hir::HirProgram
  -> mir::MirProgram
  -> optional MIR O1 passes
  -> lir::LirProgram
  -> codegen::riscv::machine
  -> Machine GreedyRA
  -> frame finalization / RVC compression / Machine emitter
  -> RV64GC assembly
```

旧的 AST 直出汇编后端已经删除。`-S` 走 LIR 到 RISC-V 的路径，
旧 MIR-to-RISC-V emitter 和旧 LIR string emitter 已删除。`-O1` 会同时构造
直接 MIR-to-LIR 与 SSA-to-LIR 候选，并按函数使用 LIR 成本模型选择。

## Project Shape

StarLight 是一个单 Cargo package：

```text
Cargo.toml
src/
  lib.rs
  main.rs
  collection.rs
  error.rs
  frontend.rs
  frontend/
  hir/
  mir/
  ssa/
  lir/
  codegen.rs
  codegen/
tests/
scripts/
docs/
```

约束：

- Rust edition 2024，MSRV 为 Rust 1.85。
- 不使用第三方 crate。
- 不使用 `mod.rs`。
- `src/lib.rs` 是库入口，`src/main.rs` 是 CLI 薄壳。
- HIR 和 MIR 是 `src/hir/lib.rs`、`src/mir/lib.rs` 管理的目录模块。

`Cargo.toml` 开启了 workspace lint：

```toml
unsafe_code = "forbid"
unwrap_used = "warn"
expect_used = "warn"
todo = "warn"
dbg_macro = "warn"
```

所以这个项目更偏“比赛可复现工程”，不是依赖丰富的生态型 CLI 项目。

## Public API And CLI

库入口在 `src/lib.rs`：

```rust
pub fn compile_to_asm(source: &str, options: CompileOptions) -> Result<String, CompileError>;
pub fn build_typed_hir(source: &str) -> Result<hir::HirProgram, CompileError>;
pub fn compile_to_hir_dump(source: &str) -> Result<String, CompileError>;
pub fn build_mir(source: &str) -> Result<mir::MirProgram, CompileError>;
pub fn compile_to_mir_dump(source: &str) -> Result<String, CompileError>;
pub fn build_ssa(source: &str) -> Result<ssa::SsaProgram, CompileError>;
pub fn build_ssa_with_options(source: &str, options: CompileOptions) -> Result<ssa::SsaProgram, CompileError>;
pub fn compile_to_ssa_dump(source: &str) -> Result<String, CompileError>;
pub fn compile_to_ssa_dump_with_options(source: &str, options: CompileOptions) -> Result<String, CompileError>;
pub fn build_lir(source: &str, options: CompileOptions) -> Result<lir::LirProgram, CompileError>;
pub fn build_lir_via_ssa(source: &str, options: CompileOptions) -> Result<lir::LirProgram, CompileError>;
pub fn compile_to_lir_dump(source: &str, options: CompileOptions) -> Result<String, CompileError>;
pub fn compile_to_lir_dump_via_ssa(source: &str, options: CompileOptions) -> Result<String, CompileError>;
```

调试入口是 additive 的，不改变默认 API 行为：

```rust
pub struct CompilerDebugOptions {
    pub mir: mir::MirPassDebugOptions,
}

pub fn compile_to_asm_with_debug(source: &str, options: CompileOptions, debug: &CompilerDebugOptions) -> Result<String, CompileError>;
pub fn build_lir_with_debug(source: &str, options: CompileOptions, debug: &CompilerDebugOptions) -> Result<lir::LirProgram, CompileError>;
pub fn build_ssa_with_debug(source: &str, options: CompileOptions, debug: &CompilerDebugOptions) -> Result<ssa::SsaProgram, CompileError>;
```

核心调用链：

```text
compile_to_asm
  -> build_lir
  -> build_mir
  -> build_typed_hir
  -> Parser::parse_program
  -> run_o1_passes, if -O1
  -> lower_mir_to_lir
  -> lower_ssa_to_lir and function-level candidate selection, if -O1
  -> codegen::riscv::emit_program
  -> LIR-to-Machine lowering
  -> Machine GreedyRA / frame finalization / RVC compression
  -> Machine assembly emission
```

`build_lir` 在 `-O1` 下会同时清理直接 LIR 与 SSA-LIR 候选；当 SSA
候选的 phi copy 压力和最终 LIR 成本都可接受时，才替换该函数的直接 LIR。

CLI 在 `src/main.rs`，支持：

```sh
compiler testcase.sy -S -o testcase.s
compiler testcase.sy -S -o testcase.s -O1
compiler testcase.sy --emit-hir -o testcase.hir
compiler testcase.sy --emit-mir -o testcase.mir
compiler testcase.sy --emit-ssa -o testcase.ssa
compiler testcase.sy --emit-lir -o testcase.lir
```

`-O1` 会解析到 `CompileOptions.optimize`，并启用 MIR O1、SSA cleanup、
LIR cleanup 和后端 peephole。当前 O1 仍是保守流水线：只做可证明等价的
MIR/SSA/LIR 局部优化和目标相关清理；MemorySSA-lite、SCEV-lite 和
SCoP-lite 目前只作为保守分析底座，不做图染色寄存器分配或复杂循环变换。

MIR O1 由 `src/mir/pass_manager.rs` 中的 `run_mir_pipeline` 驱动，
`src/mir/passes/pipeline.rs` 负责维护 pass 顺序。默认路径不额外运行
MIR verifier，以兼容第一个 CFG cleanup 前仍保留的语义不可达块；
`--verify-each` 会在每个 pass 后再次验证。
`MirAnalysisManager` 以 function symbol 为 key 缓存 CFG、dominator、loop、
UseDef、RangeFacts、AliasFacts、MemorySSA-lite、SCEV 和 SCoP。缓存失效会
递归考虑 analysis 依赖：保留 SCoP 但不保留 CFG/LoopInfo/SCEV/AliasFacts
时，SCoP 仍会失效；保留 MemorySSA-lite 但不保留 CFG 或 AliasFacts 时，
MemorySSA-lite 也会失效。
`--dump-before <pass>`、`--dump-after <pass>`、`--print-pass-stats` 和
`--time-passes` 只向 stderr 输出调试信息，不改变 `-o` 文件内容。
需要二分优化流水线时还有两个只影响调试的环境变量：
`STARLIGHT_MIR_MAX_PASSES=N` 让 MIR O1 pipeline 只运行前 `N` 个 pass；
`STARLIGHT_DISABLE_SSA_LIR=1` 让 `-O1` 在 MIR O1 后只走 direct LIR cleanup，
跳过 SSA-LIR 候选选择；`STARLIGHT_FORCE_SSA_LIR=1` 强制每个函数使用
SSA-LIR 候选，便于和 auto selector 做 A/B；`STARLIGHT_SSA_LIR_STATS=1`
会按函数打印 direct/SSA LIR cost、BOOM pressure penalty、phi copy 估计、
auto 选择和实际选择。如果同时设置 disable 和 force，disable 优先。它们默认
关闭，不改变 contest CLI 语义。

`main` 会启动 64 MiB 栈的 worker thread。这个设计是为了应对深递归表达式、深嵌套语句和大测试样例，避免默认线程栈不足。

## Shared Infrastructure

### Error

`src/error.rs` 定义：

```rust
Span
Diagnostic
CompileError
```

`CompileError` 是整个编译管线的统一错误类型。当前很多 AST/HIR 节点没有完整 span，所以不少语义错误是 spanless diagnostic。更好的错误体验应从 lexer token span 一路传到 AST/HIR。

### Typed IDs And Arena

`src/collection.rs` 定义：

```rust
Id<T>
Arena<T>
```

`Id<T>` 是带 phantom type 的 `u32` 索引。典型别名：

```rust
pub type SymbolId = Id<Symbol>;
pub type LocalId = Id<LocalDecl>;
pub type BasicBlockId = Id<BasicBlock>;
```

好处是 `SymbolId`、`LocalId`、`BasicBlockId` 不能互相误用。

`Arena<T>` 是 `Vec<T>` 包装，`push` 返回稳定 ID，`iter` 按插入顺序遍历。这个设计让 symbol、local、basic block 的 dump 顺序稳定。

限制是：Arena 当前不支持删除。未来 MIR pass 如果要删 block 或 local，通常要选择：

- 重建 arena 并 remap IDs；
- 或保留 arena，逻辑上跳过不可达块；
- 或在 pass 后做一次 compact。

优化阶段应优先选择重建和 remap，避免 backend 看到悬空 block target。

## Frontend AST

AST 在 `src/frontend/ast.rs`，由 `Lexer` 和 `Parser` 产生。

AST 的职责是保留源码语法结构，不做语义分析：

```rust
Program { items }
Item::Decl | Item::Function
Stmt::Block | Empty | Expr | Assign | If | While | Break | Continue | Return
Expr::Int | Float | LValue | Call | Unary | Binary
```

AST 中名字仍是 `String`，类型仍是 source-level `ast::Type`，数组维度仍是 `Vec<Expr>`。

AST 不负责：

- 名字解析；
- 类型检查；
- implicit cast；
- const evaluation；
- initializer flatten；
- CFG construction；
- ABI 和寄存器选择。

这些语义从 typed HIR 开始。

### Parser Boundary

`Parser::new(source)` 先跑 lexer，保存 token 列表。`parse_program` 消费 token 到 EOF。

表达式解析使用分层优先级/递归下降。赋值语句的处理方式是：先解析一个表达式，如果后面跟 `=`，要求这个表达式必须是 `Expr::LValue`。

`Expr::Float(String)` 保留 token 原始拼写，是为了让 HIR 正确处理十六进制浮点字面量。

## Typed HIR

HIR 在 `src/hir/`。它是 AST 之后的第一层语义 IR。

HIR 的职责：

- 安装 SysY runtime 函数签名；
- 收集函数签名；
- 收集全局声明；
- 建立函数体；
- 名字解析；
- lexical scope 和 shadowing；
- 类型检查；
- 插入显式 cast；
- const scalar 求值；
- array dimension 求值；
- aggregate initializer 归一化。

入口：

```rust
pub fn build_typed_hir(ast: &ast::Program) -> Result<HirProgram, CompileError>;
```

核心流程在 `HirBuilder::build`：

```text
install_runtime_functions
collect_function_signatures
collect_global_decls
build_function_bodies
```

这个顺序很重要。函数签名先收集，函数体里就可以调用后面定义的函数；全局符号先进入表，局部构建时才能正确 shadow。

### Symbol Model

`src/hir/symbol.rs` 定义：

```rust
SymbolTable
ScopeStack
Symbol
SymbolKind
FunctionSig
ParamSig
```

`SymbolKind` 区分：

```rust
ConstScalar
GlobalObject
LocalObject
Param
Function
RuntimeFunction
```

`ScopeStack` 使用 `Vec<BTreeMap<String, SymbolId>>`。查找从内层到外层，插入只检查当前作用域是否重复。

`ParamSig::array(element, dims)` 表示数组参数衰变成 pointer-like 参数。首维不作为运行时长度，后续维度用于 stride。

### Type Model

`src/hir/types.rs` 定义：

```rust
ScalarType = I32 | F32
HirType = Void | I32 | F32 | Pointer { pointee }
ValueType = Void | Scalar(ScalarType) | Pointer { pointee }
ArrayType { element, dims }
ConstValue = I32(i32) | F32(u32)
```

`ConstValue::F32` 存的是 IEEE-754 bits，不存 `f32` 本身。这让 dump 和比较稳定，不受十进制格式影响。

### HIR Tree

`src/hir/tree.rs` 的核心节点：

```rust
HirProgram { symbols, globals, functions }
HirFunction { symbol, ret, params, body }
HirExpr { ty, kind }
HirPlace { base, indices, result }
NormalizedInit { element, dims, elements }
```

`HirExpr` 每个表达式都有 `ValueType`。隐式 int/float 转换在 HIR 中变成显式：

```rust
HirExprKind::Cast { expr, to }
```

`HirPlace` 的 `base` 已经是 `SymbolId`，不再是字符串。`result` 描述索引后的结果类型：

```rust
Scalar
Array
Pointer
```

数组初始化在 HIR 归一化。局部数组 initializer 保留为：

```rust
Vec<Option<HirExpr>>
```

`None` 表示隐式零填充，`Some(expr)` 表示显式元素。全局初始化会变成 `GlobalInit::Zero` 或 `GlobalInit::ConstWords`。

### HIR Design Tradeoff

HIR 仍保留结构化语句和嵌套表达式。这让语义分析清楚，但不适合做 CFG 优化。不要在 HIR 做 basic block、跳转清理、寄存器分配或 ABI lowering。

## CFG MIR

MIR 在 `src/mir/`。它是第一层显式控制流图 IR，也是后续优化的主要位置。

入口：

```rust
pub fn build_mir(hir: &HirProgram) -> Result<MirProgram, CompileError>;
```

核心结构：

```rust
MirProgram {
    symbols: SymbolTable,
    globals: Vec<MirGlobal>,
    functions: Vec<MirFunction>,
}

MirFunction {
    symbol: SymbolId,
    sig: FunctionSig,
    locals: Arena<LocalDecl>,
    blocks: Arena<BasicBlock>,
    entry: BasicBlockId,
}
```

一个 basic block 是：

```rust
BasicBlock {
    statements: Vec<Statement>,
    terminator: Terminator,
}
```

MIR 的核心思想是：块内是线性语句，块尾是唯一控制流出口。

### Locals

`LocalKind`：

```rust
Param
Source
Temp
ReturnSlot
```

- `Param` 是函数参数；
- `Source` 是源码变量或数组对象；
- `Temp` 是 lowering 表达式时产生的临时值；
- `ReturnSlot` 是调用/返回等需要显式存放返回值时的槽。

当前 MIR 会产生大量 `Temp`，后端又会为每个 local 分配栈槽。这是性能差的主要原因之一。

### Place, Operand, Rvalue

`Place` 描述内存位置：

```rust
Local(LocalId)
Global(SymbolId)
Deref(LocalId)
Index { base, index, stride, element }
```

`Operand` 描述可读值：

```rust
Const(ConstValue)
Copy(Box<Place>)
Move(Box<Place>)
```

`Rvalue` 描述赋值右侧：

```rust
Use(Operand)
Unary { op, arg, ty }
Binary { op, lhs, rhs, ty }
Cast { arg, from, to }
AddressOf(Place)
Load(Place)
```

`Statement`：

```rust
Assign { place, rvalue }
Store { address, value, ty }
ZeroInit { place, elements, element }
```

`Terminator`：

```rust
Goto(target)
SwitchBool { discr, false_target, true_target }
Call { callee, args, destination, target }
Return(value)
Unreachable
```

函数调用被设计成 terminator，而不是普通 rvalue。这样 backend 能清楚看到 ABI boundary，后续 pass 也能把 call 当成强副作用边界。

### HIR To MIR Lowering

MIR lowering 的核心在 `src/mir/builder.rs::FunctionBuilder`。

结构化语句转换：

```text
block      -> 线性 lower block items
if         -> cond block + then/else/join blocks
while      -> head/body/exit blocks
break      -> goto loop exit
continue   -> goto loop head
return     -> Return terminator
```

表达式转换：

```text
const       -> Operand::Const
scalar place -> Operand::Copy(place)
array place  -> AddressOf(place) into temp
unary/binary/cast -> lower operands, assign rvalue to temp
call        -> Terminator::Call + destination temp
```

短路逻辑 `&&` 和 `||` 在 MIR lowering 中展开成 blocks，不允许后端再看到 eager `And`/`Or`。

## RISC-V Backend

后端在 `src/codegen/riscv/`，由 `src/codegen/riscv/lib.rs` 导出。
默认 `-S` 后端消费 `LirProgram`，不再访问 AST 或 HIR tree。

主要职责：

- 发射 `.text` 和 `.data`；
- 为每个函数建立 stack frame；
- 保存/恢复 `ra`、`s0` 和 GreedyRA 分配到的 callee-saved 寄存器；
- 根据 RISC-V hard-float ABI 存放参数；
- 为仍需内存身份的 LIR frame object 分配栈槽；
- 将 LIR 降成显式 Machine instruction、fixed register use/def 和 frame index；
- 用 Machine GreedyRA 分配 integer/float virtual register，并在需要时插入
  explicit spill reload/store；
- 在 Machine 层做 RVC 压缩选择；
- 发射整数/浮点算术、比较、转换；
- 发射 call、return、branch、global data。

当前策略是 Machine-first：

```text
scalar local/temp -> Machine vreg -> GreedyRA -> caller/callee saved register
object/address-taken local -> stack slot
expression scratch -> Machine temp vreg or ABI fixed register
call overflow args -> stack call area
```

寄存器分配在 Machine IR 上运行，live interval 使用 instruction early/late
slot、hole、fixed physreg use/def 和 call-crossing 信息。GreedyRA priority
会从 Machine CFG 估计 loop depth，并用加权 use/def 密度优先保住热点循环中的
virtual register；这个 priority 已拆成 `MachineRegAllocFeatures` 和
`MachineSpillCostModel`，默认 `HeuristicMachineSpillCostModel` 仍使用当前
loop-depth weighted density 公式，但后续 autotuning 或 learned cost model
可以只替换评分函数，不触碰 liveness、干涉检查和 spill rewrite。寄存器选择
会显式保护 call-crossing interval：Machine liveness 通过 CFG live-out 和
block 内反向 live set 标记 call 之后仍活着的 virtual register，而不是只依赖
SlotIndex segment 包含关系或 call 的 implicit clobber metadata。即使某个 call
的 implicit clobber metadata 漏填，allocation matrix 也会拒绝把跨 call 的
virtual register 分配到 caller-saved register。
还会用 `pseudo.copy` / `pseudo.parallelcopy` 建立 copy-affinity，在合法时倾向
复用 copy 另一端的物理寄存器。GreedyRA 入口还会先做一轮 conservative copy
coalescing，只合并同 register class 且 live interval 不重叠的 vreg copy
pair，并删除变成 self-copy 的 copy。这些仍不替代 allocation matrix 的合法性
检查。对超大函数有 compile-time guard：超过 4096 个 vreg 时跳过 copy
coalescing 和 eviction 搜索；超过 2048 个 Machine block 时 loop-depth
frequency 退回 uniform weight。这个 guard 只保守化成本模型和搜索，不放宽
fixed-register、call-clobber 或 interval overlap 检查。`STARLIGHT_MACHINE_STAGE_STATS`
和 `STARLIGHT_MACHINE_GREEDY_TRACE` 可用于定位 backend 编译时热点，默认关闭。
进入 GreedyRA 之前还有一轮 Machine producer-copy combine：当
`LoadImm`、`LoadAddress`、`FrameAddress` 或普通 RV64GC producer 的结果 vreg
全函数只有紧邻 `pseudo.copy` 这一处 use 时，直接把 producer 的 destination
改写为 copy destination，再删除 copy。这一步能在 live interval 建模之前减少
临时 vreg 和 copy 压力；如果 copy destination 是 vreg，还必须只有这一处 def，
避免把循环变量或跨 call live range 改写成同一 Machine vreg 的多定义
self-update。它不处理非相邻 copy、跨 block use、class 不一致或 `zero` 目标。

spill rewrite 会先识别可 rematerialize 的 spilled value。当前接受单一定义的
`pseudo.loadimm`，以及单 use 的 `pseudo.loadaddr` / `pseudo.frameaddr`：rewrite
会删除原 def，在 use 前重新生成一个短生命周期 remat vreg，而不是为它分配栈槽
并插入 load/store。它还支持一个刻意保守的 predicate remat：只接受单 use 的
`slt` / `sltu`，且必须带一个单 use `pseudo.loadimm` operand。rewrite 会把
`loadimm + slt` 一起搬到 use 前，其他普通 ALU expression、浮点 expression、
内存/控制流指令和多定义 operand 仍走原有 frame slot spill rewrite。这个边界
来自 RISC-V1 `if-combine2/3` 的实测：泛化 expression remat 虽减少栈流量，但
会造成 correctness/compile 或 timing 风险。

寄存器分配完成后、物理寄存器替换前还有一轮 late Machine combine。它只融合
单 def 单 use 的 `slt/sltu` predicate 紧邻 `beq/bne zero` 的形态，把它改成
直接 `blt/bge/bltu/bgeu`，再删除 predicate def。合法性要求 predicate vreg
全函数只有这一个 branch use；融合不会引入新 vreg，也不会改动 allocation matrix
的分配结果。这个 late combine 是 predicate remat 的必要配套，否则 `li+slt+beq`
虽然去掉 stack reload/store，却仍保留临时 bool 数据依赖。

当前 live-range split 实现了第一版 call-boundary 特例：当一个 spilled interval
单次定义、跨过唯一 call、并且 call 后还有 use，allocator 会先尝试在 call 前
store 到专用 frame object、call 后 reload 到新的 vreg，再重新运行 GreedyRA。
它现在允许 call 后 use 落在后继 CFG 区域内，但该区域必须只有这个 call block
作为入口，避免 reload 不支配 use 的多前驱 join。只有 split 后所有 spill 都消失
时才接受该改写，否则回滚并走原有 whole-interval spill rewrite。因此它是保守的
caller-saved 压力缓解，不是通用 live-range splitting。`STARLIGHT_MACHINE_GREEDY_STATS`
会同时打印 call-split candidate、plan、rollback 和拒绝原因计数，用于后续在
RISC-V1/2 上区分“没有 spill candidate”、“有 crossing call 但 CFG 形态不安全”
和“split 后仍然有压力”的情况；这些 counter 不参与分配合法性或成本决策。
数组、全局对象和被取地址的 local 仍保留显式内存身份。

`src/codegen/riscv/` 的边界：

- `machine/`：RV64GC machine IR、opcode/operand constraint、target profile、
  verifier、dump、GreedyRA、spill rewrite、frame layout、RVC compression 和
  Machine assembly emitter；这是默认 `-S` 后端；
- `machine.rs`：寄存器类、物理寄存器、虚拟寄存器、live interval、
  register assignment；
- `asm.rs`：保留 Machine emitter 共用的 immediate/load/store helper、
  constant data emission 和最终 assembly cleanup。

### Backend Pipeline

合理的长期后端形态应是：

```text
MIR optimized
  -> Frame object discovery and LIR candidate selection
  -> LIR cleanup
  -> LIR-to-Machine lowering
  -> SlotIndex/live interval construction
  -> Greedy register allocation
  -> Spill rewrite and reallocation
  -> Machine local scheduling
  -> Frame layout finalization
  -> RVC compression
  -> Prologue / epilogue insertion
  -> Machine assembly emission
```

当前实现状态：

- 已有：MIR O1 passes、可 dump 的 LIR、frame object discovery 的保守子集、
  Machine lowering、SlotIndex liveness、allocation matrix、GreedyRA、
  spill rewrite、Machine local load scheduling、frame finalization、RVC compression
  和 Machine emitter；
- 还没有：真实 live-range splitting、profile-guided block layout、完整
  machine combiner 和 RVV/SIMD。

LIR 仍然是可产物化的后端边界，但默认发射输入已经是 Machine IR。后续不应
恢复旧 LIR string emitter；目标相关改进应落在 Machine lowering、GreedyRA、
compression 或 Machine peephole 上。

Machine frame finalization 有一个重要 ABI 不变量：如果 Machine lowering 为
callee 的栈上传参生成了显式 `s0` 访问，例如第 9 个整数/指针参数从 `0(s0)`
读取，那么即使函数是 leaf、没有 local frame object、没有 outgoing stack arg、
也没有被分到 callee-saved register，emitter 仍必须建立 frame pointer。否则
copy-affinity 或更好的寄存器选择可能把原本偶然出现的 callee-save 使用消掉，
导致 `s0` 未初始化却被当作 incoming stack-arg base 使用。

### Backend Boundaries

后端可以做：

- ABI register assignment；
- stack frame layout；
- instruction selection；
- immediate materialization；
- scalar local register allocation；
- target-specific peephole。

后端不应该做：

- 名字解析；
- 类型检查；
- 隐式 cast 插入；
- initializer 语义解释；
- CFG 语义优化。

## Dumps And Artifacts

HIR dump：

```sh
compiler testcase.sy --emit-hir -o testcase.hir
```

MIR dump：

```sh
compiler testcase.sy --emit-mir -o testcase.mir
```

SSA dump：

```sh
compiler testcase.sy --emit-ssa -o testcase.ssa
```

LIR dump：

```sh
compiler testcase.sy --emit-lir -o testcase.lir
```

Assembly：

```sh
compiler testcase.sy -S -o testcase.s
```

Functional runner 会在 `temp_result/docker-functional-all/<case>/` 下生成：

```text
<case>.hir
<case>.mir
<case>.s
<case>.elf
expected.out
actual.out
diff.txt
run.err
```

这些 artifact 是调试 correctness 的第一入口。SSA/LIR dump 也已实现，
但 functional runner 不自动保存；需要用 `--emit-ssa` 或 `--emit-lir`
显式生成。

## Testing And Validation

默认验证入口是 Docker，避免宿主机 QEMU/sysroot 差异影响 correctness
或 benchmark 结果：

```sh
scripts/docker-test.sh
```

RISC-V functional：

```sh
scripts/docker-test.sh functional Test_Cases/functional temp_result/docker-functional-all
```

GCC baseline：

```sh
RUNS=5 BENCH_ITERATIONS=5 TIMEOUT=60s scripts/docker-test.sh bench Test_Cases/performance temp_result/docker-bench-vs-gcc
```

默认 `scripts/docker-test.sh` 会继续执行所有 suite：Rust checks、
`Test_Cases/functional`、可挂载时的 neo functional，以及
`Test_Cases/h_functional` 和 `Test_Cases/performance` 的 GCC `-O2` /
`-O3` baseline。总汇总写入
`temp_result/docker-all/summary.tsv`。Functional 是 correctness oracle。
Benchmark 只能在 correctness 全绿后作为速度信号使用。

## Optimization Entry Points

优化不应放在 AST，也不应优先放在 HIR。

推荐顺序：

```text
AST: syntax only
HIR: semantic only
MIR: target-independent optimization
RISC-V backend: target-specific peephole and ABI lowering
```

第一批 low-hanging fruit：

- `SimplifyCfg`：删不可达块，折叠空块和多余 goto；
- `ConstFold`：折叠整数常量的一元、二元、比较和安全 cast；
- `InstSimplify` / `CopyProp` / `CseLocal`：清理代数恒等式、冗余 bool
  normalize、copy 链和重复纯表达式；`InstSimplify` 还会在单 basic block
  内跟踪 temp local 的 i32 线性表达式，只在表达式完全抵消成常量时改写，
  并在任一源 local 被重定义时丢弃依赖它的线性事实；`CseLocal` 会对交换律
  安全的纯二元表达式做 key 归一，以复用 `a ^ b` / `b ^ a` 这类同块计算；
- `PureCallCse`：在 `CseLocal` 后处理用户定义纯函数的重复 call。它先用
  fixpoint 找到只读写标量 local、只调用同样纯函数、没有 load/store/zero-init/
  address-of 的函数集合；随后只对 const 或 scalar local copy 参数建立 call key，
  并且只沿唯一前驱/唯一后继、block id 前进的直线 CFG 传播 cache。命中时，
  pass 在 call target 开头插入 `dst = copy cached_result`，把重复 call terminator
  改成 `goto target`。任何参数 local 或 cached result 被重定义都会 kill 对应
  cache；外部函数、runtime 函数、`Move` 参数和非标量 destination 都跳过。该 pass
  主要覆盖 RISC-V1 `fft1/fft2` 中同一 butterfly 里重复的
  `multiply(wn, y)`，不尝试跨 branch join、loop backedge 或 memory-dependent call；
- `LoopInvariantCallHoist`：在 loop-address/unroll 之后处理 header-tested loop
  中每次迭代都会执行的用户纯函数 call。它复用 `PureCallCse` 的纯函数集合，
  要求 call block 支配 latch、destination 是 loop 内唯一 def 的 temp scalar 且
  不被 loop 外使用、参数是 loop-invariant local/const 或 loop 内没有 may-alias
  write 的 global。为了保持 zero-trip 语义，pass 不直接无条件移动 call，而是在
  preheader 复制安全的 header guard；guard 为 true 时先进入一次性 call block，
  再回到 header，原 loop body call 改成 `goto target`。该 pass 当前主要覆盖
  `fft1/fft2` 最终归一化 loop 中的 `power(d, mod-2)`；
- `SccpLite`：在 CFG 上传播局部常量，能把常量 `SwitchBool` 直接改写为
  `Goto`，再交给 `SimplifyCfg` 删除不可达边；它还会消费 `RangeFacts` 的
  exact boolean comparison fact，在常量格还只是 overdefined 时折叠区间上
  已证明恒真/恒假的 branch；
- `DigitExtract`：在 `-O1` 中识别比赛 radix sort 的纯标量
  `getNumPos(num, pos)`，把 call terminator 改写成 MIR 内部
  `mul/shr/bitand/shl/sub` 序列，并为 `pos >= 8` 和 `pos < 0` 保留
  原始边界语义，避免小函数内联后仍执行 `pos` 次 `/16` 循环；
- `BitLoopCallSimplify`：结构化识别两个 `i32` 参数、32 轮
  `% 2`/`/ 2`、`result += power` 的低位 bit-and 模拟循环。只有当 call
  的一侧是正的低位连续 mask `2^k - 1` 时，才把
  `helper(x, mask)` 改成 `(x & mask) & -(x > 0)`。这里不能直接把任意
  `_and(a,b)` 当作硬件 `and`，因为 SysY 的有符号 `%`/`/` 对负数会让原循环
  返回 0；该 pass 的正值 guard 正是保留这个语义边界。它还识别同样 32 轮
  结构的 xor 模拟循环，但只有一侧实参能由 `RangeFacts` 证明非负时才改写：
  对未知另一侧 `y`，`y >= 0` 时使用 `x ^ y`，`y < 0` 时使用
  `x | (0 - y)`，再用 mask 合并两条值路径。除局部 range 外，该 pass 还会
  为 `i32` 全局表做一个保守 nonnegative fact：初值必须全非负，所有可见写入
  必须由 range 或布尔非负数据流证明为非负，并且不能出现该全局地址被取用。
  因此 CRC 这类先用非负递推填表、再把 `table[index]` 作为 `_xor` 实参的
  模式可以消掉第二个 32 轮 bit-loop；若表中存在负写入或地址逃逸，则保持原 call；
- `LoadStoreForward`：在单个 basic block 内转发完全相同 place 的安全重复 load；
- `DeadStoreElim`：做 exact-alias DSE，只删除非 address-taken scalar local、
  global 或常量下标对象上被覆盖且中间无读的写；除单 block 外，它还允许把
  pending write 沿 `goto` 直线边传播到唯一后继/唯一前驱 successor，不跨
  branch join、call 或 may-alias read/write；
- `RedundantStoreBackElim`：在 late `MaterializeRepeatedLoads` 后删除同块
  load-store-back。形态是 `tmp = copy/load P`，中间所有 may-alias 写如果可能
  覆盖 `P` 都必须写同一个 `tmp`，最后 `P = tmp` 才能删除；如果 source index
  local 被重定义、遇到不同值 may-alias 写、unknown store 或 call，就保守放弃。
  这覆盖 RISC-V1 `transpose*` 中 `curr = matrix[src]; matrix[dst] = curr;
  matrix[src] = curr;` 的冗余源地址 store；
- `SwapCompareReuse`：在 loop transform 后的 scalar cleanup 中处理
  compare-then-swap 形态。它要求分支条件已经是两个同类型 memory place 的
  compare，目标 swap block 是唯一前驱、向前 CFG edge，并且只允许纯 scalar
  copy 穿插在 compare 与 branch、swap load/store 之间。命中后，比较时已经
  必须加载的两个值被 materialize 到 temp，swap store 复用这些 temp，避免
  `sort_search` bubble sort 热路径在 branch taken 后重新 `lw` 同两个地址；
- `LoopSimplify`：为 natural loop 插入唯一 preheader，必要时拆开从 loop 外
  进入 header 的条件边；当前不重写 latch 或 dedicated exits；
- `LoopGlobalValueHoist`：在 `LoopSimplify` 之后、`LicmLite` 之前运行，把
  natural loop 中反复读取的只读 scalar global 复制到 preheader temp。它只接受
  唯一 goto preheader、loop 内无 call/unknown store、且 `AliasFacts` 证明
  loop 内写入不会 may-alias 该 global 的情况；因此 `gameoflife` 中写
  `sheet1/sheet2` 时仍可 hoist `width/height`，但同一 global 被写或经未知指针
  store 时会保守跳过。这个 pass 只做当前 scalar MIR 优化；
- `LicmLite`：对有唯一 preheader 的 natural loop，保守提升 loop-invariant
  temp 表达式；
- `BoolBranchSimplify`：把唯一前驱的 `if cond { x = 1 } else { x = 0 }`
  形态收敛为局部 bool 值赋值；
- `BoolCfgCanonicalize`：把短路值表达式生成的固定 `&&` / `||` CFG 形态
  收敛为 `bitand` / `bitor` 标量 MIR，再交给后续 pass 清掉空块；
- `BitPackSimplify`：保守识别低位打包片段，把 `x * 2 + bit` 收敛为
  `(x << 1) | bit`，并只在操作数已证明非负时把 `/ 2` 改为算术右移；
- `FunctionDce`：从 `main` 出发保留仍可达的用户函数，删除被内联或
  `DigitExtract` 特化后不再被调用的小函数，降低汇编体积；
- `InlineSmall`：在 `-O1` 中运行两次。第一轮在 `TailRecursionElim` 前，
  处理已经非递归的小 helper；第二轮在 `TailRecursionElim` 后，让刚被
  消成 loop 的小自递归函数进入 caller，再交给 `FunctionDce` 删除无调用
  函数。对单 block、无 call、无内存访问、无本地聚合 object、只含局部标量
  表达式的 tiny leaf helper，pass 使用更高的 caller block/statement 预算；
  这用于消掉 `crypto-*` 中已经被其他 helper 内联后残留的 `_and` 这类一行
  wrapper。递归判定和普通小函数预算仍保持原来的保守边界；
- `InlineSelfRecursiveOnce`：在 `TailRecursionElim` 后运行，只对小型、
  无本地聚合 object、无内存写、且除自递归外没有其他 call 的函数做一层
  partial recursive inline。它只展开 pass 开始时已经存在的自递归 call，
  克隆体中新产生的递归 call 留给运行时继续执行，因此代码增长有硬上限。
  这个 pass 针对 `knapsack_naive` 这类 naive recursion 的 call overhead 和
  重复地址计算，避免把普通递归函数无限展开；
- `InlineConstReturn`：在 late scalar cleanup 后运行，收集已经被前序 pass
  简化成“单 block、无 statement、直接返回常量”的 helper，把对应 call
  terminator 改成常量赋值加 `Goto`。该 pass 不执行函数体，只接受已经
  结构化证明的常量返回函数；call args 在 MIR 中只是 operand，因此不存在
  被跳过的实参副作用。`crypto-*` 中 `_or` 被 `InstSimplify` 证明恒为
  `0` 后会走这个路径，再由 `FunctionDce` 删除无调用的 `_or` 符号；
- `DeadTempElim`：删除无 use、无副作用的 temp 赋值；
- `LargeZeroInitLoop`：在 LIR lowering 前把局部大块 `ZeroInit` 降成
  pointer/count 形式的顺序清零循环，避免后端把大数组初始化展开成海量
  store；小数组仍保留 `ZeroInit`，由后端直接展开；
- `TailRecursionElim`：处理两类自递归。第一类是直接尾递归，把
  `call current_fn(args); return result` 改写为参数/局部赋值后回到函数
  入口循环头。第二类是受限的加法型 sibling 自递归：
  `return current_fn(lhs_args) + current_fn(rhs_args)`，要求两个 call 和
  最终 `add + return` 形成唯一前驱的线性 CFG 链，并且第二个 call 前只有
  local assignment。该 pass 为函数内部新增 `.tail.acc`，保留左支普通 call，
  把右支参数写入 loop locals 后跳回入口；
- `LoopAddressStrengthReduce`：在可证明安全的循环中把重复数组地址计算
  降成递推地址，当前覆盖保守的自然循环、部分条件 latch、邻接 index 和
  `row + col` 这类 loop-invariant prefix flat index，也接受正整数常量 scale
  的 `col * k + c` 并把递推步长规范成 `stride * k`；candidate gate 是
  pressure-aware，候选数少时保留 single-use 指针递推，候选数多时只保留
  至少两次使用的地址，避免为一批单次访问增加过多 live pointer；嵌套 loop
  的 exit 如果只能经唯一 preheader 再回到 loop，则允许，因为 preheader 会
  重建递推指针；但这种 nested reentry 下的 single-use 候选只在递推步长
  大于 1 且 target 不经过 `Deref` 时放行，避免给 stride-1 行扫描或 pointer
  parameter array 引入额外 live pointer；绕过 preheader 的 reentry 和含 call
  的 loop 仍拒绝，避免指针状态错误或跨 call live range 增加 callee-saved 压力；该 pass 现在
  允许小型 branchy innermost loop，不再要求 loop body 必须接近线性 CFG，
  但 block 数仍有上限，并继续依赖同一套 latch/reentry/call/candidate guard；
  如果同一迭代里 induction 已经先被更新，再出现同一个地址候选，则拒绝该
  候选，避免把 `i = i - 1; a[i]` 错当成从 `&a[start]` 开始的递推；它的
  induction 来源已接到 `ScevAnalysis` 的 `{start,+,step}` addrec。SCEV-lite
  不只接受相邻的 `tmp = i + c; i = tmp`，也接受同一 latch block 中延迟的
  copy-chain update，例如 `next = i + 1; ... use next ...; i = next_copy`，
  只沿同 block 已见定义追溯少量 copy，不跨 block 或 unknown rvalue；
- `LoopScalarStrengthReduce`：消费 `ScevAnalysis` 的 `{start,+,step}`，只在
  单定义 temp 的所有 use 都位于同一 block 且在定义之后时，把
  `tmp = induction * c` 改成 preheader 初始化的 `mul.rec` 加 latch
  `mul.rec += step * c`。该等价性在 32-bit two's-complement 模环上成立；
  pass 跳过含 call、绕过 preheader reentry、零/一 scale 和 induction 已先
  更新的候选，避免为不确定 loop 状态增加 live range；
- `LoopConstMaterialize`：在 `LoopScalarStrengthReduce` 之后运行，只把同一
  natural loop 中静态出现至少两次的非零 i32 比较常量 materialize 到
  preheader temp。它不处理 add/sub/mul/div/rem 常量，避免挡住 immediate
  lowering、power-of-two strength reduction 或引入过宽 live range；当前主要
  覆盖 `sort_search` bubble-sort 内外层都使用的 `9999` bound；
- `LoopEarlyExitBound`：在 `LoopSimplify` 之后运行，专门处理
  `while (j < bound) { if (i < j) { j++; continue; } body; j++; }` 这类
  triangular loop。pass 只在 skip block 除了 `j++` 没有副作用、body 和 skip
  都回到同一 header、`j` 不在 loop 外使用、`i` 不在 loop 内定义时，把
  guard 的 true target 从“空转 increment”改为 inner-loop exit。这样保留
  原有 compare-branch 形态，不引入额外 boolean materialization，同时消除
  `transpose*` 中 `j > i` 后的空转迭代。candidate scanner 必须跳过不匹配的
  header/guard 继续扫描后续 block，避免前面的普通 loop 挡住后面的 triangular
  loop；
- `ScopAnalysis`：这是多面体优化的只读承载层，不直接改写 MIR。它把
  positive unit-step counted loop 识别成 `IntegerSet` domain，并把本地数组
  下标访问记录成 affine access map，同时为同一 base 的 affine memory event
  记录保守 dependence。当前已能承载单层 loop 和一个内层 natural loop 完全包含
  于外层的两层 nested SCoP，二维 map 使用 `[Dim(0), Dim(1)]` inputs；dependence
  能精确证明一维 `i + c` 访问的 loop-independent / positive forward distance，
  也能证明 row-major 二维 `C*Dim(0)+Dim(1)+c` 访问的 `[d0, d1]` vector
  distance，前提是内层常量 domain 是 `[0,C)`；`Scop::interchange_legality`
  已能基于这些 dependence 判断相邻 loop interchange 是否保持
  lexicographically non-negative distance；`Scop::interchange_locality` 会在
  legality 通过后统计交换是否让 affine access 的 inner-loop stride 变小或
  变大，`profitable_interchange_candidates()` 进一步给出只读候选列表，作为
  后续成本模型输入。`ScopSchedule` / `ScopInterchangePlan` 会把候选记录成
  loop permutation，例如 `[0,1] -> [1,0]`，并可导出稳定 trace key 和
  `ScopInterchangeFeatureVector`。feature vector 记录 loop/statement/access/
  dependence/locality 计数，供未来 autotuning 或 learned cost model 使用；
  `ScopScheduleTuningRecord` 则承载 trace key、
  target fingerprint、correct/incorrect/rejected outcome，并提供
  `scop-tuning-v1` 文本行格式，作为后续 runner/database 的稳定落盘边界。
  `ScopScheduleTuningDatabase` 可以读写多行 record，并按
  `(median_ns, p95_ns, compile_ms)` 为同一 `target + trace` 选择最佳
  successful record。`ScopInterchangePlan::select_with_tuning` 会把 feature、
  database 和 target fingerprint 合并成只读 accept/reject 决策：successful
  measurement 优先，已知失败会拒绝，没有记录时才回退 heuristic。但还没有 pass
  消费它或改写 MIR；`Scop::select_interchange_plans_with_tuning` 保留所有
  候选的选择结果，`best_interchange_plan_with_tuning` 只返回可接受的最佳计划；
  其他同 base 冲突记录为 `Unknown`。detector 只接受唯一 goto preheader、SCEV addrec 和 header
  comparison 可证明的 unit-step loop；pointer-param array、unknown store、
  call 和非 unit step 都跳过，等 AliasFacts/RangeFacts 能给出更强 legality
  proof 后再放宽；
- `ReductionExpand`：只处理 `i32` 加法 reduction，把单 accumulator 拆成
  两个独立 accumulator。正确性依赖模 `2^32` 加法结合律；浮点、
  混合加减和 accumulator 参与地址计算的循环都跳过；
- `LoopUnroll`：只作为纯 scalar loop 的小型通用展开。它能识别
  bottom-tested 与 header-tested while，但只要 loop 读写 memory 就拒绝；
  对只包含 `i32` add/sub/copy 的 header-tested 标量递推也会拒绝，因为这种
  循环没有 memory latency 或长延迟 ALU 可隐藏，展开后增加的 pair/remainder
  控制流在 BOOM v3 上容易盖过收益；
  memory loop 必须由 loop-address、LICM、load materialization 或后续
  memory-aware unroll 成本模型处理；`--print-pass-stats` 会输出候选数、
  成功展开数和主要拒绝原因，例如 `rejected_memory`、`rejected_size`、
  `rejected_scalar_recurrence`、`rejected_no_induction`；
- `LoopRotate`：在所有 loop-address/SCEV/unroll/call-hoist pass 之后运行，
  只改最终 CFG 形态。它把有唯一 goto preheader、单 backedge、单 loop entry、
  header 只含短 compare/copy temp 链的 top-tested loop 改成 first-iteration
  guard 加 latch-tested loop：原 header 保留首次条件检查，latch 用 fresh
  temp 复制 header 条件链并直接 branch 回 body 或退出。fresh temp 保证
  Machine lowering 仍能把 compare/copy/SwitchBool 融合成 `blt`/`bge` 这类
  直接比较分支，而不是退化成 `slt + bne`。这样不影响前面的 loop analysis，
  但能让后端把热自循环降成单条条件回跳，避免 BOOM v3 上每轮
  `cond branch + unconditional jump` 的前端开销。当前实现会跳过含本地聚合
  object 的函数，并拒绝 loop body 中的 load/store/call；crypto 类样例说明
  大栈帧和内存 loop 先交给后续更强的 CFG/RA 验证后再放开；
- `run_o1_passes` 在 `ReductionExpand` / `LoopUnroll` 后重跑 scalar cleanup。
  loop 复制后的 MIR 必须先清掉局部 copy 和死 temp，再进入 SSA/LIR 和
  寄存器分配；memory/loop-address pass 不在这个阶段二次运行；
- `MaterializeRepeatedLoads`：把 alias 可证明稳定的重复 scalar load
  materialize 到 temp，降低 LSU 压力；除同一 basic block 外，它还允许沿
  唯一前驱/唯一后继的 `goto` straight-line chain 传播 cached load。它不跨
  call、branch join 或 may-alias write；
- `RemEqZeroToBitAnd` / `AbsRem2ToBitAnd`：把已证明可用的 `% 2` 判定或
  `abs(x) % 2` 类模式改成 bitand；当 non-negative facts 能证明左值非负时，
  `% pow2` 也会改写成 bitand，`/ pow2` 改写成 shift。未知符号值仍保持
  signed div/rem，避免破坏 SysY 的取整和取余语义；
- `ReuseUpdateStoreAddress`：复用 update-store 形态中的地址计算，减少
  重复 `Index` 降级成本；
- LIR cleanup / backend peephole：O1 LIR lowering 后会做块内 vreg copy
  propagation 和 dead vreg 赋值删除；最终汇编 cleanup 继续删除 `mv x, x`、
  跳到下一条 label 的 `j`、显然冗余的 `addi x, x, 0`，并在地址寄存器
  已死时把相邻 `addi addr, base, imm; load/store off(addr)` 折成单条
  带偏移访存；当 `li/add/addi/load/la` 等单定义指令后紧跟 `mv`，且原
  目标寄存器之后已死时，会把定义直接改到 `mv` 目标上；`li r, 0; sw r`
  在 `r` 已死时改成 `sw zero`，减少 BOOMv3 前端和 rename 阶段的无用 uop；
- machine block layout：后端发射汇编前会按 successor 贪心重排 basic
  block，使无条件跳转目标优先成为下一条 label；如果 jump 目标已排过，
  则尝试让条件分支目标成为 fallthrough，交给最终 asm cleanup 做 branch
  inversion。这主要降低 BOOMv3 前端在 loop header、if ladder 和 call
  continuation 上的无条件跳转压力；
- machine frame emission：没有 call、frame object、outgoing stack arg、
  callee-saved 使用，且 Machine IR 没有显式 `s0` 访问的 leaf function 不再
  建立栈帧；有 frame 但无 call 的 leaf function 不保存/恢复 `ra`。显式
  `s0` 访问主要来自 callee 读取第 9 个及之后的栈上传参，这种函数必须保留
  frame pointer，即使它因为更好的寄存器选择已经不再使用 callee-saved
  register。这让 `_or` 等 crypto helper 和 `if-combine` 的 leaf frame code
  少掉固定 prologue/epilogue 指令，同时不破坏多参数 SysY 函数的 ABI；
- backend lowering：数组 index 常见路径不再用 `sp` 临时保存 base，2 的幂
  stride 使用 shift；power-of-two signed div/rem 的大 mask 使用合法
  `li + and`，避免非法 `andi`；`x % 2` 使用
  `(x & 1, sign, xor/sub)` 的 branchless signed remainder lowering，避免先
  materialize quotient 再 shift back；`x / 3` 使用 64 位乘法高半部和符号
  修正替代 `divw`，且中间乘积 vreg 按 64 位 scratch 处理，避免 spill 丢失
  高位；store-through-address 使用 scratch register 保存待写整数值，避免每次
  写内存都 push/pop 栈顶；simple i32 binary operands 直接按 `lhs -> t0`、
  `rhs -> t1` 发 named-register 指令，避免旧 two-address 路径中固定的
  `mv t1, t0`；常量下标的
  `Index(Deref(simple_ptr), const, stride)` load/store 在 offset 落入
  imm12 时直接使用 `imm(base)`，不再先生成元素地址再访问 `0(addr)`；常量
  RHS binary 的特化路径会先判断该 opcode/constant 是否能直接 lowering，再
  materialize lhs，避免不支持的 `mul/rem` fallback 把同一个 global/array lhs
  load 两遍。

这一阶段参考了 `~/goat_compiler_2025` 的 RV backend pipeline，但只迁移当前
非 SSA emitter 能安全承载的规则：小立即数 `addiw` 合并、简单常量乘法
strength reduction、useless move/fallthrough jump cleanup。goat 的 `Mem2Reg`、
`GVN`、完整 `MemorySSA`、完整 `SCEV` 仍应等 LIR/SSA 和分析基础补齐后再做；
当前已落地 SSA dump 上的标量 cleanup、MIR `MemorySSA-lite` / `SCEV-lite`
底座，以及 MIR `AliasFacts` 支撑的单块 DSE、load/store forwarding 和保守
LICM load 判定。
`DigitExtract` 是一个有明确边界的比赛热点 idiom pass：只对名字和签名匹配、
且函数体是小型纯标量 div/rem 逻辑的 `getNumPos` 生效，不作为通用 C
语义的函数等价替换。

加法型 sibling 自递归的正确性依赖一个函数内循环不变量：循环状态
`(args, acc)` 表示原函数语义中的 `acc + F(args)`。base case 返回
`acc + base(args)`。递归 case 原式为 `acc + F(lhs_args) + F(rhs_args)`；
pass 先保留左支普通 call 得到 `left = F(lhs_args)`，再令
`acc := acc + left`，把参数切换为 `rhs_args` 并跳回入口。StarLight 当前
整数 lowering 按 RV32 `addw` 的 32-bit 结果建模，因此加法在模 `2^32`
环上满足结合律，`(acc + left) + F(rhs_args)` 与原式等价。这个规则不是
通用 sibling-call 优化；它不改函数 ABI，也不处理乘法、减法、浮点或
有共享 continuation block 的形态。

可作为亮点但风险更高的优化：

- `mem2reg-lite`：已落地为后端 v1 线性扫描 scalar register allocation；
- `LoopInvariantCodeMotion-lite`：只提升无 call/store 影响的简单循环不变量；
- `StrengthReduction`：数组 stride 乘法、乘以 2 的幂改 shift；
- conservative alias analysis：`src/mir/analysis/alias.rs` 把 memory object
  归一为 local/global/deref-local/const-index/unknown；不同 local/global
  证明 `NoAlias`，相同 exact key 证明 `MustAlias`，pointer param、deref 和
  动态下标仍保守 `MayAlias`。
- `src/mir/analysis/lib.rs` 已提供 CFG predecessor/successor、dominator、
  dominance frontier、natural loop 和 `SsaLitePlan`。LIR lowering 现在用
  `SsaLitePlan` 决定 scalar local 进入 vreg 还是 frame object。
- `src/ssa/` 已提供显式 scalar SSA dump，包含 phi placement、
  dominator-tree rename，以及 `--emit-ssa -O1` 下的 trivial phi、copy、
  constant 和块内 GVN cleanup；`-S -O1` 会把 SSA 降到 LIR 候选，但只在
  函数级成本模型选择时采用。

下一阶段不要直接跳到图染色寄存器分配、MemorySSA 或复杂 AA。当前 v1
分配器和新 SSA 边界应先用 functional 和 GCC baseline benchmark 闭环稳定，
再决定是否升级为完整 Machine IR + spill rewrite。

Benchmark 结果解释要区分三类情况：现有 expected 是否可信、StarLight
是否和可信 oracle 一致、双方都正确但 StarLight 较慢。Runner 会把 SysY
`main` 返回值追加进 `actual.out`，所以普通非 0 返回值不是进程错误，应交给
output diff 判定。默认 `BENCH_OUTPUT_ORACLE=auto`：如果存在 `.out` 且
StarLight 与 expected 完全一致，则用 expected；否则改用 GCC 输出做差分
oracle。`BENCH_OUTPUT_ORACLE=expected` 才是严格 expected-output 检查。
timeout、compile/link fail 和输出不一致都会保留产物但不计分。

## Known Cleanup Notes

- `docs/cfg-mir.md` 是正式 MIR 设计文档，应保留。
- `docs/architecture-analysis.md` 曾是旧架构快照，现在只作为跳转说明，避免保存过期的 AST 后端信息。
- 根目录 `07_const_var_defn3.sy` 的删除状态不属于架构文档范畴，整理文档时不处理。
