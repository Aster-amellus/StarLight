# StarLight Compiler Architecture

本文是 StarLight 的主架构文档。它面向第一次接手这个项目的人，目标是让读者知道每一层为什么存在、每个关键数据结构负责什么、当前代码为什么正确但慢，以及后续优化应该从哪里下手。

如果你要执行优化，先读 `docs/optimization-pipeline.md`；该文档定义 canonical
phase order、pass naming、contest-compliance gate、注释规范和 commit 粒度。
具体实现计划保存在 `docs/superpowers/plans/`，但当前架构事实以本文为准。

当前默认编译路径是：

```text
source.sy
  -> frontend::lexer
  -> frontend::parser
  -> frontend::ast::Program
  -> hir::HirProgram
  -> mir::MirProgram
  -> required pre-SSA lowering, or optional MIR O1 passes with -O1
  -> mir::ssa::MirSsaProgram
  -> optional SSA cleanup with -O1
  -> lir::LirProgram
  -> optional LIR cleanup with -O1
  -> codegen::riscv::machine
  -> Machine GreedyRA
  -> frame finalization / Machine emitter
  -> RV64GC assembly
```

旧的 AST 直出汇编后端和 direct MIR-to-LIR 路线已经删除。`-S` 先构造
SSA，再把 SSA 降到 LIR 和 RISC-V Machine IR；LIR 仍是 Machine 后端的输入，
不是独立的 direct MIR fallback。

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
  mir/ssa/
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
pub fn build_ssa(source: &str) -> Result<mir::ssa::MirSsaProgram, CompileError>;
pub fn build_ssa_with_options(source: &str, options: CompileOptions) -> Result<mir::ssa::MirSsaProgram, CompileError>;
pub fn compile_to_ssa_dump(source: &str) -> Result<String, CompileError>;
pub fn compile_to_ssa_dump_with_options(source: &str, options: CompileOptions) -> Result<String, CompileError>;
pub fn build_lir(source: &str, options: CompileOptions) -> Result<lir::LirProgram, CompileError>;
pub fn compile_to_lir_dump(source: &str, options: CompileOptions) -> Result<String, CompileError>;
```

调试入口是 additive 的，不改变默认 API 行为：

```rust
pub struct CompilerDebugOptions {
    pub mir: mir::MirPassDebugOptions,
    pub verify_ssa: bool,
    pub verify_lir: bool,
}

pub fn compile_to_asm_with_debug(source: &str, options: CompileOptions, debug: &CompilerDebugOptions) -> Result<String, CompileError>;
pub fn build_lir_with_debug(source: &str, options: CompileOptions, debug: &CompilerDebugOptions) -> Result<lir::LirProgram, CompileError>;
pub fn build_ssa_with_debug(source: &str, options: CompileOptions, debug: &CompilerDebugOptions) -> Result<mir::ssa::MirSsaProgram, CompileError>;
```

核心调用链：

```text
compile_to_asm
  -> build_lir
  -> build_mir
  -> build_typed_hir
  -> Parser::parse_program
  -> run_required_pre_ssa_lowering, or run_o1_passes if -O1
  -> mir::ssa::build_ssa
  -> mir::ssa::optimize_ssa, if -O1
  -> lower_mir_ssa_to_lir
  -> lir::run_lir_cleanup, if -O1
  -> codegen::riscv::emit_program
  -> LIR-to-Machine lowering
  -> Machine GreedyRA / frame finalization
  -> Machine assembly emission
```

`build_lir` 始终通过 SSA-to-LIR。`-O1` 会在 MIR O1 后运行 SSA cleanup，
然后清理 SSA 产生的 LIR；不再构造 direct MIR-to-LIR 候选。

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
LIR cleanup 和后端 peephole。当前 O1 以保守变换为主，并包含少量有严格
形状、依赖和增长上限的循环变换；MemorySSA 和 ScalarEvolution 目前仍主要
作为合法性分析底座，不据此做无界循环变换。

MIR O1 由 `src/mir/pass_manager.rs` 中的 `run_mir_pipeline` 驱动。
`src/mir/passes/pipeline.rs` 只拼装阶段化 O1 顺序，具体 pass 组合放在
`src/mir/passes/pipeline.rs`。阶段边界用于说明为什么 source-shape cleanup、
IPO、memory cleanup、loop normalize、loop transform 和 late cleanup 按这个
顺序运行；默认 pass name 顺序仍保持稳定。默认路径不额外运行 verifier，
以兼容第一个 CFG cleanup 前仍保留的语义不可达块。`--verify-each` 会启用
MIR、SSA 和 LIR 验证：MIR 在每个 pass 后验证，SSA 在 construction 和 cleanup
后验证，优化阶段则在每个 SSA child pass 后验证，LIR 在 lowering 和 cleanup
后验证。只想打开单层验证时，可以使用
`--verify-mir-each`、`--verify-ssa-each` 或 `--verify-lir`。
`MirAnalysisManager` 以 function symbol 为 key 缓存 CFG、dominator、loop、
LoopNest、LoopAccess、RangeFacts、AliasFacts、MemorySSA 和 ScalarEvolution。
缓存失效会递归考虑 analysis 依赖：保留 MemorySSA 但不保留 CFG 或 AliasFacts 时，
MemorySSA 也会失效。

`RangeFacts` 会沿 `SwitchBool` 的 true/false edge 传播 i32 比较边界，并可向后
解析同一 block 中最多 8 层 `copy`、`bool != 0` 和 `bool == 0` 包装。解析使用
terminator 前的 reaching definition；comparison 输入若在定义后被改写、使用
`Move` 或 self-overwrite，则保守拒绝。循环 join 只在两个区间存在包含关系时选择
较宽区间，不计算一般凸包：这能让“精确 entry 值 + branch-bounded backedge”一次
稳定到有界事实，同时避免按 trip count 逐步扩宽。`crypto-1` 中原先隐藏在 bool
normalize 后的循环上界因此可证明 `(7*i) >= 0`，后续 `% 16 -> & 15` 多命中一次。

`RangeFacts` 还维护独立的“保证低零位数”格。只有稳定的
`x % 2^k == 0` 分支才会在精确边上把事实提高到 `k`；普通定义会 kill，CFG join
取 `min`。若 local 被取地址，或作为 `Assign`、`ZeroInit`、call destination 的
投影写根，则区间和低零位事实都会退役；trackability 在 join 取 AND，避免间接写
让旧事实泄漏到后继。`ScalarCanonicalization` 因而可把已证明精确整除的有符号
`x / 2^j`（`j <= k`）直接改成算术右移，对负数和 `INT_MIN` 仍保持向零截断语义。
在 `h-1-01/02/03` 中，偶数递推边从
`sraiw sign; andi; addw; sraiw 1` 缩成一条 `sraiw`：最终 objdump 由 76 降至
73 条，RA allocated 由 41 降至 38，frame/spill/reload 均保持为零；冻结的
1 warmup + 5 runs QEMU 中位数分别提升 1.32%、3.32% 和 1.16%，几何平均
1.93%。QEMU 仅作为迭代信号，最终收益仍以 BOOM v3 为准。

当前 MemorySSA-lite 求解时为 unknown-memory channel 与每个被跟踪的
`MemoryKey` channel 分别维护 block-entry/block-exit state。可达 unique
predecessor 的 reaching definition 首次出现分歧时，unknown-memory channel 与
direct `MemoryKey::Global` channel 会在 block entry 建立由
`(block, Option<MemoryKey>)` 标识的 `MemoryPhi`；该 ID 只在本次 analysis 的
fixed-point 求解内保持稳定。其余非 Global exact-key channel 暂时保留原有的
保守 `Unknown` join，避免在尚无合法消费者时建立大量无用 Phi。function entry
使用有类型的 synthetic `Entry` incoming，因此 entry 同时是 loop header 时，
可将初始内存状态与可达 backedge 一同合并；不可达前驱不参与 merge。求解完成后
只保留 block-entry state、use stamp 与 Phi，edge/block-exit state 不进入 analysis
snapshot。state cell、phi operand、merge-work visit 和 solver step 都有硬预算；
任一预算超限或计数溢出都会产生 `is_complete() == false` 的空分析结果，依赖
“无 clobber”结论的变换必须拒绝。

这仍不是带 clobber walker 和 object/base epoch 的完整 MemorySSA。exact-key 与
unknown-memory 两个 channel 的 stamp 可支撑现有保守查询，但稳定 Phi 身份当前
只承诺给 direct-global key；具体变换仍须独立证明对象是标量。indexed/range PRE
仍须独立的 overlap proof 或 object/base epoch，不能仅因存在 `MemoryPhi` 就获得
合法性。

Loop transforms that reorder iterations or statements must ask dependence
analysis before changing order. A missing affine expression, unknown base
object, unknown call side effect, or symbolic write overlap is a legality
rejection, not a profitability decision. Rejection counters are preferred over
optimistic rewrites because performance work must remain contest-compliant and
independent of benchmark names.
`--dump-before <pass>`、`--dump-after <pass>`、`--print-pass-stats` 和
`--time-passes` 只向 stderr 输出 pass 调试信息，不改变 `-o` 文件内容。
需要二分优化流水线时，`STARLIGHT_MIR_MAX_PASSES=N` 让 MIR O1 pipeline
只运行前 `N` 个 pass。旧 SSA-LIR selector 的 disable/force/stats 开关已经随
direct MIR-to-LIR 路线删除。

SSA O1 由 `src/mir/ssa/pass_manager.rs` 驱动。当前 pipeline 是一个最多四轮的
`ssa-fixed-point` group，child pass 包括 trivial phi elimination、SCCP、
instruction simplification、SSA CFG cleanup、global CSE 和 DCE。`--verify-ssa-each`
会在每个 child pass 后运行 SSA verifier；`--print-pass-stats` 会打印
`ssa-pass-stats`。
SSA CFG 和 dominator 分析位于 `src/mir/ssa/analysis.rs`；当前 `SsaCfg`
同时被 SSA cleanup 和 verifier 使用，`SsaDominatorTree` 支撑 dominated global
CSE。更高阶的 SSA range/SCEV/memory analyses 还没有引入。

`main` 会启动 64 MiB 栈的 worker thread。这个设计是为了应对深递归表达式、深嵌套语句和大测试样例，避免默认线程栈不足。

## Shared Infrastructure

### MIR Core

`src/mir/core.rs` 是 MIR pass 的共享 helper façade。它只承载跨 pass 复用的
基础设施：CFG edge/successor 工具、表达式小构造器、operand/place 遍历、
block/local remap、loop preheader/loop facts、供代码增长型 loop transform 使用的
MIR integer/pointer peak-live 估计，以及 pass stats。peak-live 只是变换前的保守
admission gate，最终仍必须检查 GreedyRA 的 spill/reload/store。pass 仍然负责
自己的 candidate、legality、profitability 和 rewrite 逻辑；不要把具体优化规则
塞进 `mir/core`。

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
Machine loop-branch rotation 保留 top-tested header 作为 zero-trip guard，只把唯一
latch 的 steady-state 回边改成指向 loop body 的 bottom conditional branch。基础形状
仍接受不增加 loop-carried value 的严格两块循环；扩展形状允许 header branch 前至多
两个、且直接供比较使用的整数 `pseudo.loadimm`，并允许 body 内部是单入口、单 latch、
去掉回边后无环的多块区域。常量 vreg 不得在循环内重定义，扩展区域不得含 call、第二
入口、第二回边或嵌套 recurrence。全函数显式 branch target 必须与 Machine CFG
successor 完全一致；稀疏 switch 中若存在被 materialization 分隔而 CFG 元数据未表示的
边，pass 整函数拒绝，避免漏掉 bypass。改写前后用 liveness 检查局部 peak pressure，
为 GreedyRA 保留两个整数寄存器；为控制跨函数活跃区的累积干涉，每个函数只选择一个
扩展候选，按正 header immediate 与 loop-depth block weight 的饱和乘积排序。原严格
候选不受这个 cap 影响。`STARLIGHT_MACHINE_COMBINE_STATS` 会输出基础/常量头部/
多块命中及 CFG/pressure 拒绝计数。

在 `matmul2` 上，候选选择步长为 2 的 300 次 paired reduction 内层循环，把每次
steady iteration 的 header `li + bge` 与 latch `jal` 变成一个 bottom `blt`，估算
净删约 2700 万条动态指令。最终 GreedyRA 的 225 个 vreg 仍为 0 spill/reload/store/
remat/split；代价是 frame 32B 增至 48B、增加一对冷路径 `s2` save/restore，链接后
`.text` 增加 8B。冻结编译器 A/B、1 次预热加 5 次 QEMU SysY 内部计时中，median 从
0.124054s 降到 0.119752s（时间 -3.47%，吞吐 +3.59%），两组 spread 分别为 0.48%
与 0.70%。`crypto-1` 的 RNG 循环也删除每轮 constant materialization/backedge，且
frame/callee-save/spill 不变；其 5 次 QEMU median 为 0.071714s 对 0.071846s，差异
落在噪声内，因此只记汇编级收益，不宣称运行时提升。两例输出均通过 expected oracle；
QEMU 仍只用于迭代，最终接受目标是 BOOM v3。

loop-branch rotation 之后还会运行一个严格形状的 Machine loop-invariant pass。
它处理带 self-edge 的单块 steady loop，也处理 SSA destruction 留下的精确
`body -> split-copy latch -> body` 两块形状；split latch 必须只有 body 这一个前驱、
只有 body 这一个后继，包含至少一条无 implicit operand 的 `PseudoCopy`，并以
`jal zero, body` 结束。循环区域还必须有唯一外部 preheader 且无 call。pass 把 body
内单定义、仅在定义后使用且所有 use 都留在 body 的大整数 `pseudo.loadimm`，或 source
不被 body/latch 定义的整数 `slli`，移动到 preheader branch 之前。`slli` 的 source
必须在插入点前已有定义，destination/source 都必须是 Int vreg，且指令不得带 implicit
operand。全函数显式 successor 必须与 Machine CFG 元数据一致；变换前后用 Machine
liveness 估算 preheader、body 和 split latch 的整数/浮点 peak pressure，并为 GreedyRA
保留两个整数寄存器余量。该 pass 只移动无副作用 materialization，不克隆指令，也不
修改 split latch、CFG 或 vreg 身份；`transpose0` 热循环由 7 条降为 6 条，`.text`
减少 2B，最终 RA 仍为零 spill/reload；
`STARLIGHT_MACHINE_LOOP_STATS` 会输出候选、hoist 和 CFG/preheader/call/use-order/
pressure 拒绝计数，最终 spill/reload/remat 仍是收益接受门。

`crypto-1` 的冻结联合 A/B 说明两个边界必须配套：global promotion 把 RNG state 的
每轮 `lw+sw` 变成入环前 seed 和退出后 writeback，而 split-latch Machine LICM 把因此
暴露在 copy latch 形状中的 `131071` 与 `32000` materialization 移回 preheader，避免
抵消 memory 收益。最终热循环从 23 条/76B 降为 21 条/72B；buffer store 保留，frame
仍为 688B，callee-save 集不变，GreedyRA 两边均为零 spill/reload/store/remat/split。
在 1 次预热加 5 次 QEMU SysY 内部计时中，中位数从 0.071874s 降到 0.065407s
（时间 -9.00%，吞吐 +9.89%），两组 spread 分别为 0.384% 与 1.775%；输出通过
expected oracle。该数字只作为 BOOM v3 前的定向迭代证据，不外推到其他 workload。

在上述冻结联合 baseline 之上单独隔离 signed power-of-two lowering：
`crypto-1` 的 `/131072` 不再物化跨环的 `131071`，`%256`、`%4`、
`%64` 各删除一条商回乘指令。最热 RNG 环从 21 条/72B 降到
20 条/70B，最终 ELF `.text` 从 3632B 降到 3620B；frame 仍为 688B，
callee-save 集不变，GreedyRA 两边均为零 spill/reload/store/remat/split。首轮
5-run 配对受 QEMU 噪声影响而方向不一；按预先限定的唯一次 1 warmup + 7 runs
反序复测，SysY 中位数从 0.065085s 降到 0.063667s（时间 -2.18%，
吞吐 +2.23%），spread 分别为 1.19% 与 1.02%，输出通过 expected oracle。
这仍是本机 QEMU 迭代信号；BOOM v3 上的最终收益需独立重测。

在同一冻结 baseline 上，MIR `LoopStrengthReduce` 还把 `crypto-1` 中唯一的
`buffer[i] = dynamic_value` stream 改成 running pointer。原热循环每轮通过
`addi base, 8; slli i, 2; add` 重建地址，改写后只保留一次 `addi pointer, 4`；
steady loop 从 20 条/70B 降到 18 条/60B。该循环执行 `100 * 32000 = 320 万`
次，因此静态改写对应约 640 万条动态地址 ALU 指令删除。object `.text` 从
1142B 降到 1136B，链接后 `.text` 从 3620B 降到 3614B；frame 保持 688B，
callee-save 集合不变。冻结的 1 warmup + 5 runs QEMU SysY 内部计时中位数从
0.063742s 降到 0.063645s（时间约 -0.15%），两组 spread 分别为 1.9046% 和
0.7055%，输出通过 expected oracle。该时间变化位于本机噪声内，因此这里只接受
汇编级收益，不声明运行时提升；BOOM v3 收益仍需独立验证。

随后运行 strict Machine cursor/end-pointer control elimination。第一条路径接受 branch
rotation 形成的单块 self-loop：唯一外部 preheader 保留 `0 >= bound` 的 zero-trip
guard；i32 控制 IV 必须由可追溯的常量零初始化、仅有 `addiw +1` recurrence，且全部
use 恰好是 guard、update 与 signed backedge compare。第二条隔离路径接受 SSA destruction
留下的 `body -> copy-only latch -> body`：body 只能有唯一 preheader 和该 latch 两个
predecessor，latch 只能由 body 进入并直接跳回 body，三块均不得有 call；body 必须以
`bge iv.next, constant_bound, exit; jump latch` 结束。该路径没有 zero-trip guard，因此
bound 必须是唯一 `LoadImm` definition、只供 backedge 使用且位于 `3..=i32::MAX`；IV
仍须从零开始、严格 `addiw +1`，且 `iv`/`iv.next` 在控制链外没有 use。

两条路径都要求 cursor 和 next 是同类型 Pointer、Int register class；cursor 在 entry
处有唯一 reaching definition，由唯一 latch copy 更新，next 只能供 latch 使用，cursor
在 update 后不得再被 body 读取。split-latch 路径把退出条件改为
`cursor.next == cursor.start + constant_bound * byte_step`，退出边绕过 latch，因此保留
current cursor 原有的 live-out 值。pass 优先选择至少两个同正 power-of-two byte step
的同步 pointer cursor；若不存在这种 group，则允许一个独立证明的 singleton cursor。
原 group 的全局最小 vreg witness 始终优先于任何 singleton，避免扩展改变既有汇编。

self-loop 路径在 preheader 计算 `end = cursor.start + bound * byte_step`，把 hot
backedge 改为 updated cursor 与 end 的 `bne`；两条路径都不移动或增删任何内存访问。
byte offset 保留 RV64 pointer spill 宽度，避免大于 32 位的合法位移在 reload 时被
截断。正 i32 trip count 与 I12 step 将总位移限制在 2^41 以下，因此 end 与原 RV64
repeated-add one-past 值一致且不会提前模 2^64 相等。改写先以 Machine liveness 保留
两个整数寄存器余量；候选和未改写 baseline 经过相同 pre-RA schedule 后再分别运行
GreedyRA，任何新增 spill/reload/store/remat/split、frame growth 或 callee-save growth
都整函数回滚。

`01_mm1/2/3` 的两个主要 pointwise inner loop 因此从 9 条降为 8 条 steady-state
指令，最终 RA 仍为零 spill；严格配对的 5 次 QEMU 中位吞吐分别提高 12.68%、14.22%
和 13.87%，即使采用最佳 baseline 对最差 candidate 的保守比较仍提高 6.37%、9.83%
和 11.44%；object 与链接后 `.text` 均不增长。QEMU 只作为迭代信号，最终收益仍以
BOOM v3 为准。singleton 扩展让 `transpose0/1/2` 的 constant source cursor 取代
scalar IV；动态 destination stride 仍原样保留，热循环从 6 条降为 5 条且没有残留
`mv`。最终 RA allocated 从 71 降至 70，spill/reload/frame/callee-save 不变；
object/linked `.text` 各增加 4B，交换得到每个 inner iteration 少一条 `addiw`。冻结的
1 warmup + 5 runs QEMU wall-time 中位吞吐分别提高 1.29%、2.26% 和 1.45%，几何平均
1.67%。同一扩展还让 `many_mat_cal-2` 的 6 个高 trip-count singleton 命中，定向
QEMU 吞吐提高 5.17%；`conv2d-1` 与 `01_mm2` 的小幅负 signal 位于批次 spread 附近，
而汇编分别净删约 67.9 万与 22.4 万条动态 IV 更新且后端门禁全部改善或持平，因此没有
据此收紧合法的通用形状。

split-latch 路径进一步命中 `crypto-1` 的固定 32000-trip RNG/store loop。最终汇编把
`addiw iv, iv, 1; addi cursor, cursor, 4; blt iv, 32000` 改为
`addi cursor, cursor, 4; bne cursor, end`，steady loop 从 18 条/60B 降到
17 条/58B；外层执行 100 次，因此净删除约 320 万条动态标量 IV 更新。GreedyRA 的
allocated vreg 从 248 降到 247，两边均为零 spill/reload/store/remat/split；frame
保持 688B、callee-save 集合不变。object/main `.text` 均保持 1136B，链接后 `.text`
保持 3614B，没有用静态尺寸交换热路径收益。冻结编译器 SHA 为 baseline
`312930ba...`、candidate `3b092b8c...`，汇编 SHA 为 `ed79497e...`、`c8bb7ab4...`。
单样例 1 warmup + 5 runs、每次 3 次 SysY 内部计时的 QEMU 中位数从 0.063804667s
降到 0.063548667s（约 -0.40%），但两组 spread 为 0.4665% 和 1.5825%；输出通过
expected oracle。该变化小于候选 spread，因此只记录确定的汇编收益，QEMU 判为中性，
BOOM v3 收益仍需独立验证。所有 QEMU 数字都只是迭代信号。

`STARLIGHT_MACHINE_LOOP_STATS` 会输出 shape/初始化/cursor/address-safety/pressure
拒绝原因与最终 rollback 状态。

pre-RA scheduling 之后还会做一次 compiler-owned global address 优化。
`GlobalAddressLayout` 和 global emitter 共享完全相同的 `.data`/`.bss` 顺序、
对齐和 padding，因此后端可以给本编译单元定义的 global 生成同地址局部别名，
并用 `lla` 而非 PIE 下会经 GOT load 的 `la`。该合同只适用于竞赛程序自有全局对象；
未出现在 LIR global layout 的外部 symbol 仍保持原始取址语义。

对同一 section 中至少两个被引用、且相对位移都可由 signed imm12 表示的
global，`global_anchor` 最多为每个函数选择一个有界 cohort。唯一的
load/store use 直接改成 `offset(anchor)`，其他地址 use 只改成 copy 或 `addi`；
它不移动内存操作，不跨 section，也不为 matmul 中相距数百 KiB 的大数组强建锚点。
如果 cohort 的全部实际 use 都位于同一个可归约、single-latch、unique-preheader
且无 call 的自然循环内，anchor 会放在该 preheader 的终结跳转之前；这把 live range
限制在热循环区域，避免入口 anchor 跨过 call 后被 RA 压力门禁回滚。若完整 cohort
没有这样的公共循环，pass 会在同一已选 cohort 内做一次按严格自然循环作用域的
whole-symbol 精化：只有某个 symbol 的全部有效 anchor use 都落在该 call-free region
内时才保留它，不能只改写一个 symbol 的部分 use；被排除的 symbol 保持独立 `lla`。
精化后的集合重新计算精确静态收益，并继续要求至少两个成员和原有最低收益门槛。
anchor base 只是布局坐标，不要求自己仍是保留成员；即使 base symbol 被排除，剩余
成员到该 compiler-owned 局部 label 的合法性仍由 same-section 和每个 signed imm12
位移独立证明。side entry、多个 latch、不可比较的公共 loop、不完整 Machine CFG 和
loop 内 call 都不能取得区域放置；其中不完整 CFG 会在任何 rewrite 前 fail closed，
其他无法形成合格 regional subset 的形状仍可使用原有入口放置及 post-RA 事务回滚。
直接折叠删除 preheader 内的旧地址定义后，插入边界会重新计算，保证 anchor 不会落到
终结跳转之后。
变换保留已局部化的 Machine baseline，并对候选与 baseline 分别运行 GreedyRA；
候选一旦增加 spill/reload/store、frame size，或为无 call 函数新增
callee-saved register，就整体回滚。带 call 函数最多允许一个额外 callee-save，
且静态地址指令节省必须严格覆盖 save/restore 对。为了不组合两个未联合建模的
长活跃区变换，frame-guard split 被接受的函数只做压力中性的 `lla` 局部化。
`STARLIGHT_MACHINE_GLOBAL_ANCHOR_STATS` 会输出局部化、直接折叠、rebasing、
估算节省、`loop_scope_members_pruned`、RA 回滚和各类拒绝计数。取址 use 摘要只线性扫描
Machine operand 一次；地址定义和被引用 global 数还有显式复杂度上限，
超限时保守拒绝锚点搜索而不影响 `lla` 局部化。

区域 anchor 在冻结的 `8868904` baseline 与 `752d7fe` candidate 上用
`huffman-01/02/03` 做了同形状验证。三个源文件内容相同，目标 global 的 `lla`
从 44 条降到 1 条；`huffman-01` 的 object `.text` 从 1388B 降到 1032B，反汇编
指令从 412 条降到 324 条，GreedyRA allocated vreg 从 253 降到 210，frame 仍为
48B，spill/reload/store/remat/split 均为 0。1 次 warmup 加 5 个测量批次、每批
3 次执行的 QEMU SysY-time 中位数耗时分别下降 13.86%、13.71% 和 13.87%，对应
吞吐提高 16.09%、15.89% 和 16.11%；`huffman-03` 有一个孤立计时离群点，但中位数
与另两个同源样例一致。baseline/candidate 编译器 SHA-256 分别为
`3b092b8c...`/`ab40db2d...`，汇编 SHA-256 分别为
`8f4f0a75...`/`f5cfdedf...`。这些 QEMU 数字只作为迭代信号，BOOM v3 仍需独立验证。

在 `303aa57` baseline 上联合验证 regional whole-symbol 精化和下述
constant-definition seed 后，`huffman-01` 的 object `.text` 从 1032B 降到
1006B，反汇编指令从 324 条降到 297 条，GreedyRA allocated vreg 从 210 降到
201；两边仍均为零 spill/reload/store/remat/split。最终 `pos`/`buf` 的热循环访问
共享一个 preheader anchor，而只在退出路径提交的 `bits` 保持独立 `lla`，没有为凑
cohort 把 anchor live range 扩到循环外。固定 `-O1`、QEMU 8.2.2、RV64GC/lp64d、
SysY 内部计时、1 次 warmup、5 个测量批次且每批 3 次执行的中位耗时中，
`huffman-01/02/03` 分别下降约 13.78%、14.13% 和 13.85%；第三个 baseline 含一个
明显离群点。这些结果只证明当前实现值得继续做 BOOM v3 验证，是本地迭代信号，
不能外推为 BOOM v3 收益。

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
在没有 spill 的小型 allocation 上，GreedyRA 还会做一次有界的 callee-save
着色压缩。它只使用当前已经打开的 `s`/`fs` 寄存器集合，逐个尝试删除一个颜色，
并用最多 8192 个搜索节点的 DSATUR 回溯协调重着色；候选必须严格减少 save-set、
保持每一条原本已满足的 copy-affinity，并通过全量 allocation matrix 复验才会提交。
存在固定 callee-saved use/def、超过 64 个候选 vreg、超过 1024 个 live-range segment
或任一 spill 时均跳过。该步骤针对 first-fit 碎片化：少一个颜色可直接删除一对
prologue/epilogue store/load，并可能让对齐后的 frame 缩小 16 字节；其删除颜色数、
重着色 vreg 数和搜索节点数一并输出到 `STARLIGHT_MACHINE_GREEDY_STATS`。
数组、全局对象和被取地址的 local 仍保留显式内存身份。

`src/codegen/riscv/` 的边界：

- `machine/`：RV64GC machine IR、opcode/operand constraint、target profile、
  verifier、dump、GreedyRA、spill rewrite、frame layout 和 Machine assembly
  emitter；这是默认 `-S` 后端；
- `machine.rs`：寄存器类、物理寄存器、虚拟寄存器、live interval、
  register assignment；
- `asm.rs`：保留 Machine emitter 共用的 immediate/load/store helper、
  constant data emission 和最终 assembly cleanup。

### Backend Pipeline

合理的长期后端形态应是：

```text
MIR optimized
  -> SSA construction and cleanup
  -> SSA-to-LIR frame object discovery
  -> LIR cleanup
  -> LIR-to-Machine lowering
  -> Machine producer/copy and compare/branch combines
  -> Machine loop branch rotation and invariant materialization hoist
  -> Machine pre-RA scheduling
  -> owned-global localization and bounded global anchor formation
  -> SlotIndex/live interval construction
  -> Greedy register allocation
  -> Spill rewrite and reallocation
  -> Machine local scheduling
  -> Frame layout finalization
  -> Prologue / epilogue insertion
  -> Machine assembly emission
```

当前实现状态：

- 已有：MIR O1 passes、可 dump 的 LIR、frame object discovery 的保守子集、
  Machine lowering、SlotIndex liveness、allocation matrix、GreedyRA、
  spill rewrite、Machine local load scheduling、frame finalization 和 Machine
  emitter；
- 还没有：真实 live-range splitting、profile-guided block layout、完整
  machine combiner 和 RVV/SIMD。

LIR 仍然是可产物化的后端边界，但默认发射输入已经是 Machine IR。后续不应
恢复旧 LIR string emitter；目标相关改进应落在 Machine lowering、GreedyRA、
Machine peephole 或最终 assembly cleanup 上。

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

当前稳定优化入口：

- `SimplifyCfg`：删不可达块，折叠空块和多余 goto；
- `ConstFold`：折叠整数常量的一元、二元、比较和安全 cast；
- `ScalarCanonicalization` / `CopyProp` / `CseLocal`：清理代数恒等式、冗余 bool
  normalize、copy 链和重复纯表达式；`ScalarCanonicalization` 还会在单 basic block
  内跟踪 temp local 的 i32 线性表达式，只在表达式完全抵消成常量时改写，
  并在任一源 local 被重定义时丢弃依赖它的线性事实；`CseLocal` 会对交换律
  安全的纯二元表达式做 key 归一，以复用 `a ^ b` / `b ^ a` 这类同块计算；
- `PureCallCse`：在 `CseLocal` 后处理用户定义纯函数的重复 call。它先用
  fixpoint 找到只读写标量 local、只调用同样纯函数、没有 load/store/zero-init/
  address-of 的函数集合；随后对 const 或 scalar local copy 参数建立 call key，
  scalar local 使用沿唯一前驱链传播的 reaching value number，而不是直接使用
  `LocalId`，因此 `t=v; v=new; helper(t)` 仍能与旧值对应的调用匹配；
  并且只沿唯一前驱/唯一后继、block id 前进的直线 CFG 传播 cache。命中时，
  pass 在 call target 开头插入 `dst = copy cached_result`，把重复 call terminator
  改成 `goto target`。任何参数 local 或 cached result 被重定义都会 kill 对应
  cache；外部函数、runtime 函数、`Move` 参数和非标量 destination 都跳过。该 pass
  主要覆盖 RISC-V1 `fft1/fft2` 中同一 butterfly 里重复的 `multiply(wn, y)`，并把
  `03_sort2` 的 `getNumPos` 调用从 3 个降为 2 个；后者最终 `.text` 减少 48B、真实
  RV64GC 指令减少 15 条且 RA 仍为零 spill/reload。它不尝试跨 branch join、loop
  backedge 或 memory-dependent call；
- `BoundedPowerLadderReduction`：在第一次 `InlineSmall` 前识别完整、无副作用的
  i32 返回梯形。它只接受两个独立标量参数、连续的 `1..=K` case、
  `K in {4, 8, 16}`、每个 arm 都是同一 `x * 2^n` 或有符号
  `x / 2^n`，且 default 原样返回 `x`；完整 CFG 必须恰好由比较块、返回 arm 和
  default 组成。比较及 bool normalization 的结果还必须写入 temp，避免原程序在
  false path 覆盖 `x/n` 后被错误折叠。rewrite 用
  `(n wrapping_sub 1) >> log2(K) == 0` 精确证明 `1 <= n <= K`，乘法改成动态左移；
  signed division 则在算术右移前增加
  `(x >> 31) & ((1 << n) - 1)`，保持负数向零截断语义。该 pass 不识别函数名或
  调用点常量；收益来自先把通用 helper 缩小，再由既有 inlining/constant folding
  消费。huffman-01/02/03 中两个 8-arm helper 共删除 16 个 case，随后 `read_bits`
  完整内联：对象指令 494 降到 412（-16.6%），对象 `.text` 1686B 降到 1388B
  （-17.7%），两张 jump table、14 个 table entry 和两个间接 dispatch 全部消失，
  `main` frame 64B 降到 48B，RA 保持零 spill/reload。冻结的 1 warmup + 5 runs
  QEMU SysY-time 中位数分别从 20.449/20.315/20.191ms 降到
  3.818/3.820/3.794ms，约 5.32x；这只是本地迭代信号，最终收益仍以 BOOM v3 为准；
- `LoadStoreForward`：在单个 basic block 内转发完全相同 place 的安全重复 load；
- `DeadStoreElim`：做 exact-alias DSE，删除被覆盖且中间无读的写。它原本就能
  跟踪 non-address-taken scalar local、global 和常量下标对象；现在还能为完全相同的
  dynamic `Place` 建立 exact key：只接受常量或 plain scalar `Copy` 作为 index，
  且任一参与地址计算的 local 被重定义时立即使 key 失效；`Move`、
  memory-valued index 和 address-taken scalar 会保守拒绝。除单 block 外，
  pending write 仍可沿 `goto` 直线边传播到唯一后继/唯一前驱 successor，
  但不跨 branch join、call 或 may-alias read/write。这个 dynamic-place 能力由
  polyhedral fusion 后紧接的 `LoadStoreForward` / DSE 消费，用来删掉已转发
  producer 值对应的中间数组 store；
- `GlobalInitializerStoreElim`：在第一次 function DCE 后、地址降低前扫描完整的
  可达 SysY 程序，只处理静态 `GlobalInit::Zero` 对象。如果某个 global 的所有直接
  `Assign`/`ZeroInit` 都写入类型匹配的精确零，且它从未被读取、取址、用作 call
  destination，也不存在未分类调用或无法归属的 pointer write，则删除这些动态同值
  写但保留 global 声明。固定 `RuntimeFunction` 只能通过显式参数访问用户内存；候选
  地址一旦形成即拒绝，因此普通计时/I/O 调用本身不是屏障。该 pass 不做 pointer
  provenance 推断，任何 `Store` 或 dereference-rooted write 都保守拒绝全部候选；
- `RedundantStoreBackElim`：在 late `MaterializeRepeatedLoads` 后删除同块
  load-store-back。形态是 `tmp = copy/load P`，中间所有 may-alias 写如果可能
  覆盖 `P` 都必须写同一个 `tmp`，最后 `P = tmp` 才能删除；如果 source index
  local 被重定义、遇到不同值 may-alias 写、unknown store 或 call，就保守放弃。
  这覆盖 RISC-V1 `transpose*` 中 `curr = matrix[src]; matrix[dst] = curr;
  matrix[src] = curr;` 的冗余源地址 store；
- `LoopRepeatOverwriteElim`：在内联和 scalar cleanup 之后、SROA 与地址降低之前，
  识别常量次数的 repeat loop。如果每轮入口都是零起点、unit-step、row-major 的
  完整二维矩形覆盖，后续 target 访问受 reset 完成点支配且限制在同一矩形，其他
  对象只读并与 target 精确 noalias，标量状态每轮 must-def 且无 live-out，外层 IV
  也只参与 compare/update，则把 seed 改为最后一次迭代。动态维度在 preheader 与
  对象 extent 比较；任一维越界时 guard 保留原 seed 和完整慢路径。pass 不克隆
  CFG，每函数只改写一个候选，最多接受两个独立 runtime bound，并拒绝 call、额外
  对象写入、reset 前 target 读取、target 的非精确二维覆盖和可观察外层 IV；
  `STARLIGHT_DISABLE_LOOP_REPEAT_OVERWRITE` 用于 on/off 二分，
  `exact_repeat_candidates`、`rect_resets_found`、`runtime_bounds_guarded`、
  `rejected_*` 与 `loops_rewritten` 记录命中和拒绝原因；
- `LoopOptimizerPipeline`：把 `loop-simplify`、global load hoist、`licm`、
  stencil interior versioning、polyhedral fusion 及其紧邻 memory cleanup、
  polyhedral interchange、branch-aware reduction jam、factor-4
  `loop-unroll-and-jam`、bounded `simple-loop-unroll`、branchless reduction、
  `loop-reduce`、distance-one store forwarding、`indvars` 和后续
  cheap scalar cleanup
  作为一个最多两轮的
  fixed-point group 运行。group 内复用同一个 `MirPassContext`，child pass
  后立即沿用普通 pass 的 stats、MIR verifier 和 analysis invalidation；
  group 外层不再额外 invalidation；
- `LoopPureCallCse`：在 loop fixed-point 每轮的 scalar cleanup 后处理受 guard
  控制的循环不变量纯调用。它克隆最多 4 条简单标量 statement 的 entry guard，
  保留第一次进入循环时的原调用，只让 backedge 经过绕过调用的 steady header，
  因而不会把零次循环变成一次调用，也不改变 helper 第一次 trap/不返回的时点。
  合法性要求 innermost 单 latch、唯一 goto preheader、调用支配 latch、参数在循环中
  不变、结果是全函数单定义且未逃逸的标量 temp，并拒绝 unknown memory clobber、
  非纯 loop call 和循环外结果 use。命中后立即运行 `SimplifyCfg` 恢复 natural-loop
  形状；`STARLIGHT_DISABLE_LOOP_PURE_CALL_CSE` 可用于 on/off 二分；
- `LoopScalarGlobalPromotion`：在 loop fixed point 之后每个函数最多选择一个
  反复读写的 scalar global，把活动循环中的访问改为 loop-carried local。
  对有短路退出的循环，它只克隆最多 6 个、16 条 statement 的纯 guard block，
  在第一个支配所有目标访问的 read 处按需装载；只有证明退出前必经目标写的边
  才进入原循环，clean/EOF 边保持直接退出，活动退出边按精确 edge slot 拆出
  writeback。若 productive activation 内第一个目标 read 不晚于直接目标 write，
  seed 可以放在所有进入该 activation 的 productive edge 上；这同时覆盖 1R+1W
  recurrence 和不适合克隆 body 的 2R+1W 高复用形状。动态下标写即使保守推进
  MemorySSA unknown channel，只要带精确 key 且 `AliasFacts` 证明其 base 与目标
  global `NoAlias`，就不会阻止 promotion；MemorySSA 不完整、unknown-key clobber、
  may-alias 访问、非 dedicated exit 或无法证明 write-before-exit 时仍跳过。
  对 reset-style 循环，pass 还可以用循环内完整 direct scalar-global 定义作为 seed，
  但 rvalue 必须是自包含常量。完整 MemorySSA 必须证明该定义前没有目标 read，定义
  支配 latch 和所有目标访问；循环必须只有一个外部入口，productive path 的活动退出
  仍按精确 edge slot 写回，而 zero-trip/clean edge 保持直接退出。由于 productive clone
  经共享 bridge 初始化 local 后会回到原 header 并重放 guard，额外要求 guard 只含已有
  有界纯表达式，且每个 guard-defined temp 在全函数唯一静态定义；guard 内 use 必须由该定义
  支配，并在同块中严格晚于定义。这个 replay-stability 证明排除 `t = t + 1` 一类纯但
  非幂等的 guard；非常量 seed、read-before-definition、非支配定义和不稳定 replay
  全部保守拒绝。原定义改写为 local 初始化，只有 active exit 执行最终 global
  writeback，因此不会把零次循环变成一次内存访问。为暴露 helper 内存区域，
  `LoopBitwiseDigitReduction` 后固定按 `SimplifyCfg -> InlineSmall ->
  LoopScalarGlobalPromotion` 排序：先删闭式折叠留下的死 CFG，再在既有增长门槛内内联，
  最后执行仍受单 key 压力上限约束的 promotion；
- `LoopFirstGuardPeel`：在 loop fixed point 与 global promotion 之后处理严格的
  首迭代相关 guard。它只接受 SCEV 证明为 `{S,+,1}`、至少执行两次且无有符号
  溢出的 `i < U` 循环，以及 `i > S`、共同 call block、标量 latch 构成的精确
  CFG；变换只克隆一次 call edge 和至多 4 条 latch statement，使 steady path
  不再执行恒真的 compare/branch。call 参数同时受 8 个参数和 24 个 place/operand
  node 的增长预算约束；每个函数命中一次后立即停止，避免继续消费旧 CFG/SCEV；
- `InlineRecursiveGuards` / `recursive-guard-partial-inlining`：紧接
  `LoopFirstGuardPeel` 运行，只在大递归函数的入口存在至多 2 层、8 条 statement
  的直接 base-return guard 时，把 guard 克隆到已证明重复执行的自递归 call 前。
  guard 只能读取参数和前序 guard temp，只接受便宜的小立即数 i32 比较、加减、
  位运算和移位；load/store、address、move、浮点、cast、乘除余均拒绝。候选 call
  必须位于唯一 latch 的 canonical `{S,+,1}`、`i < U` natural loop 中并支配 latch，
  loop 只能从 header 退出；从最后一个 entry guard 的 non-base continuation 出发，
  任一可返回路径还必须先到达该 loop header，归纳变量取地址时同样拒绝。令稳态
  call 次数为 `R = U-S`，只有保守递归树下界
  `(R-1)*2 > params + guard_branches + 4*guard_statements` 成立才改写；右侧的 4 倍
  权重覆盖 RV64GC 小立即数物化和 bool normalize，未计入的 ABI move 删除只作为
  额外收益。每函数至多改写 2 个 site，新增上限为 10 blocks、32 locals 和
  32 statements，并继续受 96 blocks、768 statements、256 locals 的函数总上限
  约束。base 边直接接原 continuation，non-base 边保留 residual call，因此不会
  复制大数组 body 或栈帧；`STARLIGHT_DISABLE_RECURSIVE_GUARD_INLINE` 可用于 on/off
  汇编和 QEMU 二分；
- `LoopModularRecurrenceCollapse`：在 late cleanup 的第二次 `SimplifyCfg` 后识别
  单块纯递推 `x = (x + C) % D` 与 0-based unit induction。它原样保留第一次
  wrapping add/remainder，再把有界的剩余迭代汇总为 `remaining*C`、一次 add 和
  一次 remainder，从 CFG 中删除热 backedge。合法性要求正数 `0 < C < D`、支配
  且重入必经的 induction 初始化、可沿唯一 copy/remainder 定义链证明的 trip
  上界、所有汇总中间值均可表示为 i32、无 address-taken/内存/call/额外 statement，
  并对 exit live-out 做精确修复；最后一次 pre-remainder add 若 live-out 则拒绝。
  pass 不新增 local，每函数改写一次后停止使用旧 CFG/LoopInfo，且可用
  `STARLIGHT_DISABLE_LOOP_MODULAR_RECURRENCE_COLLAPSE` 做 on/off 二分；
- `LoopSimplify`：为 natural loop 插入唯一 preheader，必要时拆开从 loop 外
  进入 header 的条件边；当前不重写 latch 或 dedicated exits；
- exact polyhedral legality substrate：`src/mir/analysis/polyhedral.rs` 及其子模块提供
  exact integer/rational arithmetic，并把 strict static-control region 中的 counted
  loop、symbol、statement domain 和数组
  byte-offset access 建模为 Presburger set/map。它使用
  有界 Cooper 空集判定、i32 no-wrap obligation、schedule tree 与完整
  access-pair 枚举；每个 region 的 RAW/WAR/WAW 关系都必须证明，调度
  合法性才能成为 rewrite 的前提。非 affine control/access、unknown base、
  call、raw pointer store、无法证明 no-wrap、表示上限或 solver/work budget 耗尽
  都 fail closed；`Unknown` 不得当作无依赖。`PolyhedralDetect` 可以独立
  统计 SCoP、identity schedule 和拒绝原因，但默认 O1 不额外运行它；
- `PolyhedralFusion` / `polyhedral-fusion`：在地址还保持多维 `Place`
  时，处理相邻、equal-control 的两个二维 perfect sibling SCoP。两侧必须
  各自只有一段直线 body，不得存在可观测 iterator live-out、scalar
  冲突或带额外副作用的 connector，并且至少存在一对同地址的
  producer-write / consumer-read。当 complete A×A dependence proof 成功时，
  pass 直接把 consumer body 插入 producer body，再由紧后的 CFG、
  load/store forwarding 和 dynamic-place DSE 清掉整个第二 loop phase 及
  中间 memory round trip。只有 exact dependence 或 schedule legality 返回
  `Unknown` 时，才允许使用独立的 runtime-versioned fallback；`IllegalSchedule`
  与分析 contract 错误仍然硬拒绝。所有可冲突 access 必须具有相同
  `base + inner_stride * (radix * i + j)` row-major map，左右对应循环控制
  必须相同，两维都必须是 zero-based unit-step。矩形域 `[0, rows) ×
  [0, cols)` 的一次性 guard `cols <= min(radix)` 必须证明 map injective，
  outer row count 不需要等于 inner column count。fast path 克隆并融合原
  producer nest，slow path 保留原始两个 nest；克隆上限为 8 blocks /
  64 statements，guard 可覆盖的 max extent 小于 4 时也拒绝。
  `STARLIGHT_DISABLE_POLYHEDRAL_FUSION` 保留 on/off 二分，stats 区分 direct、
  versioned、guarded conflicting pairs 和各类合法性/增长拒绝；
- `PolyhedralInterchange` / `polyhedral-interchange`：处理严格矩形、inner bound
  不依赖 outer iterator 的两层 SCoP。pass 对完整 RAW/WAR/WAW 关系证明
  `[inner, outer]` schedule 的 lexicographic legality，同时要求每一条真实
  memory stream 的新 inner-loop byte stride 不更差，且至少一条 stream 从
  `>= 64` bytes 改善到 `<= 4` bytes。rewrite 只交换已验证的 start、
  guard 和 update bundle，不新增 block/local；triangular domain、iterator live-out、
  任一依赖/solver `Unknown` 或局部性倒退都拒绝。
  `STARLIGHT_DISABLE_POLYHEDRAL_INTERCHANGE` 可用于汇编二分；
- `LoopGlobalValueHoist`：在 `loop-simplify` 之后、`licm` 之前运行，把
  natural loop 中反复读取的只读 scalar global 复制到 preheader temp。它只接受
  唯一 goto preheader、loop 内无 call/unknown store、且 `AliasFacts` 证明
  loop 内写入不会 may-alias 该 global 的情况；因此 `gameoflife` 中写
  `sheet1/sheet2` 时仍可 hoist `width/height`，但同一 global 被写或经未知指针
  store 时会保守跳过。对 address-strength reduction 产生的间接 `Store`，
  pass 会保留 `AddressOf`/pointer-copy 链证明的整个 global/local object base，
  因而写入另一对象不再阻止 scalar global hoist；冲突 provenance、参数指针和
  从内存读取的 pointer value 仍为 unknown。这个 pass 只做当前 scalar MIR 优化；
- `LoopInvariantCodeMotion` / `licm`：对有唯一 preheader 的 natural loop，
  保守提升 loop-invariant temp 表达式；
- `BoolBranchSimplify`：把唯一前驱的 `if cond { x = 1 } else { x = 0 }`
  形态收敛为局部 bool 值赋值；
- `BoolCfgCanonicalize`：把短路值表达式生成的固定 `&&` / `||` CFG 形态
  收敛为 `bitand` / `bitor` 标量 MIR，再交给后续 pass 清掉空块；
- `FunctionDce`：从 `main` 出发保留仍可达的用户函数，删除被内联或
  cleanup 后不再被调用的小函数，降低汇编体积；
- `InlineSmall`：在 `-O1` 中运行两次。第一轮在 `TailRecursionElim` 前，
  处理已经非递归的小 helper；第二轮在 `TailRecursionElim` 后，让刚被
  消成 loop 的小自递归函数进入 caller，再交给 `FunctionDce` 删除无调用
  函数。对单 block、无 call、无内存访问、无本地聚合 object、只含局部标量
  表达式的 tiny leaf helper，pass 使用更高的 caller block/statement 预算；
  递归判定和普通小函数预算仍保持原来的保守边界；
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
  被跳过的实参副作用。常量 helper 被替换后，再由 `FunctionDce` 删除无调用的
  函数符号；
- `DeadTempElim`：删除无 use、无副作用的 temp 赋值；
- `LargeZeroInitLoop`：在 LIR lowering 前把局部大块 `ZeroInit` 降成
  pointer/count 形式的顺序清零循环，避免后端把大数组初始化展开成海量
  store；小数组仍保留 `ZeroInit`，由后端直接展开；
- `TailRecursionElim`：只处理直接尾递归，把
  `call current_fn(args); return result` 改写为参数/局部赋值后回到函数
  入口循环头。它不识别 sibling recursion、continuation 或特定 benchmark
  的递归求值形态；
- `LoopUnrollAndJam` / `loop-unroll-and-jam`：对严格的两层矩形 i32
  multiply-accumulate nest，主路径把相邻四个外层输出 lane 合并到同一个
  inner loop。四条 lane 共享一个只读输入 load 和一个 inner branch，各自保留
  独立 accumulator，product/add temp 则在 lane 间复用。factor-4 guard 失败后先
  进入一次 factor-2 cleanup，最后由原 step-1 loop 处理 0..1 个剩余输出；因为
  factor-2 路径入口已知 `j + 3 >= bound`，它执行一对后不会再进入。
  该 pass 只接受从 0 开始、单位步长、
  同一 loop-invariant bound、精确二维 base、`C[row][k] * A[k][j] -> A[row][j]`
  的固定 MIR 形状；call、raw store、额外内存操作、非矩形域、
  row stride `<= 3`、
  可能的跨 lane 冲突和 lane-private scalar live-out 都会拒绝。变换前还会对原
  outer nest 做 MIR integer peak-live 分析：固定 factor-4 改写最多增加 7 个
  活跃整数值（三个邻接 index、三个 accumulator 和一个 shared load），
  并为后续地址降低和 ABI 临时量保留 5 个 GreedyRA 寄存器；原峰值加 7
  超过 20 时
  就以 `rejected_pressure` 拒绝。每次改写后立即停止消费旧 CFG/LoopNest/SCEV
  snapshot；`STARLIGHT_DISABLE_LOOP_UNROLL_AND_JAM` 可用于二分，stats 会分别
  记录 control/body/latch/scalar/dependence/pressure 拒绝原因。该 pass 还接受严格
  三角域 `j=i+1`、共享 `k` 上界的 pointwise row update：四个相邻 `j` lane 共享
  `B[i][k]` load 和 inner-loop control，各自保留 `A[j][i]` factor、destination
  cursor 与 store；factor-4 后同样有 factor-2 cleanup 和原 scalar tail。精确
  AliasFacts 必须证明 factor 对象与 source/destination 对象分离，并证明同一对象的
  source row `i` 与 destination rows `j>i` 不重叠。`h-10-01` 热 body 从 36 条降为
  25 条，load 从 8 次降为 5 次，定向 QEMU 五次样本的中位吞吐提高约 7.97%，但
  编译器发射的静态指令条目由 242 增至 385，因此代码增长仍是后续
  BOOMv3/I-cache 接受门；
- `SimpleLoopUnroll` / `simple-loop-unroll`：除原有带精确 scalar tail 的
  factor-2 路径外，还会完全展开 SCEV 已证明为 `{0,+,1}`、直接常量 trip count
  不超过 5 的单块 memory-fed scalar recurrence。完全展开后的 statement 总数不得
  超过 50；induction/condition 一旦取址、condition 在 body 中可见或被重定义就退回
  factor-2。变换按原迭代顺序复制 statement，保留 induction 的最终值，并显式把
  condition 写成原 exit compare 的 false 值。`conv2d` 的 interior `kc=5` 路径因此
  删除全部 pair/tail backedge；最终 RA 保持 0 spill/reload，`.text` 增长 24B，
  `conv2d-1/3` 的定向 QEMU 吞吐分别提高 7.91%/2.15%；
- `LoopBranchReductionJam` / `loop-branch-reduction-jam`：处理带纯条件 diamond
  的两层 crossed matrix reduction。它把相邻两个输出列放进同一个 inner loop，
  共享与列无关的 predicate 输入、归约输入和 inner loop control；两条 lane 的
  predicate 与 accumulator 仍保持独立。CFG 为 lane-one 保留 shared/unshared
  两条路径，所以只有至少一个 predicate 为真时才读取归约公共值，both-false
  路径不会投机 load。legality 要求两个循环均从 0 开始、步长 1、共享同一
  loop-invariant bound，predicate 精确为纯 i32 `mul % 2 == 0`，true edge 精确为
  一个 crossed matrix MAC，三个二维对象有 AliasFacts 可证明的互异 base，且没有
  call、store、额外控制流或 lane-private live-out。原 outer header 先证明
  `j < bound`，再计算 `j + 1`；失败边进入原 step-1 body，因而 odd tail 与 i32
  边界均保留。变换同样经过 MIR peak-live gate，并在一次命中后停止使用旧分析；
  `STARLIGHT_DISABLE_LOOP_BRANCH_REDUCTION_JAM` 可独立做 on/off 汇编比较；
- `LoopBranchlessReduction` / `loop-branchless-reduction`：把 innermost、唯一 latch
  自然循环中的严格两级短路条件归约
  `if (p && q) acc += value` / `if (p || q) acc += value` 改成
  `predicate = p & q`（AND）或 `predicate = p | q`（OR），再执行
  `mask = -predicate; acc += value & mask`，从稳态路径
  删除两条数据相关分支。两个 predicate 必须分别是单定义单使用、结果规范为
  0/1 的纯 i32 比较，第二个 predicate block 只能包含该比较；load、call、浮点、
  cast、division/remainder、`Move` 和其他可能有副作用或 trap 的 RHS 均不投机。
  update 必须精确为直接或单 temp-copy 的 wrapping i32 `acc += value`，accumulator
  不得 address-taken，second/update 还必须具有精确 predecessor 集。为保证变换处于
  热稳态，join 必须就是唯一 latch、head 必须支配 latch，冷侧 diamond、nested
  owner 和 multi-latch 均拒绝。整数压力的全函数 liveness 每函数只求解一次，再对
  候选 loop 查询 peak；现有 peak 超过 21 时为三个 mask temp 和后端地址临时量保留
  空间并拒绝。huffman-01/02/03 的 5x5 QEMU SysY-time on/off 中位数从平均
  91.355ms 降到 82.218ms（耗时 -10.00%，吞吐 +11.11%），最终汇编无新增
  spill/reload/store，frame 仍为 64B；代价是 `.text` +106B。可用
  `STARLIGHT_DISABLE_LOOP_BRANCHLESS_REDUCTION` 独立二分；
- `LoopBitwiseDigitReduction` / `loop-bitwise-digit-reduction`：在 loop optimizer
  已完成 branchless reduction 和标量 cleanup 后，识别精确的 32 轮 signed i32
  二进制 digit AND/OR 归约。原循环必须从 `counter=32`、`result=0`、`power=1`
  开始，每轮按同一旧值执行 `% 2` 和 `/ 2`，以 `remainder == 1` 得到规范 0/1
  predicate，经 `bitand`/`bitor`、负掩码和 `power << 1` 累加；CFG 还必须是唯一
  goto preheader、单 header/body/backedge 且 body 无侧入口。SysY signed remainder
  使负数每一位只可能为 0 或 -1，因此闭式不是直接对原输入做位运算，而是先计算
  `nonnegative_mask(x) & x`，再做 AND/OR；这也覆盖 `INT_MIN`。除 result 外，所有
  loop-defined scalar 都必须在 exit 后先定义后读且不得 address-taken，否则拒绝；
  非 32 轮、XOR、额外 statement/call/memory effect 和多 latch 同样拒绝。rewrite
  复用六个已证明死亡的循环临时量，不增加 local，并清除不可达 header/body；寄存器
  压力由开关 A/B 的 GreedyRA 统计单独验证。huffman-01 的 on/off 5×3 QEMU
  wall-time 从 106.678ms 降到 42.881ms（耗时 -59.8%，约 2.49×），最终版同编译器
  开关 A/B 的静态汇编从 686 条降到 569 条，所有函数保持 0 spill/reload/store；可用
  `STARLIGHT_DISABLE_LOOP_BITWISE_DIGIT_REDUCTION` 独立二分；
- `LoopStencilInteriorVersioning` / `loop-stencil-interior-versioning`：识别严格的
  四层 `row/column/kernel-row/kernel-column` 奇数方形 stencil，把每个输出点版本化
  为 check-free interior tap loop 与原 boundary-checked slow loop。它只接受四个
  0-based unit induction、相同 row/column bound、相同常量奇数 kernel extent、
  精确 `rr = row + kr - pad` / `cc = column + kc - pad`、完整的四个短路 bounds
  guard，以及 `extent = 2 * pad + 1`。dispatch 必须先证明 `N >= extent`，之后才
  计算 `N - pad`；`pad <= row,column < N-pad` 与 tap 域共同证明 fast path 中四个
  坐标 branch 可全部删除。slow path 原样保留 small-N 和边界语义；clone statement
  数、dispatch live pressure 和 guard local 的唯一 def/use 都有硬门槛；直接常量
  `N < extent` 会在 clone 前作为空 fast domain 拒绝。坐标 affine 展开保留 statement
  位置，同 block 依赖必须先定义后使用；片段外常量必须是函数内唯一 reaching def，
  且在同 block 位于 use 前或从其他 block 严格支配 use。compiler-owned marker 绑定到
  原 slow nest 的 unique-preheader/dispatch edge，防止两轮 loop fixed point 重复
  版本化，同时不阻止同一函数中的另一个独立 stencil；
- `LoopStrengthReduce` / `loop-reduce`：在可证明安全的循环中把重复数组地址计算
  降成递推地址，当前覆盖保守的自然循环、部分条件 latch、邻接 index 和
  `row + col` 这类 loop-invariant prefix flat index，也接受正整数常量 scale
  的 `col * k + c` 并把递推步长规范成 `stride * k`；candidate gate 是
  pressure-aware，候选数少时保留 single-use 指针递推，候选数多时只保留
  至少两次使用的地址，避免为一批单次访问增加过多 live pointer；嵌套 loop
  的 exit 如果只能经唯一 preheader 再回到 loop，则允许，因为 preheader 会
  重建递推指针；这种 nested reentry 下的 single-use 候选默认只在递推步长
  大于 1 且 target 不经过 `Deref` 时放行。另一个放宽是同一 inner loop
  中有 2 到 4 个 stride-1 co-walking 直接数组候选时一起放行，例如
  `C[row][j] = A[row][j] + B[row][j]`，用几条 row pointer recurrence 替代
  每轮重复 row-base 和 column offset 计算；此外，如果同一 induction 已有一个
  原始地址形状确为 nested、stride 大于 1 且自身可盈利的 single-use row cursor，
  则最多额外接纳一个 nested stride-1 co-walker；flat affine prefix 在规范化后
  形成的合成 nested target 不具备 anchor 资格。对于 inlined pointer 参数常见的
  两条 nested stride-1 单次访问流，pass 还会在候选总数不超过 4 时只接纳“恰好
  两条”的成对 cohort：两个递推 `addi` 取代两组每轮 `slli + add`，而单条或三条
  这种可选流仍拒绝；计数会先排除 induction 更新后才出现的非法 key，避免合法流
  与非法流凑成伪 pair。成对 cohort 还要求现有 MIR integer/pointer peak-live 加上
  新增可选游标后不超过 20，为 GreedyRA 的 25 个整数寄存器保留 5 个后端临时量。
  整个 cohort 仍受 4 个实际
  loop-carried cursor 上限约束。这个上限在 constant-prefix 合并后计算；rewrite
  会先在克隆 statement 上执行与正式改写相同的 place 选择，删除已被完整 nested
  cursor 遮蔽、正式改写后不会出现的 parent cursor（例如 `A[k]` 位于已改写的
  `A[k][j]` 之下）。只有这样得到的真实 cursor 集合不超过上限时，才保留可选的
  mixed co-walker。没有上述 cohort/anchor 的单个 stride-1 候选仍拒绝，避免给简单行扫描
  增加额外 live pointer；绕过 preheader 的 reentry 和含 call 的 loop 仍拒绝，避免
  指针状态错误或跨 call live range 增加 callee-saved 压力；该 pass 现在
  允许小型 branchy innermost loop，不再要求 loop body 必须接近线性 CFG，
  但 block 数仍有上限，并继续依赖同一套 latch/reentry/call/candidate guard；
  如果同一迭代里 induction 已经先被更新，再出现同一个地址候选，则拒绝该
  候选，避免把 `i = i - 1; a[i]` 错当成从 `&a[start]` 开始的递推；它的
  induction 来源已接到 `ScevAnalysis` 的 `{start,+,step}` addrec。当前
  ScalarEvolution 不只接受相邻的 `tmp = i + c; i = tmp`，也接受同一 latch
  block 中延迟的 copy-chain update，例如
  `next = i + 1; ... use next ...; i = next_copy`，
  只沿同 block 已见定义追溯少量 copy，不跨 block 或 unknown rvalue。该 pass
  还会从 inner preheader 及其唯一直接前驱按执行顺序收集单定义 i32 temp 的常量
  prefix 关系；root 或派生值在 cursor seed 前被重定义时立即作废。当两个候选
  具有相同 base、element、inner induction 和 stride，且精确的有符号字节偏移在
  RV64GC imm12 的 `[-2048, 2047]` 范围内时，只保留一个 loop-carried cursor，
  另一个访问固定复用删除候选时选中的同一 anchor。侧路定义、多定义、seed 前
  root 改写、不同 base/stride 和超出 immediate 范围的候选保持独立，
  `constant_prefix_cursors_coalesced` 记录实际合并数，
  `shadowed_cursor_candidates_pruned`、`mixed_cowalk_candidates_retained/dropped` 与
  `paired_nested_cowalk_candidates_retained` 记录游标筛选的最终决策；
  `paired_nested_cowalk_candidates_rejected_pressure` 记录压力拒绝数。
  对必须经 unique preheader 重入的 inner loop，pass 还允许一个严格受限的
  dynamic streaming-store cursor。循环必须只有一个 natural-loop header 和一个
  induction；SCEV 必须给出常量起点、`+1` 更新和精确 latch，且 preheader 中真正
  reaching 的最后一次 induction 定义必须就是同一个常量。RangeFacts 必须从唯一
  出口的 header `i < bound` 或 rotated latch `i + 1 < bound` 证明至少三次迭代。
  比较及 bool wrapper 只沿使用点之前、同一 block 的 reaching definition 回溯；
  induction、guard chain 或 bound 一旦 address-taken，或 bound 在 guard block
  内被定义，立即拒绝。整个 loop 只能有一个 raw affine candidate，且必须是
  unit-stride、single-use、single-write、非 invariant-fill 的动态 store；store
  所在 block 还必须支配 latch，使每次 cursor update 都对应一次实际 store。
  新增 cursor 后 MIR integer/pointer peak-live 不得超过 20；其他孤立 stride-1
  candidate 仍保持拒绝。`streaming_store_candidates_considered`、
  `streaming_store_candidates_rejected_control`、`streaming_store_pressure_checks`、
  `streaming_store_existing_integer_pressure`、
  `streaming_store_candidates_rejected_pressure` 与
  `streaming_store_candidates_retained` 记录这条例外的完整准入过程。
  后续 copy propagation 把 `AddressOf(Deref(pointer))` 归一为同一个 pointer copy，
  并把该副本传播进解引用；这条恒等式不访问内存，用于避免 cursor 改写后重新留下
  后端 `mv`。在 h-10-01/02/03 的 TRSM 热循环中，稳态汇编从每 inner iteration
  11 条降到 9 条，无新增 spill，frame 保持 48B；7 批、每批 10 次的 QEMU SysY
  timer 中位数变化为 -0.13%/-0.10%/-0.09%，处于本地噪声内，因此该变换的接受
  依据是已证明的动态地址指令删除和 BOOM v3 前端/整数发射减压，而不是 QEMU
  wall-time 声称。该 pass
  还请求 `LoopAccessAnalysis` 并记录 `loop_accesses_seen`，用于判断真实
  performance case 中有多少 indexed access 已进入 affine memory-access 事实链；
- `LoopCarriedStoreForwarding` / `loop-carried-store-forwarding`：紧接
  `loop-reduce`，把严格双块循环中的 distance-one `load P[-1]` 替换为上一轮
  must-store `P[0] = V` 的寄存器值。它只接受唯一 preheader/header/latch/exit、
  纯 i32 guard、唯一 `P = &P[1]` 更新，以及顺序固定的单 load、单 store、指针更新；
  首次 guard 在 preheader 原样计算，false 直接退出，true 才执行一次 seed load，
  因此 zero-trip 不会投机访存。目标对象必须有精确 alias key；除目标 store 外，
  任一 may-alias write、unknown store、zero-init、call 或 projected integer pressure
  超过 20 都拒绝。`sl1/sl2` 的稳态循环因此从 21 条/7 load 降为 20 条/6 load，
  frame/callee-save 不变且无 spill；与无用全局初始化写删除组合后，相对原基线的
  QEMU 耗时分别下降约 20.84%/20.57%；
- `IndVarSimplify` / `indvars`：消费 `ScevAnalysis` 的 `{start,+,step}`，只在
  单定义 temp 的所有 use 都位于同一 block 且在定义之后时，把
  `tmp = induction * c` 改成 preheader 初始化的 `mul.rec` 加 latch
  `mul.rec += step * c`。该等价性在 32-bit two's-complement 模环上成立；
  pass 跳过含 call、绕过 preheader reentry、零/一 scale 和 induction 已先
  更新的候选，避免为不确定 loop 状态增加 live range；
- `MaterializeRepeatedLoads`：把 alias 可证明稳定的重复 scalar load
  materialize 到 temp，降低 LSU 压力；除同一 basic block 外，它还允许沿
  唯一前驱/唯一后继的 `goto` straight-line chain 传播 cached load。它不跨
  call、branch join 或 may-alias write；
- `ScalarCanonicalization`：集中承载局部代数、常量和 range-driven 标量规则。
  每条规则必须声明 scalar-only change，保证结构性分析缓存能在 pass 间复用；
- `ReuseUpdateStoreAddress`：复用 update-store 形态中的地址计算，减少
  重复 `Index` 降级成本；
- LIR cleanup / backend peephole：O1 LIR lowering 后会做块内 vreg copy
  propagation 和 dead vreg 赋值删除；最终汇编 cleanup 继续删除 `mv x, x`、
  跳到下一条 label 的 `j`、显然冗余的 `addi x, x, 0`，并在地址寄存器
  已死时把相邻 `addi addr, base, imm; load/store off(addr)` 折成单条
  带偏移访存；当 `li/add/addi/load/la` 等单定义指令后紧跟 `mv`，且原
  目标寄存器之后已死时，会把定义直接改到 `mv` 目标上；`li r, 0; sw r`
  在 `r` 已死时改成 `sw zero`，减少 BOOMv3 前端和 rename 阶段的无用 uop；
  如果 long-branch 规划因为 machine-instruction upper bound 生成了
  `branch-to-skip + lla + jalr` trampoline，但最终汇编布局证明目标仍在安全
  条件分支范围内，cleanup 会把它缩回单条条件分支；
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
  少掉固定 prologue/epilogue 指令，同时不破坏多参数 SysY 函数的 ABI。
  对带纯标量 base guard 的小型递归/尾递归 CFG，O1 还会有界克隆共享 guard、
  在唯一 frame gate 切分整数 live range，并在 RA 后重新证明 call、frame index、
  `sp/s0` 和所有显式/隐式 callee-saved 使用都位于闭合的 framed region。证明成功
  时 base return 直接 `ret`，prologue 下沉到一次性 gate，framed return 仍走公共
  epilogue；出现 spill rewrite、callee-saved guard、framed/unframed reconvergence
  或最终 frame plan 退回入口时，整个 pre-RA 候选事务回滚。guard clone 明确拒绝
  load/store、call、frame/SP/S0 与 `auipc` 等位置相关指令；存在未建模的可达
  `jalr` exit 时 frame planner 保守回退入口建帧。分支距离上界同时计入下沉的
  prologue、大 offset memory 序列、多环 parallel copy 和 jump-table default edge；
- backend lowering：数组 index 常见路径不再用 `sp` 临时保存 base，2 的幂
  stride 使用 shift；正二次幂 signed div/rem 通过
  `sign = x >> 31; bias = sign >>> (32-k)` 在一条 `srliw` 中生成向零
  截断所需的 `0` 或 `2^k-1`，不再物化大 mask。对 mask 可用 `andi`
  表示的余数，直接使用 `((x+bias) & (2^k-1)) - bias`，删除商
  回乘的一条 `slliw`；超过 immediate 范围时保留原有商回乘路径。
  负除数仍使用 `divw/remw`；`x % 2` 使用
  `(x & 1, sign, xor/sub)` 的 branchless signed remainder lowering，避免先
  materialize quotient 再 shift back；`x / 3` 使用 64 位乘法高半部和符号
  修正替代 `divw`，且中间乘积 vreg 按 64 位 scratch 处理，避免 spill 丢失
  高位；store-through-address 使用 scratch register 保存待写整数值，避免每次
  写内存都 push/pop 栈顶；simple i32 binary operands 直接按 `lhs -> t0`、
  `rhs -> t1` 发 named-register 指令，避免旧 two-address 路径中固定的
  `mv t1, t0`；常量下标的
  `Index(Deref(simple_ptr), const, stride)` load/store 在 offset 落入
  imm12 时直接使用 `imm(base)`，不再先生成元素地址再访问 `0(addr)`；常量
  cursor step 的最终 byte displacement 超出 imm12 但可表示为 i32 时直接
  `li byte_offset; add`，不再先物化元素下标再做 shift/multiply；常量
  RHS binary 的特化路径会先判断该 opcode/constant 是否能直接 lowering，再
  materialize lhs，避免不支持的 `mul/rem` fallback 把同一个 global/array lhs
  load 两遍。RV64 hard-float 参数分类由 caller/callee 共用同一状态机：`fa0-fa7`
  用尽后的 float 按 psABI 回落到剩余 `aN`，两组参数寄存器都用尽后才共享递增的
  栈参数 cursor。

当前稳定流水线已经包含：

- scalar SSA construction：`src/mir/ssa/` 负责 phi placement、
  dominator-tree rename 和 out-of-SSA 所需的 value/memory object 元数据；
- SSA cleanup：`--emit-ssa -O1` 和 `-S -O1` 会运行 trivial phi elimination、
  SCCP、instruction simplification、SSA CFG cleanup、global CSE 和 DCE；
- conservative alias analysis：`src/mir/analysis/alias.rs` 把 memory object
  归一为 local/global/deref-local/const-index/unknown；不同 local/global
  证明 `NoAlias`，相同 exact key 证明 `MustAlias`。对 DSE 在单个 acyclic
  region 内看到的、完全相同且地址依赖只来自 stable scalar `Copy` 的
  dynamic `Place`，AA 还能
  生成可按 local 重定义失效的 exact key；不同动态下标之间、pointer param、
  未知 provenance 的 deref 和复杂 index 仍保守 `MayAlias`；
- MemorySSA / ScalarEvolution：作为 legality substrate 支撑 DSE、
  load/store forwarding、保守 LICM、loop address/scalar strength reduction
  和 repeated-load materialization。这两个通用分析的覆盖面仍然保守：
  unknown call、unknown base 或 symbolic write overlap 都必须作为 legality
  rejection，而不是进入 speculative rewrite；
- exact SCoP / Presburger analysis：在 CFG、dominance、LoopNest、SCEV、AA 和
  range fact 上构建的严格 affine region adapter，已包含 exact arithmetic、
  带合同的 Presburger set/map、
  有界 Cooper solver、no-wrap proof、完整 RAW/WAR/WAW dependence 以及 identity /
  permutation/fusion schedule legality。它目前只由已接入的 fusion/interchange
  consumer 在 strict SCoP 上使用；它的存在不代表任意 loop nest 都可重排；
- Machine backend：`src/codegen/riscv/machine/` 已承载 Machine IR、
  verifier、liveness、allocation matrix、GreedyRA、spill rewrite、Machine
  local scheduling、frame finalization 和 emission。

早期比赛定制、代码增长型 loop transform 和重复的轻量常量传播已从稳定流水线
移除。后续如果要恢复某类热点优化，应先接入通用分析、pass stats 和独立
benchmark 证据，而不是把源码名字或样例形态写死进默认 pipeline。

当前尚未实现的升级包括 MemorySSA clobber walker / object-base epoch、复杂 AA、
通用多层 tiling/strip-mining、skew/wavefront scheduling、runtime pointer-alias
versioning、live-range splitting、RVV reserve path 和更强 scheduler；它们都需要先补齐各自
legality、局部增长/压力门槛、pass stats 和独立回归测试。当前的
runtime-versioned fusion 只证明 dynamic extent 下 row-major map 的 injectivity，它不是
pointer-alias versioning；factor-4 unroll-and-jam 也是一个有严格 matrix-access 合同的
consumer，不是通用 polyhedral tiler。不要把源码名字或样例形态写死进默认
pipeline。

Benchmark 结果解释要区分三类情况：现有 expected 是否可信、StarLight
是否和可信 oracle 一致、双方都正确但 StarLight 较慢。Runner 会把 SysY
`main` 返回值追加进 `actual.out`，所以普通非 0 返回值不是进程错误，应交给
output diff 判定。默认 `BENCH_OUTPUT_ORACLE=auto`：如果存在 `.out` 且
StarLight 与 expected 完全一致，则用 expected；否则改用 GCC 输出做差分
oracle。`BENCH_OUTPUT_ORACLE=expected` 才是严格 expected-output 检查。
timeout、compile/link fail 和输出不一致都会保留产物但不计分。

## Known Cleanup Notes

- `docs/cfg-mir.md` 是正式 MIR 设计文档，应保留。
- 历史架构快照、迁移日志、竞品比较和旧路线图已经从 `docs/` 删除；当前事实以
  `docs/compiler-architecture.md` 为准，优化执行以
  `docs/superpowers/plans/2026-06-22-hotspot-optimization.md` 为准。
