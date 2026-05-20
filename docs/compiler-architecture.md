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
MIR/SSA/LIR 局部优化和目标相关清理；不做 MemorySSA、图染色寄存器分配
或复杂循环变换。

MIR O1 由 `src/mir/pass_manager.rs` 中的 `run_mir_pipeline` 驱动，
`src/mir/passes/pipeline.rs` 负责维护 pass 顺序。默认路径不额外运行
MIR verifier，以兼容第一个 CFG cleanup 前仍保留的语义不可达块；
`--verify-each` 会在每个 pass 后再次验证。
`--dump-before <pass>`、`--dump-after <pass>`、`--print-pass-stats` 和
`--time-passes` 只向 stderr 输出调试信息，不改变 `-o` 文件内容。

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
slot、hole、fixed physreg use/def 和 call-crossing 信息。数组、全局对象和
被取地址的 local 仍保留显式内存身份。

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
  -> Frame layout finalization
  -> RVC compression
  -> Prologue / epilogue insertion
  -> Machine assembly emission
```

当前实现状态：

- 已有：MIR O1 passes、可 dump 的 LIR、frame object discovery 的保守子集、
  Machine lowering、SlotIndex liveness、allocation matrix、GreedyRA、
  spill rewrite、frame finalization、RVC compression 和 Machine emitter；
- 还没有：真实 live-range splitting、profile-guided block layout、完整
  machine combiner 和 RVV/SIMD。

LIR 仍然是可产物化的后端边界，但默认发射输入已经是 Machine IR。后续不应
恢复旧 LIR string emitter；目标相关改进应落在 Machine lowering、GreedyRA、
compression 或 Machine peephole 上。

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
RUNS=5 BENCH_ITERATIONS=5 TIMEOUT=60s scripts/docker-test.sh bench Test_Cases/RISCV-1 temp_result/docker-bench-vs-gcc
```

默认 `scripts/docker-test.sh` 会继续执行所有 suite：Rust checks、
`Test_Cases/functional`、可挂载时的 neo functional，以及
`Test_Cases/h_functional`、`Test_Cases/RISCV-1`、`Test_Cases/RISCV-2`
三组 GCC `-O2` baseline。总汇总写入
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
  normalize、copy 链和重复纯表达式；`CseLocal` 会对交换律安全的纯二元
  表达式做 key 归一，以复用 `a ^ b` / `b ^ a` 这类同块计算；
- `SccpLite`：在 CFG 上传播局部常量，能把常量 `SwitchBool` 直接改写为
  `Goto`，再交给 `SimplifyCfg` 删除不可达边；
- `DigitExtract`：在 `-O1` 中识别比赛 radix sort 的纯标量
  `getNumPos(num, pos)`，把 call terminator 改写成 MIR 内部
  `mul/shr/bitand/shl/sub` 序列，并为 `pos >= 8` 和 `pos < 0` 保留
  原始边界语义，避免小函数内联后仍执行 `pos` 次 `/16` 循环；
- `LoadStoreForward`：在单个 basic block 内转发完全相同 place 的安全重复 load；
- `DeadStoreElim`：在单个 basic block 内做 exact-alias DSE，只删除
  非 address-taken scalar local、global 或常量下标对象上被覆盖且中间无读的写；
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
  函数。该策略不放宽递归判定或内联预算；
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
  `row + col` 这类 loop-invariant prefix flat index；candidate gate 是
  pressure-aware，候选数少时保留 single-use 指针递推，候选数多时只保留
  至少两次使用的地址，避免为一批单次访问增加过多 live pointer；
- `ReductionExpand`：只处理 `i32` 加法 reduction，把单 accumulator 拆成
  两个独立 accumulator。正确性依赖模 `2^32` 加法结合律；浮点、
  混合加减和 accumulator 参与地址计算的循环都跳过；
- `LoopUnroll`：只作为纯 scalar loop 的小型通用展开。它能识别
  bottom-tested 与 header-tested while，但只要 loop 读写 memory 就拒绝；
  memory loop 必须由 loop-address、LICM、load materialization 或后续
  memory-aware unroll 成本模型处理；
- `run_o1_passes` 在 `ReductionExpand` / `LoopUnroll` 后重跑 scalar cleanup。
  loop 复制后的 MIR 必须先清掉局部 copy 和死 temp，再进入 SSA/LIR 和
  寄存器分配；memory/loop-address pass 不在这个阶段二次运行；
- `MaterializeRepeatedLoads`：在同一 basic block 内把 alias 可证明稳定的
  重复 scalar load materialize 到 temp，降低 LSU 压力；它不跨 call 或
  may-alias write；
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
- machine frame emission：没有 call、frame object、outgoing stack arg 和
  callee-saved 使用的 leaf function 不再建立栈帧；有 frame 但无 call 的
  leaf function 不保存/恢复 `ra`。这让 `_or` 等 crypto helper 和
  `if-combine` 的 leaf frame code 少掉固定 prologue/epilogue 指令；
- backend lowering：数组 index 常见路径不再用 `sp` 临时保存 base，2 的幂
  stride 使用 shift；power-of-two signed div/rem 的大 mask 使用合法
  `li + and`，避免非法 `andi`；store-through-address 使用 scratch register
  保存待写整数值，避免每次写内存都 push/pop 栈顶；simple i32 binary
  operands 直接按 `lhs -> t0`、`rhs -> t1` 发 named-register 指令，避免
  旧 two-address 路径中固定的 `mv t1, t0`；常量下标的
  `Index(Deref(simple_ptr), const, stride)` load/store 在 offset 落入
  imm12 时直接使用 `imm(base)`，不再先生成元素地址再访问 `0(addr)`。

这一阶段参考了 `~/goat_compiler_2025` 的 RV backend pipeline，但只迁移当前
非 SSA emitter 能安全承载的规则：小立即数 `addiw` 合并、简单常量乘法
strength reduction、useless move/fallthrough jump cleanup。goat 的 `Mem2Reg`、
`GVN`、`MemorySSA`、`SCEV` 仍应等 LIR/SSA 和分析基础补齐后再做；当前已落地
SSA dump 上的标量 cleanup，以及 MIR `AliasFacts` 支撑的单块 DSE、
load/store forwarding 和保守 LICM load 判定。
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
