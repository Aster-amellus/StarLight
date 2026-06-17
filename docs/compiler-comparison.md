# StarLight 与本地编译器对比

这份文档把 StarLight 与 `~/compilers` 下三个编译器和 GCC baseline 放在同一张工程地图里。目标不是评价优劣，而是明确 StarLight 当前缺什么、哪些设计可以借鉴、哪些设计不适合直接照搬。

## 对比对象

| 名称 | 路径 | 语言/技术 | 主要特点 |
| --- | --- | --- | --- |
| StarLight | `/home/aster/StarLight` | Rust 1.85，无第三方 crate | typed HIR、CFG MIR、SSA、LIR、Machine RV64GC、GreedyRA |
| Goat | `~/compilers/goat_compiler_2025` | C++，MLIR 风格自研 IR | 结构化 IR + flat CFG 双阶段优化，pass 数多，含 SMT/Presburger/Range/SCEV |
| SystemF | `~/compilers/T202510284206538-834` | Java，ANTLR runtime | query/provider 体系，MIR 到 RV64GC LIR，SSA LIR 图染色 RA |
| GeeCeeCee | `~/compilers/T202510006206148-1184` | C++ | LLVM-like IR，多轮 opt engine，丰富 loop/range/SCEV/IPO，RV 后端后优化 |
| GCC | 系统 `riscv64-linux-gnu-gcc -O2/-O3` | 工业编译器 | 本地 benchmark baseline，不是 SysY 专用编译器 |

## StarLight 当前结构

StarLight 的核心路径在 `src/lib.rs`：

```text
compile_to_asm
  -> build_lir
  -> build_mir
  -> build_typed_hir
  -> optional run_o1_passes
  -> build_ssa / optional optimize_ssa
  -> lower_mir_ssa_to_lir
  -> codegen::riscv::emit_program
```

优点：

- Rust 单 crate，边界清楚，适合快速审查。
- HIR/MIR/SSA/LIR dump 都能从 CLI 直接拿到。
- MIR pass 覆盖了常量折叠、copy prop、局部 CSE、load/store forward、DSE、LICM-lite、loop address/scalar strength reduction、tail recursion、boolean branch 等关键基础。
- 后端已经有 Machine IR、verifier、liveness、spill rewrite、GreedyRA、frame finalization 和 Machine emission。
- 默认后端统一经由 SSA-to-LIR，避免 direct MIR-to-LIR 和 SSA-LIR 两套路线上重复维护。

主要短板：

- MIR alias 仍偏保守，已有 MemorySSA-lite，但没有完整 MemorySSA 或跨函数精细 escape 证明。
- Loop 分析还不是 SCEV 驱动，归纳变量、trip count、loop strength reduction 覆盖不足。
- Range 分析很弱，难以消除长分支梯子和复杂取模/除法约束。
- helper 函数和 bit-manipulation 风格代码仍依赖通用 inline、range、scalar cleanup 和后端 strength reduction；不要按样例或函数名做 idiom 特判。
- GreedyRA 已经可用，但 spill cost、live range split、loop-depth cost 仍弱于竞品的图染色/频率建模。
- 后端调度较少，BOOM 的 dual-issue、LSU、branch predictor 约束还没有进入成本模型。

## Goat：MLIR 风格结构化 IR

Goat 的 README 明确说明它受 MLIR 启发：每个 Op 有一个返回值、若干 operands、若干 regions 和 attributes。前期保留结构化控制流，`pre-opt` 后通过 `FlattenCFG` 展成类似 LLVM IR 的 flat CFG。

### Pipeline

```text
source
  -> handwritten lexer/parser
  -> AST + early const fold
  -> sema with int/float cast insertion
  -> structured Op/Region IR
  -> pre-opt on structured control flow
  -> FlattenCFG
  -> opt on flat CFG
  -> RV/ARM backend IR
  -> backend inst combine / RA / peephole / dump
```

Parser 在 AST 完整产生前就开始常量折叠，原因是 SysY 数组长度可能依赖 const array 元素，例如 `const int x[2] = {1,2}; int y[x[1]];`。StarLight 把这类语义放到 typed HIR，这更清楚，但意味着 parser 阶段不能利用结构化常量信息做早期决策。

### Pass 体系

Goat 的 `pre-opt` 关注结构化循环：

- `RaiseToFor`：把 while 提升为 for。
- `ArrayAccess` / `Base` / `View`：分析数组访问与 base。
- `Fusion` / `Unswitch` / `LoopDCE` / `Parallelizable` / `Parallelize`。
- `TCO`：尾递归优化。
- `TidyMemory`：结构化内存清理。

`opt` 关注 flat CFG：

- 基础 cleanup：`DCE`、`AggressiveDCE`、`DSE`、`DLE`、`SimplifyCFG`。
- 数据流和分析：`Alias`、`CallGraph`、`Pureness`、`Range`、`SCEV`、`LoopInfo`。
- 全局优化：`GVN`、`GCM`、`LICM`、`Inline`、`LateInline`、`Specialize`。
- 循环优化：loop canonicalization、rotation、unroll 和 empty-loop cleanup。
- 代数优化：`RegularFold`、`RangeAwareFold`、`Reassociate`、`Select`。

### 后端和寄存器分配

Goat 的 RV 后端包含 `Lower`、`InstCombine`、`StrengthReduct`、`RegPeephole`、`RvDCE`、`RegAlloc`。它的 RA 特点是 phi destruction 发生在分配之后：

- 先构建干涉图，同时记录 phi 与 operands 的 co-allocation 偏好。
- 给 phi、li/mov/la/readreg/writereg 设不同优先级。
- 留出 spill register，若 spill 数少，把 spill register 当普通寄存器用。
- 分配后再拆 phi，critical edge 上补 move，环用 spill register 断开。

对 StarLight 的启发：

- StarLight 不一定要立刻改成完整图染色，但应把 phi/copy 偏好、loop frequency 和 spill cost 纳入 GreedyRA priority。
- Goat 的 SCEV/Range/Unswitch 是 `if-combine`、loop address 和通用 bit-manipulation cleanup 的重要参考。
- Goat 的 structured pre-opt 说明：在 MIR 仍保留高层结构时做循环识别，通常比 LIR 后端补救更有效。

不适合直接照搬：

- Goat 的 Op/Region 设计已经深度绑定 C++ class 和属性系统，直接迁移到 StarLight 会破坏当前 Rust IR 边界。
- SMT 求解器成本很高；StarLight 当前更适合实现小型等式库和 range lattice，而不是引入 QF_BV solver。

## SystemF：查询式架构和 SSA LIR

SystemF 文档给出的整体路径是：

```text
CharStream -> AST -> MIR -> RV64GC LIR -> RV64GC Assembly
```

解析使用 ANTLR runtime。系统采用 query/provider 思路：实体和属性分开，主类注册输入 provider，然后查询最终输出。这个结构适合大量 analysis 互相依赖的编译器。

### IR 设计

SystemF 的 IR 简化 LLVM：

- 没有 `i1`，比较结果是 `i32`，0 为假，非 0 为真。
- 整数溢出默认回绕，没有 `nsw/nuw`。
- 用线性 `getptr arr, index` 代替完整 LLVM GEP。
- BasicBlock 不再是 Value。

它后来引入 HIR，用 region 表示结构化控制流：

- `yield`
- `break`
- `if`
- `for`
- `while`

这与 Goat 的 structured IR 思路相似，但更接近“在原 MIR 上加 region”。

### Analysis

SystemF 有明确的 analysis 文档：

- Call graph。
- CFG。
- Dominance 和 post-dominance。
- Frequency。
- Function recursion/repeatable/side-effect。
- Loop analysis。
- Pointer analysis，基于 allocation site 和图闭包。
- Reachability。
- Integer sign。
- Simple loop。

StarLight 当前有 CFG 和 alias facts，但缺少统一 analysis cache/provider。短期不应引入完整 query system；更现实的是给 MIR pass 明确传递或重建小型 analysis，并在文档里说明 invalidation 规则。

### LIR 和 Machine

SystemF 的 RV64GC LIR 仍是 SSA，phi 被翻译为 block 末尾的 parallel move。RA 前做块内调度，以寄存器压力和无依赖指令聚集为目标。寄存器分配基于频率估计 spill 和 call-save 成本，在 SSA 上做图染色。

Machine 层有几个值得借鉴的点：

- 稀疏零初始化：零占比高时用 memset，再填非零部分。
- spill cache：整数和浮点各留寄存器做栈上变量缓存，用 CLOCK 机制淘汰。
- caller-saved 保存按需恢复，连续 call 可以减少重复保存。
- parallel move 用函数图/基环树森林拆环。

对 StarLight 的启发：

- 当前 `LargeZeroInitLoop` 和 const words emission 已有零初始化意识，但 sparse stack/global init 仍可扩展。
- GreedyRA 的 spill rewrite 可以借鉴 spill cache 和按需 caller-save。
- `if-combine` 类问题不只靠 branch peephole，需要 post-condition propagation、dominance/post-dominance 和 frequency 共同支撑。

## GeeCeeCee：多轮 LLVM-like 优化

GeeCeeCee 的 `src/lib.hpp` 展示了实际 pipeline：

```text
source
  -> lexer/parser/visitor
  -> ir::Module
  -> opt_engine.init()
  -> opt_engine.set_cycle_times(5)
  -> opt_engine.compile(module)
  -> RemovePhi
  -> RemoveUnreachableInstructions
  -> CFG / unreachable blocks / dominance / loop analysis
  -> RVTranslator
  -> ReOrdering
  -> PeepHole.before_ra_run
  -> CalculateOpt::run_before_ra
  -> RVRegAllocator
  -> PeepHole.after_ra_run
  -> BlockInline
  -> BlockReSort
  -> SimplifyCFG
  -> emit
```

### Middle-end pass families

Analysis：

- alias、call graph、CFG、dominance、Lengauer-Tarjan dominance。
- induction variable、integer range、loop、pointer、pure function。
- scalar evolution、side effect、trip count。

Combine：

- arithmetic reduction、const array fold、const fold。
- constraint reduction、range folding、reassociate。
- GEP fuse/lift/splitting、loop GEP combine。
- mem2reg、SROA、pointer alloca reduction。

Loop：

- induction variable canonicalization/replacement。
- loop rotation、loop simplification、LCSSA。
- LICM、loop strength reduction、unrolling、interchange、modulo loop optimization。

Elimination：

- ADCE、DCE、dead loop、redundant loop、load elimination。
- common subexpression elimination。
- remove unreachable blocks/instructions。
- phi elimination/remove phi。

IPO：

- constexpr function eval。
- function inlining。
- global scalar localization。
- partial eval。
- remove unused functions。
- SCCP。
- unconditional branch inlining。

Backend：

- RVTranslator、ReOrdering、PeepHole、CalculateOpt、RVRegAllocator。
- 后 RA block inline、block resort、SimplifyCFG。
- memory opt、liveness DCE、gp pooling 等后端方向组件。

### 对 StarLight 的启发

GeeCeeCee 的强项是“analysis 丰富 + pass 循环执行”。它能更容易覆盖这些 StarLight 低分点：

- `if-combine3`：range/constraint reduction、SCCP、branch/block inline、block resort 可以把长条件梯子压扁。
- `matmul/mm/transpose`：SCEV、trip count、LSR、loop GEP combine 能系统性消掉重复地址计算。
- `crypto-*` / `crc*`：partial eval、constexpr function eval、function memoization、range folding 能减少 helper 调用和常量路径，但不要依赖特定 helper 循环结构识别。
- `h-*`：tail recursion、inlining、loop canonicalization、trip count 共同减少 call/branch。

StarLight 不应直接照搬“五轮 opt engine”，因为当前 pass invalidation 规则还没有系统化。更合理的路线是：

1. 先补 analysis 文档和 pass 边界。
2. 把一小组 cleanup pass 做成可重复调用的 bundle。
3. 只对明确收敛的 cleanup bundle 循环执行到不变点。
4. 再考虑 loop/range/SCEV 的更大循环。

## GCC baseline

GCC 在 StarLight 中主要是性能和输出 oracle：

- `scripts/docker-test.sh bench` 默认分别用 GCC `-O2` 和 `-O3` 编译轻度规范化后的 SysY/C 输入。
- 分数计算为 `gcc_seconds / starlight_seconds * 100`。
- 小程序 QEMU 计时会被进程启动污染，硬件 FPGA BOOMv3 分数优先级更高。
- GCC 不是 SysY frontend 的替代品；它只能作为 benchmark baseline 和差分输出参考。

StarLight 应该从 GCC 学到的是方向，不是接口：

- loop canonicalization 和 strength reduction。
- alias/range/branch 的跨 pass 协同。
- 更成熟的 instruction selection、scheduling 和 RA cost model。

## 差距归纳

| 问题 | StarLight 当前 | 竞品/GCC 强项 | 近期可做 |
| --- | --- | --- | --- |
| 长分支梯子 | bool/cfg cleanup 偏局部 | range、post-condition、block resort | 做 range-aware branch fold 和 CFG branch shaping |
| 地址计算 | loop_address 有初版 | SCEV、LSR、GEP combine | 建简单 affine IV 模型 |
| Crypto/CRC helper | generic inline/peephole | partial eval、通用代数化简 | 优先做函数内联后的通用 cleanup，避免识别特定 helper 实现 |
| Spill/copy | GreedyRA 可用但成本弱 | 图染色、频率、phi coalesce | loop-depth spill cost、copy preference |
| Memory | AliasFacts 保守 | pointer graph、MemorySSA-like facts | escape/noalias、must/may kill 更细 |
| Scheduling | 基本 cleanup | pre-RA scheduling、block reorder | load-use schedule 和 branch layout |
| FP | 保守发射 | FMA/FP lowering 更成熟 | 不启用 fast-math，只减 copy/frame |

## StarLight 优化路线

P0：正确性和可观测性。

- 每个热点 case 保存 MIR/SSA/LIR/ASM。
- 分开 correctness fail 和 performance fail。
- 给 pass 加小测试，保证重构不改变语义。

P1：保守 backend cleanup。

- 减少 two-address `mv`。
- 改进 assembly cleanup 和 Machine peephole。
- 增加 GreedyRA spill/copy 统计。

P2：MIR range 和 branch。

- 小型 interval/range lattice。
- 对 `if-combine` 做 post-condition propagation。
- CFG branch layout 面向 BOOM predictor。

P3：Loop affine/SCEV-lite。

- 识别 `i = i + c`、`base + i * stride + const`。
- 做 LSR 和 row/column pointer recurrence。
- 只覆盖唯一 preheader/latch 的简单循环。

P4：Specialization and scalar replacement。

- 小函数 specialization。
- bitwise helper inline 后只做通用且可证明的代数/range cleanup。
- 对除法/取模改写保持 signedness 和除零边界。

P5：RA cost model。

- loop-depth 加权 use count。
- copy/phi preference。
- call boundary cost。
- 逐步接近图染色收益，但保留当前 Machine IR。
