# StarLight 编译器掌控手册

本手册用于两件事：帮助参赛队员真正读懂当前 StarLight 代码库，并在答辩时把每个优化、分析、图改写和后端决策讲清楚。目标不是记住 pass 名称，而是能沿源码解释“为什么能改、怎么改、改完证明什么”。

如果第一次阅读不想直接进入 17 章详细内容，先读独立的 [最小例子简明手册](quick-guide.md)。它保留本手册全部层次，但只用五个可运行小程序和若干微型形状解释前端、MIR/SSA/LIR、pass 分类、RV64GC、寄存器分配和样例优化；需要证明细节时再从其中的链接回到对应章节。

本文档绑定的源码快照是：

```text
968dba804ccbc8905d02190c44716efd85f0f552
```

源码永远优先。本手册只解释当前 `src/` 中真实存在的生产路径和实现；若文档与源码冲突，以源码、测试和可复现实验为准。路径优先于行号，因为行号会随提交变化。

## 一页生产流水线

StarLight 是单包 Rust SysY 编译器，目标是 RV64GC。当前只有一条生产汇编路径：

```text
src/main.rs
  解析命令行，创建 64 MiB worker 线程，读取输入，写入 -o
    |
    v
src/lib.rs
  build_typed_hir
    source -> handwritten lexer/parser -> AST -> typed HIR
  build_mir
    typed HIR -> CFG MIR
  build_ssa_with_debug
    -O1: MIR O1 pipeline
    O0: required pre-SSA lowering
    MIR -> scalar SSA -> optional SSA cleanup
  build_lir_with_debug
    deconstruct LCSSA -> LIR -> optional LIR cleanup
  compile_to_asm_with_debug
    LIR -> RV64GC Machine IR -> Machine optimizations
        -> Greedy register allocation -> frame finalization
        -> assembly text
```

关键边界：

- `src/main.rs` 是命令行壳；真实流水线在 `src/lib.rs`。
- `--emit-hir`、`--emit-mir`、`--emit-ssa`、`--emit-lir` 和 `-S` 走同一套库 API，只在不同层输出。
- `-O0` 仍经过 HIR、MIR、标量 SSA、LIR、Machine IR、寄存器分配和汇编发射；它不是旧后端。
- 旧 AST 汇编后端、MIR 直接汇编路径、LIR 字符串发射器和环境变量切换备用流水线都不是当前生产路径。
- 诊断参数写标准错误，不改变 `-o` 的输出契约。

## 优化分类边界

手册把 pass 分成三类。分类只为学习和答辩组织服务，不改变源码中的 pass 名称或执行顺序。

| 分类 | 判定标准 | 典型内容 | 主要章节 |
| --- | --- | --- | --- |
| 通用优化 | 局部或全函数常见形状；主要依赖控制流、支配、简单数据流、精确内存 key 或函数效果摘要 | CFG 简化、常量折叠、标量规范化、复制传播、局部公共子表达式消除、死临时量删除、load-store forwarding、dead store elimination、普通内联、纯调用公共子表达式消除 | 第04、05章 |
| 高级优化 | 跨完整循环区域；需要循环规范形、归纳变量、标量演化、范围、别名、内存效果、退出值修复或压力门禁 | loop invariant code motion、地址强度削弱、简单循环展开、循环状态递推闭式化、域划分、循环携带 store forwarding、循环内纯调用复用 | 第06章 |
| 特殊优化 | 候选形状很窄，但必须由图结构、数学模型和分析事实证明；不能靠文件名、函数名或样例名触发 | 结构递归消除、幂阶梯闭式化、递归 guard 部分内联、重复覆盖循环消除、stencil 内部域版本化、branch reduction jam、unroll and jam、branchless reduction、bitwise digit reduction | 第07章 |

每种优化都按同一层说明：识别条件、数学建模、分析算法、图结构、图改写、实现效果、拒绝条件、验证证据。

## 章节导航

| 章 | 文档 | 读完后应该能说明什么 |
| --- | --- | --- |
| 00 | [读码、建模与证明方法](00-reading-and-proof-method.md) | 怎样把一个 pass 解释成候选、事实、合法性、改写、收益、代价和证据；哪些优化结论必须回到源码确认。 |
| 01 | [驱动程序、真实流水线与中间表示边界](01-driver-pipeline-and-ir.md) | CLI 如何进入 `src/lib.rs`，O0/O1 边界是什么，各中间表示的身份和生命周期如何衔接。 |
| 02 | [前端、类型化 HIR 与 CFG MIR 构造](02-frontend-hir-mir-lowering.md) | lexer、parser、AST、HIR 类型检查、常量求值、初始化展开以及 MIR 控制流构造如何实现。 |
| 03 | [MIR 分析框架](03-mir-analysis-framework.md) | 分析 manager 缓存哪些事实，CFG、支配、循环、别名、范围、标量演化、仿射、轻量 MemorySSA 如何建模。 |
| 04 | [通用标量、控制流与规范化优化](04-common-scalar-cfg-and-canonicalization.md) | MIR 顶层 O1 顺序、`scalar-cleanup` 固定点、CFG/标量规范化 pass 的识别条件和图改写。 |
| 05 | [内存与过程间优化](05-memory-and-interprocedural-optimizations.md) | 精确内存 key、别名、轻量 MemorySSA、函数效果摘要怎样支持 load/store、dead store、全局、内联和纯调用优化。 |
| 06 | [高级循环优化](06-advanced-loop-optimizations.md) | `loop-optimizer` 的真实内嵌顺序，以及循环不变式外提、强度削弱、递推闭式、域划分、循环内复用如何证明。 |
| 07 | [特殊形状优化](07-specialized-shape-optimizations.md) | 窄形状 pass 如何从递归、阶梯、stencil、lane、digit loop 等结构中构造数学等价式并改写 CFG。 |
| 08 | [标量静态单赋值](08-scalar-ssa.md) | pruned SSA、支配边界、phi 放置、重命名、循环闭合 SSA、SSA cleanup 和退出 SSA 如何实现。 |
| 09 | [LIR 与退出 SSA](09-lir-and-out-of-ssa.md) | LCSSA 销毁、phi 到 parallel copy、LIR 数据结构、当前 LIR cleanup 和 LIR verifier 的真实能力。 |
| 10 | [RV64GC Machine 降级与指令选择](10-rv64gc-machine-lowering.md) | LIR 如何降到 Machine IR，RV64GC/LP64D 调用约定、立即数、指令选择、全局对象和汇编发射如何对应源码。 |
| 11 | [Machine 优化](11-machine-optimizations.md) | Machine 层 producer-copy combine、循环分支旋转、循环常量/除法/归纳变量优化、全局地址共享、调度和回滚门禁。 |
| 12 | [寄存器分配、溢出重写与栈帧终结](12-register-allocation-and-frame.md) | 当前 Greedy register allocation 的活跃区间、干涉矩阵、优先级、驱逐、合并、溢出、callee-saved 压缩和栈帧布局。 |
| 13 | [验证、性能证据与答辩方法](13-verification-validation-and-defense.md) | MIR/SSA/LIR/Machine verifier 能证明什么，如何用单测、dump、pass stats、汇编和目标机实验构成证据链。 |
| 14 | [Pass 源码与测试反查索引](14-pass-source-test-index.md) | 从稳定 pass 名反查生产位置、实现入口、主要分析、图改写、主讲章节和代表测试。 |
| 15 | [答辩问题库：从结论追到源码与证明](15-defense-question-bank.md) | 用问题自测总流水线、图算法、分析边界、通用/高级/特殊优化、LIR、Machine 和寄存器分配。 |
| 16 | [真实用例跨层走读](16-end-to-end-code-walkthroughs.md) | 用具体 SysY 用例从源代码一路追到 MIR、SSA、LIR、Machine 和最终汇编，训练现场复盘能力。 |

旧 handbook 已删除；当前阅读入口只使用上表中的新编号文件，避免历史结论与当前源码混用。

## 三条阅读路线

### 答辩速读

1. 读第00章，掌握固定解释模板。
2. 读第01章，能从 CLI 说到最终汇编。
3. 读第03章，能说明每个优化依赖什么分析以及 Unknown 为什么必须拒绝。
4. 按问题读第04到07章，准备一个通用优化、一个高级循环优化、一个特殊形状优化。
5. 读第10到13章，重点准备 RV64GC 约定、寄存器分配和验证证据。
6. 用第15章自测，回答时始终落到源码路径、数学前提和验证命令。

### 完整精读

按 00、01、02、03、04、05、06、07、08、09、10、11、12、13、15、16 顺序阅读。每读一个 pass，用相同格式记录：

```text
pass 名称:
源码入口:
候选形状:
依赖分析:
数学不变量:
图或指令改写:
拒绝条件:
测试和 dump 证据:
最终汇编影响:
```

读完后应能从一个 SysY 源片段追踪到 AST/HIR/MIR/SSA/LIR/Machine/assembly，并解释每层为什么不直接承担其他层的职责。

### 后端专项

1. 读第01章的流水线边界，确认后端从 LIR 开始。
2. 读第09章，理解退出 SSA、parallel copy 和 LIR cleanup。
3. 读第10章，理解 RV64GC Machine IR、LP64D 调用约定和指令选择。
4. 读第11章，理解 Machine 优化的识别条件、图改写和寄存器分配回滚门禁。
5. 读第12章，完整掌握 Greedy register allocation、溢出重写和栈帧终结。
6. 读第13章，准备 `mir_riscv`、Machine stats、最终汇编和目标机性能证据。

## 标准术语表

| 术语 | 全称或标准含义 | 在本项目中的边界 |
| --- | --- | --- |
| AST | Abstract Syntax Tree，抽象语法树 | 保存源语法，不承担最终语义分析。 |
| HIR | High-level Intermediate Representation，高层中间表示 | 已完成名字解析、类型检查、转换插入、常量求值和初始化规范化。 |
| MIR | Mid-level Intermediate Representation，中层中间表示 | 显式控制流图和可变局部量，是主要优化层。 |
| SSA | Static Single Assignment，静态单赋值 | 本项目是标量 SSA，不是 Memory SSA。 |
| LCSSA | Loop-Closed Static Single Assignment，循环闭合静态单赋值 | 循环内定义经 dedicated exit phi 离开循环；进入 LIR 前销毁。 |
| LIR | Low-level Intermediate Representation，低层中间表示 | 已退出 SSA，使用目标无关虚拟寄存器和 frame object。 |
| CFG | Control Flow Graph，控制流图 | 基本块和控制边；边改写必须使用精确边槽。 |
| DCE | Dead Code Elimination，死代码删除 | 按所在层的副作用模型删除无用定义；不能吞掉有可观察效果的操作。 |
| CSE | Common Subexpression Elimination，公共子表达式消除 | 标量表达式 CSE 与 load CSE 的合法性不同，后者需要内存版本或别名证明。 |
| SCCP | Sparse Conditional Constant Propagation，稀疏条件常量传播 | 当前 SSA cleanup 中的标量常量传播，不是完整路径敏感求解器。 |
| SCEV | Scalar Evolution，标量演化 | 当前只作为轻量循环递推分析，不能夸大为 LLVM 全能力 ScalarEvolution。 |
| LICM | Loop Invariant Code Motion，循环不变代码外提 | 需要支配、循环边界、别名/内存效果和可用性证明。 |
| ABI | Application Binary Interface，应用二进制接口 | 后端遵循 RISC-V ELF psABI 的 LP64D 风格约定。 |
| RA | Register Allocation，寄存器分配 | 当前主算法是 Greedy register allocation，不是完整图着色分配器。 |
| DSATUR | 按“邻接点已使用颜色数”，即饱和度，选择下一顶点的图着色算法 | 只用于分配后的有界 callee-saved 寄存器压缩子问题，不是主寄存器分配器。 |
| CSR | Control and Status Register，控制和状态寄存器 | Machine 调度与变换把 CSR 指令视为有顺序约束的边界；普通 SysY lowering 不靠它表达标量计算。 |
| PRE | Partial Redundancy Elimination，部分冗余消除 | 当前没有通用内存 PRE；轻量 MemorySSA 不足以支持任意路径插入和 MemoryPhi 修复。 |
| GVN | Global Value Numbering，全局值编号 | 当前没有独立的通用 GVN pass；不要把局部 CSE、SSA 清理或受限 load CSE 说成完整 GVN。 |
| RV64GC | 64 位 RISC-V；`G` 表示通用标准扩展集合，`C` 表示压缩指令扩展 | 目标允许这些扩展不等于当前 lowering 会产生每类 opcode；文本发射不主动输出 `c.*` 助记符。 |
| BOOM v3 | Berkeley Out-of-Order Machine v3 | 比赛性能目标；QEMU 只能作为本地迭代信号。 |

## 从 pass 追到源码、测试、dump 和汇编

### 1. 找 pass 名称和生产位置

已验证命令：

```sh
rg -n "struct .*Pass|impl MirPass|PassInfo|disabled_by|loop-optimizer|scalar-cleanup" src/mir src/lir src/codegen tests docs/compiler-handbook
```

MIR 顶层生产顺序在：

```text
src/mir/passes/pipeline.rs
```

MIR 嵌套循环顺序在：

```text
src/mir/passes/loop_group.rs
```

SSA cleanup 在：

```text
src/mir/ssa/passes.rs
src/mir/ssa/pass_manager.rs
```

LIR cleanup 在：

```text
src/lir/passes/lib.rs
```

Machine 后端入口在：

```text
src/codegen/riscv/lib.rs
```

### 2. 找测试

已验证命令：

```sh
rg -n "load_store|loop_reduce|scalar_canonicalization|greedy|spill|lcssa|lir" tests
```

测试归属：

| 层 | 常用测试文件 |
| --- | --- |
| 前端/HIR | `tests/basic.rs`、`tests/hir.rs` |
| MIR lowering 和 pass manager | `tests/mir.rs` |
| MIR 分析 | `tests/mir_analysis.rs` |
| MIR pass | `tests/mir_passes.rs` 以及专题测试文件 |
| SSA | `tests/ssa.rs` |
| LIR | `tests/lir.rs` |
| Machine、寄存器分配、发射 | `tests/mir_riscv.rs`、`tests/machine_liveness.rs` |

### 3. 生成 dump 和 pass stats

以下命令已在本地验证可运行：

```sh
cargo build
```

```sh
target/debug/compiler Test_Cases/functional/00_main.sy --emit-mir \
  -o /tmp/starlight-00-main.mir -O1 --verify-mir-each --print-pass-stats
```

```sh
target/debug/compiler Test_Cases/functional/00_main.sy --emit-ssa \
  -o /tmp/starlight-00-main.ssa -O1 --verify-ssa-each
```

```sh
target/debug/compiler Test_Cases/functional/00_main.sy --emit-lir \
  -o /tmp/starlight-00-main.lir -O1 --verify-lir
```

```sh
target/debug/compiler Test_Cases/functional/00_main.sy -S \
  -o /tmp/starlight-00-main.s -O1 --verify-each --print-pass-stats
```

隔离单个 MIR pass 时使用具体 pass 名称。例如：

```sh
target/debug/compiler Test_Cases/functional/00_main.sy --emit-mir \
  -o /tmp/starlight-00-main-simplify.mir -O1 \
  --dump-before simplify-cfg --dump-after simplify-cfg --verify-mir-each
```

这些 dump 和 stats 只能证明机制发生在某层；性能结论还需要最终汇编和目标机重复测量。

## 当前能力边界

答辩中必须明确这些边界：

- 标量 SSA 只给可提升标量建立单定义值；它不是 MemorySSA，不能独立证明 load/store 重排。
- 轻量 MemorySSA 是 MIR 分析底座，用于有限的内存版本和 clobber 问题；它没有完整 MemorySSA 的 phi 输入边、通用 def-use 图和任意 clobber walker。
- SCEV 是轻量 scalar evolution，只识别当前实现支持的简单递推；不能借用 LLVM ScalarEvolution 的完整能力。
- LIR cleanup 当前生产实现只有块内 copy propagation、load-use scheduling 和 dead virtual-register assignment removal 的固定点；不要把已移除或未实现的地址提升、CFG cleanup、全局 LIR 优化说成当前能力。
- 主寄存器分配器是 Greedy register allocation，带活跃区间、干涉矩阵、优先级、亲和、驱逐、溢出重写和 callee-saved 压缩；它不是完整图着色分配器。
- 当前主分配器没有通用 rematerialization、没有通用 live-range splitting、没有跨调用专门拆分，也没有通用 spill forwarding。源码中出现 split 统计或局部门禁，不等于实现了完整 live-range splitting 策略。
- Machine verifier 检查操作数形状、寄存器类别、立即数、块和 frame 引用；它不单独证明所有活跃性、支配、别名或分配冲突。
- 文本 emitter 不显式输出 `c.*` 压缩指令；当前寄存器偏好只为汇编器可能压缩创造条件，不能把最终文本说成已经由编译器生成压缩指令。
- 性能收益以 BOOM v3 为最终目标；QEMU、静态指令数、IR 更干净、pass counter 增加都不能单独证明比赛性能提升。

## 维护和漂移规则

1. 改源码前先更新或确认相关章节的源码入口、pass 名称、测试和验证命令。
2. 新增、删除或调序 pass 时，同步第04到07章、第13章和本 README 的分类说明。
3. 改 SSA、LIR、Machine 或寄存器分配边界时，同步第08到12章的能力边界。
4. 不要把历史计划、旧 handbook、样例名或性能愿望写成当前实现事实。
5. 文档中的命令必须能在当前仓库运行；不能运行的命令要标明“未验证”或删除。
6. 答辩材料中的性能数字必须记录源码提交、编译器二进制、输入、参数、runner、重复次数、噪声和 artifact 路径。
7. 手册发现与源码不一致时，先修文档；若源码行为本身有问题，再按优化准入报告另开实现任务。

## 最低答辩线

面对任意一个 pass，至少要能现场回答：

- 它在生产流水线中的位置；
- 它读取什么中间表示；
- 它依赖哪些分析；
- 候选图或表达式长什么样；
- 数学等价式或数据流不变量是什么；
- 它具体插入、删除、移动或替换了什么；
- 哪些未知事实会拒绝；
- 哪些测试、dump、verifier、pass stats 和汇编能证明这个解释；
- 它可能带来的寄存器压力、代码膨胀、分支范围或目标机收益风险。

如果一个事实还没有从源码、测试或实验确认，直接说“当前证据不足”。不要用 pass 名称替代解释。
