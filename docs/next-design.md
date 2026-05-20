# StarLight 下一步设计

StarLight 目前已有可工作的 AST、typed HIR、CFG MIR、SSA、LIR 和
RV64GC 后端。默认 `-S` 汇编路径是：

```text
source
  -> AST
  -> typed HIR
  -> CFG MIR
  -> optional MIR O1 passes
  -> direct LIR and optional SSA-LIR candidates
  -> per-function LIR selection
  -> RV64GC assembly
```

旧的 AST 直出 RV64GC 汇编后端和 MIR-to-RISC-V 调试后端都已经删除。

## 阅读入口

- `docs/onboarding.md`：两天上手路径、常用命令、IR dump 阅读顺序和热点
  定位流程。
- `docs/compiler-architecture.md`：当前端到端架构、数据流、关键数据结构、
  后端瓶颈和优化插入点。
- `docs/compiler-comparison.md`：StarLight、`~/compilers` 下三个本地编译器
  和 GCC baseline 的详细对比。
- `docs/optimization-principles.md`：每类优化的数学不变量、保守边界和
  BOOM v3 硬件含义。
- `docs/maintainer-guide.md`：新增 pass、拆模块、验证和文档同步规则。
- `docs/frontend-ast.md`：解析器 AST 边界、纯语法职责和 AST 到 HIR 的
  降级契约。
- `docs/typed-hir.md`：类型化 HIR 的语义职责、数据结构、构建器接口和
  转储格式。
- `docs/cfg-mir.md`：CFG MIR 的局部变量、基本块、位置、操作数、右值、
  语句、终结指令、pass 接口和降级规则。
- `docs/ssa.md`：scalar SSA 构造、SSA cleanup、SSA-to-LIR 和选择边界。
- `docs/lir.md`：默认后端 IR、frame object/vreg 边界、LIR cleanup 和
  register allocation 边界。
- `docs/ir-design.md`：跨层 IR 职责划分。
- `docs/ir-migration.md`：已完成的迁移状态和当前验证关卡。
- `docs/ir-text-format.md`：HIR/MIR/SSA/LIR 文本产物和快照策略。

## 当前验证基线

宽口径 correctness gate：

```sh
cargo test --locked --offline
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/functional temp_result/docker-functional-impl
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/h_functional temp_result/docker-hfunctional-impl
```

RISCV-1 性能/正确性 gate：

```sh
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh bench Test_Cases/RISCV-1 temp_result/docker-bench-vs-gcc/riscv-1
```

2026-05-16 本地记录的状态：

- `functional`：`passed=100 failed=0 skipped=0`。
- `h_functional`：`passed=40 failed=0 skipped=0`。
- `RISCV-1`：`pass=57 fail=0 skip=2`，本地 QEMU 平均分约 `77.9`。

QEMU timing 是迭代信号，不是最终硬件分数。提交优化前看 pass/fail，
再看相同机器、相同 profile 下的热点变化。

## 2026-05-17 已落地优化

- `TailRecursionElim` 已覆盖 `h-9-01/02/03` 的受限加法型 sibling 自递归：
  `return f(lhs_args) + f(rhs_args)`。该规则保持左支普通 call，把右支变成
  `.tail.acc` 累加后的 loop jump，因此 `fib` 递归体内的 self call 数从
  2 降到 1。
- 安全边界：只处理 `i32` 返回、两个 self call 和 `add + return` 形成
  唯一前驱线性 CFG 链、第二个 call 前只有 local assignment 的形态。
  它不改 ABI，不是通用 sibling-call 优化。
- 数学不变量：循环状态 `(args, acc)` 表示 `acc + F(args)`。base case
  返回 `acc + base(args)`；recursive case 用模 `2^32` 加法结合律把
  `acc + F(lhs) + F(rhs)` 化为 `(acc + F(lhs)) + F(rhs)`。
- O1 pass pipeline 已在 `TailRecursionElim` 后追加第二轮 `InlineSmall`。
  对 `h-1-01/02/03`，`fun` 先被尾递归消成 loop，再被内联进 `main`；
  `main` 中 `call fun` 从 1 降到 0，`fun:` 标签被 `FunctionDce` 删除。
  本地 QEMU 子集均为 PASS，平均分从 `81.504996744` 到 `84.504092010`。

## 已完成但要守住的边界

- AST 后端和 `STARLIGHT_BACKEND=ast` 已删除，不要恢复。
- 默认后端是 LIR；MIR 不再有独立汇编 emitter。
- `-O1` 已接入 MIR O1、SSA cleanup、SSA-to-LIR 候选、LIR cleanup 和
  后端 peephole。
- `TailRecursionElim` 的 sibling 自递归规则只能按上述数学不变量扩展；
  不要把它泛化到非结合运算、浮点或共享 continuation block。
- 第二轮 `InlineSmall` 只复用既有候选判定和预算；不要放宽递归拒绝规则
  来追求 call 数下降。
- SSA-LIR phi copy 只能按 SSA value identity 合并，不能按 MIR source local
  合并。
- Benchmark 默认 oracle 是 `BENCH_OUTPUT_ORACLE=auto`：StarLight 匹配
  expected 时用 expected，否则用 GCC 输出做差分。严格 expected 模式必须
  显式设置 `BENCH_OUTPUT_ORACLE=expected`。

## 下一步任务

每个任务应独立提交。除纯文档提交外，代码改动至少跑 `cargo test` 和对应
热点子集；影响后端或 IR 选择的提交必须重新跑 functional/h_functional。

### P0 已完成：MIR Pass Infrastructure

- MIR O1 已从手写局部变量调用改为 `o1_pipeline()` 加 `run_mir_pipeline`。
- 新增 `MirPassContext`、`MirPassDebugOptions`、`PassStats`、
  `PreservedAnalyses` 和 `MirAnalysisManager` 骨架。
- 新增 MIR verifier；默认编译路径不额外验证，以兼容 CFG cleanup 前的语义
  不可达块，`--verify-each` 可在每个 pass 后验证并把错误归因到具体 pass。
- 新增 debug flags：`--dump-before`、`--dump-after`、`--print-pass-stats`、
  `--time-passes`。
- 这些改动不实现 SCEV、MemorySSA、多面体或 AI autotuning，只提供后续实现
  所需的验证、统计和失效规则入口。

### P0.5 已完成：UseDef And RangeFacts Substrate

- `MirAnalysisManager` 已从 epoch 骨架升级为 function-level analysis cache，
  目前缓存 `Cfg`、`DominatorTree`、`LoopInfo`、`AliasFacts`、`UseDef` 和
  `RangeFacts`。
- 新增 `UseDef`，记录 MIR local 的 def/use/write location。它只处理 scalar
  local 层事实，不替代 alias/memory analysis。
- 新增 `RangeFacts`，实现 i32 signed interval lattice、基础 arithmetic
  transfer、保守 overflow fallback 和 `SwitchBool` comparison edge refinement。
- `bit-pack-simplify` 和 `rem-eq-zero-to-bitand` 已迁移到新 nonnegative 查询
  路径；`rem-eq-zero-to-bitand` 仍保留原有跨函数参数/返回非负推导，避免丢掉
  已覆盖的 crypto/radix 类 case。
- 这些改动仍不实现 SCEV-lite、MemorySSA 或数组 noalias range proof；下一步
  才能把 branch folding、SCEV candidate gate 和 memory cleanup 接到统一事实上。

### P0 Correctness And Regression

目标：任何性能 pass 都不能重新引入 `STARLIGHT_OUTPUT_FAIL`。

- 为 SSA-to-LIR phi copy 增加回归样例，覆盖同一个 MIR source local 在不同
  SSA definition 下经过 loop/call 后回写的形态。
- 保持 `fft0/fft1/fft2` 在 RISCV-1 下为 `PASS`；如果失败，先查
  `src/lir/lower_ssa.rs` 的 phi copy、initial-zero 和 call destination
  降级，不把它当作普通性能问题。
- 给 benchmark oracle 的 `auto/expected/gcc` 行为补脚本级小测试或最小
  文档化 fixture，避免后续把 stale `.out` 再误判为 StarLight 错误。

验收：

```sh
cargo test --locked --offline
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/functional temp_result/docker-functional-impl
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/h_functional temp_result/docker-hfunctional-impl
BENCH_CASES="fft0 fft1 fft2" STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh bench Test_Cases/RISCV-1 temp_result/docker-bench-fft
```

### P1 Call Reduction Follow-Up

目标：继续利用 FPGA 上 call/ret 成本高的事实，扩展已完成的递归 call
reduction，但不破坏当前保守边界。

- 为 h-9 sibling recursion 增加热点脚本统计：记录 `fib` 内 self call 数、
  `.tail.acc` 是否存在、递归体跳转数和最终汇编 `call fib` 数。
- 若要进一步把 `f(a)+f(b)` 的左支也去 call，必须改成显式 worklist/stack
  或 CPS-like continuation；这会改变局部状态模型，不能在当前 pass 里顺手做。
- 如果继续扩展小函数内联，必须沿用函数体大小、递归性和数组对象约束，
  避免把大数组函数或仍递归的函数误内联。

代表用例：

```sh
BENCH_CASES="h-1-01 h-1-02 h-1-03 h-9-01 h-9-02 h-9-03" \
  STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh bench Test_Cases/RISCV-1 temp_result/docker-bench-call-reduction
```

验收：h-1 系列不再出现被消除后的小 loop 函数 call 热点；h-9 系列保持
递归体内最多 1 个 self call，functional/h_functional 仍为 0 fail。

### P2 Two-Address Emit And Copy Pressure

目标：降低所有 case 中由 three-address LIR 到 RISC-V two-address 指令
发射产生的 `mv` 爆炸。

- 已完成第一步：simple i32 operands 的通用 binary lowering 改为
  `lhs -> t0`、`rhs -> t1`、`op t0, t0, t1`，不再固定生成
  `mv t1, t0`。该规则不重排非交换运算，也不处理复杂 place。
- 在 Machine lowering / Machine peephole 中梳理二元运算的目标寄存器选择，
  让 `dst = dst op rhs`、`dst = lhs op dst`、commutative op 三种情况尽量直接
  复用目标寄存器。
- 在 LIR cleanup 中保留 copy coalescing 的可观测统计：删除的 copy 数、
  无法删除的原因、涉及 call-clobber 的边界。
- 数学依据：对交换律运算 `+/*/&/|/^`，`lhs op rhs == rhs op lhs`，可选择
  已在目标寄存器中的操作数；对非交换运算只能在操作数顺序不变或目标等于
  lhs 时消除 copy。

代表用例：RISCV-1 全量 bench 和 `if-combine3`、`crypto-*`、`sort_search*`。

验收：汇编 `mv` 数整体下降；非交换运算和 call boundary 不产生结果差异。

### P2.5 Loop-Aware Register Allocation Cost

目标：减少热点循环里由 allocator 决策造成的 spill load/store。

- 已完成 Machine 后端默认切换：`src/codegen/riscv/machine/` 现在有
  MachineFunction/MachineBlock/MachineInst、RV64GC opcode/operand constraint、
  target register sets、verifier、dump、frame finalization、RVC compression 和
  Machine emitter；旧 LIR string emitter 与旧 LIR linear-scan allocator 已删除。
- 已完成 Machine liveness：SlotIndex 使用 instruction early/late
  slots，live intervals 保留 hole，记录 use/def slots、fixed physreg
  use/def 和跨 call 状态。
- 已完成 Machine allocation matrix 与 GreedyRA：matrix 能检查
  vreg/physreg/fixed-reg 干扰并支持 assign/unassign；allocator 能按 priority
  分配、用 C/RVC compact GPR 做次级选择，具备 eviction/cascade 入口，并把
  不可分配 interval 记录为 split/spill plan。真实 live-range split 仍未实现。
- 已完成 Machine spill rewrite：spilled vreg 会拿到独立 frame object，
  use 前插入 `pseudo.spill.load`，def 后插入 `pseudo.spill.store`，并返回
  rewrite 后新建 vreg。GreedyRA driver 已经接成 `allocate -> rewrite ->
  re-run` 主循环，rewrite 轮次、reload/store 数量进入 stats。
- 后续不再恢复旧 linear scan。默认后端顺序是：
  `LIR -> Machine lowering -> GreedyRA -> frame finalization -> Machine emission/compression`。
- C/RVC 进入新 allocator 的方式是 target cost hook：compact GPR 只作为
  次级 tie-breaker，不能压过 spill cost。实际 `c.*` 发射或 assembler
  compression 统计放在 RA 后 compression/emit 阶段。

验收：`mm/matmul/transpose/gameoflife` 的 frame reference 不上升，热点 vreg
更少落到 stack；functional/h_functional 仍为 0 fail。

### P3 Conservative Alias And Memory Cleanup

目标：减少无关 memory write 对 DSE、load/store forwarding 和 LICM 的误杀。

- 已完成第一步：`AliasFacts` 归一 local/global/deref-local/const-index/unknown，
  exact key 为 `MustAlias`，不同 local/global 为 `NoAlias`，pointer/dynamic
  访问保守 `MayAlias`。
- 已接入 `DeadStoreElim`、`LoadStoreForward` 和 `LicmLite`。写入只杀
  may-alias 的 memory fact；call 仍清空所有 memory fact。
- 已完成 pointer-origin tracking：pointer local 如果来自 `AddressOf` 或
  pointer copy，会尽量追踪到 structured `MemoryBase`。这让 repeated-load
  materialization 和未来 memory-aware unroll 能在 exact base 不冲突时复用
  稳定 load；未知 pointer、冲突来源和 call destination 仍保守为 `MayAlias`。
- 后续如果继续扩展，应先补 escape/param no-alias 证明，再考虑 MemorySSA；
  不要在当前 pass 里按字符串猜测动态数组不别名。

验收：functional/h_functional 仍为 0 fail；memory-heavy case 指令数不因
保守清空过多而倒退。

### P3.5 Floating-Point Emit

目标：降低 `h-2-01/02/03` 的浮点路径开销，同时保持 soft/hard-float ABI
边界清楚。

- 检查 float compare、float-to-int/int-to-float、runtime call fallback 是否
  产生多余 move 或栈保存。
- 对可直接发射的 RV64GC 浮点指令，避免绕行整数 vreg 或临时 frame slot。
- 数学依据：只合并 IEEE 754 下无舍入点变化的 move/copy；不得把两个浮点
  运算重关联，也不得默认启用 FMA。

验收：`h-2-01/02/03` 的 `mv`、frame reference 和 runtime helper call 下降；
浮点 oracle 行为仍按 `BENCH_OUTPUT_ORACLE` 可解释。

### P3.8 Integer Reduction Expansion

目标：缩短整数 reduction 的 RAW 长链，让 BOOM 双发射能看到两个独立
accumulator。

- 已完成第一步：`ReductionExpand` 只处理 `i32` 加法 reduction，要求唯一
  preheader、header 条件退出、body 同时是 latch、header 条件依赖 step=1 IV、
  无 call、无 memory write，且 header 条件不依赖其他 loop-defined 状态。
  accumulator 除 reduction update 外不在循环内读取或重新定义。
- 数学依据：`i32` 加法按模 `2^32` 结合，因此把相邻迭代分给两个 accumulator
  并在 exit merge 做 `acc0 + acc1` 等价于原始顺序的整数和。
- 明确不处理 `f32` reduction、混合加减、`% mod` 链或 accumulator 参与地址
  计算的循环。浮点点积需要单独的 FP emit 或 fast-math 策略。

验收：`cargo test --test mir_passes reduction_expand` 通过；`--emit-lir -O1`
在纯整数 reduction 或 `matmul*` 汇总循环里能看到 `.red` accumulator。

### P4 Loop And Address Strength Reduction

目标：降低 `01_mm*`、`matmul*`、`transpose*`、Game of Life 的重复
`slli/add/mv` 和 frame traffic。

- 扩展 `LoopAddressStrengthReduce` 的适用范围，但仍要求唯一 preheader、
  可证明回边和可证明 IV 更新位置；不要为了覆盖 case 破坏 CFG 安全条件。
- 增加行基址加列指针递推：把 `base[i * C + j]` 的内层循环降为
  `row_base + j` 或列指针自增。
- 已完成第一步：MIR `LoopAddressStrengthReduce` 可识别
  `base[row + j + c]` 中 loop-invariant `row` prefix，并规范成
  `Index(Index(base, row), j + c)` 后创建递推 pointer。
- 已完成第二步：`LoopUnroll` 同时识别 bottom-tested `do-while` 和
  header-tested `while`，但通用展开现在只允许不触碰内存的纯 scalar loop。
  `01_mm*` 的回退说明 memory loop 不能只按 body statement 数展开：
  当前版本相对 origin/main 虽减少部分 `slli/add`，但静态 `lw/sw` 和
  spill 明显增加，BOOM 的 LSU 单发会把这些额外访存直接变成瓶颈。
- 已完成第三步：`run_o1_passes` 在 `ReductionExpand`/`LoopUnroll` 后增加
  一轮 scalar cleanup：`SimplifyCfg`、`InstSimplify`、`CopyProp`、
  `CseLocal` 和 `DeadTempElim`。loop 复制后必须先清掉局部 copy 和死 temp，
  再进入 SSA/LIR 和寄存器分配；memory/loop-address pass 不在这里二次运行，
  避免基于变换后 CFG 重复外提或改写内存地址。
- 已完成第四步：`MaterializeRepeatedLoads` 仍在 loop 变换后 materialize
  同一 basic block 内重复且稳定的 scalar load。它适合配合未来
  memory-aware unroll 使用；在当前阶段，它不再作为“让通用 unroll 处理
  memory loop”的补救手段。
- 已完成第五步：RV64GC 后端对
  `Index(Deref(simple_ptr), const, stride)` 直接发 `lw/sw/flw/fsw imm(base)`。
  数学依据是地址等式
  `addr(ptr[k]) = ptr + k * stride * sizeof(i32/f32)`；当 byte offset 落在
  imm12 时，把显式 `addi` 折进 load/store immediate 不改变内存位置，并减少
  BOOM LSU 前的地址生成指令。
- 在 LIR 层保留可复用的邻接行指针，为 `gameoflife-oscillator` 和
  `gameoflife-p61glidergun` 的 8 邻域访问减少重复地址构造。
- 为每个新规则记录触发计数或在 dump 中可观察的形态，避免 silent no-op。

代表用例：

```sh
scripts/docker-hotspot-suite.sh loop-address temp_result/docker-hotspots-loop-address
BENCH_CASES="01_mm1 01_mm2 01_mm3 transpose2 matmul2 gameoflife-oscillator gameoflife-p61glidergun" \
  STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh bench Test_Cases/RISCV-1 temp_result/docker-bench-loop-address
```

验收：相关 case 的 StarLight assembly 中 `slli/add/mv`、重复 load 和
frame reference 下降，且 score 不因额外 phi/copy 明显倒退。

后续任务：

- 给 `LoopUnroll` 和 `MaterializeRepeatedLoads` 增加 pass-level 触发统计或
  debug dump 标记，方便 benchmark 中区分 “因 memory cost 被拒绝”、
  “unroll 没触发” 和 “load 未复用”。
- 重新设计 memory-aware unroll。成本模型至少要估计 memory op 数、
  loop-carried scalar 定义数、展开后的 live temp 数、代码大小和可能 spill；
  只有在不增加 loop 内 frame reference 且能减少 LSU 压力时才允许处理
  `mm/gameoflife/transpose` 这类 loop。
- 将 `MaterializeRepeatedLoads` 扩展到跨单一后继 basic block 的直线形态，
  但只允许 unique predecessor / unique successor，并沿用 may-alias write kill。
- 继续改善 `LoopAddressStrengthReduce` 的 candidate gate 和
  `AddressOf(Index(...))` latch 自增发射：candidate gate 已改为 pressure-aware，
  候选数少时保留 single-use 递推以覆盖矩阵内层指针滚动；候选数多时要求
  同一规范化地址至少出现两次，避免为一批单次邻域访问创建过多 `idx.ptr`。
  后续还要确保最终 RV64GC 尽量是 `addi ptr, ptr, imm12`。

### P4.5 LIR Local Load-Use Scheduling

目标：在不改变 memory order 的前提下，把独立 load 提前，缓解 load-use
latency。

- 已完成第一步：LIR cleanup 在单 basic block 内把 `v = load(addr)` 向前穿过
  纯 vreg arithmetic/copy/cast/address-of。
- 不跨 store、call、terminator、其他 memory read，也不跨会定义 load 地址
  依赖 vreg 或同一个 destination vreg 的语句。
- 数学依据：若被交换的纯语句既不读 load 结果、也不定义 load 地址依赖，且
  两者之间没有 memory side effect，则交换保持 SSA/LIR 数据依赖和内存语义。

验收：`cargo test --test lir lir_cleanup_` 通过；memory-heavy case 汇编中
独立 load 更靠前，functional/h_functional 保持 0 fail。

### P5 Branch And Compare Lowering

目标：降低 `if-combine2/3` 的 `li`、`mv`、`slt` 和空跳转链。

- 已完成机器块布局：发射前按 successor 贪心排序，让 jump target 或可反转的
  branch target 尽量成为下一条 label；现有 asm cleanup 因而能删掉更多
  `jal zero`。
- 已完成相邻地址折叠：当 `addi addr, base, imm` 后紧跟 load/store，且
  `addr` 后续已死时，最终 asm cleanup 会折成 `load/store imm+off(base)`。
- 已完成死目标寄存器的 def+move 合并：`addiw a0, i, 1; mv i, a0`
  这类形态在 `a0` 后续已死时改成直接定义 `i`；`li r, 0; sw r, off(base)`
  改成 `sw zero, off(base)`。本地热点静态汇编里 `crypto-1` 从约
  `512 instr / 98 mv` 降到 `433 instr / 28 mv`，`matmul2` 从
  `233 / 79 mv` 降到 `196 / 42 mv`。
- 已完成 leaf frame 收敛：无 call 且无 frame 需求的函数不建栈帧；有 frame
  但无 call 的 leaf 不保存 `ra`。
- 扩展 LIR compare-branch fusion，使比较结果经过纯 copy/mv 链仍可直接融合。
- 对 `branch (cmp x, const)` 生成直接分支序列；零比较继续走 `beqz/bnez`
  或 `bltz/bgez` 等短路径。
- 在 MIR 层只做可证明等价的 CFG/branch canonicalization，不做数组批量赋值
  或语义更激进的 case 特化。
- 本地 compiler 对比脚本放在忽略目录
  `scripts/fpga-analysis/compare-compilers.sh`，输出默认写到
  `temp_result/compiler-compare/<time>/static-summary.tsv`；该脚本只做静态
  汇编对比，运行分数仍用 `scripts/docker-test.sh bench`。

代表用例：

```sh
BENCH_CASES="if-combine1 if-combine2 if-combine3" \
  STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh bench Test_Cases/RISCV-1 temp_result/docker-bench-if-combine
```

验收：`if-combine3` 的 `mv`、`li`、比较指令数下降，functional/h_functional
保持 0 fail。

### P6 Crypto Idioms

目标：提升 `crypto-1/2/3`，但不引入有符号溢出或 `%` 语义错误。

- 先内联小型纯 bit helper：`_and`、`_xor`、`_or`、`_not`、小 `rotl*`
  包装函数。必须保持预算，禁止递归和大数组函数误内联。
- rotate idiom 只能在语义已证明时启用。`x * 2^k + x % 2^k` 不是无条件
  32-bit rotate-left，因为 SysY 整数是有符号语义，`%` 和溢出都需要证明。
- 在 MIR/SSA 中补 non-negative 或 bit-width facts 后，再考虑把 rotate
  发成 `shl/shr/or`。

代表用例：

```sh
scripts/docker-hotspot-suite.sh arith temp_result/docker-hotspots-arith
BENCH_CASES="crypto-1 crypto-2 crypto-3" \
  STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh bench Test_Cases/RISCV-1 temp_result/docker-bench-crypto
```

验收：`call`、`div/rem`、`mv` 指令数下降；输出仍与 oracle 一致。

### P7 Swap Pattern For Sort/Search

目标：降低 `sort_search*` 中固定 swap 片段的冗余 load/store/move。

- 只识别同一数组、两个下标、临时变量完整支配的三赋值 swap：
  `tmp = a[i]; a[i] = a[j]; a[j] = tmp`。
- 数学依据：在 exact-alias 证明 `i`、`j` 对同一 base 的两个访问且中间无
  其他写时，该序列等价于交换两个内存单元。若 `i == j`，序列等价于 no-op，
  但只有在比较已证明时才能删除。
- 优先在 MIR exact place 层做识别；不要在 RISC-V 文本层按 load/store 字符串猜。

验收：`sort_search*` 指令数下降；动态下标 alias 证明不足时必须保守跳过。

### P8 SSA/LIR Selector And Diagnostics

目标：让 SSA-LIR 的收益和风险可观测。

- 输出或记录每个函数的直接 LIR cost、SSA-LIR cost、phi copy count、
  loop phi copy count 和最终选择。
- 对 selector 增加小测试：高 phi pressure 的循环应回退直接 LIR；简单
  scalar-heavy 函数应选择 SSA-LIR。
- 继续保持 source-local coalescing 禁止规则，除非有更强的 SSA 等价证明。

验收：调试信息能解释每个低分 case 为什么走或不走 SSA-LIR；`fft*` 和
loop-heavy case 不出现 correctness 回归。

### P9 Floating-Point Oracle Notes

目标：不要把 expected/GCC 的浮点一 ulp 差异误判成编译器错误。

- `h-10-02/03` 一类 case 需要区分 expected 与 GCC 的差异；GCC 可能发出
  fused floating instruction，产生一 ulp 差别。
- benchmark 文档和 runner 行为必须继续说明 `BENCH_OUTPUT_ORACLE=auto`
  的优先级。

验收：strict expected、auto 和 gcc 三种模式的行为都可解释，文档与脚本
一致。

## 验证节奏

窄改动：

```sh
cargo test --locked --offline
STARLIGHT_DOCKER_BUILD=0 scripts/docker-hotspot-suite.sh smoke temp_result/docker-hotspots-smoke
```

IR/后端改动：

```sh
cargo test --locked --offline
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/functional temp_result/docker-functional-impl
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/h_functional temp_result/docker-hfunctional-impl
```

性能提交：

```sh
scripts/bench-hotspots.sh --limit 30 temp_result/docker-bench-vs-gcc/riscv-1/summary.tsv
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh bench Test_Cases/RISCV-1 temp_result/docker-bench-vs-gcc/riscv-1
```

接受标准：

- functional/h_functional 全 PASS；
- RISCV-1 不再出现 `STARLIGHT_OUTPUT_FAIL`；
- 至少一个低分代表簇有可解释的 assembly 指标改善；
- 文档同步到对应 pass 的边界、验证命令和已知风险。
