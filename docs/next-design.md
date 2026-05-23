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
- `MirAnalysisManager` 的 `PreservedAnalyses::Some` 现在会按 analysis
  依赖闭包失效缓存：例如 `ScopAnalysis` 依赖 CFG、DominatorTree、
  LoopInfo、AliasFacts 和 SCEV；如果 pass 只声明保留 SCoP 但没有保留这些
  输入，SCoP cache 仍会被丢弃，避免后续 transform 读到旧 legality facts。
- 新增 MIR verifier；默认编译路径不额外验证，以兼容 CFG cleanup 前的语义
  不可达块，`--verify-each` 可在每个 pass 后验证并把错误归因到具体 pass。
- 新增 debug flags：`--dump-before`、`--dump-after`、`--print-pass-stats`、
  `--time-passes`。
- `MirAnalysisManager` 构建 `DominatorTree`、`LoopInfo`、`ScevAnalysis`、
  `MemorySsaLite` 和 `ScopAnalysis` 时会优先复用已缓存的依赖分析，而不是在
  每个高阶分析内部重新构造 CFG/AA/SCEV。这不改变优化结果，但能避免
  consumer pass 逐步迁移到 context 后仍重复扫描函数。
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
- `RangeFacts` 现在能把区间上必真/必假的 i32 comparison 收敛成 exact
  boolean fact；`SccpLite` 在常量传播不能证明分支时，会用这些 range fact
  把确定的 `SwitchBool` 改成 `goto`，并通过 `range_branches_folded` stats
  记录命中。
- `bit-pack-simplify` 和 `rem-eq-zero-to-bitand` 已迁移到新 nonnegative 查询
  路径；`rem-eq-zero-to-bitand` 仍保留原有跨函数参数/返回非负推导，避免丢掉
  已覆盖的 crypto/radix 类 case。
- 这些改动仍不实现完整 SCEV、MemorySSA 或数组 noalias range proof；下一步
  才能把 SCEV candidate gate 和 memory cleanup 接到统一事实上。

### P1 已开始：SSA Scalar Optimizer

- SSA cleanup 已新增 SCCP-lite。它维护 `Unknown / Const / Overdefined`
  三点格和 executable block 集合，phi 只合并来自可执行前驱的 incoming，因此能
  删除 `while (0)` 这类 SSA 层才显式暴露出来的死回边。
- SSA cleanup 已新增常量 `SwitchBool` 折叠和 unreachable block removal。它接在
  SCCP/copy/constant folding 后运行，因此能把 SSA 层证明出来的常量分支真正转成
  `goto`，再清理死 block 和失效的 phi incoming。
- SSA cleanup 已新增 ADCE-lite。它从 `return`、`switch` 判别值、call 参数、
  store、place assignment、zero-init 和 load 这些必须保留的根开始，反向标记
  SSA value，并删除未标记的纯 `Assign` 和 dead phi tree。
- 这还不是 memory-aware SCCP/ADCE：目前不跟踪 load/store memory value，不做
  range lattice，不删除 dead store/load，不做 post-dominator driven dead control
  removal，也不跨 memory effect 做 MemorySSA。它只是把 SSA scalar optimizer 从
  “只替换 value”推进到“能用可执行边和活跃性收缩 CFG/value graph”的第一步。

### P2 已开始：MemorySSA-lite Substrate

- 新增 `src/mir/analysis/memory_ssa.rs`，提供只读 MIR MemorySSA-lite 分析。
  它不改写 MIR，只为后续 load CSE、DSE、LICM load hoist 和 scalar promotion
  提供统一 reaching-memory-def 查询。
- 分析以 `AliasFacts` 产生的 `MemoryKey` 为精确内存类，并额外维护一个
  `unknown` 版本。每个 memory use 记录两个 stamp：
  `unknown` reaching def 和可选的 key-specific reaching def。后续优化只有在
  两个 stamp 都稳定时，才能认为两个 load 处在同一内存版本。
- 精确 local/global/常量下标写只推进对应 key；call、unknown address store、
  deref-local 和 unknown-base exact place 会推进 `unknown`，从而保守阻断跨
  未知副作用的 load 复用。
- CFG join 使用有限高度 reaching-def lattice：相同 def 保留，不同 def 合并为
  `Unknown`。这让循环和 diamond CFG 能收敛，但不会假装知道某条路径上的具体写。
- `MirAnalysisManager` 现在缓存 `MemorySsaLite`。第一批 consumers 是
  `MaterializeRepeatedLoads` 和 `LoadStoreForward`：它们用 MemorySSA-lite 的
  key-specific reaching def 区分同一个 `MemoryKey` 的不同版本，同时继续保留原来的
  local-use 和 AliasFacts kill 规则，避免把 address store 的 unknown clobber 当成
  精确 noalias 证明。`MaterializeRepeatedLoads` 已允许沿唯一前驱/唯一后继的
  `goto` straight-line chain 传播 cached load，并通过 `loads_materialized` /
  `load_reuses` stats 记录触发情况；它仍不跨 branch join、call 或 may-alias
  write。
- `DeadStoreElim` 也已扩展到同一类 `goto` 直线边：一个 exact write 如果在唯一
  successor 中被同 key 写覆盖，且中间没有 may-alias read/write、call 或 join，
  前一个 write 会被删除，并通过 `stores_removed` stats 记录。它仍不做一般 CFG
  join DSE，也不跨 loop backedge。当前 RISC-V1/2 中有样例报告
  `stores_removed`，但这些命中包含既有单块 DSE；全量触发样例汇编相对
  `ff7bdf1` 为 unchanged，因此本项不声明性能分数收益。
- `DeadStoreElim` 和 `LicmLite` 已迁移成 `MirPassContext` consumer：它们从
  `MirAnalysisManager` 取得 `AliasFacts`、CFG、dominator 和 loop facts。
  LICM 的合法性保持原有边界，只额外记录 `hoisted_statements` stats，方便后续
  对低分样例关联 pass 命中和汇编变化。
- 下一步应考虑 LICM scalar promotion，以及把更多 ad hoc memory cache key 收敛到
  共享 helper。

当前边界：

- 这不是完整 MemorySSA：没有 memory phi 节点、没有 def-use 反向 use list、
  没有按 alias class 拆 unknown clobber，也不做 path-sensitive disambiguation。
- `AliasFacts` 的 `ConstIndex` / `ExactPlace` 已改用结构化 `PlaceKey` /
  `OperandKey`，不再依赖 debug repr；同一 root 下不同常量偏移可证明
  noalias。后续 AliasFacts v2 仍需要补 range-aware noalias 和 alias-class
  unknown clobber。
- 该分析目前服务于可验证基础设施，不应直接作为激进 load/store rewrite 的唯一
  依据；consumer pass 仍需要 alias kill、dominance、side-effect 和 target cost
  gate。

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

- 已完成 `PureCallCse`：该 pass 只处理用户定义纯函数的重复 call，并且只在
  唯一后继直线 CFG 中传播。纯函数判定要求函数体只读写标量 local，不包含
  load/store/zero-init/address-of，也不调用非纯函数；call key 只接受常量和
  scalar local copy 参数，`Move` 参数、外部函数、runtime 函数和非标量
  destination 都跳过。命中时把第二个 call 改成 `goto`，并在 target block
  开头插入 `dst = copy cached_result`。参数 local 或 cached result 被重新定义
  会 kill cache，因此它不是通用全局 value numbering，也不跨 branch join 或
  loop backedge。
- `PureCallCse` 的主要收益点是 RISC-V1 `fft1/fft2`：`fft` butterfly 原源码在
  一轮中两次计算 `multiply(wn, y)`，第二次只用于下半部分写回。MIR 中该形态
  原来是连续两个 `call multiply(copy %29, copy %35)`；现在第二次变成
  `sub.i32 x, cached_result`。生成汇编中 `fft` 热循环的 `call multiply`
  从“先写上半部分后再次调用”收敛为一次调用后复用 `a3`，随后只保留
  `multiply(wn, w)` 更新 twiddle。`fft1` StarLight 汇编行数 `474 -> 463`，
  全文件 `call` 数 `25 -> 23`。
- 本地双 baseline 测评参数为
  `RUNS=3 BENCH_ITERATIONS=3 BENCH_WARMUP_RUNS=1 BENCH_TIME_MODE=median`，
  `BENCH_CASES="fft0 fft1 fft2"`。相对提交前基线，GCC `-O2` 下
  `fft1` score `47.62 -> 60.25`，`fft2` score `65.61 -> 75.28`；
  GCC `-O3` 下 `fft1` score `42.14 -> 53.64`，`fft2` score
  `61.20 -> 66.31`。`fft0` 也保持 PASS 且未出现非误差范围回退。
- 已新增 `LoopInvariantCallHoist`：这是 late loop pass，放在
  loop-address/reduction/unroll 之后，避免破坏这些 pass 对 unique preheader
  的假设。它只处理 header-tested loop 中支配 latch 的用户纯函数 call，并通过
  复制安全 header guard 到 preheader 来保持 zero-trip 语义。当前目标形态是
  `fft1/fft2` 最终归一化 loop 的 `power(d, mod-2)`：call 参数在 loop 内不变，
  destination 只在 loop body 使用，原 body call 可被一次性 guarded precompute
  取代。后续实测必须单独比较 `fft1/fft2` 的 O2/O3 分数和生成汇编中的
  `call power` 位置，若其它样例回退则先看该 pass 是否错误 hoist 了非 must-run
  call。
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
  use/def 和跨 call 状态。`crosses_call` 现在由 CFG live-out 和 block 内反向
  live set 标记 call 之后仍活着的 vreg，避免把该不变量绑定到 SlotIndex
  segment 顺序或 call implicit clobber metadata。
- 已完成 Machine allocation matrix 与 GreedyRA：matrix 能检查
  vreg/physreg/fixed-reg 干扰并支持 assign/unassign；allocator 能按 priority
  分配、用 C/RVC compact GPR 做次级选择，具备 eviction/cascade 入口，并把
  不可分配 interval 记录为 split/spill plan。
- 已补强 call-crossing 不变量：即使某个 call 的 implicit clobber 列表未来
  漏填，allocation matrix 也会拒绝把 `crosses_call` 的 interval 分到
  caller-saved register；跨 call 的值只能进入 callee-saved register、被 split，
  或被 spill/rematerialize。
- 已完成 Machine spill rewrite：spilled vreg 会拿到独立 frame object，
  use 前插入 `pseudo.spill.load`，def 后插入 `pseudo.spill.store`，并返回
  rewrite 后新建 vreg。GreedyRA driver 已经接成 `allocate -> rewrite ->
  re-run` 主循环，rewrite 轮次、reload/store 数量进入 stats。
- 已完成第一版 rematerialization：spill rewrite 会把单一定义的
  `pseudo.loadimm` spilled vreg 当作纯常量，在每个 use 前重新生成短生命周期
  `loadimm`，并删除原 def，不再为它分配 frame object。当前还允许单 use 的
  `pseudo.loadaddr` / `pseudo.frameaddr`，但多 use 地址仍保持 spill，避免重复
  `la` 或 frame address 计算。现在也支持保守 predicate remat：只接受单 use
  的 `slt` / `sltu`，且必须带一个单 use `pseudo.loadimm` operand；rewrite 会把
  `loadimm + slt` 搬到 use 前。它仍不处理普通 ALU expression、浮点常量、内存/
  控制流指令、多 use expression 或多定义 operand；此前泛化 expression remat
  在 `h_functional/39_fp_params` 暴露过不可接受风险，因此保持这个窄边界。
  当前触发样例仍只有 RISCV-1 `if-combine2/3` 产生最终汇编变化；RISCV-2 全量
  diff 无变化。配套 late Machine combine 会在 GreedyRA 后把单 def 单 use 的
  `slt/sltu + beq/bne zero` 融成 `blt/bge/bltu/bgeu`，删除 predicate 临时值。
  这使 `if-combine2/3` 的 `func` 从 `precompute bool + stack spill + reload`
  变成 use 点直接分支：整份汇编 `sw/lw` 约从 `182/84` 降到 `101/3`，函数 frame
  从 832 字节降到 512 字节，`slt` 从 101 条降到 19 条。changed-case Docker
  r7/i5 bench 中 `if-combine2` 分数 `83.13 -> 83.91`，`if-combine3` 分数
  `80.73 -> 81.92`，没有 RISC-V2 可归因变化。
- 已完成第一版 loop-aware priority：GreedyRA 会从 Machine CFG 估计自然循环
  深度，用 `10^loop_depth` 给 use/def slot 加权，再把 weighted access density
  作为 spill priority 和 eviction 判断依据。它只改变 allocator 成本模型，
  不改变 liveness、合法性检查或 spill rewrite。
- 已完成 spill cost model 承载接口：`MachineRegAllocFeatures` 负责抽取
  RA feature，`MachineSpillCostModel` 负责打分，默认模型保持原
  loop-depth weighted density 行为。后续 ML-guided spill/split priority
  应接在这个接口上，legality 仍由 allocation matrix 和 verifier 保证。
- 已完成第一版 copy-affinity register preference：allocator 会扫描
  `pseudo.copy` / `pseudo.parallelcopy`，当 copy 另一端已经绑定到物理寄存器
  或 fixed ABI 寄存器时，优先尝试同一个寄存器。它不合并 live interval，
  只在 allocation matrix 证明该寄存器合法时生效。
- 已补齐 frame emission 的 incoming-stack-arg 不变量：只要 Machine IR
  显式使用 `s0` 作为 callee 栈上传参 base，leaf function 也必须建立 frame
  pointer。这样 copy-affinity 改善寄存器选择后，不会因为偶然少用
  callee-saved register 而省掉仍被栈参数读取依赖的 `s0` 初始化。
- 已完成第一版 conservative copy coalescing：GreedyRA 前会合并同 register
  class 且 live interval 不重叠的 vreg copy pair，并删除变成 self-copy 的
  `pseudo.copy` / `pseudo.parallelcopy` pair。它不处理重叠 interval、不同
  register class、物理寄存器约束冲突或复杂 split。
- 已给 pathological 超大 Machine 函数增加 compile-time guard。若函数超过
  4096 个 vreg，GreedyRA 会跳过 copy coalescing 和 eviction 搜索；若超过
  2048 个 Machine block，loop-depth spill priority 退回 uniform block
  frequency。这只保守化成本模型和启发式搜索，不改变 allocation matrix 的
  legality。触发动机是 `h_functional/29_long_line`：它会生成约 4039 个
  Machine block 和 8904 个 vreg，原先 copy coalescing / eviction / Machine CFG
  dominator 推导会让默认 `-S` functional gate 卡住。
- Machine allocation matrix 已避免全表 fixed-register 扫描：fixed use/def
  查询改为 `SlotIndex` 范围查询；已分配 interval 记录整体 live span，span
  不相交时跳过逐 segment overlap 检查。该改动不改变冲突定义，只降低大函数
  GreedyRA 的常数和尾部高压区成本。
- 新增 env-gated backend 诊断：`STARLIGHT_MACHINE_STAGE_STATS=1` 打印
  lower/combine/GreedyRA/schedule/emit 分阶段耗时和规模；
  `STARLIGHT_MACHINE_GREEDY_TRACE=1` 打印 GreedyRA 内部 coalesce、liveness、
  block-frequency、queue 和 allocation-loop 进度。默认关闭，不影响汇编。
- 已完成第一版 Machine producer-copy combine：GreedyRA 前会把单定义、单使用
  的生产者 vreg 直接改写成后继 copy 的目标，例如
  `pseudo.li %t, c; pseudo.copy %x, %t` 变成 `pseudo.li %x, c`，
  `fadd.s %t, ...; pseudo.copy fa0, %t` 变成直接定义 `fa0`。它只处理相邻
  producer/copy，要求 producer 结果全函数只有这一次 use；若 copy 目标是
  vreg，也要求目标 vreg 只有这一次 def，避免把循环归纳变量或跨 call live
  range 改写成同一 Machine vreg 的多定义 self-update。规则还要求 register
  class 一致；`zero` 目标和非纯控制/内存副作用形态不折叠。当前 RISC-V1/2
  全量最终汇编相对 `a3aab8d` 无变化，因此不声明性能收益；保留依据是它把
  生产者-copy 消除提前到 MachineIR/RA 前，并用 stats 暴露折叠数量。
- 已完成第一版 call-boundary live-range split：处理单次 def、跨唯一 call 且
  call 后仍有 use 的 spilled interval。改写会在 call 前插入
  `pseudo.spill.store`，在 call 后 reload 到新的 vreg；call 后 use 现在可以落在
  后继 CFG 区域内，但该区域必须只有这个 call block 作为入口，避免 reload 不支配
  use 的多前驱 join。只有重新 GreedyRA 后没有剩余 spill 才接受，否则回滚到原
  函数并继续 whole-interval spill rewrite。这能避免某些 caller-saved 压力 case
  把整段 interval 都 spill，但还不处理多 call interval、loop boundary split 或
  部分回滚后的混合 split。
- 已补齐 call-boundary split 诊断 counters：`STARLIGHT_MACHINE_GREEDY_STATS`
  会输出 split candidate、plan、rollback 以及 no crossing call、multi-def、
  crossing call 数量不为 1、def/call 顺序、CFG shape、use shape、无 call 后 use
  等拒绝原因。这些 counter 不改变分配决策，只服务于后续 RISC-V1/2 benchmark
  里判断 split 没触发到底是 legality、pressure 还是 shape 问题。
  当前 RISCV-1/RISCV-2 全量 compile stats 扫描没有样例出现 accepted
  `splits>0`，所以这一版只作为 correctness-guarded 基础设施提交，不声明
  性能分数收益；后续扩大到 loop boundary 或跨 block split 后再做分数 A/B。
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
- 已完成 `LoopGlobalValueHoist`：针对 RISC-V1 `gameoflife-*` 这类 loop bound
  存在于 scalar global 的程序，把 loop 内反复 `copy @width` / `copy @height`
  先放到唯一 preheader temp。合法性边界是：loop 必须有唯一 goto preheader；
  loop 内不能有 call 或 unknown store；`AliasFacts` 必须证明 loop 内写入不会
  may-alias 待读取的 scalar global。这样可以允许写不同 global array 的
  stencil/board update，同时拒绝写同一 scalar global 的循环。targeted RISC-V1
  O2/O3 bench 在 functional/h_functional 全绿后执行，触发集为
  `gameoflife-*`、`h-1-*`、`shuffle*`；`gameoflife-oscillator` 从 O2
  `59.50 -> 66.33`、O3 `60.43 -> 67.20`，`gameoflife-p61glidergun` 从 O2
  约 `67.28 -> 69.61`、O3 `65.53 -> 69.55`。有效原因不是静态 `lw` 数下降，
  而是 `width/height` 的动态 load 从 inner/outer loop header 移到 preheader，
  热路径 branch 直接使用寄存器。`h-1-*` 和 `shuffle*` 没观察到非误差范围的
  回退；短 runtime case 仍按 spread 解读，不声明小幅波动收益。RISC-V2
  触发集为 12 个样例，和 parent 做同样 targeted A/B 后，O2 平均分
  `95.73 -> 96.20`，O3 平均分 `92.39 -> 92.89`；单例负 delta 主要出现在
  短 runtime 或 spread 较大的 case，暂不按有效回退处理。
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
- 已完成第一步：最终 asm cleanup 会把浮点定义后紧跟的 dead `fsgnj.s` copy
  合并为直接定义 copy destination，例如 `fadd.s ft0, ...; fsgnj.s fa0, ft0, ft0`
  在 `ft0` 后续已死时改成 `fadd.s fa0, ...`。这只改变 dead temporary 的目标
  寄存器，不新增舍入点，也不重关联浮点运算。RISC-V1/2 全量汇编只有
  `h-2-01/02/03` 变化：每个 case 静态减少 2 条指令和 2 个 `fsgnj.s`，
  `flw/fsw` 与 frame reference 不变；targeted QEMU A/B 分数在本地 timing
  spread 内，不声明稳定提分。
- 已完成第二步：asm cleanup 现在把 `ft0-ft7/ft8-ft11` 这类 caller-saved
  临时浮点寄存器在 `call` 处视为被 clobber，因此 `fmv.w.x ft0, a0;
  fsgnj.s fs2, ft0, ft0; call ...` 可折成 `fmv.w.x fs2, a0; call ...`。
  规则不把 `fa0-fa7` 视为 dead，因为它们可能承载调用参数。相对
  `b23e54e`，RISC-V1/2 全量汇编仍只有 `h-2-01/02/03` 变化：每个 case
  再减少 1 条指令和 1 个 `fsgnj.s`，`flw/fsw` 与 frame reference 不变；
  targeted QEMU A/B 的 StarLight 原始耗时变化在 0.5% 内，不声明稳定提分。
- 已完成第三步：`li r, 0; fmv.w.x f, r` 在 `r` 后续可证明 dead 时改成
  `fmv.w.x f, zero`；若中间还有 dead `fsgnj.s` copy，则必须同时证明整数源
  和浮点临时寄存器都 dead 才跨三条指令折叠。相对 `df3a1e2`，RISC-V1/2
  全量汇编只有 `h-2-01/02/03` 与 `h-7-01` 变化：`h-2-*` 每个 case 减少
  3 条 `li 0`，`h-7-01` 减少 1 条循环内 `li 0`；两轮 targeted QEMU A/B
  都处在 timing spread 内，不声明稳定提分。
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
- 已新增 `LoopSimplify` 的唯一 preheader 规范化：当 loop header 存在多个外部
  predecessor，或唯一外部 predecessor 不是直接 `goto header` 时，插入空
  preheader 并重定向外部边。当前不做 single-latch 或 dedicated-exit 规范化。
- 已新增 `ScevAnalysis` 的第一版底座，能在 natural loop 中识别 i32
  counted induction 的 `{start,+,step}` addrec，并由 `MirAnalysisManager`
  缓存。`LoopAddressStrengthReduce` 已改为读取该分析提供的 induction
  addrec，不再在 pass 内重复做 IV pattern scan；后续应继续把 affine address
  线性化迁到 SCEV-lite。
- 增加行基址加列指针递推：把 `base[i * C + j]` 的内层循环降为
  `row_base + j` 或列指针自增。
- 已完成第一步：MIR `LoopAddressStrengthReduce` 可识别
  `base[row + j + c]` 中 loop-invariant `row` prefix，并规范成
  `Index(Index(base, row), j + c)` 后创建递推 pointer。
- 已完成一个 SCEV-lite 方向的小扩展：同一个 pass 现在可识别
  `base[j * k + c]` / `base[k * j + c]`，其中 `k` 必须是正整数常量；
  candidate key 使用 `stride * k` 归一化，rewrite 仍保留原始 element stride
  处理常量 offset，latch pointer recurrence 则按缩放后的 stride 自增。
  当前仍拒绝负 scale、zero scale、overflow 和带 prefix 后再整体缩放的表达式。
- 已完成嵌套 loop reentry guard：如果内层 loop exit 会通过唯一 preheader
  再进入 header，可以创建递推 pointer；如果存在绕过 preheader 的 reentry，
  或 loop 内含 call，则保持拒绝。对这种嵌套 reentry 形状只接受至少两次使用的
  candidate，避免 `transpose2` 类单次 prefixed access 因 live pointer 和
  latch update 产生回退。
- 已完成同迭代 preupdated-IV guard：如果一个地址候选出现在 induction 已经
  更新之后，例如 `i = i - 1; sum += a[i]`，则整类候选保守拒绝。否则
  preheader 中初始化的 `&a[start]` 会让首轮错误读取 `a[start]`，而原语义
  应该读取 `a[start - 1]`。
- 已完成 branchy innermost loop 的小幅放宽：`LoopAddressStrengthReduce`
  现在接受最多 8 个 block 的小型内层循环，但仍要求唯一 preheader、合法
  latch、无绕过 preheader 的 reentry、loop 内无 call，并继续使用
  candidate pressure gate。这个改动覆盖 `fft0/1/2` 的拆分 copy loop 和
  `gameoflife-*` 的条件 stencil loop；相对父提交，RISC-V1 汇编变化只出现在
  `fft0/1/2` 和 `gameoflife-*`。双基线 targeted bench：
  O2 下 `fft0/1/2` 分数为 `108.57/106.31/115.91`，
  `gameoflife-gosper/oscillator/p61` 为 `100.06/75.69/80.86`；
  O3 下对应为 `105.40/95.13/107.73` 和 `100.56/79.53/81.75`。
  汇编上，FFT 的 `addw i+base; slli; add; lw` 被内层 pointer recurrence
  替换；Game of Life 的中心行/目标行访问变成 `lw -4(ptr)`、`lw 0(ptr)`、
  `lw 4(ptr)` 和 `sw 0(ptr)`，减少每个 cell 的重复 row/column 地址计算。
- 已完成 SCEV-lite delayed copy-chain induction：`ScevAnalysis` 现在能识别
  同一 latch block 中 `next = i + step` 和最终 `i = copy next_copy` 之间
  有若干 statement 或短 copy-chain 的 update。它只追溯同 block 已见定义，
  depth 上限为 4，不跨 block、不解析非 `Use(Copy(Local))` rvalue，因此仍是
  保守的 addrec 识别。这个改动让 `LoopAddressStrengthReduce` 命中
  RISC-V1 `sl1/sl2/sl3` 中 3D stencil 的内层 `k` loop；相对父提交，RISC-V1
  汇编变化只出现在 `sl1/sl2/sl3`。双基线 targeted bench：
  O2 下 `sl1/sl2/sl3` 分数为 `82.41/79.74/92.33`，O3 下为
  `77.01/74.60/90.49`。其中 `sl2` 的 StarLight O3 时间从低分扫描中的约
  `0.299s` 降到 `0.274s`；汇编上中心行访问从显式 `slli/add/lw/sw`
  改为 `lw -4(ptr)`、`lw 4(ptr)`、`sw 0(ptr)` 和 `ptr += 4`。
- 已完成一个标量 strength-reduction 小步：`LoopScalarStrengthReduce` 复用
  `ScevAnalysis` 的 addrec，只把同 block、单定义、use 位于定义之后的
  `induction * const` temp 改成 `mul.rec` 递推。该 pass 主要删除
  `sort_search` 初始化循环中的 `i * 303`，但单独看该点收益很小，因为主耗时
  是 bubble sort 内层循环。
- 已完成一个保守 loop constant materialization：`LoopConstMaterialize` 只把
  同一 natural loop 中静态出现至少两次的非零 i32 比较常量放到 preheader，
  不处理 `mul/div/rem` 常量，避免挡住 power-of-two 和 immediate 优化。当前
  主要覆盖 `sort_search` 中 bubble sort 外层和内层共享的 `9999` bound；
  对父提交同环境 benchmark，`sort_search` 的 Starlight 时间从约 `0.410s`
  降到约 `0.295s`，`gameoflife-oscillator/p61` 和 `matmul2/3` 也有小幅收益。
- 已完成第二步：`LoopUnroll` 同时识别 bottom-tested `do-while` 和
  header-tested `while`，但通用展开现在只允许不触碰内存的纯 scalar loop。
  `01_mm*` 的回退说明 memory loop 不能只按 body statement 数展开：
  当前版本相对 origin/main 虽减少部分 `slli/add`，但静态 `lw/sw` 和
  spill 明显增加，BOOM 的 LSU 单发会把这些额外访存直接变成瓶颈。
  现在 `LoopUnroll` 已接入 pass stats：`candidates`、`unrolled`、
  `rejected_no_preheader`、`rejected_no_induction`、`rejected_shape`、
  `rejected_size`、`rejected_memory`、`rejected_call` 和 `rejected_rewrite`。
  这些 counter 不改变优化行为，只用于 benchmark 时区分“没有合法 loop”、
  “因为 memory cost 被拒绝”和“改写失败”。RISC-V1/2 全量汇编相对提交
  `b84ae6a` 为 `changed_count=0`，因此本项不做分数 A/B。
- 已完成第三步：`run_o1_passes` 在 `ReductionExpand`/`LoopUnroll` 后增加
  一轮 scalar cleanup：`SimplifyCfg`、`InstSimplify`、`CopyProp`、
  `CseLocal` 和 `DeadTempElim`。loop 复制后必须先清掉局部 copy 和死 temp，
  再进入 SSA/LIR 和寄存器分配；memory/loop-address pass 不在这里二次运行，
  避免基于变换后 CFG 重复外提或改写内存地址。
- 已完成第四步：`MaterializeRepeatedLoads` 仍在 loop 变换后 materialize
  重复且稳定的 scalar load。它先覆盖同一 basic block，现在也覆盖
  唯一前驱/唯一后继的 `goto` straight-line chain；跨块版本继续使用
  MemorySSA-lite key-specific reaching def、local-use kill 和 AliasFacts
  may-alias kill，且 pass stats 会记录 `loads_materialized` / `load_reuses`。
  当前 RISC-V1/2 触发扫描中，带 stats 的样例相对提交 `7e2470d` 汇编完全一致，
  说明这些命中来自旧的单块复用；跨块形态先作为 correctness-guarded substrate
  保留，不声明性能分数收益。后续把直接 successor 扩展成完整 straight-line
  chain 后，RISC-V1/2 全量汇编相对 `86768c1` 仍为 `changed_count=0`，说明当前
  benchmark 暂未形成需要该链式复用的新机器码形态。
  它适合配合未来 memory-aware unroll 使用；在当前阶段，它不再作为“让通用
  unroll 处理 memory loop”的补救手段。
- 已完成第五步：RV64GC 后端对
  `Index(Deref(simple_ptr), const, stride)` 直接发 `lw/sw/flw/fsw imm(base)`。
  数学依据是地址等式
  `addr(ptr[k]) = ptr + k * stride * sizeof(i32/f32)`；当 byte offset 落在
  imm12 时，把显式 `addi` 折进 load/store immediate 不改变内存位置，并减少
  BOOM LSU 前的地址生成指令。
- 已完成第六步：LIR `address_hoist` 从单条 statement 内的重复 index base
  扩展到同一 basic block 内的重复 index base。它为形如
  `base[row][col_a] + ...; ... base[row][col_b] ...` 的访问在首次使用前插入
  一次 `row.addr = addr base[row]`，后续访问统一改成 `row.addr[col]`。
  保守条件是 row base 中用到的 vreg 在首次使用到最后一次使用之间不能被重新
  定义，且不跨 `Move` operand；因此它只复用地址等式，不引入新的内存别名假设。
  在 `gameoflife-p61glidergun` 中，8 邻域访问从每个邻居重复计算 `row * 500`
  收敛为每个相邻行各计算一次 row base。RISC-V1 双基线测评显示：
  `gameoflife-p61glidergun` 从 GCC `-O2` score `30.45` 提升到 `65.33`，
  从 GCC `-O3` score `31.40` 提升到 `66.56`；StarLight 汇编行数从 `550`
  降到 `494`，静态指令数从 `451` 降到 `395`，`slliw` 从 `81` 降到 `51`。
  相邻样例 `gameoflife-gosper` 经重复测量仍保持约 `99-100` 分，
  `gameoflife-oscillator` 从旧基线约 `25-27` 分提升到约 `59-61` 分。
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

- 继续扩大 `MaterializeRepeatedLoads` 和后续 loop pass 的 stats 覆盖，方便
  benchmark 中区分 “因 memory cost 被拒绝”、“unroll 没触发” 和 “load 未复用”。
- 重新设计 memory-aware unroll。成本模型至少要估计 memory op 数、
  loop-carried scalar 定义数、展开后的 live temp 数、代码大小和可能 spill；
  只有在不增加 loop 内 frame reference 且能减少 LSU 压力时才允许处理
  `mm/gameoflife/transpose` 这类 loop。
- `MaterializeRepeatedLoads` 的下一步不再是更长直线链，而是让 loop pass 或
  memory-aware unroll 生成更多可复用的稳定 load；仍不跨 branch join，除非
  MemorySSA/alias 能证明 join 后的 reaching def 和 path value 都一致。
- 继续改善 `LoopAddressStrengthReduce` 的 candidate gate 和
  `AddressOf(Index(...))` latch 自增发射：candidate gate 已改为 pressure-aware，
  候选数少时保留 single-use 递推以覆盖矩阵内层指针滚动；候选数多时要求
  同一规范化地址至少出现两次。对于会经外层循环重新进入 inner preheader 的
  nested loop，single-use 候选进一步要求递推步长大于 1 且 target 不含
  `Deref`，避免为 stride-1 行扫描或 pointer-param array 创建过多
  `idx.ptr`。
  后续还要确保最终 RV64GC 尽量是 `addi ptr, ptr, imm12`。

### P4.5 LIR And Machine Local Load-Use Scheduling

目标：在不改变 memory order 的前提下，把独立 load 提前，缓解 load-use
latency。

- 已完成第一步：LIR cleanup 在单 basic block 内把 `v = load(addr)` 向前穿过
  纯 vreg arithmetic/copy/cast/address-of。
- 不跨 store、call、terminator、其他 memory read，也不跨会定义 load 地址
  依赖 vreg 或同一个 destination vreg 的语句。
- 已完成 Machine 层保守调度：寄存器分配并替换物理寄存器后，Machine scheduler
  会在单 block 内把 `lw/ld/flw/fld` 和 `pseudo.spill.load` 向前穿过独立的
  非内存、非控制流、无隐式寄存器副作用指令；不跨 store、call、branch、
  fence、parallel copy 或任何寄存器依赖。
- 数学依据：若被交换的纯语句既不读 load 结果、也不定义 load 地址依赖，且
  两者之间没有 memory side effect，则交换保持 SSA/LIR 数据依赖和内存语义。

验收：`cargo test --test lir lir_cleanup_` 和
`cargo test codegen::riscv::machine::schedule --lib` 通过；memory-heavy case
汇编中独立 load 更靠前，functional/h_functional 保持 0 fail。

### P4.6 已开始：Polyhedral SCoP Substrate

目标：先让多面体优化有 MIR 级承载 IR 和保守 detector，再考虑 loop
interchange、tiling 或 fusion。

- 新增 `src/mir/affine.rs`：定义 `AffineVar`、`AffineExpr`、
  `AffineConstraint`、`IntegerSet` 和 `AffineMap`。表达式会规范化同类项，
  作为后续 dependence test / schedule transform 的共同表示。
- 新增 `src/mir/scop.rs`：定义只读 `ScopAnalysis`、`Scop`、`ScopLoop`、
  `ScopStmt` 和 `AffineAccess`。当前 detector 接受单层 positive unit-step
  counted loop，也能识别一个内层 natural loop 完全包含于外层的两层 perfect-ish
  nest；要求唯一 goto preheader、SCEV addrec、header comparison 可转成
  integer-set domain，并且 loop body 没有 call、unknown store 或 pointer-param
  array access。
- `MirAnalysisManager` 现在缓存 `ScopAnalysis`，但 O1 pipeline 还没有任何
  pass 消费它或改写 MIR。这样可以先验证 detector 边界，不把 legality 和
  profitability 混在一个 aggressive transform 里。
- SCoP 现在记录 affine memory event 之间的保守依赖。第一版 dependence proof
  只精确处理同一 base 的一维 `i + c` 访问，分类 flow/anti/output，记录
  loop-independent 或 positive forward distance，并在常量 trip count 短于
  distance 时证明 no-overlap。非 unit、symbolic、多维或其他无法证明的冲突
  都记录为 `Unknown`，让后续 transform 能显式拒绝。
- 两层 nested SCoP 的 map inputs 会变成 `[Dim(0), Dim(1)]`，例如
  `a[i*4+j]` 记录为 `4*Dim(0)+Dim(1)`。第一版二维 dependence proof 只支持
  row-major 形态 `C*Dim(0)+Dim(1)+c`，且要求内层常量 domain 是 `[0,C)`；
  它能记录 `[0,1]`、`[1,0]` 这类 vector distance。其他多维冲突仍是
  `Unknown`。
- SCoP 已有 loop-interchange legality 查询接口，但仍不改写 MIR。接口要求
  交换的 loop depth 相邻；对每条 dependence 先交换 distance vector 的对应
  维度，再检查结果是否 lexicographically non-negative。`Unknown`、
  不足维度或交换后首个非零分量为负的 dependence 都会拒绝 transform。
- SCoP 还提供只读 interchange locality 查询：在 legality 通过后统计每个
  affine access 的内层 loop stride 是否因交换变小或变大。例如
  `a[j*4+i]` 在 `for i` / `for j` 下当前内层 stride 是 `4`，交换后内层
  变成原来的 `i`，stride 变成 `1`，会被记为 improved；`a[i*4+j]` 则会被
  记为 worsened。这个查询只为后续 BOOM locality/register-pressure 成本模型
  提供输入，不会单独触发 rewrite。`profitable_interchange_candidates()`
  会把 legality 通过且 improved access 多于 worsened access 的相邻 loop pair
  收敛成候选列表，供未来 transform pass 消费。
- 新增 `ScopSchedule` / `ScopInterchangePlan` 只读计划对象。当前 schedule
  只记录 loop permutation：`order[scheduled_depth] = original_depth`；一个
  两层 interchange plan 会把 identity `[0,1]` 变成 `[1,0]`。这让后续 MIR
  rewrite、tiling trace 或 autotuning database 可以引用同一个 schedule 表示。
- `ScopInterchangePlan::trace()` 会生成稳定的 `ScopScheduleTrace`，例如
  `loops=2;ops=[interchange(0,1)];order=[1,0]`。这不是 autotuner，只是把
  schedule op 和最终 permutation 用可比较的字符串固定下来，后续才能把
  benchmark 结果、回滚原因或 learned cost feature 关联到同一个 transform。
- `ScopInterchangePlan::feature_vector(scop)` 会生成稳定的
  `ScopInterchangeFeatureVector`，包含 loop/statement/access/dependence
  计数、dependence kind/distance 分布，以及 interchange locality 的
  improved/worsened/unchanged 计数。`Scop::profitable_interchange_feature_vectors()`
  只对已通过 legality 和 locality gate 的候选生成 feature；它仍不决定是否
  rewrite MIR。
- 新增 `ScopScheduleTuningRecord`，把 trace key、target fingerprint 和
  outcome 放到同一个只读记录里。Outcome 目前只区分 correct runtime 数据、
  incorrect，以及 rejected reason；记录可以编码成稳定的
  `scop-tuning-v1` tab-separated 文本行，字段内部只转义 tab/newline/percent。
  `ScopScheduleTuningDatabase` 则把多条 record 组成可读写文本集合，并能为
  同一 `target + trace` 按 `(median_ns, p95_ns, compile_ms)` 选择最佳
  successful record。这只是后续 autotuning database 的 durable substrate，
  不包含 runner 或自动搜索策略。
- `ScopInterchangePlan::select_with_tuning(scop, database, target)` 是第一版
  tuning-aware selector。它先要求候选仍满足 locality profitability；再优先
  接受数据库中同一 `target + trace` 的最佳 successful measurement；如果没有
  successful record 但有 incorrect/rejected 记录，则拒绝；完全没有记录时才
  返回 heuristic accept。这个 selector 仍不触发 MIR rewrite。
- `Scop::select_interchange_plans_with_tuning(...)` 会给每个 profitable
  interchange plan 生成选择结果；`best_interchange_plan_with_tuning(...)`
  进一步过滤 reject，并在 measured plan 之间按 runtime tuple 选择，在
  heuristic plan 之间按 locality benefit 选择。它是给后续 transform pass
  使用的只读入口。
- 数学边界：当前 domain 形如 `{ i | start <= i < bound }` 或
  `{ i | start <= i <= bound }`，array access map 形如 `A[f(i, symbols)]`。
  因为还没有 congruence constraint，所以先拒绝非 unit step；因为还没有
  pointer noalias 证明，所以先拒绝 `DerefLocal` base。

验收：`cargo test --lib mir::scop`、`cargo test --lib mir::` 和 functional
通过；后续新增 polyhedral transform 前必须先给 dependence legality 增加覆盖，
再让 transform 消费 `ScopAnalysis`。RISC-V1/2 跑分留给真正改写 MIR/LIR/后端
输出的 pass。

### P5 Branch And Compare Lowering

目标：降低 `if-combine2/3` 的 `li`、`mv`、`slt` 和空跳转链。

- 已完成机器块布局：发射前按 successor 贪心排序，让 jump target 或可反转的
  branch target 尽量成为下一条 label；现有 asm cleanup 因而能删掉更多
  `jal zero`。
- 已完成相邻地址折叠：当 `addi addr, base, imm` 后紧跟 load/store，且
  `addr` 后续已死时，最终 asm cleanup 会折成 `load/store imm+off(base)`。
- 已完成死目标寄存器的 def+move 合并：`addiw a0, i, 1; mv i, a0`
  这类形态在 `a0` 后续已死时改成直接定义 `i`；浮点 `fsgnj.s` copy 也按同一
  dead-def 不变量处理；`li r, 0; sw r, off(base)` 改成 `sw zero, off(base)`。
  本地热点静态汇编里 `crypto-1` 从约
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

- 已完成保守的第一步：`InstSimplify` 在单 block 内跟踪 i32 线性表达式，
  只把完全抵消成常量的 `add/sub/neg` temp 链改写为常量；任一源 local
  被重定义时会丢弃依赖它的线性事实，避免把不同版本的变量错误相消。
- 已完成 late `InlineConstReturn`：当前序 cleanup 把 helper 简化成
  “单 block、无 statement、返回常量”后，把 call terminator 改成常量赋值
  加 `Goto`，随后由 `FunctionDce` 删除无调用 helper。`crypto-1/2/3`
  的 `_or` 在当前源码语义下被证明恒为 `0`，两处 `_or` call 因此被移除。
- 本地 RISC-V1 crypto 子集，基线为 commit `7e8e908`，参数为
  `RUNS=5 BENCH_ITERATIONS=3 BENCH_WARMUP_RUNS=1 BENCH_TIME_MODE=median`：
  对 GCC `-O2` 的平均分 `60.494453538 -> 82.119221224`，对标量
  RV64GC GCC `-O3` 的平均分 `58.741814414 -> 80.018777397`；两个配置下
  三个样例均 PASS。`crypto-1` StarLight 汇编 `487 -> 413` 行，`_or`
  符号和两处 `call _or` 消失。
- 先内联小型纯 bit helper：`_and`、`_xor`、`_or`、`_not`、小 `rotl*`
  包装函数。必须保持预算，禁止递归和大数组函数误内联。
- 已完成 `BitLoopCallSimplify`：当结构化 bit-and 模拟循环的一侧实参是
  正的低位连续 mask `2^k - 1` 时，把 call 改为
  `(x & mask) & -(x > 0)`。这专门覆盖 performance `crc*` 中
  `_and(crc, 255)` 的 32 轮 helper call；保留 `x > 0` guard 是为了维护
  SysY 有符号 `%`/`/` 对负数的原始结果，不能放宽成通用 `_and(a,b)`。
- 已扩展同一个 pass 处理结构化 xor 模拟循环：只有一侧实参被
  `RangeFacts` 证明非负时才改写。对于 `crc*`，第一轮先把
  `_and(crc,255)` 变成非负 mask 值，`SimplifyCfg` 合并直线块后第二轮再把
  `_xor(masked, p[i])` 变成纯标量 bitwise 表达式；另一侧未知符号值仍保留
  signed `%`/`/` 语义的负数路径。
- performance `crc1/2/3` 专项验证：相对只做 low-mask and 的上一轮，
  GCC `-O3` baseline 下 StarLight 本地分数约 `49/49/50 -> 66/69/68`；
  相对原始 performance baseline 约 `39/39/40 -> 66/69/68`。三组 CRC
  汇编一致从 `128` 条静态指令降到 `111`，`jal 5 -> 4`、`sraiw 14 -> 8`、
  `andi 10 -> 6`。同一专项里的 `crypto-1/2/3` 汇编未变化，时间差视为测量波动。
- rotate idiom 只能在语义已证明时启用。`x * 2^k + x % 2^k` 不是无条件
  32-bit rotate-left，因为 SysY 整数是有符号语义，`%` 和溢出都需要证明。
- 在 MIR/SSA 中补 non-negative 或 bit-width facts 后，再考虑把 rotate
  发成 `shl/shr/or`。

代表用例：

```sh
scripts/docker-hotspot-suite.sh arith temp_result/docker-hotspots-arith
BENCH_CASES="crypto-1 crypto-2 crypto-3" \
  STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh bench Test_Cases/performance temp_result/docker-bench-crypto
```

验收：`call`、`div/rem`、`mv` 指令数下降；输出仍与 oracle 一致。

### P7 Swap Pattern For Sort/Search

目标：降低 `sort_search*` 中固定 swap 片段的冗余 load/store/move。

- 已完成 `SwapCompareReuse`：该 pass 放在 loop transform 后的 scalar cleanup
  中，先让 `LoopAddressStrengthReduce` / copy cleanup 把 bubble-sort 内层
  规整成 `*ptr` 和 `*ptr[1]`，再识别
  `cond = *ptr > *ptr[1]; if (cond) swap(*ptr, *ptr[1])`。它只接受唯一前驱
  branch target、向前 CFG edge、同类型 memory place，以及 compare/swap 之间
  的纯 scalar copy；不跨 join、backedge、call 或其他 memory operation。
- 数学依据：原程序在 compare 时已经按顺序读取 `x = A[j]`、`y = A[j+1]`。
  在唯一 taken edge 到 swap block 且中间无 memory side effect 时，swap block
  重新读取的两个值仍分别等于 `x`、`y`。因此
  `tmp=A[j]; A[j]=A[j+1]; A[j+1]=tmp` 可改成
  `A[j]=y; A[j+1]=x`。即使两个 place 相同，该等价仍退化成 no-op；当前实现
  仍拒绝完全相同的 place，避免为无收益形态创建 temp。
- RISC-V1 全量编译扫描中只有 `sort_search` 触发，`rewritten_swaps=1`。
  生成汇编的 bubble-sort inner loop 从
  `lw,lw,branch,lw,lw,sw,sw` 变成 `lw,lw,branch,sw,sw`，StarLight
  `sort_search` 汇编 `lw` 数 `6 -> 4`、行数 `159 -> 157`。
  本地双 baseline 测评参数为
  `RUNS=5 BENCH_ITERATIONS=3 BENCH_WARMUP_RUNS=1 BENCH_TIME_MODE=median`：
  GCC `-O2` score `63.80 -> 64.87`，GCC `-O3` score `63.90 -> 64.78`。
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
  loop phi copy count 和最终选择。已完成第一步：
  `STARLIGHT_SSA_LIR_STATS=1` 会输出 `ssa-lir-select` 行，包含
  `mode`、`selected`、`auto_selected`、`direct_cost`、`ssa_cost`、
  `pressure_penalty`、`blocks`、`phis`、`phi_copies`、`loop_phi_copies`
  和 `edge_copy_cost`。
- 已有临时二分开关：`STARLIGHT_DISABLE_SSA_LIR=1` 可跳过 SSA-LIR 候选，
  `STARLIGHT_FORCE_SSA_LIR=1` 可强制使用 SSA-LIR 候选，
  `STARLIGHT_MIR_MAX_PASSES=N` 可截断 MIR O1 pipeline。它们只用于定位
  correctness/perf 回归，不应作为比赛默认策略；disable 和 force 同时设置时
  disable 优先。
- 已对 selector 增加小测试：高 phi pressure 的循环应回退 direct LIR；
  简单 scalar-heavy 函数应选择 SSA-LIR；selection report 必须能复现 cost
  和最终 decision。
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
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh bench Test_Cases/RISCV-1 temp_result/docker-bench-vs-gcc/riscv-1
scripts/bench-hotspots.sh --limit 30 temp_result/docker-bench-vs-gcc/riscv-1/gcc-O2/summary.tsv
scripts/bench-hotspots.sh --limit 30 temp_result/docker-bench-vs-gcc/riscv-1/gcc-O3/summary.tsv
```

接受标准：

- functional/h_functional 全 PASS；
- RISCV-1 不再出现 `STARLIGHT_OUTPUT_FAIL`；
- 至少一个低分代表簇有可解释的 assembly 指标改善；
- 每次做 RISC-V 性能测评都要验证有效性：列出提升点和回退点，打开生成的
  具体汇编解释改写为什么有效；如果某样例分数出现非误差范围下降，先分析
  对应 pass 的适用条件、成本模型或代码形态问题，再决定保守化或回滚；
- 文档同步到对应 pass 的边界、验证命令和已知风险。
