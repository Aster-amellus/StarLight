一句工程目标：

**把当前“mutable MIR + sidecar SSA + LIR 兜底 cleanup”的历史形态，重构成一条明确的中端主线：Lowered MIR 只负责 lowering/canonicalization/memory/loop-shape，SSA-based MIR 成为主 optimizer IR，LIR 只负责 de-SSA、vreg/frame-object materialization 和 target-adjacent cleanup。**

这个方向合理，而且和当前代码的真实走势一致。当前主路径已经收敛为：

`build_mir -> run_o1_passes -> run_required_pre_ssa_lowering -> mir::ssa::build_ssa -> mir::ssa::optimize_ssa -> lower_mir_ssa_to_lir`

见 `src/lib.rs`。`src/ssa` 顶层 sibling module 已删除，SSA 归入
`src/mir/ssa`；LIR lowering 入口已改为
`lower_mir_ssa_to_lir(&MirSsaProgram)`，不再同时读取原始 MIR，也不再重跑
promotion plan。剩余工作应围绕 OKR 清单逐条收口，而不是恢复历史兜底路径。

下面是一套可以直接作为重构规划使用的 OKR、范围和验收标准。

---

# 总体目标状态

最终流水线应当固定为：

```text
Frontend AST
  -> Typed HIR
  -> Lowered MIR / Pre-SSA MIR
       lowering cleanup
       CFG cleanup
       zero-init lowering
       memory lowering / memory cleanup
       loop shape normalization
       cheap local simplification
       IPO/inlining
  -> SSA-based MIR / MirSSA
       SCCP
       GVN / global CSE
       DCE
       global copy propagation
       scalar LICM
       range simplification
       scalar canonicalization
  -> LIR
       phi elimination / de-SSA
       vreg materialization
       frame-object materialization
       late address normalization
       trivial copy/dead-vreg cleanup
  -> Machine IR / RISC-V lowering
```

核心边界：

`Lowered MIR` 是 mutable、place-based、适合 lowering 和 memory/loop shape 的 IR。
`MirSSA` 是 scalar SSA + explicit memory 的 optimizer IR。
`LIR` 是 post-SSA、target-independent low-level IR，不再承担高层标量优化兜底。

不要把 SSA 做成独立于 MIR 的另一个世界。更合理的命名是：

```text
src/mir/
  lowered/
  ssa/
  analysis/
  passes/
```

而不是继续保留现在的：

```text
src/mir/
src/mir/ssa/
```

---

# OKR 0：建立基线和重构护栏

## Objective

先冻结当前行为，建立可验证基线，避免重构过程中把性能问题、正确性问题和架构迁移问题混在一起。

## Key Results

KR0.1：建立一组固定 regression suite，覆盖：

* O0 正确性；
* O1 正确性；
* MIR dump；
* SSA dump；
* LIR dump；
* RISC-V asm 输出；
* loop-heavy case；
* memory-heavy case；
* signed div/rem/shift case；
* array/pointer case；
* function inlining/tail recursion case。

KR0.2：新增或补齐 `--verify-each` 的覆盖范围。现在 CLI 只有 `debug.mir.verify_each`，见 `src/main.rs:127-129`。重构后应支持：

```text
--verify-mir-each
--verify-ssa-each
--verify-lir
```

或者统一成：

```text
--verify-each
```

但内部要分别跑 MIR verifier、SSA verifier、LIR verifier。

KR0.3：给 pass manager 增加 analysis build/hit/miss 统计。当前已有 pass stats 和 timing，见 `src/mir/pass_manager.rs:386-439`，但没有分析缓存命中/重建统计。需要增加：

```text
analysis-builds.cfg
analysis-builds.dom
analysis-builds.loop-info
analysis-builds.alias
analysis-builds.scev
analysis-builds.memory-ssa
analysis-cache-hits.*
```

KR0.4：重构前后，O0/O1 的所有可执行测试输出一致。允许 IR dump 变化，但最终行为必须一致。

## 验收标准

能运行：

```text
compiler -O1 --verify-each --print-pass-stats --time-passes
```

并能看到：

* 每个 pass 的运行次数；
* 每个 pass 的变更 counters；
* 每类 analysis 的重建次数；
* MIR/SSA/LIR verifier 全通过。

---

# OKR 1：重定义 IR 架构，把 SSA-based MIR 变成主 optimizer IR

## Objective

把现在的 MIR + SSA 关系重构成“Lowered MIR + MirSSA”的统一 MIR 模块，消除 `src/ssa` 顶层 sibling 结构，明确 SSA 是 MIR 的优化形态。

## 当前状态

当前代码已经完成主干正名：

* `src/lib.rs` 只导出 `mir`，不再导出顶层 `ssa`；
* `src/mir/ssa/tree.rs` 定义 `MirSsaProgram`、`MirSsaFunction`、`MirSsaBlock`；
* `MirSsaPlace` 已使用 `Memory(MemoryObjectId)` / `Global` / `Deref` / `Index`，
  不再保留 `Local(LocalId)`；
* `SsaLitePlan` 已归入 `src/mir/ssa/promotion.rs`，属于 SSA construction；
* LIR lowering 只接收 `MirSsaProgram`，`FunctionLowerer` 只持有
  `&MirSsaFunction`。

## Key Results

KR1.1：模块结构调整为：

```text
src/mir/
  lib.rs
  common/
    types.rs
    ops.rs
  lowered/
    tree.rs
    builder.rs
    dump.rs
    verify.rs
    passes/
  ssa/
    tree.rs
    builder.rs
    dump.rs
    verify.rs
    passes/
    analysis/
  analysis/
    cfg.rs
    dom.rs
    loop_info.rs
    alias.rs
    scev.rs
    memory_ssa.rs
```

可以分阶段做，不要求一次性移动全部文件；但最终 `src/ssa` 顶层模块应删除。

KR1.2：类型命名清晰化：

```rust
LoweredMirProgram
LoweredMirFunction
MirSsaProgram
MirSsaFunction
MirSsaBlock
MirSsaValue
```

public API 里应避免 `SsaProgram` 这种脱离 MIR 上下文的名字。

KR1.3：`SsaLitePlan` 从 `mir::analysis` 移到 `mir::ssa::promotion` 或
`mir::ssa::builder`。当前已在 `src/mir/ssa/promotion.rs`，只由
`src/mir/ssa/builder.rs` 消费；LIR lowering 不依赖它。

KR1.4：`MirSSA` 必须自足。LIR lowering 不再接收原始 MIR。

目标 API：

```rust
lower_mir_ssa_to_lir(&MirSsaProgram)
```

KR1.5：`SsaPlace::Local(LocalId)` 消失，改成显式 memory object：

```rust
pub enum MirSsaPlace {
    Memory(MemoryObjectId),
    Global(SymbolId),
    Deref(Box<MirSsaOperand>),
    Index {
        base: Box<MirSsaPlace>,
        index: MirSsaOperand,
        stride: usize,
        element: ScalarType,
    },
}
```

新增：

```rust
pub struct MemoryObjectDecl {
    pub name: Option<String>,
    pub ty: MirType,
    pub object: Option<MirObjectType>,
    pub kind: LocalKind,
    pub source: Option<LocalId>,
    pub bytes: i64,
    pub align: i64,
}

pub enum LocalStorage {
    Promoted,
    Memory(MemoryObjectId),
    Eliminated,
}
```

## 验收标准

代码级验收：

* `src/lib.rs` 不再 `pub mod ssa` 作为顶层模块；
* `src/lir/lower_ssa.rs` 不再 import `crate::mir::analysis::SsaLitePlan`；
* LIR lowering 不再持有 `mir_function: &MirFunction`；
* LIR lowering 入口只保留 `lower_mir_ssa_to_lir(&MirSsaProgram)`；
* `SsaPlace::Local(LocalId)` 被删除或仅在过渡兼容层存在；
* SSA dump 中可以看到 memory object / frame object 来源；
* SSA verifier 能验证所有 memory object 引用合法。

---

# OKR 2：重构 pass manager，让职责、分析读取、分析失效彻底分离

## Objective

修复当前大量旧 pass 只实现 `run()` 的问题，消除“每跑一次 pass 就清空所有 analysis cache”的浪费，并建立可维护的分析失效模型。

## 当前状态

`MirPass::run_with_context` 已是必需方法，`MirPass::run` 只保留为兼容
wrapper。stable pipeline 中的 pass 都实现 `run_with_context()`，不再依赖
默认 `PreservedAnalyses::None`。pass 层已经有 `PassInfo`、`AnalysisUsage`、
`ChangeSet`、`FunctionPassDriver` 和共享 counters；analysis manager 负责按
preservation 结果统一失效，并能打印 build/hit 统计。

## Key Results

KR2.1：修改 `MirPass` trait，最终让 `run_with_context` 成为必需方法，`run()` 变成兼容 wrapper。

目标形态：

```rust
pub trait MirPass {
    fn info(&self) -> PassInfo;

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PassResult, CompileError>;

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        let mut ctx = MirPassContext::default();
        self.run_with_context(program, &mut ctx)?;
        Ok(())
    }
}
```

不再允许默认 `PreservedAnalyses::None`。

KR2.2：把当前 `PreservedAnalyses` 从 pass 手写结果，改成由 `ChangeSet` 或 `Invalidation` 统一推导。

当前 `ChangeSet::preserved()` 已能保留 CFG/Dominator/LoopInfo 等结构分析；
后续只在发现具体过宽失效时继续细化。

建议改成：

```rust
pub struct ChangeSet {
    pub cfg: bool,
    pub block_layout: bool,
    pub scalar_values: bool,
    pub address_values: bool,
    pub memory_events: bool,
    pub locals: bool,
    pub function_list: bool,
    pub symbols: bool,
}
```

再由 analysis manager 统一计算 invalidation。

KR2.3：建立明确 invalidation matrix。

建议第一版规则：

| Change kind           |                         CFG |                    Dom |               LoopInfo |                             AliasFacts |                  Range |                   SCEV |                     MemorySSA Lite |                   SCoP |
| --------------------- | --------------------------: | ---------------------: | ---------------------: | -------------------------------------: | ---------------------: | ---------------------: | ---------------------------------: | ---------------------: |
| no change             |                    preserve |               preserve |               preserve |                               preserve |               preserve |               preserve |                           preserve |               preserve |
| scalar values only    |                    preserve |               preserve |               preserve |                               preserve |             invalidate |             invalidate | preserve 或 conservative invalidate |             invalidate |
| address values        |                    preserve |               preserve |               preserve |                             invalidate |             invalidate |             invalidate |                         invalidate |             invalidate |
| memory events/order   |                    preserve |               preserve |               preserve | preserve unless addressability changed |         maybe preserve |         maybe preserve |                         invalidate |             invalidate |
| locals added/removed  | preserve unless CFG changed |               preserve |               preserve |                             invalidate |             invalidate |             invalidate |                         invalidate |             invalidate |
| CFG changed           |                  invalidate |             invalidate |             invalidate |   maybe preserve if no address changes |             invalidate |             invalidate |                         invalidate |             invalidate |
| function list changed |      module-wide invalidate | module-wide invalidate | module-wide invalidate |                 module-wide invalidate | module-wide invalidate | module-wide invalidate |             module-wide invalidate | module-wide invalidate |

这比当前“只要 memory/address/locals 就 None”更合理。

KR2.4：所有 stable MIR passes 实现 `run_with_context()`，并返回精确 change。

优先级：

第一批必须修：

```text
SimplifyCfg
ConstFold
CseLocal
LoopSimplify
SmallFunctionInlining
TailRecursionElimination
DeferZeroInit
LargeZeroInitLoop
StoreAddressReuse
```

第二批中只保留通用 bool/cfg canonicalization；contest-style specialization
已经删除，不再作为 stable pass 修补。

KR2.5：增加 pass manager 断言：

```text
Stable pipeline 中不允许存在使用 default run_with_context 的 pass。
```

实现方式可以是直接删除默认实现，也可以在 debug build 中给默认实现打 panic。但最终建议删除默认实现。

## 验收标准

* `rg "fn run_with_context" src/mir/passes` 能覆盖所有仍在 stable pipeline 的 pass；
* `MirPass` trait 不再默认返回 `PreservedAnalyses::None`；
* `SimplifyCfg` 无变化时返回 preserve all；
* `ConstFold`、`CopyProp`、`CseLocal` 仅 invalidates scalar/address/range/scev，不 invalidates CFG/Dom/LoopInfo；
* `LoopSimplify` 只有真正插入 preheader 时才 invalidates CFG；
* analysis stats 能证明 local scalar cleanup 不再反复重建 CFG/Dom/LoopInfo；
* 增加 unit tests 验证 invalidation dependency 关系。

---

# OKR 3：重写 pipeline，消除 stable pipeline 里的 contest/idiom 特化

## Objective

让默认 `-O1` pipeline 只包含通用、语义可证明、可维护的优化；把 contest/research/experimental pass 全部隔离到 profile。

## 当前状态

旧 stage-bundle pipeline 和旧 idiom 目录已经删除。当前 `o1_pipeline()`
直接列出 stable MIR pass；research/contest profile entrypoint 没有保留不可达
兼容层。代码中不再保留基于函数名、测试形态或 contest 模板的默认
specialization。

## Key Results

KR3.1：保留明确 profile vocabulary：

```rust
pub enum OptimizationProfile {
    Stable,
    Aggressive,
    Research,
    ContestLab,
}
```

当前选择删除 research/contest pass 和不可达 profile entrypoint，而不是为了
vocabulary 维护空枚举；如果未来重新引入非 stable pass，再把 profile 接到
`CompileOptions`。

```rust
pub struct CompileOptions {
    pub optimize: bool,
    pub profile: OptimizationProfile,
}
```

默认：

```text
-O1 -> Stable
--opt-profile aggressive -> Aggressive
--opt-profile research -> Research
--opt-profile contest-lab -> ContestLab
```

KR3.2：stable pipeline 不允许包含非 stable pass：

```text
PassProfile::Aggressive
PassProfile::Research
PassProfile::ContestLab
```

可以在 pipeline build 完成后 assert：

```rust
assert_stable_pipeline_has_no_contest_or_experimental_passes(&passes);
```

KR3.3：删除旧 `IdiomSpecialize` 分类。

建议改成：

```text
ScalarCanonicalization
CfgCanonicalization
LoopIdiomRecognize
Research
ContestLab
```

`IdiomSpecialize` 这个名字本身会鼓励“模板特判”。通用 loop idiom 可以存在，
但应带 legality proof，且不能依赖函数名、文件名或测例形态。

KR3.4：旧 idiom pass 目录被拆掉。保留的通用规则已经按职责归到
`bool_*`、`defer_zero_init`、`zero_init_loop`、`scalar_canonicalization`
和 memory passes；不能证明通用性的 specialization 已删除。

KR3.5：函数名/测试形态驱动的 specialization 已从 stable pipeline 删除。

KR3.6：基于函数名/测例形态的 bit-loop specialization 已删除。当前保留的
bit-loop rewrite 是结构识别，服务 `crc*` 这类性能样例，并带 signed
semantics 测试；后续若继续整理，应把它收敛为有 legality proof 的通用 loop
idiom，而不是恢复旧 specialization。

## 验收标准

* stable `o1_pipeline()` 中没有任何 `Contest` 或 `Experimental` pass；
* stable pass 不依赖函数名、文件名、测例名或注释触发优化；
* 旧 idiom pass 目录被删除；
* 所有 bit/rem/bool 优化都有 legality 注释和 signed semantics 测试；
* 函数名/测试形态驱动的 specialization 直接删除；
* bit-loop rewrite 不依赖函数名、文件名、测例名或注释，且有 legality 测试。

---

# OKR 4：建立新的 MIR stable pipeline

## Objective

MIR 保留用户希望的职责：

```text
lowering cleanup
CFG cleanup
zero init lowering
memory lowering
loop shape normalization
cheap local simplification
inlining
```

同时把真正 global scalar 优化迁移到 SSA。

## 建议 stable MIR pipeline

第一版建议：

```text
MIR required lowering / cleanup:
  SimplifyCfg
  DeferZeroInit
  LargeZeroInitLoop
  SimplifyCfg

MIR cheap local canonicalization:
  ScalarCanonicalization
  CopyProp
  CseLocal
  DeadTempElim
  SimplifyCfg

MIR IPO:
  SmallFunctionInlining
  TailRecursionElimination
  ConstantReturnInlining
  FunctionDeadCodeElimination
  SimplifyCfg

MIR memory group:
  PureCallCse
  LoadStoreForwarding
  DeadStoreElimination
  RepeatedLoadMaterialization
  StoreBackElimination

MIR loop shape + loop-address group:
  LoopOptGroup(max_rounds = 2)

Final pre-SSA cleanup:
  SimplifyCfg
  ScalarCanonicalization
  CopyProp
  DeadTempElim
```

注意：旧 MIR SCCP 不应长期留在 MIR stable pipeline。保留 SCCP 这个能力，但迁到 SSA；当前 MIR 版本已经按目标删除。

## 当前 mandatory lowering 状态

O1 pipeline 已在 MIR pipeline 中运行 `LargeZeroInitLoop`；O0 在
SSA construction 前执行 mandatory lowering。当前实现保持：

```text
run_required_pre_ssa_lowering(program)
```

并保证 O0/O1 都只经过一次 mandatory lowering；LIR lowering 复用
`build_ssa_with_debug()`，不再在 O1 后重复跑 `LargeZeroInitLoop`。

## Pass 去留表

| Pass / 功能                             | 目标处理                                             | 目标位置                         |
| ------------------------------------- | ------------------------------------------------ | ---------------------------- |
| SimplifyCfg                           | 保留                                               | MIR cfg + SSA cfg 各一版        |
| ConstFold                             | 功能保留，独立 pass 可合并                                 | MIR cheap local / SSA scalar |
| ScalarCanonicalization                | 保留并作为统一入口                                        | MIR cheap local，SSA scalar   |
| CopyProp                              | MIR 只保留 local cleanup；global copy prop 迁 SSA     | MIR local + SSA global       |
| CseLocal                              | MIR 只保留 block/local cleanup；global CSE/GVN 迁 SSA | MIR local + SSA GVN          |
| DeadTempElim                          | MIR 保留 local cleanup；主 DCE 迁 SSA                 | MIR local + SSA DCE          |
| MIR SCCP                              | 功能迁 SSA；MIR 版删除                                  | SSA                          |
| DeferZeroInit                         | 保留                                               | MIR lowering                 |
| LargeZeroInitLoop                     | 保留，且只跑一次                                         | MIR lowering                 |
| SmallFunctionInlining                           | 保留                                               | MIR IPO                      |
| TailRecursionElimination                     | 保留                                               | MIR IPO                      |
| FunctionDeadCodeElimination                           | 保留                                               | MIR IPO/module cleanup       |
| ConstantReturnInlining                | 保留                                               | MIR IPO                      |
| PureCallCse                           | 暂留 MIR                                           | MIR memory/IPO，后续可 SSA       |
| LoadStoreForwarding                      | 保留                                               | MIR memory                   |
| DeadStoreElimination                         | 保留                                               | MIR memory                   |
| RepeatedLoadMaterialization              | 保留                                               | MIR memory                   |
| StoreBackElimination                  | 保留                                               | MIR memory                   |
| LoopSimplify                          | 保留                                               | MIR loop shape               |
| LoopInvariantCodeMotion                              | 拆分；memory/load LICM 暂留 MIR，scalar LICM 迁 SSA     | MIR memory-loop + SSA scalar |
| AddressStrengthReduction             | 保留                                               | MIR loop/address             |
| ScalarStrengthReduction              | 过渡期保留；最终看 SSA SCEV 成熟度迁 SSA                      | MIR loop，后续 SSA              |

## 验收标准

* MIR stable pipeline 不再包含全局 scalar SCCP；
* MIR stable pipeline 里没有 contest specialization；
* `LargeZeroInitLoop` 在 O1 主路径上只跑一次；
* 所有 stable MIR pass 都有 `PassInfo`、`AnalysisUsage`、精确 `ChangeSet`；
* MIR pass 数量明显减少，且 pipeline 按职责分组而不是按历史目录分组。

---

# OKR 5：实现 loop optimization group，最多两轮 fixed-point

## Objective

把现在分散的 loop pass 改成一个明确的 loop optimization group，减少 pipeline 噪音，同时利用更精确的 analysis invalidation。

你给出的 group 基本合理：

```text
LoopSimplify
GlobalLoadHoisting
LoopInvariantCodeMotion
AddressStrengthReduction
ScalarStrengthReduction
SimplifyCfg
ScalarCanonicalization
CopyProp
CseLocal
DeadTempElim
```

当前 stable pipeline 已用 `LoopOptGroup` 取代分散的 loop pass 段。group 内
复用同一个 `MirPassContext`，通过 `run_one_mir_pass()` 执行 child pass，
因此 child pass 后仍按原逻辑记录 stats、验证 MIR 并做 analysis invalidation；
group 外层返回 `PreservedAnalyses::All`，避免内外重复 invalidation。

## 建议实现

```rust
const MAX_LOOP_OPT_ROUNDS: usize = 2;

pub struct LoopOptGroup {
    profile: OptimizationProfile,
}
```

伪代码：

```rust
for round in 0..MAX_LOOP_OPT_ROUNDS {
    let before_stats = ctx.stats.snapshot();

    run_child(LoopSimplify);
    run_child(LoopInvariantCodeMotion);
    run_child(AddressStrengthReduction);
    run_child(ScalarStrengthReduction);

    run_child(SimplifyCfg);
    run_child(ScalarCanonicalization);
    run_child(CopyProp);
    run_child(CseLocal);
    run_child(DeadTempElim);

    if !ctx.stats.changed_since(before_stats) {
        break;
    }
}
```

更严格的版本是让每个 child pass 返回 `PassResult { changed, change_set }`，group 根据 `changed` 判断 fixed-point，而不是从 counters 推断。

## 关键设计要求

第一，group 内每个 child pass 都必须走同一个 `MirPassContext`。

不要在 group 里创建新的 `MirPassContext`，否则 analysis cache 复用会丢失。

第二，不建议把 `LoopOptGroup` 简单做成一个普通 `MirPass` 然后在内部手动跑 pass，但外层 pass manager 又对 group 做一次 invalidation。这样容易 double invalidation。

更好的做法是把 pipeline item 抽象出来：

```rust
enum PipelineItem {
    Pass(Box<dyn MirPass>),
    FixedPointGroup(FixedPointGroup),
}
```

或者把 `run_one_pass()` 从 `run_mir_pipeline()` 中抽出来，让 group 内也调用同一个 pass 执行逻辑。

第三，code-growth loop transform 不应该在 stable 默认中跑；当前 stable
pipeline 已不包含这类 pass，后续 group 化时也不能放入 fixed-point 轮次。

第四，`LoopSimplify` 要实现 `run_with_context()` 并精确返回 change。它当前在 `run()` 内部反复构造 `Cfg/DominatorTree/LoopInfo`，见 `src/mir/passes/loop_simplify.rs:33-50`。这可以保留，因为它每插一个 preheader 后必须重新分析；但 pass 结果必须告诉 pass manager：只有真正插入 preheader 时才 invalidates CFG。

## 验收标准

* 存在 `MAX_LOOP_OPT_ROUNDS: usize = 2`；
* loop group 每轮有 stats：

```text
loop-opt.rounds
loop-opt.round0.changed
loop-opt.round1.changed
loop-opt.child.loop-simplify.changed
...
```

* stable 默认 profile 不包含 code-growth loop transform；
* group 内 scalar cleanup 不会导致 CFG/Dom/LoopInfo 重建；
* `LoopSimplify`、`LoopInvariantCodeMotion`、`AddressStrengthReduction`、`ScalarStrengthReduction` 都使用或正确维护 analysis invalidation；
* `--verify-each` 下 group 内每个 child pass 后都能验证，不能只在 group 结束后验证。
* 已补 `stable_pipeline_uses_loop_group` 和
  `loop_group_records_round_and_child_stats` 覆盖两轮上限、child stats 和
  child-pass verify 路径。

---

# OKR 6：建立 SSA pass manager，把全局 scalar 优化迁入 SSA

## Objective

让 SSA-based MIR 成为主 optimizer IR，而不是现在 `ssa/passes.rs` 里的一个 monolithic fixed-point 函数。

旧 `optimize_function()` 曾是一个无上限 loop：

```rust
loop {
    changed |= eliminate_trivial_phis(function);
    changed |= sparse_conditional_constant_propagation(function);
    changed |= simplify_statements(function);
    changed |= simplify_cfg(function);
    changed |= global_cse(function);
    changed |= eliminate_dead_code(function);
    if !changed { break; }
}
```

当前已经改为 `MirSsaPass` + `MirSsaPassContext` 驱动的
`ssa-fixed-point` group，`MAX_SSA_OPT_ROUNDS = 4`。group 内 child pass
仍复用同一个 SSA context，并在 `--verify-ssa-each` 下逐 pass 运行 verifier。
SSA analysis manager、SSA loop/range/licm 等更高阶能力仍是后续工作。

## Key Results

KR6.1：新增 `MirSsaPass` trait。

当前已落地在 `src/mir/ssa/pass_manager.rs`。

建议：

```rust
pub trait MirSsaPass {
    fn info(&self) -> SsaPassInfo;

    fn run_with_context(
        &mut self,
        function_or_program: &mut MirSsaProgram,
        ctx: &mut MirSsaPassContext,
    ) -> Result<SsaPassResult, CompileError>;
}
```

KR6.2：新增 SSA analyses：

第一批：

```text
SsaCfg
SsaDominatorTree
SsaLoopInfo
SsaDefUse
SsaValueUsers
```

第二批：

```text
SsaRangeFacts
SsaScev
SsaMemoryEffects / SsaMemorySSA Lite
```

不要第一阶段就做 full MemorySSA。当前 SSA 仍是 scalar SSA + explicit memory；先承认这个模型。

当前仍未引入完整 SSA analysis manager；第一批已抽出 `SsaCfg` 和
`SsaDominatorTree` 到 `src/mir/ssa/analysis.rs`。`SsaCfg` 同时服务 SSA
CFG cleanup 和 verifier predecessor 检查，避免 pass/verifier 各自维护一份
CFG 逻辑。

KR6.3：新增 SSA verifier。

必须检查：

* block terminator targets 合法；
* phi incoming block 必须是 predecessor；
* 每个 predecessor 对每个 phi 有且只有一个 incoming；
* SSA value 只有一个 def；
* 所有 normal use 被 def dominated；
* phi use 按 edge dominance 检查；
* value type 匹配；
* `SsaPlace::Local` 不再存在；
* memory object id 合法；
* call destination type 合法；
* unreachable block 策略明确：允许但必须 CFG 一致，或者由 cleanup 删除。

当前 SSA verifier 已存在，并由 `--verify-ssa-each` 接到每个 SSA child pass 后。

KR6.4：把现有 `ssa/passes.rs` 拆成正式 passes：

```text
SsaTrivialPhiElim
SsaSccp
SsaInstSimplify
SsaSimplifyCfg
SsaGlobalCopyProp
SsaGvn
SsaGlobalCse
SsaDce
SsaRangeSimplify
SsaScalarLicm
```

当前第一批已形成正式 pass 名称和调度：

```text
SsaTrivialPhiElim
SsaSccp
SsaInstSimplify
SsaSimplifyCfg
SsaGlobalCse
SsaDce
```

`SsaGlobalCopyProp`、`SsaGvn`、`SsaRangeSimplify` 和 `SsaScalarLicm` 仍待
后续拆分/迁移；当前不为了补名字创建空 pass。

KR6.5：建立 SSA O1 pipeline。

建议：

```text
SsaSimplifyCfg
SsaTrivialPhiElim
SsaSccp
SsaInstSimplify
SsaGlobalCopyProp
SsaGvn
SsaDce
SsaRangeSimplify
SsaSimplifyCfg
SsaTrivialPhiElim
SsaDce
```

可以用 fixed-point group，但建议有上限，例如：

```rust
const MAX_SSA_OPT_ROUNDS: usize = 4;
```

当前无上限 loop 已删除，SSA O1 通过 `ssa-fixed-point` group 跑最多四轮。

KR6.6：全局 scalar 优化从 MIR stable pipeline 移除。

迁移目标：

| 优化                               | 目标归属                              |
| -------------------------------- | --------------------------------- |
| SCCP                             | SSA                               |
| GVN                              | SSA                               |
| DCE                              | SSA                               |
| global copy propagation          | SSA                               |
| global CSE                       | SSA                               |
| scalar LICM                      | SSA                               |
| range simplification             | SSA                               |
| local algebraic canonicalization | MIR cheap local + SSA scalar，规则共享 |

## 验收标准

* `ssa/passes.rs` 不再是一个大文件式 optimizer；
* `ssa::optimize_ssa()` 改为调用 SSA pass manager；
* SSA pass stats 能像 MIR pass stats 一样打印；
* SSA verifier 支持 `--verify-each`；
* MIR stable pipeline 不再运行旧 MIR SCCP；
* SSA SCCP 与原 MIR SCCP 在测试集中行为等价或更强；
* GVN/CSE 不使用 `format!("{rvalue:?}")` 作为长期 key，而使用 typed expression key；
* SSA DCE 能删除 unused values、trivial phi、dead assignments，但不删除 calls/stores/zero-init 等 side-effecting statements。

当前状态：`optimize_ssa()` 已调用 SSA pass manager；stats 可通过
`--print-pass-stats` 打印；`--verify-ssa-each` 会在每个 SSA child pass 后验证；
SSA local/global CSE 均使用 typed expression key。`ssa/passes.rs` 仍承载
第一批 pass 的实现细节，后续应继续拆出 SSA analyses 和更细 pass 文件。

---

# OKR 7：重构 LIR，让它只依赖 MirSSA

## Objective

LIR 不再承担 MIR/SSA 桥接职责。LIR 只做 de-SSA、vreg/frame-object materialization、late address cleanup。

## 当前状态

`lower_mir_ssa_to_lir()` 现在只接收 `&MirSsaProgram`。`FunctionLowerer`
只持有 `&MirSsaFunction`，frame objects 来自
`MirSsaFunction.memory_objects`，value debug/source 信息来自
`MirSsaValueDecl`。LIR 不再 import `MirFunction`、`MirProgram` 或
`SsaLitePlan`，也不再重新推断 promotion plan。

## Key Results

KR7.1：LIR lowering 入口改为：

```rust
pub fn lower_mir_ssa_to_lir(program: &MirSsaProgram) -> Result<LirProgram, CompileError>
```

KR7.2：LIR frame objects 来自 `MirSsaFunction.memory_objects`，而不是扫描 `MirFunction.locals`。

KR7.3：`MirSsaValueDecl` 直接携带 debug name/source 信息。`value_vreg()`
不再回查 `MirFunction.locals`。

KR7.4：`InitialZero` 在 SSA 层 materialize。

SSA builder 已在 entry block 显式插入 initial zero defs；LIR 只机械 lowering，
不再补语义。

目标：

```text
MirSSA builder 或 MirSSA materialize-initial-values pass
  -> 显式 entry assign zero
LIR
  -> 机械 lowering
```

KR7.5：phi destruction 继续放在 LIR，但拆成独立模块。

当前 `insert_phi_copies()` 逻辑是有价值的，见 `src/lir/lower_ssa.rs:298-369`。保留，但建议移到：

```text
src/lir/phi_elim.rs
```

或者：

```text
src/lir/lower/phi_elim.rs
```

KR7.6：LIR cleanup 瘦身。

当前 LIR cleanup 已瘦身为：

```text
address hoist
block-local copy cleanup
load-use schedule
dead vreg assignment removal
```

`block_cleanup` 只做 vreg copy propagation；non-trivial local CSE 和
semantic rvalue simplification 已删除，避免 LIR 继续充当 SSA scalar optimizer
的兜底。

## 验收标准

* LIR 模块不再 import `MirFunction`、`MirProgram`、`SsaLitePlan`；
* `FunctionLowerer` 只持有 `&MirSsaFunction`；
* phi lowering 测试覆盖 parallel copy cycle；
* InitialZero 不再由 LIR 插入；
* LIR cleanup 不再是 SSA 优化缺失的兜底；
* 所有 LIR frame objects 都能追溯到 `MemoryObjectDecl`。

---

# OKR 8：清理 idiom/contest 特化，保留通用合法优化

## Objective

删除“看起来像测例特判”的 pass，把真正通用的 algebraic/cfg/loop idiom 以标准命名和 legality condition 保留下来。

## 安全优化归类

这些可以保留，但必须在正确模块中以 legality 条件出现：

```text
x % 2^k == 0  -> (x & (2^k - 1)) == 0
非负 x % 2^k -> x & (2^k - 1)
非负 x / 2^k -> x >> k
x * 2^k       -> x << k
bool CFG      -> bool expression
branch assign 0/1 -> direct bool value
```

当前目标位置：

```text
scalar_canonicalization/bitwise.rs
bool_canonical.rs
bool_branch.rs
zero_init_loop.rs
```

注意 signed semantics：

* `x % 2^k -> x & (2^k - 1)` 只对 `x >= 0` 安全；
* `x / 2^k -> x >> k` 只对 `x >= 0` 安全；
* `x % 2^k == 0 -> (x & (2^k - 1)) == 0` 在二补码模型下对负数也通常成立，但仍应在 legality 注释里明确依赖；
* 右移负数当前后端用 `Sraw/Sraiw`，也就是算术右移，见 `src/codegen/riscv/machine/lower.rs:748-749`、`src/codegen/riscv/machine/lower.rs:850-858`；
* 当前后端已经有 signed div/rem pow2 的 lowering，并带 bias 处理，见 `src/codegen/riscv/machine/lower.rs:1030-1065`。所以 optimizer 层不要把 signed div/rem 粗暴改成 shift/and，除非 range proof 完整。

## 当前状态

函数名、测例形态和 contest 模板驱动的 specialization 已删除；当前 stable
pipeline 只保留通用 canonicalization、strength reduction、CFG simplification、
memory cleanup 和 loop transform。

## 验收标准

* stable pipeline 里没有 `IdiomSpecialize` role/tag；
* 函数名驱动的 specialization 删除；
* safe bit/remainder/bool 规则全部有 signed/negative tests；
* bit-loop rewrite 不依赖函数名、文件名、测例名或注释；
* stable pass 不依赖函数名、文件名、测例名或注释触发优化；
* 所有保留下来的 idiom 都以 `canonicalization`、`strength_reduction`、`loop_idiom_recognize` 这类标准名字存在。

---

# OKR 9：为前沿试验性优化建立隔离区

## Objective

保留未来做 eqsat、schedule search、SCoP、polyhedral、memory SSA、range/SCEV 高级优化的空间，但不能污染 stable pipeline。

## Key Results

KR9.1：建立 profile 分层：

```text
Stable       默认 -O，只含通用安全优化
Aggressive   可选，-O1 允许 bounded code growth 和更激进 loop opts
Research     可选，只用于实验，不保证性能收益
```

KR9.2：research/contest pass 不进入 stable pipeline。当前选择是直接删除
未证明收益的 research/contest pass；未来如果恢复，必须通过显式 profile
进入，默认不可达。

KR9.4：为未来 SSA MemorySSA、SSA SCEV、SSA loop optimizer 留接口，但本次不强行迁移所有 memory/loop/SCoP pass。

## 验收标准

* stable build 不编译或不链接 contest-only code 也可以通过；
* research/contest profile 需要显式 CLI 开启；
* research pass 不参与默认 performance benchmark；
* experimental pass 的失败不会影响 stable pipeline。

---

# 重构范围

## 本次必须纳入范围

1. MIR/SSA 模块重组。
2. `MirSSA` 自足化。
3. LIR lowering 去除对原始 MIR 的依赖。
4. pass manager 改造。
5. stable pass 全部实现 `run_with_context()`。
6. analysis invalidation matrix 重写。
7. loop optimization group fixed-point。
8. stable/aggressive/research/contest-lab profile。
9. 删除或隔离 contest idiom。
10. SSA pass manager、SSA verifier、SSA optimizer pipeline。
11. MIR/SSA/LIR dump 与 verifier 的 CLI 支持。
12. pass inventory 和 pass ownership 文档。

## 本次不建议纳入范围

1. full MemorySSA。
2. 把所有 memory optimization 迁到 SSA。
3. 把 SCoP/polyhedral/schedule search 迁到 SSA。
4. 重写 RISC-V backend。
5. 重写 register allocator / spill。
6. 激进 loop unroll 默认启用。
7. 全面替换所有 loop pass 为 SSA loop pass。

这些可以作为后续 research track，但不应阻塞本次架构重构。

---

# 建议里程碑

## M1：pass manager 与 analysis invalidation 修正

交付内容：

* `MirPass::run_with_context` 必需化；
* stable pass 全部返回精确 `ChangeSet`；
* 新 invalidation matrix；
* analysis build/hit/miss stats；
* `SimplifyCfg/ConstFold/CseLocal/LoopSimplify` 修复；
* stable pipeline 不再因 local cleanup 重建 CFG/Dom/LoopInfo。

验收：

* 没有 stable pass 走默认 `PreservedAnalyses::None`；
* scalar-only cleanup 后 CFG/Dom/LoopInfo epoch 不变；
* CFG pass 无变化时 preserve all；
* `--print-pass-stats` 能看到 analysis stats。

## M2：pipeline profile 与 idiom 清理

交付内容：

* stable pipeline 只保留 `PassProfile::Stable`；
* research/contest pass 默认不可达；当前未证明收益的 pass 直接删除；
* 函数名/测例形态驱动的 specialization 移除；
* bit/rem/bool 通用规则迁入 scalar/cfg canonicalization；
* 旧 idiom pass 目录拆除。

验收：

* stable pipeline 无 contest pass；
* 函数名特判字符串不在 stable optimizer 中出现；
* signed div/rem/shift 测试通过；
* 窄 bit-loop 模板 specialization 拆除。

## M3：loop optimization group

交付内容：

* `LoopOptGroup`；
* `MAX_LOOP_OPT_ROUNDS = 2`；
* group 内 pass 使用同一个 context；
* code-growth pass profile gated；
* group 内 verify-each。

验收：

* 最多两轮；
* no-change 时提前退出；
* unroll 不会重复膨胀；
* group stats 可读；
* analysis cache 不被 cleanup pass 全量清空。

## M4：MirSSA 自足化

交付内容：

* `src/ssa` 移入 `src/mir/ssa`；
* `MirSsaProgram` 命名；
* `MemoryObjectDecl` / `LocalStorage`；
* `SsaLitePlan` 移入 SSA construction；
* `SsaPlace::Local` 消失；
* `InitialZero` 在 SSA 层 materialize；
* SSA verifier 初版。

验收：

* SSA dump 中 storage 信息完整；
* SSA verifier 通过；
* LIR 不需要原始 MIR 也能获得 frame object 信息；
* promotion plan 只计算一次。

## M5：LIR decoupling

交付内容：

* `lower_mir_ssa_to_lir(&MirSsaProgram)`；
* LIR 不 import `SsaLitePlan`；
* LIR 不持有 `MirFunction`；
* phi elimination 模块化；
* LIR cleanup 瘦身。

验收：

* `rg "SsaLitePlan|MirFunction|MirProgram" src/lir` 不命中 lowering 依赖；
* phi copy cycle 测试通过；
* InitialZero 不在 LIR 补语义；
* LIR cleanup 不再做非必要高层 scalar CSE。

## M6：SSA optimizer 正式化

交付内容：

* [x] SSA pass manager；
* [ ] SSA analyses；
* [x] SSA pass stats；
* [x] SSA fixed-point group；
* SCCP/GVN/DCE/global copy prop/global CSE/range simplify/scalar LICM；
* 旧 MIR SCCP 从 stable 移除。

验收：

* [x] `ssa/passes.rs` 不再是无上限 monolithic optimizer；
* [x] `--verify-each` 能在 SSA 每个 pass 后运行；
* MIR stable 不再承担 global scalar optimization；
* SSA optimizer 对现有测试至少达到当前 O1 的效果；
* [x] 无 无限 fixed-point loop。

---

# 最终验收清单

代码结构：

* [x] `src/ssa` 顶层模块删除或仅作为临时兼容层；
* [x] `MirSSA` 位于 `src/mir/ssa`；
* [x] `Lowered MIR` 和 `MirSSA` dump 名称明确；
* [x] LIR lowering 只接收 `MirSsaProgram`；
* [x] `SsaLitePlan` 从 `mir::analysis` 移到 `mir::ssa`；
* [x] `SsaPlace::Local` 删除；
* [x] `InitialZero` 不由 LIR materialize。

pass 体系：

* [x] stable pass 全部实现 `run_with_context()`；
* [x] `MirPass` 不再默认返回 `PreservedAnalyses::None`；
* [x] pass metadata 只保留 canonical name / disable env，不决定 invalidation；
* [x] `AnalysisUsage` 描述读取；
* [x] `ChangeSet` 描述实际修改；
* [x] analysis manager 统一计算失效；
* [x] pass stats 和 analysis stats 都可见。

pipeline：

* [x] research/contest profile entrypoint 删除，当前 `-O1` 只走 stable pipeline；
* [x] stable 无 Contest/Experimental pass；
* [x] MIR pipeline 只做 lowering/cfg/memory/loop-shape/cheap local/IPO；
* [x] SSA pipeline 做主 scalar optimization；
* [x] LIR pipeline 只做 de-SSA 后 cleanup；
* [x] `LargeZeroInitLoop` 不重复跑；
* [x] loop group 最多两轮。

idiom/合规：

* [x] 函数名驱动的 specialization 拆除；
* [x] 函数名特判字符串拆除；
* [x] 窄 bit-loop 模板 specialization 拆除；
* [x] safe rem/div/bool/bit rules 进入 canonicalization；
* [x] signed negative cases 有测试；
* [x] 不根据函数名、文件名、全局名、测试规模、注释做优化。

正确性：

* [x] O0/O1 行为一致；
* [x] MIR verifier 全通过；
* [x] SSA verifier 全通过；
* [x] LIR verifier 全通过；
* [x] random/differential tests 通过；
* [x] signed div/rem/shift edge cases 通过；
* [x] array/pointer/memory alias tests 通过；
* [x] loop transform tests 通过。

对应验证证据：

* `scripts/docker-runner.sh functional Test_Cases/functional temp_result/o0-functional`：O0 functional 100/100 通过；
* `STARLIGHT_OPT=-O1 scripts/docker-runner.sh functional Test_Cases/functional temp_result/o1-functional`：O1 functional 100/100 通过；
* `generated_o0_o1_programs_match_runtime_behavior` 用固定 seed 生成 loop/array/call/arithmetic 程序，分别走 O0/O1 assembly、RISC-V link/run，比较 stdout 和 exit status；
* array/pointer/memory alias 覆盖 `SsaLitePlan` 地址逃逸、MemorySSA precise/unknown/join、global/array load-store forwarding、dead-store elimination、store-back elimination、repeated-load materialization 的 may-alias/noalias 边界；
* loop transform 已覆盖 `LoopInfo`、SCEV addrec、LoopSimplify preheader、
  address/scalar strength reduction legality、LICM live-out 和 memory-write guard；
  loop group 两轮上限、round stats 和 child stats 已由 `tests/mir.rs` 覆盖。

性能和可维护性：

* [x] analysis recomputation 明显下降；
* [x] stable pass 数量减少；
* [x] `scc src` 的 Code 列回到 3-3.5w 区间；当前为 Lines 35,542 / Code 33,000；
* [x] MIR/SSA/LIR 职责文档化；
* [x] 每个 pass 有 owner stage、profile、analysis usage、change set；
* [x] research/contest pass 不影响 stable 编译时间；
* [x] 新优化默认必须通过 verifier 和 legality tests。

对应验证证据：

* `builds_lir_for_all_functional_cases` 在优化路径上启用 MIR/SSA/LIR verifier；
* `verify_each_debug_builds_full_pipeline` 覆盖公开 debug 开关；
* `docs/maintainer-guide.md` 明确 stable `o1_pipeline()` 新增优化必须补 rewrite/拒绝条件 legality tests。

对应验证证据：

* `scalar_only_passes_reuse_structural_analysis_cache` 锁住连续 pass 复用 CFG/Dom/LoopInfo：scalar-only rewrite 后结构分析 build 仍各只有一次，后续请求走 cache hit；
* `analysis_manager_records_builds_and_cache_hits` 锁住 analysis stats 的 build/cache-hit 计数，可用 `--print-pass-stats` 观察真实 pipeline。

---

# 几个强制性决策

第一，**函数名或测例形态驱动的 specialization 不进入 stable**。这类规则不投入修补，直接删除。

第二，**MIR 里的旧 SCCP 最终删除**。SCCP 是 SSA pass，不再作为长期 MIR pass。

第三，**code-growth loop transform 不进入 stable loop fixed-point group**。

第四，**LIR 不能再读原始 MIR**。这是本次重构是否成功的硬指标；
当前 `src/lir` 已不再依赖 `MirProgram`、`MirFunction` 或 `SsaLitePlan`。

第五，**不要第一阶段迁 memory/SCoP 到 SSA**。先把 scalar SSA optimizer 做干净。MemorySSA、SCoP、schedule search 是后续研究轨道，不应阻塞主线重构。

第六，**稳定 pipeline 中不允许“看起来像 contest specialization”的命名和组织**。能保留的规则改名为 canonicalization / strength reduction / cfg simplification；不能证明通用性的删除。
