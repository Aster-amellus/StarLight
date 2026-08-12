# 14. Pass 源码与测试反查索引

本章只做反查索引：从生产流水线中的稳定名称，定位到实现入口、主要分析、图或状态改写、主讲章节和代表测试。需要证明识别条件、数学模型和收益时，先看“主讲章节”；需要回答“代码在哪里”时，看本章。

本章以当前源码为准。MIR O1 顶层顺序来自 `src/mir/passes/pipeline.rs:9`，嵌套流水线来自 `src/mir/passes/loop_group.rs:54` 和 `src/mir/passes/loop_group.rs:159`。

## 14.1 MIR O1 顶层 39 个位置

顶层位置是 `o1_pipeline()` 返回的顺序。同一个稳定 pass 名可能出现多次，这是有意的：有些优化会暴露新的常量、控制流、内联机会或内存冗余，后续位置重新运行同一个 pass。

| 位置 | 稳定 pass 名 | 分类 | 创建位置 | 主讲章节 |
| --- | --- | --- | --- | --- |
| 1 | `simplify-cfg` | 通用控制流 | `src/mir/passes/pipeline.rs:34` | `04-common-scalar-cfg-and-canonicalization.md` |
| 2 | `defer-zero-initialization` | 通用内存初始化 | `src/mir/passes/pipeline.rs:35` | `04-common-scalar-cfg-and-canonicalization.md` |
| 3 | `large-zero-init-lowering` | 必需 lowering | `src/mir/passes/pipeline.rs:36` | `04-common-scalar-cfg-and-canonicalization.md` |
| 4 | `constant-folding` | 通用标量 | `src/mir/passes/pipeline.rs:37` | `04-common-scalar-cfg-and-canonicalization.md` |
| 5 | `loop-simplify` | 通用循环规范化 | `src/mir/passes/pipeline.rs:38` | `04-common-scalar-cfg-and-canonicalization.md` |
| 6 | `loop-overwrite-elimination` | 特殊循环形状 | `src/mir/passes/pipeline.rs:39` | `04-common-scalar-cfg-and-canonicalization.md` |
| 7 | `pure-call-cse` | 通用过程间 | `src/mir/passes/pipeline.rs:47` | `05-memory-and-interprocedural-optimizations.md` |
| 8 | `bounded-power-ladder-reduction` | 特殊过程间 | `src/mir/passes/pipeline.rs:51` | `07-specialized-shape-optimizations.md` |
| 9 | `small-function-inlining` | 通用过程间 | `src/mir/passes/pipeline.rs:52` | `05-memory-and-interprocedural-optimizations.md` |
| 10 | `tail-recursion-elimination` | 通用递归转换 | `src/mir/passes/pipeline.rs:53` | `05-memory-and-interprocedural-optimizations.md` |
| 11 | `structural-recursion-elimination` | 特殊递归形状 | `src/mir/passes/pipeline.rs:54` | `07-specialized-shape-optimizations.md` |
| 12 | `self-recursive-inlining` | 特殊过程间 | `src/mir/passes/pipeline.rs:55` | `05-memory-and-interprocedural-optimizations.md` |
| 13 | `small-function-inlining` | 通用过程间 | `src/mir/passes/pipeline.rs:56` | `05-memory-and-interprocedural-optimizations.md` |
| 14 | `pure-call-cse` | 通用过程间 | `src/mir/passes/pipeline.rs:57` | `05-memory-and-interprocedural-optimizations.md` |
| 15 | `function-dead-code-elimination` | 通用过程间 | `src/mir/passes/pipeline.rs:58` | `05-memory-and-interprocedural-optimizations.md` |
| 16 | `global-initializer-store-elimination` | 通用内存 | `src/mir/passes/pipeline.rs:17` | `05-memory-and-interprocedural-optimizations.md` |
| 17 | `scalar-cleanup` | 嵌套标量清理 | `src/mir/passes/pipeline.rs:19` | `04-common-scalar-cfg-and-canonicalization.md` |
| 18 | `loop-repeat-overwrite-elimination` | 特殊循环形状 | `src/mir/passes/pipeline.rs:25` | `07-specialized-shape-optimizations.md` |
| 19 | `load-store-forwarding` | 通用内存 | `src/mir/passes/pipeline.rs:64` | `05-memory-and-interprocedural-optimizations.md` |
| 20 | `store-address-reuse` | 通用内存 | `src/mir/passes/pipeline.rs:65` | `05-memory-and-interprocedural-optimizations.md` |
| 21 | `dead-store-elimination` | 通用内存 | `src/mir/passes/pipeline.rs:66` | `05-memory-and-interprocedural-optimizations.md` |
| 22 | `loop-optimizer` | 嵌套循环优化 | `src/mir/passes/pipeline.rs:75` | `06-advanced-loop-optimizations.md` |
| 23 | `loop-bitwise-digit-reduction` | 特殊循环形状 | `src/mir/passes/pipeline.rs:79` | `07-specialized-shape-optimizations.md` |
| 24 | `simplify-cfg` | 通用控制流 | `src/mir/passes/pipeline.rs:84` | `04-common-scalar-cfg-and-canonicalization.md` |
| 25 | `small-function-inlining` | 通用过程间 | `src/mir/passes/pipeline.rs:85` | `05-memory-and-interprocedural-optimizations.md` |
| 26 | `loop-simplify` | 通用循环规范化 | `src/mir/passes/pipeline.rs:89` | `04-common-scalar-cfg-and-canonicalization.md` |
| 27 | `recursive-guard-partial-inlining` | 特殊过程间 | `src/mir/passes/pipeline.rs:91` | `07-specialized-shape-optimizations.md` |
| 28 | `loop-domain-partition` | 高级循环 | `src/mir/passes/pipeline.rs:94` | `06-advanced-loop-optimizations.md` |
| 29 | `simplify-cfg` | 通用控制流 | `src/mir/passes/pipeline.rs:100` | `04-common-scalar-cfg-and-canonicalization.md` |
| 30 | `small-function-inlining` | 通用过程间 | `src/mir/passes/pipeline.rs:105` | `05-memory-and-interprocedural-optimizations.md` |
| 31 | `function-dead-code-elimination` | 通用过程间 | `src/mir/passes/pipeline.rs:106` | `05-memory-and-interprocedural-optimizations.md` |
| 32 | `scalar-cleanup` | 嵌套标量清理 | `src/mir/passes/pipeline.rs:109` | `04-common-scalar-cfg-and-canonicalization.md` |
| 33 | `region-scalar-promotion` | 高级内存 | `src/mir/passes/pipeline.rs:112` | `05-memory-and-interprocedural-optimizations.md` |
| 34 | `load-store-forwarding` | 通用内存 | `src/mir/passes/pipeline.rs:116` | `05-memory-and-interprocedural-optimizations.md` |
| 35 | `dominated-load-cse` | 通用内存 | `src/mir/passes/pipeline.rs:119` | `05-memory-and-interprocedural-optimizations.md` |
| 36 | `scalar-cleanup` | 嵌套标量清理 | `src/mir/passes/pipeline.rs:120` | `04-common-scalar-cfg-and-canonicalization.md` |
| 37 | `loop-simplify` | 通用循环规范化 | `src/mir/passes/pipeline.rs:124` | `04-common-scalar-cfg-and-canonicalization.md` |
| 38 | `loop-domain-partition` | 高级循环 | `src/mir/passes/pipeline.rs:127` | `06-advanced-loop-optimizations.md` |
| 39 | `loop-simplify` | 通用循环规范化 | `src/mir/passes/pipeline.rs:130` | `04-common-scalar-cfg-and-canonicalization.md` |

顺序回归测试集中在 `tests/mir_passes.rs:81`、`tests/mir_passes.rs:111`、`tests/mir_passes.rs:131`、`tests/mir_passes.rs:159`、`tests/mir.rs:471`、`tests/mir.rs:483`、`tests/mir.rs:504`、`tests/mir.rs:528` 和 `tests/mir.rs:548`。

## 14.2 `scalar-cleanup` 的内嵌生产 pass

`scalar-cleanup` 是 `ScalarCleanupPipeline`，入口在 `src/mir/passes/loop_group.rs:159`。它不是一个单独算法，而是一个有界固定点组。

| 内嵌阶段 | 稳定 pass 名 | 实现入口 | 主要分析 | 改写摘要 | 代表测试 |
| --- | --- | --- | --- | --- | --- |
| 每轮 1，最多 8 轮 | `simplify-cfg` | `src/mir/passes/cfg.rs:12` | 局部 CFG、前驱后继 | 折叠常量分支、线程化空跳转链、删除不可达块、合并单前驱单后继块 | `tests/mir_passes.rs:182` |
| 每轮 2，最多 8 轮 | `constant-folding` | `src/mir/passes/const_fold.rs:14` | 块内常量环境 | 把确定的纯标量表达式替换成常量，保留除零等运行时语义 | `tests/mir_passes.rs:1713` |
| 每轮 3，最多 8 轮 | `scalar-canonicalization` | `src/mir/passes/scalar_canonicalization.rs:94` | 范围事实、块内表达式规则 | 在 i32 位宽语义下重写算术、位运算、布尔和线性等价式 | `tests/mir_passes.rs:6721` |
| 每轮 4，最多 8 轮 | `copy-propagation` | `src/mir/passes/copy_prop.rs:16` | 块内复制表、短链追踪 | 用已有值替换复制源，折叠 `&*p`，遇到写入和地址逃逸时杀死事实 | `tests/mir_passes.rs:6990` |
| 每轮 5，最多 8 轮 | `dead-temp-elimination` | `src/mir/passes/dead_temp.rs:13` | 全函数 use count | 删除无副作用、结果未使用的临时赋值 | `tests/mir_passes.rs:11426` |
| 固定点后 1 次 | `local-cse` | `src/mir/passes/cse_local.rs:31` | 块内表达式表、唯一前驱传播 | 复用相同纯表达式结果，不缓存加载 | `tests/mir_passes.rs:7195` |
| `local-cse` 改变后 | `copy-propagation` | `src/mir/passes/loop_group.rs:197` | 同上 | 清理 CSE 引入的复用复制 | `tests/mir_passes.rs:7044` |
| `local-cse` 改变后 | `dead-temp-elimination` | `src/mir/passes/loop_group.rs:198` | 同上 | 删除复制传播后变死的临时赋值 | `tests/mir_passes.rs:11490` |

源码中的轮次控制在 `src/mir/passes/loop_group.rs:175` 到 `src/mir/passes/loop_group.rs:200`。`local-cse` 放在固定点外，是为了避免 CSE 引入复制、复制传播删除复制、再触发轮次震荡。

## 14.3 `loop-optimizer` 的内嵌生产 pass

`loop-optimizer` 是 `LoopOptimizerPipeline`，入口在 `src/mir/passes/loop_group.rs:54`。它把循环规范化、内存优化、状态闭式化、域划分、结构化循环改写、地址强度削弱和末尾清理放在一个命名边界内。

| 内嵌阶段 | 稳定 pass 名 | 条件 | 实现入口 | 主要分析 | 改写摘要 | 代表测试 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `loop-simplify` | 总是运行 | `src/mir/passes/loop_simplify.rs:50` | CFG、支配树、自然循环 | 插入 preheader、latch 和 dedicated exit，恢复循环结构约定 | `tests/mir_passes.rs:342` |
| 2 | `global-load-hoisting` | 总是运行 | `src/mir/passes/loop_global.rs:26` | CFG、循环、别名、内存效应 | 把只读标量全局加载外提到 preheader，用临时值替换循环内读 | `tests/mir_passes.rs:1164` |
| 3 | `licm` | 总是运行 | `src/mir/passes/licm.rs:35` | CFG、支配树、循环、别名、内存效应 | 把循环不变量且安全的表达式或只读 load 移到 preheader | `tests/mir_passes.rs:11627` |
| 4 | `loop-state-recurrence` | linear mode | `src/mir/passes/loop/state_recurrence.rs:78` | CFG、循环、标量演化、循环转移 | 用矩阵幂闭式替换 2 到 4 个 i32 标量状态循环 | `tests/mir_state_recurrence.rs:161` |
| 4 后 | `scalar-cleanup`、`loop-simplify` | linear mode 改写后 | `src/mir/passes/loop_group.rs:73` | 见 14.2、循环结构 | 清掉闭式化后的死块和临时，再恢复循环形状 | `tests/mir_state_recurrence.rs:310` |
| 5 | `loop-state-recurrence` | memory mode | `src/mir/passes/loop/state_recurrence.rs:64` | CFG、循环、标量演化、内存效应 | 识别单一全局状态转移，剥一轮后用闭式更新内存状态 | `tests/mir_state_recurrence.rs:56` |
| 5 后 | `scalar-cleanup`、`loop-simplify` | memory mode 改写后 | `src/mir/passes/loop_group.rs:80` | 见 14.2、循环结构 | 修复闭式替换后的边界 | `tests/mir_state_recurrence.rs:310` |
| 6 | `loop-tail-exit` | 总是运行 | `src/mir/passes/loop_tail_exit.rs:27` | CFG、循环、标量演化 | 把单调尾部空迭代重定向到出口 | `tests/mir_passes.rs:850` |
| 6 后 | `scalar-cleanup` | `loop-tail-exit` 改写后 | `src/mir/passes/loop_group.rs:89` | 见 14.2 | 删除尾部重定向留下的死比较和旁路块 | `tests/mir_passes.rs:13611` |
| 7 | `loop-domain-partition` | early mode | `src/mir/passes/loop/domain_partition.rs:96` | CFG、支配树、循环、别名、范围、标量演化、MemorySSA-lite | 收紧尾界、剥第一阶段、物化小对象值，但不做相位克隆 | `tests/mir_value_specialization.rs:625` |
| 7 后 | `scalar-cleanup`、`loop-simplify` | early mode 改写后 | `src/mir/passes/loop_group.rs:98` | 见 14.2、循环结构 | 重建标量和循环边界 | `tests/mir_value_specialization.rs:1230` |
| 8 | `loop-stencil-interior-versioning` | 总是运行 | `src/mir/passes/loop/stencil_interior_versioning.rs:42` | CFG、循环、范围、仿射访问、依赖证明 | 克隆带完整边界检查的模板循环，生成无边界快路径和边界慢路径 | `tests/mir_stencil_interior.rs:22` |
| 8 后 | `load-store-forwarding`、`dead-store-elimination` | stencil 改写后 | `src/mir/passes/loop_group.rs:107` | MemorySSA-lite、别名、局部内存扫描 | 清理版本化暴露的精确 store-load 和覆盖 store | `tests/mir_stencil_interior.rs:212` |
| 9 | `loop-branch-reduction-jam` | 总是运行 | `src/mir/passes/loop/branch_reduction_jam.rs:43` | CFG、循环、仿射访问、依赖证明 | 把条件分支控制的多个 lane 合成分组执行和尾部路径 | `tests/mir_branch_reduction_jam.rs:602` |
| 10 | `loop-unroll-and-jam` | 总是运行 | `src/mir/passes/loop/unroll_and_jam.rs:55` | CFG、循环、标量演化、仿射访问、依赖证明、压力预算 | 对独立 lane 做展开并融合，保留 scalar tail | `tests/mir_unroll_and_jam.rs:1212` |
| 11 | `loop-branchless-reduction` | 总是运行 | `src/mir/passes/loop/branchless_reduction.rs:32` | CFG、循环、范围、压力预算 | 把安全的条件累加改成掩码选择和无分支累加 | `tests/mir_branchless_reduction.rs:27` |
| 11 后 | `loop-reduce` | `loop-branch-reduction-jam` 改写后 | `src/mir/passes/loop_group.rs:124` | 标量演化、仿射地址、别名、循环形状 | 先降低 branch-jam lane 的常量仿射地址 | `tests/mir_unroll_and_jam.rs:1465` |
| 11 后 | `scalar-cleanup`、`loop-simplify`、`licm` | 任一结构化循环改写后 | `src/mir/passes/loop_group.rs:129` | 标量、循环、内存安全 | 清理克隆和常量，再尝试新的不变量外提 | `tests/mir_branchless_reduction.rs:390` |
| 12 | `loop-reduce` | 总是运行 | `src/mir/passes/loop/address_strength_reduction.rs:42` | CFG、循环、标量演化、仿射地址、压力预算 | 把重复 `base + stride * iv + offset` 改成 preheader cursor 和 latch 递增 | `tests/mir_passes.rs:1752` |
| 13 | `simple-loop-unroll` | 最多两轮 | `src/mir/passes/loop/simple_unroll.rs:55` | CFG、循环、精确小 trip count、别名、范围、MemorySSA-lite | 完全展开精确小循环或消除单次循环，恢复 live-out | `tests/mir_passes.rs:5591` |
| 13 后 | `scalar-cleanup`、第一轮后 `loop-simplify` | 每轮展开后 | `src/mir/passes/loop_group.rs:136` | 标量、循环 | 清掉展开残留并在第一轮后恢复循环结构 | `tests/mir_passes.rs:5683` |
| 14 | `loop-carried-store-forwarding` | 总是运行 | `src/mir/passes/loop/carried_store_forwarding.rs:29` | CFG、循环、仿射访问、别名、压力预算 | 把下一轮读前一轮 store 的值变成循环携带临时 | `tests/mir_passes.rs:5283` |
| 15 | `loop-pure-call-cse` | 总是运行 | `src/mir/passes/loop/pure_call_cse.rs:35` | CFG、支配树、自然循环、函数效应 | 克隆首轮或零次路径，稳态循环复用纯调用结果 | `tests/mir_passes.rs:7705` |
| 15 后 | `scalar-cleanup` | 地址降低、展开、携带转发或循环纯调用 CSE 改写后 | `src/mir/passes/loop_group.rs:152` | 见 14.2 | 清理最终暴露的复制、死临时和局部公共表达式 | `tests/mir_passes.rs:7802` |

## 14.4 生产 MIR 变换索引

下表按“实际变换”列一次；顶层和嵌套流水线中重复运行的位置在“流水线位置”里汇总。

| 分类 | 稳定 pass 名 | 流水线位置 | 实现与入口 | 主要 analysis | 图或状态改写摘要 | 主讲章节 | 代表测试 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 通用控制流 | `simplify-cfg` | 顶层 1、24、29；`scalar-cleanup` 每轮 | `src/mir/passes/cfg.rs:12` | CFG 局部扫描 | 重写 terminator、删除不可达块、合并线性块、重映射边 | `04-common-scalar-cfg-and-canonicalization.md` | `tests/mir_passes.rs:182` |
| 通用内存初始化 | `defer-zero-initialization` | 顶层 2 | `src/mir/passes/memory/defer_zero_initialization.rs:14` | 入口块局部控制流 | 把早退 guard 之前的 `ZeroInit` 延后到必经路径 | `04-common-scalar-cfg-and-canonicalization.md` | `tests/mir_passes.rs:11525` |
| 必需 lowering | `large-zero-init-lowering` | 顶层 3，O0 的 pre-SSA lowering 也会运行 | `src/mir/passes/memory/large_zero_init_lowering.rs:16` | 局部对象大小 | 把大 `ZeroInit` 降成 counted store loop | `04-common-scalar-cfg-and-canonicalization.md` | `tests/mir_passes.rs:11571` |
| 通用标量 | `constant-folding` | 顶层 4；`scalar-cleanup` 每轮 | `src/mir/passes/const_fold.rs:14` | 块内常量环境 | 用常量替换确定的纯 rvalue，保留运行时错误行为 | `04-common-scalar-cfg-and-canonicalization.md` | `tests/mir_passes.rs:1713` |
| 通用循环规范化 | `loop-simplify` | 顶层 5、26、37、39；`loop-optimizer` 多处 | `src/mir/passes/loop_simplify.rs:50` | CFG、支配树、LoopInfo | 增加 preheader、latch、dedicated exit，必要时合并等价 IV commit | `04-common-scalar-cfg-and-canonicalization.md` | `tests/mir_passes.rs:561` |
| 特殊循环形状 | `loop-overwrite-elimination` | 顶层 6 | `src/mir/passes/loop_overwrite.rs:33` | FunctionEffectAnalysis、自然循环 | 将只观察最后结果的完整覆盖循环缩成最后一轮 | `04-common-scalar-cfg-and-canonicalization.md` | `tests/mir_passes.rs:8199` |
| 通用过程间 | `pure-call-cse` | 顶层 7、14 | `src/mir/passes/ipo/pure_call_cse.rs:97` | FunctionEffectAnalysis、值编号、唯一前驱 | 用缓存值复用相同纯调用结果，穿过唯一 goto 链 | `05-memory-and-interprocedural-optimizations.md` | `tests/mir_passes.rs:7539` |
| 特殊过程间 | `bounded-power-ladder-reduction` | 顶层 8 | `src/mir/passes/ipo/bounded_power_ladder.rs:33` | 全函数 CFG 形状、常量 case 覆盖 | 把完整 `1..=K` 的 power ladder 改成快速幂或默认路径 | `07-specialized-shape-optimizations.md` | `tests/mir_bounded_power_ladder.rs:436` |
| 通用过程间 | `small-function-inlining` | 顶层 9、13、25、30 | `src/mir/passes/ipo/inlining.rs:76` | 调用图、函数大小、frame 预算 | alpha-renaming callee 的局部、块和边，将 call site 替换为 callee CFG | `05-memory-and-interprocedural-optimizations.md` | `tests/mir_passes.rs:8551` |
| 通用递归转换 | `tail-recursion-elimination` | 顶层 10 | `src/mir/passes/ipo/tail_recursion.rs:15` | 直接 self call 形状 | 把尾递归 call 改成参数局部的并行更新和回跳 | `05-memory-and-interprocedural-optimizations.md` | `tests/mir_passes.rs:9975` |
| 特殊递归形状 | `structural-recursion-elimination` | 顶层 11 | `src/mir/passes/ipo/structural_recursion.rs:76` | CFG、支配树、函数效应、递归区域摘要 | 将单个非尾 self call 且秩下降的递归改成显式迭代状态 | `07-specialized-shape-optimizations.md` | `tests/mir_passes.rs:9717` |
| 特殊过程间 | `self-recursive-inlining` | 顶层 12 | `src/mir/passes/ipo/inlining.rs:185` | 递归 call site 和克隆预算 | 对小型直接自递归做有界展开，不形成无限克隆 | `05-memory-and-interprocedural-optimizations.md` | `tests/mir_passes.rs:9656` |
| 通用过程间 | `function-dead-code-elimination` | 顶层 15、31 | `src/mir/passes/ipo/function_dce.rs:13` | 从 `main` 出发的调用可达性 | 删除不可达函数和相关符号边界 | `05-memory-and-interprocedural-optimizations.md` | `tests/mir_passes.rs:10182` |
| 通用内存 | `global-initializer-store-elimination` | 顶层 16 | `src/mir/passes/memory/global_initializer_store_elimination.rs:61` | 全局初始化、别名/逃逸保守扫描 | 删除对零初始化全局的冗余零写；读、逃逸、未知写或非零写拒绝 | `05-memory-and-interprocedural-optimizations.md` | `tests/mir_passes.rs:10616` |
| 特殊循环形状 | `loop-repeat-overwrite-elimination` | 顶层 18 | `src/mir/passes/loop/repeat_overwrite.rs:102` | CFG、循环、别名、完整覆盖证明 | 跳过重复完整覆盖区域，只保留最后一次可观察覆盖 | `07-specialized-shape-optimizations.md` | `tests/mir_repeat_overwrite.rs:60` |
| 通用内存 | `load-store-forwarding` | 顶层 19、34；stencil 后条件运行 | `src/mir/passes/memory/load_store_forwarding.rs:41` | AliasFacts、MemorySSA-lite、唯一前驱 | 用最近精确 store 或 load 值替换 load，删除同值 store-back | `05-memory-and-interprocedural-optimizations.md` | `tests/mir_passes.rs:10262` |
| 通用内存 | `store-address-reuse` | 顶层 20 | `src/mir/passes/memory/store_address_reuse.rs:29` | 局部短链、精确 place 比较 | 对 load-update-store 的同址短链创建地址临时，避免重复寻址 | `05-memory-and-interprocedural-optimizations.md` | `tests/mir_passes.rs:11211` |
| 通用内存 | `dead-store-elimination` | 顶层 21；stencil 后条件运行 | `src/mir/passes/memory/dead_store_elimination.rs:26` | AliasFacts、局部和唯一后继扫描 | 删除被后续精确写覆盖且中途未被读到的 store | `05-memory-and-interprocedural-optimizations.md` | `tests/mir_passes.rs:10779` |
| 通用循环 | `global-load-hoisting` | `loop-optimizer` 内嵌 2 | `src/mir/passes/loop_global.rs:26` | CFG、循环、别名、FunctionMemorySummaryAnalysis | 将循环不变且未被 clobber 的标量全局读外提 | `05-memory-and-interprocedural-optimizations.md` | `tests/mir_passes.rs:1164` |
| 通用循环 | `licm` | `loop-optimizer` 内嵌 3，结构化改写后可再跑 | `src/mir/passes/licm.rs:35` | CFG、支配树、循环、别名、内存效应 | 把可支配使用且不改变副作用顺序的不变量移到 preheader | `06-advanced-loop-optimizations.md` | `tests/mir_passes.rs:11627` |
| 高级循环 | `loop-state-recurrence` | `loop-optimizer` 内嵌 4、5 | `src/mir/passes/loop/state_recurrence.rs:50` | CFG、循环、标量演化、转移摘要 | 用闭式状态转移替换线性标量循环或单一全局内存递推 | `06-advanced-loop-optimizations.md` | `tests/mir_state_recurrence.rs:56` |
| 高级循环 | `loop-tail-exit` | `loop-optimizer` 内嵌 6 | `src/mir/passes/loop_tail_exit.rs:27` | CFG、循环、标量演化 | 将只执行尾部空工作的一段迭代改到出口 | `06-advanced-loop-optimizations.md` | `tests/mir_passes.rs:850` |
| 高级循环 | `loop-domain-partition` | 顶层 28、38；`loop-optimizer` 内嵌 7 | `src/mir/passes/loop/domain_partition.rs:79`、`src/mir/passes/loop/domain_partition.rs:138`、`src/mir/passes/loop/domain_partition.rs:159` | CFG、支配树、循环、别名、范围、标量演化、MemorySSA-lite | 收紧尾界、剥首阶段、划分单调相位、物化小对象值 | `06-advanced-loop-optimizations.md` | `tests/mir_value_specialization.rs:113` |
| 特殊循环形状 | `loop-stencil-interior-versioning` | `loop-optimizer` 内嵌 8 | `src/mir/passes/loop/stencil_interior_versioning.rs:42` | 仿射访问、范围、依赖、循环结构 | 复制模板循环，拆成无边界内部快路径和完整慢路径 | `07-specialized-shape-optimizations.md` | `tests/mir_stencil_interior.rs:22` |
| 特殊循环形状 | `loop-branch-reduction-jam` | `loop-optimizer` 内嵌 9 | `src/mir/passes/loop/branch_reduction_jam.rs:43` | 仿射访问、依赖、范围、压力预算 | 合并分支控制的多个 lane，减少内层分支和重复地址计算 | `07-specialized-shape-optimizations.md` | `tests/mir_branch_reduction_jam.rs:602` |
| 特殊循环形状 | `loop-unroll-and-jam` | `loop-optimizer` 内嵌 10 | `src/mir/passes/loop/unroll_and_jam.rs:55` | 仿射访问、依赖、标量演化、压力预算 | 展开外层若干 lane 并融合内层执行，生成分组体和尾部 | `07-specialized-shape-optimizations.md` | `tests/mir_unroll_and_jam.rs:1212` |
| 特殊循环形状 | `loop-branchless-reduction` | `loop-optimizer` 内嵌 11 | `src/mir/passes/loop/branchless_reduction.rs:32` | 循环结构、范围、压力预算 | 把安全的条件累加改成布尔掩码下的无分支值选择 | `07-specialized-shape-optimizations.md` | `tests/mir_branchless_reduction.rs:27` |
| 通用循环 | `loop-reduce` | `loop-optimizer` 内嵌 11 后条件运行、内嵌 12 | `src/mir/passes/loop/address_strength_reduction.rs:42` | SCEV、仿射地址、别名、压力预算 | 建立循环 cursor，用递增替代每轮乘法、移位和重复地址形成 | `06-advanced-loop-optimizations.md` | `tests/mir_passes.rs:1752` |
| 通用循环 | `simple-loop-unroll` | `loop-optimizer` 内嵌 13，最多两轮 | `src/mir/passes/loop/simple_unroll.rs:55` | 精确小 trip count、CFG、别名、MemorySSA-lite | 复制精确小循环体，删除循环控制并修复 live-out | `06-advanced-loop-optimizations.md` | `tests/mir_passes.rs:5591` |
| 高级循环 | `loop-carried-store-forwarding` | `loop-optimizer` 内嵌 14 | `src/mir/passes/loop/carried_store_forwarding.rs:29` | 仿射访问、别名、循环结构、压力预算 | 用循环携带临时传递上一轮 store 值，删除下一轮重复 load | `06-advanced-loop-optimizations.md` | `tests/mir_passes.rs:5283` |
| 高级循环 | `loop-pure-call-cse` | `loop-optimizer` 内嵌 15 | `src/mir/passes/loop/pure_call_cse.rs:35` | FunctionEffectAnalysis、自然循环、支配树 | 首轮保留调用，稳态循环复用第一次纯调用结果 | `06-advanced-loop-optimizations.md` | `tests/mir_passes.rs:7705` |
| 特殊循环形状 | `loop-bitwise-digit-reduction` | 顶层 23 | `src/mir/passes/loop/bitwise_digit_reduction.rs:36` | 循环结构、位运算闭式 | 将按二进制 digit 聚合的 AND/OR/XOR 循环替换为闭式结果 | `07-specialized-shape-optimizations.md` | `tests/mir_bitwise_digit_reduction.rs:51` |
| 特殊过程间 | `recursive-guard-partial-inlining` | 顶层 27 | `src/mir/passes/ipo/inlining.rs:95` | CFG、LoopInfo、SCEV、递归 guard 形状 | 在已证明至少两轮的循环调用点前内联递归基本 guard | `07-specialized-shape-optimizations.md` | `tests/mir_passes.rs:9025` |
| 高级内存 | `region-scalar-promotion` | 顶层 33 | `src/mir/passes/memory/region_scalar_promotion.rs:67` | FunctionMemorySummaryAnalysis、CFG、支配树、循环、SCEV | 将标量全局区域提升为局部状态，在出口和调用边 flush/reload | `05-memory-and-interprocedural-optimizations.md` | `tests/mir_region_scalar_promotion.rs:34` |
| 通用内存 | `dominated-load-cse` | 顶层 35 | `src/mir/passes/memory/dominated_load_cse.rs:64` | DominatorTree、AliasFacts、MemorySSA-lite | 在支配树上复用相同 memory key 和 stamp 的 load 值 | `05-memory-and-interprocedural-optimizations.md` | `tests/mir_passes.rs:12301` |

## 14.5 必需但不是 MIR O1 pass 的阶段

这些阶段在生产路径中同样重要，但不属于 `o1_pipeline()` 的 39 个 MIR 顶层 pass。

| 阶段 | 是否只在 `-O1` | 入口 | 输入到输出 | 图或状态改写摘要 | 主讲章节 | 代表测试 |
| --- | --- | --- | --- | --- | --- | --- |
| CLI 和公共库装配 | 否 | `src/main.rs`、`src/lib.rs:99`、`src/lib.rs:158` | 源码到 HIR/MIR/SSA/LIR/ASM | 选择 `--emit-*` 或 `-S` 路径，保持 `-o` 合同 | `01-driver-pipeline-and-ir.md` | `tests/basic.rs:27` |
| HIR 构建 | 否 | `src/lib.rs:36` | AST 到 typed HIR | 名字解析、类型检查、常量求值、cast 插入和初始化展开 | `02-frontend-hir-mir-lowering.md` | `tests/hir.rs:131` |
| MIR 构建 | 否 | `src/lib.rs:55` | HIR 到 CFG MIR | 生成基本块、terminator、短路控制流和内存 place | `02-frontend-hir-mir-lowering.md` | `tests/mir.rs:94` |
| required pre-SSA lowering | O0 路径也运行 | `src/lib.rs:111`、`src/mir/passes/lib.rs:107` | MIR 到 SSA 前 MIR | 先降低大 zero-init，再运行 `loop-simplify` 建立 SSA 构造所需的循环边界 | `01-driver-pipeline-and-ir.md` | `tests/mir_passes.rs:11571` |
| SSA 构建 | 否 | `src/mir/ssa/builder.rs:21` | MIR 到 scalar SSA | 选择可提升标量，插入 phi，重命名定义和使用，生成 loop-closed SSA | `08-scalar-ssa.md` | `tests/ssa.rs:247` |
| SSA O1 fixed point | 只在 `-O1` | `src/mir/ssa/passes.rs:54`、`src/mir/ssa/passes.rs:93` | scalar SSA 到清理后 SSA | 运行 trivial phi、SCCP、指令简化、SSA CFG 简化、global CSE 和 DCE | `08-scalar-ssa.md` | `tests/ssa.rs:477` |
| LCSSA 拆除 | 否 | `src/mir/ssa/passes.rs:41` | lowering 前 SSA | 删除 lowering 不需要保留的 loop-closed 出口 phi 包装 | `08-scalar-ssa.md` | `tests/ssa.rs:411` |
| SSA 到 LIR | 否 | `src/lir/lower_ssa.rs:19` | scalar SSA 到 LIR | 将 phi 降成边上的 copy 或 parallel copy，数组/未提升对象变 frame object | `09-lir-and-out-of-ssa.md` | `tests/lir.rs:1062` |
| LIR cleanup | 只在 `-O1` | `src/lir/passes/lib.rs:12` | LIR 到清理后 LIR | 固定点运行块内复制传播、load-use 调度、死虚拟寄存器赋值删除 | `09-lir-and-out-of-ssa.md` | `tests/lir.rs:73`、`tests/lir.rs:911` |
| LIR 到 Machine | 否 | `src/codegen/riscv/machine/lower.rs:122` | LIR 到 RV64GC Machine IR | 选择 RV64 指令和 pseudo，处理参数、调用、返回、switch、常量乘除和地址 | `10-rv64gc-machine-lowering.md` | `tests/mir_riscv.rs:5265` |
| Machine verifier | 否 | `src/codegen/riscv/machine/verify.rs:6` | Machine IR 不变 | 检查块目标、寄存器类别、pseudo operand、物理化前后约束 | `10-rv64gc-machine-lowering.md` | `tests/mir_riscv.rs:5291` |
| GreedyRA | 否 | `src/codegen/riscv/machine/regalloc.rs:179` | 虚拟寄存器 Machine 到分配表和可能 spill rewrite | 先保守合并复制，再以活跃区间、allocation matrix、复制亲和和有界驱逐分配，最多 4 轮 spill rewrite | `12-register-allocation-and-frame.md` | `tests/mir_riscv.rs:4031`、`tests/mir_riscv.rs:4397` |
| 物理寄存器应用 | 否 | `src/codegen/riscv/machine.rs:94` | Machine IR 中虚拟寄存器到物理寄存器 | 用 GreedyRA 结果替换显式 operand | `12-register-allocation-and-frame.md` | `tests/mir_riscv.rs:5674` |
| 栈帧终结和 emit | 否 | `src/codegen/riscv/machine/frame.rs:91`、`src/codegen/riscv/machine/emit.rs:28` | Machine IR 到汇编 | 解析 frame index、规划 prologue/epilogue、发射 RV64GC 汇编和 long branch | `12-register-allocation-and-frame.md` | `tests/mir_riscv.rs:6369`、`tests/mir_riscv.rs:7128` |
| 汇编文本清理 | 否 | `src/codegen/riscv/asm/cleanup.rs:8` | 汇编行到最终文本 | 清理最终可见的精确跳转/标签模式，不承担 IR 合法性证明 | `10-rv64gc-machine-lowering.md` | `tests/mir_riscv.rs:7296` |

## 14.6 SSA 清理 pass 反查

SSA pass 不在 MIR pass manager 中注册，稳定名由 `SsaPassInfo` 给出。

| 稳定名 | 入口 | 主要图结构 | 改写摘要 | 代表测试 |
| --- | --- | --- | --- | --- |
| `ssa-fixed-point` | `src/mir/ssa/passes.rs:54` | SSA CFG、定义使用关系 | 最多 4 轮运行所有 SSA 子 pass | `tests/ssa.rs:496` |
| `ssa-trivial-phi-elim` | `src/mir/ssa/passes.rs:95` | phi use-def 图 | 删除所有 incoming 值相同的 phi | `tests/ssa.rs:477` |
| `ssa-sccp` | `src/mir/ssa/passes.rs:296` | 可执行块集合、常量格 | 折叠可证明常量的值和分支 | `tests/ssa.rs:582` |
| `ssa-inst-simplify` | `src/mir/ssa/passes.rs:97` | 单条 SSA rvalue | 做局部恒等式化简 | `tests/ssa.rs:559` |
| `ssa-simplify-cfg` | `src/mir/ssa/passes.rs:599` | SSA CFG | 删除不可达块并折叠简单分支 | `tests/ssa.rs:559` |
| `ssa-global-cse` | `src/mir/ssa/passes.rs:569` | 支配树、纯表达式表 | 在支配范围内复用纯标量表达式和只读全局 load | `tests/ssa.rs:521`、`tests/ssa.rs:738` |
| `ssa-dce` | `src/mir/ssa/passes.rs:100` | use-def 图 | 删除无副作用且结果未使用的 SSA 赋值和 phi 树 | `tests/ssa.rs:759`、`tests/ssa.rs:775` |

## 14.7 LIR pass 反查

当前 LIR cleanup 的真实入口是 `run_lir_cleanup`，源码在 `src/lir/passes/lib.rs:12`。它只在 `options.optimize == true` 时运行，且只包含三类生产改写。

| 稳定描述 | 入口 | 主要分析 | 改写摘要 | 代表测试 |
| --- | --- | --- | --- | --- |
| 块内复制传播和块清理 | `src/lir/passes/block_cleanup.rs:8`、`src/lir/passes/copy_propagation.rs:73` | 单基本块复制表 | 替换 `copy %v` 的后续使用，删除自复制和死复制 | `tests/lir.rs:73`、`tests/lir.rs:187` |
| LIR load-use 调度 | `src/lir/passes/load_use_schedule.rs:3` | 单基本块依赖检查 | 将独立 load 提前到其地址定义之后、使用之前，填充 load-use 间隔 | `tests/lir.rs:911`、`tests/lir.rs:968` |
| 死虚拟寄存器赋值删除 | `src/lir/passes/dead_code_elim.rs:13` | 全函数 vreg 使用计数 | 删除目标虚拟寄存器无后续使用且 rvalue 安全的赋值 | `tests/lir.rs:140` |

答辩边界：当前 LIR cleanup 不是全局地址提升 pass，也不做循环级 row-base hoisting。相关拒绝测试在 `tests/lir.rs:216`、`tests/lir.rs:301`、`tests/lir.rs:392`、`tests/lir.rs:477`、`tests/lir.rs:569`、`tests/lir.rs:701` 和 `tests/lir.rs:838`。

## 14.8 Machine 优化、寄存器分配和发射反查

后端生产顺序在 `src/codegen/riscv/lib.rs:36` 到 `src/codegen/riscv/lib.rs:527`。其中部分变换在非 `-O1` 也会运行，部分只在 `options.optimize` 为真时运行。

| 阶段或变换 | `-O1` 条件 | 入口 | 主要结构 | 改写或决策摘要 | 主讲章节 | 代表测试 |
| --- | --- | --- | --- | --- | --- | --- |
| Machine lowering | 否 | `src/codegen/riscv/machine/lower.rs:122` | LIR CFG、Machine vreg、ABI | 降低参数、调用、返回、switch、比较分支、常量乘除和地址 | `10-rv64gc-machine-lowering.md` | `tests/mir_riscv.rs:5265` |
| producer-copy combine | 否 | `src/codegen/riscv/machine/combine.rs:580` | 块内指令和显式 operand | 将生产者结果直接写到后继 copy 目的寄存器 | `11-machine-optimizations.md` | `tests/mir_riscv.rs:6308` |
| loop branch rotate | 否 | `src/codegen/riscv/machine/combine.rs:56` | Machine CFG、循环形状、压力 | 旋转循环分支，使热循环体布局更适合 fallthrough 或减少头部工作 | `11-machine-optimizations.md` | `tests/mir_riscv.rs:327` |
| simple loop constant hoist | 只在 `-O1` | `src/codegen/riscv/machine/loop_invariant.rs:514` | Machine CFG、活跃性、压力 | 将简单自循环中的不变常量物化移出循环 | `11-machine-optimizations.md` | `tests/mir_riscv.rs:2874` |
| invariant divisor strength reduction | 只在 `-O1`，带 RA gate | `src/codegen/riscv/machine/loop_invariant.rs:127` | Machine CFG、循环、真实 GreedyRA 比较 | 把循环不变 divisor 的 div/rem 改为 reciprocal 相关序列，若真实分配更差则回滚 | `11-machine-optimizations.md` | `tests/mir_riscv.rs:152` |
| natural loop constant hoist | 只在 `-O1`，带 RA gate | `src/codegen/riscv/machine/loop_invariant.rs:514` | MachineLoopInfo、活跃性、压力 | 在自然循环中外提不变常量、合并循环内重复物化，分配风险更高则回滚 | `11-machine-optimizations.md` | `tests/mir_riscv.rs:3945` |
| machine loop cursor | 只在 `-O1`，带 RA gate 和 guard-preserving fallback | `src/codegen/riscv/machine/loop_cursor.rs:92` | Machine CFG、liveness、cursor 安全证明 | 用已有指针 cursor 消除死的标量 loop-control IV | `11-machine-optimizations.md` | `tests/mir_riscv.rs:6088` |
| pre-RA schedule | 否 | `src/codegen/riscv/machine/schedule.rs:23` | 单块依赖和内存/CSR barrier | 在虚拟寄存器阶段填 load-use 间隔 | `11-machine-optimizations.md` | `tests/mir_riscv.rs:364` |
| global address prepare | 只在 `-O1`，后续带 allocation gate | `src/codegen/riscv/lib.rs:813`、`src/codegen/riscv/machine/global_anchor.rs:267`、`src/codegen/riscv/machine/global_anchor.rs:700` | 全局布局、支配、块内/函数内地址使用 | 本地化 compiler-owned global，复用块内地址，创建支配 anchor | `11-machine-optimizations.md` | `tests/mir_riscv.rs:34` |
| verify-before-ra | 否 | `src/codegen/riscv/machine/verify.rs:6` | Machine IR 结构 | 在真实分配前拒绝无效 Machine IR | `10-rv64gc-machine-lowering.md` | `tests/mir_riscv.rs:5291` |
| 分配前保守复制合并 | 否，GreedyRA 内部 | `src/codegen/riscv/machine/coalesce.rs:22` | Machine liveness、复制对、并查集、回边复制形状 | 只在 live segment 不冲突且类型/路径约束成立时合并虚拟寄存器，并删除平凡复制 | `12-register-allocation-and-frame.md` | `tests/mir_riscv.rs:4397` |
| GreedyRA | 否 | `src/codegen/riscv/machine/regalloc.rs:179` | Machine liveness、allocation matrix、copy affinity | 分配物理寄存器；失败时最多 4 轮 spill rewrite；最终仍 spill 则报错 | `12-register-allocation-and-frame.md` | `tests/mir_riscv.rs:4031` |
| natural loop global address | 只在 `-O1`，RA 后再次 gate | `src/codegen/riscv/machine/global_anchor.rs:355`、`src/codegen/riscv/machine/global_anchor.rs:345` | MachineLoopInfo、全局布局、真实分配结果 | 在自然循环中共享全局地址；批量失败时可退回单候选重试 | `11-machine-optimizations.md` | `src/codegen/riscv/machine/global_anchor.rs:1448`、`tests/mir_riscv.rs:34` |
| apply physical registers | 否 | `src/codegen/riscv/machine.rs:94` | 分配表、Machine operands | 将虚拟寄存器替换成物理寄存器 | `12-register-allocation-and-frame.md` | `tests/mir_riscv.rs:5674` |
| physical producer-copy fold | 否 | `src/codegen/riscv/machine/combine.rs:607` | 物理寄存器、块内 liveness | 用物理寄存器目的改写生产者，删除后继 copy | `11-machine-optimizations.md` | `tests/mir_riscv.rs:6308`、`tests/mir_riscv.rs:6938` |
| post-RA schedule | 否 | `src/codegen/riscv/machine/schedule.rs:23` | 物理寄存器依赖 | 在物理寄存器阶段再次填 load-use 间隔 | `11-machine-optimizations.md` | `tests/mir_riscv.rs:327` |
| frame operand finalize | 否 | `src/codegen/riscv/machine/frame.rs:91` | 栈帧布局、frame index | 将可编码 frame index 折成 load/store offset | `12-register-allocation-and-frame.md` | `tests/mir_riscv.rs:6369` |
| post-schedule identity fold | 否 | `src/codegen/riscv/machine/combine.rs:638` | 物理寄存器和 frame offset | 删除零 store、折叠 frame 地址和冗余物理表达式 | `11-machine-optimizations.md` | `tests/mir_riscv.rs:6369`、`tests/mir_riscv.rs:6902` |
| verify-after-ra | 否 | `src/codegen/riscv/machine/verify.rs:6` | 物理化 Machine IR | 确认发射前没有虚拟寄存器或类别错误 | `10-rv64gc-machine-lowering.md` | `tests/mir_riscv.rs:5291` |
| emit | 否 | `src/codegen/riscv/machine/emit.rs:28` | Machine IR、栈帧计划、块布局 | 发射 prologue/epilogue、RV 指令、pseudo、parallel copy、jump table 和 long branch | `10-rv64gc-machine-lowering.md` | `tests/mir_riscv.rs:5304`、`tests/mir_riscv.rs:7128` |
| globals and asm cleanup | 否 | `src/codegen/riscv/lib.rs:526`、`src/codegen/riscv/asm/cleanup.rs:8` | 全局布局、最终汇编行 | 发射 `.data/.rodata/.bss` 并做最终文本清理 | `10-rv64gc-machine-lowering.md` | `tests/mir_riscv.rs:7564` |

## 14.9 Analysis 不是 pass

这些结构提供事实，不直接修改 IR。答辩时要分清“证明来源”和“改写者”。

| Analysis 或辅助结构 | 入口 | 主要结果 | 被谁使用 |
| --- | --- | --- | --- |
| CFG | `src/mir/pass_manager.rs:230`、`src/mir/analysis/lib.rs:27` | 后继、前驱、可达性 | CFG/loop/memory/LICM/多数循环 pass |
| DominatorTree | `src/mir/pass_manager.rs:245`、`src/mir/analysis/lib.rs:73` | 支配关系、支配树、支配边界 | loop-simplify、LICM、dominated-load-cse、SSA 构建 |
| LoopInfo | `src/mir/pass_manager.rs:256`、`src/mir/analysis/lib.rs:203` | 自然循环、header、latch、成员块 | loop pipeline、loop-simplify、SCEV |
| LoopNestAnalysis | `src/mir/pass_manager.rs:271`、`src/mir/analysis/loop_nest.rs:16` | 循环父子深度 | 高级循环和压力估计 |
| AliasFacts | `src/mir/pass_manager.rs:285`、`src/mir/analysis/alias.rs:193` | `NoAlias`、`MustAlias`、`MayAlias` 和内存 key | load/store 优化、`loop-reduce`、`loop-domain-partition` |
| RangeFacts | `src/mir/pass_manager.rs:299`、`src/mir/analysis/range.rs:392` | i32 区间和低位零信息 | scalar-canonicalization、domain partition、branchless |
| MemorySSA-lite | `src/mir/pass_manager.rs:314`、`src/mir/analysis/memory_ssa.rs:135` | memory stamp、access、phi、unknown channel | load-store-forwarding、dominated-load-cse、domain partition |
| SCEV-lite | `src/mir/pass_manager.rs:325`、`src/mir/analysis/scev.rs:13` | 常步长 add recurrence 和 counted-loop 线索 | loop-reduce、domain partition、simple unroll、recurrence |
| FunctionEffectAnalysis | `src/mir/analysis/function_effects.rs:21` | 函数是否 pure/read-only/observable | pure-call-cse、loop-pure-call-cse、loop-overwrite、structural recursion |
| AffineExpr、AffineMemoryAccess、DependenceQuery | `src/mir/analysis/affine.rs:49`、`src/mir/analysis/affine.rs:192`、`src/mir/analysis/affine.rs:290` | 仿射地址、迭代域、依赖是否为空 | stencil、branch jam、unroll-and-jam、loop-reduce |
| Machine liveness | `src/codegen/riscv/machine/liveness.rs:107` | live-in/out、live segments、live intervals | GreedyRA、scheduler、machine coalescer、RA gate |
| Machine allocation matrix | `src/codegen/riscv/machine/matrix.rs:52` | 每个物理寄存器上的可用/冲突 slot | GreedyRA |
| MachineLoopInfo | `src/codegen/riscv/machine/loop_info.rs:22`；由 `MachineLoopInfo::new` 构造 | Machine 自然循环和支配 | `global_anchor.rs`、`loop_invariant.rs`、`loop_cursor.rs` 中的 global address sharing、loop constants、cursor 优化 |

## 14.10 当前不存在或已移除的能力

这些边界用于避免答辩时把历史设计、计划或其他编译器能力说成当前实现。

| 边界 | 当前事实 | 源码或测试证据 |
| --- | --- | --- |
| 没有旧 AST 汇编后端 | 生产汇编路径经过 HIR、MIR、SSA、LIR、Machine | `src/lib.rs:158`、`src/codegen/riscv/lib.rs:36` |
| 没有 direct MIR-to-LIR assembly route | MIR 不直接发射汇编，`compile_to_asm_with_debug` 先构建 LIR | `src/lib.rs:158` |
| SSA 不是 MemorySSA | SSA pass 只处理标量值，内存证明仍在 MIR analysis 和 MIR pass 中 | `src/mir/ssa/builder.rs:21`、`src/mir/analysis/memory_ssa.rs:135` |
| 当前 LIR cleanup 不做全局地址提升 | 只运行 block cleanup、load-use schedule、dead vreg assignment removal | `src/lir/passes/lib.rs:19`、`tests/lir.rs:569` |
| 没有通用 loop interchange 或 tiling | 当前高级循环是 shape-driven 的版本化、domain partition、unroll-and-jam 等 | `src/mir/passes/pipeline.rs:70`、`src/mir/passes/loop_group.rs:54` |
| 没有完整图着色寄存器分配器 | 主分配器是 GreedyRA；只有 callee-saved compaction 子问题用 DSATUR 搜索 | `src/codegen/riscv/machine/regalloc.rs:179`、`src/codegen/riscv/machine/regalloc.rs:737` |
| 没有重物化、真实 live range splitting、调用边界切分、溢出转发或栈槽复用 | spill rewrite 按 use/def 插入 load/store，并为 spilled vreg 建立 frame object | `src/codegen/riscv/machine/spill.rs:16`、`src/codegen/riscv/machine/regalloc.rs:193` |
| 机器级优化不靠外部 benchmark 决定合法性 | 部分候选会用真实 GreedyRA 结果作本地回滚门槛，外部成本模型只用于人工评估 | `src/codegen/riscv/lib.rs:596` |
| 汇编不主动发射压缩指令 | emitter 发射普通 RV64 指令；是否压缩交给汇编器，测试要求默认文本中不出现压缩指令 | `tests/mir_riscv.rs:5312` |

如果索引、主讲章节和源码出现冲突，以源码为准；然后修正文档。
