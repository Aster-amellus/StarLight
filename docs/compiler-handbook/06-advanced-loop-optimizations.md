# 高级循环优化

本章解释当前 StarLight 中已经进入生产流水线的高级循环优化。这里的“高级”不是指 pass 名称更炫，而是指它们通常跨越一个完整循环区域，需要同时证明循环形状、支配关系、循环携带状态、内存隔离、退出值修复和寄存器压力。

源码事实以 `src/mir/passes/loop_group.rs` 中的 `LoopOptimizerPipeline` 为准。相关分析框架见第03章，循环规范化、标量 cleanup 和 `loop-simplify` 的完整解释见第04章，模板版本化、展开并融合和分支归约等窄形状循环优化见第07章。

## 1. `loop-optimizer` 的真实内嵌顺序

`loop-optimizer` 是 `MirPass`，稳定名称是 `loop-optimizer`，兼容旧名 `loop-opt`。它只在 MIR `-O1` 流水线中作为嵌套流水线运行。源码入口是 `src/mir/passes/loop_group.rs`。

它的执行顺序不是简单的一串 pass；某些 pass 改写后会立即触发标量 cleanup 和再次循环规范化。真实顺序如下：

1. `loop-simplify`
2. `global-load-hoisting`
3. `licm`
4. `loop-state-recurrence` 的线性状态模式
5. 如果线性状态模式改写：运行 `scalar-cleanup`，再运行 `loop-simplify`
6. `loop-state-recurrence` 的内存状态模式
7. 如果内存状态模式改写：运行 `scalar-cleanup`，再运行 `loop-simplify`
8. `loop-tail-exit`
9. 如果尾部退出改写：运行 `scalar-cleanup`
10. `loop-domain-partition` 的 early 模式
11. 如果 early 域划分改写：运行 `scalar-cleanup`，再运行 `loop-simplify`
12. `loop-stencil-interior-versioning`
13. 如果模板内部域版本化改写：运行 `load-store-forwarding` 和 `dead-store-elimination`
14. `loop-branch-reduction-jam`
15. `loop-unroll-and-jam`
16. `loop-branchless-reduction`
17. 如果 `loop-branch-reduction-jam` 改写：提前运行一次 `loop-reduce`
18. 如果第12到16步的结构化 pass 任一改写：运行 `scalar-cleanup`、`loop-simplify`、`licm`
19. 常规 `loop-reduce`
20. `simple-loop-unroll`，最多两轮；每轮改写后运行 `scalar-cleanup`，第一轮后额外运行 `loop-simplify`
21. `loop-carried-store-forwarding`
22. `loop-pure-call-cse`
23. 如果第17、19、20、21或22步任一改写：最后运行 `scalar-cleanup`

这个顺序体现了三条设计原则：

- 先把循环边界规范化，再让依赖循环结构的 pass 读取稳定事实。
- 大改写后立即清理标量噪声，避免后续 pass 被临时值、死块或旧比较挡住。
- 地址强度削弱既可作为结构化 lane pass 后的专门补救，也可作为常规循环地址优化运行。

`scalar-cleanup` 本身最多运行 8 轮，每轮包含 `simplify-cfg`、`constant-folding`、`scalar-canonicalization`、`copy-propagation` 和 `dead-temp-elimination`；固定点后再运行一次 `local-cse`，若 CSE 改写再补一次复制传播和死临时值删除。第04章详细说明这组通用 cleanup。

## 2. 循环优化共同使用的图和状态模型

循环 pass 主要操作三类图：

| 图或状态 | 当前实现中的来源 | 用途 |
| --- | --- | --- |
| 控制流图 | `Cfg` | 找前驱、后继、唯一入口、唯一回边、专用退出和重定向边 |
| 支配树 | `DominatorTree` | 证明定义支配使用、循环内块必经、外提后仍可用 |
| 自然循环集合 | `LoopInfo` 和 `LoopNest` | 找 header、latch、preheader、loop blocks、innermost loop |
| 循环规范形 | `LoopSimplifyForm`、`CountedLoop` | 把循环解释成 preheader、header、body、latch、exit、induction、bound |
| 标量演化 | `ScevAnalysis` | 识别 `{start,+,step}` 形式的归纳变量和简单线性表达式 |
| 范围事实 | `RangeFacts` | 证明边界、最少迭代、常量域和溢出安全 |
| 别名与内存版本 | `AliasFacts`、`MemorySsaLite`、`RegionMemoryEffects` | 证明读写不冲突、全局读只读、循环状态隔离 |
| 循环值边界 | `LoopValueContract`、`LoopExitFacts` | 证明删循环、剥离或克隆时哪些局部值需要在出口修复 |
| 局部活跃与压力 | `LocalLiveness`、`LoopTransformBudget` | 防止添加循环携带值后超过整数寄存器压力预算 |

数学上，一个规范计数循环可写成：

\[
for\ i = s;\ i < b;\ i = i + d:\quad (x, M) = F_i(x, M)
\]

其中 \(x\) 是标量状态，\(M\) 是内存状态。不同 pass 做的事不同：

- LICM 把与 \(i\) 无关且不被循环写入破坏的表达式 \(e\) 从 \(F_i\) 移到 preheader。
- 地址强度削弱把 \(base + (a i + c) \times stride\) 改成循环携带指针 \(p_{i+1}=p_i+a\times stride\)。
- 状态递推闭式化把重复应用 \(F\) 换成 \(F^n\)。
- 域划分把 \([0,b)\) 分成 \([0,t)\)、\([t,b)\) 或第一轮与后续轮。
- 循环携带存储转发用上一轮 store 的值替代下一轮 load。
- 循环内纯调用 CSE 把第一轮调用保留在原位置，把回边后的重复调用绕开。

这些 pass 都遵守保守策略：事实未知就拒绝，不用收益估计弥补合法性缺口。

## 3. 循环规范化前置：`loop-simplify`

`loop-simplify` 在本章不是主要优化对象，但它是大多数高级循环优化的入口条件。它在第04章完整展开，这里只说明与本章相关的约定。

### 识别条件

它使用 CFG、支配关系和自然循环，按循环区域大小从内到外处理。它尝试保证：

- 循环 header 有唯一 preheader；
- 多个回边被合并成唯一 latch，或者保留一个已经合法的条件 latch；
- 每个退出边指向 dedicated exit；
- 多条路径上等价的最终归纳变量提交可以合并到空 latch。

### 图改写

控制流上的改写是插入空基本块并重定向边：

```text
before: outside_1 -> header, outside_2 -> header
after:  outside_1 -> preheader -> header
        outside_2 -> preheader -> header
```

多 latch 情况类似：

```text
before: body_a -> header, body_b -> header
after:  body_a -> latch -> header
        body_b -> latch -> header
```

dedicated exit 则在 loop exit edge 与原 exit target 之间插入桥接块，保证 exit block 的所有前驱都来自同一个循环区域。

### 为什么它会提高后续效率

高级循环优化通常需要一句话证明：“这条边是唯一入口”“这条回边代表一次迭代结束”“这个退出块只服务当前循环”。如果没有这些结构，后续 pass 需要在每个候选里重复处理多入口、多 latch、共享 exit 的复杂情况。`loop-simplify` 把这些复杂度提前变成统一图形，使后续 pass 可以用更小的证明范围完成改写。

### 代码证据

- 入口：`src/mir/passes/loop_simplify.rs`
- 流水线调用：`src/mir/passes/loop_group.rs`
- 测试：`tests/mir_passes.rs` 中 `loop_simplify_*`
- 统计字段：`preheaders_inserted`、`latches_inserted`、`dedicated_exits_inserted`、`path_inductions_merged`

## 4. 全局标量读外提：`global-load-hoisting`

### 流水线位置

`global-load-hoisting` 在 `loop-simplify` 之后、普通 LICM 之前运行。入口是 `src/mir/passes/loop_global.rs`，pass 类型是 `LoopGlobalValueHoist`。

### 识别条件

它识别循环中直接读取的标量全局对象：

```text
copy @g
```

只有同时满足以下条件才会改写：

- 全局对象是标量，不是数组对象；
- 读是直接全局 operand 读，不是通过未知指针间接读；
- `RegionMemoryEffects` 证明循环内没有可能 clobber 该全局的写入或调用效果；
- `AliasFacts` 能区分不同内存基，不能把未知间接写当作无害。

### 数学模型

若循环区域 \(L\) 内每次读取的全局 \(g\) 在整个区域中不被写入，则对任意迭代 \(k\)：

\[
M_k[g] = M_0[g]
\]

所以每次 `copy @g` 可以替换成 preheader 中的一次加载结果 \(t=M_0[g]\)。

### 图结构与改写

改写前：

```text
preheader -> header -> body -> latch -> header
                       body: use @g
```

改写后：

```text
preheader: t = @g
preheader -> header -> body -> latch -> header
                       body: use t
```

它不移动任意 `Load(place)`，只替换直接的标量全局 operand 读。新增局部是命名临时 `.loop.global.<symbol>`。

### 实现效果

动态效果是把循环内重复全局读改成循环前一次读，减少 LSU 压力和地址物化。由于新增临时在整个循环活跃，收益可能被寄存器压力抵消；当前实现没有复杂压力门槛，只依赖保守的内存效果证明和后端真实寄存器分配继续处理。

### ChangeSet 与拒绝条件

改写后返回 `ChangeSet::memory()`。拒绝条件包括：

- 没有 `LoopSimplifyForm`；
- 全局不是标量；
- 循环中可能写同一个全局；
- 间接写基址未知或别名不精确；
- 全局读来自复杂地址，不是直接全局 operand。

### 代码证据

- 入口：`src/mir/passes/loop_global.rs`
- 关键函数：`hoist_loop_globals`、`loop_scalar_global_reads`、`hoistable_global`
- 测试：`tests/mir_passes.rs` 中 `loop_global_value_hoist_*`
- 统计字段：`hoisted_globals`

## 5. 循环不变量外提：`licm`

### 流水线位置

`licm` 在全局标量读外提之后运行；结构化 lane pass 改写后，`loop-optimizer` 还会在 cleanup 和 `loop-simplify` 之后再运行一次 LICM。入口是 `src/mir/passes/licm.rs`，pass 类型是 `LoopInvariantCodeMotion`。

### 识别条件

候选必须是对临时局部的单一定义赋值：

```text
tmp = rvalue
```

并且：

- `tmp` 是 `LocalKind::Temp`，不是对象局部；
- `tmp` 在循环区域内只定义一次；
- 该定义支配循环内所有使用；
- 如果 `tmp` 跨循环边界可观察，定义所在块必须支配所有 dedicated exit；
- 如果候选是 `Load`，定义所在块还必须支配 latch，避免只在部分迭代执行的 load 被提前执行；
- rvalue 中所有 operand 都是循环不变量，或者是循环内没有 clobber 的不变量内存读取；
- 对 `i32` 除法和取余，只允许正的常量除数；浮点除法和取余不外提。

### 数学模型

循环体中某个表达式 \(e\) 是不变量，表示对所有迭代 \(k\)：

\[
e(\sigma_k) = c
\]

且提前执行 \(e\) 不会引入原程序没有的异常或可观察内存行为。于是：

```text
for i:
    t = e
    use(t)
```

可改为：

```text
t = e
for i:
    use(t)
```

对内存读取，额外要求循环区域对该读取位置没有可能 clobber，即：

\[
\forall w \in Writes(L),\ alias(w, place) = NoAlias
\]

### 图结构与改写

LICM 不复制基本块，也不改变边。它在每个自然循环内收集可外提语句，按原扫描顺序追加到 preheader，然后从原块删除这些语句。

```text
before:
preheader:
header:
body:
  t = a + b
  use t

after:
preheader:
  t = a + b
header:
body:
  use t
```

支配关系用于保证移动后 `t` 仍然在每个使用点之前定义。

### 实现效果

动态效果是把每次迭代重复计算改成循环前一次计算。它能减少整数运算、地址计算和只读 load。当前实现特意不处理全局 direct operand 读，因为 `global-load-hoisting` 已经先处理这一类；`licm_does_not_hoist_global_reads` 锁定了这个边界。

### ChangeSet 与拒绝条件

改写后返回 `ChangeSet::memory()`，因为它可能移动 load，也会改变内存相关分析的有效性。拒绝条件包括：

- 非临时、对象局部、多定义；
- 定义不支配所有循环内使用；
- live-out 或 address-exposed 值不支配所有出口；
- `Load` 不支配 latch 或循环内可能 clobber；
- 除法、取余可能除零、可能触发 `i32::MIN / -1` 或是浮点；
- rvalue 中含 loop-variant operand。

### 代码证据

- 入口：`src/mir/passes/licm.rs`
- 关键函数：`hoist_loop`、`is_hoistable_statement`、`rvalue_is_loop_invariant`、`rvalue_is_loop_invariant_load`
- 测试：`tests/mir_passes.rs` 中 `licm_*`
- 统计字段：`hoisted_statements`

## 6. 地址强度削弱：`loop-reduce`

### 流水线位置

`loop-reduce` 的实现入口是 `src/mir/passes/loop/address_strength_reduction.rs`，pass 类型是 `LoopStrengthReduce`。它有旧名 `address-strength-reduction`、`indvars`、`scalar-strength-reduction`。

它在 `loop-optimizer` 中最多以两种身份运行：

- `loop-branch-reduction-jam` 改写后，提前运行一次以保留 lane 产生的常量仿射偏移；
- 常规结构化 pass 和 cleanup 后，再运行一次普通地址强度削弱。

### 识别条件

候选循环必须满足：

- 是 innermost loop；
- `LoopSimplifyForm` 可分析出 preheader、latch、region；
- 循环块数不超过 16；
- exit reentry 不绕过 preheader 回到循环；
- latch 形状受支持；
- 循环体不含调用；
- `ScevAnalysis` 能找出至少一个归纳变量；
- 候选地址表达式可由归纳变量和 loop-invariant 部分组成。

源码会对每个归纳变量重新计算 `loop_local_def_counts`，因为前一个归纳变量的改写可能已经插入新的 cursor 局部，不能用旧快照判断不变量。

### 数学模型

一个 indexed place 的地址可抽象为：

\[
A(i) = B + (a i + c) \times element\_stride
\]

若归纳变量满足：

\[
i_{k+1}=i_k+d
\]

则地址满足递推：

\[
A(i_{k+1}) = A(i_k) + a d \times element\_stride
\]

原程序每轮重新计算 `base + index * stride`。改写后在 preheader 中计算初始 cursor：

\[
p_0=A(i_0)
\]

在 latch 或等价位置更新：

\[
p_{k+1}=p_k+a d \times element\_stride
\]

循环体中原来的地址使用改为 `*p_k` 或基于 cursor 的小偏移。

### 使用的分析和数据结构

`loop-reduce` 请求 `scev_loops` 和 `range`。主要数据结构是：

- `ScevAnalysis`：识别归纳变量；
- `LoopSimplifyForm`：确定 preheader、region、latch、退出重入；
- `DominatorTree`：证明 prefix 定义支配候选地址；
- `RangeFacts`：证明特定 streaming store 的最小 trip 和边界；
- `LocalLiveness` 与 `LoopTransformBudget`：估算新增 cursor 活跃后的整数寄存器压力；
- `affine_index`、`candidate`、`legality`、`rewrite` 子模块：把地址表达式拆成仿射定义、候选、合法性和改写计划。

候选 admission 包括：

- `Independent`：独立 cursor；
- `MixedCowalk`：混合共走 cursor；
- `GroupedCowalk`：成组共走 cursor；
- `StreamingStore`：动态 streaming store。

成组 cursor 还会检查被复用的地址结果是否是 rewrite-private，避免把跨边界可观察局部直接当成 cursor。

### 图结构与改写

典型改写前：

```text
preheader -> header
body:
  addr = &a[i * s + c]
  value = *addr
latch:
  i = i + d
  goto header
```

改写后：

```text
preheader:
  cursor = &a[i0 * s + c]
header:
body:
  value = *cursor
latch:
  cursor = cursor + d * s
  i = i + d
  goto header
```

如果多个相邻地址只差 RV64 可编码的小偏移，改写可共用一个 cursor，让不同访问变成 `cursor + offset`。测试 `loop_reduce_uses_exact_rv64_memory_immediate_bounds` 锁定了这个偏移边界。

### 实现效果

它减少循环内乘法、移位、加法和地址物化，把它们换成 preheader seed 和每轮 cursor 加法。收益取决于地址表达式是否在热循环中重复、是否能共用 cursor、是否增加寄存器压力。当前实现把整数压力上限投影到 20，保留后端可分配整数寄存器中的余量。

### ChangeSet 与拒绝条件

有改写时返回 `ChangeSet::cfg()`，因为它会改变循环内控制和地址定义结构。拒绝条件包括：

- 非 innermost loop；
- 无 preheader 或 latch 不支持；
- 循环过大；
- 有调用；
- 无归纳变量；
- 候选出现在归纳变量更新之后；
- single-use 候选在压力或 reentry 条件下不值得；
- grouped cursor 的输出跨边界可观察；
- streaming store 不是 must-execute；
- 新 cursor 超过整数压力预算；
- 动态 streaming store trip 或边界证明失败。

### 代码证据

- 入口：`src/mir/passes/loop/address_strength_reduction.rs`
- 子模块：`src/mir/passes/loop/address_strength_reduction/`
- 测试：`tests/mir_passes.rs` 中大量 `loop_address_strength_*`，以及 `tests/mir_unroll_and_jam.rs`、`tests/mir_branch_reduction_jam.rs` 中与 lane cursor 相关的测试
- 统计字段：`loops_seen`、`candidates_applied`、`runtime_stride_candidates_applied`、`optional_cursor_pressure_checks`、`optional_cursor_candidates_rejected_pressure`、`rejected_*`

## 7. 小精确循环完全展开：`simple-loop-unroll`

### 流水线位置

`simple-loop-unroll` 在常规 `loop-reduce` 之后运行，最多两轮。入口是 `src/mir/passes/loop/simple_unroll.rs`，pass 类型是 `SimpleLoopUnroll`。

### 识别条件

它只处理非常窄的精确计数循环：

- innermost loop；
- `LoopSimplifyForm` 成功；
- `exact_forward_lt_loop` 识别 direct 条件；
- 单 latch body；
- 起点为 0，步长为 1；
- bound 可解析为 `i32` 常量；
- latch 是 `Goto(header)`；
- latch 语句数在允许范围内；
- 归纳变量在 latch 中正好定义一次；
- 循环必须读取内存，并且有非控制标量 loop-carried 状态；
- induction 和 condition 不能 address-exposed；
- 完全展开 trip count 不超过 5。

普通 body 上限是 14 条语句，单次循环可放宽到 128 条；展开后克隆语句默认不超过 50。对 small-object value specialization，原始扫描可到 64 条，展开后最多 160 条，但必须由小对象值分析折叠掉足够的 load 或乘法。

### 数学模型

若循环是：

\[
for\ i=0;\ i<N;\ i=i+1:\quad S(i)
\]

且 \(N\) 是小常量，则等价于顺序展开：

\[
S(0); S(1); \dots; S(N-1)
\]

展开时需要修复 loop-closed boundary：零次执行时，出口值必须等于入口值；非零次执行时，出口值必须来自最后一次展开体或显式修复的条件局部。

### 使用的分析和数据结构

它请求 CFG、支配、循环、循环嵌套和 SCEV。为了做值特化，它还临时构造：

- `StaticObjectFacts`
- `AliasFacts`
- `RangeFacts`
- `MemorySsaLite`
- `SmallObjectValueAnalysis`

`LoopValueContract` 和 `LoopExitFacts` 负责证明删除 loop boundary 后出口可观察值仍正确。

### 图结构与改写

改写前：

```text
preheader -> header
header: if i < N then latch else exit
latch:
  body(i)
  i = i + 1
  goto header
```

改写后：

```text
preheader:
  body(0)
  body(1)
  ...
  body(N-1)
  repaired_exit_values
  goto exit
```

若 `N=0`，展开体为空，出口值按 elimination contract 取入口值；若 `N=1`，可以删除循环控制而不复制大 body。

### 实现效果

主要收益是删除循环分支、归纳变量更新和小常量 trip 的重复控制开销。对 small-object value specialization，展开还把固定索引 load 暴露成常量，减少 load 和乘法。当前实现明确拒绝动态 trip count 的通用展开，因为历史上这类展开容易增加 LSU 压力和寄存器压力。

### ChangeSet 与拒绝条件

改写后返回 `ChangeSet::cfg()`；`loop-optimizer` 会在每轮改写后运行 scalar cleanup，并在第一轮后重新 `loop-simplify`。

拒绝条件包括：

- 形状不满足 direct exact counted loop；
- 动态 trip count；
- trip count 大于 5；
- 展开语句数超过预算；
- guard、condition 或 induction 对出口可观察；
- 循环没有内存读或没有标量 carried state；
- 循环体含调用；
- small-object load 不能被完整证明为常量或域内值。

### 代码证据

- 入口：`src/mir/passes/loop/simple_unroll.rs`
- 关键函数：`match_candidate`、`exact_constant_trip_count`、`prepare_full_unroll_live_outs`、`build_value_specialized_expansion`、`apply_full_unroll_candidate`
- 测试：`tests/mir_passes.rs` 中 `simple_loop_unroll_*`；`tests/mir_value_specialization.rs` 中 `exact_unroll_*`
- 统计字段：`loops_seen`、`full_unrolls`、`loops_unrolled`、`value_specialized_unrolls`、`specialized_loads_folded`、`specialized_muls_removed`、`rejected_*`

## 8. 线性状态递推闭式化：`loop-state-recurrence` 线性模式

### 流水线位置

线性模式在 LICM 后、内存状态模式前运行。源码类型是 `LoopLinearStateRecurrence`，共用 pass 名称 `loop-state-recurrence`。入口是 `src/mir/passes/loop/state_recurrence.rs`。

### 识别条件

它识别单 block latch 中 2 到 4 个 `i32` carried scalar 的线性转移；这个范围由 `LinearTransition::analyze` 明确限制。候选循环必须满足：

- `counted_loop` 成功；
- 单 latch body；
- direct 条件；
- comparison local 等于 condition local；
- exact forward `<` guard；
- 起点 0、步长 1；
- preheader 是直接 `Goto(header)`；
- carried states 不包含 induction、condition、comparison；
- `LoopTransitionSet::analyze_local_block` 可把 latch 解释成线性转移；
- 常量 bound 若存在，必须至少 64 次；
- `LoopValueContract` 能证明删除循环后出口值可修复；
- 自然循环块不能与同函数内另一个已选候选重叠。

### 数学模型

把 carried state 向量写为：

\[
v_k = \begin{bmatrix} x_{1,k} & x_{2,k} & \dots & x_{m,k} & 1 \end{bmatrix}^T
\]

latch 的线性更新可写成仿射矩阵：

\[
v_{k+1} = A v_k
\]

原循环执行 \(n\) 次得到：

\[
v_n = A^n v_0
\]

实现不在编译期为每个 bound 生成完整闭式表达式，而是在全局常量表中安装 \(A^{2^j}\) 的系数表。运行时按 `remaining` 的二进制位做快速幂式矩阵-向量应用。

### 图结构与改写

改写会新增 7 个基本块：

- `setup`：设置表指针；
- `bit_header`：测试当前 `remaining` 低位；
- `apply`：若当前 bit 为 1，执行矩阵-向量乘；
- `shift`：`remaining >>= 1` 并判断是否结束；
- `advance`：移动到下一组 \(A^{2^j}\) 系数；
- `finish`：把 induction 设为 bound，把 condition 设为 false；
- `scalar_exit`：短 trip fallback 的出口桥。

preheader 先计算：

```text
remaining = bound - induction
profitable = remaining >= 64
```

若不满足收益门槛，继续走原标量循环；若满足，进入 summary 图。

### 实现效果

当 trip count 很大且状态更新是小维度线性递推时，原来的每轮多条依赖链被替换成按二进制位数量执行的矩阵更新。动态复杂度从 \(O(n)\) 变成 \(O(m^2 \log n)\)，但会增加常量表、若干临时局部和新控制流。因此实现用 `MIN_LINEAR_ITERATIONS = 64` 作为本地收益门槛。

### ChangeSet 与拒绝条件

线性模式改写函数时返回：

```text
ChangeSet::cfg()
  + scalar_values
  + address_values
  + memory
  + locals
```

如果安装了内部常量表，则返回 program 级 `ChangeSet::all()`。

拒绝条件包括：

- 函数没有可能的线性 transition 语法；
- 循环形状不是精确 forward `<` 的零起点单位步长单 latch；
- carried states 不能组成线性转移；
- trip count 太短；
- 出口值不可修复；
- 候选循环区域与另一个线性候选重叠。

### 代码证据

- 入口：`src/mir/passes/loop/state_recurrence.rs`
- 关键函数：`may_have_linear_transition`、`analyze_linear_candidates`、`install_linear_transition_table`、`apply_linear_candidate`
- 分析：`src/mir/analysis/loop_transition.rs` 中 `LoopTransitionSet`、`LinearTransition`
- 统计字段：`linear_candidates_seen`、`linear_summaries`、`eliminated_backedges`、`rejected_linear_*`

## 9. 内存状态递推闭式化：`loop-state-recurrence` 内存模式

### 流水线位置

内存模式在线性模式及其 cleanup 之后运行。源码类型是 `LoopMemoryStateRecurrence`，pass 名称仍是 `loop-state-recurrence`。

### 识别条件

它识别一个精确标量全局的模递推：

```text
g = (g + increment) % modulus
```

候选必须满足：

- `MemorySsaLite` 完整；
- `counted_loop` 成功；
- 单 latch body；
- direct exact forward `<` guard；
- 起点 0、步长 1；
- header 只有一个 guard statement；
- transition 写入的是标量全局，不是数组；
- `increment > 0`、`modulus > 1`、`increment < modulus`；
- 递推结果不能覆盖 induction、condition 或 loop bound；
- 写入语句之后只允许 total local `i32` assignment；
- `transition.has_isolated_memory_state` 证明该全局状态在自然循环内被隔离；
- `LoopValueContract` 可证明整个循环被消除后没有未修复的可观察局部；
- range 能给出 bound 上界，且剩余迭代至少 4；
- 乘法、加法、聚合上界不会超过 `i32` 范围。

### 数学模型

原循环在第一轮之后的全局状态满足：

\[
g_{k+1} = (g_k + c) \bmod m
\]

从当前 induction 到 bound 的剩余迭代数为：

\[
r = bound - i
\]

这里的 `g` 和 `i` 都表示第一轮原始循环体执行后的状态，`r` 只计数随后仍需折叠的迭代；第一轮不包含在 summary 中。这个定义与源码“保留第一轮，再折叠后续迭代”的改写顺序一致，避免把第一轮重复计算一次。

保留第一轮原始执行后，剩余部分可合并为：

\[
g' = (g + r \times c) \bmod m
\]

实现保留第一轮是为了保留任意入口值下原始 wrapping `i32` 加法与 remainder 行为；之后才用五条 summary 语句写回全局。

### 图结构与改写

改写前：

```text
preheader -> header
header: if i < bound then body else exit
body:
  g = (g + c) % m
  i = i + 1
  goto header
```

改写后：

```text
preheader:
  replay original guard
  if condition then body else exit

header:
  if i < bound then summary else exit

summary:
  r = bound - i
  r = r * c
  r = g + r
  r = r % m
  g = r
  goto exit
```

### 实现效果

对大量轮次的全局模状态更新，动态复杂度从 \(O(n)\) 降成 \(O(1)\)，并删除大量 global load/store/rem 迭代。收益很大，但合法性很窄：只接受精确标量全局、单状态、隔离内存版本和可证明范围。

### ChangeSet 与拒绝条件

改写返回 `ChangeSet::cfg().union(ChangeSet::memory())`。拒绝条件包括：

- MemorySSA-lite 不完整；
- 控制形状不精确；
- 状态不是 `global = (global + c) % m`；
- increment 或 modulus 不合法；
- 同一全局可能被其他写、调用或别名访问影响；
- 出口值不可修复；
- 迭代数太少或上界溢出。

### 代码证据

- 入口：`src/mir/passes/loop/state_recurrence.rs`
- 关键函数：`match_modular_recurrence`、`prove_candidate`、`apply_candidate`
- 分析：`src/mir/analysis/loop_transition.rs` 中 `LoopTransition`
- 统计字段：`candidates_seen`、`collapsed_loops`、`eliminated_backedges`、`rejected_memory`、`rejected_domain`、`rejected_trips`

## 10. 单调尾部退出改写：`loop-tail-exit`

### 流水线位置

`loop-tail-exit` 在两类状态递推之后运行。入口是 `src/mir/passes/loop_tail_exit.rs`，pass 类型是 `LoopTailExit`。

### 识别条件

它识别这样的模式：

```text
for i = 0; i < bound; i++:
    if invariant < i:
        skip_tail_path
    else:
        body
```

当前实现要求：

- `LoopSimplifyForm` 成功；
- `analyze_counted_loop` 识别 step 为 1 的 forward `<` counted loop；
- tail guard 位于 counted body；
- guard 的归纳变量等于 counted induction；
- guard 的 invariant 与 induction 不同；
- skip path 是循环内一串纯 local assignment 和 goto，最终回到 header，并且必须经过 latch；
- skip path 不改 invariant 或 bound；
- skip path 上定义的值不能在出口可观察；
- guard block 只有 header 一个前驱，避免绕过 header 的 `i < bound` 范围证明；
- header 和 guard 周围的其他语句必须是不可观察的纯 local assignment。

### 数学模型

若 header 已证明每次 guard 执行时：

\[
0 \le i < bound
\]

而 body 中的单调 tail guard 是：

\[
invariant < i
\]

当某次迭代满足该条件后，后续迭代的 \(i\) 只会增加，所以该条件会一直为真。若 true path 只执行不可观察纯赋值并最终回到 header，则剩余迭代不再产生可观察效果，可以直接跳到 exit。

### 图结构与改写

改写只重定向 guard 的 skip 边：

```text
before:
guard:
  if invariant < i then skip_path else body
skip_path -> ... -> latch -> header

after:
guard:
  if invariant < i then exit else body
```

它不删除 skip_path 本身，后续 `scalar-cleanup` 和 CFG cleanup 会清理死块和死比较。

### 实现效果

当循环尾部只剩无可观察效果的跳过路径时，改写把剩余所有迭代的控制开销压缩成一次退出分支。它主要减少循环尾部的比较、跳转和 induction 更新次数。

### ChangeSet 与拒绝条件

改写返回 `ChangeSet::cfg()`，`loop-optimizer` 随后运行 scalar cleanup。

拒绝条件包括：

- 不是单位步长 forward `<` counted loop；
- tail guard 不在 counted body；
- guard 或 header 的辅助语句可观察；
- skip path 不经过 latch、含非 goto 或形成环；
- skip path 修改 invariant 或 bound；
- induction、guard value 或 tail 中间值 address-exposed 或 live-out；
- guard 有额外前驱绕过 header；
- 多步或 wrapping 递推无法保证单调性。

### 代码证据

- 入口：`src/mir/passes/loop_tail_exit.rs`
- 关键函数：`find_tail_exit_rewrite`、`monotone_tail_guard`、`strict_tail_shape`、`analyze_skip_path`、`apply_redirect`
- 测试：`tests/mir_passes.rs` 中 `loop_tail_exit_*`
- 统计字段：`loops_seen`、`rewrites`

## 11. 循环域划分：`loop-domain-partition`

### 流水线位置

`loop-domain-partition` 有多个入口，稳定名称相同：

- `EarlyLoopDomainPartition`：在 `loop-tail-exit` 之后运行，允许值物化和部分控制改写，但不做昂贵 phase cloning；
- `LateLoopDomainPartition`：顶层 MIR pipeline 后段在 recursive guard partial inlining 之后再考虑一次 first-iteration peeling；
- `FinalLoopDomainPhasePartition`：可作为嵌套流水线，只做最终 phase split，并立即运行 scalar cleanup 与 `loop-simplify`。

本章主要解释 early pass 中的四类能力：单调尾部 bound tightening、第一轮剥离、单调阶段 split、小对象值物化。

入口是 `src/mir/passes/loop/domain_partition.rs`。

### 共同分析

early/full 模式请求：

- CFG、支配、循环；
- alias、range、SCEV、MemorySSA-lite；
- `StaticObjectFacts` 和 `SmallObjectValueAnalysis`。

late control 模式只请求 `scev_loops`，因为它只在前面递归 guard 改写后做较窄的 first-iteration peeling。

当前实现不是通用多面体优化器。它不构造任意 schedule tree，不做一般循环交换、分块或全局仿射调度，只识别几个固定但由 IR 结构证明的单调域和小对象值形状。

### 11.1 单调尾部 bound tightening

#### 识别条件

目标形状是：

```text
for i = 0; i < original_bound; i++:
    if invariant < i:
        exit
    body
```

要求：

- exact forward `<` loop，起点 0、步长 1；
- preheader、header、dedicated exit 与 counted loop 一致；
- original bound 是局部值；
- guard 是 `invariant < induction`；
- guard 为真直接到原 exit；
- header/body 是私有纯控制语句；
- original bound 和 invariant 不在循环中定义，也没有取地址；
- 控制改写新增的 preheader dispatch 不超过整数压力预算。

#### 数学模型

原循环执行域是：

\[
D = \{i \mid 0 \le i < B \land i \le T\}
\]

其中 `invariant < i` 时退出，等价于只执行：

\[
0 \le i < \min(B, T+1)
\]

实现用 preheader 选择：

```text
if invariant < original_bound:
    effective_bound = invariant + 1
else:
    effective_bound = original_bound
```

`invariant < original_bound` 同时证明 `invariant + 1` 不会超过原 bound 对应的安全范围。

#### 图改写

新增两个选择块：一个设置 clipped bound，一个设置 original bound。header 的比较右操作数从 original bound 改成 effective bound，并且 header 到 guard 的边直接改到 body，删除循环内 tail guard 的动态检查。

#### 效果与拒绝

效果是每轮少一次单调尾部 guard。拒绝条件包括 bound 或 invariant 在循环内变化、取地址、控制语句可观察、exit 边不唯一、压力超过预算。

代码证据：`match_tightened_bound`、`apply_tightened_bound`，测试 `domain_partition_tightens_stable_monotone_tail_bound` 与相关 `rejects_*`。

### 11.2 第一轮剥离

#### 识别条件

目标形状是常量 trip count 至少 8 的单位步长 counted loop，body 开头有关于 `i > 0` 或 `0 < i` 的分支：

```text
for i = 0; i < N; i++:
    if i > 0:
        steady_path
    else:
        first_path
```

要求：

- preheader/header/latch/exit 为规范形；
- `first_path` 是循环内无环区域，最终经过 latch 回到 header；
- steady prefix 能在最多 4 个块内重新汇入 first path；
- first region 不超过 12 个块、24 条语句；
- header 和 guard 控制语句私有且纯；
- induction 不取地址；
- 若 first region 含自递归调用，early 模式会推迟，等 recursive guard partial inlining 后由 late 模式处理。

#### 数学模型

把迭代域拆成：

\[
\{0\} \cup \{1,2,\dots,N-1\}
\]

第一轮在 preheader 后直接执行克隆出的 first region；原循环从 \(i=1\) 继续执行 steady path。因为 first region 对应原来的 \(i=0\) 唯一路径，且私有局部会被重命名，行为等价。

#### 图改写

改写会克隆 first region，重命名其中只定义一次、rewrite-private、非 address-taken 的临时局部。preheader 的 `Goto(header)` 改成 `Goto(first_entry)`。原 guard 的 terminator 改成直接跳 steady target，使原循环剩余迭代不再检查第一轮专用分支。

#### 效果与拒绝

效果是删除后续每轮 `i > 0` 分支。拒绝条件包括 trip count 太小、first region 有环或过大、steady prefix 不汇入、私有局部无法安全重命名、递归调用尚未处理。

代码证据：`match_first_iteration`、`apply_first_iteration`，测试 `domain_partition_peels_exact_first_iteration_phase`、`domain_partition_replays_first_iteration_control_values`、`domain_partition_preserves_recursive_guard_inlining_when_peeling`。

### 11.3 单调阶段 split

#### 识别条件

目标形状是一个单位步长 counted loop 内有关于 induction 和 loop-invariant threshold 的单调分支：

```text
for i = 0; i < bound; i++:
    if i < threshold:
        lower
    else:
        upper
```

或等价的 `>`、`>=`、`<=` 形式。要求：

- loop 有唯一 plain goto latch 和唯一 dedicated exit；
- body guard 的两个 target 都在自然循环内；
- threshold 与 bound 是常量或稳定局部；
- threshold 不等于原 bound；
- bound/threshold 不在循环内定义、不取地址；
- loop 状态没有 address-exposed definitions；
- 循环区域不超过 16 个块、64 条语句；
- 若没有嵌套循环，则常量 trip count 至少 16；
- 动态边界最多新增一个活跃值，并受整数压力上限 20 约束。

#### 数学模型

原域：

\[
D = [0,B)
\]

单调 guard 以阈值 \(T\) 将其切分为：

\[
D_1 = [0,\min(B,T)),\quad D_2 = [\min(B,T),B)
\]

两个域覆盖原域且不重叠。lower phase 中 guard 恒为真，upper phase 中 guard 恒为假，因此可在各自克隆区域中去掉该 guard。

#### 图改写

改写克隆整个 loop region 作为 upper phase。原 preheader 选择 effective bound：

```text
effective_bound = min(original_bound, threshold)
```

原 header 用 effective bound 执行 lower phase。lower phase 的 exit 边不直接去函数 exit，而是跳到 clone header。原 guard 改成直接 goto lower target；clone 中 guard 改成直接 goto upper target。

#### 效果与拒绝

效果是把循环内单调分支变成一次 preheader dispatch 和两个无该分支的连续 phase。它减少热循环中的分支，但增加代码体积和可能的活跃值，因此有 region 大小、trip count、嵌套循环和压力门槛。

代码证据：`match_phase_split`、`select_admitted_phase_split`、`apply_phase_split`，测试 `domain_partition_splits_loop_at_invariant_monotone_guard`、`domain_partition_splits_negated_monotone_guard`、`domain_partition_rejects_phase_loop_with_early_exit`。

### 11.4 小对象值物化

#### 识别条件

目标是循环中从小对象或完整初始化对象读取的值，在当前 block 和当前 induction domain 下可证明为常量：

```text
value = table[index]
```

要求：

- `SmallObjectValueAnalysis` 跟踪到对象；
- `RangeFacts` 和 induction domain 能证明索引在界内；
- `MemorySsaLite` 证明 initializer 到达 use，中间没有 clobber；
- join 处的每个前驱都能给出常量值，且每个 join 最多物化一个 incoming value；
- 每个函数新增语句数最多 32。

#### 数学模型

对于读取位置 \(p(i)\)，若在当前域 \(D\) 内：

\[
\forall i \in D,\ M[p(i)] = c
\]

则 load 可替换成常量 \(c\)。若 join 的不同前驱给出不同常量 \(c_j\)，则在每条 predecessor edge 上插入对应赋值，join 中使用同一个局部。

#### 图改写

本模式通常不改 CFG，只改语句：

```text
before:
v = load table[k]

after:
v = const
```

在 join 场景：

```text
pred1: t = c1; goto join
pred2: t = c2; goto join
join:  use t
```

如果原 load 的 destination 可以直接复用，就不新增局部；否则新建临时局部。

#### 效果与拒绝

效果是删除小表 load 和部分后续地址/乘法计算。拒绝条件包括对象未跟踪、索引域未知、初始化不完整、未知调用 clobber、join incoming 不是常量、join 压力或函数新增语句预算超过上限。

代码证据：`optimize_value_function`、`phase_materialization`、`apply_plans`，测试 `domain_partition_materializes_*`、`domain_partition_rejects_*small_object*`。

### ChangeSet 汇总

- 控制域改写通常返回 `ChangeSet::cfg().union(ChangeSet::locals())`。
- 小对象物化返回 `ChangeSet::scalar_values().union(ChangeSet::memory())`，新增局部时再 union `ChangeSet::locals()`。
- phase split 之后 `FinalLoopDomainPhasePartition` 会立即失效旧分析、运行 `ScalarCleanupPipeline` 和 `LoopSimplify`。

## 12. 循环携带存储转发：`loop-carried-store-forwarding`

### 流水线位置

`loop-carried-store-forwarding` 在完全展开之后、循环纯调用 CSE 之前运行。入口是 `src/mir/passes/loop/carried_store_forwarding.rs`，pass 类型是 `LoopCarriedStoreForwarding`。

### 识别条件

它识别距离为 1 的内存流：

```text
read  a[i - d]
...
write a[i]
```

更准确地说，当前实现要求：

- 函数中先有结构化候选语法，才构造昂贵分析；
- 自然循环有唯一 latch；
- `discover_control` 找到 direct counted loop，body on true，header 只有一条 guard statement；
- guard condition 是私有 `i32` 局部，且全函数只定义一次；
- `LoopMemoryStreamTransition::analyze_block` 能在 body 中识别读上一元素、写当前元素、cursor 非零常量 stride；
- `has_isolated_memory_state` 用 alias 和 MemorySSA-lite 证明没有其他可能触碰该对象的写；
- 新增一个 carry 局部后的整数寄存器压力被 `LoopTransformBudget::integer(1)` 接受。

### 数学模型

若每次迭代满足：

\[
load_k = M[A(i_k - d)]
\]

且上一次迭代必然执行：

\[
M[A(i_k - d)] = store_{k-1}
\]

并且中间没有别名写，则对 \(k>0\)：

\[
load_k = store_{k-1}
\]

第一轮没有上一轮 store，因此必须保留一次 seed load。

### 图结构与改写

改写前：

```text
preheader -> header
header: if condition then body else exit
body:
  old = load previous_place
  ...
  current_place = new_value
  goto header
```

改写后：

```text
preheader:
  replay guard
  if condition then seed else exit

seed:
  carry = load previous_place
  goto body

body:
  old = carry
  ...
  current_place = new_value
  carry = new_value
  goto header
```

原 header 保留为后续迭代测试，preheader 复制同一 guard 以保留零 trip 行为。

### 实现效果

稳态每轮删除一次 load，并用一个循环携带标量传递上一轮 store 值。收益是减少 LSU 访问和 load-use 依赖；代价是新增一个活跃标量和一个 seed block。

### ChangeSet 与拒绝条件

改写返回 `ChangeSet::cfg().union(ChangeSet::locals())`。拒绝条件包括：

- 控制形状不满足；
- header guard 不是私有单定义；
- 内存流不是 exact distance-one stream；
- 有 may-alias 写；
- 新 carry 造成压力超标。

### 代码证据

- 入口：`src/mir/passes/loop/carried_store_forwarding.rs`
- 关键函数：`discover_control`、`LoopMemoryStreamTransition::analyze_block`、`rewrite_candidate`
- 分析：`src/mir/analysis/loop_transition.rs` 中 `LoopMemoryStreamTransition`
- 测试：`tests/mir_passes.rs` 中 `loop_carried_store_forwarding_*`
- 统计字段：`functions_analyzed`、`candidates_seen`、`rewrites`、`loads_removed_per_steady_iteration`、`rejected_*`

## 13. 循环内纯调用复用：`loop-pure-call-cse`

### 流水线位置

`loop-pure-call-cse` 是 `loop-optimizer` 的最后一个结构性循环 pass。入口是 `src/mir/passes/loop/pure_call_cse.rs`，pass 类型是 `LoopPureCallCse`。

它与普通 `pure-call-cse` 的区别是：它不是简单地把 call 移到循环前。它保留第一轮调用，只让回边进入的 steady-state header 绕过重复调用，从而不改变零 trip 和第一轮调用时机。

### 识别条件

候选必须满足：

- innermost loop；
- 唯一 latch；
- 有唯一 goto preheader；
- header statements 不超过 4 条，且都可用 `ScalarReplayPolicy::DirectCopy` 复制；
- header terminator 是 bounded `SwitchBool`；
- header 的某一条入循环边指向 call block，另一条离开或进入其他区域；
- call block 只有 header 一个前驱，且自身无 statement；
- call terminator 有 destination，且 destination 是 `i32` 或 `f32` 临时局部；
- callee 被 `FunctionEffectAnalysis` 证明为 pure；
- loop 内其他 call 也必须是 pure scalar call；
- call args 不超过 8 个，且全是 loop-invariant；
- result 在循环内和全函数只定义一次，地址不暴露，不是出口 output；
- result 的所有使用被 call block 支配，且不在 header 或 call block 本身；
- header 只有 preheader 和 latch 两个前驱，latch 是 `Goto(header)`；
- call block 支配 latch。

### 数学模型

纯函数调用满足：

\[
f(args) = r
\]

且不改变内存、输入输出或其他可观察状态。若 `args` 在循环中不变，则每次调用返回同一个 \(r\)。但为了不提前执行一个可能不返回或有语言层可观察时机的 pure helper，当前实现只复用第一轮已经执行出的结果：

```text
first iteration: r = f(args)
steady iterations: reuse r
```

这样零 trip 仍然不调用，第一轮调用仍在原来的 guarded 位置。

### 图结构与改写

改写复制 header 作为 entry header。preheader 先进入 entry header；entry header 保留原来的 call edge。原 header 改成 steady header，用于 latch 回边；call edge 被改到 call target，从而绕过 call block。

简化表示：

```text
before:
preheader -> header
latch -> header
header -> call_block -> call_target

after:
preheader -> entry_header -> call_block -> call_target
latch -> header -> call_target
```

### 实现效果

它删除第二轮及以后每轮的同参纯调用，同时不复制 loop body。动态收益包括减少 call/return、参数移动和 call 附近的寄存器保存压力。代价是克隆最多 4 条 header statement 和一个 header terminator。

### ChangeSet 与拒绝条件

改写返回 `ChangeSet::cfg()`。拒绝条件包括：

- 嵌套循环或多 latch；
- 无 preheader；
- header 或 call block 形状不匹配；
- callee 非 pure 或 loop 内存在非 pure call；
- 参数 loop-variant、来自被 clobber 的全局或复杂地址；
- result alias 不精确、地址暴露、多定义、live-out 或使用不受 call 支配；
- header growth 超过预算；
- indexed discriminator 隐含复杂地址树。

### 代码证据

- 入口：`src/mir/passes/loop/pure_call_cse.rs`
- 关键函数：`prove_rewrite`、`guarded_loop_entry`、`call_arg_is_loop_invariant`、`result_uses_are_dominated`、`apply_rewrite`
- 分析：`FunctionEffectAnalysis`、`AliasFacts`、`RegionMemoryEffects`、`LoopValueContract`
- 测试：`tests/mir_passes.rs` 中 `loop_pure_call_cse_*`
- 统计字段：`calls_reused`、`cloned_header_statements`、各类 `rejected_*`

## 14. 本章 pass 的共同答辩口径

评委问“这些循环优化到底改了什么图”时，可以按下表回答：

| pass | 主要图改写 | 主要数学证明 | 主要收益 |
| --- | --- | --- | --- |
| `global-load-hoisting` | preheader 新增标量全局读，循环内全局 operand 改成本地临时 | 循环内没有 clobber，同一全局值不变 | 删除重复全局读 |
| `licm` | 移动语句到 preheader，不改边 | 表达式 loop-invariant，提前执行安全 | 删除重复计算或只读 load |
| `loop-reduce` | preheader seed cursor，latch 更新 cursor，循环内地址改用 cursor | 仿射地址递推 \(A(i+d)=A(i)+\Delta\) | 删除乘法、移位、地址加法 |
| `simple-loop-unroll` | 删除小常量 trip loop，顺序复制 body | \([0,N)\) 等价为 \(S(0)..S(N-1)\)，出口值可修复 | 删除控制开销，暴露常量 load |
| `loop-state-recurrence` 线性模式 | 新增快速幂 summary CFG 和常量表 | \(v_n=A^n v_0\) | 把长递推降为 \(O(\log n)\) |
| `loop-state-recurrence` 内存模式 | 保留第一轮，后续跳 summary 写回全局 | \(g'=(g+r c)\bmod m\) | 删除大量全局模更新迭代 |
| `loop-tail-exit` | 单调 tail guard 的 skip 边改到 exit | 条件一旦为真，后续一直为真且 tail 无可观察效果 | 删除尾部空迭代 |
| `loop-domain-partition` | 调整 bound、剥离第一轮、克隆 phase、物化 load | 迭代域不重叠且覆盖原域；小对象值在域内恒定 | 删除单调分支或 load |
| `loop-carried-store-forwarding` | 新 seed block，新增 carry，load 改成上一轮 store 值 | 距离一内存流且中间无 clobber | 删除稳态 load |
| `loop-pure-call-cse` | 克隆 entry header，回边 header 绕过 call | pure call 同参同结果，第一轮调用保留 | 删除稳态 call |

需要特别强调三条边界：

1. 本项目当前没有通用多面体优化器；`loop-domain-partition`、模板版本化和展开并融合都是由窄形状和保守依赖证明驱动。
2. SCEV、MemorySSA-lite、仿射访问和小对象值分析只是合法性素材；不知道的事实不会被收益模型“猜成安全”。
3. MIR 中减少语句不是最终性能结论。真正的性能说法必须继续看 LIR、Machine、寄存器分配和最终 RV64GC 汇编是否没有引入溢出、额外分支或更长依赖链。

## 15. 定向验证命令

本章中的命令都在当前仓库根目录下验证过。

```sh
cargo test --test mir_passes loop_tail_exit
cargo test --test mir_passes loop_global_value_hoist
cargo test --test mir_passes loop_address_strength
cargo test --test mir_passes simple_loop_unroll
cargo test --test mir_passes loop_carried_store_forwarding
cargo test --test mir_passes loop_pure_call_cse
cargo test --test mir_passes licm_
cargo test --test mir_state_recurrence
cargo test --test mir_riscv default_pipeline_summarizes_long_linear_transition_with_scalar_fallback
cargo test --test mir_value_specialization domain_partition
```

如果要观察真实 `loop-optimizer` 顺序和各 child pass 统计，可先构建编译器，再运行：

```sh
cargo build
target/debug/compiler Test_Cases/functional/00_main.sy --emit-mir -o /tmp/00_main.o1.mir -O1 --verify-mir-each --print-pass-stats
```

若要隔离单个循环 pass，可使用：

```sh
target/debug/compiler Test_Cases/functional/00_main.sy --emit-mir -o /tmp/00_main.o1.mir -O1 --dump-before loop-optimizer --dump-after loop-optimizer
```
