# 12. 寄存器分配、溢出重写与栈帧终结

本章讲 Machine IR 进入最终汇编前最容易被问到的一段：虚拟寄存器怎样分配到 RV64GC 物理寄存器，分配失败怎样插入栈槽，为什么有些机器级优化要用真实寄存器分配结果作准入门槛，以及栈帧如何布局、收缩包裹和发射。

这一章描述当前源码，不描述历史设计。当前主分配器不是完整冲突图着色，也不是传统线性扫描。它使用机器活跃性、带空洞 live interval、按物理寄存器组织的 allocation matrix、优先级堆、复制亲和和有界驱逐来做贪心分配；只有分配成功后的被调用者保存寄存器压缩阶段，对一个很小的子问题使用 DSATUR 图着色搜索。

当前也没有重物化、真实 live range splitting、调用边界切分、溢出转发或栈槽复用。`MachineSplitPlan` 只记录“为什么这轮直接分配失败”，随后 `rewrite_machine_spills` 按 use/def 插入 spill pseudo 指令。源码证据见 `src/codegen/riscv/machine/regalloc.rs:57-68`、`src/codegen/riscv/machine/spill.rs:16-65`。

## 12.1 在后端 pipeline 中的位置

生产路径在 `src/codegen/riscv/lib.rs`。一个 LIR 函数先降低成 `MachineFunction`，再经过 producer copy combine、循环分支旋转、若干 `-O1` 机器级候选变换和 verifier，之后才进入 GreedyRA：

```text
lower_lir_function_to_machine
  -> combine_machine_producer_copies
  -> rotate_machine_loop_branches
  -> optional machine loop/global-address transforms
  -> verify_machine_function
  -> GreedyMachineAllocator::allocate_in_place
  -> apply_machine_register_assignments
  -> fold_physical_producer_copies
  -> schedule_machine_function
  -> fold_physical_producer_copies
  -> finalize_machine_frame_operands
  -> fold_post_schedule_physical_identities
  -> verify_machine_function
  -> emit_machine_function
```

对应源码：

- `src/codegen/riscv/lib.rs:302-340` 创建 `GreedyMachineAllocator` 并执行第一次真实分配。
- `src/codegen/riscv/lib.rs:453-459` 如果分配后仍有 spilled interval，直接返回 `CompileError`，不会发射错误汇编。
- `src/codegen/riscv/lib.rs:461-489` 物理寄存器替换、物理 copy fold、调度、栈帧 operand 终结和后调度 identity fold。
- `src/codegen/riscv/lib.rs:516-521` 后寄存器分配 verifier 通过后才 emit。
- `src/codegen/riscv/lib.rs:530-564`、`src/codegen/riscv/lib.rs:587-643` 是机器级候选优化的寄存器分配准入函数：比较候选和基线的真实分配、spill/reload/store、split plan、被调用者保存寄存器数量和 frame size。

数学上，寄存器分配把虚拟寄存器集合 \(V\) 映射到物理寄存器集合 \(P\)：

\[
A: V \rightharpoonup P
\]

映射必须满足：

1. 类别相同：整数虚拟寄存器只能映射到整数物理寄存器，浮点同理。
2. 物理寄存器未被 target 保留。
3. 任意两个 live interval 在同一 slot 重叠时，不能映射到同一物理寄存器。
4. 跨调用存活的 interval 不能映射到 caller-saved 寄存器。
5. 固定 use/def 的物理寄存器不能与同 slot 范围内的 interval 冲突。

若所有虚拟寄存器都有合法映射，后续 `apply_machine_register_assignments` 只做语法替换：遍历每条指令的显式 operand，把 `MachineReg::Virt(vreg)` 换成分配表中的 `MachineReg::Phys(reg)`。它不会再证明正确性，正确性已经由 allocation matrix 和后 RA verifier 承担。源码见 `src/codegen/riscv/machine.rs:94-110`。

## 12.2 目标寄存器集合和 ABI 约束

Machine IR 的寄存器有两类：`MachineReg::Virt(MachineVRegId)` 和 `MachineReg::Phys(PhysReg)`，定义在 `src/codegen/riscv/machine/ir.rs:10-18`。每个虚拟寄存器声明保存 `RegClass`、可选 MIR 类型和调试名，见 `src/codegen/riscv/machine/ir.rs:30-35`。

RV64GC target 配置在 `src/codegen/riscv/machine/target.rs`：

- 整数物理寄存器表和浮点物理寄存器表分别在 `target.rs:69-77`。
- GreedyRA 的整数可分配集合只有 25 个：`a0-a5, t0-t2, a6-a7, s1-s11, t3-t5`，见 `target.rs:79-90`。
- 浮点可分配集合当前是 32 个浮点寄存器，见 `target.rs:92`；这也包含 emitter 拆解浮点 parallel-copy 环时使用的 `ft11`，但当前没有相应 implicit def 或保留规则，是第10章说明的后端正确性风险。
- `zero, sp, gp, tp, t6` 总是保留；启用 frame pointer 时 `s0` 也保留，见 `target.rs:115-118`。

为什么不是“32 个整数寄存器随便用”：

- `zero` 不能写出普通值；
- `sp` 和 `s0` 由栈帧发射使用；
- `gp`、`tp` 保留给平台；
- `t6` 是汇编发射大立即数、远偏移和 frame sequence 的临时寄存器；
- `ra` 由调用/返回约定管理，不进入 GreedyRA 的通用整数可分配集合；
- `a`、`t` 是 caller-saved，跨调用存活的虚拟寄存器不能放进去；
- `s` 和 `fs` 是 callee-saved，用多了会增加 prologue store、epilogue load 和 frame size。

`choose_register` 中的排序故意先偏好 RVC 友好的 caller-saved 寄存器，再考虑 callee-saved。`target.rs:79-88` 的注释说明：`a0-a5` 属于压缩指令友好的寄存器窗口；当复制亲和和冲突相同，优先让短 live range 使用它们。

## 12.3 Machine liveness：数据流方程和 bitset 定点

入口是 `analyze_machine_liveness`，源码在 `src/codegen/riscv/machine/liveness.rs:107-112`。它分三步：

1. `initial_block_liveness` 扫描每个 block，收集 upward-exposed use 和 def，见 `liveness.rs:179-224`。
2. `solve_block_liveness` 用 bitset 求解 block 级 live-in/live-out，见 `liveness.rs:227-295`。
3. `LiveIntervalBuilder::build` 从 block liveness 和指令 slot 建出 live interval、fixed use/def 和 crosses-call 标记，见 `liveness.rs:350-435`。

数据流方程是经典反向 may analysis：

\[
LiveOut(b)=\bigcup_{s\in Succ(b)} LiveIn(s)
\]

\[
LiveIn(b)=Use(b)\cup(LiveOut(b)-Def(b))
\]

源码实现把 `BTreeSet<u32>` 转成 `Vec<u64>` bitset 加速集合并、差和比较：

- `liveness.rs:227-231` 根据最大 vreg 编号计算 word 数；
- `liveness.rs:239-256` 构造 use/def/successor 数组；
- `liveness.rs:260-287` 反复倒序扫描 block，直到 `live_in` 和 `live_out` 不再变化；
- `liveness.rs:289-293` 再把 bitset 转回 `BTreeSet`。

复杂度可写成：

\[
O(I \cdot |B| \cdot (W + Succ))
\]

其中 \(I\) 是达到定点所需轮数，\(|B|\) 是 block 数，\(W=\lceil |V|/64\rceil\) 是虚拟寄存器 bitset word 数。实现没有求强连通分量或反向后序加速；它选择的是简单、确定、容易验证的定点算法。

### Early/Late slot 的意义

Machine liveness 使用 `SlotIndex { block, inst, phase }` 表示一条指令的两个位置：

- `SlotPhase::Early` 表示 use 发生的位置；
- `SlotPhase::Late` 表示 def 发生的位置。

定义在 `src/codegen/riscv/machine/slot.rs:5-16`，排序规则是同一指令内 Early 小于 Late，见 `slot.rs:43-57`。

这样做是为了正确处理二地址指令。例如：

```text
addiw v, v, 1
```

这条指令在 Early slot 读取旧的 `v`，在 Late slot 定义新的 `v`。如果只给一条指令一个位置，就可能把旧值错误地认为在本 block 已经被 def 覆盖，从而没有从前驱传入。源码注释在 `liveness.rs:184-190` 说明了这个不变量，测试 `tests/machine_liveness.rs:8-105` 构造了两地址循环，验证 `carrier` 在 latch 和 body 都保持 live-in，并且不能和临时值分到同一个物理寄存器。

### 带空洞 live interval

`MachineLiveInterval` 不是单个 `[start,end]`，而是多个 `MachineLiveSegment`：

```text
MachineLiveInterval {
  vreg,
  class,
  segments: Vec<MachineLiveSegment>,
  uses: Vec<SlotIndex>,
  defs: Vec<SlotIndex>,
  crosses_call,
}
```

定义在 `liveness.rs:70-84`。构建时，每个 block 先把 `live_out` 作为 active 集合放在 block end；然后从后往前扫描指令：

- fixed use 记录在 Early slot，fixed def 记录在 Late slot，见 `liveness.rs:375-390`；
- def 在 Late slot 关闭一个 active 区间，若没有 active 则建一个零长度段，见 `liveness.rs:391-403`；
- use 在 Early slot 记录使用，并在 active 中打开到 Early slot，见 `liveness.rs:404-412`；
- block 扫描结束后，仍 active 的值从 block_start 活到记录的 end，见 `liveness.rs:414-416`；
- 所有 segment 最后按 start 排序并合并重叠段，见 `liveness.rs:419-427`。

数学上，一个虚拟寄存器 \(v\) 的活跃区间是若干闭区间的并：

\[
L(v)=\bigcup_i [s_i,e_i]
\]

两个虚拟寄存器冲突当且仅当存在 segment 重叠：

\[
\exists i,j,\; s_i \le e'_j \land s'_j \le e_i
\]

带空洞表示比单个大区间更精确，可以让同一个 vreg 在不同 block 或不同路径上的非连续活跃段不无谓占用寄存器。但当前实现没有进一步把一个高压力 interval 拆成多个可独立分配的子 interval。

### 跨调用存活

`call_crossing_values` 从每个 block 的 `live_out` 出发反向扫描，遇到 `inst.is_call()` 时，把此时 live 且不是 call 自身定义结果的虚拟寄存器加入 `crosses_call` 集合，见 `liveness.rs:459-490`。随后 `MachineLiveInterval.crosses_call` 被置位，见 `liveness.rs:419-428`。

这个标记直接进入 allocation matrix：如果 interval 跨调用且候选物理寄存器不是 callee-saved，`check_interval` 返回 `CallerSavedAcrossCall`，见 `src/codegen/riscv/machine/matrix.rs:137-142`。因此 caller-saved 寄存器不是“分配后靠调用点保存”：当前实现的策略是跨调用 live range 直接避开 caller-saved。

## 12.4 Allocation matrix：隐式冲突图

源码文件是 `src/codegen/riscv/machine/matrix.rs`。它没有显式构造完整冲突图 \(G=(V,E)\)。它维护两个映射：

- `assigned_by_vreg: BTreeMap<u32, PhysReg>`：虚拟寄存器到物理寄存器；
- `assigned_by_reg: BTreeMap<&'static str, Vec<AssignedInterval>>`：每个物理寄存器上已经分配的 interval，按 start 近似有序保存。

定义见 `matrix.rs:51-57`。分配一个 vreg 时：

1. 取出该 vreg 的 interval，见 `matrix.rs:77-86`；
2. `check_interval` 检查 target 保留、类别、跨调用 caller-saved、fixed use/def 和已分配 interval 冲突，见 `matrix.rs:122-153`；
3. 若合法，先 `unassign` 旧分配，再插入 `assigned_by_vreg` 和 `assigned_by_reg`，见 `matrix.rs:90-104`。

这相当于按需查询冲突图的邻接关系：

\[
conflict(v,p)=reserved(p)\lor class(v)\ne class(p)\lor
crossesCall(v)\land callerSaved(p)\lor
fixedConflict(v,p)\lor assignedOverlap(v,p)
\]

`interferences` 返回同样检查得到的完整冲突原因列表，供驱逐逻辑判断哪些冲突可以被移走，见 `matrix.rs:156-210`。关键边界：

- `ReservedReg`、`WrongClass`、`CallerSavedAcrossCall`、`FixedUse`、`FixedDef` 都不能被驱逐解决。
- 只有 `AssignedVReg` 表示“另一个已分配 interval 占了这个物理寄存器”，有机会被驱逐。
- fixed use/def 通过 `liveness.fixed_uses/fixed_defs` 的 slot range 查询得到，见 `matrix.rs:212-228`。

查询一个候选寄存器的最坏复杂度与当前物理寄存器上已分配 interval 数量、interval segment 数量和 fixed slot 数量相关。实现按物理寄存器分桶，避免每次检查都扫描所有已分配 vreg。

## 12.5 优先级、块频率和贪心队列

`GreedyMachineAllocatorConfig` 默认配置见 `src/codegen/riscv/machine/regalloc.rs:13-31`：

- 启用 eviction；
- eviction cascade 上限为 8；
- spill rewrite 最多 4 轮；
- 单个 interval 直接分配的 segment 上限是 512；
- callee-saved compaction 上限是 64 个 vreg、1024 个 segment、8192 个搜索节点。

主分配函数 `allocate_in_place` 在 `regalloc.rs:179-219`：

1. 先做 conservative copy coalescing；
2. 调用 `allocate_without_rewrite` 尝试直接分配；
3. 若还有 spilled interval，最多做 4 轮 spill rewrite；
4. 每轮 rewrite 后重新运行完整分配；
5. 统计 rewrite、reload、store 和 coalescing 数量。

`allocate_without_rewrite` 在 `regalloc.rs:221-376`。它先计算 liveness、估计 block frequency、构造 copy affinity、构造 allocation matrix，然后把每个非空 interval 放进 `BinaryHeap`。

### 块频率模型

`estimate_machine_block_frequency` 见 `regalloc.rs:1173-1197`。如果 block 数超过 2048，或 bounded CFG 构造失败，就使用全 1 的 uniform 权重，见 `regalloc.rs:1176-1182` 和 `regalloc.rs:1199-1207`。否则根据 Machine CFG 的 loop nesting depth 给 block 权重：

\[
weight(b)=10^{\min(depth(b),4)}
\]

源码在 `regalloc.rs:1209-1211`。这是启发式热点模型，不是 profile guided optimization。它只影响 spill priority，不证明某个变换合法。

### Spill priority

`regalloc_features` 计算：

- `length`：所有 segment 的指令跨度之和，至少为 1；
- `access_count`：use 数加 def 数；
- `weighted_access_count`：每个 use/def 所在 block 的权重之和；
- `segment_count`；
- `crosses_call`。

源码见 `regalloc.rs:1213-1231`。默认 spill cost model 给出：

\[
spillWeight(v)=\frac{weightedAccessCount(v)\times 1024}{length(v)}
\]

源码见 `regalloc.rs:136-146`。优先级比较顺序是：

1. `spill_weight` 大者优先；
2. `weighted_access_count` 大者优先；
3. `access_count` 大者优先；
4. `segment_count` 大者优先；
5. `crosses_call` 为真者优先；
6. `length` 短者优先。

源码见 `regalloc.rs:111-120`。这表达的成本模型是：在热循环中被频繁访问、生命周期相对短的值，放进寄存器的收益更高；很长但很少使用的值更适合溢出。

## 12.6 选择寄存器：合法性、复制亲和和 ABI 保留

对每个从堆中弹出的 interval，`allocate_without_rewrite` 先拒绝 segment 过多的 interval，见 `regalloc.rs:283-290`。否则调用 `choose_register`，见 `regalloc.rs:291-297`。

`choose_register` 遍历目标类别中的每个可分配物理寄存器，不排序，直接找最小 key。源码 `regalloc.rs:459-495` 的注释说明这是热路径优化：旧实现稳定排序会反复计算亲和成本；现在用线性扫描保持相同 total order。

候选寄存器必须先通过 `matrix.can_assign(interval, reg)`。合法候选再按下列 key 排序：

```text
(Reverse(copy_affinity_weight), reserved_for_overlapping_abi_affinity, register_rank)
```

含义：

- 已经满足复制关系的权重越高越好，见 `regalloc.rs:482-486`；
- 如果某个未分配但重叠的 ABI-affine interval 需要这个 ABI 寄存器，则当前无关 interval 避开，见 `regalloc.rs:661-688`；
- `register_rank` 先偏好 caller-saved，再按 target order，见 `regalloc.rs:497-505`。

复制亲和图由 `PseudoOpcode::Copy` 和 `PseudoOpcode::ParallelCopy` 建立，见 `regalloc.rs:550-572`。边分两类：

- vreg 到 vreg；
- vreg 到物理寄存器。

同一条 copy 多次出现会增加边权，见 `regalloc.rs:646-658`。物理寄存器亲和会沿 vreg copy component 传播，见 `regalloc.rs:575-601`。源码注释强调：传播只改变 tie-breaking，合法性仍由 allocation matrix 判断。

这部分常见答辩陷阱：

- 复制亲和不是 coalescing 证明。它只是分配时更倾向于同一物理寄存器。
- ABI-affine reservation 也不是硬约束。它只在不影响合法性和优先级的情况下保留 `a0/fa0` 等有调用约定意义的寄存器给相关值。
- 真正的硬约束仍是 matrix 中的 reserved、class、call、fixed 和 overlap 检查。

相关测试：

- `tests/mir_riscv.rs:4068-4103` 验证简单整数值优先拿 `a0`，体现 target order 和 caller-saved 偏好。
- `tests/mir_riscv.rs:4249` 开始的测试覆盖 ABI affinity reservation。

## 12.7 严格优先级驱逐和级联上限

如果没有直接可用的物理寄存器，并且 eviction 启用、函数 vreg 数不超过 4096，分配器尝试驱逐，见 `regalloc.rs:299-331`。

驱逐流程 `try_evict_and_assign` 在 `regalloc.rs:378-431`：

1. 若当前 queue item 的 cascade 达到 8，返回 `CascadeLimit`。
2. 遍历该 class 的所有物理寄存器。
3. 对每个物理寄存器调用 `matrix.interferences(interval, reg)`。
4. 如果冲突列表为空，这不是驱逐候选。
5. `collect_evictable_vregs` 判断冲突是否全是可驱逐的 assigned vreg。
6. 候选按“驱逐数量更少、register_rank 更好”排序。
7. 选中后先 `unassign` 被驱逐 vreg，再分配当前 interval，被驱逐者带 `cascade+1` 回到优先级堆。

“可驱逐”的定义非常严格。`collect_evictable_vregs` 在 `regalloc.rs:1106-1135` 只接受 `AssignedVReg` 冲突；遇到 fixed use/def、caller-saved across call、reserved reg 或 wrong class 立刻拒绝。`occupant_can_be_evicted` 在 `regalloc.rs:1137-1146` 要求当前 interval 的 priority 严格大于 occupant 的 priority。

数学模型可以写成：

\[
evict(v,o) \iff priority(v) > priority(o)
\]

驱逐不会为了平局改变结果，也不会跨过 target reserved register、fixed use/def、跨调用的 caller-saved 冲突或寄存器类别不匹配等硬冲突。ABI-affine reservation 只参与候选排序，不是这里的硬禁止条件。这样做牺牲了一些可能成功的复杂重排，换来确定、可解释和有上界的编译时间。

失败模式：

- `EvictionCascadeLimit`：级联深度达到 8。
- `FixedRegisterInterference`：所有失败候选中出现 fixed use/def 或跨调用 caller-saved 等硬冲突，见 `regalloc.rs:433-456`。
- `RegisterClassExhausted`：没有足够合法颜色或 interval segment 超过 512。

这些原因进入 `MachineSplitPlan`，但当前不会生成真正的 split plan 执行器；后续只进入 spill rewrite。

## 12.8 Conservative copy coalescing：分配前合并虚拟寄存器

`allocate_in_place` 的第一步是 `coalesce_machine_copies(function)`，见 `regalloc.rs:181-187`。源码在 `src/codegen/riscv/machine/coalesce.rs`。

该 pass 不是任意复制删除。它使用当前 liveness 和 union-find 合并 copy 两端，前提是合并后不会让 live segment 重叠，也不会跨类别或跨类型破坏 spill 宽度。

普通 copy 的接受条件：

- 函数 vreg 数不超过 4096，见 `coalesce.rs:22-25`；
- copy 是没有 implicit use/def 的 `PseudoOpcode::Copy`，见 `coalesce.rs:475-512`；
- 源和目标类别相同，见 `coalesce.rs:66-68`；
- 两个 union-find component 内所有成员都是 single-def，见 `coalesce.rs:48-49`、`coalesce.rs:457-472`；
- 合并后的 segment set 不重叠，见 `coalesce.rs:66-70`、`coalesce.rs:585-592`。

特殊的 split backedge loop carrier copy 允许非普通 single-def 形状，但它有自己的 CFG 和路径证明：

- copy block 必须是只含 copy 前缀和 `jal zero, header` 的 latch；
- header 支配 latch；
- bounded natural loop 不超过 32 blocks；
- loop 内不能有 call；
- 唯一 preheader 和唯一 in-loop latch 必须成立；
- 多定义 source web 必须在忽略回边后的每条 acyclic path 上恰好定义一次，且退出使用被限制在安全位置。

源码见 `coalesce.rs:115-201`、`coalesce.rs:203-303`、`coalesce.rs:308-426`。

图改写：

1. union-find 把可合并的 vreg component 归到较小 root，见 `coalesce.rs:674-703`。
2. `rewrite_coalesced_vregs` 把所有 operand 中的 vreg 改成 root，见 `coalesce.rs:612-645`。
3. trivial copy 和 trivial parallel copy pair 被删除，见 `coalesce.rs:648-671`。
4. copy-only backedge 合并后可能留下只跳转的 edge block，`thread_trivial_jump_targets` 更新 branch target，见 `coalesce.rs:529-571`。

收益是减少 copy 指令，缩短 backedge 上每轮一次的移动，同时降低分配时复制亲和无法满足的概率。拒绝条件很保守：只要源/目标 live segment 重叠、类型不同、路径证明不封闭或 bounded CFG 不成立，就不合并。

## 12.9 溢出重写：当前实现的真实边界

当 `allocate_without_rewrite` 返回 spilled interval，`allocate_in_place` 最多进入 4 轮 `rewrite_machine_spills`，见 `regalloc.rs:194-213`。

`rewrite_machine_spills` 做的是局部 use/def 重写：

1. 为每个 spilled vreg 新建一个 frame object，名字为 `spill_v{raw}`，见 `spill.rs:20-35`。
2. 遍历每个 block 的每条指令，跳过已经存在的 `SpillLoad`/`SpillStore`，见 `spill.rs:44-88`。
3. 对每个显式 operand，根据 opcode operand role 判断是 use 还是 def，见 `spill.rs:90-103`。
4. Use：创建同类型同类别 reload vreg，在原指令前插入 `PseudoOpcode::SpillLoad reload, frame`，并把 operand 改成 reload，见 `spill.rs:103-115`。
5. Def：创建同类型同类别 spill_def vreg，把原 def operand 改成 spill_def，并在原指令后插入 `PseudoOpcode::SpillStore spill_def, frame`，见 `spill.rs:116-135`。
6. 新 vreg 的类型和类别从源 vreg declaration 复制，见 `spill.rs:138-155`。
7. 栈槽大小由 MIR 类型决定：`i32/f32` 为 4 字节，pointer/void/unknown 为 8 字节，对齐最多 8，见 `spill.rs:158-168`。

这不是：

- 重物化：不会用原来的常量或地址计算重建值；
- 真实 live range splitting：不会在 CFG 边界生成子 interval 和 copy；
- 调用边界切分：不会把跨调用长 interval 专门拆开以便使用 caller-saved；
- 溢出转发：连续 use/def 不会复用刚加载的临时值；
- 栈槽复用：每个 spilled vreg 一次 rewrite 创建自己的 frame object。

数学上，它把一个寄存器值 \(v\) 的每次读取替换为从栈槽 \(S_v\) 加载，把每次定义替换为先定义短生命周期临时值 \(v'\)，再把 \(v'\) 存入 \(S_v\)。只要 spill load/store 自身按类型宽度正确发射，且后续重新分配新短 vreg 成功，原来的值流被保存在内存中。

测试证据：

- `tests/mir_riscv.rs:4062-4065` 验证强制 spill 会插入 1 个 load、1 个 store 和 1 个 frame slot。
- `tests/mir_riscv.rs:2039-2045` 验证 pointer 类型 spill slot 宽度为 8 字节。

## 12.10 分配后 callee-saved compaction：有界 DSATUR 子问题

如果一轮分配没有 spill，`allocate_without_rewrite` 调用 `compact_callee_saved_assignments`，见 `regalloc.rs:356-368`。这是当前唯一明确构造冲突图并做图着色搜索的地方。

目标很窄：在已经合法的分配结果上，尝试减少函数实际使用的 callee-saved 物理寄存器数量。减少一个 `s` 或 `fs` 寄存器通常可以删除一条 prologue store、一条 epilogue load，有时还能让 frame size 少 16 字节。源码注释在 `regalloc.rs:733-738` 写明了这个收益模型。

准入条件：

- 只处理 Int 和 Float 两类，见 `regalloc.rs:746`；
- 如果 liveness 中存在 fixed callee-saved use/def，跳过该类，见 `regalloc.rs:747-749`、`regalloc.rs:871-881`；
- 只处理当前已经分到 callee-saved 的 vreg，见 `regalloc.rs:750-756`；
- vreg 数量必须在 2 到 64 之间，见 `regalloc.rs:757-759`；
- segment 总数最多 1024，见 `regalloc.rs:760-770`；
- 搜索节点总上限 8192，见 `regalloc.rs:781-787`、`regalloc.rs:809-813`。

构图：

- 顶点是当前使用 callee-saved 寄存器的 vreg；
- 若两个 interval segment 重叠，就在两个顶点之间加边，见 `regalloc.rs:921-933`；
- palette 是“当前 save-set 删除一个 callee-saved 寄存器后的剩余颜色”，不会引入新的 callee-saved 颜色，见 `regalloc.rs:790-806`；
- allowed matrix 由空 allocation matrix 检查每个 interval 能否使用每个颜色，见 `regalloc.rs:935-944`；
- preferred color 是原分配中该 vreg 的颜色，见 `regalloc.rs:945-952`。

搜索算法：

1. `greedy_clique_lower_bound` 用按度数贪心构造的 clique 给出下界；如果颜色数小于下界，直接拒绝，见 `regalloc.rs:962-966`、`regalloc.rs:983-996`。
2. `select_dsat_vertex` 选择未着色顶点中饱和度最高者，平局按 degree，再按稳定索引，见 `regalloc.rs:1064-1086`。
3. `search_dsat_coloring` 先试 preferred color，再试其他颜色；颜色必须 allowed 且不等于邻居颜色，见 `regalloc.rs:1005-1062`。
4. 找到候选后重新用 full allocation matrix 验证，并要求不破坏原来已经满足的 copy affinity edge，见 `regalloc.rs:818-825`、`regalloc.rs:894-903`。

这不是整个函数的图着色寄存器分配。它只在“已经 spill-free 且规模很小”的 save-set 上做 recolor，而且必须保持 allocation matrix 合法。

测试证据：

- `tests/mir_riscv.rs:4105-4224` 构造一个 greedy 会开 5 个 callee-saved、但 4 色可行的干涉图，验证 compaction 删除 1 个 save reg、搜索节点不超过 8192，并用独立 allocation matrix 复验最终 assignment。
- `tests/mir_riscv.rs:4226-4247` 在固定 `s1` 的情况下验证 compaction 被跳过。
- `src/codegen/riscv/machine/regalloc.rs:1253` 起的单元测试验证 compaction 不能破坏已经满足的 copy affinity edge。

## 12.11 栈帧布局和 frame operand 终结

栈帧源码在 `src/codegen/riscv/machine/frame.rs`，汇编发射在 `src/codegen/riscv/machine/emit.rs`。

`layout_machine_frame` 根据三个部分计算 frame layout，见 `frame.rs:56-85`：

1. 初始保留 16 字节，给 `ra` 和 `s0` 固定区域。
2. 每个实际使用的 callee-saved 寄存器占 8 字节，并记录到 int/float saved offsets。
3. 每个 `MachineFrameObject` 按自身 align 放入 frame，大小至少 1 字节并按 align 对齐。
4. outgoing stack argument area 按 16 字节对齐。
5. 最终 `frame_size` 也按 16 字节对齐。

用公式表示：

\[
frameSize = align_{16}(16 + 8\cdot savedRegs + frameObjects + align_{16}(outgoingArgs))
\]

实际实现中 frame object 的对齐逐个累加，所以不是简单把所有对象大小相加；解释时应以 `frame.rs:71-80` 为准。

`finalize_machine_frame_operands` 在寄存器分配后运行，见 `frame.rs:87-121`：

- 对 RV load/store，如果第三个 operand 仍是 `FrameIndex`，并且最终偏移落在 `[-2048, 2047]`，就直接替换成立即数 offset，见 `frame.rs:135-147`。
- 对 `PseudoOpcode::FrameAddress`，如果 destination 已是物理寄存器、无 implicit use/def、offset 可编码，就改成 `addi dst, s0, offset`，见 `frame.rs:151-171`。

这样可以让后调度物理 identity fold 在 Machine IR 上删除不必要的地址物化，而不用解析最终汇编。这个 stage 的统计由 `STARLIGHT_MACHINE_COMBINE_STATS` 中的 `frame_operands_resolved` 打印，见 `src/codegen/riscv/lib.rs:504-513`。

## 12.12 Prologue、epilogue 和 shrink wrapping

`emit_machine_function` 先收集实际使用的 callee-saved 寄存器，再 layout frame，判断是否需要 frame，见 `src/codegen/riscv/machine/emit.rs:28-45`。需要 frame 的条件是：

- 函数有 call；
- 有 frame object；
- 使用了 callee-saved 寄存器；
- 有 outgoing stack args；
- 使用 frame pointer。

入口式 frame 时，函数标签后立即发射 prologue；所有返回都跳到统一 epilogue，见 `emit.rs:46-114`。

prologue 在 `emit.rs:159-172`：

1. 调整 `sp`；
2. 有 call 时保存 `ra`；
3. 保存 `s0`；
4. 设置 `s0 = sp + frame_size`；
5. 保存其他 int callee-saved；
6. 保存 float callee-saved。

epilogue 在 `emit.rs:174-186`，按相反方向恢复 float/int callee-saved、`ra`、`s0`，最后恢复 `sp`。

### Shrink wrapping 的识别和拒绝

`plan_machine_frame` 试图把 prologue 放到支配所有 frame-requiring 操作的最深 block，并让不需要 frame 的早返回直接返回。源码见 `frame.rs:197-257`。

候选条件：

- block 数不超过 256，见 `frame.rs:54` 和 `frame.rs:199-201`；
- Machine CFG 能构造成功，见 `frame.rs:203-205`；
- reachable 区域不能有原始间接退出 `jalr`，见 `frame.rs:206-215`；
- unreachable block 不能需要 frame，见 `frame.rs:216-222`；
- 找到所有 frame-requiring block 的 deepest common dominator，且不是 entry，见 `frame.rs:223-232`；
- `framed_blocks` 是 prologue block 支配的 block 集合，且必须覆盖所有 required block，见 `frame.rs:234-240`；
- framed region 必须封闭：不能从 framed region 跳出到 unframed block，也不能从 framed predecessor 回到 prologue block，见 `frame.rs:304-317`；
- 必须存在 direct return blocks，见 `frame.rs:244-250`。

`block_requires_frame` 的判定很保守：call、FrameIndex、虚拟寄存器、`sp/s0/callee-saved` 显式或隐式 operand 都算需要 frame，见 `frame.rs:277-302`。这保证 shrink wrapping 不会把已经使用 frame/callee-saved 状态的路径错误分类为 unframed。

测试证据：

- `tests/mir_riscv.rs:5740-5748` 共享 return 可同时从 framed/unframed 路径到达时拒绝 shrink wrapping。
- `tests/mir_riscv.rs:5751-5840` sparse switch edge 可以绕过 gate 到 framed return 时拒绝。
- `tests/mir_riscv.rs:5843-5898` guard 前已经改写 callee-saved 状态时拒绝。
- `tests/mir_riscv.rs:5901-5955` framed region 内存在 `jalr` 间接退出时拒绝。

## 12.13 与机器级优化的关系：真实 RA gate

机器级 loop/global-address 优化会延长某些 live range，可能减少循环内指令，也可能增加 spill、callee-saved save/restore 或 frame size。StarLight 的做法是：候选变换先生成 Machine IR，再把候选和基线都跑 schedule、verifier 和 GreedyRA，用真实分配结果决定是否接受。

典型准入检查在 `src/codegen/riscv/lib.rs:554-564`：

```text
candidate.spilled.len() <= baseline.spilled.len()
candidate.stats.spilled <= baseline.stats.spilled
candidate.stats.rewrite_rounds <= baseline.stats.rewrite_rounds
candidate.stats.reloads_inserted <= baseline.stats.reloads_inserted
candidate.stats.spill_stores_inserted <= baseline.stats.spill_stores_inserted
candidate.split_plans.len() <= baseline.split_plans.len()
```

随后还会把候选和基线都应用物理寄存器，比较 callee-saved 数量和 frame size，见 `lib.rs:609-640`。全局地址 sharing 也用同一思想，见 `lib.rs:530-552`。

答辩时可以这样解释：MIR 或 Machine 级形状证明只回答“语义能不能改”；寄存器分配 gate 回答“在当前 RV64GC 资源约束下会不会得不偿失”。特别是除法强度削弱、loop cursor 消除、global anchor sharing 这些变换，动态指令减少并不自动等于更快；若它们把额外值跨循环或跨调用保持 live，GreedyRA 可能新增 spill 或 save/restore，源码会回滚。

## 12.14 Verifier、诊断和复现实验

正确性边界：

- 分配前 `verify_machine_function` 检查 Machine IR 的 opcode operand role、寄存器类别、fixed/implicit 约束和基本结构，调用点见 `src/codegen/riscv/lib.rs:321-325`。
- 分配后再 verifier，调用点见 `src/codegen/riscv/lib.rs:515-519`。
- allocation matrix 是分配过程的 legality oracle，最终 compaction 也用它复验，见 `regalloc.rs:894-903`。
- 如果 `allocation.spilled` 非空，后端停止并返回错误，见 `src/codegen/riscv/lib.rs:453-459`。

常用环境变量：

- `STARLIGHT_MACHINE_GREEDY_TRACE=1`：打印 coalesce、liveness、block-frequency、copy-affinity、allocation-matrix、queue、allocate loop、rewrite-spills 等阶段耗时，见 `regalloc.rs:179-240`、`regalloc.rs:508-523`。
- `STARLIGHT_MACHINE_GREEDY_DUMP=1`：打印 Machine IR 和最终 `%vreg -> phys` assignment，见 `src/codegen/riscv/lib.rs:431-437`。
- `STARLIGHT_MACHINE_GREEDY_STATS=1`：打印 allocated、spilled、rewrites、reloads、stores、coalesced、callee_saved_removed、callee_saved_recolored、callee_saved_search_nodes，见 `src/codegen/riscv/lib.rs:438-451`。
- `STARLIGHT_MACHINE_STAGE_STATS=1`：打印 lower、combine、verify-before-ra、greedy-ra、apply-registers、schedule、verify-after-ra、emit 等阶段的耗时和规模，见 `src/codegen/riscv/lib.rs:38-47`、`src/codegen/riscv/lib.rs:669-688`。

建议验证命令：

```sh
cargo test --test machine_liveness
cargo test --test mir_riscv greedy_allocator_compacts_callee_saved_interference_graph
cargo test --test mir_riscv greedy_allocator_prefers_compact_caller_saved_registers
STARLIGHT_MACHINE_GREEDY_STATS=1 \
  target/debug/compiler Test_Cases/functional/00_main.sy -S -O1 --verify-each \
  -o /tmp/00_main.s
```

若要回答“为什么某个机器优化被回滚”，再加：

```sh
STARLIGHT_MACHINE_STAGE_STATS=1 STARLIGHT_MACHINE_LOOP_STATS=1 \
  target/debug/compiler Test_Cases/functional/00_main.sy -S -O1 --verify-each \
  -o /tmp/00_main.s
```

## 12.15 现场问答检查表

评委问到寄存器分配时，按下面顺序答：

1. 输入是 `MachineFunction`，虚拟寄存器已有类别和类型，调用约定已通过 pseudo call、fixed/implicit use/def 和 physical ABI operand 表达。
2. 先用 block liveness 方程求 `LiveIn/LiveOut`，再用 Early/Late slot 建带空洞 interval。
3. 分配器不构完整冲突图；它用 allocation matrix 按物理寄存器查询冲突。
4. 优先级由热度加权 use/def、interval 长度、segment 数和跨调用决定。
5. 选择寄存器时先过 legality，再用 copy affinity、ABI-affine reservation 和 target order 做 tie-breaking。
6. 驱逐只允许严格更高优先级 interval 驱逐已分配 interval，最多 8 级；硬冲突不能驱逐。
7. 溢出当前是按每个 spilled vreg 建栈槽，并在每个 use/def 周围插入 spill load/store，最多 4 轮。
8. 分配成功后才做小规模 callee-saved DSATUR recoloring，目标是减少 save-set，不是主寄存器分配算法。
9. `apply_machine_register_assignments` 只替换 operand，后面还要物理 copy fold、调度、frame operand 终结和 verifier。
10. 栈帧按 saved regs、frame objects、outgoing args 和 16 字节对齐布局；shrink wrapping 只在 framed region 封闭且 CFG 明确时接受。

不能说的内容：

- 不能说主分配器是图着色；
- 不能说主分配器是线性扫描；
- 不能说有重物化或 live range splitting；
- 不能说跨调用值会自动保存 caller-saved；
- 不能说 MachineSplitPlan 已经执行切分；
- 不能说栈槽会复用；
- 不能只用“32 个寄存器”解释可分配资源。
