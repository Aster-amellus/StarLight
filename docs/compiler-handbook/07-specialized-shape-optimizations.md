# 特殊形状优化

本章讲的“特殊”不是指测试样例特殊，也不是指按函数名、变量名或源代码文本硬编码。这里的特殊只表示候选形状很窄：必须能从 MIR 的控制流图、表达式、循环结构、递归结构、别名事实、仿射访问、依赖求解或函数效果摘要中证明出来。形状不满足、分析返回未知、预算超过上限时，pass 必须拒绝。

本章覆盖九个生产 pass：

另一个窄形状 pass `loop-overwrite-elimination` 因位于 O1 早期规范化前奏、并与通用标量清理紧邻，集中放在第04章展开；它仍属于“特殊循环形状”，可从第14章索引反查。

| pass | 主要位置 | 优化类型 |
| --- | --- | --- |
| `bounded-power-ladder-reduction` | O1 顶层 `ipo_cleanup`，在第一次 `small-function-inlining` 前 | 完整返回阶梯闭式化 |
| `structural-recursion-elimination` | O1 顶层 `ipo_cleanup`，在尾递归和自递归内联之间 | 结构递归改写为显式迭代 |
| `recursive-guard-partial-inlining` | O1 顶层 `loop_pipeline`，晚期 `loop-simplify` 后 | 递归入口 guard 的部分内联 |
| `loop-repeat-overwrite-elimination` | O1 顶层，第一次 `scalar-cleanup` 后、memory cleanup 前 | 重复完整覆盖只执行最后一轮 |
| `loop-stencil-interior-versioning` | `loop-optimizer` 嵌套流水线中，域划分后、branch/jam 前 | stencil 边界检查与内部域分离 |
| `loop-branch-reduction-jam` | `loop-optimizer` 嵌套流水线中，stencil 后 | 分支控制整数归约的 lane 合并 |
| `loop-unroll-and-jam` | `loop-optimizer` 嵌套流水线中，branch jam 后 | 相邻外层 lane 展开并融合 |
| `loop-branchless-reduction` | `loop-optimizer` 嵌套流水线中，unroll-and-jam 后 | 小条件归约转固定 mask 链 |
| `loop-bitwise-digit-reduction` | O1 顶层 `loop_pipeline`，`loop-optimizer` 后、晚期内联前 | 按位 digit loop 或重复 2 的幂除法 loop 闭式化 |

源码入口集中在：

- `src/mir/passes/pipeline.rs`
- `src/mir/passes/loop_group.rs`
- `src/mir/passes/ipo/bounded_power_ladder.rs`
- `src/mir/passes/ipo/structural_recursion.rs`
- `src/mir/passes/ipo/inlining.rs`
- `src/mir/passes/loop/repeat_overwrite.rs`
- `src/mir/passes/loop/stencil_interior_versioning.rs`
- `src/mir/passes/loop/branch_reduction_jam.rs`
- `src/mir/passes/loop/unroll_and_jam.rs`
- `src/mir/passes/loop/branchless_reduction.rs`
- `src/mir/passes/loop/bitwise_digit_reduction.rs`
- `src/mir/core/lane_schedule.rs`
- `src/mir/core/liveness.rs`
- `src/mir/analysis/affine.rs`

## 1. 共同证明框架

这些 pass 的共同模式是：

1. 先用便宜的结构过滤器找候选；
2. 再构造必要分析；
3. 把候选转成一个小的数学模型；
4. 证明原控制流图和新控制流图在可观察结果上等价；
5. 用本地预算拒绝明显会膨胀的图；
6. 改写后返回 `ChangeSet`，让 pass manager 丢弃失效分析。

可以把原程序片段看成状态转移：

\[
S_{k+1}=F(S_k), \quad 0 \le k < N
\]

特殊优化只有在能构造闭式、分段域或等价的分组调度时才改写：

\[
S_N = F^N(S_0)
\]

或者把一个迭代域 \(D\) 切成互不重叠的部分：

\[
D = D_{fast} \cup D_{slow}, \quad D_{fast}\cap D_{slow}=\varnothing
\]

其中 slow 路径通常保留原控制流，用来保证边界、零次执行和分析未知时的语义。

### 1.1 不能作为候选条件的东西

这些 pass 不允许使用：

- 测试文件名；
- 函数名；
- 源代码变量名；
- 某个 benchmark 的固定输入；
- “看起来像某题”的文本形状；
- 性能测量结果作为合法性前提。

性能证据只影响“这个优化是否值得做”和“本地预算是否合理”。合法性必须来自编译器内部事实。

### 1.2 常用分析和图结构

| 分析或结构 | 在本章中的作用 |
| --- | --- |
| 控制流图 | 证明基本块、边、前置块、回边、退出块和唯一 latch 的形状 |
| 支配树 | 证明 guard 支配调用或循环体，证明 preheader 支配 header，证明完成写入支配后续读写 |
| 自然循环和循环嵌套森林 | 找 innermost loop、父子循环、两层或四层严格 nest |
| 标量块传递 | 把一个基本块中的临时赋值折成表达式方程，避免依赖临时名和语句顺序 |
| 标量区域传递 | 描述小的条件区域、短路谓词和条件加法归约 |
| 标量演化 | 识别 counted loop、单位步长、常量 trip count、归纳变量关系 |
| 仿射解析和仿射足迹 | 把数组下标建模为归纳变量的线性函数 |
| 依赖求解 | 证明分组 lane、点式更新或 stencil 快路径之间没有读写、写读、写写冲突 |
| 别名事实和对象事实 | 证明访问的是同一对象、不同对象或静态对象尺寸 |
| 函数效果摘要 | 证明递归函数纯、调用不会引入未知可观察效果 |
| 活跃性和寄存器压力 | 给递归帧、lane 合并、mask 改写设置本地压力门槛 |

分析结果返回未知时，当前实现一般选择拒绝，而不是假设安全。

## 2. `bounded-power-ladder-reduction`

实现文件：`src/mir/passes/ipo/bounded_power_ladder.rs`。
测试文件：`tests/mir_bounded_power_ladder.rs`。

### 2.1 识别条件

这个 pass 识别完整的返回阶梯：

```text
if n == 1 { return x * 2^1 或 x / 2^1; }
if n == 2 { return x * 2^2 或 x / 2^2; }
...
if n == K { return x * 2^K 或 x / 2^K; }
return x;
```

当前实现要求：

- 函数返回 `i32`；
- 入口块就是 `n == 1` 的测试块；
- 每个测试块都是 `SwitchBool`；
- case 必须从 `1` 连续递增到 `K`；
- 每个 true arm 直接 `return`；
- true arm 的返回表达式必须全部是同一种操作：乘以 \(2^i\)，或者有符号除以 \(2^i\)；
- default arm 返回原始 `x`；
- `x` 和 `n` 都是参数，且不是同一个 local；
- `K` 至少为 4，至多为 30，且必须是 2 的幂；
- 所有基本块都必须属于这个 ladder，不能有额外副作用块或残余控制流。

`ScalarBlockTransfer` 把测试块和返回块里的临时值折成表达式，因此候选不依赖某个临时变量名，也不要求比较表达式用固定语句顺序写出来。

### 2.2 数学模型

原函数计算分段函数：

\[
f(x,n)=
\begin{cases}
x \cdot 2^n, & 1\le n\le K \text{ 且 ladder 是乘法型} \\
\operatorname{trunc}(x / 2^n), & 1\le n\le K \text{ 且 ladder 是有符号除法型} \\
x, & \text{otherwise}
\end{cases}
\]

因为 case 集合完整且从 1 到 \(K\) 连续，控制流的分支链等价于一个范围测试。实现使用：

\[
((n-1) \gg \log_2 K) == 0
\]

当 \(K\) 是 2 的幂时，这个条件精确表示 \(n\in[1,K]\)。`n=0`、负数和 `n>K` 都会进入 default 路径。

乘法型用 `x << n`。除法型调用 `signed_pow2_quotient_statements` 生成带 bias 的有符号 2 的幂除法，保留 SysY `i32` 除法向零截断语义。

### 2.3 图改写

改写前是 \(K\) 个测试块、\(K\) 个返回块和 1 个 default 返回块组成的线性 false 链。

改写后只保留 3 个块：

```text
guard:
  offset = n - 1
  bucket = offset >> log2(K)
  in_range = bucket == 0
  switch in_range ? fast : default

fast:
  result = x << n
  或 result = signed_div_pow2(x, n)
  return result

default:
  return x
```

实现会重建 `function.locals` 和 `function.blocks`，只保留参数和新临时值。因此它返回 `ChangeSet::cfg().union(ChangeSet::locals())`。

### 2.4 效果与拒绝

效果是把最多 30 层相关分支和返回 arm 变成一次范围判断加一次运算。收益来自：

- 少执行比较和分支；
- 内联前消除大 ladder，避免把 ladder 复制进多个调用点；
- 为后续常量折叠和机器级移位/除法降低提供更简单的形状。

主要拒绝 counter：

- `rejected_control_shape`：不是线性 `SwitchBool` 测试链；
- `rejected_case_sequence`：case 不从 1 连续递增，或使用的 `n` 不一致；
- `rejected_return_arm`：返回表达式不是同一个 `x` 的 `* 2^i` 或 `/ 2^i`；
- `rejected_default_value`：default 不返回 `x`；
- `rejected_case_count`：case 数太少、太多或不是 2 的幂；
- `rejected_incomplete_cfg`：存在 ladder 外基本块。

## 3. `structural-recursion-elimination`

实现文件：`src/mir/passes/ipo/structural_recursion.rs`。
测试集中在：`tests/mir_passes.rs` 中 `structural_recursion_elim_*`。

### 3.1 识别条件

这个 pass 只处理很小的、纯的、单自递归调用函数。主要条件：

- 函数返回 `i32`；
- 至少一个参数，所有参数都是普通 `i32`；
- 只有一个非尾递归 self call；
- self call 参数个数与函数参数一致；
- 函数块数不超过 16，语句数不超过 96；
- 函数内没有 object local；
- 所有 return 都返回 `i32` 值；
- 函数效果分析证明该函数是 pure；
- 调用图中不存在从其他函数绕回自身的递归重入；
- 参数没有被重新定义，地址没有被取走；
- 递归 call 的一个参数必须是某个 rank 参数除以常量 \(C\)，且 \(C\ge 2\)，其他参数保持不变；
- 有一个支配 self call 的 guard，能证明进入递归调用时 rank 非零；
- self call 的返回目的地必须是普通 `i32` local；
- call target 处 live-in、需要跨递归保存的 frame locals 必须都是普通未取址 `i32`，数量不超过 4；
- 外部调用频率必须足够：至少两个外部调用点，或存在循环内调用点。

预过滤先用 `RecursiveRegionSummary::analyze` 判断是否可能是单 self call 结构，避免对普通函数构造全程序效果分析和调用图。

### 3.2 数学模型

设 rank 参数为 \(r\)，递归调用把 \(r\) 变成：

\[
r' = \operatorname{trunc}(r/C), \quad C\ge 2
\]

对任意 `i32`，最长的非零下降链来自 `i32::MIN`。源码注释给出上界：对所有正 \(C\ge2\)，最多 32 个非零 activation。于是递归深度数组大小固定为 32。

原递归可以写成：

\[
\text{call}(S) =
\begin{cases}
B(S), & r = 0 \text{ 或 guard 选择 base} \\
G(S,\text{call}(T(S))), & r \ne 0
\end{cases}
\]

其中 \(T\) 是参数转移，\(G\) 是递归返回后使用保存在调用点之后 live-in 变量的后续计算。改写把递归下降阶段和回升阶段拆成两个显式循环式过程：

1. 下降阶段：保存需要跨调用恢复的 local，把参数替换为 \(T(S)\)，`depth += 1`，跳回原入口；
2. 回升阶段：`depth -= 1`，从 frame 数组恢复 locals，把递归返回值写入原 call destination，跳到原 call target。

由于每次递归前 guard 已证明 rank 非零，且 rank 按 `/ C` 下降，固定深度数组覆盖所有可能 activation。

### 3.3 图改写

改写新增四个块：

- `prologue`：初始化 `depth = 0`，跳到原入口；
- `unwind`：判断 `depth != 0`；
- `restore`：恢复一层 frame local，把 `return_value` 写到原 call destination，跳到原 call target；
- `final_return`：返回最终 `return_value`。

同时：

- 原入口变成 `prologue`；
- 原 self call 块末尾不再 `Call` 自身，而是保存 live frame locals、暂存新参数、`depth += 1`、写回参数、跳回旧入口；
- 每个原 `Return(Some(v))` 都先写 `return_value = v`，再跳到 `unwind`；
- 为每个需要保存的 live scalar 创建长度为 32 的 compiler frame array。

控制流图从调用栈隐式图变成显式状态机。新增 compiler frame 是内存对象，所以 pass 返回 `ChangeSet::cfg().union(ChangeSet::locals()).union(ChangeSet::memory())`。

### 3.4 效果与拒绝

效果是去掉重复 call/return、参数传递、递归栈帧开销，让后续 MIR、SSA、LIR 和 Machine 能看到显式循环式控制流和标量状态。

主要拒绝 counter：

- `rejected_shape`：不是小型单非尾 self call 函数；
- `rejected_effect`：函数不是 pure；
- `rejected_reentry`：调用图存在间接递归重入；
- `rejected_ranking`：没有唯一 `/ C` rank 参数；
- `rejected_termination`：没有支配 self call 的非零 guard；
- `rejected_state`：参数、返回目的地或 frame state 不可安全保存；
- `rejected_pressure`：需要保存的 live frame locals 超过 4；
- `rejected_profitability`：没有足够外部调用频率或循环调用证据。

## 4. `recursive-guard-partial-inlining`

实现文件：`src/mir/passes/ipo/inlining.rs`，结构名 `InlineRecursiveGuards`。
测试集中在：`tests/mir_passes.rs` 中 `inline_recursive_guards_*`，以及 `tests/mir_value_specialization.rs` 中和 late domain partition 的组合测试。

### 4.1 识别条件

这个 pass 不完整内联递归函数。它只复制递归函数入口处很小的 base guard，让调用点能先绕过明显的 base case，再保留原递归调用作为 slow path。

候选必须满足：

- 当前函数中存在直接 self-recursive call site；
- 完整自递归内联不已经被认为划算，否则交给 `self-recursive-inlining`；
- callee 入口前最多 2 个 guard block；
- guard 前缀最多 8 条语句；
- guard 语句只能是纯、便宜的 `i32` 局部计算、比较、位运算、加减、移位等；
- guard 不能包含乘法、除法、取余、浮点、cast、load、address-of 或副作用；
- guard 的操作数必须来自参数、前面已知 local 或小立即数；
- 每个 guard 的一侧必须直接 return base value，另一侧继续进入 body；
- 调用点还没有已有 guard wrapper；
- 调用点在一个可证明的 counted loop 中 must execute；
- counted loop 必须有唯一 latch、只有 canonical header exit；
- body entry 到该 loop 之间不能先 return；
- SCEV 能证明 loop 至少重复 2 次调用；
- 最多处理 2 个 call site；
- 参数数、增加块数、增加 local 数和增加语句数都在固定预算内。

### 4.2 数学和成本模型

设递归入口的 base guard 为：

\[
\text{if } P(a_0,\ldots,a_m) \text{ then return } B \text{ else continue}
\]

原调用点每次都执行：

\[
\text{call } f(args)
\]

改写后执行：

\[
\text{if } P(args) \text{ then } destination=B \text{ else call } f(args)
\]

如果调用点在 must-execute counted loop 内，并且每个非 base activation 都会执行该 loop \(R\) 次，则每个内部节点至少产生 \(R-1\) 个 base leaf 机会。实现用保守式子比较 saved call edges 和 guard cost：

\[
2\cdot(R-1) > \text{parameter freezing cost}+\text{guard branches}+\text{guard statement cost}
\]

源码中每条 cheap guard rvalue 按 4 条机器指令估价，这是本地固定预算，不是全局性能模型。

### 4.3 图改写

对每个入选 call site：

- 在 call 前复制入口 guard 计算；
- 为参数和 guard 临时值创建新的 local，避免和原函数 local 冲突；
- guard 命中 base case 时，把 base return value 写入原 call destination，然后跳到原 call target；
- guard 不命中时，继续走原递归 call；
- 原递归函数不被删除，slow path 完整保留。

这是一种局部 CFG 扩展，不改变被调递归函数本身的语义。返回 `ChangeSet::cfg().union(ChangeSet::locals())`。

### 4.4 效果与拒绝

效果是减少高频递归树中的 base-case call/return，特别是入口 guard 很便宜、call site 在固定 trip loop 内 must execute 的情况。

主要统计字段：

- `changed_functions`
- `inlined_guards`
- `rejected_profitable_full_inline`
- `rejected_repeated_call_proof`
- `rejected_growth`
- `rejected_shape`

典型拒绝包括：guard 前缀有副作用、guard 常量需要物化、loop trip 不能证明、loop 不是每条 non-base path 必经、归纳变量取址、参数过多或增长预算超限。

## 5. `loop-repeat-overwrite-elimination`

实现文件：`src/mir/passes/loop/repeat_overwrite.rs`。
测试文件：`tests/mir_repeat_overwrite.rs`。

### 5.1 识别条件

这个 pass 处理外层 counted loop 的每次迭代都先完整重建一个矩形内存区域，而后续使用只依赖本轮重建结果的形状。

外层 repeat loop 要求：

- canonical `LoopSimplifyForm`；
- forward `<` counted loop；
- start 和 end 是常量；
- step 为 1；
- trip count 至少 3；
- preheader 中有唯一的 induction 常量 seed；
- seed 之后不能读取 induction；
- induction 只有控制用途且地址没有被取走；
- loop region 只有 header exit；
- 只有一个符合要求的候选会在一次旧 analysis snapshot 下改写。

内部 reset region 要求：

- 外层 body 中有一个完美嵌套 reset nest；
- rank 最多 6；
- 每层从 0 开始；
- 每层上界是常量或稳定 local；
- 最内层 body/latch 中只有一个内存 write；
- 写入的对象、元素类型、维度数量和 row-major 下标与静态对象完全匹配；
- reset 访问覆盖对象维度的笛卡尔积。

后续迭代效应要求：

- 本轮所有 target object 访问都被 reset complete block 支配；
- target object 的访问域和 reset 域一致；
- 对非 target object 的写必须不存在；
- 非 target object 若可能和 target alias，拒绝；
- scalar live-out 只能是可由 loop exit contract 保持的值；
- runtime bound 最多 2 个，且每个 bound 在 preheader 可用。

### 5.2 数学模型

设外层迭代为 \(t=s,\ldots,e-1\)。每轮先执行 reset：

\[
M[R] := Z_t
\]

其中 \(R\) 是完整矩形区域。后续本轮只读写被这次 reset 支配的 \(R\)，且没有跨轮可观察的 scalar 或 memory 依赖。于是对可观察最终状态：

\[
F_{e-1}(\cdots F_s(M)\cdots) \equiv F_{e-1}(M)
\]

也就是前 \(e-s-1\) 轮对该区域的结果会被最后一轮完整覆盖。这个等价只在 reset 完整覆盖并且中途没有外界可观察读写时成立。

### 5.3 图改写

这个 pass 不复制 loop，也不删除 reset nest。它改写外层 induction 的 preheader seed：

```text
原来:
  i = start

改后:
  guard = 所有 runtime_bound <= object_extent 的按位与
  seed = guard * (end - 1 - start)
  i = start + seed
```

当 guard 为 1 时，loop 直接从最后一次迭代开始；当 guard 为 0 时，保留原 seed，完整执行原 loop。这样 runtime bound 不满足时仍走原 slow path。

它只增加 preheader 中的 extent checks、guard 和 seed temp，改变 scalar value 和 locals，不改变 CFG。源码返回 `ChangeSet::locals().union(ChangeSet::scalar_values())`，并且改写一个候选后立刻停止，避免复用旧的 loop、alias、SCEV 快照。

### 5.4 效果与拒绝

效果是把至少 3 次完整覆盖降成 1 次，代价是最多 2 个 preheader bound check 和一次算术选择。

主要拒绝 counter：

- `rejected_trip`：trip 不足、不是常量 forward unit loop；
- `rejected_control`：控制流不是规范 loop region；
- `rejected_outer_iv`：外层 induction 不只是控制用途或被取址；
- `rejected_reset`：找不到完整 row-major reset nest；
- `rejected_scalar`：有不可安全保留的 scalar live-out；
- `rejected_effects`：内存访问、别名或支配条件不满足；
- `rejected_guard_budget`：runtime bound 超过 2 个。

## 6. `loop-bitwise-digit-reduction`

实现文件：`src/mir/passes/loop/bitwise_digit_reduction.rs`。
测试文件：`tests/mir_bitwise_digit_reduction.rs`。

这个 pass 有两种模式：固定 digit fold 和 power quotient loop。两种都会消除原 loop backedge，但识别形状不同。

### 6.1 固定 digit fold

候选 loop 必须是：

- 单 latch body；
- header 只有一条比较语句；
- 条件是直接 `iv != 0`；
- body on true；
- induction 在左侧；
- step 为 -1；
- bound 是常量 0；
- preheader 中 accumulator 最后一次直接赋值为 0，power 最后一次直接赋值为 1；
- trip count 是正的常量；
- loop exit contract 证明只有 accumulator 是对 exit 可观察输出，其他 loop-private 值可消除。

body 的数学形状来自 `ScalarBlockTransfer`。它识别：

```text
acc = acc + (power & -digit_predicate(lhs, rhs))
power = power << 1
lhs = lhs / 2
rhs = rhs / 2
```

其中 digit op 支持：

- `And`：两个输入当前最低位都为 1；
- `Or`：两个输入当前最低位至少一个为 1；
- `Xor`：两个输入当前最低位不同，源码用 remainder 和 `Ne` 识别。

数学上，循环逐位构造结果：

\[
acc = \sum_{k=0}^{rounds-1} b_k \cdot 2^k
\]

闭式改写直接计算 `lhs` 和 `rhs` 的按位结果，并在 `rounds < 32` 时用 mask 截断低 `rounds` 位。

对 `Xor`，实现先把两个有符号输入转成绝对值相关的位表示，并把符号差异合入结果，避免逐轮 signed `/ 2` 和 `% 2`。对 `And` 和 `Or`，实现分别处理负数的符号位影响，再执行对应位运算。

改写把 summary 语句插入 preheader，并把 preheader 终结指令改成直接跳到 exit；header 和 body 清空并置为 `Unreachable`。返回 `ChangeSet::cfg()`。

### 6.2 power quotient loop

候选 loop 必须是：

- single latch body；
- exact forward `<` counted loop；
- 从 0 开始、step 为 1；
- header 只有一条比较语句；
- body 中存在 `state = state / divisor`；
- divisor 是大于 1 且不超过 \(2^{30}\) 的正 2 的幂；
- exit 输出中只有一个 quotient state；
- 若 bound 是常量，至少为 2；若 bound 是 local，必须是 loop 输入且不是 loop 定义，同时要求该 loop 嵌套在外层 loop 内；
- loop-private scratch 中能找到两个 local 给 signed power-of-two quotient 使用；
- loop exit contract 证明只需要保留 `state` 和 induction。

原循环：

\[
state_N = \operatorname{trunc}(\cdots\operatorname{trunc}(\operatorname{trunc}(state_0 / 2^s)/2^s)\cdots)
\]

对于 `i32`，执行次数达到：

\[
\left\lceil 32/s \right\rceil
\]

后结果必为 0。实现设 `zero_limit = ceil(32 / divisor_shift)`，在 body 中加一个分支：

- 若 bound 小于 zero limit，执行一次 variable shift signed quotient；
- 否则直接把 state 置 0；
- header 保留原 zero-trip 或非正 bound 路径。

### 6.3 效果与拒绝

效果是删除按 digit 或 quotient 的串行 loop，把多次除法、取余、分支和 backedge 替换成一组有限 `i32` 运算。

主要统计字段：

- `functions_analyzed`
- `loops_seen`
- `candidates_seen`
- `digit_candidates_seen`
- `quotient_candidates_seen`
- `collapsed_loops`
- `eliminated_backedges`
- `digit_loops_collapsed`
- `quotient_loops_collapsed`
- `eliminated_fixed_iterations`

主要拒绝 counter：

- `rejected_preheader`
- `rejected_address_taken`
- `rejected_initial_state`
- `rejected_trip_count`
- `rejected_divisor`
- `rejected_profitability`
- `rejected_scratch`
- `rejected_live_out`
- `rejected_overlap`

## 7. `loop-stencil-interior-versioning`

实现文件：`src/mir/passes/loop/stencil_interior_versioning.rs`。
测试文件：`tests/mir_stencil_interior.rs`。

### 7.1 识别条件

这个 pass 面向四层严格 nest：

```text
for row
  for column
    for kr
      for kc
        if row/column/kernel coordinate 在边界内:
          mac
```

当前实现要求循环嵌套森林中存在完整链：

```text
row -> column -> kr -> kc
```

并且：

- 每层都是 square counted loop；
- `column` 的 body 是 `kr` preheader，`kr` 的 exit 是 `column` latch；
- kernel extent 是常量，且至少为 3；
- 若输出 bound 是小于 extent 的常量，拒绝，因为没有内部快路径；
- `kc` body 开头必须有 4 个条件块；
- 每个 guard 的 false target 是 `kc_latch`，true target 继续下一个 guard；
- 四个 guard 分别构成两个 coordinate 的下界 `>= 0` 和上界 `< bound`；
- guard prefix 和 `kc_preheader` 只能有可直接 replay 的标量计算；
- guard 定义的 local 必须 single-def single-use，避免快路径删除 guard 后留下可观察值；
- row 和 column induction 不能在 kernel nest 内被定义；
- bound 若来自内存，必须由别名和 region memory effects 证明 kernel loop 不 clobber；
- 复制到快路径的语句数最多 32；
- dispatch 处投影 integer pressure 不超过原 peak 和 20 的较大值。

### 7.2 数学模型

假设 coordinate 是：

\[
p = row + kr + c,\quad q = column + kc + c
\]

其中 `AffineResolver` 证明两个表达式只含对应 output induction 和 kernel induction，系数都为 1，常量相同。设 kernel extent 为 \(K\)。源码计算：

\[
lower = -c,\quad upper = K - 1 + c
\]

当满足：

\[
bound \ge K
\]

且：

\[
lower \le row < bound - upper
\]

\[
lower \le column < bound - upper
\]

则对所有：

\[
0 \le kr,kc < K
\]

都有：

\[
0 \le row + kr + c < bound
\]

\[
0 \le column + kc + c < bound
\]

因此内部域中四个边界 guard 恒为 true，可以安全移除。MIR `i32` 加减是 wrapping，但证明的最终数学值在范围内，所以 wrapping 结果与数学整数结果一致。

### 7.3 图改写

pass 复制 kernel 两层 loop 的关键块，生成 fast kernel：

- fast `kr_header`
- fast `kc_preheader`
- fast `kc_header`
- fast coordinate block
- fast mac block
- fast `kc_latch`
- fast `kr_latch`
- `interior_guard`
- `slow_entry`

原 `kr_preheader` 改成：

```text
condition = bound >= extent
switch condition ? interior_guard : slow_entry
```

`interior_guard` 再检查 row 和 column 是否在内部域。通过则进入 fast kernel；失败则进入 `slow_entry`，再跳回原 `kr_header`。原 checked loop 完整保留为 slow path。

快路径会删除已被证明唯一使用的 guard-local 定义，不再执行四个 per-tap bounds branch。

### 7.4 效果与拒绝

收益来自把内部输出点的每个 kernel tap 四个短路边界判断移动成一次 kernel 前 dispatch。边界行列仍走原 slow path。

主要拒绝 counter：

- `rejected_control_shape`
- `rejected_nest_shape`
- `rejected_domain`
- `rejected_empty_fast_domain`
- `rejected_guard_shape`
- `rejected_affine`
- `rejected_side_effect`
- `rejected_observable_guard`
- `rejected_growth`
- `rejected_pressure`
- `rejected_already_versioned`

一次 rewrite 后立即返回，因为旧 `AnalysisSnapshot` 描述的是改写前控制流图。

## 8. `loop-branch-reduction-jam`

实现文件：`src/mir/passes/loop/branch_reduction_jam.rs`。
测试文件：`tests/mir_branch_reduction_jam.rs`。
共享改写器：`src/mir/core/lane_schedule.rs`。

### 8.1 识别条件

这个 pass 处理两层 square counted nest 中的分支控制整数归约：

```text
for outer
  acc = 0
  for inner
    if predicate(A[outer][inner], B[...]):
      acc += lhs * rhs
  out[outer] = acc
```

要求：

- outer/inner 是 exact square counted nest；
- 两层条件形式不是 `NeZero`；
- inner body 是由 `ScalarRegionTransfer::analyze_with_memory_inputs` 识别出的条件区域；
- 条件必须是 direct predicate，且 update 发生在 true 侧；
- predicate 语句数最多 4；
- predicate 没有 local inputs，只允许两个 indexed memory inputs；
- update 块必须是 `find_multiply_add_reduction` 能识别的 `acc += lhs * rhs`；
- inner induction 和 accumulator 的 zero initializer 可复制；
- outer latch 能匹配 accumulator 输出；
- lane-private locals 不能 live out；
- predicate 和 reduction 的不变访问处在相同静态下标域；
- varying access 的 inner stride 必须大于 1，且不小于 lane factor；
- bound 必须是常量，且至少 `factor * 4`，即每个候选至少有 4 个完整组；
- scalar local 必须是普通 `i32`，没有角色复用；
- `GroupedLaneAccesses` 和依赖求解证明 lane 间没有冲突；
- `LoopTransformBudget::grouped_conditional` 接受压力、代码增长和动态收益。

`LaneFactor::DESCENDING` 按 8、4、2 尝试。若宽 factor 因 domain、dependence、pressure、growth 或动态收益失败，会尝试更窄 factor；若基本形状失败，则直接拒绝。

### 8.2 数学模型

原循环对每个 outer 计算：

\[
acc = \sum_{j=0}^{N-1} [P(j)]\cdot L(j)\cdot R(j)
\]

分组后，以 factor \(W\) 为单位：

\[
acc_\ell = \sum_{g} [P(gW+\ell)]\cdot L(gW+\ell)\cdot R(gW+\ell)
\]

最终每个 lane 的 partial accumulator 写回对应 outer lane 的输出。只要依赖求解证明不同 lane 的读写没有读写、写读、写写冲突，分组改变的是调度顺序，不改变每个 logical iteration 的值。

### 8.3 图改写

`LanePlan` 构造新的 grouped CFG：

- 新 outer header 判断是否还有完整 group；
- preheader 复制 inner initializers；
- 为每个 lane 物化 outer induction 和 accumulator；
- 对 conditional body，生成一串 predicate blocks 和 selected blocks；
- 每个 selected block 执行 lane 私有的乘加；
- inner latch 共用一个 inner backedge；
- outer latch 一次推进 `factor`；
- 原 scalar loop 保留为 remainder path。

对于 branch reduction，候选会记录：

- `factor_two_rewrites`
- `factor_four_rewrites`
- `factor_eight_rewrites`
- `budget_loads_saved_per_group`
- `budget_branches_saved_per_group`
- `budget_independent_chains`

### 8.4 效果与拒绝

主要效果：

- 多个相邻 outer lane 共用 inner loop 控制；
- 减少 grouped outer-loop 分支；
- 暴露更多独立乘法/加法链；
- 为后续 `loop-reduce` 提供常量 affine offset，源码在 branch jam 改写后立即尝试一次 `LoopStrengthReduce`。

主要拒绝 counter：

- `rejected_control_shape`
- `rejected_nest_shape`
- `rejected_initializer_shape`
- `rejected_predicate_shape`
- `rejected_body_shape`
- `rejected_latch_shape`
- `rejected_scalar_shape`
- `rejected_domain`
- `rejected_dependence`
- `rejected_address_taken`
- `rejected_pressure`
- `rejected_growth`
- `rejected_no_dynamic_benefit`
- `rejected_expensive_operation`
- `rejected_dependency_height`
- `rejected_budget_unknown`

## 9. `loop-unroll-and-jam`

实现文件：`src/mir/passes/loop/unroll_and_jam.rs`。
测试文件：`tests/mir_unroll_and_jam.rs`。
共享改写器：`src/mir/core/lane_schedule.rs`。
预算模型：`src/mir/core/liveness.rs`。

这个 pass 有两个候选族：整数乘加归约和 pointwise memory update。

### 9.1 reduction candidate

识别条件：

- outer/inner 是 square counted nest；
- inner region 没有额外控制块；
- inner body 是 `acc += lhs * rhs`；
- `lhs` 和 `rhs` 都是 indexed place；
- inner induction 和 accumulator zero initializer 可复制；
- outer latch 匹配 accumulator 输出；
- lane-private locals 不 live out；
- `GroupedLaneAccesses` 证明矩阵访问按 outer lane 分组安全；
- 所有控制、condition、update temp 和 body locals 都是普通 `i32` 且没有冲突；
- `LoopTransformBudget::grouped_reduction_interleaved` 或 fallback `grouped_reduction` 接受压力和增长。

数学模型和 branch reduction 类似，只是没有 predicate：

\[
acc_i = \sum_j A(i,j)\cdot B(i,j)
\]

分组后同时维护 \(W\) 个 outer lane 的 accumulator。interleaved schedule 会先发射多个独立 product，再分别 accumulate，以便后端调度能覆盖乘法延迟；若压力超限，退回 sequential product schedule。

### 9.2 pointwise candidate

pointwise 处理：

```text
for parent
  for outer
    for inner
      out[outer][inner] = f(common[inner], lane[outer], ...)
```

它可以是严格浮点 pointwise，也可以是 predicated integer pointwise。

识别条件：

- inner loop 的父 loop 必须能从循环嵌套森林找到；
- parent、outer、inner 的 bound 要一致；
- parent loop 是从 0 开始、step 为 1 的 forward loop；
- perfect nest 或 guarded counted nest 形状被识别；
- pointwise body 中必须有一个 address local、一个 store、两个直接 indexed inputs；
- body 只能由可 replay 的局部计算、address-of 和 store 组成；
- store value 类型与 body scalar 类型一致；
- 对无 predicate 的 pointwise，value type 必须是 `f32`；
- 对 predicated pointwise，predicate 的 memory input 必须等于分析出的 lane operand；
- output root 必须 region-invariant；
- `GroupedLaneAccesses` 和仿射约束证明 shared common operand、lane operand 和 output 不冲突；
- 对三角形或 successor row 形状，额外 domain 约束通过 `AffineConstraint` 表达；
- 压力上限：浮点 grouped pointwise 最多 24 个 MIR float locals；predicated pointwise integer 上限为 25。

factor 从 4 开始尝试，再 fallback 到 2。源码特意跳过 factor 8，因为严格浮点 pointwise 的 8 lane 曾在压力样例中导致后端 frame traffic。

### 9.3 inner replay

pointwise 成功后还会尝试 inner replay：

- 先试 4 次 inner iteration；
- 再试 2 次；
- 都不满足增长或 offset 条件时保留 1 次。

inner replay 的数学含义是把相邻 inner 迭代按原顺序复制到同一个 grouped body 中，使用 cursor 加常量 offset 访问 output：

\[
addr_{t+k}=addr_t+k\cdot stride
\]

`scale_unit_induction_update` 只接受可证明的 `iv += 1` 链，并把步长改成 2 或 4。若步长不是单位更新，拒绝 inner replay。

### 9.4 图改写

`LaneReplayPlan` 会：

- 为每个 outer lane 创建 lane index；
- 为 shared common input 创建一个 shared value；
- 为 lane input 创建 lane value；
- 为 output address 创建 lane-private cursor；
- 可选地为每个 lane 复制 predicate；
- grouped inner loop 中按 round-robin 复制每条可 replay 语句；
- 每组结束后推进 common cursor、output cursor 和 inner induction；
- 原 loop 保留为 scalar tail 或失败 predicate fallback。

候选 footprints 在统一旧 analysis snapshot 上先规划。只有 disjoint footprints 才会一起应用，防止一个改写让另一个候选的 loop facts 失效。

### 9.5 效果与拒绝

主要收益：

- 减少 outer 或 inner backedge；
- 减少重复 common load；
- 把独立 lane 的 load、乘法、浮点计算暴露给后端调度；
- 为地址强度削弱创造 constant affine cursor 形状。

主要统计字段：

- `rewrites`
- `pointwise_rewrites`
- `predicated_pointwise_rewrites`
- `factor_two_rewrites`
- `factor_four_rewrites`
- `factor_eight_rewrites`
- `inner_pair_replays`
- `inner_quad_replays`
- `latency_interleaved_rewrites`
- `overlapping_candidates_skipped`
- `budget_*`

主要拒绝 counter 与 branch jam 类似，额外常见的是 `rejected_induction` 和 `rejected_dependence`。测试覆盖 cross-lane memory dependence、transposed input、row stride 太短、lane-private accumulator live-out、非单位步长、三角形 inner bound、predicated factor alias 和压力 fallback。

## 10. `loop-branchless-reduction`

实现文件：`src/mir/passes/loop/branchless_reduction.rs`。
测试文件：`tests/mir_branchless_reduction.rs`。

### 10.1 识别条件

这个 pass 只 if-convert innermost loop 中 must-execute 的条件加法归约：

```text
if predicate:
  acc += value
join
```

要求：

- 函数先通过 cheap structural prefilter，避免无候选时构造 loop analysis；
- 候选 loop 是 innermost；
- loop 有唯一 latch；
- 条件区域在 loop blocks 内；
- join 必须就是 latch；
- first block 支配 latch；
- latch 必须直接跳回 loop header；
- `ScalarRegionTransfer` 能识别 direct predicate，或 `p && q` / `p || q` 的短路 predicate；
- 区域的 update 是单个 `acc += contribution`；
- accumulator 是可提升的普通 `i32` local，且没有被取址；
- 候选块不能重叠；
- loop peak integer pressure 不超过 21。

### 10.2 数学模型

原代码：

\[
acc' =
\begin{cases}
acc + v, & P \\
acc, & \neg P
\end{cases}
\]

改写为：

\[
mask =
\begin{cases}
-1, & P \\
0, & \neg P
\end{cases}
\]

\[
acc' = acc + (v \mathbin{\&} mask)
\]

如果 predicate 是 short-circuit，源码只投机第二个纯比较，并用按位 `And` 或 `Or` 合成布尔值。它不会投机 load、call、store、division 或任意有副作用语句。

### 10.3 图改写

改写在 first block 追加：

```text
mask = -condition 或 condition - 1
selected = contribution & mask
accumulator = accumulator + selected
goto join
```

短路 predicate 时，还会 replay 第二个纯比较并生成 `.branchless.predicate`。

原 update block 和可选 second predicate block 被清空并设为 `Unreachable`，等待后续 `simplify-cfg` 删除。返回 `ChangeSet::cfg().union(ChangeSet::locals())`。

### 10.4 效果与拒绝

效果是把 loop 内不可预测小分支转成固定 ALU 链。源码注释记录过 `huffman` 系列上的本地 QEMU 信号，但该数字只能解释阈值来源，不能作为合法性证明。

主要统计字段：

- `functions_analyzed`
- `loops_seen`
- `loops_rejected_non_innermost`
- `loops_rejected_multiple_latches`
- `candidates_seen`
- `pressure_checks`
- `pressure_solves`
- `rewrites`
- `branches_removed`

主要拒绝 counter：

- `rejected_control_shape`
- `rejected_not_must_execute`
- `rejected_reduction_shape`
- `rejected_address_taken`
- `rejected_pressure`
- `rejected_overlap`

测试还维护了 counter 名称的稳定性，防止诊断输出变成不可答辩的黑盒。

## 11. 后端风险和本地预算

本章的特殊优化大量复制 CFG、增加临时 local 或延长 live range。MIR 上看似减少了分支、load 或 call，不代表最终一定更快。因此当前代码在 pass 内只使用本地、确定性的 guard：

- `structural-recursion-elimination` 限制递归深度、函数大小和 frame locals；
- `recursive-guard-partial-inlining` 限制 guard blocks、语句数、参数数、call sites 和增长；
- `loop-repeat-overwrite-elimination` 限制 runtime bound 个数；
- `loop-stencil-interior-versioning` 限制 fast copy statements 和 dispatch pressure；
- `loop-branch-reduction-jam` 与 `loop-unroll-and-jam` 通过 `LoopTransformBudget` 检查 cloned statements、added blocks、register pressure、loads/branches 动态节省、是否增加 store/div/rem/call、是否拉长 loop-carried dependency；
- `loop-branchless-reduction` 限制 existing integer pressure。

这些预算只防止明显病态图进入后端。最终是否真的减少 spill、frame traffic、branch 或 dependency height，仍要通过 Machine verifier、GreedyRA 统计、最终 RV64GC 汇编和目标 runner 判断。

`LoopTransformBudget` 的核心常量在 `src/mir/core/liveness.rs`：

- 基本 integer pressure limit 是 20；
- lane cloned statements 上限是 96；
- added blocks 上限是 12；
- branchless 另设 existing integer pressure 上限 21；
- stencil dispatch 用 `original_peak.max(20)` 做比较；
- predicated pointwise integer 可以到 25，因为该模板依赖后端 spill audit。

## 12. 答辩时的解释顺序

评委问本章任意 pass，可以按下面顺序回答：

1. 这个 pass 在 O1 流水线哪一步运行，前后为什么安排在那里；
2. 它识别的是哪一种控制流图、递归图或循环嵌套图；
3. 它用哪些分析把源码表面形状转成数学事实；
4. 原程序的函数、递推或迭代域是什么；
5. 新程序计算的函数、递推或迭代域是什么；
6. 二者为何等价；
7. 改写具体新增、删除、复制或重定向了哪些块和语句；
8. 哪些情况返回 Unknown 或拒绝；
9. 本地预算挡住什么风险；
10. 哪些测试覆盖正例、负例和压力例。

一个合格回答示例：

> `loop-stencil-interior-versioning` 不认识 conv2d 名字。它在循环嵌套森林中找 `row -> column -> kr -> kc` 四层 counted nest，用仿射解析证明四个边界 guard 都是 `row+kr+c` 或 `column+kc+c` 的上下界判断。它把域切成 interior 和 boundary：interior 满足 `lower <= row,column < bound-upper`，所以所有 kernel tap 都在 `0..bound` 内，四个 guard 恒真。改写复制 kernel 两层 loop 形成无边界分支的 fast path，并保留原 checked loop 作为 slow path。若仿射表达式 overflow、bound 不稳定、guard local 可观察、fast body 过大或压力超限，就拒绝。

## 13. 源码和测试索引

| pass | 实现入口 | 关键辅助 | 主要测试 |
| --- | --- | --- | --- |
| `bounded-power-ladder-reduction` | `src/mir/passes/ipo/bounded_power_ladder.rs` | `ScalarBlockTransfer`, `signed_pow2_quotient_statements` | `tests/mir_bounded_power_ladder.rs` |
| `structural-recursion-elimination` | `src/mir/passes/ipo/structural_recursion.rs` | `RecursiveRegionSummary`, `FunctionEffectAnalysis`, `LocalLiveness` | `tests/mir_passes.rs` 中的 `structural_recursion_elim_*` 测试 |
| `recursive-guard-partial-inlining` | `src/mir/passes/ipo/inlining.rs` | `recursive_guard_plan`, `counted_loop_repeated_calls`, `inline_recursive_guard_sites` | `tests/mir_passes.rs` 中的 `inline_recursive_guards_*` 测试，以及 `tests/mir_value_specialization.rs` 的递归 guard 保留测试 |
| `loop-repeat-overwrite-elimination` | `src/mir/passes/loop/repeat_overwrite.rs` | `nested_affine_loop_domains`, `AffineRegionFootprint`, `LoopExitFacts`, `StaticObjectFacts` | `tests/mir_repeat_overwrite.rs` |
| `loop-bitwise-digit-reduction` | `src/mir/passes/loop/bitwise_digit_reduction.rs` | `ScalarBlockTransfer`, `LoopExitFacts`, `signed_pow2_quotient_statements` | `tests/mir_bitwise_digit_reduction.rs` |
| `loop-stencil-interior-versioning` | `src/mir/passes/loop/stencil_interior_versioning.rs` | `AffineResolver`, `RegionMemoryEffects`, `peak_register_pressure` | `tests/mir_stencil_interior.rs` |
| `loop-branch-reduction-jam` | `src/mir/passes/loop/branch_reduction_jam.rs` | `ScalarRegionTransfer`, `GroupedLaneAccesses`, `LanePlan`, `LoopTransformBudget` | `tests/mir_branch_reduction_jam.rs` |
| `loop-unroll-and-jam` | `src/mir/passes/loop/unroll_and_jam.rs` | `GroupedLaneAccesses`, `LaneReplayPlan`, `AffineConstraint`, `LoopTransformBudget` | `tests/mir_unroll_and_jam.rs` |
| `loop-branchless-reduction` | `src/mir/passes/loop/branchless_reduction.rs` | `ScalarRegionTransfer`, `LocalLiveness`, `explicitly_addressed_locals` | `tests/mir_branchless_reduction.rs` |

## 14. 常见误解

1. `loop-bitwise-digit-reduction` 不是通用 bitwise simplifier。通用位运算规则在 scalar canonicalization 中；这里是 loop 闭式化。
2. `loop-stencil-interior-versioning` 不做一般 loop tiling，也不重排 kernel 迭代顺序；它只做 interior fast path 和 slow checked path。
3. `loop-unroll-and-jam` 不是无条件展开。它必须先证明 lane dependence，再过压力和增长预算。
4. `loop-branchless-reduction` 不投机任意分支体。它只投机纯比较，并且只处理条件加法归约。
5. `structural-recursion-elimination` 不是通用递归消除。它只接受一个 `/ C` rank、一个非尾 self call、小函数和纯函数效果。
6. `recursive-guard-partial-inlining` 不删除原递归调用；它只在调用点前复制 base guard，slow path 仍然调用原函数。
7. `loop-repeat-overwrite-elimination` 不是删掉所有初始化循环。它只在证明完整覆盖且中间不可观察时，把外层 seed 改到最后一轮。
