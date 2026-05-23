# 优化原理与离散数学基础

这份文档解释 StarLight 中已有优化和后续优化路线背后的数学模型。写优化 pass 时，必须能说清楚“为什么等价”“为什么安全”“为什么对 BOOMv3 有帮助”。

## 目标机器：BOOMv3 / RV64GC

BOOM 是乱序 RISC-V core。官方文档把概念 pipeline 分成 Fetch、Decode、Rename、Dispatch、Issue、Register Read、Execute、Memory、Writeback、Commit；当前实现合并为 Fetch、Decode/Rename、Rename/Dispatch、Issue/RegisterRead、Execute、Memory、Writeback 等阶段。它支持 branch prediction、fetch buffer、issue queue、physical register rename 和乱序 issue。

对编译器优化的含义：

- 前端受分支预测影响。长分支梯子、不可预测分支和跳转跳转链会让 fetch/rename 后端断流。
- 后端能乱序执行，但依赖链仍限制 ILP。单 accumulator reduction、连续 address update、load-use 紧邻都会压低 issue 机会。
- LSU 和 cache 不是无限资源。多余 `lw/sw/ld/sd`、spill/reload、frame reference 会直接抢内存端口。
- 物理寄存器 rename 不能消除 ISA 层过多 copy 和 spill。`mv` 太多会占 issue bandwidth，也会增加 live range。
- 乘除法、浮点转换、call/ret 都比普通 ALU 指令重。能在 MIR/LIR 证明安全的 strength reduction 通常值得做。

参考：

- BOOM pipeline: <https://docs.boom-core.org/en/latest/sections/intro-overview/boom-pipeline.html>
- Branch prediction: <https://docs.boom-core.org/en/latest/sections/branch-prediction/index.html>
- Execute pipeline: <https://docs.boom-core.org/en/latest/sections/execution-stages.html>

## CFG、支配与后支配

控制流图是有向图：

```text
G = (V, E)
V: basic blocks
E: terminator edges
```

`a` 支配 `b`，记作 `a dom b`，表示从 entry 到 `b` 的每条路径都经过 `a`。支配关系满足偏序性质：

- 自反：`a dom a`。
- 反对称：`a dom b` 且 `b dom a` 推出 `a = b`。
- 传递：`a dom b` 且 `b dom c` 推出 `a dom c`。

支配用于证明 value availability：如果定义 `d` 的 block 支配使用 `u` 的 block，并且中间没有 kill，那么 `u` 可以使用 `d`。

后支配用于 branch merge 和 dead code：`p postdom b` 表示从 `b` 到函数退出的每条路径都经过 `p`。它能证明某些分支最终必然汇合，从而安全合并条件或移动代码。

StarLight 当前：

- `SimplifyCfg` 做基础不可达删除、goto chain threading、线性 block merge。
- boolean/cfg pass 可以规整部分条件结构。
- 还没有系统的 post-condition propagation，所以 `if-combine3` 这类长梯子仍弱。

安全规则：

- 合并 block 前检查 predecessor/successor 数。
- 删除 block 前 remap 所有 target。
- thread branch 时保证不会把 entry 或多前驱 join 错合并。

## 数据流分析与格

很多优化是数据流不动点问题。抽象形式：

```text
IN[b]  = meet(OUT[p] for p in pred[b])
OUT[b] = transfer_b(IN[b])
```

分析域通常是一个有限高度格 `(L, <=, meet)`。迭代从 top 或 bottom 开始，直到所有 block 的 IN/OUT 不再变化。

例子：

- 常量传播：`Unknown > Const(c) > Overdefined`。
- 活跃变量：集合格，meet 是 union。
- must-alias：相等类格，meet 是交。
- may-alias：可能集合，meet 是 union。

离散数学要求：

- transfer 必须单调：`x <= y -> f(x) <= f(y)`。
- 有限高度保证迭代终止。
- 如果 pass 要循环执行到不动点，必须证明每轮让某个有限度量下降，例如指令数下降或 CFG 边数下降。

StarLight 当前：

- `SccpLite` 是轻量常量/可达性传播。
- `LoadStoreForward`、`DeadStoreElim` 和 `LicmLite` 使用保守 alias facts。
- `RangeFacts` 使用 i32 interval lattice；range-driven rewrite 只能消费
  区间上必然成立的事实，不能用字符串模式猜测。

## SSA 与 Phi

SSA 的核心不变量：每个 SSA value 只定义一次。控制流汇合处用 phi 表示路径选择：

```text
x3 = phi [x1 from then], [x2 from else]
```

数学上，phi 是 CFG 边上的选择函数：

```text
phi_b(pred) = value assigned on edge pred -> b
```

SSA 好处：

- def-use 清晰，copy propagation 和 DCE 简单。
- dominance 可以直接判断定义是否可用。
- value numbering 更容易。

风险：

- phi 降回机器码时会产生 parallel move。
- 不同 SSA definition 即使来自同一个 MIR local，也不能随便合并。
- loop phi 会拉长 live range，可能增加寄存器压力。

StarLight 的策略：

- `-O1` 同时构造 direct LIR 和 SSA-LIR。
- 对每个函数估计 SSA-LIR profitability。
- 当 phi copy 压力和 LIR cost 可接受时才替换。

## 别名分析与内存优化

内存优化的基本问题：两个 place 是否可能访问同一地址。

可分三类：

- `MustAlias(a, b)`：一定同址。
- `NoAlias(a, b)`：一定不同址。
- `MayAlias(a, b)`：无法证明，必须保守。

StarLight 当前把 local/global/deref-local/const-index/unknown 归一成 `MemoryBase`，exact key 相等时可 must-alias，不同明确 local/global 可 no-alias，未知 pointer/dynamic index 通常 may-alias。

优化规则：

- `store p, v; load p` 可 forward，当中没有 may-alias write 或 call。
- `store p, v1; store p, v2` 中前一个 store 可删，当中没有 load p 或 may-alias read。
- `tmp = load p; store q, tmp; store p, tmp` 中最后一个 store 可删，前提是
  中间所有可能 alias `p` 的写入都写同一个 `tmp`。如果 `q == p`，源内存已经
  被写回同一值；如果 `q != p`，源内存仍保持 load 得到的值。这个规则不依赖
  `p`/`q` 是否 no-alias，但要求 source address 的 index/base local 没被重定义。
- LICM 可把 loop-invariant load 移出循环，前提是循环内没有 may-alias write，也没有可能改写该内存的 call。
- Loop-invariant pure call 只有在更强条件下才能移动：call block 必须支配
  latch，参数必须在 loop 内不变，destination 不能在 loop 外使用，并且要用
  preheader guard 保留 zero-trip loop 不执行 call 的语义。不能把一般用户函数
  当成可无条件 speculatable 的普通算术表达式。
- Tiny leaf helper 内联只接受单 block、无内存、无 call 的局部标量函数。它的
  等价性是有限项代换：若 `f(p1, ..., pn) = e` 且 `e` 只由参数、局部 temp 和
  常量通过纯标量运算组成，则 `f(a1, ..., an)` 可替换为
  `e[p1 := a1, ..., pn := an]`。拒绝 load/store/call/聚合 object 的原因是这些
  节点会把等价性从项代换扩展到内存状态和求值顺序，必须交给 alias/effect
  分析证明。
- 全局表的 nonnegative fact 是 must-analysis：一个 `i32` global 只有在
  `init >= 0`、每个 direct write 的 RHS 都可证明 `>= 0`、且没有
  `addr_of global` 时才进入集合。RHS 证明同时使用区间 range 和一个有限高度
  布尔非负数据流，布尔格是 `{false < true}`，join 是逻辑与；这能保留
  `i = 0; while (...) { table[i] = C + i; i = i + 1; }` 中 `i` 的非负性，
  但不会假设数组下标一定合法，也不会跨 pointer escape 猜别名。

离散数学视角：

- Memory fact 是从 `MemoryKey` 到 `Value` 的有限映射。
- Store 对所有 may-alias key 做 kill。
- Load 只能读取 still-valid fact。
- Call 在没有 side-effect/noalias 证明时 kill 所有 memory fact。
- 同值 store-back elimination 使用更细的值事实：may-alias write 不一定 kill
  `load p -> tmp`，若写入值也是 `tmp`，则无论该写是否实际 alias `p`，`p` 的
  值仍等于 `tmp`。

保守化边界：

- 函数参数 pointer 默认 may-alias。
- 动态数组下标默认 may-alias，除非有 range 和 base 证明。
- runtime call 默认有副作用，不能跨 call 保留 memory fact。
- 如果 source place 的任何 index/base local 被重定义，后续同样的 MIR place
  可能已经表示不同地址，必须丢弃 store-back fact。

## 循环、归纳变量与仿射表达式

简单 loop 可以建模为：

```text
i_0 = init
i_{k+1} = i_k + step
```

于是：

```text
i_k = init + k * step
```

如果地址是：

```text
addr_k = base + (a * i_k + b) * elem_size
```

则：

```text
addr_{k+1} = addr_k + a * step * elem_size
```

这就是 loop strength reduction：把每轮乘法/shift/add 链降成 pointer recurrence。

StarLight 当前 `LoopSimplify` 已提供唯一 preheader 规范化；
`LoopAddressStrengthReduce` 已能识别一部分 `base[row + j + c]`、`base[j * k + c]`
和递推 pointer；
`ScevAnalysis` 也已能识别第一版 i32 counted induction `{start,+,step}`，并为
loop-address pass 提供归纳变量事实。
SCEV-lite 的 induction update 不是必须相邻：如果 latch block 中先定义
`next = i + step`，中间使用 `next`，最后通过一条短 copy-chain 写回 `i`，
那么仍表示同一个 add recurrence。离散地看，这只是把
`i_{k+1} = i_k + step` 的赋值拆成若干 SSA-like 临时等价类；只要追溯限制在
同一个 basic block 的已见定义，就不会跨 CFG path 假设某个 temp 一定可达。
分支较多但仍是小型 innermost loop 的情况也能套用同一个递推等式：只要所有
candidate 都在 induction 更新之前，loop exit 不绕过唯一 preheader 重新进入
header，且 loop 内没有 call，就可以在每个分支中使用同一条 pointer recurrence。
这覆盖了 FFT 拆分 copy loop 和 Game of Life stencil 中的条件分支，同时不把
未知 CFG 形态当成可安全滚动的指针状态。
如果嵌套循环 exit 会经外层循环再回到同一个 inner preheader，single-use
candidate 还必须满足更强的成本边界：递推步长大于 1，且 target place 不包含
`Deref`。这保留 `a[j][i]` 这类大步长全局数组访问的收益，但不为 stride-1
行扫描或形参数组派生地址增加额外 live pointer。

同一个模型也适用于标量乘法：

```text
x_k = c * i_k
x_{k+1} = x_k + c * step
```

`LoopScalarStrengthReduce` 只在 `x_k` 是 loop 内单定义 temp，且所有 use
都在同一 block 的定义之后时才把乘法换成递推。等价性使用整数模环
`Z / 2^32 Z` 上乘法对加法的分配律：

```text
c * (i_k + step) = c * i_k + c * step  (mod 2^32)
```

常量 materialization 也按 loop 成本模型保守处理。`LoopConstMaterialize`
只提升同一 natural loop 中静态出现至少两次的非零比较常量；它不提升
`add/sub/mul/div/rem` 常量，因为这些常量可能被 immediate lowering、
power-of-two division/rem strength reduction 或更具体的 scalar recurrence
消费。这个边界来自 `sort_search`：bubble-sort 外层和内层都比较 `9999`，
把它放在 preheader 可避免热循环每轮重新 `li`，但把 `/ 2` 的常量提前则会
挡住后端的 shift-based 除法优化。

Loop rotation 是 CFG 等价变换，不改变迭代集合。top-tested loop 可写成：

```text
guard:
  c_i = cond(state_i)
  if !c_i exit else body

body:
  state_{i+1} = F(state_i)
  goto guard
```

若 `guard` 是唯一 loop entry，回到 `guard` 的 loop 内 predecessor 只有一个
latch，且 `guard` 中只有短的纯 compare/copy temp 链，那么可改写成：

```text
guard:
  c_0 = cond(state_0)
  if !c_0 exit else body

body:
  state_{i+1} = F(state_i)
  c_{i+1} = cond(state_{i+1})
  if c_{i+1} body else exit
```

离散地看，两个程序执行的 `body` 序列都是
`state_0, state_1, ..., state_{n-1}`，其中 `n` 是最小满足
`!cond(state_n)` 的自然数；`cond(state_k)` 的求值次数和相对 body 的顺序也
保持一致。StarLight 把这个 pass 放在 loop 优化末尾，避免破坏
loop-address/SCEV/unroll 对 header-tested loop 的识别。后端还会在
`true_target == current_block` 时反向生成 branch，使 rotated latch 在布局后
成为单条条件回跳，而不是 `branch + jump`。

实现上 latch 不复用 header 的 compare temp，而是克隆一组 fresh temp。原因是
Machine lowering 的 compare-branch fusion 要求 compare/copy 链上的 vreg 是
单 use；如果 header 和 latch 共享同一个 bool temp，循环会从 `bge + jal`
退化成 `slt + bne`，只能减少跳转，不能减少比较链长度。

当前 LoopRotate 还要求函数没有本地聚合 object，且 loop body 是纯标量
assign/branch。这个限制来自 crypto performance 子集的反例：大栈帧局部数组
函数中，即使只旋转一个看似纯标量的内层循环，也会改变后端寄存器/栈帧压力并
触发错误输出。放开这类 loop 之前，需要先把 Machine verifier 覆盖到 frame
slot lifetime、spill/reload 和 CFG 变形后的 liveness。

三角循环的 early-exit bound 是另一个纯 CFG 等价变换。原形态：

```text
while j < bound:
  if i < j:
    j = j + 1
    continue
  body(j)
  j = j + 1
```

如果 `continue` 分支只有 `j++`，`j` 在 loop 外不再被读取，且 `i` 在该
loop 内不被定义，那么对可观察内存/IO 来说，`j > i` 之后所有迭代都是空转。
令迭代集合：

```text
D_old = { j | 0 <= j < bound }
D_body = { j in D_old | j <= i }
```

原程序只在 `D_body` 上执行 `body`，在 `D_old \\ D_body` 上没有可观察副作用。
因此可以把 `i < j` 的 true edge 从 skip block 改成 inner-loop exit：

```text
while j < bound:
  if i < j:
    break
  body(j)
  j = j + 1
```

这不会保持 `j` 的最终数值，所以 StarLight 只在 UseDef 证明 `j` 的所有 use
都在 loop 内时启用。实现也保留两级 compare-branch，而不是把条件 materialize
成 `j < bound && j <= i`，因为后者会在 BOOM/RV64GC 上增加 `slt/and` 指令并
可能拖慢小样例。该 pass 当前主要覆盖 `transpose0/1/2` 的下三角复制循环。

后续 SCEV-lite 应覆盖：

- 唯一 preheader。
- 唯一 latch。
- step 是 loop-invariant 常量。
- exit condition 使用同一个 IV。
- 地址表达式是 affine form。

安全规则：

- 不处理可能 overflow 语义改变的非模算术比较。
- 不处理 body 内会改写 base pointer 的循环。
- `j * k + c` 只接受正整数常量 `k`，并用 checked arithmetic 合成
  `stride * k`；不处理负 scale、zero scale、overflow 或 `(row + j) * k`
  这类 prefix 被整体缩放的表达式。
- 不改写同一迭代中已经更新过 induction 之后才出现的地址 use。例如
  `i = i - 1; sum += a[i]` 的首轮访问是 `a[start - 1]`，不能用 preheader 中
  的 `&a[start]` 作为初始 pointer 后直接读 `*ptr`。
- 不处理复杂多出口循环，除非能证明所有出口都维护同一 final state。

## Affine SCoP And Polyhedral Legality

多面体优化要求先把循环从任意 CFG 片段抽象成整数集合、访存映射和调度。
StarLight 当前只建立保守的 SCoP-lite 分析，不做 loop interchange 或 tiling。

单层 counted loop 可写成整数集合：

```text
D = { i in Z | start <= i < bound }
```

其中 `i` 是 loop induction 的 affine dimension，`start` 和 `bound` 可以是常量
或 loop-invariant symbol。数组访问写成 affine map：

```text
A_access(i) = base[f(i, symbols)]
```

例如 `a[i] = i` 对应：

```text
D = { i | 0 <= i < 4 }
W(a) = [i -> i]
```

两层 loop nest 使用两个 dimension：

```text
D = { (i, j) | 0 <= i < N and 0 <= j < M }
W(a) = [(i, j) -> 4*i + j]
```

StarLight 当前能把一个内层 natural loop 完全包含于外层的 unit-step nest 记录成
这样的二维 access map。第一版二维 dependence proof 只处理 row-major 形态：

```text
source(i, j) = C*i + j + c_s
sink(p, q)   = C*p + q + c_t
```

并要求内层 domain 是常量 `[0, C)`。相等条件给出：

```text
C*(p - i) + (q - j) = c_s - c_t
```

当 `c_s - c_t >= 0` 且小于整个矩形 iteration space 的元素数时，可以把距离规范化为：

```text
d0 = (c_s - c_t) / C
d1 = (c_s - c_t) % C
```

得到 vector distance `[d0, d1]`。这足够表达 `[0, 1]` 内层 carried dependence
和 `[1, 0]` 外层 carried dependence；其他二维下标、symbolic stride 或非
row-major 形态仍保守记成 `Unknown`。

后续 schedule transform 必须保持依赖顺序。对任意依赖 `(x, y)`，新调度
`theta` 必须满足：

```text
theta(src, x) <lex theta(dst, y)
```

当前 loop interchange 还只是 legality substrate：`Scop::interchange_legality`
只接受相邻 loop depth。它把 dependence distance vector 的两个维度交换后，
要求交换后的 vector 仍然 lexicographically non-negative：

```text
d >=lex 0  <=>  first_nonzero(d) > 0, or d == 0
```

如果 dependence 是 `Unknown`、vector 维度不够，或交换后出现
`[-1, ...]` 这类 backward dependence，查询会拒绝。这个接口不做 profitability
判断，也不会触发 MIR rewrite；后续真正实现 interchange pass 时必须把
legality 和 BOOM 上的 locality/register-pressure 成本模型分开。

第一版 locality 查询只看 affine access 对 inner loop 的 stride。对相邻 loop
`(d0, d1)`，交换前 inner stride 是 `|coeff(d1)|`，交换后 inner stride 是
`|coeff(d0)|`。当二者都非零且交换后更小时，记为 improved；交换后更大时，
记为 worsened。这个模型足够区分：

```text
for i
  for j
    a[j*C + i]   // interchange may expose unit-stride inner loop

for i
  for j
    a[i*C + j]   // current order is already unit-stride
```

它仍然不是完整 cost model：zero-stride reuse、register pressure、extra
induction/address update、branch layout 和 code size 都必须由真正的 transform
pass 另行评估。

`ScopSchedule` 把调度表示为 loop permutation：

```text
order[scheduled_depth] = original_depth
identity = [0, 1]
interchange(0, 1) = [1, 0]
```

`ScopInterchangePlan` 只保存候选、交换前 identity schedule 和交换后 schedule。
它仍不是 MIR rewrite，也不描述 tile size 或 skewing；它只是让 legality、
locality 和未来 autotuning/schedule trace 共用同一个离散对象。

`ScopScheduleTrace` 是这个离散对象的稳定记录形式。当前只支持 interchange op，
key 形如：

```text
loops=2;ops=[interchange(0,1)];order=[1,0]
```

后续 autotuning database 应记录这个 key、target fingerprint、正确性、
运行时间和回滚/拒绝原因；不能用 Rust `Debug` 输出当持久格式，因为字段顺序或
枚举打印可能随重构变化。

`ScopInterchangeFeatureVector` 是同一个 trace 的成本模型输入。它只记录
detector 已经证明过的结构事实：

```text
loop_count
statement_count
read_count / write_count
dependence_count
flow / anti / output dependence count
loop-independent / forward / vector / unknown distance count
outer_depth / inner_depth
improved / worsened / unchanged locality count
```

这些 feature 只描述 transform 候选，不证明 transform 合法，也不替代 benchmark。
后续 learned/autotuned model 只能把它作为 profitability 输入；legality 仍由
dependence check 和 verifier 决定。

`ScopScheduleTuningRecord` 是目前最小的 database row 内核：

```text
target=<target_fingerprint>
trace=<ScopScheduleTrace::stable_key()>
outcome=Correct { median_ns, p95_ns, compile_ms }
      | Incorrect
      | Rejected { reason }
```

它的 durable 行格式固定为：

```text
scop-tuning-v1<TAB>target=<escaped><TAB>trace=<escaped><TAB>outcome=<stable-outcome>
```

`stable-outcome` 使用 `correct:<median_ns>:<p95_ns>:<compile_ms>`、
`incorrect` 或 `rejected:<reason>`。`<escaped>` 只对 tab、换行、回车和
percent 做 `%09` / `%0A` / `%0D` / `%25` 转义，因此 trace key 中的
`;`、`,`、`[`、`]` 不需要额外处理。这个格式是给 runner/database
长期读写用的，不能换成 Rust `Debug` 输出。

它不负责运行 benchmark，也不决定是否接受 transform。真正的 runner 以后必须
先证明 correctness，再比较 runtime，并把 `RuntimeRegression`、`Timeout`、
`VerificationFailed` 这类拒绝原因记录下来。

`ScopScheduleTuningDatabase` 只是这些 row 的集合。文本形式是一行一个
`scop-tuning-v1` record，空行会被忽略。查询同一 `target + trace` 的最佳结果时，
只考虑 `Correct` outcome，并按如下字典序最小化：

```text
(median_ns, p95_ns, compile_ms)
```

因此 rejected/incorrect 记录会留在数据库里作为诊断证据，但不会成为 transform
接受依据。

`ScopInterchangePlan::select_with_tuning` 把 feature、database 和 target
fingerprint 组合成只读选择结果。当前优先级固定为：

```text
1. locality 不 profitable -> Reject(NotProfitable)
2. 有同 target + trace 的 Correct record -> AcceptMeasured(best runtime tuple)
3. 没有 Correct 但有 Incorrect / Rejected -> Reject(KnownIncorrect/KnownRejected)
4. 没有任何记录 -> AcceptHeuristic
```

这条规则的目的不是自动启用 aggressive transform，而是给未来 transform pass
一个不会误用失败测量结果的成本模型边界。真正改写 MIR 前仍要跑 verifier、
functional/h_functional 和 RISC-V 性能回归分析。

SCoP 级 selector 在这个基础上提供两个入口：

```text
select_interchange_plans_with_tuning -> all profitable plan selections
best_interchange_plan_with_tuning   -> best accepted plan, or none
```

`best_interchange_plan_with_tuning` 会丢弃 reject 结果。Measured accept 优先于
heuristic accept；多个 measured plan 按 `(median_ns, p95_ns, compile_ms)` 最小化；
多个 heuristic plan 按 locality benefit 排序。这让真正的 transform pass 可以
从一个明确接口拿到候选，同时仍能通过 all selections 查看拒绝原因。

第一版 dependence proof 只处理一维 unit induction 的精确距离。若两个访问是
同一 base、同一 element type，且下标都是：

```text
source(i) = i + c_s
sink(j)   = j + c_t
```

则相等条件给出：

```text
j - i = c_s - c_t
```

`j - i = 0` 是 loop-independent dependence，要求 source event 在同一 iteration
中先于 sink event；`j - i > 0` 是 forward loop-carried dependence。若 domain
是常量半开区间 `[lo, hi)`，且 `j - i >= hi - lo`，则两个访问没有可行重叠。
无法化成这个形式的同 base 冲突不猜测距离，统一记成 `Unknown`。

当前 `ScopAnalysis` 的保守边界：

- 只接受 positive unit step，因此不需要额外的模同余约束；
- 只接受唯一 preheader 和 SCEV `{start,+,1}` induction；
- 只接受 header comparison 能给出 `start <= i < bound` 或
  `start <= i <= bound` 的 loop；
- pointer-param array base 先拒绝，因为没有 noalias proof；
- call、unknown store、bulk zero-init 都拒绝。

这保证了 SCoP detector 产生的是后续 transform 可以信任的 legality 输入，而不是
为了覆盖更多 benchmark 先把 alias 和 control-flow 风险藏起来。

## 整数模算术

SysY `i32` 整数按 32 位结果理解，很多优化可以在模 `2^32` 环上证明：

```text
(Z / 2^32 Z, +, *)
```

在这个环上：

- 加法结合、交换。
- 乘法结合、交换。
- `x * 2^k == x << k` 仅在最终截断到 32 位且 shift 语义匹配时安全。
- `x + 0 == x`，`x * 1 == x`。

不能随便做：

- signed division/remainder 的符号边界。
- 除零可能性。
- 比较谓词与 overflow 的关系。
- 浮点重关联。

后端对 `x % 2` 有一个保持 signed remainder 语义的局部 lowering：

```text
low  = x & 1
sign = x >> 31
rem  = (low ^ sign) - sign
```

当 `x` 为负奇数时，`sign = -1`，结果是 `-1`；正奇数结果是 `1`，
偶数结果是 `0`。这只替代除数为 2 的 signed remainder，不把一般
`% 2^k` 或 rotate-like 源码当成无符号 rotate。

后端对 `x / 3` 也有一个精确 lowering：

```text
high = (i64(x) * 0x55555556) >> 32
sign = x >> 31
q    = high - sign
```

`0x55555556 = ceil(2^32 / 3)`。`high` 给出有符号乘法缩放后的近似商，
`sign` 修正负数路径，使结果保持 C/SysY signed division 的向 0 截断语义。
乘积必须作为 64 位 Machine scratch 保存，不能按 i32 spill，否则会丢失
右移 32 位所需的高半部分。

`ReductionExpand` 的数学依据是 i32 加法在模 `2^32` 下结合：

```text
sum_{k=0}^{n-1} a_k
  == sum_even + sum_odd   (mod 2^32)
```

因此可用两个 accumulator 缩短 RAW 链。但这个证明不适用于 `f32`，因为浮点加法不满足结合律。

## Range 分析

Range 分析把每个整数 value 近似为区间：

```text
x in [l, u]
```

操作 transfer：

```text
x + c in [l + c, u + c]
x & mask in [0, mask]   when mask = 2^k - 1
if x < c then true_edge: x in [l, min(u, c-1)]
```

用途：

- 删除永真/永假 branch。
- 证明 `% 2^k == x & (2^k - 1)` 的非负边界。
- 证明数组下标不越界或两个 fixed ranges 不相交。
- 压缩 `if-combine` 长梯子。

保守化：

- 遇到 call、unknown load、overflow-sensitive operation 时退回 unknown。
- 对 signed div/rem 必须保留除零和 `INT_MIN / -1` 等边界。
- 循环中的 range 需要 widening，否则可能不收敛。

当前实现边界：

- `src/mir/analysis/range.rs` 只实现 i32 signed interval facts。
- `join` 为保证有限高度，在 incoming fact 扩张当前区间时直接升为 unknown；
  当前阶段不做 widening threshold 或 disjoint set 表示。
- `Add/Sub/Mul` 只有端点计算不溢出时保留 range，否则退回 unknown。
- `Div/Rem` 遇到可能除零或 `INT_MIN / -1` 时退回 unknown。
- `SwitchBool` 对同 block 内 `x <op> const` 的判别式做 edge refinement。
- i32 comparison 如果两侧区间能证明必真或必假，会产生 exact boolean fact。
- 第一批 consumer 是 `%/2^k` 与 `/2^k` 的非负性证明，以及 SCCP 中的
  range-aware branch folding；不是数组越界证明，也不是 MemorySSA。

UseDef 是另一个基础分析：`src/mir/analysis/use_def.rs` 只记录 local 的
definition/use/write location。它不证明内存别名，也不把 store through pointer
当作 scalar local definition；memory 相关事实仍由 `AliasFacts` 负责。

`MemorySsaLite` 是当前 memory optimizer 的新底座：

```text
state(block) = {
  unknown: reaching def for unknown side effects,
  key[k]: reaching def for precise MemoryKey k
}
```

每个 load-like use 会拿到一个 stamp：

```text
stamp(use k) = (state.unknown, state.key[k])
```

两个 load 只有在 `unknown` stamp 和 key-specific stamp 都相同，并且后续 consumer
还能证明 dominance / type / side-effect 条件时，才有资格被复用。这样设计的目的
是把“精确 global/local 写”和“call 或 pointer store 这类未知副作用”分离：前者只
推进对应 key，后者推进 `unknown`，从而自动保守化跨 call、unknown store、deref
write 的优化。

`MaterializeRepeatedLoads`、`LoadStoreForward` 和 `DeadStoreElim` 是第一批
consumers。前两者当前只把 key-specific reaching def 放进 cache version key，
同时继续使用原来的 local-use kill 和 `AliasFacts::key_may_alias_*` kill。
`MaterializeRepeatedLoads` 可以沿唯一前驱/唯一后继的 `goto` straight-line chain
传递 cached load；`DeadStoreElim` 可以沿直线边传递 pending write，并在
successor 中同 key 写覆盖前一个写时删除前驱写。离散地看，这都是把两个 basic
block 的语句序列在没有控制流选择和 memory side effect 的条件下拼成同一个线性
序列。原因是当前 MemorySSA-lite 还没有按 alias class 维护 base 版本；address
store 必须继续推进 `unknown`，而 noalias pointer store 是否会杀掉某个 cached
load 或 pending write 仍由 AliasFacts 判断。

CFG join 使用简单 reaching-def 格：

```text
join(a, a) = a
join(a, b) = Unknown, when a != b
```

这保证 diamond 和 loop 都能快速收敛。代价是精度有限：如果一条路径写了 `g`，
另一条路径没写，join 后 `key[g]` 会变成 `Unknown`，后续 pass 不能把 join 后的
load 当作某个具体 store 的值。

当前实现仍是 lite：

- 没有显式 memory phi 和 memory def-use 链。
- `unknown` 没按 alias class 拆分。
- `ConstIndex` / `ExactPlace` key 已使用结构化 `PlaceKey` / `OperandKey`，避免
  pass 依赖 debug repr；同一 root 下不同常量偏移会被判为 noalias。
- 目前只有 `MaterializeRepeatedLoads`、`LoadStoreForward` 和 `DeadStoreElim`
  消费 key-specific 版本；尚未用于 LICM scalar promotion 或一般 CFG join
  forwarding。跨块传播仅限 `goto` 直线边，不处理 join。

## Register Allocation 与干涉图

寄存器分配可建模为图着色：

```text
G = (V, E)
V: live intervals / virtual registers
E: two intervals overlap and cannot share a physical register
color(v): physical register
```

如果图不能用 K 个寄存器着色，需要 spill：把某个 value 放到栈上并插入 load/store。

成本模型：

```text
spill_cost(v) = sum(use_weight(block) for uses/defs of v) / interval_size
```

其中 `use_weight` 应随 loop depth 或 profile frequency 增大。BOOM 上热点 loop 的 spill/reload 会直接占 LSU 和 issue bandwidth，所以 loop-depth-aware cost 很关键。

StarLight 当前 GreedyRA 已有：

- Machine liveness。
- allocation matrix。
- spill rewrite 主循环。
- compact GPR tie-breaker。
- loop-depth weighted use density：没有 profile 时用 Machine CFG 上的自然循环
  深度近似 block frequency，热点 loop 内的 use/def 在 spill priority 和 eviction
  比较里权重更高。
- pluggable spill cost model：`MachineRegAllocFeatures` 收集 weighted access、
  普通 access、segment count、interval length 和 crosses-call 信息；
  `MachineSpillCostModel` 把这些 feature 映射成 `MachineSpillPriority`。
  默认启发式仍是 loop-depth weighted density，但 learned/autotuned 模型只应
  替换这个评分层，不能绕过 allocation matrix、fixed-register 干涉或 verifier。
- copy-affinity preference：对 `copy dst, src` / parallel copy 建立偏好边，
  如果 copy 另一端已经分配到某个物理寄存器，则当前 vreg 优先尝试该寄存器；
  该偏好不能绕过干涉检查。
- conservative copy coalescing：对同 register class 且 live interval 不重叠的
  vreg copy pair 做 union，并删除 coalescing 后的 self-copy。它不处理重叠
  interval，不重写物理寄存器约束，也不改变 fixed use/def 语义。
- rematerialization：如果 spilled vreg 只有一个 `pseudo.loadimm` 定义，spill
  rewrite 在每个 use 前重新 materialize 常量，而不是把常量写入栈再读回。
  对单 use 的 `pseudo.loadaddr` / `pseudo.frameaddr` 也采用同一规则。离散地看，
  这是把 value 的存储位置从 `memory slot` 替换为 use 点上的等价纯表达式
  `Const(c)`、`Addr(symbol)` 或 `FrameAddr(slot)`；这些表达式没有副作用且不依赖
  memory state，替换保持语义。收益来自减少 BOOM LSU 上的 spill/reload 压力；
  代价是增加短生命周期 `li/la/addi` 指令，所以多 use 地址暂时不 rematerialize。
- call-boundary live-range split：当 GreedyRA 已经判定某个 interval 需要
  spill，且它是单 block、单 def、跨唯一 call、call 后仍有 use 的形态时，
  allocator 先尝试把 live range 在 call 两侧拆开。这个 pass 用一组
  `pseudo.spill.store/load` 保护 call 前值，并只在重新分配后所有 spill 都被
  消除时接受改写；否则回滚，继续 whole-interval spill rewrite。

后续应补：

- copy/phi coalescing 的更强收益排序和跨 block profit model。
- call-clobber/callee-save 更精确成本。
- 跨 block、loop boundary、multiple-call 和 pressure-region live range split。

## Machine Scheduling

Machine local scheduling 的目标是在不改变依赖图的前提下，调整同一 basic
block 内的指令顺序。对 BOOM 来说，最直接的收益是把独立 load 提前，减少
load-use 紧邻造成的等待。

保守交换条件：

```text
load; pure_inst  ->  pure_inst; load
```

反向看作把 load 向前移动时，必须满足：

```text
defs(load) ∩ uses(prev) = empty
defs(prev) ∩ uses(load) = empty
defs(prev) ∩ defs(load) = empty
```

并且 `prev` 不能是 store、call、branch、fence、parallel copy、load 或带隐式
寄存器副作用的指令。当前 Machine scheduler 只在单 block 内做这种 load hoist，
不跨 memory barrier，不做 list scheduling，也不主动增加 live range。

## Branch Shaping

对 BOOM，branch 优化不是只减少指令数，还要减少预测失败和 fetch redirect。

常见目标：

- 删除跳到下一条 label 的 jump。
- 把 `branch false; jump true; false:` 改成反向 branch 到 true。
- 合并空 block 和单跳 block。
- 对热路径使用 fallthrough。
- 减少长 boolean ladder 的连续 unpredictable branch。

StarLight 已有 assembly cleanup 处理一部分 fallthrough jump 和 branch-over-jump；MIR 层还需要更早地做 branch canonicalization，因为到 assembly 时很多语义已经丢失。

数学依据：

- CFG edge rewrite 必须保持每个原始路径的 observable terminator sequence。
- 对纯 branch/layout rewrite，可把程序看成 label transition system；rewrite 前后从 entry 到 return/call/store 的 trace 应等价。

## 保守优化与激进优化

保守优化：

- 局部代数恒等式。
- 无副作用 DCE。
- 可证明 no/must-alias 的 load/store rewrite。
- 唯一 preheader/latch 的简单 loop strength reduction。
- 不改变浮点舍入点。

激进优化：

- partial evaluation。
- helper function specialization。
- SCEV-lite + loop transforms。
- live range split。
- branch layout based on estimated frequency。

统计和 benchmark 纪律：

- loop/unroll pass 必须暴露候选数、成功数和主要拒绝原因。`LoopUnroll` 当前记录
  `candidates`、`unrolled`、`rejected_memory`、`rejected_size`、
  `rejected_scalar_recurrence` 等 counter，用来
  区分 pass 没命中、被 memory cost 保守拒绝，还是 rewrite 本身失败。
- counter 只是诊断信号，不是收益证明。只有汇编有实际变化且 functional gate
  全绿后，才能进入 RISC-V1/2 分数 A/B。

提交策略：

- 保守优化和激进优化分开。
- 激进优化必须有 targeted benchmark 和 negative tests。
- 一旦证明条件不满足，pass 应直接放弃，不做“看起来差不多”的改写。
