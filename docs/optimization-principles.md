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

- 默认后端统一经由 SSA-to-LIR。
- phi copy 压力要在 SSA cleanup、SSA-to-LIR、LIR cleanup 或 Machine coalescing 中处理。
- 不保留 direct MIR-to-LIR fallback 作为性能或正确性逃生路径。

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
行扫描或形参数组派生地址增加额外 live pointer。例外是同一个 innermost loop
有 2 到 4 个 stride-1 co-walking direct array candidate：这些地址共享同一个
induction，preheader 同时建立 row pointers，latch 同时 `+1` 元素推进。
离散地看，这是把一组地址函数

```text
addr_m(k) = base_m + row_m * row_stride + k
```

同时改写成 recurrence

```text
ptr_m(0) = addr_m(0)
ptr_m(k+1) = ptr_m(k) + 1
```

当候选数在小常数范围内时，新增 live pointer 数有上界，而每轮去掉的
`row_stride * row + k` 地址计算也有同样数量级，适合矩阵行扫描类循环。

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

对 loop 的代码增长型变换已经从稳定流水线移除。当前默认优化只保留
`LoopSimplify`、保守 LICM、地址 strength reduction 和标量 strength reduction；
这些 pass 都要求唯一 preheader、清晰的 induction 状态和可解释的 alias 边界。
如果未来恢复展开、旋转或提前退出类变换，必须先给出新的收益模型、统计 counter
和 backend/liveness 验证，而不是复用已经退役的样例驱动规则。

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

- loop 和 memory pass 必须暴露候选数、成功数和主要拒绝原因，用来区分 pass
  没命中、被 legality/cost gate 拒绝，还是 rewrite 本身失败。
- counter 只是诊断信号，不是收益证明。只有汇编有实际变化且 functional gate
  全绿后，才能进入 RISC-V1/2 分数 A/B。

提交策略：

- 保守优化和激进优化分开。
- 激进优化必须有 targeted benchmark 和 negative tests。
- 一旦证明条件不满足，pass 应直接放弃，不做“看起来差不多”的改写。
