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
- 后续 range 分析应采用 interval lattice，而不是用字符串模式猜测。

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
- LICM 可把 loop-invariant load 移出循环，前提是循环内没有 may-alias write，也没有可能改写该内存的 call。

离散数学视角：

- Memory fact 是从 `MemoryKey` 到 `Value` 的有限映射。
- Store 对所有 may-alias key 做 kill。
- Load 只能读取 still-valid fact。
- Call 在没有 side-effect/noalias 证明时 kill 所有 memory fact。

保守化边界：

- 函数参数 pointer 默认 may-alias。
- 动态数组下标默认 may-alias，除非有 range 和 base 证明。
- runtime call 默认有副作用，不能跨 call 保留 memory fact。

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

StarLight 当前 `LoopAddressStrengthReduce` 已能识别一部分 `base[row + j + c]` 和递推 pointer。后续 SCEV-lite 应覆盖：

- 唯一 preheader。
- 唯一 latch。
- step 是 loop-invariant 常量。
- exit condition 使用同一个 IV。
- 地址表达式是 affine form。

安全规则：

- 不处理可能 overflow 语义改变的非模算术比较。
- 不处理 body 内会改写 base pointer 的循环。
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
- 第一批 consumer 是 `%/2^k` 与 `/2^k` 的非负性证明；不是数组越界证明，
  也不是 MemorySSA。

UseDef 是另一个基础分析：`src/mir/analysis/use_def.rs` 只记录 local 的
definition/use/write location。它不证明内存别名，也不把 store through pointer
当作 scalar local definition；memory 相关事实仍由 `AliasFacts` 负责。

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

后续应补：

- loop-depth weighted use density。
- copy/phi coalescing preference。
- call-clobber/callee-save 更精确成本。
- live range split，而不是只整体 spill。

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
- range-aware branch folding。
- SCEV-lite + loop transforms。
- live range split。
- branch layout based on estimated frequency。

提交策略：

- 保守优化和激进优化分开。
- 激进优化必须有 targeted benchmark 和 negative tests。
- 一旦证明条件不满足，pass 应直接放弃，不做“看起来差不多”的改写。
