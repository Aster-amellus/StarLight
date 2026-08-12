# Machine Optimizations

本章说明 StarLight 后端 Machine 层的主要优化。每个优化都按同一条线索描述：识别条件、数学或语义模型、图结构改写、实现效果、回滚条件和源码证据。

Machine 优化的真实调度入口是 `src/codegen/riscv/lib.rs:34` 的 `emit_program`。主要实现文件：

- `src/codegen/riscv/machine/combine.rs`
- `src/codegen/riscv/machine/loop_invariant.rs`
- `src/codegen/riscv/machine/loop_cursor.rs`
- `src/codegen/riscv/machine/global_anchor.rs`
- `src/codegen/riscv/machine/schedule.rs`
- `src/codegen/riscv/machine/emit.rs`

## 1. 分类总览

| 类别 | 优化 | 入口 | 运行条件 |
| --- | --- | --- | --- |
| 常见通用优化 | 生产者-拷贝合并 | `combine_machine_producer_copies` | 总是运行 |
| 常见通用优化 | 物理生产者-拷贝合并 | `fold_physical_producer_copies` | 寄存器分配后运行 |
| 常见通用优化 | load-use 调度 | `schedule_machine_function` | 寄存器分配前后运行 |
| 常见通用优化 | 块布局和 fallthrough 消除 | `emit_machine_function` | 汇编发射时运行 |
| 高级循环优化 | 循环分支旋转 | `rotate_machine_loop_branches` | 总是运行，使用 CFG |
| 高级循环优化 | 简单循环常量提升 | `hoist_machine_simple_loop_constants` | `-O1` |
| 高级循环优化 | 自然循环常量提升 | `hoist_machine_natural_loop_constants` | `-O1` |
| 高级循环优化 | 循环不变除数强度削弱 | `strength_reduce_machine_loop_divisors` | `-O1` |
| 高级循环优化 | 循环控制归纳变量消除 | `eliminate_machine_loop_control_iv` | `-O1` |
| 特殊后端优化 | 全局地址局部化 | `localize_owned_global_addresses` | `-O1` 全局地址阶段 |
| 特殊后端优化 | 块内全局地址共享 | `share_block_local_global_addresses` | `-O1` 全局地址阶段 |
| 特殊后端优化 | 自然循环全局地址共享 | `share_bounded_natural_loop_global_addresses` | `-O1`，带寄存器分配门禁 |
| 特殊后端优化 | 支配全局锚点共享 | `share_dominating_global_anchor` | `-O1`，带寄存器分配门禁 |
| 特殊后端优化 | 发射后物理恒等式折叠 | `fold_post_schedule_physical_identities` | 寄存器分配和最终调度后 |

注意：`rotate_machine_loop_branches` 在当前主路径中不受 `options.optimize` 限制，见 `src/codegen/riscv/lib.rs:60`。它会在非 `-O1` 路径中也运行。

## 2. 共同分析基础

### 2.1 Machine CFG

Machine CFG 分析在 `src/codegen/riscv/machine/cfg.rs`。它构造：

```text
G = (B, E)
succ[b] = b 的后继集合
pred[b] = b 的前驱集合
dom[b] = 支配 b 的块集合
reachable[b] = b 是否从入口可达
```

`MachineCfgFacts::new` 会检查显式后继和终结后继一致。这个检查非常重要：Machine 优化经常删除、插入或反转分支，如果只改了块尾而没改完整目标集合，后续 loop analysis、liveness、发射器都会建立在错误图上。

### 2.2 自然循环

自然循环分析在 `src/codegen/riscv/machine/loop_info.rs`。一个 backedge 满足：

```text
latch -> header
header dominates latch
```

从 latch 沿前驱反向闭包收集块，得到循环体。`MachineNaturalLoop` 保存：

- `header`
- `blocks`
- `latches`
- `preheader`
- `depth`

循环按深度从深到浅排序。这样内层循环优化优先，避免外层改写破坏内层收益。

### 2.3 Liveness 和寄存器压力

Machine 优化不只判断语义等价，还要避免把局部代码变快但导致寄存器溢出。常见做法：

1. 用 liveness 估计候选点的活跃虚拟寄存器集合。
2. 预留少量寄存器压力余量。
3. 对高风险循环改写，复制函数生成 candidate。
4. 在 candidate 上运行 verifier 和真实 GreedyRA。
5. 如果 candidate 的分配成本更高，回滚。

真实成本比较在 `src/codegen/riscv/lib.rs:554` 的 `allocation_cost_is_higher`：

```text
先比较 spilled 虚拟寄存器数量
再比较统计中的 spilled 数量
再比较 rewrite rounds
再比较 reloads
再比较 spill stores
再比较 split plans
```

循环改写还有更严格的门禁，见 `src/codegen/riscv/lib.rs:587` 的 `machine_loop_rewrite_allocation_is_admissible`。它还比较 callee-saved 寄存器集合和 frame layout，避免循环优化引入更多保存恢复成本。

## 3. 生产者-拷贝合并

### 3.1 识别条件

入口是 `combine_machine_producer_copies`，见 `src/codegen/riscv/machine/combine.rs:580`。它识别：

```text
producer dst <- ...
copy     new <- dst
```

条件：

- `copy` 紧跟 producer。
- `dst` 只有这一次使用。
- producer 是可改目的寄存器的无副作用指令。
- 改写后的寄存器类别一致。

寄存器分配后的物理版本是 `fold_physical_producer_copies`，见 `src/codegen/riscv/machine/combine.rs:607`。它允许在距离不超过 6 条指令内寻找 copy，但会检查分支、调用、寄存器读写和 live-out 风险。

### 3.2 数学模型

原序列：

```text
t = f(x)
y = t
```

如果 `t` 没有其他使用，则等价于：

```text
y = f(x)
```

这是单赋值临时值消除。它不改变 `f` 的值，只改变结果落在哪个寄存器。

### 3.3 图结构改写

数据依赖图中原来有边：

```text
producer -> copy -> users(y)
```

改写后变成：

```text
producer -> users(y)
```

copy 节点被删除，producer 的定义点从 `dst` 重定向到 `new`。

### 3.4 实现效果

收益是删除 `mv` 或 `fsgnj.s`，同时降低寄存器分配前的临时值数量。寄存器分配后的版本还能清理调度和分配后暴露出来的物理 copy。

## 4. 循环分支旋转

### 4.1 识别条件

入口是 `rotate_machine_loop_branches`，见 `src/codegen/riscv/machine/combine.rs:56`。它先尝试精确的双块循环，再尝试扩展形状。核心条件：

- CFG 可构建。
- 存在循环 header、latch、preheader 和 exit。
- header 是进入循环前的 guard。
- latch 有回到 header 的 backedge。
- 循环区域在去掉 header backedge 后结构清楚，不能有无法解释的旁路入口。
- 扩展候选不能跨调用。
- header 中只允许可安全复制或移动的简单常量材料化和分支。
- 循环体不能重新定义 header guard 使用的常量。

相关实现包括候选应用 `apply_rotation_candidate`，见 `src/codegen/riscv/machine/combine.rs:129`；候选分析在 `src/codegen/riscv/machine/combine.rs:212` 附近。

### 4.2 数学模型

原始 top-tested loop：

```text
preheader:
  goto header

header:
  if !cond(i): goto exit
  goto body

body:
  work
  i = next(i)
  goto header
```

旋转为 bottom-tested loop：

```text
preheader:
  if !cond(i): goto exit
  goto body

body:
  work
  i = next(i)
  if cond(i): goto body
  goto exit
```

语义不变量：

```text
进入 body 的条件不变
每次迭代结束后对下一次迭代条件求值
零次迭代路径仍从 preheader guard 直接到 exit
```

### 4.3 图结构改写

CFG 改写如下：

```text
preheader -> header -> body -> header -> exit
```

变成：

```text
preheader -> body 或 exit
body -> body 或 exit
```

header 保留为零次迭代 guard 或被并入 guard 逻辑，latch 的旧 backedge 被替换为 bottom branch 加 exit jump。

### 4.4 实现效果

收益是减少每次迭代的无条件跳转，使热循环路径更接近：

```text
work
branch back
```

这对 BOOM v3 这类目标有利，因为循环体末尾的单个条件回边更容易被分支预测和取指处理。

测试覆盖包括：

- `machine_loop_rotation_keeps_guard_and_builds_bottom_backedge`
- 拒绝 bypass、稀疏布局、多 backedge、循环体重定义常量等负例。
- 接受 diamond 形状和候选排序、候选数量上限。

这些测试在 `src/codegen/riscv/machine/combine.rs` 的单元测试中。

## 5. 循环常量提升

循环常量提升分为简单形状和自然循环形状。

### 5.1 简单循环常量提升

入口是 `hoist_machine_simple_loop_constants`，见 `src/codegen/riscv/machine/loop_invariant.rs:520`。

识别条件：

- CFG 可构建。
- 循环是旧式单块或 split-copy latch 形状。
- 有唯一循环外 preheader。
- preheader 以分支结尾，可在分支前插入指令。
- 循环内没有调用。
- 候选是大整数 `LoadImm` 或地址 scale `Slli`。
- 候选定义在循环内唯一，所有使用都在循环内且位于定义之后。
- 候选输入对循环不变。
- 提升后寄存器压力不超过保守余量。

数学模型：

```text
如果 v = c 且 c 不依赖循环迭代
则每次迭代计算 v 等价于循环前计算一次 v
```

图改写：

```text
preheader -> loop
loop:
  v = const
  use(v)
  backedge
```

变成：

```text
preheader:
  v = const
  goto loop
loop:
  use(v)
  backedge
```

实现效果是从循环体删除重复常量材料化。由于被提升值跨迭代活跃，寄存器压力可能上升，所以实现会模拟 live set 并保留压力余量。

### 5.2 自然循环常量提升

入口是 `hoist_machine_natural_loop_constants`，见 `src/codegen/riscv/machine/loop_invariant.rs:794`。

识别条件：

- `MachineLoopInfo` 能识别自然循环。
- 循环有 preheader。
- 循环体和 preheader 无调用。
- 候选循环块可达且被 header 支配。
- 候选常量按“立即数和类型”分组，同组出现次数至少 2。
- 每个候选定义唯一，所有使用在循环内并被定义支配。
- 每个函数最多选择一个收益最高的常量类。

数学模型和简单提升相同，但图范围扩展为自然循环：

```text
L = 自然循环块集合
v = c 在 L 内重复出现
c 不依赖 L 内任何定义
```

改写为在 preheader 中定义一次 `v_anchor = c`，再把循环中的重复定义替换为 copy 或直接使用 anchor。

这个 pass 在 `src/codegen/riscv/lib.rs:142` 到 `src/codegen/riscv/lib.rs:181` 受真实寄存器分配门禁保护。如果候选版本 verifier 失败、寄存器分配失败、溢出更多，或者 callee-saved/frame 成本变高，就回滚。

## 6. 循环不变除数强度削弱

入口是 `strength_reduce_machine_loop_divisors`，见 `src/codegen/riscv/machine/loop_invariant.rs:127`。主路径在 `src/codegen/riscv/lib.rs:83` 到 `src/codegen/riscv/lib.rs:124` 对它做 verifier、调度、寄存器分配和成本回滚。

### 6.1 识别条件

候选必须满足：

- 函数中存在动态 `divw` 或 `remw`。
- `MachineLoopInfo` 能识别自然循环。
- 循环有 preheader 和真实入口插入点。
- 循环和 preheader 无调用。
- 被优化指令是 `Divw` 或 `Remw`。
- 操作数是虚拟 I32 寄存器。
- 除数在循环真实入口处不变。
- 同一除数至少对应两个候选，或候选位于嵌套循环中。

浅层单个除法通常不优化，因为预计算 reciprocal 的固定成本可能超过收益。

### 6.2 数学模型

对于 32 位有符号除法，后端先把除数转为安全的无符号绝对值：

```text
d_abs = abs(d)
d_safe = max(d_abs, 1)
M = ceil(2^63 / d_safe)
```

对被除数：

```text
a_abs = abs(n)
q_abs = high64((2 * a_abs) * M)
```

然后根据 `n` 和 `d` 的符号恢复商的符号。余数使用：

```text
r = n - q * d
```

实现还保留 RISC-V `divw`、`remw` 的边界语义，包括除数为 0 和 `i32::MIN / -1`。这不是近似优化，而是把除法模型拆成 reciprocal 预计算、乘高位和符号修正。

### 6.3 图结构改写

原循环：

```text
preheader -> loop
loop:
  q1 = n1 / d
  r1 = n1 % d
  q2 = n2 / d
  backedge
```

改写为：

```text
preheader:
  setup(d): sign, abs, safe_divisor, M
  goto loop

loop:
  q1 = fast_div(n1, setup)
  r1 = n1 - q1 * d
  q2 = fast_div(n2, setup)
  backedge
```

如果同一 numerator 同时有 div 和 rem，余数会复用商，避免重复构造 fast quotient。

### 6.4 跨循环共享

实现还支持浅层不相交自然循环之间共享同一除数的 setup。条件是：

- 循环块集合两两不相交。
- preheader 处在支配链中，能为后续循环提供 setup。
- 共享路径上无调用。
- 除数在所有相关入口处不变。

这样把固定 setup 成本摊到多个循环或更深循环中。

### 6.5 实现效果和风险

收益是把高延迟 `divw`、`remw` 从热循环中替换为乘高位、移位、逻辑和加减。风险是 setup 增加寄存器压力，因此主路径会对候选版本运行调度和 GreedyRA。如果分配成本变高，回滚。

测试覆盖包括默认流水线动态 div/rem、拒绝跨调用共享、拒绝浅层单个候选、拒绝变动除数等，主要在 `src/codegen/riscv/machine/loop_invariant.rs` 和 `tests/mir_riscv.rs`。

## 7. 循环控制归纳变量消除

入口是 `eliminate_machine_loop_control_iv`，见 `src/codegen/riscv/machine/loop_cursor.rs:92`。主路径在 `src/codegen/riscv/lib.rs:203` 到 `src/codegen/riscv/lib.rs:281`，包含普通候选、保留入口 guard 的 fallback，以及真实寄存器分配门禁。

### 7.1 识别条件

候选循环必须是旋转后的单块 self-loop：

```text
preheader -> loop 或 exit
loop -> loop 或 exit
```

并满足：

- 循环只有一个非自身前驱。
- 循环和 preheader 无调用。
- preheader 尾部 guard 形如 `iv >= bound -> exit; jal loop`。
- loop 尾部 guard 形如 `iv < bound -> loop; jal exit`。
- `iv` 是 I32。
- `bound` 不在循环内定义。
- `iv` 初始值为 0。
- 循环内有 `next = iv + 1` 和 latch copy `iv = next`。
- `iv` 只被更新、入口 guard 和底部分支使用，不被循环体业务逻辑使用。
- 同一循环中存在指针 cursor 递推：`cursor_next = cursor + step`，step 是正的 2 的幂且不超过立即数范围。

`find_control_recurrence` 和 `find_cursor_recurrence` 分别识别整数控制归纳变量和指针 cursor 递推。

### 7.2 数学模型

原控制模型：

```text
i0 = 0
while i < bound:
  use(cursor)
  cursor = cursor + step
  i = i + 1
```

如果 `i` 不参与业务计算，只控制迭代次数，则可以用结束指针替代：

```text
end = cursor0 + bound * step
while cursor != end:
  use(cursor)
  cursor = cursor + step
```

等价条件：

```text
第 k 次迭代开始时 cursor_k = cursor0 + k * step
i_k = k
i_k < bound 当且仅当 cursor_k != cursor0 + bound * step
```

实现还检查地址位移安全：最大位移 `i32::MAX * step` 不会超过 `u64` 可表示范围。

### 7.3 图结构改写

preheader 插入：

```text
offset = bound << log2(step)
end = cursor0 + offset
```

loop 内删除：

```text
i = 0
i_next = i + 1
i = i_next
i < bound
```

底部分支改成：

```text
bne cursor_next, end, loop
```

如果删除入口 guard 会增加风险，主路径会尝试保留入口 guard 的 fallback，见 `src/codegen/riscv/lib.rs:246` 到 `src/codegen/riscv/lib.rs:255`。

### 7.4 实现效果

收益是从每次迭代中删除整数归纳变量更新和整数比较，把控制条件绑定到已经存在的地址 cursor 上。这对数组线性扫描尤其有效。

风险是新增 `end` 指针会延长活跃区间，可能增加寄存器压力。因此主路径对改写后函数做 verifier、调度和 GreedyRA；成本变高则回滚到 baseline。

## 8. 全局地址优化

全局地址优化在 `src/codegen/riscv/machine/global_anchor.rs`。它的目标是减少重复 `la`、`lla` 地址材料化，并把同一 section 内相近全局的地址表示成锚点加偏移。

重要常量在 `src/codegen/riscv/machine/global_anchor.rs:20` 到 `src/codegen/riscv/machine/global_anchor.rs:29`：

```text
最多分析 4096 个地址定义
最多跟踪 256 个被引用全局
最多处理 256 个 CFG 块
块内共享至少节省 4
循环共享至少节省 2
```

### 8.1 全局地址布局和局部化

`GlobalAddressLayout::new` 在 `src/codegen/riscv/machine/global_anchor.rs:55`。它为编译器自有全局对象计算：

```text
section(global) in {data, rodata, bss}
offset(global)
align(global)
local_label(global)
```

`localize_owned_global_addresses` 在 `src/codegen/riscv/machine/global_anchor.rs:267`。它把编译器自有符号的 `LoadAddress Symbol` 改成局部 label 形式，后续发射可以使用 `lla`。

语义模型：

```text
address(symbol) = address(local_label(symbol))
```

前提是该 symbol 属于编译器当前输出的全局对象，而不是外部运行库符号。

### 8.2 块内全局地址共享

入口是 `share_block_local_global_addresses`，见 `src/codegen/riscv/machine/global_anchor.rs:169`。

识别条件：

- 在同一个 Machine block 内。
- 在无调用的连续 segment 中。
- 多次 `LoadAddress` 指向同一编译器自有符号。
- 前一个地址值仍可用，且不会被调用破坏。

数学模型：

```text
p1 = &g
p2 = &g
use(p2)
```

等价于：

```text
p1 = &g
p2 = p1
use(p2)
```

如果后续使用可以直接改成 `p1`，则 copy 还可能被其他 pass 删除。

图结构改写是把同一基本块 segment 内的重复地址定义合并到第一个地址定义上。遇到 call 清空可用集合，因为调用会破坏 caller-saved 寄存器并改变寄存器分配环境。

### 8.3 自然循环全局地址共享

入口是 `share_bounded_natural_loop_global_addresses`，见 `src/codegen/riscv/machine/global_anchor.rs:355`。

识别条件：

- CFG 和 `MachineLoopInfo` 可构建。
- 循环有 preheader 和合法插入点。
- 循环和 preheader 无调用。
- 循环内多次加载同一编译器自有全局地址。
- 原定义唯一，所有使用在循环内且被定义支配。
- 候选数量有上限，当前最多选 2 个候选。
- 被改写块集合不能与已接受候选重叠。

数学模型：

```text
对循环 L:
forall iteration k, &g 的值不随 k 改变
```

因此：

```text
loop:
  p = &g
  use(p)
```

可改为：

```text
preheader:
  p0 = &g
loop:
  use(p0)
```

这是循环不变量提升在地址材料化上的专门版本。

主路径在 `src/codegen/riscv/lib.rs:345` 到 `src/codegen/riscv/lib.rs:405` 对这个优化做真实寄存器分配门禁。如果批量候选失败，还会尝试一个候选的版本。

### 8.4 支配全局锚点共享

入口是 `share_dominating_global_anchor`，见 `src/codegen/riscv/machine/global_anchor.rs:700`。

识别条件：

- 多个全局在同一 section。
- 它们的 section offset 差值能放入 12 位有符号立即数。
- 需求块存在共同支配点，或可以选择唯一循环 preheader。
- 候选节省满足阈值。
- CFG 块数和全局数量不超过保守上限。

数学模型：

```text
addr(g_i) = addr(anchor) + (offset(g_i) - offset(anchor))
```

当差值是 12 位立即数时，load/store 可以直接使用：

```text
lw dst, delta(anchor_reg)
sw src, delta(anchor_reg)
```

或把原地址定义改成：

```text
addr_i = anchor_reg + delta
```

图结构改写：

```text
dom_block:
  anchor = &g_anchor

use_block:
  p_i = &g_i
  load 0(p_i)
```

变成：

```text
dom_block:
  anchor = &g_anchor

use_block:
  load delta(anchor)
```

如果不能直接折进内存操作，则生成 `addi p_i, anchor, delta`。候选选择在 `src/codegen/riscv/machine/global_anchor.rs:1049` 附近，收益大致按直接内存折叠和地址定义删除计分，再扣除新增 anchor 的成本。

实现效果是减少全局地址材料化，尤其对多个数组或标量位于同一 section 且距离较近的程序有效。风险同样是 anchor 寄存器活跃区间变长，所以主路径使用寄存器分配结果回滚。

相关端到端测试包括：

- `default_pipeline_admits_two_independent_loop_global_addresses`
- `optimized_codegen_does_not_share_an_anchor_across_data_and_bss`
- `optimized_codegen_does_not_share_an_anchor_across_far_arrays`

这些测试在 `tests/mir_riscv.rs`。

## 9. Machine 调度

入口是 `schedule_machine_function`，见 `src/codegen/riscv/machine/schedule.rs:23`。它按基本块局部调度，不跨块移动。

常量：

```text
MAX_LOAD_USE_GAP = 2
MAX_LATE_FILLER_LOOKAHEAD = 24
```

见 `src/codegen/riscv/machine/schedule.rs:15` 到 `src/codegen/riscv/machine/schedule.rs:21`。

### 9.1 load-use 间隔填充

识别条件：

- 有 load 指令。
- load 后 1 到 2 条指令内出现依赖该 load 结果的使用。
- load 和使用之间或使用之后存在可移动的独立指令。
- 候选指令不是内存、调用、浮点状态、CSR、system、AUIPC 或固定寄存器边界敏感指令。

数学模型：

```text
load r <- [addr]
use r
independent work
```

如果 `work` 不读写 `r`，也不和 `load`、`use` 有内存或控制副作用，则可改成：

```text
load r <- [addr]
work
use r
```

这是保持偏序依赖的局部拓扑排序。

### 9.2 后期物理整数填充

`fill_late_physical_integer_work` 在 `src/codegen/riscv/machine/schedule.rs:55`。它只在所有寄存器已经是物理寄存器时运行，优先移动形如：

```text
addi dst, dst, imm
addiw dst, dst, imm
```

的整数 self-update 到 load-use 空隙中。这样可以隐藏 load 延迟，同时不引入新的虚拟寄存器压力。

### 9.3 实现效果和边界

调度收益来自减少流水线停顿，不改变指令数量。它的风险是非法重排，因此实现保守排除：

- 内存顺序不确定的移动。
- 调用边界。
- 分支边界。
- CSR 和 system 指令。
- 浮点状态敏感操作。
- pre-RA 混合虚拟寄存器和物理 ABI 捕获边界。

相关测试集中在 `tests/mir_riscv.rs` 的调度测试段，覆盖正例、内存负例、调用负例和 ABI 边界。

## 10. 发射后物理恒等式折叠

入口是 `fold_post_schedule_physical_identities`，见 `src/codegen/riscv/machine/combine.rs:638`。它在寄存器分配和最终调度后运行，只处理物理寄存器。

### 10.1 识别条件

当前实现包含三类常见折叠：

| 模式 | 等价改写 |
| --- | --- |
| 零材料化后立即 store | 使用 `zero` 作为 store 源 |
| 地址 `addi base, imm` 后内存访问 | 把 imm 折进 load/store offset |
| 同目的整数表达式重复计算 | 删除后一个冗余计算 |

扫描距离有上限，当前为 6 条指令。遇到分支、调用、隐式副作用、寄存器 live 风险、callee-saved 或 frame 约束时停止。

### 10.2 数学模型

地址折叠模型：

```text
p = base + k
load [p + m]
```

如果 `k + m` 仍能放进 RV load/store 的立即数字段，则等价于：

```text
load [base + (k + m)]
```

零 store 模型：

```text
x = 0
store x, [addr]
```

等价于：

```text
store zero, [addr]
```

同目的重复表达式模型：

```text
r = f(a, b)
... 不改变 r, a, b, flags 或内存相关语义
r = f(a, b)
```

后一个定义可删除。

### 10.3 图结构改写

这类优化不是 CFG 改写，而是基本块内数据依赖图缩短：

```text
producer -> consumer
```

变成：

```text
consumer 直接使用 producer 的输入或架构零寄存器
```

实现效果是减少最终汇编中的 `li 0`、`addi`、重复算术和物理 copy。由于已经是物理寄存器阶段，pass 必须额外检查真实寄存器覆盖和 ABI 约束。

测试在 `src/codegen/riscv/machine/combine.rs` 中覆盖零 store、地址 offset 折叠、冗余表达式、branch/call 阻断、live-out 风险和 callee-saved/frame 风险。

## 11. 块布局和 fallthrough 优化

块布局属于发射阶段，不是独立 pass，但它会改变汇编中的跳转数量。实现位于 `src/codegen/riscv/machine/emit.rs`。

### 11.1 识别条件

发射器根据 `estimate_machine_block_frequency` 估计块频率，并选择 preferred successor。相关测试 `layout_prefers_the_deeper_loop_successor` 在 `src/codegen/riscv/machine/emit.rs` 的单元测试中。

`fallthrough_tail` 在 `src/codegen/riscv/machine/emit.rs:122` 到 `src/codegen/riscv/machine/emit.rs:157` 识别：

- 无条件 jump 的目标正好是下一个物理布局块。
- 条件分支目标是下一个块，可以反转条件让另一路 fallthrough。

### 11.2 数学模型

控制流图边不变，只改变线性布局和分支编码：

```text
B_i -> B_{i+1}
```

如果目标就是下一块，显式跳转可以删除，因为程序计数器自然落入下一块。

条件分支反转模型：

```text
if c goto Next else Other
Next:
```

等价于：

```text
if !c goto Other
Next:
```

### 11.3 实现效果

收益是减少无条件跳转，并让热后继尽量成为 fallthrough。这个优化不需要寄存器分配门禁，因为它不改变寄存器 live range，只改变块顺序和分支文本。

## 12. 回滚和诊断

Machine 层高风险优化通常遵循：

```text
baseline = function.clone()
candidate = rewrite(baseline)
verify(candidate)
schedule(candidate)
allocate(candidate)
if allocation_cost(candidate) > allocation_cost(baseline):
    rollback
else:
    keep
```

主路径中可观察的主要诊断开关包括：

| 环境变量 | 作用 |
| --- | --- |
| `STARLIGHT_MACHINE_STAGE_STATS` | 打印每个 Machine 阶段的规模和耗时。 |
| `STARLIGHT_MACHINE_COMBINE_STATS` | 打印 Machine combine、循环旋转等统计。 |
| `STARLIGHT_MACHINE_LOOP_STATS` | 打印循环常量、除数和 cursor 优化的命中与拒绝统计。 |
| `STARLIGHT_MACHINE_SCHEDULE_STATS` | 打印寄存器分配前后调度统计。 |
| `STARLIGHT_MACHINE_GLOBAL_ANCHOR_STATS` | 打印全局地址本地化、共享、回滚和拒绝统计。 |
| `STARLIGHT_MACHINE_GREEDY_STATS` | 打印 GreedyRA 统计。 |
| `STARLIGHT_MACHINE_GREEDY_DUMP` | 打印寄存器分配后的 Machine dump。 |
| `STARLIGHT_MACHINE_GREEDY_TRACE` | 打印 GreedyRA 内部阶段和长分配循环的耗时进度。 |

这些诊断输出是 stderr 辅助信息，不改变 `-o` 的输出契约。

## 13. 答辩时的主线

可以按这条主线解释 Machine 优化：

1. Machine IR 是带 CFG、虚拟寄存器、隐式寄存器和伪指令的结构化后端 IR。
2. 通用优化先删局部冗余，例如 producer-copy、post-RA copy、地址折叠。
3. 循环优化使用 CFG、dominance、natural loop 和 liveness，目标是减少每次迭代执行的指令。
4. 全局地址优化使用 section offset 和 dominance，把重复 `la` 降成一次 anchor 加小偏移。
5. 调度不改变语义，只在基本块内做依赖保持的拓扑重排，重点填 load-use 空隙。
6. 高风险优化都经过 verifier 和真实寄存器分配门禁，避免用更多 spill 或 callee-saved 成本换取表面指令减少。

## 14. 代码和测试索引

| 主题 | 源码 | 测试 |
| --- | --- | --- |
| 主调度顺序 | `src/codegen/riscv/lib.rs` | `tests/mir_riscv.rs` |
| CFG 和支配 | `src/codegen/riscv/machine/cfg.rs` | Machine pass 单元测试 |
| 自然循环 | `src/codegen/riscv/machine/loop_info.rs` | Machine pass 单元测试 |
| copy 和后期折叠 | `src/codegen/riscv/machine/combine.rs` | `combine.rs` 单元测试 |
| 循环常量和除法 | `src/codegen/riscv/machine/loop_invariant.rs` | `loop_invariant.rs`, `tests/mir_riscv.rs` |
| 循环 cursor | `src/codegen/riscv/machine/loop_cursor.rs` | `loop_cursor.rs` 单元测试 |
| 全局地址 | `src/codegen/riscv/machine/global_anchor.rs` | `global_anchor.rs`, `tests/mir_riscv.rs` |
| 调度 | `src/codegen/riscv/machine/schedule.rs` | `tests/mir_riscv.rs` |
| 块布局和发射 | `src/codegen/riscv/machine/emit.rs` | `emit.rs` 单元测试 |

建议验证命令：

```sh
cargo test --test mir_riscv
cargo test --test machine_liveness
```
