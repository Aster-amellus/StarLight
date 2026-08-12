# MIR 分析框架

本章解释 StarLight 在 MIR 层用来证明优化合法性的分析框架。这里的 MIR 指 `src/mir/tree.rs` 中的控制流图中间表示，优化 pass 通过 `src/mir/pass_manager.rs` 调度，分析事实主要来自 `src/mir/analysis/` 和少量 `src/mir/core/` 辅助模块。

本章的基本规则是：分析事实只回答“改写是否等价”。它们不能单独说明“值得优化”。收益判断来自 pass 内部的局部上限和外部最终汇编、运行时间证据。遇到 `Unknown`、不完整分析、别名不精确、循环形状不规范、地址可能变化、调用效果未知时，当前代码通常选择拒绝候选。

## 入口和缓存边界

### Pass manager 的真实职责

`MirAnalysisManager` 缓存八类函数级分析：控制流图 `Cfg`、支配树 `DominatorTree`、自然循环 `LoopInfo`、循环嵌套 `LoopNestAnalysis`、别名事实 `AliasFacts`、范围事实 `RangeFacts`、标量演化 `ScevAnalysis`、轻量 MemorySSA `MemorySsaLite`。枚举和缓存字段在 `src/mir/pass_manager.rs:18`、`src/mir/pass_manager.rs:122`。

每个缓存条目带两个 epoch：

- program epoch：全程序级变化会使同一种分析在所有函数中失效。
- function epoch：`PassOutcome::Functions` 能只使某些函数的分析失效。

数学模型可以写成：

```text
cache_key = (function_symbol, analysis_kind)
cache_valid iff cached_epoch == (program_epoch[kind], function_epoch[function, kind])
```

`cached_analysis` 在命中时增加 hit 计数，未命中时重建并增加 build/miss 计数，见 `src/mir/pass_manager.rs:362`。`--print-pass-stats` 或 `--time-passes` 会输出 `mir-analysis-stats`，对应 `AnalysisCacheStats::print_to_stderr`。

### ChangeSet 如何保护缓存

pass 不手写“保留哪些分析”，而是返回 `PassOutcome`，里面包含 `ChangeSet`。`ChangeSet` 有六个维度，定义在 `src/mir/passes/framework.rs:62`：

| 维度 | 含义 | 典型后果 |
| --- | --- | --- |
| `cfg` | 基本块、边、终结符目标或可达性变化 | 所有 MIR 分析失效 |
| `scalar_values` | 标量定义或表达式变化 | `RangeFacts`、`ScevAnalysis`、`MemorySsaLite` 等依赖值的事实失效 |
| `address_values` | 地址表达式或指针来源变化 | `AliasFacts` 失效 |
| `memory_effects` | load/store/call 写效果变化 | `MemorySsaLite`、范围和演化相关事实失效 |
| `locals` | 本地变量声明、类型、对象形状变化 | `AliasFacts` 失效 |
| `function_list` | 函数集合变化 | 所有分析失效 |

`preserved_analyses_for` 的实际策略在 `src/mir/pass_manager.rs:416`：

- 无变化：保留全部分析。
- CFG 或函数列表变化：不保留任何缓存分析。
- 仅值或内存效果变化：保留 CFG、支配树、循环、循环嵌套。
- 仅内存读写增删且地址表达式和 locals 没变：可以继续保留 `AliasFacts`。
- `RangeFacts`、`ScevAnalysis`、`MemorySsaLite` 不在这个保守保留集合中。

依赖关系在 `src/mir/pass_manager.rs:439`。它强制递归保留：例如 `ScevAnalysis` 只有在 CFG、支配树、循环信息和自身都被认为保留时才有效；`MemorySsaLite` 依赖 CFG 和 `AliasFacts`。这避免了 pass 只声明保留上层分析却忘记下层输入已经变旧。

### 嵌套 pipeline

`ScalarCleanupPipeline` 和 `LoopOptimizerPipeline` 是嵌套 pass。它们通过 `run_one_mir_pass` 执行子 pass，子 pass 已经做过失效；父 pass 的 `PassInfo::as_nested_pipeline()` 告诉 manager 不要再次失效，见 `src/mir/passes/framework.rs:52` 和 `src/mir/pass_manager.rs:672`。父 pass 只汇总子 pass 的 `ChangeSet` 和统计计数。

答辩时可以这样解释：MIR pass manager 的核心不是调度列表，而是“每个改写都必须报告自己动了哪类语义结构”。缓存不是靠 pass 名称猜测保留，而是由 `ChangeSet` 到分析依赖图的函数决定。

## 控制流图和边槽

### 控制流图 `Cfg`

`Cfg` 保存每个基本块的唯一后继集合和唯一前驱集合，构造代码在 `src/mir/analysis/lib.rs:26`。它使用 `unique_terminator_successors`，所以同一个 switch 两条边都跳到同一块时，在 `Cfg` 中会合并成一个图后继。

数学模型：

```text
G = (B, E)
B = MIR basic blocks
E = {(b, s) | s appears in unique_terminator_successors(term(b))}
succ[b] = outgoing neighbors
pred[b] = incoming neighbors
```

算法是线性扫描所有基本块和终结符，复杂度近似 `O(number_of_blocks + number_of_edges)`。产物是两个 `Vec<Vec<BasicBlockId>>`，消费者包括支配树、循环发现、范围传播、MemorySSA 求解、局部活跃性和大量 CFG 改写 pass。

保守边界：`Cfg` 只表达图可达性，不保留边槽身份。需要精确改某条边时必须用 `src/mir/core/cfg.rs` 的 `EdgeSlot`。

### 边槽 `EdgeSlot` 与 `EdgeRef`

`EdgeSlot` 在 `src/mir/core/cfg.rs:4`，枚举 `Goto`、`CallNormal`、`SwitchFalse`、`SwitchTrue`、`SwitchIntDefault`、`SwitchIntCase(index)`。`terminator_edges` 返回带来源块、目标块、边槽的 `EdgeRef`，见 `src/mir/core/cfg.rs:86`。

数学模型：

```text
edge_ref = (from_block, to_block, slot)
slot identifies the mutable field inside terminator(from_block)
```

图改写时，`replace_edge_slot` 只改指定槽位，不会因为两个边目标相同而误改其他分支，见 `src/mir/core/cfg.rs:136`。循环出口重定向、纯调用循环 CSE、循环区域拆分都依赖这个结构。

保守边界：`unique_terminator_successors` 适合可达性；`terminator_edges` 适合 CFG 重写。如果一个 pass 需要保留 switch case 语义，不能只用唯一后继集合。

## 支配、支配边界和循环

### 支配树 `DominatorTree`

`DominatorTree` 在 `src/mir/analysis/lib.rs:72`。它先从入口块做可达性搜索，再用迭代数据流求每个块的支配集合。

数学定义：

```text
dom(entry) = {entry}
dom(b) = {b} union intersection(dom(p) for p in predecessors(b))
```

不可达块只支配自己。实现中 `doms[block][candidate]` 表示 candidate 是否支配 block。算法是朴素 bit-matrix 固定点，不是 Lengauer-Tarjan；空间为 `O(B^2)`，每轮近似 `O(E*B)`，在本编译器 MIR 规模下足够简单可控。立即支配者由严格支配集合中“最接近 block 的支配者”计算，见 `compute_idoms`。

支配边界 `dominance_frontier` 在 `src/mir/analysis/lib.rs:152`。对每个多前驱 join 块，从每个前驱沿立即支配链向上走，直到该 join 的立即支配者，把 join 加到沿途 runner 的 frontier。SSA phi 放置和答辩中的“为什么这个定义在这个 join 处需要合流”可以用这个模型解释。

保守边界：支配树依赖 CFG。任何 CFG 变化必须让它失效；`ChangeSet::cfg()` 会做到这一点。

### 自然循环 `LoopInfo`

`LoopInfo` 在 `src/mir/analysis/lib.rs:202`。它扫描每条边 `block -> target`，如果 `target` 支配 `block`，这条边就是回边。每条回边反向收集自然循环：

```text
loop(header, latch) starts with {header, latch}
while stack not empty:
    insert predecessors until reaching header
```

同一 header 的多个回边会合并成一个 `NaturalLoop`，`latches` 记录所有 latch，`blocks` 是自然循环闭包的并集。`NaturalLoop::unique_latch()` 只在恰好一个 latch 时返回值，多回边循环会保守拒绝，需要规范 latch 的消费者必须调用它，见 `src/mir/analysis/lib.rs:192`。

特殊处理：自循环不会把 header 的外部前驱吸进循环体，见 `collect_natural_loop` 的注释和逻辑。

消费者：`LoopSimplify`、LICM、强度削减、循环展开、循环域划分、状态递推、SCEV、仿射域提取。

保守边界：它只发现可由支配回边表达的自然循环。不可规约控制流、多个 latch、没有唯一外部前驱、退出形状复杂的循环，会被后续规范循环分析拒绝。

### 循环嵌套 `LoopNestAnalysis`

`LoopNestAnalysis` 在 `src/mir/analysis/loop_nest.rs:1`。它把每个自然循环的 block 集合看成集合，父循环是“严格包含当前循环且集合最小”的循环。数学模型：

```text
parent(L) = argmin size(P.blocks) such that L.blocks subset P.blocks and size(P)>size(L)
depth(root) = 1
depth(child) = depth(parent) + 1
```

如果两个循环集合交叉但互不包含，就不会虚构父子关系。`innermost_loop_for_block` 选择深度最大、同深度时块数更小的循环。`innermost_pairs` 只返回一个外层循环恰好有一个内层子循环且子循环自身无子循环的二层模式。

消费者：分支削减 jam、unroll-and-jam、循环域划分、后端前的循环深度收益估计、局部寄存器压力门。

保守边界：循环嵌套树只由自然循环集合包含关系给出，不等同于通用多面体循环树。交叉循环和复杂不可规约结构不会被当作合法嵌套。

### 规范循环和循环边界事实

规范循环主要在 `src/mir/core/loop_shape.rs` 和 `src/mir/core/loop_facts.rs`。本章只记录它与分析框架的关系。

`LoopRegion` 在 `src/mir/core/loop_facts.rs:13`，它把一个闭合区域建模成：

- `blocks`：区域成员集合。
- `entry_edges`：外部进入区域的边。
- `exit_edges`：从区域指向外部的显式边，边用 `EdgeRef` 保留槽位。
- `has_implicit_exit`：区域内部直接 `Return` 或 `Unreachable`。

`LoopValueContract` 在 `src/mir/core/loop_facts.rs:43`，它用活跃性和地址暴露扫描把循环局部值分成：

- `defined`：区域内定义的 locals。
- `inputs`：区域内使用但不在区域内定义的 locals。
- `carried`：在 header 入口仍活跃的区域定义。
- `outputs`：在某个出口 successor 活跃的区域定义。
- `address_exposed_defs`：定义值地址被取走，循环改写不能安全私有化。

数学模型：

```text
inputs  = uses(region) - defs(region)
carried = {x in defs(region) | x live_in(header)}
outputs = {(x, exit) | x in defs(region) and x live_in(exit)}
```

这些合同不是优化本身，而是循环删除、完整展开、保留 scalar remainder、unroll-and-jam 等改写的出口修复证明。

保守边界：有地址暴露定义或无法重建的 live-out 输出时，`scalar_remainder_contract`、`elimination_contract` 会返回错误，pass 必须拒绝。

## 局部活跃性和压力估计

MIR 的 `LocalLiveness` 在 `src/mir/core/liveness.rs:427`。它是 whole-function 的 mutable-local 活跃性，不是 SSA 活跃性。

基本方程：

```text
use[b] = block 内先于本块定义被读取的 locals
def[b] = block 内定义的 locals
live_out[b] = union(live_in[s] for s in succ[b])
live_in[b] = use[b] union (live_out[b] - def[b])
```

实现先扫描每个块收集 `uses` 和 `defs`，再按反向块序迭代到固定点，见 `src/mir/core/liveness.rs:440`。调用终结符的参数是 use，destination 是 definition。`peak_in_blocks` 反向模拟块内语句，估算整数和浮点 local 同时活跃峰值；`peak_in_blocks_with_forced_live` 可把一批 locals 强制视为区域内始终活跃，用来估算某个候选改写会不会增加压力。

消费者：循环分支无分支化、循环域划分、loop-carried store forwarding、循环展开等。它用于局部压力门，不替代后端寄存器分配。

保守边界：查询必须使用和构造时相同且未修改的函数和 CFG。若 pass 在分析后改了 CFG 或 locals，必须重新构建。

## 别名事实 `AliasFacts`

### 数学模型

`AliasFacts` 在 `src/mir/analysis/alias.rs:192`。它把内存对象分成两层：

- `MemoryBase`：对象来源，可能是 `Local(id)`、`Global(symbol)`、`DerefLocal(id)` 或 `Unknown`，见 `src/mir/analysis/alias.rs:48`。
- `MemoryKey`：更精确的内存位置，可能是 scalar local、global、指针解引用、本地常量索引路径或完整动态 place，见 `src/mir/analysis/alias.rs:9`。

别名结果是三值：

```text
NoAlias: 一定不重叠
MustAlias: 同一 key 或同一精确 local
MayAlias: 无法排除重叠
```

`bases_alias` 的核心策略在 `src/mir/analysis/alias.rs:375`：

- 两个不同 local base 不别名。
- local 和 global 不别名。
- 不同 global 不别名；同一个 global 返回 `MayAlias`，因为全局对象内部偏移可能不同。
- unknown 或 pointer-derived base 与其他对象返回 `MayAlias`。

### 指针来源传播

`pointer_base_facts` 对 pointer locals 做固定点传播，代码在 `src/mir/analysis/alias.rs:494`。模型是一个小格：

```text
Unseen < Known(base) < Unknown
Known(a) meet Known(b) = Known(a) if a == b else Unknown
```

函数参数里的 pointer 在入口就是 `Unknown`。`AddressOf(local/global/index)` 能产生已知 base；从内存 load 得到的 pointer 不继承“存储对象”的 base，因为读出来的是指针值，不是存储槽本身。

### 内存写建模

`MemoryClobber` 在 `src/mir/analysis/alias.rs:101`，用于描述一个写会推进哪些 MemorySSA 通道：

- `Exact { key, base, clobbers_unknown }`：有精确 key，并带对象 base 和是否需要 unknown barrier。
- `Base(base)`：只知道对象来源，不知道 exact key。
- `Unknown`：完整内存屏障。

`place_clobber` 和 `address_clobber` 分别处理直接 MIR place 写和 raw pointer store，见 `src/mir/analysis/alias.rs:313`。

消费者：load/store forwarding、dead store elimination、LICM 的内存移动、MemorySSA、RegionMemoryEffects、SmallObjectValueAnalysis、循环 carried store forwarding、unroll-and-jam 依赖查询。

保守边界：地址被取走的 local 不再是精确 scalar value；`Move` index、内存值 index、未知 pointer 参数、无法稳定表示的动态地址，都会降级为 unknown 或 may-alias。不要从变量名、数组名或 benchmark 名推断不别名。

## 范围事实 `RangeFacts`

### 抽象域

`RangeFacts` 在 `src/mir/analysis/range.rs:391`。每个 block 入口保存一个 `RangeState`，每个 local 有三类事实：

- `IntRangeFact::Range { min, max }` 或 `Unknown`。
- guaranteed low zero bits：值保证能被 `2^k` 整除，`k=32` 表示精确 i32 零。
- trackable：地址没有被物化、不会被间接写偷偷改变的 local 才能跟踪。

数学模型：

```text
interval lattice:
  exact/range facts ordered by containment
  unrelated ranges join to Unknown

low_zero_bits lattice:
  join = min(k1, k2)
  definition kills unless transfer proves exact copy/constant

trackable lattice:
  join = logical and
  false kills interval and low-zero facts
```

### 传播算法

`RangeFacts::new` 先用 `function_trackable_locals` 扫描地址暴露和 projected write，再从入口块开始工作队列传播，见 `src/mir/analysis/range.rs:398`。规模上限是 `MAX_RANGE_STATE_CELLS = 1_000_000`，超过就返回全 `None`，消费者必须当作未知。

普通 CFG join 用 `join_into`，支配回边用 `widen_into`。widen 的规则是：如果 incoming 下界变小，把下界放到 `i32::MIN`；如果 incoming 上界变大，把上界放到 `i32::MAX`，见 `src/mir/analysis/range.rs:375`。这样避免循环递推每次扩大一个值导致迭代次数和 trip count 相关。

分支精化在 `successor_states`，见 `src/mir/analysis/range.rs:517`。它能处理稳定的 i32 比较，并在 `x % 2^k == 0` 的真假边上加入低位零事实。这个低位零事实专门服务于有符号 power-of-two 除法替换，避免把负数错误建模成非负。

消费者：`ScalarCanonicalization`、循环域划分、simple loop unroll、small object query、地址强度削减的溢出和非负证明。

保守边界：浮点不建模；不稳定比较不精化；`Move` 不作为可复用路径事实；地址暴露或 projected write 的 local 不跟踪；过大函数返回无事实。

## 标量演化 `ScevAnalysis`

`ScevAnalysis` 在 `src/mir/analysis/scev.rs:12`。这里的 SCEV 是 scalar evolution 的缩写，当前实现只识别简单加法递推，不是完整 LLVM SCEV。

产物 `ScevAddRec`：

```text
loop_header
latch
local
start: ConstI32(c) | Local(x) | Unknown
start_definition
step: i32
update_statements
```

数学模型：

```text
local(iteration n) = start + n * step
```

识别条件：

- 自然循环必须有唯一 latch，见 `natural_loop.unique_latch()`。
- 循环体内该 induction local 定义次数必须为 1。
- latch 中出现 `local = local + const`、`local = const + local` 或 `local = local - const`。
- 也支持经过 latch 内严格向前定义链的 delayed temp induction；索引必须严格下降，保证 def-use 链有限。
- 初始值沿唯一外部前驱向前找，遇到地址暴露、调用改写 destination、非唯一前驱、非简单 use 时返回 `Unknown`。

代码锚点：构造在 `src/mir/analysis/scev.rs:50`，直接和 delayed induction 在 `src/mir/analysis/scev.rs:100`，初始值查找在 `src/mir/analysis/scev.rs:240`。

消费者：counted loop 分析、loop strength reduction、simple unroll、loop domain partition、inline recursive guards、affine loop domain 提取。

保守边界：它不表达乘法、多项式、min/max、复杂循环退出、多 latch 或可变 step。`ScevValue::Unknown` 不是“低收益”，而是合法性证据不足。

## 仿射访问、调度依赖和有界整数求解

### 仿射表达式和内存访问

`AffineExpr` 在 `src/mir/analysis/affine.rs:42`，形式是：

```text
constant + sum(coeff(local) * local)
```

所有加、减、乘常数都用 checked arithmetic；一旦系数或常量溢出，`overflowed` 置位，消费者必须拒绝需要精确地址的候选。`AffineMemoryAccess` 同时保存 root place、flattened offset、每维 index 和元素类型，见 `src/mir/analysis/affine.rs:188`。

`AffineRegionFootprint::analyze` 对一个 call-free、side-effect-free 的 MIR 块集合提取 read/write footprint，见 `src/mir/analysis/affine.rs:486`。它拒绝 raw stores、zero init、call、非仿射内存 place、终结符中的内存读。这样消费者拿到 `accesses` 时不会把“不支持”误解释成“没有内存访问”。

### 仿射循环域

`nested_affine_loop_domains` 在 `src/mir/analysis/affine.rs:543`。它只提取 root loop 内严格嵌套的规范单位步循环：

- counted loop 形状可识别。
- forward `<` guard。
- direct condition form。
- step 等于 1。
- induction update 闭合。
- 下界是 0，或外层 induction 加非负常量。
- 上界是常量或 root region 外定义且地址未暴露的 local。

数学上每个循环域是一个整数变量 `i`，带有 `lower <= i < upper` 的有界域；嵌套下界可以引用父 induction。

### 依赖查询

`DependenceQuery` 在 `src/mir/analysis/affine.rs:288`。它不是通用多面体调度器，而是对一个 bounded schedule template 搜索反例。每个 `AffineScheduleAccess` 同时有：

- 原调度 `(lane, original_order)`。
- 候选调度 `(scheduled_phase, scheduled_order, lane)`。
- read/write 类型。
- 内存访问函数。
- 是否要求 lane 之间写互不相交。

对每一对可能发生 RAW、WAR、WAW 的访问，如果原顺序在 source 前、候选顺序把 source 放到 sink 之后或同位，就构造“同地址”的线性约束：

```text
source_offset(lane_a) - sink_offset(lane_b) == 0
domain constraints
variable bounds
```

然后调用 `affine_integer_set_feasibility`。只有返回 `Empty` 才是“没有违反依赖”的证明；`NonEmpty` 是反例；`Unknown` 必须拒绝。

### 有界整数求解

求解器在 `src/mir/analysis/bounded_integer.rs:1`。输入是整数变量上下界和线性等式、不等式。资源上限：

- 变量数最多 12。
- 约束数最多 96。
- 搜索节点最多 4096。

算法是区间传播加分支搜索：

1. 对每条约束计算当前区间能达到的最小值和最大值。
2. 如果等式不可能等于 0，或不等式最大值仍小于 0，返回 Empty。
3. 对等式增加最大公约数可满足性检查。
4. 对每个变量按约束反推必要上下界。
5. 稳定后，如果所有约束已被区间完全证明满足，返回 NonEmpty。
6. 否则选择剩余区间最小的变量枚举。

消费者：unroll-and-jam、branch reduction jam、stencil interior versioning、loop-carried store forwarding 等依赖 proof。它的结果服务合法性，不服务收益排序。

保守边界：变量或约束超过上限、系数区间计算溢出、base 不精确、访问非仿射、候选调度不属于现有模板，都返回 Unknown 或上层拒绝。

## 轻量 MemorySSA `MemorySsaLite`

### 图结构

`MemorySsaLite` 在 `src/mir/analysis/memory_ssa.rs:134`。它记录内存事件和每个 CFG block 入口的 reaching memory state：

- `MemoryAccessId`：每个 memory use/def 的稳定编号。
- `MemoryLocation`：语句位置或终结符位置。
- `MemoryAccessKind::Use { key, stamp }`：读事件，可能有精确 key。
- `MemoryAccessKind::Def { clobber }`：写事件，带 `MemoryClobber`。
- `ReachingMemoryDef`：`Entry`、具体 access、stable `Phi`、`Unknown`。
- `MemoryState`：四类通道 `all`、`unknown`、`base`、`key`。

它叫 “Lite” 的原因很重要：`MemoryPhiId` 只给 block-entry merge 一个稳定身份，不保存 incoming operands，也没有完整 MemorySSA use-def 图，见 `src/mir/analysis/memory_ssa.rs:17`。

### 事件收集

`MemoryEventBuilder` 按 MIR 执行顺序扫描每个 block，见 `src/mir/analysis/memory_ssa.rs:344`：

- 语句中读到的 place 变成 use。
- `Assign`、`ZeroInit` 的目标 place 变成 def。
- `Store` 的 raw address 变成 def。
- `Call` 先产生 `Unknown` def，再对 destination 产生显式 def。

读 key 来自 `AliasFacts::precise_place_key` 或 `exact_place_key`。语句中“读先于写”的语义由 `state_before_location` 和 `fill_use_stamps` 保留。

### 固定点求解

规模上限在 `src/mir/analysis/memory_ssa.rs:143`：

- memory state cells 最多 2,000,000。
- merge operand visits 最多 4,000,000。
- solver steps 最多 1,000,000。

超过上限或求解失败时，分析返回 `complete = false` 的空结果。`accesses_in_block` 和 `state_before_location` 在不完整时返回 `None`；消费者不能把 `None` 当成无 clobber 证明。

状态传播模型：

```text
entry state:
  all = Entry
  unknown = Entry
  bases, keys empty, missing means Entry

def transfer:
  all = Access(id)
  if clobber.clobbers_unknown: unknown = Access(id)
  if precise base: base[base] = Access(id)
  if exact key: key[key] = Access(id)

join:
  same incoming def -> that def
  distinct incoming def on stable channel -> Phi(block, channel)
  unsupported exact-key channel -> Unknown unless all incoming equal
```

join 代码在 `src/mir/analysis/memory_ssa.rs:621`，def transfer 在 `src/mir/analysis/memory_ssa.rs:725`。`stamp_for_key` 给 precise object 的 use 记录 exact key、base epoch 和 unknown barrier；imprecise object 额外记录 all-writes epoch，见 `src/mir/analysis/memory_ssa.rs:742`。

消费者：DominatedLoadCse、LoadStoreForward、SimpleLoopUnroll、SmallObjectValueAnalysis、RegionMemoryEffects。典型合法性问题是“两个 load 是否处在同一个 memory stamp 下”“某个 store 是否到达某个 load”“区域内是否有 may-clobber 写”。`DeadStoreElim` 只请求 `AliasFacts`，不会为了未使用的结果构建 `MemorySsaLite`，见 `src/mir/passes/memory/dead_store_elimination.rs:39`。

保守边界：没有完整 MemoryPhi 图，不做内存 PRE；精确 key channel 在某些 join 上可能降为 Unknown；不完整分析必须拒绝；未知调用是 full barrier。

## 区域内存效果 `RegionMemoryEffects`

`RegionMemoryEffects` 在 `src/mir/analysis/memory_effects.rs:1`。它是选定 block 集合的写效果摘要，只记录 clobbers，不记录 reads。

构造入口有三种：

- `from_memory_ssa`：从完整 `MemorySsaLite` 的事件中读取 def，保留事件顺序，分析不完整时返回 `None`。
- `analyze`：重新扫描 MIR 语句和 call；call 贡献 unknown barrier 和 destination write。
- `from_statements`：只扫描 statement write，不扫描 call；仅供已经另外证明调用效果的消费者使用。

数学模型：

```text
effects(region) = deduplicated list of MemoryClobber written in region
may_clobber(key) = exists c in effects, c.may_clobber(alias, key)
```

消费者：LICM、stencil interior versioning、loop state/memory recurrence、loop pure call CSE 等。它的职责是回答“区域内是否有写会破坏这个 load 或 place”，不是证明区域无副作用的完整证据；调用读、控制效果、退出修复仍由消费者自己证明。

保守边界：`from_memory_ssa` 返回 `None` 必须拒绝；`from_statements` 不看 call，只能用于调用效果已单独证明的客户。

## 符号状态转移和闭式循环模型

### LoopTransitionSet

`loop_transition.rs` 用于状态递推类优化。`LoopTransitionSet` 把循环体内的“状态输入到下一轮结果”建成有序方程组，代码在 `src/mir/analysis/loop_transition.rs:1`。

本地标量状态的模型：

```text
state vector x_n = [local_0, local_1, ..., local_k, 1]
x_{n+1} = T * x_n
```

`analyze_local_block` 要求状态数量为 2 到 4，并用 `ScalarBlockTransfer` 保留语句顺序。`LinearTransition::analyze` 只接受常数、输入、加、减、取负、以及“一边是常量”的乘法。矩阵使用齐次坐标，最后一行保持常量 1。算术是 wrapping i32，和后端 `addw`/`mulw` 的低 32 位语义一致。

`power_table_words` 预计算 `T^(2^bit)` 的状态行，用二进制扫描支持循环闭式替换。测试在同文件的 `linear_transition_tests`，验证幂表和逐步迭代一致。

内存状态的模型是 `LoopMemoryStreamTransition`：

```text
pointer[n + 1] = pointer[n] + step
read_offset + step = write_offset
```

它只发现直线值流和访问顺序；loop boundary、alias isolation、live-out 修复和收益门由 consuming pass 证明。

消费者：`LoopLinearStateRecurrence` 和 `LoopMemoryStateRecurrence`。

保守边界：非线性乘法、select、memory input、过多状态、未知 alias、循环边界不规范，都拒绝。矩阵模型不是通用符号执行器。

## 函数效果和函数内存摘要

### FunctionEffectAnalysis

`FunctionEffectAnalysis` 在 `src/mir/analysis/function_effects.rs:1`。它做全程序 fixed point，把函数分成三类：

```text
Pure < ReadOnly < Observable
```

- Pure：只读写私有、不可观察的局部对象和标量，返回值由纯表达式组成。
- ReadOnly：可能读可观察内存，但不写可观察状态。
- Observable：写全局、写指针可达内存、未知调用、运行时未知效果等。

fixed point 从所有源码函数 `Pure` 开始，反复用调用边传播 callee effect，直到不变。runtime 或 unknown call 默认 observable，除非符号签名能局部说明 pointer 参数读写。

消费者：PureCallCse、LoopPureCallCse、部分 inlining/递归处理、loop overwrite elimination 等。它证明的是调用可复用或可移动的副作用边界。

保守边界：`AddressOf` 不是 pure；写非私有对象 observable；未知 callee observable；destination 如果不是普通 local 或私有 place 会提高 effect。

### FunctionMemorySummaryAnalysis

`FunctionMemorySummaryAnalysis` 在 `src/mir/analysis/function_memory_summary.rs:1`。它比 `FunctionEffectAnalysis` 更细，按全局对象和 pointer 参数记录 read/write/must_write：

```text
base = Global(symbol) | Parameter(index)
summary[base] = {read, write, must_write}
unknown_global
unknown_memory
```

调用传播时，callee 的 `Parameter(index)` 会根据 caller 的实际参数替换成 caller 的 global 或 parameter base；无法替换时转成 unknown memory。`must_write_on_every_return` 在函数 CFG 上做 must 数据流：从入口空集合开始，块出口集合等于入口集合加本块写集合，join 取交集，最后所有 return 的出口集合再取交集。

消费者：需要知道函数是否可能读写某个 global 或 pointer 参数的 interprocedural pass，尤其是全局初始化/store 类优化。

保守边界：未知函数、非 runtime 未知符号、无法解析 pointer actual，都设置 unknown；`must_write` 只对所有可达 return 都写过的 base 成立。

## 小对象值分析

`SmallObjectValueAnalysis` 在 `src/mir/analysis/small_object_values.rs:1`。它不是 scalar replacement of aggregates，而是“小聚合对象 load 能否替换成常量”的合法性底座。

识别条件：

- `MemorySsaLite` 必须完整。
- 有 exact counted initializer loop。
- loop 是 forward `<` guard、从 0 开始、单位步长。
- trip count 是常量，且不超过 `MAX_INITIALIZER_TRIP_COUNT = 128`。
- object 元素数不超过 `MAX_OBJECT_ELEMENTS = 128`。
- 有界解释器执行步数不超过 `MAX_INTERPRETER_STEPS = 8192`。
- 初始化后每个元素恰好写一次。

产物 `ObjectValueFact` 保存：

- object base。
- 每个元素的 i32 值。
- initializer exit block。
- 初始化结束时的 base memory stamp。
- 初始化结束时的 unknown memory stamp。

查询时，`query_place` 用 range facts 和 induction domain 求 flat index range；再用 MemorySSA 的 use stamp 或 `state_before_location` 验证从初始化到 load 没有 clobber；最后检查查询范围内的元素是否全相同。返回值是：

- `Constant(value)`：该范围所有可能元素值相同。
- `Dynamic`：范围内值不同但域是安全的。
- `NotTracked`：没有 dominating 完整初始化。
- `Clobbered`：有 dominating fact 但 memory stamp 被破坏。
- `UnknownDomain`：索引域或对象边界无法证明。

消费者：循环域划分和小对象 load materialization。

保守边界：它不拆对象、不创建新 locals、不假设 alias；地址域不明、MemorySSA 不完整、全局 unknown epoch 改变、局部对象地址逃逸，都会拒绝常量查询。

## 分析之间的关系图

可以把 MIR 分析栈看成三层图：

```text
CFG graph:
  Cfg -> DominatorTree -> LoopInfo -> LoopNestAnalysis

value facts:
  Cfg -> RangeFacts
  Cfg + DominatorTree + LoopInfo -> ScevAnalysis
  Cfg + LocalLiveness -> LoopValueContract / pressure gates

memory facts:
  AliasFacts -> MemoryClobber / MemoryKey
  Cfg + AliasFacts -> MemorySsaLite
  MemorySsaLite + AliasFacts -> RegionMemoryEffects / SmallObjectValueAnalysis
  AffineExpr + AliasFacts + BoundedIntegerSystem -> dependence proof
```

这些图会直接影响优化如何改写 MIR：

- CFG 改写：必须用 `EdgeSlot` 或完整 target rewrite 修复边；返回 `ChangeSet::cfg()`。
- 标量替换：只改 rvalue 或 local 定义；返回 `ChangeSet::scalar_values()`，如果新增 locals 还要 union `ChangeSet::locals()`。
- 地址重写：改变 `AddressOf`、index、pointer base 或地址局部定义；返回 `ChangeSet::address_values()`。
- 内存改写：新增、删除、移动 load/store/call destination；返回 `ChangeSet::memory()`。
- 函数集合改写：删除或新增函数；返回 `ChangeSet::function_list()`。

答辩时不要只说“用了支配树”或“用了 MemorySSA”。应该沿着这个链条说明：候选从哪种图里被识别，哪个数学条件证明它等价，未知事实在哪里被拒绝，改写后哪类缓存必须失效。

## 常见答辩问法

### 为什么 MemorySSA-lite 不能直接做任意 load PRE？

因为当前 `MemorySsaLite` 没有完整 MemoryPhi operand graph，也没有 edge insertion 的内存版本修复。它能比较某个 use 的 stamp、查询某个 key 的 reaching def、判断区域内 clobber；但 load PRE 需要在部分路径插入 load，并在 join 处构造等价的 memory/value 合流。这个能力没有实现，所以应拒绝而不是凭 `MemoryPhiId` 猜。

### 为什么 SCEV 识别不到某个循环变量时不继续优化？

当前 `ScevAnalysis` 只证明 `start + n * step` 的简单加法递推。未识别可能意味着多 latch、非唯一外部前驱、地址暴露、调用改写、非线性 update 或定义次数不唯一。任何一个都可能破坏“每次迭代值等于同一个线性函数”的数学模型。

### 为什么仿射依赖查询返回 Unknown 要拒绝？

优化要证明候选调度不会反转任何同地址的 RAW、WAR、WAW 依赖。`Unknown` 表示求解器资源超限、地址非仿射、base 不精确或整数约束溢出。此时不能排除反例，因此不能改写。

### 为什么范围分析不跟踪地址被取走的 local？

MIR 允许通过指针间接写内存。local 的地址一旦被 materialize，后续 call 或 store 可能改变它而没有直接 `Assign local`。继续保留旧 range 会把 stale fact 当成真值，所以 `trackable_locals=false` 直接杀掉相关范围和低位零事实。

### 为什么 ChangeSet 不能随便写小？

缓存分析按 `ChangeSet` 失效。若 pass 改了 CFG 却只返回 `scalar_values`，支配树、循环信息、MemorySSA 都可能从旧图读取事实，后续 pass 会在错误图上证明合法性。这类错误比漏优化更危险，因为它可能生成错误程序。

## 源码与测试锚点

| 主题 | 源码 | 测试锚点 |
| --- | --- | --- |
| pass outcome、cache、依赖失效 | `src/mir/pass_manager.rs`、`src/mir/passes/framework.rs` | `tests/mir.rs` 中 preserved analysis、epoch、cache stats 测试 |
| CFG、支配、自然循环 | `src/mir/analysis/lib.rs`、`src/mir/core/cfg.rs` | `tests/mir_analysis.rs` 中 dominators/frontier、loop_info、自循环、多回边测试 |
| 循环边界、live-out contract | `src/mir/core/loop_facts.rs`、`src/mir/core/liveness.rs` | `tests/mir_analysis.rs` 中 loop_region、loop_value_contract 测试；`tests/mir_passes.rs` 中 simple unroll 和 loop overwrite negative tests |
| 别名和 clobber | `src/mir/analysis/alias.rs` | `tests/mir_analysis.rs` 中 alias facts、region memory effects 测试；`tests/mir_passes.rs` 中 load/store、LICM、materialize repeated loads 测试 |
| 范围事实 | `src/mir/analysis/range.rs` | `tests/mir_passes.rs` 中 scalar canonicalization range 和 stale range rejection 测试 |
| SCEV | `src/mir/analysis/scev.rs` | `tests/mir_passes.rs` 中 loop address strength、simple unroll、recursive guard tests |
| 仿射和依赖 | `src/mir/analysis/affine.rs`、`src/mir/analysis/bounded_integer.rs` | `tests/mir_unroll_and_jam.rs`、`tests/mir_passes.rs` 中 dependence rejection 和 affine pointwise tests |
| MemorySSA-lite | `src/mir/analysis/memory_ssa.rs` | `tests/mir_passes.rs` 中 dominated load CSE、load/store forwarding、small-object 相关测试 |
| 函数效果和内存摘要 | `src/mir/analysis/function_effects.rs`、`src/mir/analysis/function_memory_summary.rs` | `tests/mir_passes.rs` 中 pure call CSE、global initializer/store elimination tests |
| 小对象值 | `src/mir/analysis/small_object_values.rs` | `tests/mir_passes.rs` 中 loop domain partition、小对象常量物化相关 tests |
