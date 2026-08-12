# 第05章 内存优化与过程间优化

本章说明两类优化：

- 内存优化：围绕“同一个内存位置上的读写是否冗余”建模。它们依赖别名事实、内存版本、支配关系、循环结构和调用效果摘要。
- 过程间优化：围绕“函数调用是否可以复用、删除或展开”建模。它们依赖函数效果固定点、调用图、递归形状摘要和代码增长预算。

本章只解释当前代码已经启用的真实路径。特殊形状优化，例如 `structural-recursion-elimination`、`bounded-power-ladder-reduction`、`recursive-guard-partial-inlining`，归到第07章。循环强度削减、循环状态递推、循环域拆分等归到第06章。纯标量规范化、局部公共子表达式消除、死临时变量删除归到第04章。

源码入口：

- O1 顶层流水线：`src/mir/passes/pipeline.rs:9`
- 内存 pass：`src/mir/passes/memory/`
- 循环内部全局读提升：`src/mir/passes/loop_global.rs:24`
- 过程间 pass：`src/mir/passes/ipo/`
- 别名事实：`src/mir/analysis/alias.rs:9`
- MemorySsaLite：`src/mir/analysis/memory_ssa.rs:8`
- 函数效果分析：`src/mir/analysis/function_effects.rs:16`

## 流水线位置

O1 的内存和过程间优化不是一个连续大阶段，而是穿插在 MIR 规范化、循环优化和后期清理之间：

| 位置 | pass | 本章分类 | 目的 |
| --- | --- | --- | --- |
| 早期过程间清理 | `pure-call-cse` | 过程间调用复用 | 在内联前删除同一路径上的重复纯调用 |
| 早期过程间清理 | `small-function-inlining` | 过程间克隆 | 在体积预算内展开非递归小函数 |
| 早期过程间清理 | `tail-recursion-elimination` | 过程间递归改写 | 把尾自调用变成回到入口的循环 |
| 早期过程间清理 | `self-recursive-inlining` | 过程间递归克隆 | 对很小的自递归函数展开有限层 |
| 早期和后期 | `function-dead-code-elimination` | 过程间函数图清理 | 删除从 `main` 不可达的函数 |
| FunctionDCE 后 | `global-initializer-store-elimination` | 全局初始化存储删除 | 删除只把零写回零初始化全局的写 |
| 中段内存清理 | `load-store-forwarding` | 内存读写转发 | 用已有值替换后续同版本读，删除 store-back |
| 中段内存清理 | `store-address-reuse` | 地址规范化 | 给读-改-写模式引入稳定地址临时变量 |
| 中段内存清理 | `dead-store-elimination` | 死存储删除 | 删除被后续写覆盖且中间无可观察读的写 |
| 循环优化器内部 | `global-load-hoisting` | 循环内存移动 | 把循环不变的直接标量全局读提升到前置块 |
| 后期清理 | `region-scalar-promotion` | 标量全局区域提升 | 把频繁读写的直接标量全局替换为局部变量 |
| 后期清理 | `load-store-forwarding` | 内存读写转发 | 利用循环和标量清理后的等价地址再跑一次 |
| 后期清理 | `dominated-load-cse` | 支配范围内读复用 | 在最终支配关系上复用同内存版本的标量读 |

这些位置由 `src/mir/passes/pipeline.rs:43`、`src/mir/passes/pipeline.rs:62`、`src/mir/passes/pipeline.rs:70`、`src/mir/passes/pipeline.rs:98` 固定；`global-load-hoisting` 的实际内嵌调用在 `src/mir/passes/loop_group.rs:69`。

## 共同数学模型

### 内存位置模型

别名分析把一个 MIR `Place` 或地址操作数映射成 `MemoryKey`：

- `MemoryKey::Local(local)`：标量局部变量。
- `MemoryKey::Global(symbol)`：直接全局变量。
- `MemoryKey::DerefLocal(local)`：通过一个指针局部变量解引用。
- `MemoryKey::ConstIndex { base, place }`：常量下标路径。
- `MemoryKey::ExactPlace { base, place }`：局部稳定的动态地址表达式。

定义在 `src/mir/analysis/alias.rs:9`。`MemoryBase` 表示根对象，精确根只有局部对象和全局对象，见 `src/mir/analysis/alias.rs:48`。如果不能给出精确键，优化必须按“可能别名”处理。

可以把内存状态写成映射：

```text
State = {
  all: ReachingMemoryDef,
  unknown: ReachingMemoryDef,
  base[MemoryBase]: ReachingMemoryDef,
  key[MemoryKey]: ReachingMemoryDef
}
```

`all` 表示所有写的版本，`unknown` 表示未知写屏障，`base` 表示某个根对象的版本，`key` 表示某个精确位置的版本。这个结构在 `src/mir/analysis/memory_ssa.rs:77`。读一个位置时，如果 `(key, stamp)` 相同，且路径上没有更新该 stamp 的写，就可以证明读到同一个值。

### MemorySsaLite 的边界

MemorySsaLite 不是完整 MemorySSA。它提供“某个位置之前的到达内存定义”和“合流处稳定的 Phi 标识”，但不保存完整 MemoryPhi 输入边，也不提供任意 clobber walker。源码注释明确说明 `MemoryPhiId` 只作为稳定合流身份，当前消费者只比较身份，不保留输入操作数，见 `src/mir/analysis/memory_ssa.rs:17`。

它还有硬预算：

- `MAX_MEMORY_STATE_CELLS = 2_000_000`
- `MAX_MEMORY_MERGE_OPERAND_VISITS = 4_000_000`
- `MAX_MEMORY_SOLVER_STEPS = 1_000_000`

预算定义在 `src/mir/analysis/memory_ssa.rs:143`。如果函数过大或求解失败，`MemorySsaLite::new` 返回 `complete = false` 的空结果，见 `src/mir/analysis/memory_ssa.rs:150`。任何用“没有 clobber”作为正确性证明的 pass 都必须拒绝不完整结果，不能把空结果当作证明。

### 图结构

本章会用三类图：

- 控制流图：基本块是点，terminator successor 是边。用于唯一前驱传播、可达函数搜索、脏状态固定点。
- 支配树：如果从入口到 `B` 的所有路径都经过 `A`，则 `A` 支配 `B`。用于 `dominated-load-cse` 的“第一次读支配后续读”证明。
- 调用图：函数是点，调用是边。用于 `small-function-inlining` 的递归拒绝和 `function-dead-code-elimination` 的可达性。

图改写主要有四种：

- 删除语句：直接从基本块语句列表中移除冗余写。
- 替换操作数：把 `Copy(Global g)` 或 `Copy(Index(...))` 改成 `Copy(Local t)`。
- 插入语句：在前置块、出口块、调用后继块插入 load、store 或 copy。
- 改写 CFG：把 `Call` 变成 `Goto`，新增入口块或调用返回重载块，或把尾自调用改成回到入口。

## 内存优化总览

| pass | 识别条件核心 | 分析 | 图或状态结构 | 改写效果 |
| --- | --- | --- | --- | --- |
| `global-initializer-store-elimination` | 零初始化全局只被写入零，且没有读、取址、未知写、非零写 | 自定义全程序扫描 | 全局候选状态表 | 删除冗余零写 |
| `load-store-forwarding` | 同一路径上同 `MemoryKey` 和同到达定义的读/写值可复用 | AliasFacts、MemorySsaLite、唯一前驱 CFG | 前向缓存 `LoadVersionKey -> CachedValue` | 替换后续读，删除 store-back |
| `store-address-reuse` | 局部块内 `load a[i] -> 短更新链 -> store a[i]` | 局部语句扫描 | 短 def-use 链 | 插入地址临时变量，读写共享地址 |
| `dead-store-elimination` | 前一写被后一写覆盖，中间没有可能别名读 | AliasFacts、唯一前驱 CFG | 前向 `MemoryKey -> StoreLocation` | 删除被覆盖写 |
| `dominated-load-cse` | 同 `(MemoryKey, MemoryStamp)` 的标量读在支配子树中重复出现 | DominatorTree、LoopInfo、AliasFacts、MemorySsaLite | 支配树可用值缓存 | 第一次读物化成局部，后续读改 copy |
| `global-load-hoisting` | 循环内直接标量全局读，循环区域不 clobber 该全局 | CFG、LoopInfo、AliasFacts、RegionMemoryEffects | 循环区域块集合 | 前置块加载一次，循环内读局部 |
| `region-scalar-promotion` | 直接标量全局被一个函数或循环区域频繁读写，且未取址 | CFG、DominatorTree、LoopInfo、SCEV、FunctionMemorySummaryAnalysis、liveness | 函数/循环区域和脏状态数据流 | 全局变局部，边界 flush/reload |

## Global Initializer Store Elimination

稳定 pass 名称：`global-initializer-store-elimination`。实现入口在 `src/mir/passes/memory/global_initializer_store_elimination.rs:21`。顶层流水线位置在 `FunctionDCE` 之后、第一次标量清理之前，见 `src/mir/passes/pipeline.rs:17`。

### 识别条件

候选是初始化为零的全局标量或全局对象。源码用 `zero_initialized_candidates` 从 `program.globals` 中筛选 `GlobalInit::Zero`，并记录元素类型，见 `src/mir/passes/memory/global_initializer_store_elimination.rs:107`。

候选状态是：

```text
Candidate(g) = {
  element,
  zero_writes,
  read_or_escaped,
  nonzero_write,
  call_destination,
  unknown_write
}
```

只有当：

```text
zero_writes > 0
and not read_or_escaped
and not nonzero_write
and not call_destination
and not unknown_write
```

才可删除，见 `Candidate::is_eligible`，`src/mir/passes/memory/global_initializer_store_elimination.rs:45`。

### 语义前提

这个 pass 只证明“这些写把全局恢复到初始零值，并且不会被观察到”。它不推断指针来源。只要出现间接 `Store`，就把所有候选标记为未知写，见 `src/mir/passes/memory/global_initializer_store_elimination.rs:155`。只要形成候选全局地址，也拒绝候选，因为运行时或源函数可能通过地址观察它。

调用处理也保守：StarLight 编译一个完整 SysY 翻译单元，运行时函数由编译器安装。如果 callee 是源码函数或运行时函数，则不会凭空命名未逃逸用户全局；否则视为未知写，见 `src/mir/passes/memory/global_initializer_store_elimination.rs:189`。

### 数学建模

对每个零初始化全局 `g`，把程序执行中的相关事件投影为序列：

```text
E_g = write_zero(g) | write_nonzero(g) | read(g) | escape(g) | unknown_write
```

删除 `write_zero(g)` 的充分条件是：

```text
for all e in E_g:
  e is write_zero(g)
```

且至少存在一个 `write_zero(g)`。因为初始值已经是零，删除任何数量的零写不会改变之后可观察的读；而当前证明又保证没有之后可观察的读、逃逸或未知写，所以这些写整体不可观察。

### 图和改写

这个 pass 不构建 CFG 数据流图，而是全程序线性扫描每个函数、每个块、每条语句和 terminator，见 `analyze_program`，`src/mir/passes/memory/global_initializer_store_elimination.rs:127`。扫描结束后得到一个 `BTreeMap<SymbolId, Candidate>` 状态表。

改写是语句列表过滤：`remove_zero_writes` 删除目标在 `eligible` 集合中的零写。改写后返回 `ChangeSet::memory()`，见 `src/mir/passes/memory/global_initializer_store_elimination.rs:95`。

### 实现效果

它删除零初始化全局上的冗余零写，也连带删除被该写强制保留的地址表达式。源码 `PERF` 注释说明目标场景是嵌套循环中反复写零的全局对象，删除后每次迭代少一次 store、一次零物化和一次指针递增，见 `src/mir/passes/memory/global_initializer_store_elimination.rs:95`。

### 拒绝条件

- 全局不是 `GlobalInit::Zero`。
- 写入值不是当前元素类型下的精确零。
- 候选全局被读。
- 候选全局被取址。
- 候选全局是调用 destination。
- 出现间接写或不能证明 callee 封闭。

### 测试

主要测试在 `tests/mir_passes.rs`：

- `global_initializer_store_elim_removes_unescaped_zero_array_write`
- `global_initializer_store_elim_keeps_zero_write_when_global_is_read`
- `global_initializer_store_elim_keeps_zero_write_when_address_escapes`
- `global_initializer_store_elim_rejects_only_global_with_nonzero_write`
- `global_initializer_store_elim_rejects_unknown_pointer_write`
- 流水线顺序测试：`o1_eliminates_initializer_stores_after_function_dce_and_before_address_lowering`

## Load Store Forwarding

稳定 pass 名称：`load-store-forwarding`。实现入口在 `src/mir/passes/memory/load_store_forwarding.rs:26`。它在中段内存清理跑一次，在后期 `region-scalar-promotion` 和标量清理之后再跑一次，见 `src/mir/passes/pipeline.rs:62` 和 `src/mir/passes/pipeline.rs:112`。

### 识别条件

pass 使用 `AnalysisUsage::memory()`，因此需要 CFG、别名事实和 MemorySsaLite，见 `src/mir/passes/memory/load_store_forwarding.rs:54`。

它维护缓存：

```text
LoadVersionKey = (MemoryKey, ReachingMemoryDef)
CachedValue = {
  value,
  uses,
  loaded_from
}
```

定义在 `src/mir/passes/memory/load_store_forwarding.rs:28`。当遇到：

- `x = Copy(place)` 或 `x = Load(place)`，且 `place` 能映射到 `MemoryKey`；
- MemorySsaLite 能给出当前位置读到的到达定义；

就记录 `LoadVersionKey -> Copy(x)`。当之后再读取同一 `(key, reaching_def)`，就把读操作数替换成已缓存值，见 `rewrite_operand`，`src/mir/passes/memory/load_store_forwarding.rs:253`。

它还识别 store-back：

```text
t = a[i]
...
a[i] = t
```

如果缓存中记录 `t` 来自同一个 `place`，并且写入值正是 `t`，则后面的写只是把原值写回原地址，可以删除，见 `redundant_store_back`，`src/mir/passes/memory/load_store_forwarding.rs:291`。

### 语义前提

核心等式是：

```text
read(key, version) = cached_value
```

这个等式成立必须同时满足：

- 别名分析能给读写位置提供精确或局部稳定的键。
- MemorySsaLite 给出的到达定义相同。
- 缓存值依赖的局部变量没有被重定义。
- 对该 key 可能别名的写会 kill 缓存，除非写入的是完全同一个值。
- 调用 terminator 会清空缓存。

局部变量重定义会用 `kill_local` 删除依赖它的缓存，见 `src/mir/passes/memory/load_store_forwarding.rs:270`。对内存写，`kill_may_alias_place` 和 `kill_may_alias_address` 会清掉可能被覆盖的缓存，见 `src/mir/passes/memory/load_store_forwarding.rs:141` 和 `src/mir/passes/memory/load_store_forwarding.rs:147`。

### 图和算法

这不是全 CFG 固定点，而是按块号顺序做前向传播。只有当后继块唯一前驱且后继块号大于当前块号时，才把当前缓存传播到后继，见 `src/mir/passes/memory/load_store_forwarding.rs:87`。

可以把它建模为：

```text
in[B] = cache from unique predecessor, otherwise empty
out[B] = transfer(B, in[B])
```

它故意不在 join 处合并缓存，因为没有 phi-like value merge。这样实现简单且保守：只复用单一路径上确定到达的值。

### 改写

改写分两步：

1. 在语句和 terminator 的操作数中调用 visitor，将可复用的 `Operand::Copy(place)` 替换成缓存值。
2. 标记 store-back 语句并在块末 `retain` 删除。

有变化时返回 `ChangeSet::memory()`，无变化返回 `ChangeSet::none()`，见 `src/mir/passes/memory/load_store_forwarding.rs:94`。

### 实现效果

典型效果：

- 后续 load 变成局部 copy，减少地址计算和内存读。
- `load` 后又把同一值写回同一位置的 store 被删除。
- 后期重跑能利用循环优化、地址规范化和标量清理产生的更相同 `Place`。

### 拒绝条件

- `place` 不能映射到精确或局部稳定 `MemoryKey`。
- MemorySsaLite 不给出 key 的到达定义。
- 路径经过多前驱 join。
- 地址表达式依赖的局部变量被重定义。
- 中间有可能别名写。
- 中间有调用。
- 操作数是 `Move` 或无法安全复用的内存值。

### 测试

主要测试在 `tests/mir_passes.rs`：

- `load_store_forward_reuses_repeated_index_load`
- `load_store_forward_does_not_reuse_index_load_after_index_redefinition`
- `load_store_forward_reuses_index_load_in_unique_branch_successor`
- `load_store_forward_uses_new_version_after_global_write`
- `load_store_forward_removes_exact_loaded_value_store_back`
- `load_store_forward_keeps_loaded_value_store_to_different_index`
- `load_store_forward_keeps_value_live_through_same_value_alias_store`
- `load_store_forward_kills_value_on_different_may_alias_store`
- `load_store_forward_preserves_analyses_when_no_rewrite_happens`
- 流水线顺序测试：`tests/mir.rs:548` 的 `o1_pipeline_revisits_load_store_after_late_scalar_cleanup`

## Store Address Reuse

稳定 pass 名称：`store-address-reuse`。实现入口在 `src/mir/passes/memory/store_address_reuse.rs:14`。它在 `load-store-forwarding` 之后、`dead-store-elimination` 之前，见 `src/mir/passes/pipeline.rs:62`。

### 识别条件

这个 pass 不是删除内存操作，而是给读-改-写模式创建稳定地址。识别的形状是单个基本块内：

```text
v0 = a[i]
v1 = f1(v0)
v2 = f2(v1)
...
a[i] = vk
```

源码把扫描长度限制为 8 条语句，`MAX_UPDATE_CHAIN_STATEMENTS = 8`，见 `src/mir/passes/memory/store_address_reuse.rs:16`。最终 store 必须写回同一个 indexed place，且最终赋值的 rvalue 中对原 place 的 operand copy 恰好出现一次，见 `src/mir/passes/memory/store_address_reuse.rs:101`。

中间链要求每一步都是赋给局部变量的语句，并且当前值在下一条 rvalue 中正好使用一次，见 `src/mir/passes/memory/store_address_reuse.rs:146`。如果中间语句重定义了地址表达式依赖的局部变量，则拒绝，见 `statement_changes_place_address`，`src/mir/passes/memory/store_address_reuse.rs:170`。

### 数学建模

设地址表达式为：

```text
p = address(a[i])
v0 = load(p)
vk = F(v0)
store(p, vk)
```

原程序每次 load 和 store 都重新形成 `address(a[i])`。改写后：

```text
p = address(a[i])
v0 = load(*p)
vk = F(v0)
store(*p, vk)
```

只要 `i` 和 base 在 `v0` 到 store 之间没有改变，两者访问同一地址。这个 pass 只改变地址形成方式，不改变读写顺序，也不删除读写。

### 图和改写

图结构是块内 def-use 链，而不是 CFG 图。它从某条 load 开始沿着局部临时变量的唯一使用链向后走，直到看到写回 indexed place。

改写在 `rewrite_block`：

- 新建指针临时变量 `update.addr`。
- 在片段开头插入 `update.addr = AddressOf(place)`。
- 把第一条 rvalue 中对原 place 的读改成 `Deref(update.addr)`。
- 把最后一条赋值改成 `Store { address: update.addr, value: stored_value }`。

见 `src/mir/passes/memory/store_address_reuse.rs:53`。

### 实现效果

它把后续内存和循环优化更容易识别的“稳定地址”显式化。比如后端或循环地址强度削减可以围绕同一个指针局部变量做处理。收益来自减少重复地址树和暴露 store/load 使用同一地址，不是直接删除内存访问。

### ChangeSet

有 rewrite 时返回：

```text
ChangeSet::memory() union ChangeSet::locals()
```

见 `src/mir/passes/memory/store_address_reuse.rs:47`。

### 拒绝条件

- load 起点不是 `Place::Local = rvalue`。
- 最终写回不是 indexed place。
- 更新链超过 8 条语句。
- 中间语句不是局部赋值。
- 当前值在下一条 rvalue 中不是恰好使用一次。
- 最终 rvalue 对原 place 的精确 copy 不是一次。
- 中间重定义了地址依赖的局部变量。

### 测试

主要测试在 `tests/mir_passes.rs`：

- `reuse_update_store_address_introduces_address_temp`
- `reuse_update_store_address_follows_a_short_scalar_update_chain`
- `reuse_update_store_address_rejects_changed_index_between_load_and_store`

## Dead Store Elimination

稳定 pass 名称：`dead-store-elimination`。实现入口在 `src/mir/passes/memory/dead_store_elimination.rs:18`。它在中段内存清理的第三个位置，见 `src/mir/passes/pipeline.rs:62`。

### 识别条件

它删除“前一写被后一写覆盖，且中间没有可观察读”的前一写。数据结构是：

```text
last_write: MemoryKey -> StoreLocation(block, statement_index)
remove[block][statement_index]: bool
```

见 `src/mir/passes/memory/dead_store_elimination.rs:20` 和 `src/mir/passes/memory/dead_store_elimination.rs:54`。

与 `load-store-forwarding` 不同，`dead-store-elimination` 只请求别名分析，不请求 MemorySsaLite。源码 `PERF` 注释说明这是为了避免每个函数重建未使用的 `O(B * A)` 内存分析；这里的 `B` 是基本块数量，`A` 是内存访问规模，见 `src/mir/passes/memory/dead_store_elimination.rs:39`。

### 数学建模

对每个精确内存键 `k`，维护最近一次未被观察的写：

```text
last_write[k] = location of store to k
```

当遇到读 `r`：

```text
for every k where may_alias(k, r):
  remove last_write[k] from map
```

当遇到写 `w` 到键 `k`：

```text
if last_write[k] exists:
  mark last_write[k] removed
last_write[k] = current_write
```

这等价于证明两次写之间没有可观察读，因此前一次写不会影响任何后续行为。

### 图和算法

它也是前向状态传播，只沿唯一前驱后继传播。`incoming` 保存可继承的 `last_write`，多前驱 join 不合并，见 `src/mir/passes/memory/dead_store_elimination.rs:60` 和 `src/mir/passes/memory/dead_store_elimination.rs:85`。

每个块内：

- 先访问语句中的读位置，kill 可能别名的 last write。
- 再根据当前语句是否写内存更新 last write。
- terminator 读位置也会 kill。
- terminator 是调用时直接清空 last write。

见 `eliminate_block`，`src/mir/passes/memory/dead_store_elimination.rs:110`。

### 改写

第一次遍历只标记要删除的 store 位置。第二次遍历所有块，用 `retain` 真正删除语句，见 `src/mir/passes/memory/dead_store_elimination.rs:90`。

对 `Assign` 到非局部 place，如果能拿到 `precise_place_key` 或 `locally_stable_exact_place_key`，则可跟踪；否则 kill 可能别名写，见 `src/mir/passes/memory/dead_store_elimination.rs:146`。对 `ZeroInit`，只接受精确 place key，不接受动态 exact key，因为 `MemoryKey` 不编码 `ZeroInit` 的元素数量，见 `src/mir/passes/memory/dead_store_elimination.rs:183`。

### 实现效果

它删除被覆盖的标量、常量下标和局部稳定动态地址写。典型收益是减少热路径 store 和前置地址计算。由于它不移动语句，也不穿越多前驱合流，所以正确性保守。

### ChangeSet

删除 store 时返回 `ChangeSet::memory()`；没有删除时返回 `ChangeSet::none()`，见 `src/mir/passes/memory/dead_store_elimination.rs:102`。

### 拒绝条件

- 当前写不能得到精确或局部稳定键。
- 中间有可能别名读。
- 中间有调用。
- 后继有多个前驱，需要合并状态。
- 动态 exact key 上的 `ZeroInit`，因为没有范围长度证明。
- 地址依赖局部变量被重定义。

### 测试

主要测试在 `tests/mir_passes.rs`：

- `dead_store_elim_removes_overwritten_scalar_and_const_index_writes`
- `dead_store_elim_removes_overwritten_equal_dynamic_index_write`
- `dead_store_elim_invalidates_dynamic_key_when_index_changes`
- `dead_store_elim_invalidates_deref_key_when_pointer_changes`
- `dead_store_elim_does_not_merge_dynamic_zero_init_ranges`
- `dead_store_elim_keeps_write_read_before_overwrite`
- `dead_store_elim_keeps_const_index_write_across_unrelated_const_index_read`
- `dead_store_elim_keeps_tracking_unrelated_writes_across_load`
- `dead_store_elim_removes_write_overwritten_in_unique_successor`
- `dead_store_elim_keeps_cross_block_write_read_before_overwrite`
- `dead_store_elim_keeps_write_before_multi_pred_successor_overwrite`

## Dominated Load CSE

稳定 pass 名称：`dominated-load-cse`。实现入口在 `src/mir/passes/memory/dominated_load_cse.rs:27`。它在后期 `load-store-forwarding` 之后、最终标量清理之前，见 `src/mir/passes/pipeline.rs:119`。

这里的“公共子表达式消除”不是普通标量表达式消除，而是同一个内存版本上的标量读复用。

### 识别条件

它要求：

- MemorySsaLite 完整，否则直接不改写，见 `src/mir/passes/memory/dominated_load_cse.rs:104`。
- 读的是标量全局、通过指针局部变量的标量 deref，或 indexed 标量 place，见 `exact_load`，`src/mir/passes/memory/dominated_load_cse.rs:358` 之后。
- 能得到 `MemoryKey` 和 `MemoryStamp`。
- 同一个 `LoadKey = (MemoryKey, MemoryStamp)` 在支配树路径上第二次出现。
- 地址依赖局部变量在支配范围内没有被重定义；进入循环头时还会删除 loop-variant 地址。

### 数学建模

如果两个读满足：

```text
key(load1) = key(load2)
stamp(load1) = stamp(load2)
load1 dominates load2
address_operands(load1) are stable until load2
```

那么：

```text
value(load2) = value(load1)
```

因为 `stamp` 中记录了 unknown/all/base/key 通道的到达定义。相同 stamp 说明从第一次读到第二次读之间没有会影响该 key 的写版本变化。

### 图和算法

它显式构造支配树子节点表：

```text
dom_children[idom(child)].push(child)
```

见 `dominator_children`，`src/mir/passes/memory/dominated_load_cse.rs:164`。

算法分两趟：

1. `discover_reuses` 沿支配树深度优先遍历，维护 inherited availability。遇到重复 `LoadKey` 就加入 `eligible` 集合，见 `src/mir/passes/memory/dominated_load_cse.rs:192`。
2. `rewrite_dominator_subtree` 再沿支配树遍历。第一次遇到 eligible key 时，在当前语句前插入一个局部临时变量物化 load；之后遇到同 key 直接替换成该局部变量，见 `src/mir/passes/memory/dominated_load_cse.rs:311`。

循环边界特殊处理：进入一个自然循环头时，`retain_loop_invariant_addresses` 删除依赖 loop-defined local 的可用值，见 `src/mir/passes/memory/dominated_load_cse.rs:296`。这样不会把上一轮迭代的 `a[i]` 当成本轮的 `a[i]`。

### 改写

第一次 eligible load 保留内存读，但被插入为显式局部定义：

```text
t = Copy(place)
... 原使用处改成 Copy(t)
```

后续相同版本的读直接变成 `Copy(t)`。源码中的 `materialize_or_reuse` 执行这个改写，见 `src/mir/passes/memory/dominated_load_cse.rs:358` 之后。

有复用时返回：

```text
ChangeSet::memory() union ChangeSet::locals()
```

见 `src/mir/passes/memory/dominated_load_cse.rs:157`。

### 实现效果

它把支配范围内重复的标量 load 降成局部变量复用。与 `load-store-forwarding` 相比，它能穿过支配树中的 CFG 分叉和合流，只要 MemoryStamp 相等并且支配关系成立。它不能做部分冗余消除，因为不会在边上插入 MemoryPhi 风格的补偿 load。

### 拒绝条件

- MemorySsaLite 不完整。
- 读不是标量。
- 位置没有可接受的 MemoryKey。
- MemoryStamp 不相同。
- 第一次读不支配第二次读。
- 地址依赖局部变量被重定义。
- 地址依赖 local 在循环中被定义。

### 测试

主要测试在 `tests/mir_passes.rs`：

- `o1_reuses_dominating_scalar_global_load_across_cfg_join`
- 多个 `materialize_repeated_loads_*` 测试，覆盖复用、循环边界、同版本拒绝、地址依赖拒绝和统计计数。这组测试通过 `ctx.stats.counter("dominated-load-cse", "load_reuses")` 断言 pass 行为。

## Loop Global Load Hoisting

稳定 pass 名称：`global-load-hoisting`。实现入口在 `src/mir/passes/loop_global.rs:24`。它不是 O1 顶层 pass，而是循环优化器内部 pass。`tests/mir.rs` 中也明确检查稳定顶层 pass 列表不包含 `global-load-hoisting`。

### 识别条件

它遍历自然循环，按循环块数从大到小处理，见 `src/mir/passes/loop_global.rs:53`。每个循环必须能分析为 `LoopSimplifyForm`，因为改写需要前置块，见 `src/mir/passes/loop_global.rs:85`。

候选是循环块内对直接标量全局变量的读。`hoistable_global` 要求：

- `symbol` 对应的全局不是对象，也就是标量全局。
- 全局类型是标量。
- 循环区域的内存效果不 clobber `MemoryKey::Global(symbol)`。

见 `src/mir/passes/loop_global.rs:177`。

### 数学建模

对循环区域 `R`、前置块 `P`、全局 `g`：

```text
if for every memory event e in R:
  e does not clobber g
then for every iteration i:
  load_i(g) = load_before_loop(g)
```

因此可以把循环内每次直接读 `g` 替换成前置块中一次局部加载。

### 图和算法

图结构是自然循环区域：

```text
LoopSimplifyForm = {
  preheader,
  header,
  latch,
  dedicated exits,
  region blocks
}
```

pass 用 `RegionMemoryEffects::analyze` 对 loop_blocks 计算区域写效果，见 `src/mir/passes/loop_global.rs:96`。这个摘要比 pass 内自写扫描更强，因为它保留指针来源：某个间接写只会阻止可能命中的全局，不会阻止无关标量全局。

### 改写

对每个候选全局 `g`：

1. 在函数 locals 中创建 `.loop.global.<symbol>` 临时变量。
2. 在 preheader 末尾插入 `temp = Copy(Global(g))`。
3. 遍历循环块，把直接读 `g` 的 operand 替换成 `Copy(Local(temp))`。

见 `src/mir/passes/loop_global.rs:108`。

### 实现效果

热循环内不再重复读取只读标量全局。收益是减少循环体内 load、地址形成和相关依赖。源码 `PERF` 注释记录了 `conv2d-1` 上曾经减少 main 中内存操作和 `mulw` 的证据，见 `src/mir/passes/loop_global.rs:96`。这只是实现注释中的历史证据，当前文档不把它当作新的性能声明。

### ChangeSet

有提升时返回 `ChangeSet::memory()`，见 `src/mir/passes/loop_global.rs:77`。

### 拒绝条件

- 循环没有可用前置块。
- 读的不是直接标量全局。
- 区域效果可能 clobber 该全局。
- 别名事实不足以证明无 clobber。

### 测试

主要测试在 `tests/mir_passes.rs`：

- `loop_info_exposes_readonly_global_hoist_across_multiple_backedges`
- 该测试通过 `ctx.stats.counter("global-load-hoisting", "hoisted_globals")` 检查提升数量。

流水线可见性测试在 `tests/mir.rs`，确认它不是顶层稳定 pass 名称。

## Region Scalar Promotion

稳定 pass 名称：`region-scalar-promotion`。实现入口在 `src/mir/passes/memory/region_scalar_promotion.rs:23`。它在后期标量清理之后、后期 `load-store-forwarding` 之前，见 `src/mir/passes/pipeline.rs:112`。

它有两条路径：

- 函数级提升：把一个函数内频繁读写的直接标量全局提升成局部变量，函数入口加载，返回和相关调用边界回写。
- 循环级提升：把一个循环区域内频繁读写的直接 `i32` 全局提升成局部变量，前置块加载，专用出口回写。

### 共同识别条件

候选必须是直接标量全局，见 `scalar_global`，`src/mir/passes/memory/region_scalar_promotion.rs:362`。如果全局地址被 `AddressOf` 暴露，则全局进入 `exposed` 集合，后续拒绝，见 `address_exposed_scalar_globals`，`src/mir/passes/memory/region_scalar_promotion.rs:366`。

访问计数使用：

```text
GlobalAccess = {
  reads,
  writes,
  unsupported_write
}
```

见 `src/mir/passes/memory/region_scalar_promotion.rs:28`。`ZeroInit` 或 call destination 写全局属于 unsupported write，见 `record_direct_global_accesses`，`src/mir/passes/memory/region_scalar_promotion.rs:544`。

### 函数级数学模型

设函数 `F` 中全局 `g` 的直接读写次数足够多。改写前：

```text
read/write Global(g) occurs inside F
```

改写后：

```text
entry: t = Global(g)
inside F: direct Global(g) reads/writes become Local(t)
boundary needing observation: Global(g) = t
call that may write g returns: t = Global(g)
```

正确性依赖边界同步：

- 函数入口加载保证每次调用从当前全局值开始。
- Return 前或可能观察全局的 call 前回写 dirty 值。
- 可能写全局的 call 返回后重载。

脏状态数据流在 `dirty_promotions_at_boundaries` 中实现，见 `src/mir/passes/memory/region_scalar_promotion.rs:613`。它维护：

```text
dirty_in[B] = union dirty_out[pred]
dirty_out[B] = dirty_in[B] union writes_in_B
if B ends with call:
  remove globals that the call may access, because they are flushed there
```

然后在 `Return` 或相关 `Call` 处插入 flush。

### 函数级识别条件

函数级候选要求：

- 全局未取址。
- 没有 unsupported write。
- 写次数至少 2。
- 总访问次数至少 4。
- 当前函数寄存器压力允许增加 `candidates.len()` 个整数局部。

见 `promote_function`，`src/mir/passes/memory/region_scalar_promotion.rs:407`。

### 函数级 CFG 改写

改写步骤：

1. 为每个候选创建 `.region.global.<symbol>` 局部变量。
2. 在函数入口插入全局 load。如果 entry 有前驱，新增一个真正入口块，避免循环回边反复覆盖 carried local，见 `src/mir/passes/memory/region_scalar_promotion.rs:482`。
3. 遍历所有块，把直接全局读写替换为局部变量，见 `src/mir/passes/memory/region_scalar_promotion.rs:459`。
4. 根据 dirty 数据流在 Return 或相关 Call 块末尾插入回写，见 `src/mir/passes/memory/region_scalar_promotion.rs:499`。
5. 对可能写该全局的 call，拆分 call 后继，插入 reload 块，见 `split_call_returns_with_reloads`，`src/mir/passes/memory/region_scalar_promotion.rs:670`。

### 循环级数学模型

对循环区域 `L` 和全局 `g`：

```text
preheader: t = Global(g)
inside L: Global(g) reads/writes -> t reads/writes
each dedicated exit: Global(g) = t
```

要求区域内部没有会读写 `g` 的调用，前置块 terminator 也不能是会写 `g` 的调用。这样 `t` 在循环中始终等于原本的全局状态。

### 循环级识别条件

循环级候选要求：

- 全局是未取址的 `i32` 标量全局。
- 循环能分析为 `LoopSimplifyForm`。
- 有 dedicated exits。
- 循环块内没有 `Return` 或 `Unreachable`。
- 循环区域中对该全局同时有读和写。
- 总访问次数至少 4，或者 counted loop 是 `0..bound`、单位步长、`<` 比较，并且前置块能解析出 `bound >= 4`。
- 前置块终止调用不能写该全局。
- 循环内部调用不能读或写该全局。
- 寄存器压力允许新增一个整数局部。

见 `promote_loop_region`，`src/mir/passes/memory/region_scalar_promotion.rs:150`。

### 循环级图改写

循环级改写由 `rewrite_loop_region` 完成：

- 在前置块追加 `local = Global(symbol)`。
- 在循环区域每个块内把直接全局读写替换为局部变量。
- 在每个 dedicated exit 开头插入 `Global(symbol) = local`。

见 `src/mir/passes/memory/region_scalar_promotion.rs:304`。

### 实现效果

函数级提升减少整个函数内反复的全局读写，尤其适合频繁更新的全局标量状态。循环级提升把热循环内的全局状态放进局部变量，只在循环边界读写一次。收益是减少全局 load/store、地址计算、内存依赖和后端 frame/global 地址压力。

### ChangeSet

只要某个函数发生提升，就返回：

```text
ChangeSet::memory()
  union ChangeSet::cfg()
  union ChangeSet::locals()
  union ChangeSet::scalar_values()
```

见 `src/mir/passes/memory/region_scalar_promotion.rs:142`。

### 拒绝条件

- 全局不是直接标量，或不是循环级支持的 `i32`。
- 全局地址被取。
- 写是 `ZeroInit` 或 call destination。
- 函数级写次数不足 2 或总访问不足 4。
- 循环级没有 dedicated exits，或循环块含 `Return`/`Unreachable`。
- 循环级重复性不足。
- 调用可能读写该全局。
- 寄存器压力预算不允许新增局部。

### 测试

测试集中在 `tests/mir_region_scalar_promotion.rs`：

- `region_scalar_promotion_flushes_dirty_state_at_multiple_returns`
- `region_scalar_promotion_rewrites_global_reads_inside_index_places`
- `region_scalar_promotion_loads_once_when_function_entry_has_a_backedge`
- `region_scalar_promotion_splits_runtime_call_return_with_reload`
- `region_scalar_promotion_rejects_address_exposed_global`
- `region_scalar_promotion_flushes_before_readonly_source_call_without_reload`
- `region_scalar_promotion_crosses_source_call_that_touches_another_global`
- `region_scalar_promotion_reloads_after_source_call_that_writes_global`
- `region_scalar_promotion_flushes_and_reloads_recursive_reentry`
- `region_scalar_promotion_promotes_one_read_one_write_loop_region`
- `region_scalar_promotion_rejects_loop_observed_by_call`
- `region_scalar_promotion_rejects_preheader_call_that_writes_global`
- `region_scalar_promotion_rejects_short_loop_region`
- `region_scalar_promotion_rejects_loop_region_over_pressure_limit`

## 过程间优化总览

| pass | 识别条件核心 | 分析或状态 | 图改写 | 收益 |
| --- | --- | --- | --- | --- |
| `pure-call-cse` | 同一路径重复纯调用，参数键相同 | FunctionEffectAnalysis、前向 PathState | 第二次 call 改为 goto，并在后继插入 copy | 删除 call/return、参数传递和重复函数体 |
| `small-function-inlining` | 非递归、小体积、增长预算内 | 调用图、函数体计数、frame 元素预算 | 克隆 callee CFG 到 caller | 删除调用开销，暴露常量和分支 |
| `tail-recursion-elimination` | 直接尾自调用，参数数量匹配 | RecursiveRegionSummary | 新入口和循环参数，尾 call 改 goto | 删除递归调用帧 |
| `self-recursive-inlining` | 很小、无内存写、只自调用的递归函数 | 自调用站点、增长预算 | 用原始 seed 克隆有限层 | 减少浅层递归调用 |
| `function-dead-code-elimination` | 从 `main` 不可达 | 调用图可达性 | 删除函数列表元素 | 减少后续 pass 和输出体积 |

## Pure Call CSE

稳定 pass 名称：`pure-call-cse`。实现入口在 `src/mir/passes/ipo/pure_call_cse.rs:17`。它在内联前跑一次，内联和递归改写后再跑一次，见 `src/mir/passes/pipeline.rs:43`。

### 函数效果分析

`FunctionEffectAnalysis` 把源码函数分成三类：

- `Pure`：只依赖参数和私有局部对象，不读写可观察内存。
- `ReadOnly`：可能读内存，但不修改可观察状态。
- `Observable`：其余情况，包括未知和运行时调用。

固定点从所有源码函数都是 `Pure` 开始，反复根据函数体和 callee 效果更新，直到稳定，见 `src/mir/analysis/function_effects.rs:25`。未知和运行时调用按 Observable 处理，见源码注释 `src/mir/analysis/function_effects.rs:16`。

Pure-call CSE 只复用 `effects.is_pure(callee)` 为真的调用，见 `src/mir/passes/ipo/pure_call_cse.rs:238`。

### 识别条件

调用键：

```text
CallKey = {
  callee,
  args: [CallArgKey]
}

CallArgKey =
  Scalar(reaching_scalar_value)
  or Structural(operand)
```

定义在 `src/mir/passes/ipo/pure_call_cse.rs:19`。标量局部参数不直接用 LocalId，而是用“当前路径到达的抽象标量值”编号；这样 `t = v; v = next; helper(t)` 仍能识别旧值快照。结构参数保留 operand 形状。`Move` 参数拒绝，见 `call_key`，`src/mir/passes/ipo/pure_call_cse.rs:289`。

### 数学建模

纯函数满足：

```text
callee(args) = deterministic value
and no observable side effect
```

因此同一路径上：

```text
Call(callee, args) -> r1
...
Call(callee, args) -> r2
```

可以改成：

```text
r2 = r1
```

前提是参数值未变、内存参数未被可能写破坏、结果局部未被覆盖，并且 CFG 传播不需要合流值。

### 图和算法

算法沿 CFG 前向传播 `PathState`：

```text
PathState = {
  calls: CallKey -> CachedCall,
  scalar_values: LocalId -> abstract scalar value
}
```

只传播到“唯一前驱且块号大于当前块”的后继，见 `src/mir/passes/ipo/pure_call_cse.rs:173`。这避免在 join 处合并两个不同 cached result。

语句处理：

- 局部赋值会给目标 local 分配新抽象值，或在 copy 时继承源抽象值。
- 非局部写、Store、ZeroInit 会 kill 读取内存参数的缓存。

见 `process_statements`，`src/mir/passes/ipo/pure_call_cse.rs:184`。

### CFG 改写

当第二个同 key 调用命中缓存，并且 call 的 target 是当前块的唯一前驱后继时：

- 在 target 块开头插入 `dst = Copy(cached.result)`。
- 把当前 terminator 从 `Call` 改成 `Goto(target)`。
- 更新 `dst` 的抽象标量值。

见 `src/mir/passes/ipo/pure_call_cse.rs:255`。

### ChangeSet

删除调用时返回 `PreservedAnalyses::None`；没有删除则保留全部分析，见 `src/mir/passes/ipo/pure_call_cse.rs:117`。它不是通过 `ChangeSet` 驱动，因为该 pass 直接实现 `MirPass` 并全程序处理。

### 实现效果

它减少重复调用、参数传递、返回跳转和 callee 内部重复工作。因为早期运行在内联前，所以可以避免把重复纯调用的函数体克隆到多个 call site；晚期运行则能利用内联、递归和标量清理之后暴露的新重复调用。

### 拒绝条件

- callee 不是纯函数。
- 调用没有局部 destination。
- 参数含 `Move`。
- 参数不是可 key 的结构。
- 路径经过 CFG join。
- target 不是唯一前驱后继。
- 中间非局部写破坏内存参数。
- 缓存结果局部或参数依赖局部被重定义。

### 测试

主要测试在 `tests/mir_passes.rs`：

- `pure_call_cse_reuses_repeated_call_across_unique_successor`
- `pure_call_cse_reuses_old_value_snapshot_after_source_redefinition`
- `pure_call_cse_does_not_propagate_value_numbers_through_join`
- `pure_call_cse_reuses_stable_memory_value_argument`
- `pure_call_cse_keeps_memory_argument_after_intervening_store`
- `pure_call_cse_keeps_memory_argument_after_unknown_call`
- `pure_call_cse_keeps_memory_argument_after_index_redefinition`
- `pure_call_cse_keeps_call_after_argument_redefinition`
- 流水线顺序测试：`o1_runs_pure_call_cse_before_first_small_function_inlining`

## Small Function Inlining

稳定 pass 名称：`small-function-inlining`。实现入口在 `src/mir/passes/ipo/inlining.rs:76`。O1 会多次运行它：早期、递归闭式化和自递归展开后、循环优化后、后期清理后，见 `src/mir/passes/pipeline.rs:52`、`src/mir/passes/pipeline.rs:56`、`src/mir/passes/pipeline.rs:85`、`src/mir/passes/pipeline.rs:105`。

### 识别条件

候选 callee 必须：

- 基本块数不超过 64。
- 语句数不超过 640。
- 调用图上不是递归函数。
- compiler frame 元素数不超过 16。

见常量定义 `src/mir/passes/ipo/inlining.rs:28` 和候选判断 `src/mir/passes/ipo/inlining.rs:1281`。

内联单个 call site 还要检查 caller 增长预算：

- 普通内联后 caller 块数不超过 128。
- 普通内联后 caller 语句数不超过 1600。
- 如果 caller 已经很大，且 callee 有 backedge，则 callee 语句数不能超过 160。
- tiny leaf 有更宽预算：caller 块数不超过 256，语句数不超过 4096，但 tiny leaf 必须是单块、最多 6 条语句、无对象、只做标量计算并 return。

见 `inline_call_is_profitable` 和 tiny leaf 判断，`src/mir/passes/ipo/inlining.rs:1081`。

### 调用图模型

调用图：

```text
G = (Functions, Calls)
edge f -> g iff f has Terminator::Call to g
```

`collect_call_graph` 构建这个图，见 `src/mir/passes/ipo/inlining.rs:1262`。`function_is_recursive` 从候选函数沿调用边搜索，如果能回到自身就拒绝，见 `src/mir/passes/ipo/inlining.rs:1341`。

### CFG 改写

`inline_call` 做 alpha-renaming 和 block cloning：

1. 克隆 callee locals，为每个 callee local 分配 caller 中的新 LocalId。
2. 克隆 callee blocks，为每个 callee block 分配 caller 中的新 BasicBlockId。
3. 重映射 callee 语句和 terminator 中的 locals 和 block targets。
4. callee 的 return block 改写成对 caller destination 的赋值并跳到 continuation。
5. 在原 call block 末尾插入参数赋值。
6. 原 call terminator 改成 `Goto(callee_entry_clone)`。

见 `src/mir/passes/ipo/inlining.rs:1184`。

### 数学建模

内联保持语义的核心等价式是：

```text
caller:
  call callee(args) -> dst; goto cont

inline:
  params' = args
  execute cloned callee CFG with fresh locals/blocks
  on return value v: dst = v; goto cont
```

由于 locals 和 blocks 全部新建，callee 内部定义不会和 caller 冲突。由于内联只处理直接调用，且参数赋值在原 call block 中按顺序插入，调用约定层面的参数传递在 MIR 中变成普通赋值。

### ChangeSet

有内联时返回：

```text
ChangeSet::cfg() union ChangeSet::locals()
```

见 `src/mir/passes/ipo/inlining.rs:86`。

### 实现效果

内联直接删除 call terminator，暴露：

- 常量参数传播。
- callee 内部分支和 return 形状。
- callee 内部 load/store 与 caller 上下文的冗余。
- 小 helper 的调用开销和寄存器传参开销。

后续 `scalar-cleanup`、`pure-call-cse`、memory cleanup、loop optimizer 会消费这些新形状。

### 拒绝条件

- callee 过大。
- callee 在调用图上递归。
- compiler frame 元素过多。
- 内联后 caller 超过块数或语句数预算。
- 大 caller 内联带 backedge 的较大 callee。
- call 是 self call，交给自递归相关 pass。

### 测试

主要测试在 `tests/mir_passes.rs` 和 `tests/mir_bounded_power_ladder.rs`：

- `o1_revisits_small_function_inlining_after_loop_simplification`
- `o1_inlines_h103_loop_after_tail_recursion_elim`
- `pipeline_reduces_ladder_between_pure_call_cse_and_first_inlining`

## Tail Recursion Elimination

稳定 pass 名称：`tail-recursion-elimination`。实现入口在 `src/mir/passes/ipo/tail_recursion.rs:13`。它位于第一次 `small-function-inlining` 后、结构递归优化前，见 `src/mir/passes/pipeline.rs:53`。

### 识别条件

它使用 `RecursiveRegionSummary::analyze(function)` 找到函数参数和自调用站点。候选是：

- 直接调用自身。
- call 是 tail call。
- call 参数个数等于函数参数个数。

见 `src/mir/passes/ipo/tail_recursion.rs:39`。

### 数学建模

尾递归：

```text
f(params):
  ...
  return f(args)
```

等价于：

```text
f(params):
  loop_params = params
loop_header:
  ...
  tmp_args = args
  loop_params = tmp_args
  goto loop_header
```

必须用临时变量分阶段保存参数，因为 `args` 可能互相依赖。例如 `f(a, b)` 递归到 `f(b, a)` 时，如果直接顺序赋值会覆盖旧值。

### CFG 改写

实现步骤：

1. 为每个参数创建对应 loop local，见 `create_loop_params`，`src/mir/passes/ipo/tail_recursion.rs:125`。
2. 把函数体中对原参数的使用重映射到 loop local，见 `rewrite_body_params`，`src/mir/passes/ipo/tail_recursion.rs:168`。
3. 新增 prologue 入口块，把原参数 copy 到 loop local，然后跳到旧入口，见 `insert_param_prologue`，`src/mir/passes/ipo/tail_recursion.rs:146`。
4. 每个尾自调用块先把递归实参写入 staging 临时变量，再写回 loop local，最后 terminator 改为 `Goto(old_entry)`，见 `rewrite_tail_call`，`src/mir/passes/ipo/tail_recursion.rs:87`。

### ChangeSet

有变化时返回：

```text
ChangeSet::cfg() union ChangeSet::locals()
```

见 `src/mir/passes/ipo/tail_recursion.rs:31`。

### 实现效果

它删除递归调用帧、参数传递和 return 链，把递归变成普通循环。后续 `loop-simplify`、LICM、循环优化和寄存器分配都会按循环处理它。

### 拒绝条件

- 函数没有参数。
- 没有 tail self call。
- 自调用参数个数和参数列表长度不一致。
- 自调用不是 `RecursiveRegionSummary` 认定的 tail call。

### 测试

主要测试在 `tests/mir_passes.rs`：

- `tail_recursion_elim_uses_loop_locals_not_entry_params`
- `licm_keeps_tail_recursion_backedge_param_update_in_loop`
- `o1_inlines_h103_loop_after_tail_recursion_elim`

## Self Recursive Inlining

稳定 pass 名称：`self-recursive-inlining`。实现入口在 `src/mir/passes/ipo/inlining.rs:185`。它在 `structural-recursion-elimination` 之后、第二次 `small-function-inlining` 之前，见 `src/mir/passes/pipeline.rs:55`。

### 识别条件

它只处理很小、低风险的直接自递归函数：

- 初始自调用站点数至少 1，最多 2。
- 函数块数不超过 16。
- 函数没有对象 local。
- 函数没有内存写。
- 函数不调用非自身函数。
- 语句数不超过 96。
- 每轮展开自调用站点数最多 4。
- 最多展开 2 轮。
- 展开后函数块数不超过 96，语句数不超过 768。

见常量 `src/mir/passes/ipo/inlining.rs:48` 和 `self_recursive_seed_is_profitable`，`src/mir/passes/ipo/inlining.rs:1040`。

### 数学建模

它不是证明递归闭式，也不消除所有递归。它做的是有限展开：

```text
f body contains self-call S
replace S with one cloned copy of original seed f
repeat at most 2 rounds
```

展开后仍可能保留更深层递归调用。等价性来自普通内联等价性，增长由固定预算限制。

### CFG 改写

实现复用 `inline_call`。关键点是 seed 固定为展开前的原始函数：

```text
let seed = function.clone()
```

见 `src/mir/passes/ipo/inlining.rs:984`。这样每轮都是“加深一层”，而不是把已经膨胀的函数再平方级复制。

### 实现效果

它减少浅层递归调用开销，并暴露 base case、分支和标量计算给后续清理。它适合小递归 helper，不处理复杂内存、互递归或大函数。

### 拒绝条件

- 自调用站点太多或没有。
- 函数体太大。
- 有对象 local。
- 有内存写。
- 调用非自身函数。
- 展开后超过块数或语句数预算。

### 测试

主要测试在 `tests/mir_passes.rs`：

- `inline_self_recursive_once_expands_bounded_current_levels`

## Function Dead Code Elimination

稳定 pass 名称：`function-dead-code-elimination`。实现入口在 `src/mir/passes/ipo/function_dce.rs:11`。O1 早期和后期各运行一次，见 `src/mir/passes/pipeline.rs:58` 和 `src/mir/passes/pipeline.rs:106`。

### 识别条件

它从符号表中找到名字为 `main`、kind 为 `Function` 的入口函数，见 `find_main`，`src/mir/passes/ipo/function_dce.rs:48`。然后从 `main` 沿 `Terminator::Call` 构建可达集合。

### 图算法

调用图上做广度优先搜索：

```text
reachable = {}
queue = [main]
while queue not empty:
  f = pop(queue)
  for each direct callee g in f:
    if g is source function:
      push(g)
```

实现见 `reachable_functions`，`src/mir/passes/ipo/function_dce.rs:56`。

### 改写

遍历 `program.functions`，只保留 `reachable` 集合中的函数，见 `src/mir/passes/ipo/function_dce.rs:31`。

### 实现效果

它减少后续 pass 处理的函数数量，也删除最终不会输出的函数。早期运行为全局初始化 store 删除建立封闭源码函数集合；后期运行清掉内联、闭式化或循环优化之后变成不可达的函数。

### ChangeSet

有删除时返回 `ChangeSet::function_list()`；无删除返回 `ChangeSet::none()`，见 `src/mir/passes/ipo/function_dce.rs:31`。

### 拒绝条件

- 找不到 `main` 时不改写。
- callee 不是 `program.functions` 中的源码函数时不加入可达队列。

### 测试

主要测试在 `tests/mir_passes.rs`：

- `function_dce_removes_functions_unreachable_from_main`

流水线位置测试在 `tests/mir.rs`，确保后期 DCE 后继续跑标量清理。

## 分析与 pass 的对应关系

| 分析或结构 | 被谁使用 | 作用 | 能力边界 |
| --- | --- | --- | --- |
| `AliasFacts` | `load-store-forwarding`、`dead-store-elimination`、`dominated-load-cse`、`global-load-hoisting` | 给 place/address 分配 key，回答 may alias | 不能证明未知指针；精确 key 不存在时保守拒绝或 kill |
| `MemorySsaLite` | `load-store-forwarding`、`dominated-load-cse` | 给读写点提供到达定义和 MemoryStamp | 不完整时拒绝；不是完整 MemorySSA；不做任意 memory PRE |
| `DominatorTree` | dominated-load-cse、region-scalar-promotion 循环路径 | 证明第一次读支配后续读；参与 LoopInfo | 支配不能替代内存版本证明 |
| `LoopInfo` 和 `LoopSimplifyForm` | global-load-hoisting、region-scalar-promotion 循环路径 | 提供自然循环、前置块、专用出口 | 无法分析成 simplify form 时拒绝 |
| `RegionMemoryEffects` | global-load-hoisting | 判断循环区域是否 clobber 标量全局 | 只作为保守区域效果，不做重排证明 |
| `FunctionMemorySummaryAnalysis` | region-scalar-promotion | 判断调用是否读写某全局 | 未知 summary 当作可能访问 |
| `FunctionEffectAnalysis` | pure-call-cse | 判断 callee 是否纯 | 运行时和未知调用按 Observable |
| 调用图 | small-function-inlining、function-dead-code-elimination | 拒绝递归内联；删除不可达函数 | 只处理直接调用 |
| `RecursiveRegionSummary` | tail-recursion-elimination | 找自调用和 tail call | 只按已识别直接自调用改写 |
| liveness pressure budget | region-scalar-promotion | 限制新增局部造成寄存器压力 | 只是本地静态保护，不保证最终性能 |

## 答辩时可以这样解释

如果评委问“你们的内存优化是不是用了 MemorySSA”，准确回答：

> 用了一个保守的 MemorySsaLite，但不是完整 MemorySSA。它维护 unknown、all、base、key 四类到达定义通道，并在 CFG 合流处给出稳定 Phi 身份。`load-store-forwarding` 用它比较某个 key 的到达定义，`dominated-load-cse` 用它比较完整 MemoryStamp。它没有完整 MemoryPhi 输入边，也不支持任意 memory PRE；分析不完整时优化拒绝。

如果评委问“如何保证删除 store 不错”，准确回答：

> `global-initializer-store-elimination` 只删没有读、没有取址、没有未知写、没有非零写的零初始化全局零写；`dead-store-elimination` 只删被后续同 key 写覆盖且中间没有可能别名读的前一写，并且不穿越多前驱合流；`load-store-forwarding` 删除 store-back 时要求写回值就是从同一个 place 读出的 cached value。

如果评委问“为什么全局变量可以变局部变量”，准确回答：

> `global-load-hoisting` 只处理循环内不会被 clobber 的直接标量全局读，并在前置块加载一次。`region-scalar-promotion` 只处理未取址的直接标量全局；函数级路径在入口加载，在 return 或可能观察的 call 前 flush，在可能写全局的 call 后 reload；循环级路径要求 loop simplify form 和 dedicated exits，在 preheader load，在每个 dedicated exit flush。

如果评委问“内联为什么不会无限膨胀”，准确回答：

> `small-function-inlining` 先用调用图拒绝递归函数，再用块数、语句数、compiler frame 元素数、caller 增长预算限制克隆。`self-recursive-inlining` 是单独的有限展开，最多 2 轮、每轮最多 4 个自调用站点，并要求函数小、无对象、无内存写、只调用自身。

如果评委问“过程间纯调用复用怎么证明”，准确回答：

> `FunctionEffectAnalysis` 固定点把函数分成 Pure、ReadOnly、Observable。`pure-call-cse` 只复用 Pure 调用，并且只沿唯一前驱路径传播缓存；标量参数用到达值编号，结构参数用 operand 结构，任何 `Move`、参数重定义、内存参数被写、未知调用或 CFG 合流都会拒绝。
