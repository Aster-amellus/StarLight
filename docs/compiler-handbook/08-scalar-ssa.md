# 标量静态单赋值

本章解释 StarLight 的标量静态单赋值层。这里的“静态单赋值”只针对标量值：一个
`MirSsaValueId` 只有一个定义，使用点通过这个值编号引用定义点。它不是
MemorySSA，不给内存读写建立版本号，也不负责别名敏感的循环搬移、内存预取或内存
公共子表达式提前计算。

本章的代码锚点：

- 入口和流水线：`src/lib.rs`
- 静态单赋值数据结构：`src/mir/ssa/tree.rs`
- 可提升判定：`src/mir/ssa/promotion.rs`
- 构造、支配边界和重命名：`src/mir/ssa/builder.rs`
- 静态单赋值局部分析：`src/mir/ssa/analysis.rs`
- 固定点优化 pass：`src/mir/ssa/passes.rs`
- verifier：`src/mir/ssa/verify.rs`
- 静态单赋值到 LIR 的销毁和降低：`src/lir/lower_ssa.rs`
- 测试：`tests/ssa.rs`

## 入口和边界

真实调用路径在 `src/lib.rs`：

```text
build_mir
  -> MIR O1 或 required_pre_ssa_lowering
  -> mir::ssa::build_ssa
  -> verify_mir_ssa_lcssa，按调试选项启用
  -> optimize_ssa_with_debug，只有 -O1 启用
  -> deconstruct_lcssa，进入 LIR 前执行
  -> lower_mir_ssa_to_lir
```

`build_ssa_with_debug` 在未优化模式下先跑 required pre-SSA lowering，在优化模式下先跑
完整 MIR O1，然后构造静态单赋值；`build_lir_with_debug` 在降低到 LIR 前调用
`deconstruct_lcssa`，随后验证普通静态单赋值而不是循环闭合静态单赋值。

这说明本层有三个硬边界：

- MIR 仍然是控制流图、内存、循环和别名优化的主战场。
- 静态单赋值优化只处理标量值图、可折叠控制流和非常保守的只读 load 复用。
- 循环闭合静态单赋值只在优化和验证期间存在，降低到 LIR 前会被有控制地拆掉。

## 数据结构

`MirSsaProgram` 保留符号表、全局变量和函数列表。每个 `MirSsaFunction` 有四个核心表：

- `memory_objects`：仍需地址的对象，来自 MIR local 或全局/间接位置。
- `values`：标量静态单赋值值，每个值带 `origin`。
- `blocks`：基本块，保留原 MIR block 来源。
- `entry`：入口块。

`MirSsaValueOrigin` 描述值的定义来源：

- `Param`：函数参数。
- `InitialZero`：未显式定义前读取到的 SysY 局部零初值。
- `Phi`：控制流合流或循环出口合流。
- `Statement`：普通赋值语句。
- `Call`：调用返回值写入标量目的地。

值图可以看成有向图：

```text
definition node -> use edge -> consuming statement / terminator / phi incoming
```

`MirSsaPhi` 是合流节点，形式为：

```text
dst = phi(source local, [(pred_0, value_0), ..., (pred_n, value_n)])
```

它的数学含义是：程序沿哪条前驱边进入当前块，就选择该边对应的 `value_i`。本实现额外
标记 `MirSsaPhiKind::Merge` 和 `MirSsaPhiKind::LoopExit`。后者只用于循环闭合静态单赋值：
循环内定义、循环外使用的值必须先通过专用出口块上的 loop-exit phi 离开循环。

`MirSsaPlace` 和 `MirSsaOperand::CopyPlace`/`MovePlace` 表示仍未提升的内存位置。这些位置
不会获得内存版本。只要值来自 `Load`、`Store`、`AssignPlace`、`ZeroInit` 或调用副作用，
静态单赋值 pass 必须保守处理。

## 可提升判定

可提升计划由 `SsaLitePlan` 计算。它先收集地址相关事实，然后决定哪些 MIR local 可以变成
`MirSsaValueId`。

一个 local 可以提升，当且仅当满足：

- 它不是数组或聚合对象，除非它本身是指针值。
- 类型是 `i32`、`f32` 或 pointer。
- 它没有被取地址，或者它属于下面的非逃逸标量地址特例。

非逃逸标量地址特例处理这样的形态：

```text
p = &x
*p = v
read x 或 read *p
```

要把 `*p` 改成标量 `x`，源码要求：

- `p` 只由一次 `AddressOf(Local(x))` 绑定到一个目标 local。
- `x` 是非聚合的 `i32` 或 `f32`。
- `x` 的每一次取地址都能由有效别名 `p` 覆盖。
- `p` 的所有使用都不逃逸：不能传给未知调用，不能写入其他地方，不能作为复杂地址的一部分被观察。
- 允许的读写只包括直接读 `*p`、直接 store 到 `p` 指向的位置，以及普通标量表达式中不泄露
  `p` 的使用。

数学模型是一个非常小的别名等价：

```text
Alias(p) = x
load(*p)  == current_value(x)
store(*p, v) == define_new_value(x, v)
```

这个等价只在 `p` 不逃逸时成立。只要出现可能让外部观察到 `p` 的行为，模型失效，local
保持在内存中。

实现效果：

- 直接赋值到可提升 local 变成新的 `MirSsaValueId`。
- 对可提升 local 的 copy/move 变成当前值。
- 对 `*p` 的 store 变成对 `x` 的新标量定义。
- 对 `*p` 的 load 变成当前 `x` 值。
- 数组、全局、未知解引用和逃逸地址仍以 place 形式保留。

测试锚点：

- `keeps_arrays_as_places_and_promotes_scalar_index`
- `optimized_ssa_promotes_non_escaping_scalar_address_store`
- `optimized_ssa_inserts_phi_for_branching_scalar_address_stores`

## 构造算法

构造器使用经典的支配边界 phi 放置加支配树重命名，但实现带两个 StarLight 约束：活性剪枝和
循环闭合静态单赋值。

### 图结构

输入图是 MIR 控制流图：

```text
G = (B, E)
B: basic block
E: terminator successor edge
```

构造器还需要：

- `Cfg`：前驱、后继。
- `DominatorTree`：支配关系、立即支配者、支配树子节点。
- `dominance_frontier`：定义传播到合流点时需要放置 phi 的边界。
- `LoopInfo` 和 `LoopSimplifyForm`：用于循环出口 phi。
- `LoopExitFacts`：判断 local 是否在某个块 live，以避免死 phi。

支配关系的定义是：

```text
d dominates b  <=>  每条从 entry 到 b 的路径都经过 d
```

支配边界的直观含义是：某个定义从支配区域流出，多个路径在这里重新合流。对一个 local
`x`，如果 `x` 在块集合 `Def(x)` 中被定义，那么需要在迭代支配边界中放置 `phi(x)`：

```text
worklist = Def(x)
while worklist not empty:
  b = pop(worklist)
  for y in DominanceFrontier(b):
    if x live at y and y has no phi(x):
      insert phi(x) at y
      if y not in known definitions:
        add y to worklist
```

这里的 `if x live at y` 是剪枝条件。它避免为死值插入合流 phi，测试
`ssa_builder_does_not_create_dead_loop_exit_merges` 覆盖了这个边界。

### 循环闭合静态单赋值

循环闭合静态单赋值要求：如果一个值在循环内定义，并在循环外使用，那么它必须先经过循环的
专用出口块上的 loop-exit phi。

构造器先对每个 natural loop 调用 `LoopSimplifyForm::analyze`。如果循环不满足 loop-simplify
边界，构造器直接报错。原因是 loop-exit phi 的语义依赖专用出口：出口块的前驱必须全部来自
同一个循环内部，否则一个 phi 无法表达“从这个循环离开时的值”。

数学模型：

```text
Loop L = (header, blocks, exits)
v defined in L and used outside L
=> exists exit e in exits:
     v_exit = phi_loop_exit([(pred, v_pred) for pred in predecessors(e)])
     all outside uses consume v_exit or later values
```

实现里先强制把这些 local 加入对应出口块的 phi 列表，再把这些强制 phi 当成新定义继续跑
迭代支配边界。这样 loop-exit phi 既满足循环闭合要求，也能继续参与普通合流。

测试锚点：

- `inserts_loop_exit_phi_for_loop_defined_live_out`
- `ssa_builder_rejects_loop_without_simplified_boundary`
- `ssa_verifier_rejects_loop_value_bypassing_exit_phi`
- `optimized_ssa_preserves_loop_closed_exit_values`

### 支配树重命名

phi 放置完成后，构造器按支配树深度优先重命名。每个可提升 local 有一个值栈：

```text
stack[x] = 当前支配路径上 x 的最新 MirSsaValueId
```

处理块 `b` 时：

1. 把块首 phi 的 `dst` 入栈，因为它们在块开头定义。
2. 顺序扫描语句。每次写入可提升 local，就新建一个 `MirSsaValueId` 并入栈；每次读取，就使用
   栈顶当前值。
3. 扫描 terminator。调用目的地写入可提升 local 时生成 `Call` 来源的值。
4. 对每条后继边，为后继块的每个 phi 添加 `(当前块, 当前值)` incoming。
5. 递归处理支配树子节点。
6. 离开块时弹出本块压入的值，恢复父支配路径状态。

如果读取 local 时栈为空，构造器创建初始值：参数得到 `Param(index)`，普通 local 得到
`InitialZero`。LIR 降低时会在函数入口物化 `InitialZero`。

这个过程改写了两张图：

- 控制流图不变，只在块开头增加 phi 节点和 incoming 边注释。
- 数据流从“local 名字上的读写”改成“值定义到使用”的显式边。

实现效果：

- 后续 pass 不需要再猜一个 local 在某条路径上的当前值。
- 合流处的选择通过 phi 显式表达。
- 未提升的内存位置仍然通过 `MirSsaPlace` 保留，等待 LIR 和后端处理。

## verifier

verifier 有两个入口：

- `verify_mir_ssa_program`：检查普通静态单赋值。
- `verify_mir_ssa_lcssa`：先检查普通静态单赋值，再检查循环闭合约束。

普通检查包括：

- entry block 存在。
- phi 的 `dst` 存在，并且 `dst.source` 和 phi 的源 local 一致。
- 每个 phi 对每个实际前驱恰好有一个 incoming，且没有来自非前驱的 incoming。
- 每个值只有一个定义，定义来源必须和 `origin` 类型匹配。
- 每个目标块、全局符号、memory object 都有效。
- 每个使用点必须被定义点支配。
- 同一块内的普通语句定义必须出现在使用之前。
- call terminator 的返回值只允许在这条 outgoing edge 上支配后继 phi incoming。

循环闭合检查额外要求：

- 循环外语句和 terminator 不能直接使用循环内定义的值。
- 循环外 phi 如果接收循环内定义，必须是 `LoopExit` phi。
- 这个 `LoopExit` phi 必须位于专用出口块，并且 incoming 边来自循环内部。

测试锚点：

- `ssa_verifier_rejects_invalid_block_target`
- `ssa_verifier_rejects_non_dominating_branch_definition`
- `ssa_verifier_rejects_same_block_use_before_definition`
- `ssa_verifier_rejects_phi_value_from_the_wrong_incoming_edge`
- `ssa_verifier_rejects_loop_value_bypassing_exit_phi`
- `ssa_pass_manager_records_stats_and_verifies_each_pass`

## 固定点优化组

`optimize_ssa_with_debug` 只创建一个 pass 组：`ssa-fixed-point`。组内最多运行四轮，每轮顺序是：

```text
ssa-trivial-phi-elim
ssa-sccp
ssa-inst-simplify
ssa-simplify-cfg
ssa-global-cse
ssa-dce
```

每个子 pass 都是函数级 pass。调试选项启用 `verify_each` 时，每个子 pass 后都验证循环闭合
静态单赋值。pass 组统计 `rounds` 和每个 child 是否 changed，测试
`ssa_pass_manager_records_stats_and_verifies_each_pass` 固定了最大轮数和统计行为。

固定点的作用是让一个 pass 暴露另一个 pass 的机会。例如：

```text
sccp 把分支条件变成常量
  -> simplify-cfg 删除不可达块
  -> trivial-phi-elim 删除只剩一个输入的 phi
  -> dce 删除不再使用的计算
```

## pass：平凡 phi 消除

识别条件：

- phi 不是 `LoopExit`，因为优化阶段必须保持循环闭合静态单赋值。
- 除了自引用 incoming 之外，所有 incoming 都是同一个值。

数学模型：

```text
phi(v, v, ..., self, v) == v
```

如果每条可进入路径都选择同一个值，phi 没有选择信息，可以删掉。

图改写：

- 删除该 phi 节点。
- 建立 `dst -> v` 替换。
- 重写所有 operand 和 phi incoming 中对 `dst` 的引用。

实现效果：

- 减少 out-of-SSA 时需要生成的边复制。
- 暴露常量返回、死值和公共表达式机会。

测试锚点：

- `optimized_ssa_eliminates_trivial_phi_and_folds_return`
- `ssa_pass_manager_records_stats_and_verifies_each_pass`

## pass：稀疏条件常量传播

`ssa-sccp` 是稀疏条件常量传播。这里的“稀疏”指直接沿静态单赋值 use-def 图传播值，而不是给每个
local 反复扫描所有语句。当前实现是块可执行敏感，不是边可执行敏感：它记录哪些 block 可执行，
没有给每条 CFG edge 单独建 lattice 状态。

值格：

```text
Unknown       还不知道
Const(c)      已证明是常量 c
Overdefined   非常量、调用返回、内存读取、地址值或冲突常量
```

合并函数：

```text
merge(Unknown, x) = x
merge(Const(a), Const(a)) = Const(a)
merge(Const(a), Const(b)) = Overdefined, when a != b
merge(Overdefined, x) = Overdefined
```

识别条件：

- `Param` 和 `Call` 初始为 `Overdefined`。
- `InitialZero` 对 `i32` 和 `f32` 是常量零，对 pointer 不是常量。
- `Use`、一元、二元和 cast 可以在操作数都是常量时折叠。
- `AddressOf` 和 `Load` 直接视为 `Overdefined`。
- `SwitchBool` 或 `SwitchInt` 的判别值是常量时，只标记一个目标块可执行；判别值
  `Overdefined` 时标记所有目标；`Unknown` 时暂不扩展。

phi 的数学模型：

```text
state(phi) = merge(state(incoming_value) for incoming block executable)
```

因为不可执行块的 incoming 被忽略，`while (0)` 这类形态中的回边不会污染出口常量。测试
`optimized_ssa_sccp_ignores_unexecuted_loop_backedge_phi` 覆盖了这一点。

图改写：

- 求解结束后把所有 `Const(c)` 值登记为替换。
- 尝试删除可替换 phi。
- 重写函数中所有使用点。
- 不能把 phi incoming 改成常量，因为 incoming 存的是值编号，不是任意 operand；如果某个
  常量定义仍被 phi incoming 需要，保留该定义。

实现效果：

- 常量表达式被折叠成常量 operand。
- 常量分支随后交给 `ssa-simplify-cfg` 改成 `goto` 并删除不可达块。
- load、地址、调用和 place operand 不会被错误当成常量。

测试锚点：

- `optimized_ssa_folds_constant_branch_and_removes_unreachable_blocks`
- `optimized_ssa_sccp_ignores_unexecuted_loop_backedge_phi`
- `optimized_ssa_sccp_preserves_phi_incoming_definition`

## pass：指令简化

`ssa-inst-simplify` 做三类局部清理：替换传播、常量折叠、块内公共表达式消除。

识别条件：

- `Use(Const)` 或 `Use(Value)` 可以传播。
- 一元、二元和 cast 的操作数全是常量时，用 MIR 的常量折叠函数求值。
- 块内出现相同的可键表达式时，可以复用前一个值。
- 可键的标量表达式包括一元、二元、cast；交换律二元运算会把左右操作数排序。
- 块内表达式表遇到 `AssignPlace`、`Store`、`ZeroInit` 会清空，因为这些语句可能改变 place
  读出的值。

数学模型：

```text
value = c              =>  replace(value, Const(c))
value = other_value    =>  replace(value, other_value)
e(a, b) == e(b, a)     =>  for commutative e
```

图改写：

- 建立 value 到 operand 的替换表。
- 删除不再需要的纯赋值。
- 重写后续语句和 terminator。
- 对仍被 phi incoming 需要的常量定义，保留 `dst = Const(c)` 形态，避免 phi incoming 无法引用
  常量。

实现效果：

- 减少 LIR vreg 数量。
- 合并同一基本块内重复纯计算。
- 为后续控制流简化和死代码删除暴露更多机会。

测试锚点：

- `optimized_ssa_reuses_repeated_scalar_expression`
- `optimized_ssa_keeps_block_local_place_cse`
- `ssa_pass_manager_records_stats_and_verifies_each_pass`

## pass：控制流简化

`ssa-simplify-cfg` 目前只做两件事：折叠常量分支，删除不可达块。

识别条件：

- `SwitchBool` 的 false target 和 true target 相同。
- `SwitchBool` 判别 operand 是常量。
- `SwitchInt` 没有 case。
- `SwitchInt` 判别 operand 是 `i32` 常量。

数学模型：

```text
if Const(true)  then T else F  => goto T
if Const(false) then T else F  => goto F
switch Const(k) cases default => goto selected_target(k)
```

图改写：

- 把 terminator 改成 `Goto(target)`。
- 从 entry 做可达性遍历。
- 重建 block arena，只保留可达块。
- 重映射所有 terminator target 和 phi incoming block。
- 删除来自不可达前驱的 phi incoming。

实现效果：

- 不可达调用、store、计算和 phi 被移出后续 pass 的工作集。
- 可达图变小，trivial phi 和 dead code 更容易出现。

边界：

- 不做跳转穿透。
- 不合并普通空块。
- 不复制块。
- 不做路径条件推理；路径条件只来自 `ssa-sccp` 已经写成常量的分支。

测试锚点：

- `optimized_ssa_folds_constant_branch_and_removes_unreachable_blocks`
- `optimized_ssa_sccp_ignores_unexecuted_loop_backedge_phi`

## pass：全局公共子表达式消除

`ssa-global-cse` 沿支配树复用已经计算过的表达式。它不是完整全局值编号，也不是部分冗余消除：
不会在边上插入新计算，只会用支配当前块的已有定义替换当前定义。

识别条件：

- 构建 `SsaCfg`、`SsaDominatorTree`、支配树子节点和 natural loop 集合。
- 沿支配树深度优先遍历，子树继承父块表达式表。
- 可复用的标量表达式包括一元、二元、cast 和可键的 `AddressOf`。
- 二元交换律运算规范化操作数顺序。
- `Load(place)` 只有在整个函数只包含 `Assign` 语句且没有 call 时才允许进入全局表。
- 全局和内存 place 用简单 stamp 表示读版本；未知解引用进入 unknown 类。

数学模型：

```text
if def(e) dominates use(e) and key(e_1) == key(e_2):
  e_2 can be replaced by value(e_1)
```

对 load 的额外模型非常保守：

```text
load(place, stamp) == previous load(place, same stamp)
```

但因为 `memory_readonly` 必须为 true，实际允许的是“函数内没有 place 写、store、zero_init、
call”的只读函数。只要出现写全局、写内存或调用，load 全局公共子表达式消除就不会跨过它。

循环闭合边界：

```text
definition inside loop and use outside loop => cannot reuse
```

实现里通过 `cse_reuse_preserves_lcssa` 拒绝把循环内定义拿到循环外用。否则一个普通替换就会绕过
loop-exit phi，破坏循环闭合静态单赋值。测试
`ssa_global_cse_does_not_export_loop_expression_without_exit_phi` 固定了这个边界。

图改写：

- 表达式表从支配树父节点克隆到子节点。
- 命中已有表达式时，删除当前 `Assign`，把 `dst` 替换为已有值。
- 遇到 `AssignPlace`、`Store`、`ZeroInit` 和 call 时更新内存状态；在非只读函数中 load 不入表。
- 完成后统一重写 operand 和 phi incoming。

实现效果：

- 消除跨支配块的重复纯标量计算。
- 在无写、无调用的函数中复用重复全局 load。
- 不跨循环出口偷用循环内部值。

测试锚点：

- `optimized_ssa_reuses_dominated_scalar_expression`
- `ssa_global_cse_does_not_export_loop_expression_without_exit_phi`
- `optimized_ssa_reuses_repeated_global_load_without_write`
- `optimized_ssa_keeps_global_load_after_global_write`
- `optimized_ssa_keeps_global_load_after_branch_write`

## pass：死代码删除

`ssa-dce` 是静态单赋值值图上的标记清扫。它只删除无副作用的死标量定义和死 phi。

根集合：

- 所有 terminator 使用的值：return、switch 判别值、call 参数和 call place destination。
- 非纯语句使用的值：store、place 赋值、zero init、load 所在的赋值等。

可删除的右值：

- `Use`
- 一元运算
- 二元运算
- cast
- `AddressOf`

不可删除的内容：

- `Load`，因为当前层没有内存版本证明这个 load 无观察效果。
- `AssignPlace`
- `Store`
- `ZeroInit`
- call terminator
- 控制流 terminator

数学模型：

```text
live = roots
while worklist not empty:
  v = pop()
  if v defined by phi:
    mark all incoming values live
  if v defined by pure assign:
    mark all operand values live

delete definition d if d.dst not in live and d.rvalue is removable
delete phi p if p.dst not in live
```

图改写：

- 删除不 live 的 phi。
- 删除不 live 的纯 `Assign`。
- 不重排语句，不删除内存操作。

实现效果：

- 去掉 SCCP、指令简化和公共表达式消除留下的无用定义。
- 减少 LIR vreg 和后端寄存器压力。
- 不承担内存死代码删除职责。

测试锚点：

- `optimized_ssa_removes_dead_scalar_assignments`
- `optimized_ssa_adce_removes_dead_phi_tree`

## 循环闭合静态单赋值销毁

进入 LIR 前，`deconstruct_lcssa` 只删除“平凡的 loop-exit phi”，然后运行一次 SSA 控制流简化。
这里有一个重要注释：这一边界之后不能再运行 SSA 优化。原因是 loop-exit phi 是为了保护优化期
的循环边界；降低前可以删除已经平凡化的出口桥，但不能让新的 SSA 优化再拿循环内定义直接替换
循环外使用。

数学模型：

```text
loop_exit_phi(v, v, ..., self, v) == v
```

它只在所有非自引用输入相同的情况下成立。非平凡 loop-exit phi 会保留到 LIR 降低，由
phi copy 机制处理。

## phi 到 LIR 边复制

`lower_mir_ssa_to_lir` 把每个 `MirSsaValueId` 映射到一个 LIR virtual register。普通语句直接降低，
phi 节点在控制流边上生成复制。

对每个 phi：

```text
block B has phi dst = phi([(P0, v0), (P1, v1)])
=> on edge P0 -> B insert copy dst <- v0
=> on edge P1 -> B insert copy dst <- v1
```

多个 phi 会在同一条边上形成并行复制。并行复制不能简单顺序执行，因为可能出现交换：

```text
a <- b
b <- a
```

当前算法反复选择一个安全复制：如果某个 copy 的 `dst` 没有被其他 pending copy 当作 `src`，
就可以先执行。若所有复制形成环，就创建临时 vreg 保存一个源，然后打破环。

边拆分规则：

- 前驱 terminator 是 call 时拆边。
- 前驱有多个后继，并且当前后继在其中时拆边。

拆边后，新 LIR block 只包含 phi copies 和 `goto succ`，原前驱的 terminator 被重定向到新块。
如果不需要拆边，复制直接追加到前驱块末尾。

初始零值也在这里物化：`InitialZero` 值对应的 vreg 会在 LIR entry 开头插入零常量赋值。

实现效果：

- 静态单赋值值成为 LIR vreg。
- phi 语义变成边上的普通复制，供 LIR cleanup、Machine coalescing 和寄存器分配继续处理。
- 未提升 memory object 只在实际降低到 `LirPlace::FrameObject` 时创建 frame object，因此被 SSA
  清理完全消掉的内存对象不会占用栈槽。

测试锚点：

- `tests/lir.rs` 中的 phi lowering 和 LIR verifier 测试覆盖边复制输出。
- `tests/ssa.rs` 中的所有构造、循环闭合和优化测试保证降低前的 SSA 不破坏约束。

## 答辩要点

评委问“这层做了什么”时，可以按下面顺序回答：

1. 它是标量值层，不是内存优化层。可提升 local 变成单赋值值，数组、全局、逃逸地址和未知解引用
   保持为 place。
2. 构造算法是支配边界 phi 放置加支配树重命名。额外加了活性剪枝和 loop-exit phi。
3. verifier 检查单定义、支配使用、phi incoming 与真实前驱一致，以及循环闭合约束。
4. 优化是四轮固定点，依次做平凡 phi、稀疏条件常量传播、指令简化、控制流简化、支配树公共
   子表达式消除、死代码删除。
5. load 复用只在函数只读时发生；死代码删除不删 load。别名敏感 load/store 优化属于 MIR
   MemorySSA 或后续层，不属于这里。
6. 降低到 LIR 时，phi 变成边复制；需要时拆边，并用临时 vreg 解决并行复制环。

## 本章可验证命令

这些命令只验证本章描述的实现边界：

```sh
cargo test --test ssa ssa_pass_manager_records_stats_and_verifies_each_pass -- --exact
cargo test --test ssa optimized_ssa_promotes_non_escaping_scalar_address_store -- --exact
cargo test --test ssa optimized_ssa_reuses_repeated_global_load_without_write -- --exact
cargo test --test ssa optimized_ssa_keeps_global_load_after_global_write -- --exact
cargo test --test ssa ssa_global_cse_does_not_export_loop_expression_without_exit_phi -- --exact
```
