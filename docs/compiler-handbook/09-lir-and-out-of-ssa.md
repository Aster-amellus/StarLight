# LIR 与退出 SSA

本章解释 StarLight 从标量 SSA 降到 LIR 的真实代码路径，以及 LIR 在进入 RISC-V Machine 之前做的全部清理工作。这里的 SSA 指 scalar static single assignment，代码名是 `MirSsaProgram`；LIR 指低层中间表示，代码名是 `LirProgram`。本章不把旧设计、计划文档或已经删除的实验 pass 当成现状，所有结论以当前源码为准。

核心入口：

- `src/lib.rs:162` 的 `build_lir_with_debug` 是公共路线：构造 SSA，退出循环闭合 SSA，降到 LIR，可选验证，可选 LIR cleanup。
- `src/mir/ssa/passes.rs:41` 的 `deconstruct_lcssa` 是退出循环闭合 SSA 的唯一位置。
- `src/lir/lower_ssa.rs:19` 的 `lower_mir_ssa_to_lir` 是 SSA 到 LIR 的 lowering。
- `src/lir/passes/lib.rs:12` 的 `run_lir_cleanup` 是 LIR 优化入口。
- `src/lir/verify.rs:7` 的 `verify_lir_program` 是 LIR 验证器。
- `src/codegen/riscv/machine/lower.rs:125` 的 `lower_lir_function_to_machine` 是 LIR 到 Machine 的边界。

## 1. 这一层负责什么

LIR 的作用是把 SSA 的“值图”变成接近机器的“存储位置加控制流图”，但仍保留目标无关的表达式和内存位置。

从整体流水线看：

```text
MIR O1 或 required pre-SSA lowering
  -> 标量 SSA 构造和 SSA cleanup
  -> deconstruct_lcssa
  -> lower_mir_ssa_to_lir
  -> 可选 verify_lir_program
  -> 可选 run_lir_cleanup
  -> lower_lir_function_to_machine
```

LIR 不是新的高层优化主战场。当前 LIR cleanup 只做三件事：

1. 块内虚拟寄存器复制传播；
2. 块内 load-use 调度；
3. 死的虚拟寄存器赋值删除。

它不做控制流图删除，不做地址提升，不做支配树分析，不做循环分析，不做活跃性分析，不做跨块全局死代码删除。`tests/lir.rs:216` 到 `tests/lir.rs:909` 的一组地址相关测试锁住了这些边界：cleanup 不应合成 `loop.index.base`，不应把行基址提升到循环前，也不应缓存来自内存加载的下标。

## 2. LIR 数据模型

数据结构定义在 `src/lir/tree.rs`。

### 2.1 Program 和 Function

`LirProgram` 包含符号表、全局变量和函数列表。`LirFunction` 包含：

- `vregs`：虚拟寄存器声明，代码名 `VRegDecl`；
- `frame_objects`：必须保留地址身份的栈对象，代码名 `FrameObject`；
- `blocks`：基本块 arena；
- `entry`：入口块。

数学上可以把一个 LIR 函数看成：

```text
F = (V, M, B, entry)
```

其中：

- `V` 是虚拟寄存器集合；
- `M` 是 frame object 集合；
- `B` 是基本块集合；
- `entry` 属于 `B`。

每个基本块 `b` 是：

```text
b = (source, statements, terminator)
```

`source` 记录它来自哪个 MIR 基本块，主要用于 dump 和调试；真实控制流由 `terminator` 的目标块编号决定。

### 2.2 Place、Operand、Rvalue

`LirPlace` 表示可读写位置：

- `VReg(v)`：虚拟寄存器；
- `FrameObject(o)`：栈帧对象；
- `Global(g)`：全局对象；
- `Deref(address)`：指针解引用；
- `Index { base, index, stride, element }`：数组样式地址。

`LirOperand` 表示值：

- `Const(c)`：常量；
- `Copy(place)`：从位置读值；
- `Move(place)`：移动语义的位置读值。

`LirRvalue` 表示右值：

- `Use`、`Unary`、`Binary`、`Cast` 是标量计算；
- `AddressOf(place)` 取地址；
- `Load(place)` 显式内存加载。

这里有一个重要边界：在 LIR 里，`Copy(Deref(...))` 和 `Copy(Index(...))` 在语义上也是内存读；`Load(place)` 是 lowering 显式保留下来的内存读。cleanup 在判断能否删除或调度时会区分这两类写法。

### 2.3 Statement 和 Terminator

`LirStatement` 有三类：

- `Assign { place, rvalue }`：把右值写到位置；
- `Store { address, value, ty }`：通过地址写内存；
- `ZeroInit { place, elements, element }`：批量清零。

`LirTerminator` 有：

- `Goto`；
- `SwitchBool`；
- `SwitchInt`；
- `Call`；
- `Return`；
- `Unreachable`。

LIR 控制流图是从 terminator 构造的有向图：

```text
G = (B, E)
E = {(b, s) | s 是 b.terminator 的后继}
```

当前 LIR cleanup 不构造这个图对象。只有 lowering φ 时用 terminator 局部计算边，验证器也只检查后继编号存在。

## 3. 退出循环闭合 SSA

SSA cleanup 后，`build_lir_with_debug` 会调用 `deconstruct_lcssa`。代码注释明确说明：这一边界之后不能再跑 SSA 优化。

循环闭合 SSA 的目的，是让循环内定义、循环外使用的值在循环出口块上经过 `LoopExit` φ。进入 LIR 前，当前实现只删除“平凡的 LoopExit φ”，然后简化 SSA 控制流。

识别条件：

```text
phi.kind == MirSsaPhiKind::LoopExit
并且该 phi 满足 eliminate_trivial_phis_matching 的平凡条件
```

数学模型：

```text
phi dst = φ(v1 from p1, v2 from p2, ...)
若所有实际 incoming 值相同，或只等于 dst 与同一个有效值，
则 dst 与该有效值等价。
```

改写效果：

- 删除不提供新选择语义的循环出口 φ；
- 后续 `simplify_cfg` 可以折叠只为这些 φ 服务的出口桥接块；
- 保留非平凡 φ，交给 LIR lowering 转成边上复制。

边界：

- 这不是通用 SSA deconstruction；
- 这一步不做新的 SSA 优化；
- 非平凡循环出口 φ 不会被强行消掉。

源码锚点：`src/mir/ssa/passes.rs:41`。

## 4. SSA 到 LIR 的 lowering

`FunctionLowerer::lower` 的顺序很重要：

```text
seed_blocks
lower_blocks
insert_phi_copies
insert_initial_zero_defs
```

源码锚点：`src/lir/lower_ssa.rs:68`。

### 4.1 先建立块映射

`seed_blocks` 为每个 SSA block 预先创建一个 LIR block，并记录：

```text
block_map[ssa_block.raw()] = lir_block
```

这样后续 lowering terminator 时可以直接把 SSA 后继映射成 LIR 后继。

图模型：

```text
给定 SSA 控制流图 Gs = (Bs, Es)
创建 LIR 初始图 Gl = (Bl, El)
其中每个 bs in Bs 都有唯一 bl = map(bs)
```

这一步只建节点，还不填语句和终结符。

### 4.2 标量值映射为虚拟寄存器

`value_vreg` 把每个 `MirSsaValueId` 延迟映射为一个 `VRegId`。映射表是：

```text
value_bindings: MirSsaValueId.raw -> VRegId
```

来源类型决定虚拟寄存器 kind：

- `Param(_)` 变成 `LocalKind::Param`；
- `InitialZero`、`Phi`、`Statement`、`Call` 变成 `LocalKind::Temp`。

如果来源是 `InitialZero`，`value_vreg` 还会把该 SSA value 记录到 `initial_zero_values`，稍后统一插入入口块零值定义。

源码锚点：`src/lir/lower_ssa.rs:413`。

### 4.3 内存对象映射为 frame object

`memory_binding` 把 SSA 的 `MemoryObjectId` 映射为 LIR `FrameObjectId`：

```text
memory_bindings: MemoryObjectId.raw -> FrameObjectId
```

它只为 SSA cleanup 后仍然存在的 memory object 建 frame slot。保留的信息包括名字、类型、对象形状、来源 local、大小和对齐。数学上，frame object 是必须保持地址身份的内存对象集合 `M`，后端会把它们放进真实栈帧。

源码锚点：`src/lir/lower_ssa.rs:448`。

### 4.4 place 和 rvalue 的逐项转换

lowering 基本是一一映射：

| SSA | LIR |
| --- | --- |
| `MirSsaStatement::Assign { dst, rvalue }` | `LirStatement::Assign { place: VReg(value_vreg(dst)), rvalue }` |
| `AssignPlace` | `Assign` 到 lowering 后的 place |
| `Store` | `Store` |
| `ZeroInit` | `ZeroInit` |
| `MirSsaOperand::Value(v)` | `Copy(VReg(value_vreg(v)))` |
| `MirSsaPlace::Memory(o)` | `FrameObject(memory_binding(o))` |
| `Global`、`Deref`、`Index` | 结构递归保留 |
| `MirSsaTerminator` | 同构的 `LirTerminator` |

这说明 LIR lowering 不重新做语义推导。它把 SSA 中已经证明的标量优化结果保存为更接近机器的形式。

## 5. φ 到边上并行复制

SSA 的 φ 不能直接存在于 LIR，因为 LIR block 只有顺序语句和一个 terminator。当前实现把每个 φ 转成前驱边上的并行复制。

### 5.1 识别条件

遍历每个 SSA block 的 `phis`：

```text
对 block S 中的 phi dst = φ(value_i from pred_i)
若 value_i 映射后的 src 与 dst 不相同
则在边 pred_i -> S 上增加 copy dst <- src
```

源码锚点：`src/lir/lower_ssa.rs:283`。

### 5.2 数学模型

对一条控制流边 `p -> s`，假设有多个 φ incoming 选择在这条边发生：

```text
x1' = y1
x2' = y2
...
xn' = yn
```

这些赋值必须是并行语义：所有右边的 `yi` 都读取跳边前的旧值，所有左边的 `xi'` 都在进入后继前同时生效。

如果按普通顺序赋值直接写：

```text
a = b
b = a
```

会破坏交换语义，因为第二句读到的是新 `a`。所以 lowering 必须先解决并行复制图里的环。

把复制集合建模为有向图：

```text
copy edge: dst <- src
图中边方向 src -> dst
```

如果存在入环，例如 `a <- b`、`b <- a`，就需要临时虚拟寄存器保存一个旧值。

### 5.3 消环算法

`resolve_parallel_phi_copies` 的算法：

1. 删除 `dst == src` 的自复制；
2. 如果存在一个复制 `dst <- src`，并且没有其他复制还需要读取 `dst` 作为源，那么可以安全顺序执行它；
3. 如果找不到这样的复制，说明剩余复制中存在环；
4. 选择第一个复制 `dst <- src`，新建一个临时虚拟寄存器 `temp`；
5. 先发出 `temp <- src`；
6. 把所有仍要读取 `src` 的 pending copy 改成读取 `temp`；
7. 回到第 2 步。

用二元交换表示：

```text
并行语义：a' = b, b' = a
顺序化：
temp = b
b = a
a = temp
```

复杂度：

- 外层最多处理复制数量加临时数量；
- 每轮用 `position` 和 `any` 在线性数组上查找；
- 单条边 copy 数通常等于后继块 φ 数，因此实现选择简单数组扫描，不引入额外图结构。

源码锚点：`src/lir/lower_ssa.rs:324`。
测试锚点：`tests/lir.rs:1101` 的 `optimized_lir_lowers_loop_phi_swaps_as_parallel_copies` 检查循环交换需要生成无源码 local 的临时虚拟寄存器。

### 5.4 边拆分

并行复制必须放在“只属于这一条边”的位置。`edge_needs_split` 判断是否需要新建 split block：

```text
需要拆边，当：
1. 前驱 terminator 是 Call；或
2. 前驱有多个唯一后继，并且当前后继在其中。
```

原因：

- `Call` 的复制不能插入 call 前，否则复制会在调用之前发生；必须插入 call target 之后的专用块；
- 多后继分支上的复制不能直接追加到前驱块末尾，否则所有分支都会执行它。

改写：

```text
原图：pred -> succ
新图：pred -> split -> succ
split.statements = resolved_phi_copies
pred.terminator 中指向 succ 的目标改成 split
```

如果不需要拆边，就把复制追加到前驱块语句末尾，也就是 terminator 之前。

源码锚点：`src/lir/lower_ssa.rs:390`、`src/lir/lower_ssa.rs:407`。
测试锚点：

- `tests/lir.rs:1062` 检查条件分支产生的 φ 常量在关键边上 lowering 成复制；
- `tests/lir.rs:1082` 检查 call 后继边上的 φ 复制不会插到 call 前。

## 6. InitialZero 的入口定义

SSA 中 `InitialZero` 表示某些标量值的初始零。LIR 没有这种 origin，因此 lowering 在所有 block 降完、φ copy 插完之后，把这些值变成入口块开头的普通常量赋值。

识别条件：

```text
MirSsaValueDecl.origin == MirSsaValueOrigin::InitialZero
```

数学模型：

```text
对每个初始零值 z，令 z = 0 在 entry 的第一条语句前成立。
```

`zero_value` 的类型规则：

- `F32` 生成 `ConstValue::F32(0.0f32.to_bits())`；
- `I32`、`Pointer` 和 `Void` 生成 `ConstValue::I32(0)`。

改写效果：

```text
entry.statements = [z1 = 0, z2 = 0, ...] + old_entry.statements
```

实现把 raw id 排序后插入，保证 dump 稳定。

源码锚点：`src/lir/lower_ssa.rs:365`、`src/lir/lower_ssa.rs:558`。

## 7. LIR 验证器真实能力

`verify_lir_program` 是结构验证器，不是数据流验证器。

它检查：

- 函数入口 block id 存在；
- 每条语句引用的 `VRegId`、`FrameObjectId`、global symbol 存在；
- `Deref` 和 `Index` 内部 operand/place 递归有效；
- `Call` 的 callee symbol 存在；
- terminator 的目标 block id 存在。

它不检查：

- 虚拟寄存器是否先定义后使用；
- 类型是否完全匹配；
- frame object 是否越界；
- load/store 是否 alias 安全；
- CFG 是否可达；
- φ copy 是否支配使用；
- cleanup 是否保持活跃性。

因此答辩时不能说“LIR verifier 证明 cleanup 合法”。正确说法是：cleanup 的合法性来自 pass 本身的局部条件，verifier 只证明改写后引用的编号和跳转目标仍然有效。

源码锚点：`src/lir/verify.rs:7`。
测试锚点：`tests/lir.rs:36` 的 `lir_verifier_rejects_invalid_block_target` 只构造了非法目标块并检查报错。

## 8. LIR O1 cleanup 总览

`run_lir_cleanup` 只在 `options.optimize == true` 时运行。每个函数进入一个固定点循环：

```text
loop {
    changed = false
    对每个 block 执行 cleanup_block
    执行 schedule_loads
    执行 remove_dead_vreg_assignments
    若 changed == false，停止
}
```

源码锚点：`src/lir/passes/lib.rs:19`。

它没有显式最大轮数。终止依赖当前三个 pass 的单调性质：

- copy propagation 只替换已有 operand，不新增语句；
- load scheduling 只把 load 向块内更早位置移动，没有 pass 把它移回去；
- dead assignment elimination 只删除语句，不新增语句。

这一层也没有 pass manager，没有 pass stats，没有 analysis cache。它直接就地改 `LirFunction`。

## 9. 块内虚拟寄存器复制传播

实现位置：`src/lir/passes/block_cleanup.rs` 和 `src/lir/passes/copy_propagation.rs`。

### 9.1 识别条件

在一个基本块内，从上到下扫描语句，维护：

```text
copies[dst.raw()] = src
```

当遇到：

```text
dst = copy src
```

且 `dst` 和 `src` 都是虚拟寄存器，并且 `dst != src`，就记录 `dst -> src`。

在处理每条语句之前，先用当前 `copies` 重写右值和地址操作数。遇到写入某个虚拟寄存器时，调用 `kill_vreg` 删除所有以该寄存器为目的或来源的复制事实。

### 9.2 数学模型

块内顺序语句形成一条线性控制流：

```text
s1; s2; ...; sn
```

如果在位置 `i` 有 `b = a`，并且从 `i` 到位置 `j` 之间没有重新定义 `a` 或 `b`，那么在位置 `j` 使用 `b` 等价于使用 `a`：

```text
∀ state, eval_j(b) = eval_j(a)
```

复制事实是块内环境：

```text
E(v) = root source vreg
```

`copy_target` 会沿着 `E` 追踪链，例如 `c -> b -> a`，最终把 `c` 替换为 `a`。如果追踪中发现环，它返回当前节点，避免无限循环。

### 9.3 图结构和改写

复制关系可以看成虚拟寄存器有向图：

```text
dst -> src
```

改写时不是重排图节点，而是把 operand 中的 `VReg(dst)` 改成根源 `VReg(src_root)`。被改写的位置包括：

- rvalue 中的 operand；
- `Deref` 的地址 operand；
- `Index` 的 base 地址部分和 index operand；
- `SwitchBool`、`SwitchInt`、`Return` 的 operand；
- `Call` 参数。

`Call` 是边界：处理 call 参数和 destination 后，`copies.clear()`。如果 call 写入虚拟寄存器 destination，会先 kill 该寄存器。这样避免把调用前的复制事实错误带到调用后。

### 9.4 边界

这个 pass 不跨基本块传播复制，因为没有计算支配、可达性或边上可用性。它也不把代数恒等式下沉到 LIR，例如：

```text
x + 0
x * 1
```

这类标量恒等式属于 MIR 或 SSA cleanup。`tests/lir.rs:135` 的 `lir_cleanup_leaves_scalar_identities_to_ssa` 明确检查 LIR cleanup 不做这些化简。

### 9.5 实现效果

典型改写：

```text
%b = copy %a
%c = add.i32 %b, i32:1
return %c
```

变成：

```text
%c = add.i32 %a, i32:1
return %c
```

随后 dead assignment elimination 删除 `%b = copy %a`。

测试锚点：`tests/lir.rs:73` 的 `lir_cleanup_propagates_block_local_vreg_copies_and_removes_dead_copy`。

复杂度：对每个 block 做线性扫描；每次 `copy_target` 追踪复制链，最坏和当前块内复制链长度成正比。因为只在块内运行，规模受单块语句数限制。

## 10. Load-use 调度

实现位置：`src/lir/passes/load_use_schedule.rs`。

### 10.1 识别条件

候选语句必须是：

```text
Assign {
    place: VReg(load_dst),
    rvalue: Load(load_place)
}
```

调度器从左到右扫描基本块。遇到候选 load 后，尝试把它向前交换，直到前一条语句不能交换。

### 10.2 合法交换条件

`can_swap_load_before(load, previous)` 要求前一条语句也必须是赋给虚拟寄存器的 `Assign`，并且满足：

1. 前一条 rvalue 是纯的非内存右值；
2. 前一条 destination 不是 load destination；
3. load 的地址计算不使用前一条 destination；
4. 前一条 rvalue 不使用 load destination。

纯的非内存右值包括：

- `Use`；
- `Unary`；
- `Binary`；
- `Cast`；
- `AddressOf`。

但如果这些右值内部通过 `Copy(Deref(...))` 或 `Copy(Index(...))` 读取内存，就不是纯的非内存右值。`rvalue_has_memory_read` 和 `place_has_memory_read` 用递归检查处理这个边界。

### 10.3 数学模型

考虑相邻两条语句：

```text
previous: d = f(args)
load:     l = load address
```

交换后：

```text
l = load address
d = f(args)
```

合法条件等价于：

```text
d 不属于 uses(address)
l 不属于 uses(f(args))
d != l
f(args) 没有内存读写副作用
```

这样交换不会改变：

- load 读取的地址；
- previous 计算用到的值；
- 两条语句写入的目标；
- 可观测内存顺序。

它没有使用 alias analysis，因此遇到任何显式或隐式内存读都会停止。它也只穿过纯计算，不穿过 store、zero init、call、terminator 或另一个非候选 statement。

### 10.4 图结构和改写

这里的图是单个基本块内的依赖有向无环图的局部片段。实现没有显式建图，而是用集合函数近似检查两类边：

- 地址依赖边：`previous.dst -> load.address`；
- 值依赖边：`load.dst -> previous.rvalue`。

如果这两类边不存在，并且 previous 无内存读，load 就可以越过 previous。改写用 `Vec::remove(index)` 和 `Vec::insert(target, statement)` 移动语句。

### 10.5 实现效果

目标是让较晚的独立 load 提前，给后端和硬件更多隐藏 load latency 的空间。

典型改写：

```text
%a = load *%addr_a
%sum = add.i32 %a, i32:1
%b = load *%addr_b
%out = add.i32 %sum, %b
```

变成：

```text
%a = load *%addr_a
%b = load *%addr_b
%sum = add.i32 %a, i32:1
%out = add.i32 %sum, %b
```

测试锚点：

- `tests/lir.rs:911` 的 `lir_cleanup_schedules_independent_load_before_alu_use` 检查独立 load 前移；
- `tests/lir.rs:968` 的 `lir_cleanup_keeps_load_after_address_definition` 检查 load 不能越过地址定义；
- `tests/lir.rs:1013` 的 `lir_cleanup_keeps_load_after_same_destination_definition` 检查 load 不能越过同 destination 定义。

复杂度：每个 load 最坏向前扫描同一 block 的所有前驱语句，并在移动时执行 `remove`/`insert`，所以单块最坏接近二次复杂度。LIR cleanup 没有全局调度器，这个成本只发生在基本块内部。

## 11. 死虚拟寄存器赋值删除

实现位置：`src/lir/passes/dead_code_elim.rs`。

### 11.1 识别条件

`remove_dead_vreg_assignments` 先统计全函数虚拟寄存器 use count，然后删除满足条件的语句：

```text
Assign { place: VReg(v), rvalue }
并且：
1. 这是 v = copy v 的自复制；或
2. use_count[v] == 0 且 rvalue 可以无副作用删除。
```

删除后重新统计，直到本轮没有删除。这样可以处理链式死代码：

```text
%b = copy %a
%c = add %b, 1
```

如果 `%c` 后来无人使用，第一轮删 `%c`，第二轮 `%b` 的 use count 变成 0，再删 `%b`。

### 11.2 Use count 的含义

统计函数只统计“读到虚拟寄存器的地方”：

- rvalue 中的 operand；
- assignment destination place 的地址部分；
- store address 和 value；
- zero init place 的地址部分；
- branch、switch、call 参数、return；
- call destination 的地址部分。

注意：`Assign { place: VReg(v), ... }` 的 destination 本身不是 use。`FrameObject` 和 `Global` 也不是虚拟寄存器 use。

### 11.3 可删除右值白名单

`removable_rvalue` 只允许删除：

- `Use`；
- `Unary`；
- `Binary`；
- `Cast`；
- `AddressOf`。

它不允许删除：

- `Load`。

这个边界非常关键。即使 load 的结果没人用，当前 LIR cleanup 也保留显式 `Load`，因为它不在这一层证明 load 一定无副作用或不会触发目标相关异常。`Copy(Deref(...))` 作为 `Use` 内部的内存读取则不被这个白名单单独拦截；因此 LIR 中需要删除的显式内存读取应以 `Load` 形式出现，或者在更早层和更强 analysis 下处理。

源码锚点：`src/lir/passes/dead_code_elim.rs:137`。

### 11.4 数学模型

把每个虚拟寄存器定义看成图节点，use 看成从定义到使用点的边：

```text
def(v) -> use_site
```

如果 `out_degree(def(v)) == 0`，并且右值属于源码 `removable_rvalue` 白名单，则删除该定义不改变程序可观测行为。这里的“可删除”不是对任意右值做抽象副作用推断：正确性依赖 lowering 把有语义必要的内存读表示成显式 `Load`，而显式 `Load` 不在白名单内。

自复制：

```text
v = v
```

是恒等状态变换：

```text
state[v := state[v]] = state
```

所以无论 use count 如何都可以删除。

### 11.5 实现效果

这个 pass 清理前两个 pass 暴露出来的临时赋值，减少进入 Machine lowering 的虚拟寄存器数量和无用计算。

测试锚点：

- `tests/lir.rs:73` 间接证明复制传播后死 copy 被删；
- `tests/lir.rs:187` 的 `lir_cleanup_removes_self_vreg_copy` 检查自复制删除。

复杂度：每一轮全函数统计一次 use count，然后扫描所有 block 删除语句。最多删除有限条语句，因此固定点会终止。

## 12. 地址提升不是当前 LIR cleanup

旧说明中容易把 LIR cleanup 描述成“地址提升、块清理、load-use 调度、复制传播、死赋值删除”。当前源码并不是这样。

真实的 pass 列表只有：

```text
block_cleanup::cleanup_block
load_use_schedule::schedule_loads
dead_code_elim::remove_dead_vreg_assignments
```

`src/lir/passes/` 中没有地址提升模块，也没有控制流图删除模块。`tests/lir.rs:216` 之后大量测试名称虽然提到 row base、hoist、cache，但它们现在是负面测试：保证 cleanup 不把复杂数组地址改写成隐藏的 loop base 临时，也不跨循环、分支、调用或内存 store 进行地址缓存。

答辩时应这样解释：

- 地址计算的主要优化在 MIR、SSA 和 Machine 层完成；
- LIR 层只做低风险的局部清理；
- LIR cleanup 故意不借助不完整的 alias、loop 或 dominance 信息做跨块内存地址变换；
- 这些负面测试是为了防止过去过激的 LIR 地址优化回归。

## 13. 与 Machine lowering 的边界

LIR lowering 到 Machine 时，`lower_lir_function_to_machine` 会：

- 为每个 LIR 虚拟寄存器创建对应的 Machine 虚拟寄存器；
- 为每个 LIR frame object 创建 Machine frame object；
- 为每个 LIR block 创建 Machine block；
- lowering 参数、语句、terminator；
- 在部分布尔分支上尝试 fused compare branch。

LIR 交给后端的信息包括：

- 标量值的虚拟寄存器身份；
- 栈对象大小和对齐；
- 全局对象符号；
- 显式 load、store、zero init；
- 控制流边。

LIR 不决定：

- 物理寄存器；
- ABI 调用保存和参数寄存器；
- 栈帧最终布局；
- 指令选择的全部细节；
- 寄存器分配和 spill。

这些都属于 Machine 和寄存器分配章节。

源码锚点：`src/codegen/riscv/machine/lower.rs:125`。

## 14. 答辩问答要点

如果评委问“LIR 上做了哪些图操作”，直接回答：

1. SSA block 到 LIR block 是一一映射，保留控制流图节点；
2. φ lowering 会在 CFG 边上插入并行复制；
3. 对 call 边和关键边会拆出 split block，把边上的复制放进专用块；
4. LIR cleanup 不重写 CFG，只在块内重写 operand 或移动 load；
5. 死赋值删除使用全函数 use-count 图，但不计算活跃性或支配关系。

如果评委问“为什么 φ 需要临时寄存器”，回答：

```text
φ 的 incoming 在边上是并行赋值。
当复制图有环时，任意直接顺序化都会覆盖某个仍需读取的旧值。
所以先把一个源保存到新临时虚拟寄存器，再打破环。
```

如果评委问“为什么不在 LIR 做地址提升”，回答：

```text
当前 LIR cleanup 没有 alias、dominance、loop 和 liveness analysis。
跨块或跨内存操作移动地址计算需要这些证明，否则会把循环变下标、调用副作用或内存加载下标处理错。
所以源码和测试都把 LIR 地址提升作为禁止行为。
```

如果评委问“LIR verifier 证明了什么”，回答：

```text
它证明编号引用和跳转目标有效，包括 vreg、frame object、global symbol、callee symbol 和 block target。
它不证明定义支配使用、alias 安全、类型完整一致或内存移动合法性。
```

如果评委问“LIR cleanup 为什么能提升效率”，回答：

```text
复制传播和死赋值删除减少无用虚拟寄存器和 copy；
load-use 调度把独立 load 提前，增加隐藏内存延迟的机会；
这些改写进入 Machine lowering 后会减少后端要处理的临时值，或改善局部指令顺序。
```

## 15. 验证命令

本章涉及的最小验证命令：

```sh
cargo test --test lir
```

如果改动了 SSA 到 LIR 边界，还应加：

```sh
cargo test --test ssa
target/debug/compiler Test_Cases/functional/00_main.sy --emit-lir -O1 --verify-lir -o /tmp/00_main.lir
target/debug/compiler Test_Cases/functional/00_main.sy -S -O1 --verify-each -o /tmp/00_main.s
```

这些命令分别覆盖：

- LIR 数据结构、验证器、cleanup 和 φ lowering；
- SSA cleanup 与循环闭合 SSA 退出；
- CLI 的 LIR dump 路径；
- 完整后端路径。
