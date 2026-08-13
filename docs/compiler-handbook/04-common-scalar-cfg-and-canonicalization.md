# 通用标量、控制流与规范化优化

本章解释 MIR 层最常见、最通用的一组优化和规范化 pass。它们不依赖某个比赛样例名，也不识别特定业务函数；它们主要利用控制流图、局部定义状态、范围事实、循环规范形和简单代数恒等式，把 MIR 改成后续分析更容易证明、后端更容易生成短代码的形状。

本章只讨论当前源码中真实存在并被生产路径调用的 pass。核心入口是 `src/mir/passes/pipeline.rs`、`src/mir/passes/loop_group.rs` 和各 pass 自身文件。非优化路径进入标量静态单赋值前还会运行 `src/mir/passes/lib.rs` 中的 `run_required_pre_ssa_lowering`。

## 1. 生产位置总览

### 1.1 顶层 `-O1` 的 39 个位置

`o1_pipeline()` 在 `src/mir/passes/pipeline.rs` 中装配顶层 pass。当前共有 39 个顶层位置：

| 位置 | pass 名称 | 阶段 |
| --- | --- | --- |
| 1 | `simplify-cfg` | 规范化前奏 |
| 2 | `defer-zero-initialization` | 规范化前奏 |
| 3 | `large-zero-init-lowering` | 规范化前奏 |
| 4 | `constant-folding` | 规范化前奏 |
| 5 | `loop-simplify` | 规范化前奏 |
| 6 | `loop-overwrite-elimination` | 规范化前奏 |
| 7 | `pure-call-cse` | 过程间清理 |
| 8 | `bounded-power-ladder-reduction` | 过程间清理 |
| 9 | `small-function-inlining` | 过程间清理 |
| 10 | `tail-recursion-elimination` | 过程间清理 |
| 11 | `structural-recursion-elimination` | 过程间清理 |
| 12 | `self-recursive-inlining` | 过程间清理 |
| 13 | `small-function-inlining` | 过程间清理 |
| 14 | `pure-call-cse` | 过程间清理 |
| 15 | `function-dead-code-elimination` | 过程间清理 |
| 16 | `global-initializer-store-elimination` | 全局初始化写清理 |
| 17 | `scalar-cleanup` | 嵌套标量清理 |
| 18 | `loop-repeat-overwrite-elimination` | 重复区域覆盖写清理 |
| 19 | `load-store-forwarding` | 内存清理 |
| 20 | `store-address-reuse` | 内存清理 |
| 21 | `dead-store-elimination` | 内存清理 |
| 22 | `loop-optimizer` | 嵌套循环优化 |
| 23 | `loop-bitwise-digit-reduction` | 特殊闭式循环 |
| 24 | `simplify-cfg` | 循环后清理 |
| 25 | `small-function-inlining` | 循环后过程间清理 |
| 26 | `loop-simplify` | 递归 guard 内联前规范化 |
| 27 | `recursive-guard-partial-inlining` | 递归 guard 内联 |
| 28 | `loop-domain-partition` | 后期循环域划分 |
| 29 | `simplify-cfg` | 后期清理 |
| 30 | `small-function-inlining` | 后期清理 |
| 31 | `function-dead-code-elimination` | 后期清理 |
| 32 | `scalar-cleanup` | 后期标量清理 |
| 33 | `region-scalar-promotion` | 区域标量提升 |
| 34 | `load-store-forwarding` | 后期内存清理 |
| 35 | `dominated-load-cse` | 后期内存公共加载消除 |
| 36 | `scalar-cleanup` | 最终标量清理 |
| 37 | `loop-simplify` | 静态单赋值边界前规范化 |
| 38 | `loop-domain-partition` | 最终循环阶段划分 |
| 39 | `loop-simplify` | 静态单赋值边界 |

源码锚点：`src/mir/passes/pipeline.rs`。测试锚点：`tests/mir.rs` 中 `stable_pipeline_uses_loop_group`、`o1_pipeline_does_not_repeat_structurally_redundant_cfg_cleanup`、`o1_pipeline_keeps_loop_optimizer_between_memory_and_late_cleanup`、`o1_pipeline_revisits_load_store_after_late_scalar_cleanup`，以及 `tests/mir_passes.rs` 中 `o1_establishes_loop_form_before_early_overwrite_elimination`、`o1_revisits_small_function_inlining_after_loop_simplification`。

### 1.2 `scalar-cleanup` 的真实顺序

`scalar-cleanup` 不是单个算法，而是 `src/mir/passes/loop_group.rs` 中的嵌套 pipeline。它最多执行 8 轮固定点，每轮顺序固定：

1. `simplify-cfg`
2. `constant-folding`
3. `scalar-canonicalization`
4. `copy-propagation`
5. `dead-temp-elimination`

如果某一轮这五个 pass 都没有变化，循环提前停止。8 轮上限由 `MAX_SCALAR_CLEANUP_ROUNDS` 定义，`tests/mir.rs` 直接断言它等于 8。

固定点结束后才运行一次 `local-cse`。如果 `local-cse` 改写了表达式，再补跑一次 `copy-propagation` 和 `dead-temp-elimination`。`local-cse` 被放在固定点外的原因写在源码注释中：公共子表达式消除可能引入“复用某个临时值”的复制，而复制传播会立刻把它消掉；若把二者都纳入收敛判断，某些瞬态改写会让固定点判断变得不稳定。

### 1.3 非优化路径的必需 lowering

`large-zero-init-lowering` 不只是 `-O1` 优化。`src/mir/passes/lib.rs` 的 `run_required_pre_ssa_lowering` 在非优化路径进入标量静态单赋值前也会运行：

1. `large-zero-init-lowering`
2. `loop-simplify`

原因是大型 `ZeroInit` 语句不能原样交给后续静态单赋值、LIR 和后端长期保留。它必须先降低成显式循环；然后 `loop-simplify` 恢复静态单赋值构造需要的循环边界。

## 2. 共同模型

### 2.1 控制流图

一个 MIR 函数的控制流图写成：

\[
G=(B,E,s)
\]

其中 \(B\) 是基本块集合，\(E\) 是终结符产生的边，\(s\) 是入口块。`simplify-cfg` 和 `loop-simplify` 真正改写这个图；其他标量 pass 多数只扫描块内语句，不构造全局图。

控制流改写必须维护：

- 每个块有合法终结符；
- 所有边指向存在的块；
- 入口可达块集合重新编号后仍保持语义；
- 如果循环边界变化，支配树、循环信息、标量演化和 MemorySSA 都要失效。

### 2.2 局部定义状态

`constant-folding`、`scalar-canonicalization`、`copy-propagation` 和 `local-cse` 都主要使用块内从前到后的状态：

\[
State_i : LocalId \to Fact
\]

处理第 \(i\) 条语句时，状态只代表当前块内、在这条语句之前一定成立的事实。遇到可能写内存、调用或非局部 place 写入时，相关状态会被清空或保守删除。它不是跨函数、跨复杂控制流的全局证明。

### 2.3 等价标准

这些 pass 的共同正确性要求是：对所有满足 SysY 语义的初始状态，优化前后返回值、外部输出、可观察内存效果相同。局部标量重写通常证明表达式函数相等；控制流简化通常证明可达路径集合和每条路径的效果相同；覆盖写消除证明被删除迭代的中间结果对出口不可观察。

### 2.4 ChangeSet 和分析失效

所有 MIR pass 通过 `ChangeSet` 描述自己改变了什么，定义在 `src/mir/passes/framework.rs`：

| ChangeSet | 含义 |
| --- | --- |
| `cfg` | 块、边、终结符目标或可达性变化 |
| `scalar_values` | 标量表达式或定义变化 |
| `address_values` | 地址表达式或指针来源变化 |
| `memory_effects` | load、store、call 内存效果变化 |
| `locals` | local 声明或对象形状变化 |
| `function_list` | 函数集合变化 |

`src/mir/pass_manager.rs` 将 `ChangeSet` 映射成缓存失效：CFG 或函数列表变化使全部 MIR 分析失效；仅值或内存效果变化可以保留 CFG、支配树、循环信息和循环嵌套；地址值或 locals 变化会使别名事实失效。

## 3. `simplify-cfg`

### 3.1 位置和入口

生产入口：`src/mir/passes/cfg.rs` 的 `SimplifyCfg`。它在顶层 `-O1` 第 1、24、29 位运行，也在每个 `scalar-cleanup` 轮次开头运行，并被许多循环优化后的清理阶段间接调用。

### 3.2 输入图

输入是每个函数的 MIR 控制流图，但实现没有显式调用缓存的 `Cfg` 分析。它直接扫描 `function.blocks` 和终结符后继，临时计算可达性和前驱计数。

数学对象是：

\[
G=(B,E,s)
\]

其中边来自 `Goto`、`SwitchBool`、`SwitchInt`、`Call` 的 normal target。

### 3.3 识别和拒绝条件

它在一个局部固定点内反复做四类识别：

- 常量条件分支：`SwitchBool` 的判别值是常量，或真假目标相同。
- 常量整数分支：`SwitchInt` 的判别值是 `i32` 常量，或 cases 为空。
- 空 `goto` 链：目标块没有语句，且终结符是非自环 `Goto`。
- 线性块：当前块是 `Goto target`，target 不是自己、不是入口、没有被合并过，且 target 的前驱计数为 1。
- 不可达块：从当前入口出发无法访问的块。

拒绝条件同样直接：未知条件不折叠；带语句的目标块不做空链穿透；多前驱目标不合并；入口块不被并入前驱；自环保留。

### 3.4 数学与语义

分支折叠证明的是：

\[
if\ c\ then\ A\ else\ B =
\begin{cases}
A & c=true\\
B & c=false
\end{cases}
\]

当 \(c\) 是编译期常量时，未选中边永远不可达。

空块穿透证明的是：

\[
b \to e,\quad e:\ goto\ t
\]

且 \(e\) 没有语句，因此经过 \(e\) 没有状态变化，可以把边改为 \(b\to t\)。

线性块合并证明的是：

\[
b:\ S_b;\ goto\ c,\quad pred(c)=\{b\},\quad c:\ S_c;\ term_c
\]

可改成：

\[
b:\ S_b;S_c;\ term_c
\]

因为所有到达 \(c\) 的路径都先到达 \(b\)，且两块之间没有可观察操作丢失。

不可达块删除证明的是：从入口不可达的块不会出现在任何真实执行路径中。

### 3.5 图改写

实现顺序在 `simplify_function`：

1. `fold_simple_branches` 改写终结符。
2. `thread_empty_goto_targets` 用缓存解析空 `goto` 链，并重写入口和所有终结符目标。
3. `merge_linear_blocks` 把目标块语句拼到当前块尾部，并用目标块终结符替换当前终结符。
4. `remove_unreachable_blocks` 从入口做 worklist 搜索，构造新 `Arena`，建立 old-to-new 映射并重写所有边。

这是真正的控制流图改写。它会改变块编号，所以后续任何保存旧 `BasicBlockId` 的分析都必须失效。

### 3.6 ChangeSet、效果和成本

有任意函数改变时返回 `ChangeSet::cfg()`。这会使所有 MIR 分析缓存失效。

成本近似是若干次线性扫描，每次扫描块、语句后继和可达边。收益包括：

- 删除永远不会执行的分支和块；
- 减少后续支配、循环、范围、MemorySSA 分析规模；
- 让常量折叠和复制传播产生的常量分支继续塌缩；
- 为小函数内联、循环规范化和静态单赋值构造提供更简单的图。

源码锚点：`src/mir/passes/cfg.rs`。测试锚点：`tests/mir.rs` 的 pipeline 顺序测试，`tests/mir_passes.rs` 的 loop-simplify 和 scalar cleanup 相关测试大量通过显式运行 `SimplifyCfg` 建立前置形状。

## 4. `loop-simplify`

### 4.1 位置和入口

生产入口：`src/mir/passes/loop_simplify.rs` 的 `LoopSimplify`。它在顶层 `-O1` 第 5、26、37、39 位运行，也在 `loop-optimizer` 内部和非优化路径的 pre-SSA lowering 中运行。

它的核心职责不是直接减少指令，而是把自然循环改成后续循环 pass 和静态单赋值构造能稳定理解的形状。

### 4.2 输入图和分析

每次内部迭代重新构造：

- 控制流图 `Cfg`；
- 支配树 `DominatorTree`；
- 自然循环 `LoopInfo`；
- 带边槽的 incoming edge index。

循环按 `(blocks.len(), header.raw())` 排序，先处理小循环，再处理大循环。

### 4.3 识别和拒绝条件

它尝试保证三类边界：

- 唯一 preheader：循环头的所有外部进入边应来自一个空 `goto` 块。如果循环头就是函数入口，也插入新的 preheader 并把函数入口改到新块。
- 唯一 latch：多个不同回边块进入同一 header 时，插入一个空 latch 块，让回边先到 latch，再由 latch `goto header`。
- dedicated exits：循环内部跳到某个外部目标时，如果该目标还有循环外前驱，就插入专用出口桥接块。

它还识别一类路径归纳变量提交：

- 循环已经有唯一 latch；
- latch 为空且 `goto header`；
- latch 至少有两个来自循环内部的前驱；
- 每个前驱最后一条语句都是对同一个归纳变量做相同步长更新；
- 每个前驱终结符都是 `goto latch`。

拒绝条件包括：无法形成自然循环、边槽不再匹配、preheader 已经是唯一 goto 边、唯一非 goto latch 不需要再包一层空块、路径更新不是同一局部变量或步长不同。

### 4.4 数学与语义

preheader 插入保持路径函数不变：

\[
p \to h
\quad\Rightarrow\quad
p \to pre;\ pre \to h
\]

其中 `pre` 没有语句，只改变图结构。

唯一 latch 插入同理：

\[
l_i \to h
\quad\Rightarrow\quad
l_i \to latch;\ latch \to h
\]

dedicated exit 插入：

\[
x \in Loop,\ x \to e
\quad\Rightarrow\quad
x \to exit;\ exit \to e
\]

这样外部进入 `e` 的路径不再和循环退出边混在同一个前驱集合里。静态单赋值的 phi 和循环出口 phi 因此可以按“这条边来自循环内部还是循环外部”明确建模。

路径归纳提交合并证明的是：若每条路径最后都执行同一更新

\[
i' = i + c
\]

并且这些路径都立即进入同一个空 latch，那么把每条路径末尾的更新删掉，在 latch 中执行一次同样的更新，路径效果相同。

### 4.5 图改写

`ensure_unique_preheader`、`ensure_unique_latch`、`ensure_dedicated_exits` 都通过 `EdgeRef` 的边槽调用 `replace_edge_slot`，只改指定终结符字段，避免误改同目标的其他边。

`merge_path_induction` 删除每个路径前驱最后一条归纳变量提交，并在 latch 块插入一条 `assign_i32_add_const(induction, induction, step)`。

### 4.6 ChangeSet、效果和成本

`LoopSimplify` 返回函数级 `PassOutcome::Functions`。插入边界块返回 `ChangeSet::cfg()`；仅合并路径归纳提交返回 `ChangeSet::scalar_values()`；二者同时发生则取并集。

成本是反复构造 CFG、支配树和自然循环，直到没有边界变化。收益是：

- 让循环 pass 只面对唯一入口、唯一 latch 和专用出口；
- 让标量演化能识别归纳变量；
- 让静态单赋值构造能在循环出口准确放置 phi；
- 避免每个循环消费者重复处理复杂边界。

源码锚点：`src/mir/passes/loop_simplify.rs`。测试锚点：`tests/mir_passes.rs` 中 `o1_establishes_loop_form_before_early_overwrite_elimination`、`single_non_goto_latches`、`dedicated_exits_inserted`、`path_inductions_merged` 相关断言；`tests/ssa.rs` 中 “SSA construction requires loop-simplify boundaries” 锁定 SSA 对该形状的依赖。

## 5. `constant-folding`

### 5.1 位置和入口

生产入口：`src/mir/passes/const_fold.rs` 的 `ConstFold`。顶层 `-O1` 第 4 位运行，并在每轮 `scalar-cleanup` 中位于 `simplify-cfg` 之后、`scalar-canonicalization` 之前。

### 5.2 输入状态

它不构造 CFG，也不请求 pass manager 的分析。它逐块线性扫描，维护：

\[
Consts: LocalId \to Option(ConstValue)
\]

只记录当前块内临时变量的已知常量。

### 5.3 识别和拒绝条件

识别：

- `Use`、一元运算、二元运算、cast 的操作数都已是常量；
- 索引 place 的 index 是已知常量；
- `SwitchBool` 或 `SwitchInt` 的判别值能被改成常量；
- 临时 local 被赋值为常量。

拒绝或清空：

- 只跟踪 `LocalKind::Temp`，不把用户 local 当作可替换常量。
- `AddressOf` 和 `Load` 不折叠成常量。
- `Store`、`ZeroInit`、`Call` 会清空常量表，因为它们可能改变内存或通过地址影响值。
- 写入 `Deref` 或 `Index` place 会清空常量表。

### 5.4 数学与语义

常量折叠证明的是表达式求值函数相等：

\[
eval(op(c_1,c_2)) = c_3
\]

其中 `fold_binary_const` 和 `fold_unary_const` 定义了当前 MIR 的整数、浮点和布尔常量规则。cast 使用 `ConstValue::cast_to`，所以文档不应单独猜测转换语义。

块内传播证明的是：如果从定义到使用之间没有可能改变该临时值的语句，那么使用该临时值等价于直接使用常量。

### 5.5 语句改写

改写方式：

- 将 operand 中的 `Copy(local)` 替换为 `Const(value)`。
- 将可折叠 rvalue 改成 `Rvalue::Use(Operand::Const(value))`。
- 将 terminator 的判别 operand 改成常量，让后续 `simplify-cfg` 折叠分支。

### 5.6 ChangeSet、效果和成本

当前实现有变化时返回 `ChangeSet::memory()`。这比“只改标量值”更保守，会使范围、标量演化和 MemorySSA 重新构建，同时保留 CFG 和别名事实。

成本是每个块一次线性扫描。收益是：

- 删除运行时算术；
- 暴露常量分支；
- 给标量规范化和死临时值删除创造机会。

源码锚点：`src/mir/passes/const_fold.rs`，常量求值在 `src/mir/core/expr.rs`。测试锚点：`tests/mir_passes.rs` 中多个 scalar cleanup 和 scalar canonicalization 测试依赖 `constant-folding` 先把常量形式暴露出来。

## 6. `scalar-canonicalization`

### 6.1 位置和入口

生产入口：`src/mir/passes/scalar_canonicalization.rs`。它只在 `scalar-cleanup` 轮次中运行，可通过 `STARLIGHT_DISABLE_SCALAR_CANONICALIZATION` 禁用。

实现由五个规则文件组成：

- `arithmetic.rs`
- `bitwise.rs`
- `boolean.rs`
- `divisibility.rs`
- `linear.rs`
- 调度引擎在 `engine.rs`

### 6.2 输入状态和分析

它通过 `FunctionPassDriver` 请求 `RangeFacts`，并在块内维护 `AvailableScalarDefs`：

\[
Defs: LocalId \to Rvalue
\]

`Defs` 只记录当前块内仍可用的 local 定义。遇到非 local 赋值、store、zero init 等语句时清空；某个 local 被重新定义时，删除该 local 自身和所有使用它的已缓存定义。

每个 rvalue 最多应用 8 次规则，常量 `MAX_RVALUE_REWRITE_STEPS` 在 `engine.rs`。规则按 arithmetic、bitwise、boolean、divisibility、linear 的顺序尝试；第一个命中的规则生效，然后重新从头尝试。

### 6.3 数学模型

标量规范化的数学对象主要是 32 位整数环和布尔归一化。

普通 `i32` 加、减、乘等恒等式按 MIR 当前的 wrapping 行为理解。例如：

\[
x + 0 = x
\]

\[
x - 0 = x
\]

\[
x \times 1 = x
\]

\[
x \times 0 = 0
\]

其中溢出行为不能被忽略。源码中线性表达式合并使用 `wrapping_add`、`wrapping_sub` 和 `wrapping_neg`，说明模型是模 \(2^{32}\) 的有符号位模式运算，而不是无限精度整数。

除法和取模不能随意按位替换，因为 SysY 的有符号除法是向零截断。只有满足额外条件时才改写：

- \(x\ge 0\) 且 \(d=2^k\)：`x / d` 等价于逻辑上非负的右移，`x % d` 等价于 `x & (d-1)`。
- 即使 \(x\) 可能为负，只要范围事实证明 \(x\) 低 \(k\) 位全为 0，`x / 2^k` 与算术右移结果相同。

布尔归一化使用约定：布尔值是 `0` 或 `1`。若一个 operand 已被证明是布尔，`x != 0` 可以改为 `x`。

### 6.4 规则族

#### 算术规则

源码：`src/mir/passes/scalar_canonicalization/arithmetic.rs`。

识别：

- 一元正号；
- from 和 to 相同的 cast；
- 常量取负；
- 加零、减零、乘一、乘零；
- 正二次幂乘法转左移；
- 除以一、模一。

拒绝：

- 非 `i32` 算术；
- 非正二次幂乘数；
- 除数不是常量一；
- 会改变有符号除法语义的除法改写。

改写例：

\[
x \times 8 \to x \ll 3
\]

但只在常量 8 是正二次幂时发生。

#### 按位规则

源码：`src/mir/passes/scalar_canonicalization/bitwise.rs`。

识别：

- `x & 0 -> 0`
- `x & x -> x`
- `x | 0 -> x`
- `x | x -> x`
- `x ^ 0 -> x`
- `x ^ x -> 0`
- `x << 0 -> x`
- `x >> 0 -> x`
- `x & -1 -> x`
- 连续常量左移合并；
- 连续常量掩码合并；
- `(x | y) & ~(x & y) -> x ^ y` 的局部定义形状。

拒绝：

- 不是 `i32`；
- 依赖的前序定义不在当前块可用定义表中；
- 连续左移总位数不在 `0..32`；
- 参与按位布尔化的 operand 对不相同。

#### 布尔规则

源码：`src/mir/passes/scalar_canonicalization/boolean.rs`。

识别：

- 常量逻辑非；
- `x == x -> 1`；
- `x != x -> 0`；
- 范围事实证明比较结果恒为 `0` 或 `1`；
- 逻辑与、逻辑或和常量组合；
- 布尔值与 1、或 1；
- 已是布尔的 `x != 0 -> x`。

布尔性判断递归深度最多 8，避免在局部定义链上无限展开。

#### 整除性规则

源码：`src/mir/passes/scalar_canonicalization/divisibility.rs`。

识别：

- `x % 2^k`，且 `RangeFacts` 证明 `x >= 0`；
- `x / 2^k`，且 `RangeFacts` 证明 `x >= 0`；
- `x / 2^k`，且 `RangeFacts` 证明 `x` 低 \(k\) 位为 0。

拒绝：

- 除数不是正二次幂；
- 没有范围事实；
- 非负性或低位零事实不足；
- 控制流汇合后范围事实已经丢失；
- 同块内重定义使范围事实变旧。

`tests/mir_passes.rs` 中 `scalar_canonicalization_requires_enough_divisibility_bits`、`scalar_canonicalization_keeps_division_on_nonexact_remainder_edge`、`scalar_canonicalization_drops_divisibility_at_cfg_join`、`scalar_canonicalization_kills_divisibility_after_redefinition` 锁定这些拒绝边界。

#### 线性常量规则

源码：`src/mir/passes/scalar_canonicalization/linear.rs`。

它把当前块内可展开的加减表达式建模为：

\[
a_0 + \sum_i a_i x_i
\]

如果所有变量项抵消，只剩常数，就改写成常量。系数和常数都用 wrapping 运算。访问局部定义时用 `visiting` 集合避免循环展开。

### 6.5 语句改写

该 pass 只改 `Statement::Assign` 的右值。它不新增块，不删除语句，不移动内存操作。规则命中后用新 `Rvalue` 替换旧 `Rvalue`，再更新块内可用定义和范围状态。

### 6.6 ChangeSet、效果和成本

有变化时返回函数级 `ChangeSet::scalar_values()`。CFG、locals、内存效果不变，因此 pass manager 可以保留 CFG、支配树、循环信息和循环嵌套。

成本是每个赋值最多 8 次规则匹配，加上 `RangeFacts` 的构建成本。收益包括：

- 减少算术、比较和除法；
- 把乘二次幂改成移位；
- 把可证明的比较改成常量，交给 `simplify-cfg` 删除分支；
- 产生更多复制和死临时值，交给后续 pass 清理。

测试锚点：`tests/mir_passes.rs` 中 `scalar_canonicalization_rewrites_identity_rules`、`scalar_canonicalization_rewrites_const_side_condition_rules`、`scalar_canonicalization_uses_range_for_divisibility_rules`、exact divisibility 相关拒绝测试和 `range_proven_comparison` 计数测试。

## 7. `copy-propagation`

### 7.1 位置和入口

生产入口：`src/mir/passes/copy_prop.rs` 的 `CopyProp`。它在每轮 `scalar-cleanup` 中位于 `scalar-canonicalization` 之后、`dead-temp-elimination` 之前；`local-cse` 之后如果发生变化，也会再运行一次。

### 7.2 输入状态

它不请求全局分析，但调用 `explicitly_addressed_locals(function)` 计算地址被显式取走的 local 集合。块内维护：

\[
Copies: LocalId \to Operand
\]

表示当前块中 local 可以替换成哪个简单 operand。

### 7.3 识别和拒绝条件

识别：

- `local = const`
- `local = copy other_local`
- `&*pointer` 身份式

拒绝：

- 被赋值 local 的地址被取走；
- 右值不是 `Use`；
- 右值是 `Move`；
- 右值复制的是自己；
- 右值复制的 local 地址被取走；
- 内存写后只保留不受地址暴露影响的 copy。

替换链最多追踪 16 层，防止异常 copy 环导致无限循环。

### 7.4 数学与语义

若在同一基本块中有：

\[
x = y
\]

并且从该定义到使用之间没有重定义 \(x\)、没有重定义 \(y\)、没有通过地址写入可能改变二者，那么：

\[
use(x) = use(y)
\]

所以所有后续 `x` 使用可替换为 `y`。

`&*p -> p` 的证明是：取指针指向对象再取地址，不访问内存，只恢复原指针值。源码注释明确该规则用于暴露循环游标，让后端少生成动态 `mv`。

### 7.5 语句改写

它重写：

- rvalue 的 operand；
- `Place::Index` 的 index；
- `Place::Deref(pointer)` 中的 pointer local；
- terminator 的参数和判别 operand。

遇到 `Call` 时重写参数和 destination 内部 operand 后清空 copy 表。遇到 store 或 zero init，保留可证明不受内存写影响的映射。

### 7.6 ChangeSet、效果和成本

有变化时返回 `ChangeSet::address_values()`。虽然很多替换只是标量 copy，但该 pass 也会改写地址表达式和 deref pointer，因此必须让别名事实失效。

成本是块内线性扫描和最多 16 层 copy 链追踪。收益是减少 `copy` 临时值、暴露常量和相同地址表达式，并让 `dead-temp-elimination` 删除被绕过的赋值。

源码锚点：`src/mir/passes/copy_prop.rs`。测试锚点：`tests/mir_passes.rs` 中 `copy-propagation` 的 `candidates`、`applied`、`folded_address_of_deref` 计数断言。

## 8. `dead-temp-elimination`

### 8.1 位置和入口

生产入口：`src/mir/passes/dead_temp.rs` 的 `DeadTempElim`。它在每轮 `scalar-cleanup` 末尾运行，也在 `local-cse` 后的补清理中运行。

### 8.2 输入状态

它不构造图，不请求分析。每轮先统计整个函数中每个 local 的使用次数：

\[
Uses(x)=\#\text{all value uses of }x
\]

然后删除使用次数为 0 的死临时赋值。因为删除一条赋值可能让它的输入也变成死值，所以 pass 内部自己循环到没有变化。

### 8.3 识别和拒绝条件

识别：

- 语句是 `Assign { place: Place::Local(local), rvalue }`；
- local 的 kind 是 `LocalKind::Temp`；
- 使用次数为 0；
- rvalue 无副作用。

拒绝：

- 用户 local、参数、对象 local 不删除；
- place 不是 local 不删除；
- `Rvalue::Load` 不删除，因为加载可能有内存观察和异常语义边界；
- 自赋值右值中对同一 local 的使用不计入 use，避免 `t = t + 1` 这种死循环式临时更新误保留，但仍需 rvalue side-effect-free。

### 8.4 数学与语义

若一个临时定义 \(t=e\) 的结果在后续任何可达语句和终结符中都不被读取，且 \(e\) 没有副作用，则删除该语句不会改变程序状态的可观察部分：

\[
\llbracket t=e; P \rrbracket = \llbracket P \rrbracket
\]

前提是 \(e\) 只计算值，不读内存产生必须保留的效果。

### 8.5 语句改写

它只从基本块语句列表中删除语句，不重写 CFG，不改 terminator，不改 locals 列表。

### 8.6 ChangeSet、效果和成本

有删除时返回 `ChangeSet::scalar_values()`。成本是若干轮“全函数计数 + 过滤语句”，直到没有死临时值。收益是直接减少 MIR 指令，也降低后续静态单赋值、LIR、寄存器分配的值数量。

源码锚点：`src/mir/passes/dead_temp.rs`。测试锚点：`tests/mir_passes.rs` 中 `dead-temp-elimination` 的 `removed_assignments` 计数断言，以及大量循环优化测试在重写后显式运行它清理新死值。

## 9. `local-cse`

### 9.1 位置和入口

生产入口：`src/mir/passes/cse_local.rs` 的 `CseLocal`。它只在 `scalar-cleanup` 的 8 轮固定点结束后运行一次。

### 9.2 输入状态

它不请求 pass manager 分析，但会临时计算：

- `explicitly_addressed_locals`；
- 前驱计数；
- 块内和单前驱顺序传播的表达式缓存。

缓存模型：

\[
Exprs: RvalueKey \to (local, uses, memory\_deps)
\]

如果一个后继只有一个前驱，且后继块编号大于当前块编号，表达式缓存可以沿该边向前传递。这是保守的前向传播，不是全局数据流固定点。

### 9.3 识别和拒绝条件

可缓存右值：

- 一元表达式；
- 二元表达式，交换律运算会排序左右 operand；
- cast；
- 常量 use；
- local copy；
- address-of。

拒绝：

- `Load` 不作为可替换表达式；
- 复杂 `Use` 不缓存；
- 定义不是 temp 或右值使用自身时不缓存；
- call 终结符清空缓存；
- unknown memory write 会删除依赖地址暴露 local 或内存依赖的缓存；
- 精确 global write 只杀掉对应 global 依赖。

### 9.4 数学与语义

公共子表达式消除证明的是：

\[
e_1 = e_2
\]

并且从第一次计算到第二次计算之间，\(e\) 使用的所有 local 和内存依赖没有改变。因此第二次计算可以替换为第一次结果的 copy。

对交换律运算，key 使用规范顺序：

\[
x+y = y+x
\]

但只对 `Eq`、`Ne`、`Add`、`Mul`、`BitAnd`、`BitOr`、`BitXor` 这些源码列出的运算做规范化。

### 9.5 语句改写

当发现同 key 表达式已缓存时：

```text
t2 = e
```

改写成：

```text
t2 = copy t1
```

其中 `t1` 是第一次计算该表达式的 temp。后续 `copy-propagation` 和 `dead-temp-elimination` 会继续消掉无用 copy。

### 9.6 ChangeSet、效果和成本

有变化时返回 `ChangeSet::address_values()`，因为表达式 key 和替换可能包含地址表达式。成本是按块顺序一次扫描，加上表达式 `BTreeMap` 查询和部分单前驱缓存复制。收益是减少重复算术、cast 和地址计算。

源码锚点：`src/mir/passes/cse_local.rs`。测试锚点：`tests/mir_repeat_overwrite.rs` 的准备流程显式运行 `local-cse`，`tests/mir.rs` 中 scalar cleanup 统计锁定它位于固定点之后。

## 10. `defer-zero-initialization`

### 10.1 位置和入口

生产入口：`src/mir/passes/memory/defer_zero_initialization.rs` 的 `DeferZeroInit`。它只在顶层 `-O1` 第 2 位运行，紧跟初始 `simplify-cfg`，早于 `large-zero-init-lowering`。

### 10.2 输入图和状态

它只检查函数入口块和沿 guard 链可达的少量块，不构造完整 CFG。目标是把入口块开头连续的 `ZeroInit` 前缀推迟到真正进入主体的第一个块。

### 10.3 识别和拒绝条件

识别：

- 入口块存在非空 `ZeroInit` 前缀；
- 前缀不是整个入口块；
- 每个 zero init 都是不同的 local；
- 后续 guard 语句都是 local assign，且不读写这些 zero local；
- 分支判别不使用 zero local；
- 条件分支一边是空 return 块，另一边继续进入主体。

拒绝：

- zero init 目标不是 local；
- 前缀内有重复 local；
- guard 语句写 zero local、读 zero local、store 或 zero init；
- 分支不是“一个空返回边、一个继续边”；
- 发现循环或无法确定唯一推迟目标；
- 推迟目标仍是入口块。

### 10.4 数学与语义

原始形状：

\[
zero(A); guard; if\ fail\ return; body
\]

若 guard 和失败返回路径不读取 \(A\)，则失败路径上的 zero init 不可观察，可以改成：

\[
guard; if\ fail\ return; zero(A); body
\]

成功路径上 zero init 仍然在第一次读取或写入 \(A\) 之前执行；失败路径少做了无用初始化。

### 10.5 图和语句改写

它从入口块 `drain` 掉 zero init 前缀，再插入到目标块语句开头。它不新增块，不重写边，只移动语句。

### 10.6 ChangeSet、效果和成本

有变化时返回 `ChangeSet::memory()`，因为 zero init 是内存效果。成本是沿入口 guard 链扫描。收益是在早退函数中避免大型对象初始化，也让后续 `large-zero-init-lowering` 不会在必然早退路径前生成清零循环。

源码锚点：`src/mir/passes/memory/defer_zero_initialization.rs`。测试锚点：`tests/mir.rs` 的 `o1_pipeline_does_not_repeat_structurally_redundant_cfg_cleanup` 锁定它紧跟初始 CFG 清理，避免多余 CFG pass；功能行为由 MIR 和后端全量测试覆盖。

## 11. `large-zero-init-lowering`

### 11.1 位置和入口

生产入口：`src/mir/passes/memory/large_zero_init_lowering.rs` 的 `LargeZeroInitLoop`。它在顶层 `-O1` 第 3 位运行，也在非优化路径 `run_required_pre_ssa_lowering` 中运行。

这不是单纯“为了更快”的优化，而是必要的表示降低：把超过阈值的大型 `ZeroInit` 语句变成显式 MIR 循环，使后续层不需要支持任意长度的单条清零伪操作。

### 11.2 输入状态

它扫描每个函数、每个块，寻找第一条大型 `ZeroInit`：

```text
Statement::ZeroInit { place, elements, element } where elements > 64
```

阈值 `64` 在源码常量 `LARGE_ZERO_INIT_THRESHOLD`。

### 11.3 识别和拒绝条件

识别：

- `elements > 64`；
- `elements` 能转换成 `i32`；
- 目标 place 和 element type 能用于构造地址和 store。

拒绝：

- 元素数不超过 64；
- 元素数不能放入 `i32`；
- 当前块或 split 后内部结构异常。

### 11.4 数学与语义

原语义是：

\[
\forall j\in[0,n),\ A[j]=0
\]

降低后的循环维护两个状态：

- `ptr` 指向当前元素；
- `remaining` 是还未写零的元素数。

循环不变式：

\[
0 \le remaining \le n
\]

\[
ptr = &A[n-remaining]
\]

\[
\forall j < n-remaining,\ A[j]=0
\]

每轮执行一次：

\[
*ptr = 0;\quad ptr = ptr + 1;\quad remaining = remaining - 1
\]

当 `remaining == 0` 时退出，所以全部 \(n\) 个元素被写成零。

### 11.5 图改写

它把包含大型 zero init 的块拆成四段：

1. 原块保留 zero init 前的语句，新增 `zero.ptr = addr_of place` 和 `zero.remaining = elements`，终结符改为 `goto header`。
2. 新 header 块计算 `zero.cond = zero.remaining != 0`，根据条件跳到 body 或 exit。
3. 新 body 块执行 store zero、ptr 前进、remaining 减一，然后 `goto header`。
4. 新 exit 块承接原 zero init 后面的 tail 语句和旧终结符。

它每次只降低一个 zero init，然后重新扫描，直到没有大型 zero init。

### 11.6 ChangeSet、效果和成本

有变化时返回：

\[
ChangeSet::cfg() \cup ChangeSet::locals()
\]

因为它新增基本块、边和临时 local。CFG 变化使所有 MIR 分析失效。

成本是增加一个运行时循环；但它把编译期和后端的巨型清零展开风险变成可分析的普通循环。小于等于 64 的 zero init 保留为单条语句，由后续层处理。

源码锚点：`src/mir/passes/memory/large_zero_init_lowering.rs`、`src/mir/passes/lib.rs`。测试锚点：`tests/mir.rs` 的 pipeline 顺序和非优化/优化全流程测试；大型数组初始化还由功能测试和后端汇编测试间接覆盖。

## 12. `loop-overwrite-elimination`

### 12.1 位置和入口

生产入口：`src/mir/passes/loop_overwrite.rs` 的 `LoopOverwriteElim`。它在顶层 `-O1` 第 6 位运行，必须紧跟 `loop-simplify`。可通过 `STARLIGHT_DISABLE_LOOP_OVERWRITE` 禁用。

这个 pass 是本章中最接近“特殊形状”的优化，但它出现在规范化前奏中，作用是尽早删除一类只保留最后结果的只读调用循环。

### 12.2 输入图和分析

它通过 `FunctionPassDriver` 请求 `AnalysisUsage::scev_loops()`，因此使用：

- 控制流图；
- 支配树；
- 自然循环；
- 标量演化和 counted loop 信息。

它还构造：

- `FunctionEffectAnalysis`，判断 callee 是否 readonly；
- `LocalAccessCounts`，判断归纳变量入口定义；
- `LoopExitFacts`，判断循环内定义在退出后是否可观察。

### 12.3 候选形状

候选必须满足：

- `LoopSimplifyForm::analyze` 成功；
- counted loop 是倒计数形式；
- 谓词和步长是以下形状之一：
  - `i != 0`，step 为 `-1`，且入口定义需要证明非负；
  - `i > 0`，step 为 `-1`；
  - `i >= 1`，step 为 `-1`；
- `guard_suffix_is_exact` 为 true；
- 自然循环正好有 header、body、latch 三个块；
- body 的唯一前驱是 header；
- latch 的唯一前驱是 body；
- body 终结符是 readonly call，destination 是普通 local；
- body 和 latch 的普通语句都只写普通 local，且无 store、zero init、非 local place 写；
- call normal target 是 latch；
- latch 终结符是 `goto header`；
- latch 中 counted induction 的最后一次更新位置可定位。

### 12.4 拒绝条件

它拒绝：

- 复杂循环形状、多块循环体、多 latch、不精确 guard；
- callee 不是 readonly；
- call destination 不是普通非 void local；
- body 或 latch 有内存写、对象写、指针写；
- 循环内部除归纳变量以外的定义在 body 入口仍活跃；
- 循环定义的地址暴露；
- 对 `i != 0; i -= 1` 形式无法证明入口非负。

入口非负的证明来自唯一入口定义：常量非负，或来自函数契约 `returns_nonnegative` 的调用结果。

### 12.5 数学模型

循环形状近似为：

\[
while(i > 0)\ {
    r = f(i);
    i = i - 1;
}
\]

并且只有最后一次 \(r=f(1)\) 的结果在循环外可观察，其他迭代的结果被下一轮覆盖；`f` 是 readonly，因此调用不会写内存或产生必须保留的外部效果。

如果入口 \(i_0 \ge 0\)，倒计数循环最后一次执行时 \(i=1\)。因此循环外可观察状态等价于：

\[
r = f(1);\quad i = 0
\]

再直接跳到 exit。

### 12.6 图和语句改写

`apply_candidate` 做三件事：

1. 在 body 中把归纳变量的使用替换成常量 `1`，所以保留的 readonly call 变成最后一次调用。
2. 在 latch 中也把归纳变量使用替换成 `1`。
3. 把 latch 中归纳变量更新语句改成 `induction = 0`，并把 latch 终结符从 `goto header` 改成 `goto exit`。

它不删除 body 和 latch 块本身，而是切断回边，使循环只执行保留下来的最后一次语义。

### 12.7 ChangeSet、效果和成本

有变化时返回 `ChangeSet::cfg()`。虽然它也改了标量值，但 CFG 变化已经使全部分析失效。

成本是遍历自然循环、查询 counted loop、局部扫描 body/latch 和出口活跃事实。收益是把多次 readonly call 和倒计数循环控制变成一次 call 加一次跳转。这个收益取决于原循环 trip count；源码不使用样例名或函数名作为收益条件。

源码锚点：`src/mir/passes/loop_overwrite.rs`。测试锚点：`tests/mir_passes.rs` 中 `loop_overwrite_elim_keeps_only_final_readonly_call_iteration` 证明成功改写；`loop_overwrite_elim_rejects_loop_carried_scalar_state` 和 address-exposed loop state 断言证明拒绝边界。

## 13. 答辩时的归类口径

本章 pass 可以这样归类：

| 类别 | pass | 解释重点 |
| --- | --- | --- |
| 控制流通用优化 | `simplify-cfg` | 图边折叠、空块穿透、线性块合并、不可达块删除 |
| 循环规范化 | `loop-simplify` | preheader、latch、dedicated exits、路径归纳提交合并 |
| 标量通用优化 | `constant-folding`、`scalar-canonicalization`、`copy-propagation`、`dead-temp-elimination`、`local-cse` | 块内状态、代数恒等式、范围事实、死值删除 |
| 内存表示规范化 | `defer-zero-initialization`、`large-zero-init-lowering` | zero init 移动和大型清零 lowering |
| 特殊但早期的循环优化 | `loop-overwrite-elimination` | 倒计数只读调用循环，只保留最后一次可观察结果 |

答辩时不要把所有 pass 都说成“用了控制流图”。准确说法是：

- `simplify-cfg` 直接改控制流图，但自己临时算可达性和前驱计数；
- `loop-simplify` 显式构造 CFG、支配树和自然循环，再按边槽改写图；
- `loop-overwrite-elimination` 使用 CFG、循环、标量演化、函数效果和出口活跃事实；
- `constant-folding`、`scalar-canonicalization`、`copy-propagation`、`dead-temp-elimination`、`local-cse` 主要是块内或轻量前向状态，只有 `scalar-canonicalization` 请求范围分析，`local-cse` 只做受限单前驱传播；
- `defer-zero-initialization` 沿入口 guard 链移动语句，不构造全局图；
- `large-zero-init-lowering` 新增块和边，属于 CFG 改写，同时新增 locals。

## 14. 快速源码索引

| pass | 入口文件 | 关键函数 |
| --- | --- | --- |
| `simplify-cfg` | `src/mir/passes/cfg.rs` | `simplify_function`、`fold_simple_branches`、`thread_empty_goto_targets`、`merge_linear_blocks`、`remove_unreachable_blocks` |
| `loop-simplify` | `src/mir/passes/loop_simplify.rs` | `simplify_function`、`ensure_unique_preheader`、`ensure_unique_latch`、`ensure_dedicated_exits`、`merge_path_induction` |
| `constant-folding` | `src/mir/passes/const_fold.rs` | `fold_block`、`fold_statement`、`fold_rvalue` |
| `scalar-canonicalization` | `src/mir/passes/scalar_canonicalization.rs` | `engine::run_function`、`rewrite_rvalue`、`enabled_rules` |
| 算术规则 | `src/mir/passes/scalar_canonicalization/arithmetic.rs` | `mul_pow2_to_shl`、`div_one`、`rem_one` |
| 按位规则 | `src/mir/passes/scalar_canonicalization/bitwise.rs` | `shl_const_chain`、`bitand_const_chain`、`xor_from_or_and_not` |
| 布尔规则 | `src/mir/passes/scalar_canonicalization/boolean.rs` | `range_proven_comparison`、`bool_ne_zero`、共享 `RangeState::proves_boolean` |
| 整除规则 | `src/mir/passes/scalar_canonicalization/divisibility.rs` | `nonnegative_rem_pow2_to_bitand`、`nonnegative_div_pow2_to_shr`、`exact_div_pow2_to_shr` |
| 线性规则 | `src/mir/passes/scalar_canonicalization/linear.rs` | `LinearExpr`、`linear_i32_const` |
| `copy-propagation` | `src/mir/passes/copy_prop.rs` | `propagate_block`、`rewrite_operand`、`canonicalize_address_of_deref` |
| `dead-temp-elimination` | `src/mir/passes/dead_temp.rs` | `count_uses`、`is_dead_temp_assignment` |
| `local-cse` | `src/mir/passes/cse_local.rs` | `eliminate_function`、`pure_rvalue_key`、`kill_unknown_memory_write` |
| `defer-zero-initialization` | `src/mir/passes/memory/defer_zero_initialization.rs` | `defer_function_zero_init`、`first_post_guard_block` |
| `large-zero-init-lowering` | `src/mir/passes/memory/large_zero_init_lowering.rs` | `lower_first_large_zero_init`、`split_zero_init_statement` |
| `loop-overwrite-elimination` | `src/mir/passes/loop_overwrite.rs` | `find_candidate`、`apply_candidate`、`induction_has_nonnegative_entry_def` |
