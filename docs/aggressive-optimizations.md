# StarLight 激进优化方案

> 涵盖 IR 优化（SSA/GVN/PRE/Polyhedral/E-graph）、循环优化、后端指令级优化（RVC/调度/Remat）、以及 RISC-V 体系结构特性利用的完整技术方案。

---

## 目录

1. [SSA 构造](#1-ssa-构造--out-of-ssa)
2. [Global Value Numbering](#2-global-value-numbering-gvn)
3. [Partial Redundancy Elimination / Lazy Code Motion](#3-partial-redundancy-elimination--lazy-code-motion)
4. [循环优化体系](#4-循环优化体系)
5. [Polyhedral 编译](#5-polyhedral-编译)
6. [E-graph / Equality Saturation](#6-e-graph--equality-saturation)
7. [RISC-V Compressed Extension (RVC)](#7-risc-v-compressed-extension-rvc)
8. [后端指令级优化](#8-后端指令级优化)
9. [寄存器分配增强](#9-寄存器分配增强)
10. [ABI 与叶子函数优化](#10-abi-与叶子函数优化)
11. [OKR](#11-okr)

---

## 1. SSA 构造 + Out-of-SSA

### 1.1 必要性

StarLight 当前的 30 个 MIR pass 全部运行在 mutable-Local 模型上。每个 pass 各自维护内部状态追踪等值关系：

| Pass | 内部追踪结构 |
|------|-------------|
| CopyProp | `BTreeMap<LocalId, Operand>` + 16 层链追踪 + kill set |
| ConstFold | `Option<ConstValue>[]` 数组 + 逐指令更新 |
| CseLocal | `BTreeMap<String, CachedExpr>`（Debug 字符串作 key） |
| InstSimplify | `HashMap<LocalId, ...>` + bool-tracking |
| SccpLite | 全局 lattice + 手动 fixpoint |
| LicmLite | 手动扫描循环体所有定义 |

**mutable-Local 的根本问题**：同一个 `LocalId` 在不同程序点对应**不同的值**。要知道 `Local #0` 在某个 use 点的值，你必须做数据流分析（reaching definitions）。在 SSA 上，这个问题消失——每个值的名字就是其定义点。

### 1.2 严格定义

**定义 1 (SSA)**：程序满足 SSA 当且仅当每个变量在程序文本中恰好只有一个定义点（statically single assignment）。

**定义 2 (φ 函数)**：设在 CFG 中，基本块 B 有前驱 `P₁, P₂, ..., Pₙ`。对变量 `V`，在 B 的入口插入 φ 函数：

```
V₀ = φ(V₁:P₁, V₂:P₂, ..., Vₙ:Pₙ)
```

语义：`V₀` 的运行时值取决于控制流从哪个前驱进入 B。

**定义 3 (支配性 Dominance)**：节点 D **支配** 节点 N（记作 `D dom N`）当且仅当 D 位于从入口到 N 的每一条路径上。

**定义 4 (支配边界 Dominance Frontier)**：节点 B 在节点 A 的支配边界中（`B ∈ DF(A)`）当且仅当：
1. A 支配 B 的某个前驱，且
2. A 不严格支配 B。

```
DF(A) = { B | ∃P ∈ preds(B) : A dom P ∧ A ≠ B ∧ ¬(A dom B) }
```

### 1.3 最小 φ 放置算法（Cytron et al., 1991）

**引理 1**：变量 `V` 需要在基本块 B 插入 φ 函数当且仅当 B 在某个定义 `V` 的块的支配边界中。

**算法**：

```
1. 收集所有定义了 V 的块集合 DEFS(V)
2. 对每个 D ∈ DEFS(V)：
     对每个 B ∈ DF(D)：
         如果 B 尚未有 V 的 φ：
             在 B 中插入 φ(V)
             将 B 加入 DEFS(V)   // 迭代传播
3. 重复 2 直到 DEFS(V) 不再变化
```

**证明概要**（正确性）：在 SSA 中，每个使用点必须被恰好一个定义点到达。φ 函数在支配边界处的汇合点创建新定义，确保了这一性质。算法迭代终止因为基本块数量有限。

### 1.4 Rename（变量重命名）

φ 放置完成后，为每个变量做 rename：

```
Rename(block B):
  for each φ (V₀ = φ(...)) in B:
      设 V₀ 的新版本号为 nextVersion(V)，将 (V, nextVersion) 压入栈
  for each 语句 S in B:
      将 S 中每个 use(V) 替换为 use(V_currentVersion)
      将 S 中每个 def(V) 替换为 def(V_newVersion)，更新 currentVersion(V) = newVersion
  for each 后继块 Succ in successors(B):
      更新 Succ 中 φ 函数中来自 B 的操作数为 V_currentVersion
  for each 支配子节点 Child in dominator_children(B):
      Rename(Child)
  恢复 B 中压栈的版本号
```

### 1.5 Out-of-SSA（φ 析构）

将 SSA 形式转换回可执行码。对于 φ 函数：

```
V₀ = φ(V₁:bb1, V₂:bb2)
```

标准析构策略：在 `bb1` 末尾插入 `copy V₀ = V₁`，在 `bb2` 末尾插入 `copy V₀ = V₂`，删除 φ。

**Lost-copy 与 swap 问题**：并发析构可能产生错误的顺序依赖。使用 Sreedhar et al. 的算法：构建干涉图，着色消除干涉，swap 指令解决循环依赖。

### 1.6 在 StarLight 中的实现阶段

**MIR 层**，结构体：

```
MIR: MirFunction { locals: Arena<LocalDecl>, blocks: Arena<BasicBlock> }
                                                    ↓
SSA: SsaFunction { ssa_values: Arena<SsaValue>, blocks: Arena<SsaBlock> }
  where SsaStatement::Phi(Vec<(SsaValueId, BasicBlockId)>)
```

| 阶段 | 操作 |
|------|------|
| MIR 分析 | 构建 CFG + DominatorTree + DominanceFrontier（已有分析模块） |
| SSA 构造 | `SsaBuilder`：对 promotable Locals 做 φ 插入 + rename |
| SSA 优化 | 所有 pass 用 `SsaFunction` 替代 `MirFunction` |
| Out-of-SSA | `SsaDestructor`：φ 析构，回退到 `MirFunction` |
| LIR Lowering | 照旧 |

**预期收益**：
- CopyProp 从 `O(n·chain)` 变为 `O(n)` 直接替换
- CseLocal 从 Debug-string-key 变为 value-ID-based 比较
- DeadTempElim 退化为 `countUses(v) == 0` 删除
- SCCP 格值天然绑定到 SSA value

---

## 2. Global Value Numbering (GVN)

### 2.1 必要性

StarLight 当前的 `CseLocal` 只做**单基本块内**的公共子表达式消除，用 `Debug` 字符串作 key。这有两重问题：

1. **跨块 CSE 完全缺失**：如果 `a+b` 在上一个块计算过且沿边流入当前块，当前块会重新计算
2. **字符串比较效率低**：每次查找需格式化 rvalue 为字符串

### 2.2 等价类判定

**定义 5 (值等价 Value Number)**：在程序点 `p`，表达式 `e₁` 和 `e₂` 被称为等价的（拥有相同的 value number），当且仅当它们对所有可能的程序输入产生相同的值。

**GVN 的核心思想**：使用哈希将表达式映射到 congruence class（同余类）。

```
hash(Const(c))            → h_c
hash(Unary(op, V_a))      → h_u = combine(op, class(V_a))
hash(Binary(op, V_a, V_b)) → h_b = combine(op, class(V_a), class(V_b))
hash(Phi(V₁,...,Vₙ))      → h_p = combine(class(V₁), ..., class(Vₙ))
```

**引理 2 (哈希一致性)**：如果 `class(V_a) = class(V_b)` 且 op 是纯函数，则 `hash(Binary(op, V_a, V_b)) = hash(Binary(op, V_a, V_a))`。即操作数等价则结果等价。

### 2.3 Alpern-Wegman-Zadeck (AWZ) GVN 算法

在 dominator tree 上做前序遍历，维护一个 scoped hash table：

```
前序 DFS on dominator tree:
  for each SSA statement in block:
    value = evaluate(statement)  // 对其操作数应用哈希
    if value already exists in scoped table:
      replace statement with copy of existing value
    else:
      insert value into scoped table
  for each child in dominator tree:
    递归（共享父亲的作用域）
  在退出块时弹出作用域
```

**时间复杂度**：`O(N·α(N))`，其中 α 是反 Ackermann 函数（Union-Find）。

### 2.4 代数简化嵌入 GVN

在 `evaluate` 步骤中，可以将代数恒等式作为等价判定规则：

**交换律**：
```
Binary(Add, A, B) ≡ Binary(Add, B, A)
// 判定：对操作数排序，始终取 (min(A,B), max(A,B))
```

**结合律**（部分）：
```
Binary(Add, Binary(Add, A, B), C) ≡ Binary(Add, A, Binary(Add, B, C))
```

**恒等与零元**：
```
Binary(Add, A, Const(0)) ≡ A
Binary(Mul, A, Const(1)) ≡ A
Binary(Mul, A, Const(0)) ≡ Const(0)
Binary(And, A, Const(0)) ≡ Const(0)
Binary(Or,  A, Const(1))  ≡ Const(1)  // 对 bool 值
```

**恒等式证明**（以 `a+0 = a` 为例）：

在实数环 `(ℝ, +, ·)` 中，0 是加法单位元：`∀a ∈ ℝ, a + 0 = a`。同样在整数余数运算中（`i32`：模 `2³²` 运算）亦成立。两个操作在语义上等价，因此可以无副作用地替换。

### 2.5 实现阶段

**在 SSA MIR 层**：GVN 作为 MIR pass 运行在 SSA 构造完成后。替代当前的 `CseLocal` + 跨块 CSE 功能。

---

## 3. Partial Redundancy Elimination / Lazy Code Motion

### 3.1 问题形式化

**定义 6 (局部冗余)**：在程序点 `p`，表达式 `e` 被称为：
- **完全冗余**（fully redundant）：`e` 在到达 `p` 的所有路径上都已被计算，且期间无操作数重定义
- **部分冗余**（partially redundant）：`e` 在到达 `p` 的某些路径上被计算，另一些路径上没有

CSE + GVN 消除完全冗余。PRE 消除部分冗余。

**例子**：
```
      ┌── bbA: x = a+b ──┐
entry                     bb_merge: ... use a+b ...
      └── bbB: (无计算)  ──┘
```

在 `bb_merge` 中，`a+b` 沿 `bbA → bb_merge` 路径是完全冗余的（前面算过了），但沿 `bbB → bb_merge` 路径不是。是部分冗余。

### 3.2 Lazy Code Motion 的数学基础

Lazy Code Motion 由 Knoop, Rüthing, Steffen (1992) 提出，是最优代码移动的完整解。

**四个数据流属性**：

对于表达式 `e` 和基本块 `n`：

| 属性 | 符号 | 定义 |
|------|------|------|
| 局部计算 | `COMP(n)` | `e` 在 `n` 中被计算且操作数在计算前不被 `n` 重定义 |
| 局部透明 | `TRANSP(n)` | `e` 的操作数在 `n` 中不被重定义（即 `e` 的值在 `n` 入口和出口一致） |
| 最早性 | `EARLIEST(n)` | `e` 可以在 `n` 的开头计算，使得它成为完全冗余 |
| 最晚性 | `LATEST(n)` | `e` 应该在 `n` 的开头计算，避免不必要的寄存器压力 |

**数据流方程**：

```
// 最早可能插入点（向前传播）
N-ANTLOC(n) = COMP(n) ∨ (TRANSP(n) ∧ ⋀_{m∈pred(n)} N-ANTLOC(m))

EARLIEST(n) = N-ANTLOC(n) ∧ ¬TRANSP(n) ∧ (¬COMP(n) ∨ ⋁_{m∈pred(n)} ¬TRANSP(m))
// 解释：e 在 n 中不应计算（¬COMP）是因为前驱未提供
//       或前驱不是透明节点（即前驱可能重定义 e 的操作数）
//       → 需要在此处插入来补齐

// 最晚可能插入点（向后传播）
N-ANTLOUT(n) = ⋀_{m∈succ(n)} (N-ANTLOC(m) ∧ TRANSP(n))  // 出口可用性

// 延迟性
DELAYED(n) = N-ANTLOC(n) ∧ ⋁_{m∈pred(n)} (¬TRANSP(m) ∨ DELAYED(m))

// 最晚性：在 e 的最晚可能位置插入
LATEST(n) = DELAYED(n) ∧ (¬TRANSP(n) ∨ ⋁_{m∈succ(n)} ¬N-ANTLOC(m))

// 最终插入点
INSERT(n) = EARLIEST(n) ∧ ¬LATEST(n)
// 如果 e 在 n 中不是最晚的，就在 n 中插入计算

// 替换点（用预计算值替换原计算）
REPLACE(n) = COMP(n) ∧ ¬EARLIEST(n)
```

### 3.3 证明概要（最优性）

**定理 1 (Lazy Code Motion 的最优性)**：LCM 算法产生的代码在所有语义保持变换中，具有最小可能的计算次数和最小可能的寄存器压力。

**证明线路**：
1. `EARLIEST` 在尽可能早的位置插入，消除所有部分冗余
2. `LATEST` 将插入的计算"延迟"到尽可能晚（通过 `DELAYED` 分析），但不能晚到非透明块
3. `LATEST` 的延迟步骤保持完全冗余性不变：延迟后的计算仍然消除相同的冗余
4. 最多 `|E| + |N|` 次迭代后数据流方程达到不动点（单调性 + 有限格），即存在唯一最小解

### 3.4 与其他优化的关系

```
                     ┌─────────┐
                     │   LCM   │ ← 完全覆盖 LICM + CSE + GVN 的代码移动部分
                     └────┬────┘
        ┌─────────────────┼─────────────────┐
        ▼                 ▼                  ▼
   Hoisting (LICM)   Sinking           Partial Redundancy
```

LCM 统一了 LICM（从循环中提升）、代码下沉（sinking）、和部分冗余消除。在 LCM 之后，独立的 LICM 不再必要。

### 3.5 实现阶段

**在 SSA MIR 层**：使用 SSAPRE 或直接在 MIR 的 SSA 形式上做 LCM 数据流分析。

---

## 4. 循环优化体系

### 4.1 归纳变量强度削弱 (IVSR)

#### 4.1.1 必要性

SysY 程序中，循环内频繁出现 `arr[i]` 的地址计算模式：
```
i = phi(0, i+1)
addr = base + i * 4    ← 每次循环做乘法
load arr[i]
```

RV64GC 的乘法（`mulw`）通常 3-5 个周期的延迟，且需要 4 条指令（`slli + add`）。循环内消除这个开销收益直接。

#### 4.1.2 数学原理

**定义 7 (基本归纳变量 BIV)**：`i` 是基本归纳变量当且仅当 `i` 的唯一定值是一个循环 φ 节点，形式为 `i = φ(c, i + s)`，其中 `c` 是常量（初值），`s` 是循环不变的步长。

**定义 8 (派生归纳变量 DIV)**：`j = a * i + b` 是 `i` 的派生归纳变量，当 `a ≠ 0` 且 `a`, `b` 是循环不变的。

**定理 2 (强度削弱)**：循环中 `j = a * i + b`（DIV）可以替换为：
- 前驱块：`j = a * c + b`（仅计算一次）
- 循环体中：`j = φ(初始值, j + a*s)`

**证明**：考察 `j` 在连续两次迭代中的值：
```
jₖ   = a * iₖ   + b
jₖ₊₁ = a * iₖ₊₁ + b = a * (iₖ + s) + b = a * iₖ + a*s + b = jₖ + a*s
```

即 `jₖ₊₁ = jₖ + (a * s)`。这证明了 `j` 可以用加法式更新代替乘法。

#### 4.1.3 算法

在 SSA 循环体中，使用 Scalar Evolution 分析：

```
1. 识别所有 BIV：在循环头检查 φ(i, i+s) 模式
2. 对每个 BIV i，识别其链式：
   链式(i) = { i } ⋃ { j | j = a*i + b, a≠0, a,b 循环不变 }
3. 对链式中的每个 DIV j：
   a. 在外层块插入 j₀ = a * c + b
   b. 在循环头插入 φ(j₀, j + a*s)
   c. 删除循环体内的乘法定义
```

### 4.2 Loop Unrolling（循环展开）

#### 4.2.1 方程

对循环 `for (i = 0; i < N; i++) body` 做因数 `k` 的展开：

```
变换前循环体: body(i)
迭代次数:     N

变换为:
for (i = 0; i < N - N%k; i += k) {
    body(i + 0)
    body(i + 1)
    ...
    body(i + k-1)
}
for (i = N - N%k; i < N; i++) body(i)  // epilogue（余数次迭代）
```

#### 4.2.2 收益分析

展开因数 `k` 时：
- 循环开销减少：`N/k` 次分支（原 `N` 次），节约 `N(1-1/k)` 次
- 每 `k` 个 body 副本中，地址连续的 load/store 可以进一步融合
- 展开后的 body 在 MIR pass 中有更多机会做 CSE + CopyProp

**引理 3 (展开后的收益)**：展开因数 `k` 时，`arr[i]`, `arr[i+1]`, ..., `arr[i+k-1]` 的基地址相同，偏移可简化为 `base + 0, base + 4, ..., base + 4(k-1)`，且后者的地址可通过前者的 `addi 4` 增量计算。

### 4.3 Loop Fusion（循环融合）

```
// 变换前
for (i = 0; i < N; i++) a[i] = b[i] + 1;
for (i = 0; i < N; i++) c[i] = a[i] * 2;

// 变换后
for (i = 0; i < N; i++) {
    a[i] = b[i] + 1;
    c[i] = a[i] * 2;
}
```

**合法性条件**：两个循环的迭代空间相同，且在交替后不违反数据依赖（依赖方向为正，意味着先前的计算可以用于后续的数据）。

### 4.4 实现阶段

| 优化 | 实现所在层 |
|------|----------|
| IV 强度削弱 | SSA MIR（需要循环识别 + Scalar Evolution 分析） |
| Loop Unrolling | MIR（展开后立即跑 CSE + CopyProp + SimplifyCfg） |
| Loop Fusion | MIR（需要依赖分析） |

---

## 5. Polyhedral 编译

### 5.1 数学框架

循环嵌套：
```c
for (i = 0; i < N; i++)
  for (j = 0; j < M; j++)
    S: A[i][j] = B[i][j] + C[i][j];
```

**迭代域 (Iteration Domain)**：
```
D_S = { (i, j) ∈ ℤ² | 0 ≤ i < N, 0 ≤ j < M }
```

这是 `ℤ²` 中的整点多面体（polyhedron）。约束条件 `0 ≤ i < N, 0 ≤ j < M` 定义了一个矩形。

**仿射表示**：
迭代域 = `{ x ∈ ℤ^d | Ax + b ≥ 0 }`

对上述例子：
```
[i]    [-1  0] [i]   [N-1]
[j]    [ 0 -1] [j] + [M-1]  ≥ 0
        [ 1  0]       [ 0 ]
        [ 0  1]       [ 0 ]
```

**访问函数**：`A[i][j]` → `f(i,j) = (i, j)`。这是恒等映射 `F₁ * (i,j)^T + f₁`，其中 `F₁ = I₂`, `f₁ = (0,0)^T`。

### 5.2 语句调度

**调度函数** `θ_S(x)`：将迭代向量 `x` 映射到多维时间戳。原程序顺序用二维 `(0, i, 0, j)` 表示（先外循环 i，后内循环 j）。

**Loop Interchange**：对调度函数施加置换：
```
原: θ(i,j) = (0, i, 0, j)    // i 先, j 后
后: θ(i,j) = (0, j, 0, i)    // j 先, i 后
```

**Loop Tiling**：
```
θ(i,j) = (0, ⌊i/B⌋, 0, ⌊j/B⌋, 0, i, 0, j)
```

将 `(i,j)` 空间分成 `B×B` 的 block（tile），保持了以下数据局部性：一个 tile 内的 `B²` 次迭代在内存中密集访问。

### 5.3 可行性约束

调度 `θ₁, θ₂` 必须在满足所有依赖条件时保持原始语义：

**依赖多面体**：如果语句 `S₁` 写入数据，`S₂` 读取同一数据，存在依赖多面体 `D_{S₁→S₂} = { (x₁, x₂) | x₁ ∈ D_S₁, x₂ ∈ D_S₂, F₁x₁ + f₁ = F₂x₂ + f₂, x₁ ≺ x₂ }`

**合法性条件**：
```
∀ (x₁, x₂) ∈ D_S₁→S₂ : θ_S₁(x₁) ≺ θ_S₂(x₂)
```
即原始的顺序必须被保留（lexicographic order `≺` 上）。

### 5.4 Pluto 调度算法

寻找最大化数据局部性并暴露并行性的仿射调度。核心是求解一个 ILP（整数线性规划）问题：

```
最小化: 依赖距离的和（maximizing locality）
约束: 所有原始依赖都满足合法性条件（lexicographic positivity）
```

### 5.5 实现阶段

需要引入整数线性规划求解库（如 ISL）。这很重要，但实现成本极高。建议优先级 P2（长期）。

---

## 6. E-graph / Equality Saturation

### 6.1 Phase Ordering 问题的形式化

传统 pass pipeline 的最优性取决于 pass 的顺序：

```
程序 P 经过 pass 序列 (p₁, p₂, ..., pₙ) 得到结果 R

存在 permuted 序列 (p'_₁, ..., p'_ₙ) 产生结果 R' 满足 |R'| < |R|
```

这就是 Phase Ordering 问题。每个 pass 是有损的——它做出的决策无法回退。StarLight 当前的 pipeline 体验了大量这种问题：`SimplifyCfg` 在每次有意义 pass 之后都要跑一次——因为不同的信息可能在前一轮被隐藏了。

### 6.2 E-graph 数据结构

**e-node**：操作 + 操作数（通过 e-class ID 引用）：
```
add(ec₁, ec₂), mul(ec₁, ec₃), const(42), var(x)
```

**e-class**：等价的 e-node 集合：
```
ec₄ = { add(ec₁, ec₂), sub(ec₁, ec₅), var(tmp42) }
```

**核心不变式**：同一 e-class 中的所有 e-node **在当前已知的事实集合下等价**。

### 6.3 Rewrite Rules

每个优化规则表示为 `lhs → rhs` 的匹配条件，在 e-graph 上执行：

```
规则 1: x * 0 → 0
规则 2: x * 1 → x
规则 3: x * 2 → x << 1
规则 4: (x << 1) >> 1 → x   // 对有符号数需谨慎
规则 5: x + 0 → x
规则 6: x - x → 0
...
```

规则应用不修改原有 e-node——新的 e-node 被添加到 e-class 中（monotonic growth）：

```
初始: ec₁ = { mul(var(x), const(2)) }
规则 3 应用后: ec₁ = { mul(var(x), const(2)), shl(var(x), const(1)) }
```

### 6.4 Equality Saturation 算法

```
1. 从程序建立初始 e-graph
2. while 有新匹配:
     for each 规则 lhs → rhs:
       for each 匹配 m 其中 m(lhs) ∈ e-graph:
         union(m(lhs).eclass, add(rhs 到 e-graph).eclass)
3. 重复 2 直到 e-graph 不再增长（饱和）
4. 从根 e-class 中提取最小代价的 e-node
```

**单调性**：new e-node 只添加到 e-class，从不删除。因此算法保证终止（图有限）。

**复杂度**：`O(N³)` 在极端情况，但对编译器的程序规模（数百指令）通常是 `O(N)` 到 `O(N²)`。

### 6.5 对 StarLight 的意义

当前 MIR pass pipeline 是固定的 30 步序列。用 e-graph 替代时：

- 不再需要排列 pass 顺序
- `ConstFold` + `InstSimplify` + `CseLocal` + 布尔规范化 → 全部是 rewrite rules
- 指令代数简化不再需要在不同 pass 中重复
- 可以通过代价函数明确优化目标（`min code_size` 或 `min estimated_cycles`）

**实现位置**：在 SSA MIR 层，用 egg（Rust e-graph 库）或手写简化版。

---

## 7. RISC-V Compressed Extension (RVC)

### 7.1 必要性

`RV64GC` 中的 `C` 代表 Compressed extension。当前 StarLight 的代码生成**完全**不使用压缩指令，每条指令固定 32-bit。压缩指令只有 16-bit，**代码量理论上可降低 25-40%**。

### 7.2 RVC 指令的数学约束

RVC 将指令编码为 16-bit。寄存器域只有 3-bit（而非 RV32 的 5-bit），所以只能寻址 `x8-x15`（`s0`, `s1`, `a0-a5`）。

**压缩 load/store 的偏移约束**：

| 指令 | 偏移范围 | 对齐 |
|------|---------|------|
| `c.lw` | `[0, 124]`，步长 4 | 4 字节 |
| `c.sw` | `[0, 124]`，步长 4 | 4 字节 |
| `c.ld` | `[0, 248]`，步长 8 | 8 字节 |
| `c.sd` | `[0, 248]`，步长 8 | 8 字节 |
| `c.flw` | `[0, 124]`，步长 4 | 4 字节 |
| `c.fld` | `[0, 248]`，步长 8 | 8 字节 |

**压缩立即数约束**：

| 指令 | 立即数范围 |
|------|----------|
| `c.li` | `[-32, 31]`（不可为 0） |
| `c.addi` | `[-32, 31]`（不可为 0，rd 不可为 x0） |
| `c.addi16sp` | `[-512, 496]`，步长 16 |

**压缩分支约束**：

| 指令 | 偏移 | 寄存器 |
|------|------|--------|
| `c.beqz` | `[-256, 254]`，步长 2 | `x8-x15` |
| `c.bnez` | `[-256, 254]`，步长 2 | `x8-x15` |

### 7.3 为 RVC 优化栈帧布局

**约束优化问题**：给定一组变量（VRegs + FrameObjects）及其在函数内的访问频率 `fᵢ`，将栈槽分配在栈帧的 `[-stack_used, 0]` 范围内，使得最多的高频变量落在 `c.lw`/`c.sw` 可达的 `[-124, 0]` 窗口内。

**贪心解**：
```
1. 按访问频率降序排序所有栈槽
2. 依次分配：最常访问的变量分配在离 s0 最近的偏移（0-124 范围）
3. 低频变量分配在 124 以上的偏移
```

### 7.4 寄存器分配策略调整

**压缩指令可寻址寄存器集**：`x8-x15` = `{s0, s1, a0, a1, a2, a3, a4, a5}`。

在考虑压缩指令的线性扫描寄存器分配器中：

1. 将 `x8-x15` 标记为"压缩友好"寄存器
2. 分配时优先将高活跃度的 VReg 映射到压缩友好寄存器
3. 特别地，`s0` 保留为帧指针，`a0-a5` 保留为参数寄存器

**叶子函数**可以安全地使用 `a0-a5` 作为存储寄存器（无调用），且这些寄存器支持压缩指令。

### 7.5 压缩 jump 指令

```asm
c.j label       # 仅 2 字节！偏移 [-2048, 2046], 步长 2
```

对比常规 `j label`（4 字节）。块内短跳转（尤其是 CFG 简化后的相邻块跳转）可大幅收益。

### 7.6 实现阶段

| 组件 | 修改 |
|------|------|
| `asm.rs` | 为每个 `emit_load_word`/`emit_store_word` 等函数添加压缩版本 |
| `lir_emit.rs` | 在 emit operand 时根据寄存器和偏移选择压缩指令 |
| `lir_frame.rs` | `alloc` 函数调整分配顺序，压缩友好区优先放热变量 |
| `lir_regalloc.rs` | 分配时标注寄存器是否支持 C 扩展，优化分配次序 |
| `cleanup_asm_lines` | 后处理合并 `c.addi + c.addi` 等序列 |

---

## 8. 后端指令级优化

### 8.1 指令调度

#### 8.1.1 必要性

RISC-V 的硬件乘法 `mulw` 和除法 `divw` 通常有数倍的延迟（3-34 周期，取决于核心实现）。如果紧跟着 `mulw t0, t1, t2` 的下一条指令立即使用 `t0`，流水线会停顿整个延迟周期。

#### 8.1.2 List Scheduling 算法

在基本块内，将指令建模为依赖图 `G = (V, E)`：

- 节点 `v ∈ V` 表示一条指令
- 边 `(u → v) ∈ E` 表示 `u` 的结果被 `v` 使用（RAW 依赖）
- 每条节有一个延迟 `latency(v)`（执行所需的周期数）
- 有一个目标延迟 `T`（1-cycle in-order 核通常为 1）

**调度目标**：最小化基本块内流水线停顿的总和

**算法**（贪心 list scheduling）：

```
1. 计算每个节点的最早可能发射时间（ASAP）：
   ASAP(v) = 0                                if preds(v) = ∅
   ASAP(v) = max_{u∈pred(v)} (ASAP(u) + latency(u))   otherwise

2. 构建就绪列表：所有前驱已发射的节点
3. while 就绪列表非空:
     选择 ASAP 最小的就绪节点（优先发射延迟大的指令）→ 发射到当前周期
     如果有空闲的 issue slot 且没有就绪节点 → 插入 NOP（不需要考虑 in-order）
```

#### 8.1.3 更简单的启发式

对低端 in-order RISC-V 核，简单的启发式即可达到 80-90% 最优：

**调度规则**：
1. 在 load 和使用它的指令之间插入至少 1 条独立的整数指令（RISC-V in-order 核通常 1-2 cycle load-use delay）
2. 在 `mulw` 和使用之间插入至少 2 条独立指令
3. `divw` / `remw` 的延迟最大（≥16），提前调度

### 8.2 窥孔优化（Peephole）

**当前**：`cleanup_asm_lines` 只做 `mv t0,t0`、`j next_label:`、`addi t0,t0,0` 的删除。

**应补充的模式**：

| 当前指令序列 | 优化后 | 节省 |
|------------|--------|------|
| `slti t0, t1, 2; xori t0, t0, 1` | `sltiu t0, t1, 2` | 1 指令 |
| `li t0, 0; mv t1, t0` | `li t1, 0`（或 `mv t1, x0` 如支持 C） | ~1 指令 |
| `lw t0, 0(sp); addi sp, sp, 8` | 顺序不重要，但避免 load 前刚调整 sp | 消除 load-use delay |
| `li t0, C; addw t0, t1, t0` (C ∈ [-2048,2047]) | `addiw t0, t1, C` | 1 指令 |
| `srai t0, t0, 31` | `sraiw t0, t0, 31`（如果 t0 高位无意义） | — |
| `fmv.w.x ft0, t0; fcvt.s.w ft0, t0`（错！）| — | 相同 |
| `fmv.w.x ft0, t0; fmv.w.x ft0, t0` | `fmv.w.x ft0, t0` | 1 指令 |

### 8.3 if-conversion（条件移动的 RISC-V 实现）

RISC-V 无 `cmov` 指令。但可以用 mask 技术实现条件选择：

```c
// 原始
if (cond) x = a; else x = b;

// if-conversion 为
mask = -(cond != 0);        // 全 0 或全 1
x = (a & mask) | (b & ~mask);
```

**RISC-V 实现**（只需要 4 条指令）：
```asm
subw   t0, t0, zero       # t0 = cond (已经是 0 或 1)
neg    t0, t0             # t0 = (cond != 0) ? -1 : 0, 即 mask
and    t1, t0, a          # t1 = a & mask
not    t2, t0             # t2 = ~mask
and    t2, t2, b          # t2 = b & ~mask
or     x,  t1, t2         # x = (a & mask) | (b & ~mask)
```

对于小块的 if-else（无副作用、≤3 条指令的 body），if-conversion 消除两次跳转（分支预测开销 + 代码量）。

---

## 9. 寄存器分配增强

### 9.1 Rematerialization

#### 9.1.1 原理

当 VReg `v` 的值是从"便宜"的操作生成的（如常量加载、全局地址加载），在需要 reload 时重新计算比从栈中 `lw` 可能更快。

**定义 9 (Rematerializable Value)**：值 `v` 是 rematerializable 的当且仅当重新计算 `v` 的指令序列 `I(v)` 满足：
1. `I(v)` 的操作数都是"始终可用"的（常量、全局地址、函数参数）
2. `cost(I(v)) < cost(spill_load) + cost(spill_store)`
3. `I(v)` 无副作用

**代价比较**：
```
spill_store:  sw v, offset(s0)       1 指令，1+ 周期
spill_load:   lw v, offset(s0)       1 指令，2+ 周期（含 load-use delay）
───────────────────────────────────────────────────────────
remat_const:  li v, const            1 指令，1 周期     ← 更低！
remat_global: la v, global_label     1-2 指令（auipc+addi）
remat_fconst: li t0, bits; fmv ft0, t0  2 指令         ← 通常仍优于 spill
```

#### 9.1.2 实现

在 LIR 层标记每个 VReg 的 remat 资格：

```
VRegDecl {
    ty, kind, source,
    remat: Option<RematInfo>  // 新增
}

enum RematInfo {
    Const(ConstValue),
    GlobalAddr(SymbolId),
    Zero,
}
```

在寄存器分配的溢出处理中，检查 spilled interval 对应的 VReg 是否有 `RematInfo`。如果有，不生成 `sw`/`lw`，而是在需要 reload 时重新发射 remat 指令。

### 9.2 Live Range Splitting

**当前**：线性扫描中，如果一个长区间因无空闲寄存器而溢出，整个区间都在栈上。

**改进**：在长区间的中间选择一个程序点，将区间一分为二：
1. 前半段分配寄存器直到分割点 → spill store
2. 后半段从分割点开始 → reload to register

这样两个短区间可能可以共同使用同一个物理寄存器（时间上交错的）。

**split 位置选择**：选择在循环边界或基本块边界（因为这些位置天然需要 spill/reload 的代码生成成本更低）。

### 9.3 双模分配策略

**叶子函数模式**：
- 寄存器池 = `t0-t6` (7) + `a0-a7` (8) + `s1-s11` (11) = **26 个整数寄存器**
- `t0-a7` 不需保存，直接使用
- 无跨调用约束 → 所有寄存器均可自由分配

**非叶子函数模式**：
- 跨调用的值 → 用 `s1-s11`
- 不跨调用的值 → 用 `t0-t6`（跨调用点需 spill，但比用 s1 时省了序言保存）
- 参数跨调用点 → 用 `a0-a7`（自然传递）

---

## 10. ABI 与叶子函数优化

### 10.1 叶子函数判定

**定义 10 (叶子函数)**：函数 `f` 是叶子函数当且仅当 `f` 不调用任何其他函数（无 `Terminator::Call`）。

**定理 3 (叶子函数栈帧最小化)**：对于叶子函数 `f`，若其栈帧大小 `frame_size ≤ 2048` 且 `sp` 在函数生命期内恒定，则 `f` 可以：
1. 不保存 `ra`
2. 不设置 `s0`（用 `sp + offset` 直接寻址）

**证明**：`ra` 仅在 `ret` 时使用。叶子函数无调用，`ra` 在函数入口处的值来自调用者，不会被覆盖。`s0` 的帧指针功能可以由 `sp + offset` 替代，条件是 `sp` 在函数体内部不改变（或改变但不影响寻址的相对性）。对于 `frame_size < 2048`，`lw t0, offset(sp)` 的立即数域足够表达整个栈帧。

### 10.2 实现

在 `lir_frame.rs` 中，构建 `LirFunctionContext` 前检查函数是否有 `Call` 终结指令：

```
if function is leaf:
    cx.uses_fp = false;  // 不用 s0
    cx.saves_ra = false; // 不保存 ra
    // 所有栈槽基于 sp 寻址
else:
    // 照旧
```

**生成的序言变化**：
```
// 非叶子（当前）：
addi sp, sp, -32
sd   ra, 24(sp)
sd   s0, 16(sp)
addi s0, sp, 32

// 叶子（优化后）：
addi sp, sp, -16      // 只调整栈指针
// 不需要 sd ra, sd s0
// 寻址用 sp 而非 s0
```

---

## 11. OKR

### Objective 1：建立 SSA 骨架，使 MIR 优化现代化

| Key Result | 指标 |
|------------|------|
| KR1.1 | SSA 构造器完成（φ 插入 + rename），通过 `cargo test` 的全部 SSA 相关测试 |
| KR1.2 | `CopyProp` 在 SSA 上重写，代码量减少 60%，不再需要 16 层链追踪 |
| KR1.3 | `ConstFold` + `SccpLite` 合并为基于 SSA value lattice 的 `SccpFull` pass |
| KR1.4 | `CseLocal` 被 `GvnLocal` 替代，基于 value-number 哈希，跨块关键场景覆盖 |
| KR1.5 | SSA 到非 SSA 的析构通过全部 `tests/mir*.rs` 测试，无 regressions |

### Objective 2：循环优化体系部署，循环密集基准提升 3×+

| Key Result | 指标 |
|------------|------|
| KR2.1 | 强度削弱：所有 `a*i + b` 形式的地址计算在循环中转为加法式更新 |
| KR2.2 | 循环展开：`for (i=0;i<N;i++)` 中 `N` 为常量 ≤64 时完全展开，>64 时按 4 展开 |
| KR2.3 | 展开后连续 load 融合为地址递进的独立 load（`lw offset(sp); lw offset+4(sp)`...） |
| KR2.4 | 循环融合：两个相邻且无循环携带依赖的循环合并 |

### Objective 3：RVC 压缩指令 + 后端优化，代码量减少 30%

| Key Result | 指标 |
|------------|------|
| KR3.1 | 所有 `emit_load_word`/`emit_store_word` 等函数支持 C 扩展指令 |
| KR3.2 | 栈帧布局按 C 指令偏移约束优化（最热栈槽在 [0,124] 窗口） |
| KR3.3 | 寄存器分配器将 C-friendly 寄存器优先分配，`c.mv`/`c.addi` 使用率 >40% |
| KR3.4 | 叶子函数检测 + 优化（省略 ra/s0 保存），覆盖率 >80% 的 SysY function |

### Objective 4：寄存器分配增强 + 后端窥孔，减少 20% spill

| Key Result | 指标 |
|------------|------|
| KR4.1 | Rematerialization 支持：`Const` 和 `GlobalAddr` 类型值的溢出不生成 store/load |
| KR4.2 | Inter-block 窥孔优化器在 `cleanup_asm_lines` 基础上增加 8+ 新模式 |
| KR4.3 | 指令调度器在基本块内重排，消除 load-use 停顿（基准函数 <5% nop 等效停顿） |
| KR4.4 | 双模寄存器分配（叶子/非叶子），leaf 函数可用寄存器池从 11 增至 26 |

### Objective 5：E-graph 原型验证 Phase Ordering 消除

| Key Result | 指标 |
|------------|------|
| KR5.1 | 构建 MIR 到 e-graph 的转换，支持 20+ rewrite rules（等价于 ConstFold + InstSimplify） |
| KR5.2 | Saturation 在 ≤500ms 内完成（单函数规模），提取最优指令序列 |
| KR5.3 | 在 5+ 个基准上，e-graph 方案比固定 pass 序列产出 ≤ 的代码量（至少等优） |

---

## 附录：优化汇总表

| 序号 | 优化 | 层 | 难度 | 代码量影响 | 性能影响 |
|------|------|----|------|----------|---------|
| 1 | SSA 构造 + φ 析构 | MIR | ★★★ | — | 间接（pass 增强） |
| 2 | GVN | MIR (SSA) | ★★☆ | -5~10% | +5~15% |
| 3 | Lazy Code Motion | MIR (SSA) | ★★★ | -3~8% | +5~10% |
| 4 | IV 强度削弱 | MIR (SSA) | ★★☆ | -3~5% | +10~20% |
| 5 | Loop Unrolling | MIR | ★★☆ | +5~15% | +10~30% |
| 6 | Loop Fusion | MIR | ★☆☆ | — | +5~10% |
| 7 | Polyhedral 编译 | MIR | ★★★★★ | — | +20~50% |
| 8 | E-graph 优化 | MIR | ★★★★ | -3~10% | 不定（最优点） |
| 9 | C 压缩指令 | 后端 | ★★☆ | -25~35% | ±2% |
| 10 | 指令调度 | 后端 | ★★☆ | +0~3% | +3~10% |
| 11 | 窥孔优化 | 后端 | ★☆☆ | -2~5% | +1~3% |
| 12 | if-conversion | MIR + 后端 | ★★☆ | -1~3% | +2~5% |
| 13 | Rematerialization | 后端 | ★★☆ | -3~5% | +1~5% |
| 14 | Leaf function | 后端 | ★☆☆ | -2~4% | +1~3% |
| 15 | 常量池 / 全局常量提升 | 后端 | ★☆☆ | -2~4% | +3~5% |
