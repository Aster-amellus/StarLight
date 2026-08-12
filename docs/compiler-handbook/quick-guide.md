# StarLight 最小例子简明手册

这是一份独立的速读版。它不替代 17 章详细手册，而是用尽可能小的 SysY 代码建立整条编译器心智模型。遇到实现细节、严格拒绝条件或答辩追问时，再跳到每节末尾链接的详细章节。

本文中的五个完整样例已经用当前 `target/debug/compiler` 实际经过 HIR、O1 MIR、SSA、LIR、RV64GC 汇编及对应 verifier。特殊优化小片段只用于说明候选形状；生产 pass 还会检查完整 CFG、别名、范围、循环和压力条件，不保证仅凭片段就触发。

## 1. 先记住这一条流水线

```text
SysY source
  -> Lexer tokens
  -> Parser AST
  -> typed HIR
  -> CFG MIR
  -> MIR O1 passes
  -> scalar SSA
  -> SSA cleanup
  -> LIR（退出 SSA）
  -> RV64GC Machine IR
  -> Machine optimizations
  -> GreedyRA
  -> frame + assembly
```

一句话区分各层：

| 层 | 最重要的问题 |
| --- | --- |
| AST | 源代码语法长什么样？ |
| HIR | 每个名字是谁、类型是什么、哪里需要转换？ |
| MIR | 程序有哪些基本块、边、可变局部和内存操作？ |
| SSA | 每个标量值由哪一次唯一定义产生？ |
| LIR | phi 怎样变成边上的 copy，值怎样变成 vreg？ |
| Machine | 具体选择哪些 RV64GC 指令，有哪些 ABI/寄存器约束？ |
| 汇编 | 最终物理寄存器、栈帧、分支和数据段是什么？ |

真实接线在 [`src/lib.rs`](../../src/lib.rs)，CLI 壳在 [`src/main.rs`](../../src/main.rs)。详细版见[第 01 章](01-driver-pipeline-and-ir.md)。

## 2. 用 `return 1 + 2` 走完整条链

最小源程序：

```c
int main() {
    return 1 + 2;
}
```

### 2.1 Lexer：先切成 token

概念结果：

```text
int  main  (  )  {  return  1  +  2  ;  }  EOF
```

lexer 只负责识别关键字、标识符、字面量、运算符、注释和位置 `Span`。它不知道 `main` 是函数，也不知道 `1 + 2` 的最终类型。

入口：[`src/frontend/lexer.rs`](../../src/frontend/lexer.rs)。

### 2.2 Parser：组合成 AST

概念 AST：

```text
Function main -> int
  Block
    Return
      Binary Add
        Int(1)
        Int(2)
```

parser 用递归下降和优先级层次确定 `* / %` 高于 `+ -`，比较高于 `&&`/`||`。AST 仍然保留源语法，不做最终名字绑定和优化。

入口：[`src/frontend/parser.rs`](../../src/frontend/parser.rs)、[`src/frontend/ast.rs`](../../src/frontend/ast.rs)。

### 2.3 HIR：固定名字和类型

实际 HIR 核心：

```text
fn main() -> i32 {
  return (i32:1: i32 + i32:2: i32): i32
}
```

此时已经知道：

- `main` 返回 `i32`；
- 两个常量都是 `i32`；
- `+` 是 i32 加法；
- 表达式结果也是 `i32`。

HIR 还负责作用域、`SymbolId`、函数签名、隐式 cast、常量求值和数组初始化展平。入口：[`src/hir/builder.rs`](../../src/hir/builder.rs)。详细版见[第 02 章](02-frontend-hir-mir-lowering.md)。

### 2.4 MIR：出现基本块和可变局部

O0 MIR 核心：

```text
bb0:
  %0 = add.i32 i32:1, i32:2
  return copy %0
```

MIR 把表达式拆成显式 rvalue 和临时 local。这个程序只有一个基本块，所以 CFG 只有一个节点。

O1 常量折叠后：

```text
bb0:
  return i32:3
```

这里可以第一次完整解释一个 pass：

```text
候选：两个操作数都是常量的纯 i32 加法
合法性：i32 常量运算语义可精确计算
改写：add rvalue -> i32:3
清理：删除已经没有 use 的临时 local
收益：运行时少一次加法和一次临时值传递
```

### 2.5 SSA：常量不需要 value

```text
ssa fn main() -> i32 {
  bb0:
    return i32:3
}
```

SSA 的核心是“每个标量 value 只定义一次”。本例已经变成常量，所以没有 SSA value 或 phi。

### 2.6 LIR：准备虚拟寄存器和 frame object

```text
lir fn main() -> i32 {
  lb0:
    return i32:3
}
```

LIR 已不含 phi，使用 vreg 和 frame object 表示后端资源。本例仍不需要 vreg。

### 2.7 最终 RV64GC 汇编

核心指令：

```asm
main:
    li a0, 3
    ret
```

RISC-V 调用约定用 `a0` 返回整数。这个最小例子说明：源代码的 `1 + 2` 不是到汇编阶段才优化；它在 MIR 已折叠，后端只负责把常量返回降低成合法指令。

## 3. 用一个 `if` 理解 CFG、支配和 phi

```c
int main() {
    int x = 0;
    if (getint())
        x = 1;
    else
        x = 2;
    return x;
}
```

### 3.1 MIR CFG

```text
bb0: call getint -> bb1
bb1: condition ? bb3 : bb2
bb2: x = 2 -> bb4
bb3: x = 1 -> bb4
bb4: return x
```

图形：

```text
       bb1
      /   \
    bb2   bb3
      \   /
       bb4
```

最小图概念：

- **CFG**：block 是节点，terminator target 是边；
- **predecessor**：`bb4` 的前驱是 `bb2`、`bb3`；
- **dominance**：`bb1` 支配 `bb2`、`bb3`、`bb4`；
- **dominance frontier**：两条定义路径在 `bb4` 汇合，所以这里需要 phi。

### 3.2 SSA phi

实际核心：

```text
bb2:
  $4 = i32:2
  goto bb4
bb3:
  $5 = i32:1
  goto bb4
bb4:
  $0 = phi %0 [bb2: $4, bb3: $5]
  return $0
```

phi 的意思不是“同时执行两个赋值”，而是：从 `bb2` 来选 `$4`，从 `bb3` 来选 `$5`。

### 3.3 退出 SSA

LIR 把 phi 变成对应边上的 copy：

```text
lb2:
  %v2 = i32:2
  %v4 = copy %v2
  jump lb4
lb3:
  %v3 = i32:1
  %v4 = copy %v3
  jump lb4
lb4:
  return copy %v4
```

如果 predecessor 还有别的 successor，就必须 split edge，防止 copy 在错误路径执行。多个 copy 成环时用临时 vreg 解环。

详细分析见[第 03 章](03-mir-analysis-framework.md)，SSA 见[第 08 章](08-scalar-ssa.md)，退出 SSA 见[第 09 章](09-lir-and-out-of-ssa.md)。

## 4. 用四次求和理解循环优化

```c
int a[4] = {1, 2, 3, 4};

int main() {
    int i = 0;
    int sum = 0;
    while (i < 4) {
        sum = sum + a[i];
        i = i + 1;
    }
    return sum;
}
```

### 4.1 O0 循环形状

```text
bb0: i=0, sum=0 -> bb1
bb1: i<4 ? bb2 : bb3
bb2: sum=sum+a[i], i=i+1 -> bb1
bb3: return sum
```

对应术语：

| 术语 | 本例 |
| --- | --- |
| preheader | `bb0` |
| header | `bb1` |
| body/latch | `bb2` |
| backedge | `bb2 -> bb1` |
| exit | `bb3` |
| induction variable | `i`，起点 0、步长 1 |
| trip count | 精确 4 次 |
| reduction | `sum = sum + a[i]` |

### 4.2 分析分别证明什么

| 分析 | 在本例中的问题 |
| --- | --- |
| CFG | 循环有哪些 block 和边？ |
| DominatorTree | header 是否支配 body/latch？ |
| LoopInfo | 哪条 backedge 构成自然循环？ |
| Range | `i` 可能在哪个范围？ |
| SCEV-lite | `i` 是否是 `{0,+,1}` 递推？ |
| Affine | `a[i]` 是否是随 `i` 线性前进的地址？ |
| Alias | 是否有别的访问可能改写同一内存？ |
| Liveness/pressure | 展开或 cursor 会让多少值同时存活？ |

分析只提供事实，不自动授权变换。Unknown 必须拒绝。

### 4.3 当前 O1 的实际结果

因为 trip count 精确且很小，`simple-loop-unroll` 可以完全展开。最终 MIR 变成四次顺序 load/add，不再有循环分支；地址还形成递增 cursor：

```text
ptr = &a[0]
sum = *ptr
ptr = ptr + 1 element
sum = sum + *ptr
ptr = ptr + 1 element
sum = sum + *ptr
...
return sum
```

最终汇编核心：

```asm
lla  a0, a
lw   a2, 0(a0)
addi a0, a0, 4
lw   a1, 0(a0)
addw a2, a2, a1
...
```

这同时展示两类优化：

- 循环展开删除四次循环判定和回边；
- 地址强度削弱用每次 `+4` 代替重复构造 `a[i]` 地址。

生产 pass 还必须检查 zero-trip、live-out、调用、别名、代码膨胀和寄存器压力。详细版见[第 06 章](06-advanced-loop-optimizations.md)。

## 5. 通用标量与 CFG pass：最小例子

| 类别 | 最小输入 | 直观结果 | 关键边界 |
| --- | --- | --- | --- |
| constant folding | `x = 1 + 2;` | `x = 3;` | 除零等运行时行为不能被错误折叠 |
| scalar canonicalization | `x = y + 0;` | `x = y;` | 必须保持 i32/float 精确语义 |
| copy propagation | `x=y; z=x;` | `z=y;` | 写入、地址逃逸和 call 会杀死事实 |
| dead temp elimination | `t=a+b; return 0;` | 删除 `t` | 只能删无副作用结果 |
| local CSE | `x=a+b; y=a+b;` | `y=x;` | load 不能当普通纯表达式缓存 |
| simplify CFG | `if (1) A; else B;` | 只保留 A 路径 | 要修 target、前驱和 phi |
| loop simplify | 多入口/多 latch 循环 | 规范 preheader/latch/exit | 它建立结构，不直接承诺提速 |

这些 pass 组成 `scalar-cleanup` 有界固定点。前一个 pass 暴露机会，后一个清理，再重复到稳定或达到轮次上限。

详细源码和顺序见[第 04 章](04-common-scalar-cfg-and-canonicalization.md)。

## 6. 内存 pass：用 `store` 后 `load` 理解

```c
int a[1];

int main() {
    a[0] = 7;
    return a[0];
}
```

O0：

```text
store a[0], 7
return load a[0]
```

O1：

```text
store a[0], 7
return 7
```

最终汇编仍保留可观察 store，但返回值直接使用常量：

```asm
li  a1, 7
sw  a1, 0(a0)
li  a0, 7
ret
```

### 6.1 三类常见内存优化

| Pass 类别 | 最小形状 | 必须证明 |
| --- | --- | --- |
| load-store forwarding | `store p,v; load p` | 同一精确 key，中间无 may-alias clobber |
| dominated load CSE | `x=load p; ...; y=load p` | 第一 load 支配第二 load，内存版本相同 |
| dead store elimination | `store p,1; store p,2` | 两次写之间没有可观察 read/call/escape |

### 6.2 为什么名字不同不等于不别名

```c
void f(int a[], int b[]) {
    a[0] = 1;
    // b[0] 可能就是 a[0]
}
```

编译器不能因源码名字 `a`、`b` 不同就假设无别名。它必须使用 `AliasFacts`、精确 `MemoryKey`、调用效果和 MemorySSA-lite；分析不完整时保留原代码。

初始化相关 pass 还负责延迟无必要的 `ZeroInit`、把大清零降成循环、删除可证明冗余的全局零写。详细版见[第 05 章](05-memory-and-interprocedural-optimizations.md)。

## 7. 过程间 pass：用一个小 helper 理解内联

```c
int add1(int x) {
    return x + 1;
}

int main() {
    return add1(2);
}
```

O0 MIR：

```text
call add1(2) -> result
return result
```

O1 MIR：

```text
return 3
```

发生了三步：

1. `small-function-inlining` 把 callee 的 block/local 克隆进 caller；
2. constant folding 把 `2 + 1` 变成 `3`；
3. function DCE 删除从 `main` 已不可达的 `add1`。

过程间 pass 快速对照：

| 类别 | 最小形状 | 作用 |
| --- | --- | --- |
| pure-call CSE | 两次相同参数的纯函数调用 | 复用第一次结果 |
| small inlining | 小型非递归 helper | 删除 call 并暴露标量优化 |
| tail recursion elimination | `return f(n-1);` | 参数更新后回跳，避免新栈帧 |
| bounded recursive inlining | 小型直接自递归 | 只展开受预算限制的层数 |
| function DCE | `main` 不可达函数 | 删除死函数 |

内联不是越多越好：代码体积、调用者 live range、callee-saved 和 spill 可能抵消收益。

## 8. 高级循环 pass：每类只记一个最小形状

下面是概念最小形状，真实 pass 还要求完整图和证明。

### 8.1 LICM：循环不变量外提

```c
while (i < n) {
    t = a + b;      // a、b 在循环内不变
    out[i] = t;
    i = i + 1;
}
```

变成循环前计算一次 `t`。若表达式可能 trap，或 load 会被循环内 store/call 改写，就不能外提。

### 8.2 Loop reduce：地址强度削弱

```c
while (i < n) {
    sum = sum + a[i];
    i = i + 1;
}
```

把每轮 `base + i*4` 变成 cursor 每轮 `+4`。要证明 induction、稳定 base/stride、地址等价和压力可接受。

### 8.3 Simple unroll：精确小循环展开

```c
i = 0;
while (i < 3) {
    s = s + i;
    i = i + 1;
}
```

复制三次 body。必须修复 zero-trip、live-out、exit 和 remainder；当前通用完全展开只接受受限精确小 trip。

### 8.4 State recurrence：状态递推闭式化

```c
while (i < n) {
    x = x + 2;
    i = i + 1;
}
```

数学上 `x_final = x_initial + 2*n`。真实实现只处理受支持状态数、i32 转移、循环边界和可观察结果。

### 8.5 Domain partition：拆分快慢区间

```c
while (i < n) {
    if (i < 4) A(i); else B(i);
    i = i + 1;
}
```

可把前四轮和稳定后半段分开，减少稳态分支。必须保证域不重不漏并保持零次/短循环语义。

### 8.6 Loop-carried forwarding

```c
while (i < n) {
    x = a[i];
    a[i + 1] = x;
    i = i + 1;
}
```

下一轮读取的值可由上一轮临时携带，但必须证明确切迭代距离和无冲突写。

## 9. 特殊形状 pass：看懂目标，不死记实现

特殊 pass 不是按文件名触发，而是按严格 IR 形状触发。

| 类别 | 极简形状 | 想消除什么 | 主要风险 |
| --- | --- | --- | --- |
| bounded power ladder | `n=1 -> x; n=2 -> x*x; n=3 -> x*x*x` | 分支阶梯/重复乘法 | case 覆盖不完整、溢出语义 |
| structural recursion | `f(n)=combine(f(n/2))` | 非尾递归 call/栈帧 | rank 不下降、额外副作用 |
| recursive guard partial inline | 递归入口小 base case | 高频 guard call | 递归增长和参数物化 |
| repeat overwrite | 多轮完整覆盖同一对象 | 除最后一轮外的写 | 中间 read、call、partial cover |
| stencil interior versioning | 邻域访问带边界判断 | interior 每点边界 branch | 域 off-by-one、别名依赖 |
| branch reduction jam | 多 lane 条件归约 | 重复 branch/地址工作 | lane 依赖和压力 |
| unroll and jam | 两层规则独立循环 | loop control、重复 load | remainder、跨 lane dependence、spill |
| branchless reduction | `if (p) sum += v` | 热循环条件 branch | 两臂不能安全投机执行 |
| bitwise digit reduction | 逐 bit shift/mask 递推 | 整个 digit loop | signed/位宽/轮数边界 |

解释特殊优化时固定说四句：

```text
它识别的数学形状是什么？
哪些 CFG/范围/别名/依赖事实证明等价？
它怎样构造 fast path、fallback 或闭式结果？
哪个负例会让它保守拒绝？
```

详细版见[第 07 章](07-specialized-shape-optimizations.md)。

## 10. SSA cleanup：六个 pass 的最短解释

SSA O1 是最多四轮的固定点：

| SSA pass | 最小例子 | 作用 |
| --- | --- | --- |
| trivial phi elimination | `x=phi(a,a)` | 直接用 `a` |
| SCCP | `if (constant)` | 同时传播常量和可执行边 |
| instruction simplify | `x + 0` | 化简纯 SSA rvalue |
| SSA CFG simplify | 常量分支/空跳转块 | 删除不可达块并修 phi |
| global CSE | 支配路径上的相同纯表达式 | 复用旧 SSA value |
| DCE | 无可观察 use 的 SSA 定义 | 删除死 value/phi |

它是标量 SSA，不是 MemorySSA。数组 load/store 不能仅凭 SSA value 名称任意消除。

## 11. LIR cleanup：只清 lowering 噪声

| LIR pass | 最小例子 | 作用 |
| --- | --- | --- |
| block cleanup/copy propagation | `%v2=copy %v1` | 在合法块内替换 copy |
| load-use scheduling | `load; independent; use` | 调整局部次序，暴露更好 lowering |
| dead vreg assignment removal | 定义后无 use | 删除无副作用赋值 |

LIR 不重新做复杂循环和别名优化。它的主要职责是退出 SSA、建立 vreg/frame object，并把低层形状交给 Machine backend。

## 12. Machine lowering：从抽象操作到 RV64GC

以几个最小映射理解：

| LIR 含义 | 可能的 RV64GC 形状 |
| --- | --- |
| 返回常量 3 | `li a0, 3; ret` |
| i32 加法 | `addw`/`addiw` |
| i32 load/store | `lw`/`sw` |
| f32 load/store | `flw`/`fsw` |
| `x * 8` | 可能变成 shift |
| 常量 div/rem | 可能变成精确 shift/magic-number 序列 |
| compare + branch | 可能融合成直接条件分支 |
| call | 参数放 `a*`/`fa*` 或栈，返回值在 `a0`/`fa0` |

后端必须遵守 RV64GC 和 LP64D 风格 ABI，包括整数/浮点寄存器类、caller/callee-saved、固定/隐式 operand、栈对齐和 frame index。

详细 instruction selection 见[第 10 章](10-rv64gc-machine-lowering.md)。

## 13. Machine 优化：为什么 MIR 好看还不够

常见类别：

| 类别 | 极简形状 | 目标 |
| --- | --- | --- |
| producer-copy combine | `t=add; x=copy t` | 让 producer 直接写最终寄存器 |
| compare-branch combine | `t=(x<y); branch t` | 直接比较并分支 |
| loop rotation/layout | header branch + body jump | 改善热 fallthrough，减少回边跳转 |
| invariant constant/address | loop 内反复 materialize | 外提或共享 producer |
| loop cursor | `base + iv*stride` | 用指针递推替代控制 IV 地址链 |
| load-use schedule | `lw; use` | 插入独立工作隐藏依赖延迟 |
| post-RA cleanup | 已分配寄存器上的恒等 copy | 删除最终物理冗余 |

每次机器移动都要检查 RAW、WAR、WAW、内存顺序、call、fixed/implicit register。部分高风险候选会比较真实 GreedyRA 后的 candidate 与 baseline，spill 或成本变差就回滚。

详细版见[第 11 章](11-machine-optimizations.md)。

## 14. GreedyRA 和栈帧：用三个值理解

假设 Machine IR 中有：

```text
v1 = load a
v2 = load b
v3 = add v1, v2
return v3
```

`v1` 和 `v2` 在 `add` 前同时活跃，不能占同一个物理寄存器；`v3` 在两者被消费后可以复用一个已经空闲的寄存器。

GreedyRA 的简化过程：

```text
建立 use/def 和 live interval
-> 按优先级选择 vreg
-> 尝试同寄存器类的可用 physreg
-> 考虑 copy affinity、call crossing、fixed conflict
-> 无法分配时 spill rewrite
-> 插入 reload/store 后重新分析
-> 应用物理寄存器
```

若活跃值过多：

```text
vreg -> frame object
use 前 reload
def 后 store
```

所以“展开后少了 branch”不保证更快：如果同时活跃的 lane 太多，新增 spill/load/store 可能更贵。

分配后，frame finalization 计算局部对象、spill slot、callee-saved、出参区和对齐，最后把 frame index 变成 `sp`/`s0` 相对地址。详细版见[第 12 章](12-register-allocation-and-frame.md)。

## 15. 拿到任意样例时，按这十步走

1. **先确认正确性**：O0/O1 输出是否都正确；错误程序不计性能。
2. **读源语义**：输入、输出、global、数组、循环、call 和可观察行为是什么。
3. **找热点形状**：是热循环、热 call、访存、branch、div/rem，还是 spill？
4. **保存各层输出**：HIR、O0/O1 MIR、SSA、LIR、assembly。
5. **找责任层**：机会在哪一层出现，在哪一层消失或没有被识别？
6. **看 pass 证据**：`--print-pass-stats`、`--dump-before`、`--dump-after`。
7. **先证明合法**：CFG、dominance、loop、alias、range、SCEV、ABI；Unknown 拒绝。
8. **再算收益**：热路径少了什么，又增加了多少 setup、code size、live range 和 spill 风险。
9. **准备三种例子**：positive、legality-negative、pressure/edge。
10. **逐级验证**：focused test -> IR/verifier -> final ASM -> QEMU 信号 -> BOOM v3 结论。

最小诊断命令：

```sh
cargo build

target/debug/compiler case.sy --emit-hir -o /tmp/case.hir
target/debug/compiler case.sy --emit-mir -O1 --verify-mir-each \
  --print-pass-stats --time-passes -o /tmp/case.mir
target/debug/compiler case.sy --emit-ssa -O1 --verify-ssa-each \
  -o /tmp/case.ssa
target/debug/compiler case.sy --emit-lir -O1 --verify-lir \
  -o /tmp/case.lir
target/debug/compiler case.sy -S -O1 --verify-each \
  -o /tmp/case.s
```

如果要隔离单个 pass：

```sh
target/debug/compiler case.sy --emit-mir -O1 \
  --dump-before loop-reduce --dump-after loop-reduce \
  -o /tmp/case-loop-reduce.mir 2>/tmp/case-loop-reduce.log
```

性能纪律和验证阶梯见[第 13 章](13-verification-validation-and-defense.md)。

## 16. 一分钟解释一个 pass 的模板

不要只说“它能优化循环”。按下面七句回答：

```text
1. 入口：它在 pipeline 的什么位置，源码文件是什么？
2. 候选：输入 IR 必须长什么样？
3. 分析：它读取哪些 CFG/支配/循环/别名/范围/活跃性事实？
4. 合法性：为什么所有允许输入上都等价，什么 Unknown 会拒绝？
5. 改写：新增、删除、移动或替换了哪些 block/value/instruction？
6. 成本：热路径省什么，setup、代码体积、live range、spill 风险是什么？
7. 证据：哪个正例、负例、压力例、dump、verifier 和最终汇编证明它？
```

例：`load-store-forwarding`：

> 它在 MIR memory cleanup 中查找精确内存 key 的最近已知值；依赖 AliasFacts 和 MemorySSA-lite 证明同一位置且中间无 may-alias clobber；把后续 load 替换为已有标量值，但保留仍可观察的 store；未知 call、动态重叠或不完整内存分析会拒绝；收益是减少热 load 和依赖延迟，风险是延长值的 live range；用 store-load 正例、插入未知 call 的负例和高压力例，再看最终 `lw` 是否消失。

## 17. 简明版到详细版的跳转表

| 想继续深挖 | 详细章节 |
| --- | --- |
| 怎么读代码、怎么证明优化 | [00](00-reading-and-proof-method.md) |
| CLI、API 和 IR 边界 | [01](01-driver-pipeline-and-ir.md) |
| Lexer、Parser、HIR、MIR builder | [02](02-frontend-hir-mir-lowering.md) |
| CFG、支配、循环、Alias、Range、SCEV、MemorySSA-lite | [03](03-mir-analysis-framework.md) |
| 通用标量、CFG 和初始化规范化 | [04](04-common-scalar-cfg-and-canonicalization.md) |
| 内存和过程间优化 | [05](05-memory-and-interprocedural-optimizations.md) |
| 高级循环优化 | [06](06-advanced-loop-optimizations.md) |
| 特殊形状优化 | [07](07-specialized-shape-optimizations.md) |
| SSA | [08](08-scalar-ssa.md) |
| LIR 和退出 SSA | [09](09-lir-and-out-of-ssa.md) |
| RV64GC lowering | [10](10-rv64gc-machine-lowering.md) |
| Machine 优化 | [11](11-machine-optimizations.md) |
| GreedyRA、spill 和 frame | [12](12-register-allocation-and-frame.md) |
| 验证和性能证据 | [13](13-verification-validation-and-defense.md) |
| Pass 名到源码/测试 | [14](14-pass-source-test-index.md) |
| 答辩问题自测 | [15](15-defense-question-bank.md) |
| 更多跨层真实用例 | [16](16-end-to-end-code-walkthroughs.md) |

建议第一次只读本简明版；第二次选一个 pass 去第 14 章反查源码，再读它所属的详细章节；第三次拿真实样例按第 15 节自己做一次完整证据链。
