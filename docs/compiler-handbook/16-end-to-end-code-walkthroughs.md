# 16. 端到端代码走读

本章用两个仓库内真实用例把前端、HIR、MIR、SSA、LIR、Machine、寄存器分配和最终汇编串起来。目标不是给出性能结论，而是训练答辩时的解释方式：先说从 dump 直接看到什么，再说源码如何实现，最后才说可能的性能影响。

本章所有命令在当前工作树实际运行。临时产物放在 `/tmp/starlight-handbook-walkthroughs`。命令使用的是 `cargo build` 生成的 `target/debug/compiler`。

## 0. 验证命令

先构建编译器：

```sh
cargo build
```

结果：通过，输出为 `Finished dev profile`。

对两个用例分别生成 HIR、MIR、SSA、LIR 和汇编：

```sh
mkdir -p /tmp/starlight-handbook-walkthroughs

target/debug/compiler Test_Cases/functional/94_nested_loops.sy --emit-hir -o /tmp/starlight-handbook-walkthroughs/94_nested_loops.hir
target/debug/compiler Test_Cases/functional/94_nested_loops.sy --emit-mir -o /tmp/starlight-handbook-walkthroughs/94_nested_loops.mir -O1 --verify-mir-each --print-pass-stats --time-passes
target/debug/compiler Test_Cases/functional/94_nested_loops.sy --emit-ssa -o /tmp/starlight-handbook-walkthroughs/94_nested_loops.ssa -O1 --verify-ssa-each
target/debug/compiler Test_Cases/functional/94_nested_loops.sy --emit-lir -o /tmp/starlight-handbook-walkthroughs/94_nested_loops.lir -O1 --verify-lir
STARLIGHT_MACHINE_GREEDY_TRACE=1 STARLIGHT_MACHINE_STAGE_STATS=1 target/debug/compiler Test_Cases/functional/94_nested_loops.sy -S -o /tmp/starlight-handbook-walkthroughs/94_nested_loops.s -O1 --verify-each --print-pass-stats

target/debug/compiler Test_Cases/functional/92_register_alloc.sy --emit-hir -o /tmp/starlight-handbook-walkthroughs/92_register_alloc.hir
target/debug/compiler Test_Cases/functional/92_register_alloc.sy --emit-mir -o /tmp/starlight-handbook-walkthroughs/92_register_alloc.mir -O1 --verify-mir-each --print-pass-stats --time-passes
target/debug/compiler Test_Cases/functional/92_register_alloc.sy --emit-ssa -o /tmp/starlight-handbook-walkthroughs/92_register_alloc.ssa -O1 --verify-ssa-each
target/debug/compiler Test_Cases/functional/92_register_alloc.sy --emit-lir -o /tmp/starlight-handbook-walkthroughs/92_register_alloc.lir -O1 --verify-lir
STARLIGHT_MACHINE_GREEDY_TRACE=1 STARLIGHT_MACHINE_STAGE_STATS=1 target/debug/compiler Test_Cases/functional/92_register_alloc.sy -S -o /tmp/starlight-handbook-walkthroughs/92_register_alloc.s -O1 --verify-each --print-pass-stats
```

结果：全部通过。HIR dump 生成成功；MIR、SSA、LIR verifier 没有错误输出；MIR 与汇编命令输出 pass 统计和 Machine 阶段统计。当前没有一个单独名为“HIR verifier”的生产阶段。

为了观察单个 pass 的改写，还运行了：

```sh
target/debug/compiler Test_Cases/functional/94_nested_loops.sy --emit-mir -o /tmp/starlight-handbook-walkthroughs/94_loop_reduce_after.mir -O1 --verify-mir-each --print-pass-stats --dump-before loop-reduce --dump-after loop-reduce
target/debug/compiler Test_Cases/functional/94_nested_loops.sy --emit-mir -o /tmp/starlight-handbook-walkthroughs/94_licm_after.mir -O1 --verify-mir-each --print-pass-stats --dump-before licm --dump-after licm
target/debug/compiler Test_Cases/functional/92_register_alloc.sy --emit-mir -o /tmp/starlight-handbook-walkthroughs/92_domload_after.mir -O1 --verify-mir-each --print-pass-stats --dump-before dominated-load-cse --dump-after dominated-load-cse
STARLIGHT_MACHINE_GREEDY_TRACE=1 STARLIGHT_MACHINE_GREEDY_STATS=1 STARLIGHT_MACHINE_GREEDY_DUMP=1 STARLIGHT_MACHINE_STAGE_STATS=1 target/debug/compiler Test_Cases/functional/92_register_alloc.sy -S -o /tmp/starlight-handbook-walkthroughs/92_register_alloc.greedy_dump.s -O1 --verify-each --print-pass-stats
```

结果：全部通过。最后一条额外输出 Machine dump、寄存器分配表和 GreedyRA 统计。

相关真实入口：

- `src/lib.rs:34` 到 `src/lib.rs:40`：`compile_to_asm_with_debug` 从 LIR 进入 RISC-V codegen。
- `src/lib.rs:99` 到 `src/lib.rs:133`：MIR 到 SSA，`-O1` 时跑 MIR O1 和 SSA cleanup。
- `src/lib.rs:162` 到 `src/lib.rs:182`：SSA 降 LIR，`-O1` 时跑 LIR cleanup。
- `src/mir/passes/pipeline.rs:9` 到 `src/mir/passes/pipeline.rs:131`：MIR O1 总顺序。
- `src/codegen/riscv/lib.rs:34` 到 `src/codegen/riscv/lib.rs:520`：LIR 到 Machine、Machine 优化、GreedyRA、frame finalization 和 emit。

## 1. 用例一：`94_nested_loops.sy`

### 1.1 源程序形状

直接观察源文件：

```c
int arr1[10][2][3][4][5][6][2];
int arr2[10][2][3][2][4][8][7];
```

该用例有三个嵌套循环函数：

- `loop1(x, y)`：向 `arr1` 写入七维数组，外层界同时受 `x` 和 `y` 约束。
- `loop2()`：向 `arr2` 写入七维数组，所有界都是常量。
- `loop3(h, i, j, k, l, m, n)`：读取 `arr1` 和 `arr2`，每层循环有一个运行时 `break` 上界。

从 HIR dump 直接看到 HIR 保留了类型和数组维度，且 `while` 仍是源级循环：

```text
global var arr1: [i32; 10][2][3][4][5][6][2] = zero
global var arr2: [i32; 10][2][3][2][4][8][7] = zero

while (g: i32 < i32:7: i32): i32
  {
    arr2[a: i32][b: i32][c: i32][d: i32][e: i32][f: i32][g: i32] = ...
    g = (g: i32 + i32:1: i32): i32
  }
```

源码推导：HIR 是 typed tree，不是 CFG。这里能解释“类型检查和数组下标规模已经明确”，但不能解释支配、回边、MemorySSA 或寄存器分配。

### 1.2 MIR CFG 图

MIR dump 中 `loop1`、`loop2`、`loop3` 被小函数内联到 `main`，再由 `function-dead-code-elimination` 删除原函数。pass stats 直接观察：

```text
small-function-inlining
  inlined_calls=3
function-dead-code-elimination
  functions_removed=3
```

最终 MIR 只剩 `main`。CFG 片段如下：

```text
bb61:
  %65 = i32:0
  %143 = addr_of @arr2[copy %59 * 2688]...[copy %65 * 1].i32
  goto bb64
bb64:
  %78 = lt.i32 copy %65, i32:7
  switch copy %78 -> [0: bb69, otherwise: bb70]
bb70:
  %82 = add.i32 copy %81, copy %65
  *%143 = copy %82
  %83 = add.i32 copy %65, i32:1
  %65 = copy %83
  %143 = addr_of *%143[i32:1 * 1].i32
  goto bb64
```

这一段的图结构是：

```text
bb61 preheader
  |
  v
bb64 header/test  -- false --> bb69 exit/latch-to-outer
  |
  | true
  v
bb70 body/latch -- backedge --> bb64
```

支配关系：

- `bb61` 支配 `bb64` 和 `bb70`，所以 `%143` 在整个内层循环内可用。
- `bb64` 支配 `bb70`，并且 `bb70 -> bb64` 是回边，所以 `bb64` 是 natural loop header。
- `bb69` 是从该内层循环离开的出口路径。

循环集合从 pass stats 直接看到：

```text
loop-simplify
  canonical_loops_verified=21
  single_non_goto_latches=7
```

源码对应：`LoopSimplify` 在 MIR O1 早期和后期都运行，位置见 `src/mir/passes/pipeline.rs:34` 到 `src/mir/passes/pipeline.rs:39`、`src/mir/passes/pipeline.rs:89`、`src/mir/passes/pipeline.rs:124` 到 `src/mir/passes/pipeline.rs:130`。

### 1.3 命中的通用优化：内联、CFG、标量清理

直接观察 pass stats：

```text
scalar-canonicalization
  applied=29
  bool_ne_zero=29
  candidates=158
copy-propagation
  applied=37
  candidates=92
dead-temp-elimination
  removed_assignments=30
scalar-cleanup
  child.copy-propagation.changed=1
  child.dead-temp-elimination.changed=1
  child.scalar-canonicalization.changed=1
  child.simplify-cfg.changed=1
```

这说明 `94_nested_loops` 不是只靠高级循环 pass。它先通过通用清理把布尔规范化、复制链和死临时删掉，为后续循环分析制造更稳定的 CFG 与表达式。

数学模型：

- CFG 是有向图 `G = (B, E)`，节点是 basic block，边来自 `goto`、`switch`、`return`。
- copy propagation 维护块内映射 `local -> operand`，在安全使用点把 `copy %x` 替换为已知值。
- dead temporary elimination 根据 use count 和 side-effect 判定删除形如 `%t = pure_expr` 且 `%t` 无后续使用的语句。
- scalar canonicalization 在 i32 的二进制补码环 `Z / 2^32 Z` 上改写等价表达式；不能证明 signed 除法、比较或溢出语义时拒绝。

实现效果：

- `loop1` 中 `a < x && a < y` 被 CFG 拆成两个 `switch`，对应 `bb10 -> bb11/bb12` 和 `bb12 -> bb11/bb14`。
- 多处加法前缀被 LICM 移出更内层循环之前，见下一节。

### 1.4 命中的高级循环优化：LICM

`--dump-before licm` 片段中，`arr1` 内层循环每次迭代都从外层索引重建部分和：

```text
bb66:
  %44 = add.i32 copy %21, copy %22
  %45 = add.i32 copy %44, copy %23
  %46 = add.i32 copy %45, copy %24
  %47 = add.i32 copy %46, copy %25
  %48 = add.i32 copy %47, copy %26
  %49 = add.i32 copy %48, copy %27
  ...
```

`--dump-after licm` 中同一位置变成：

```text
bb57:
  %27 = i32:0
  %48 = add.i32 copy %47, copy %26
  goto bb62
bb66:
  %49 = add.i32 copy %48, copy %27
  ...
```

直接观察统计：

```text
licm
  hoisted_statements=7
```

图改写：

```text
before:
  header -> body computes invariant prefix every iteration -> latch -> header

after:
  preheader/latch predecessor computes invariant prefix once
  header -> body computes only value depending on inner induction -> latch -> header
```

数学模型：

- 对循环 `L`，若语句 `s: x = f(v1, ..., vk)` 的所有输入要么定义在 `L` 外，要么由已经 hoist 的不变语句定义，并且 `s` 无副作用，则 `s` 是 loop invariant。
- 若 `preheader` 支配 `header`，把 `s` 移到 `preheader` 后，所有从 `header` 可达的循环内使用仍被定义支配。
- 这里 `%48 = (((%21 + %22) + %23) + %24 + %25 + %26)` 不依赖内层 `%27`，所以可放到进入 `%27` 循环之前；`%49 = %48 + %27` 必须留在循环体。

源码对应：LICM 作为 `LoopOptimizerPipeline` 的子 pass 运行，顶层位置见 `src/mir/passes/pipeline.rs:70` 到 `src/mir/passes/pipeline.rs:75`。循环优化总管还在 `loop-optimizer` 统计里记录 `child.licm.changed=1`。

### 1.5 命中的高级循环优化：地址强度削减

`loop-reduce` 的源码入口是 `src/mir/passes/loop/address_strength_reduction.rs:31` 到 `src/mir/passes/loop/address_strength_reduction.rs:65`。它请求 CFG、DominatorTree、LoopInfo、SCEV 和 RangeFacts。关键筛选条件在同文件：

- `src/mir/passes/loop/address_strength_reduction.rs:81` 到 `src/mir/passes/loop/address_strength_reduction.rs:87`：只处理 innermost loop。
- `src/mir/passes/loop/address_strength_reduction.rs:105` 到 `src/mir/passes/loop/address_strength_reduction.rs:124`：需要 LoopSimplify form、preheader、支持的 latch。
- `src/mir/passes/loop/address_strength_reduction.rs:125` 到 `src/mir/passes/loop/address_strength_reduction.rs:178`：拒绝循环内 call，收集 induction，并用 range/SCEV 证明最小 trip count。

直接观察 pass stats：

```text
loop-reduce
  candidates_applied=3
  loops_seen=21
  rejected_non_innermost=18
  single_use_cowalk_candidates=3
  streaming_store_candidates_considered=1
  streaming_store_candidates_retained=1
```

这说明 21 个 natural loops 中，18 个因为不是最内层被拒绝，3 个最内层地址候选被改写。

`--dump-before loop-reduce` 的 `arr2` 内层 store 是每次迭代重建完整地址：

```text
bb70:
  %82 = add.i32 copy %81, copy %65
  @arr2[copy %59 * 2688].i32[copy %60 * 1344].i32[copy %61 * 448].i32[copy %62 * 224].i32[copy %63 * 56].i32[copy %64 * 7].i32[copy %65 * 1].i32 = copy %82
  %83 = add.i32 copy %65, i32:1
  %65 = copy %83
  goto bb64
```

`--dump-after loop-reduce` 改成 preheader 初始化指针，latch 更新指针：

```text
bb61:
  %65 = i32:0
  %143 = addr_of @arr2[copy %59 * 2688].i32[copy %60 * 1344].i32[copy %61 * 448].i32[copy %62 * 224].i32[copy %63 * 56].i32[copy %64 * 7].i32[copy %65 * 1].i32
  goto bb64
...
bb70:
  %82 = add.i32 copy %81, copy %65
  *%143 = copy %82
  %83 = add.i32 copy %65, i32:1
  %65 = copy %83
  %143 = addr_of *%143[i32:1 * 1].i32
  goto bb64
```

对 `loop3` 的两个 load 也是同类改写：

```text
bb68:
  %103 = i32:0
  %144 = addr_of @arr1[copy %97 * 1440]...[copy %103 * 1].i32
  %145 = addr_of @arr2[copy %97 * 2688]...[copy %103 * 1].i32
  goto bb71
bb73:
  %120 = add.i32 copy %119, copy *%144
  %121 = add.i32 copy %120, copy *%145
  ...
  %144 = addr_of *%144[i32:1 * 1].i32
  %145 = addr_of *%145[i32:1 * 1].i32
  switch copy %123 -> [0: bb71, otherwise: bb72]
```

数学模型：

- 源地址可写成 `A(i) = Base + scale * (C + i * stride)`。
- 对 innermost induction `i_{n+1} = i_n + 1`，有 `A(i+1) = A(i) + element_size * stride`。
- 改写后在 preheader 建立 `p_0 = A(i_0)`，每次 latch 执行 `p_{n+1} = p_n + element_size * stride`。
- 只要循环内内存顺序不变、指针值不逃逸、所有使用点由新指针定义支配、退出路径不需要原地址表达式的副作用，就保持等价。

图改写：

```text
before:
  header -> body: address = full affine expression of outer indices and inner iv
              memory[address]
              iv = iv + 1
          -> header

after:
  preheader: cursor = full affine expression at first iv
  header -> body: memory[cursor]
              iv = iv + 1
              cursor = cursor + constant_stride
          -> header
```

实现效果：

- MIR 层少了内层每次迭代的完整多维寻址。
- LIR 和 Machine 后端仍可能继续做地址物化、指令选择和寄存器分配；所以这里只能说“IR 机制命中并进入后端”，不能直接说运行更快。

最终汇编中可以看到 `loop1` 的一个内层 store 仍有地址计算：

```text
.L_main_bb67:
  addw a1, a6, a4
  addw a1, a1, s4
  addw t1, a1, s3
  lla a2, .L_starlight_global_12
  li a1, 5760
  mulw a1, s2, a1
  ...
  sw t1, 0(a1)
```

这是一个重要答辩点：MIR pass 命中不等于最终汇编完全消除地址成本。后续 Machine 还有 `loop-invariant`、`loop-cursor`、`global-anchor`、GreedyRA、post-schedule combine 等阶段，最终形态由这些阶段共同决定。

### 1.6 未命中的特殊循环优化

`94_nested_loops` 也暴露了若干高级 pass 的拒绝条件。直接观察：

```text
loop-stencil-interior-versioning
  nests_seen=3
  rejected_control_shape=3
loop-branch-reduction-jam
  nests_seen=3
  rejected_control_shape=3
loop-unroll-and-jam
  nests_seen=3
  rejected_control_shape=4
  rejected_domain=2
  rejected_shape=4
```

解释：

- 用例确实有三个七层循环 nest，所以 `nests_seen=3`。
- 但是它不是 stencil interior 的边界分离形状，也不是 branch reduction jam 的固定 predicate group 形状。
- `loop3` 的每层 `break` 让控制域不是一个简单矩形域；这会影响 unroll-and-jam 的 domain proof。

答辩时要明确：这些 pass 不是没跑，而是跑了并拒绝。拒绝是正确性行为，不是失败。

### 1.7 SSA、LIR、Machine 的连接

SSA dump 中循环 header 有 phi：

```text
bb10:
  $0 = phi %21 [bb9: $58, bb20: $147]
  $59 = lt.i32 $0, $38
  switch $59 -> [0: bb11, otherwise: bb12]
```

数学意义：

- `%21` 是 MIR local，SSA 中每个定义变成版本化 value。
- loop header 的 phi 表示 `a_0 = 0` 或 `a_{n+1} = a_n + 1`。
- 后续 LIR lowering 会把 phi 变成 predecessor edge 上的 copy。

LIR dump 直接保留从 MIR basic block 来的标签：

```text
lb17 ; from bb17:
  %v20 = lt.i32 copy %v21, i32:2
  branch copy %v20 -> [0: lb20, otherwise: lb21]
```

Machine stage stats 说明后端的规模：

```text
machine-stage  main  lower       blocks=96  insts=517  vregs=362  frames=0
machine-stage  main  combine     blocks=96  insts=440  vregs=362  frames=0
machine-stage  main  greedy-ra   blocks=96  insts=435  vregs=364  frames=1
machine-stage  main  emit        blocks=96  insts=414  vregs=364  frames=1
```

当前输出中 `frames=1` 来自 GreedyRA spill rewrite 创建的一个 spill frame object；但本章没有跑 target runtime，所以不能声明收益。

## 2. 用例二：`92_register_alloc.sy`

### 2.1 源程序形状

这个用例定义 32 个全局标量，并在一个长表达式函数中读取它们：

```text
global var a1: i32 = i32:1
...
global var a32: i32 = i32:16
```

HIR 中 `func` 有大量局部变量和长链式加减：

```text
d1 = ((i32:1: i32 + c1: i32): i32 + a1: i32): i32
...
return (((... + k4: i32): i32 + a1: i32): i32 - a2: i32) ...
```

直接观察 MIR pass stats：

```text
small-function-inlining
  inlined_calls=1
function-dead-code-elimination
  functions_removed=1
dead-store-elimination
  stores_removed=8
dominated-load-cse
  eligible_versions=32
  load_reuses=32
  loads_materialized=32
```

所以这个用例适合解释“前端长表达式怎样转成很多活跃值，MIR memory CSE 怎样增加临时值，最后寄存器分配怎样处理压力”。

### 2.2 `dominated-load-cse` 的内存图改写

`dominated-load-cse` 的源码入口在 `src/mir/passes/memory/dominated_load_cse.rs:64` 到 `src/mir/passes/memory/dominated_load_cse.rs:95`。它请求 dominance、loop 和 MemorySSA 相关分析。核心数据结构：

- `LoadKey { memory, stamp }`，见 `src/mir/passes/memory/dominated_load_cse.rs:29` 到 `src/mir/passes/memory/dominated_load_cse.rs:33`。
- `LoadAvailability` 记录已物化 local，见 `src/mir/passes/memory/dominated_load_cse.rs:35` 到 `src/mir/passes/memory/dominated_load_cse.rs:39`。
- `RewriteStats` 记录 `eligible_versions`、`loads_materialized`、`load_reuses`，见 `src/mir/passes/memory/dominated_load_cse.rs:41` 到 `src/mir/passes/memory/dominated_load_cse.rs:46`。

直接观察 `--dump-before dominated-load-cse`：

```text
bb5:
  %51 = add.i32 i32:1, copy %11
  %52 = add.i32 copy %51, copy @a1
  %15 = copy %52
  %53 = add.i32 i32:2, copy %12
  %54 = add.i32 copy %53, copy @a2
```

直接观察 `--dump-after dominated-load-cse`：

```text
bb5:
  %51 = add.i32 i32:1, copy %11
  %257 = copy @a1
  %52 = add.i32 copy %51, copy %257
  %15 = copy %52
  %53 = add.i32 i32:2, copy %12
  %258 = copy @a2
  %54 = add.i32 copy %53, copy %258
```

图模型：

```text
dominator tree:
  bb1
   |
  bb2
   |
  bb3
   |
  bb4
   |
  bb5

memory version graph:
  Entry(@a1) -- no clobber --> use copy @a1
```

数学模型：

- 对每次 load 建 key `K = (MemoryKey, MemoryStamp)`。
- 如果在支配树路径上已经有同一个 `K` 的可用值 `v`，并且 MemorySSA 没有发现中间 clobber，则后续 load 可以改写为 `copy v`。
- 第一次遇到可重用 load 时会物化为临时 local，例如 `%257 = copy @a1`；后续等价 load 使用 `%257`。

实现效果：

- MIR 从“每个表达式位置直接读全局”变成“全局读先物化成 local，再复用 local”。
- LIR 中这些值带上 `dom.load.cse` 名称：

```text
%v7: i32 ; temp dom.load.cse
%v10: i32 ; temp dom.load.cse
...
%v6 = add.i32 i32:1, copy %v2
%v7 = copy @a1
%v8 = add.i32 copy %v6, copy %v7
```

注意：这减少了重复 load 的 IR 表达，但也延长了某些值的 live range。后面 GreedyRA 的 spill 结果正好说明“memory CSE 和寄存器压力必须一起解释”。

### 2.3 LIR 图和 live range 压力

LIR 中 `frame_objects:` 为空：

```text
lir fn main() -> i32 {
  vregs:
    %v0: i32 ; temp
    ...
    %v172: i32 ; temp
  frame_objects:
```

这表示 LIR 层还没有真实栈帧对象。LIR 是虚拟寄存器图：

- 节点：`%v0` 到 `%v172` 等 virtual registers。
- 边：def-use 关系和 control-flow 边。
- 调用节点：`call getint()`、`call putint()`，它们会在 Machine lowering 后带上 ABI 隐式 clobber。

进入 Machine pipeline 后，stage stats 直接观察：

```text
machine-stage  main  lower         blocks=8  insts=393  vregs=372  frames=0
machine-stage  main  combine       blocks=8  insts=226  vregs=372  frames=0
machine-stage  main  global-anchor blocks=8  insts=195  vregs=373  frames=0
```

说明 LIR 降 Machine 时扩展出更多 vreg，producer-copy combine 把 393 条 Machine 指令压到 226 条，global-anchor 又减少到 195 条并增加一个 vreg。

### 2.4 Machine liveness 的数学模型

Machine liveness 源码在 `src/codegen/riscv/machine/liveness.rs`：

- `MachineBlockLiveness` 保存 `uses`、`defs`、`live_in`、`live_out`，见 `src/codegen/riscv/machine/liveness.rs:61` 到 `src/codegen/riscv/machine/liveness.rs:68`。
- `MachineLiveInterval` 保存 `segments`、`uses`、`defs`、`crosses_call`，见 `src/codegen/riscv/machine/liveness.rs:70` 到 `src/codegen/riscv/machine/liveness.rs:84`。
- 求解方程在 `src/codegen/riscv/machine/liveness.rs:260` 到 `src/codegen/riscv/machine/liveness.rs:287`。

方程是经典 backwards data-flow：

```text
live_out[B] = union(live_in[S] for S in successors[B])
live_in[B]  = uses[B] union (live_out[B] - defs[B])
```

实现使用 bitset 迭代到 fixed point。随后 `LiveIntervalBuilder` 把 block liveness 和 slot index 转成 live interval。slot index 把 use 放在 early slot，把 def 放在 late slot，这样二地址指令和固定寄存器约束不会被错误压缩。

对 `92_register_alloc`，Machine trace 直接观察：

```text
machine-greedy-trace  main  liveness          blocks=8  insts=195  vregs=373
machine-greedy-trace  main  block-frequency   blocks=8  insts=195  vregs=373
machine-greedy-trace  main  copy-affinity     blocks=8  insts=195  vregs=373
machine-greedy-trace  main  allocation-matrix blocks=8  insts=195  vregs=373
machine-greedy-trace  main  queue             blocks=8  insts=195  vregs=373
```

也就是说寄存器分配前先建立了：

- live interval 集合；
- 估计块频率；
- copy affinity；
- allocation matrix；
- 按优先级排列的分配队列。

### 2.5 GreedyRA 分配与 spill rewrite

GreedyRA 源码在 `src/codegen/riscv/machine/regalloc.rs`：

- 配置：`max_eviction_cascade=8`、`max_spill_rewrite_rounds=4`，见 `src/codegen/riscv/machine/regalloc.rs:13` 到 `src/codegen/riscv/machine/regalloc.rs:32`。
- spill priority 输入：weighted access、access count、segment count、interval length、crosses_call，见 `src/codegen/riscv/machine/regalloc.rs:92` 到 `src/codegen/riscv/machine/regalloc.rs:147`。
- 主流程：coalesce、allocate_without_rewrite、rewrite spills，再重新分配，见 `src/codegen/riscv/machine/regalloc.rs:179` 到 `src/codegen/riscv/machine/regalloc.rs:219`。

直接观察 trace：

下面截取的是最终采用的 `greedy-ra` 阶段相关 trace；同一命令还可能输出 global-address candidate 的事务性 RA trace，最终以 `machine-stage main greedy-ra` 和 `machine-greedy` 为准。

```text
machine-greedy-trace  main  allocate-initial       blocks=8  insts=195  vregs=373
machine-greedy-trace  main  rewrite-spills         blocks=8  insts=330  vregs=508
machine-greedy-trace  main  allocate-after-rewrite blocks=8  insts=330  vregs=508
machine-greedy-trace  main  rewrite-spills         blocks=8  insts=336  vregs=514
machine-greedy-trace  main  allocate-after-rewrite blocks=8  insts=336  vregs=514
machine-stage         main  greedy-ra              blocks=8  insts=336  vregs=514  frames=47
machine-greedy        main  allocated=268  spilled=0  rewrites=2  reloads=94  stores=47
```

解释：

- 初次分配时仍有不能放入物理寄存器的 interval。
- `rewrite-spills` 把 spilled vreg 的 def/use 改成 `pseudo.spill.store` 和 `pseudo.spill.load`，并为每次 reload 或 spill def 创建新的短 live range。
- 经过两轮 rewrite 后，最终 `spilled=0`，即没有未处理的 spill interval 留给 emit。
- `frames=47` 对应 47 个 spill frame object。

spill rewrite 的源码在 `src/codegen/riscv/machine/spill.rs:16` 到 `src/codegen/riscv/machine/spill.rs:65`。关键改写在 `src/codegen/riscv/machine/spill.rs:103` 到 `src/codegen/riscv/machine/spill.rs:135`：

- use operand：前插 `pseudo.spill.load reload, fi#slot`，当前指令使用 reload vreg。
- def operand：当前指令改写到新的 `spill_def` vreg，后插 `pseudo.spill.store spill_def, fi#slot`。

Machine dump 直接观察：

```text
fi#0: bytes=4, align=4 spill_v2
fi#1: bytes=4, align=4 spill_v3
...
fi#46: bytes=4, align=4 spill_v98

bb1:
  addiw %1, %0, 18
  pseudo.call sym#0 ; implicit use=[] def=[ra,t0,t1,t2,t3,t4,t5,t6,a0,a1,a2,a3,a4,a5,a6,a7,...]
  pseudo.copy %373, a0
  pseudo.spill.store %373, fi#0
```

这里的 live interval 图可以这样解释：

```text
before rewrite:
  long interval %v2 crosses many expression nodes and calls
  long interval %v3 crosses many expression nodes and calls
  many dom.load.cse temporaries overlap

after rewrite:
  %v2 -> fi#0 stack slot
  use sites get short reload intervals: reload_v2
  def sites get short spill_def intervals: spill_def_v2
  allocation graph has more nodes, but each new node covers shorter slot range
```

冲突图模型：

- 每个 live interval 是一个节点。
- 如果两个 interval 的 segments 在同一时间 slot 重叠，并且寄存器类别相同，则它们之间有干涉边。
- GreedyRA 从优先队列取节点，查询 allocation matrix 中可用物理寄存器；若没有可用寄存器，就尝试 eviction；超过 cascade 或无法合法 evict，就 spill。

这个用例最终没有“未分配 spill”，但有真实栈流量。

### 2.6 frame finalization 和最终 RV64GC 汇编

frame layout 源码在 `src/codegen/riscv/machine/frame.rs`：

- `layout_machine_frame` 为 callee-saved regs 和 frame objects 分配 offset，见 `src/codegen/riscv/machine/frame.rs:56` 到 `src/codegen/riscv/machine/frame.rs:85`。
- `finalize_machine_frame_operands` 把可编码的 frame index 变成 `s0` 相对 offset，见 `src/codegen/riscv/machine/frame.rs:87` 到 `src/codegen/riscv/machine/frame.rs:121`。

最终汇编开头：

```text
main:
  addi sp, sp, -304
  sd ra, 296(sp)
  sd s0, 288(sp)
  addi s0, sp, 304
  sd s2, -24(s0)
  sd s10, -32(s0)
  ...
```

最终汇编中间有大量 stack load/store：

```text
call getint
sw a0, -108(s0)
...
lw a0, -124(s0)
...
lw a0, -292(s0)
```

最终汇编结尾：

```text
mv a0, s1
call putint
mv a0, s1
ld s2, -24(s0)
...
ld ra, -8(s0)
ld s0, -16(s0)
addi sp, sp, 304
ret
```

源码推导：

- `sd ra` 和 callee-saved `s*` 保存来自 RISC-V 调用约定。
- 运行时调用 `getint`、`putint` 会 clobber caller-saved regs；Machine call pseudo 的 implicit defs 明确列出 `ra,t0..t6,a0..a7,ft0..fa7...`。
- 因为长表达式让多个值跨调用或跨长链使用，GreedyRA 更倾向于把低优先级长 interval 放入 stack slot。

直接观察和推导边界：

- 直接观察：最终 frame size 是 304 字节，汇编第一条是 `addi sp, sp, -304`。
- 直接观察：GreedyRA 统计是 `rewrites=2`、`reloads=94`、`stores=47`、`spilled=0`。
- 源码推导：这些 load/store 来自 `rewrite_machine_spills` 插入的 pseudo spill load/store，再由 frame finalization 和 emit 降成 `lw`/`sw`。
- 性能推测：这些栈访问通常是不利信号，但本章没有 BOOM v3 或重复 runtime 数据，所以不能声明“这个用例因此变慢多少”。

## 3. 两个用例的答辩要点

### 3.1 解释 `94_nested_loops`

可以按这个顺序说：

1. HIR 证明了数组维度、类型和七层循环结构还在。
2. MIR O1 先内联三个小函数，所以最终主要分析 `main`。
3. CFG 中每个 while 变成 header/test、body/latch、exit 的图；`loop-simplify` 验证 21 个 canonical loops。
4. LICM 把不依赖 innermost induction 的加法前缀移到循环外。
5. `loop-reduce` 对 3 个 innermost 地址候选建立 cursor，把 `A(i)` 改成 `p`，把 `A(i+1)` 改成 `p + stride`。
6. stencil、branch jam、unroll-and-jam 没有命中，拒绝原因是 control shape 或 domain 不满足。
7. SSA 用 phi 表达循环变量版本，LIR 用 virtual registers 和 branch 表达低层 CFG，Machine 后端再做 target-specific combines 和 GreedyRA。

一句话版本：

```text
这个用例主要展示自然循环、支配和地址递推。真正命中的高级循环优化是 LICM 与 loop-reduce；其他特殊循环 pass 被正确拒绝。
```

### 3.2 解释 `92_register_alloc`

可以按这个顺序说：

1. HIR 证明它是长表达式和大量全局标量读取。
2. MIR dominated-load-cse 把 32 个全局标量读物化成 `dom.load.cse` local，并复用同 MemorySSA stamp 的值。
3. LIR 还没有 frame object，但已有大量 vreg。
4. Machine lowering 和 combine 把 LIR 转成 Machine IR，带上调用的 implicit clobber 和物理寄存器类别。
5. Liveness 解 `live_in/live_out` 方程，再构造 live interval。
6. GreedyRA 初次分配失败后做两轮 spill rewrite，最终没有残留 spill interval，但产生 47 个 frame object、94 次 reload 和 47 次 store。
7. frame finalization 把 frame index 降成 `s0` 相对 offset，最终汇编出现 304 字节栈帧。

一句话版本：

```text
这个用例主要展示长 live range 和调用 clobber 如何造成寄存器压力；GreedyRA 通过 spill rewrite 为无法分配的值建立 stack slot，并在每个 use/def 周围创建短生命周期的 reload/spill 临时值，最终保证所有 Machine vreg 都有物理寄存器或已转成栈访问。这是逐 use/def 的溢出改写，不是通用 live-range splitting。
```

## 4. 不要在答辩中越界声称

本章能证明：

- 编译路径真实经过 HIR、MIR O1、SSA、LIR、Machine、GreedyRA 和 emit。
- `94_nested_loops` 的 LICM 与 `loop-reduce` 有真实命中，且 dump 能看到图改写。
- `94_nested_loops` 的若干特殊循环 pass 被真实拒绝。
- `92_register_alloc` 的 dominated-load-cse、Machine liveness、GreedyRA spill rewrite 和 frame lowering 都有真实证据。

本章不能证明：

- 某个 pass 在 BOOM v3 上带来具体百分比提升。
- MIR 指令数减少一定等于最终运行更快。
- `92_register_alloc` 的栈访问一定是 regression；它也可能是为了保证正确分配所必须付出的成本。

如果评委追问性能收益，应回答：

```text
这里的证据是机制证据，不是 benchmark 证据。要声明性能收益，需要固定 baseline/candidate、运行 BOOM v3 或比赛等价 runner、报告重复次数和噪声，并比较最终汇编中 saved work 与 spill/frame 等 offset cost。
```
