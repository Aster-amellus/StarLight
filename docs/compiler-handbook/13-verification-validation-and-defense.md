# 验证、性能证据与答辩方法

“代码能编译”只能证明 Rust 编译器接受了源码；“测试通过”也不自动证明某个优化对所有输入正确。StarLight 的证据链由结构 verifier、定向单元测试、端到端功能测试、IR/汇编机制证据和目标机性能证据共同组成。本章给出可复现的检查顺序，以及面对评委时怎样从结论追到代码。

## 1. 五种不同问题需要五种证据

| 问题 | 合适证据 | 不足以单独证明什么 |
| --- | --- | --- |
| Rust 代码是否可构建 | `cargo fmt --check`、`cargo test` | 优化数学是否正确、性能是否提升 |
| 中间表示是否满足结构不变量 | MIR/SSA/LIR/Machine verifier | 变换前后完整语义等价、性能收益 |
| 候选与拒绝条件是否按设计实现 | 正例、负例、边界例单元测试 | 未覆盖输入上的普遍正确性 |
| 最终程序行为是否正确 | functional/h_functional 的编译、链接、运行和输出比较 | BOOM v3 性能一定更好 |
| 优化是否有真实收益 | 固定二进制/输入/工具链的目标机重复测量 | 未测试样例上一定收益 |

答辩时应明确证据层次。例如：“verifier 通过”表示图结构仍合法，不等于“别名证明一定正确”；别名正确性来自分析定义、pass guard、反例测试和端到端执行共同支持。

## 2. 各层 verifier 的准确能力

### 2.1 MIR verifier

入口：[`src/mir/verify.rs`](../../src/mir/verify.rs)。

主要检查：

- program/function/entry/basic block/local/symbol ID 有效；
- 每块 terminator 的 target 有效；
- operand、rvalue、place、statement 类型一致；
- call 参数与签名、destination 与返回类型一致；
- return 与函数返回类型一致；
- index、pointer 和 object 结构合法。

它允许 local 多次定义，因为普通 MIR 不是静态单赋值。它不验证 alias、range、循环迭代次数或 pass 的代数等价式。

`--verify-mir-each` 在初始 MIR 和每个实际运行的 MIR pass 后调用 verifier。若失败，错误附带 `after pass <name>`，见 [`src/mir/pass_manager.rs:659`](../../src/mir/pass_manager.rs#L659)。

### 2.2 标量 SSA verifier

入口：[`src/mir/ssa/verify.rs`](../../src/mir/ssa/verify.rs)。

普通模式检查：

- value 恰有一个合法定义；
- phi incoming 与 CFG predecessor 对应；
- 定义支配使用；
- 同块定义严格早于普通使用；
- call terminator result 的特殊定义位置。

循环闭合模式额外要求循环内定义只能经 dedicated exit 的 `LoopExit` phi 出循环。

它仍不是 Memory SSA verifier，不验证 load/store 的别名关系。`--verify-ssa-each` 在 SSA 构造后、每个 SSA child pass 后和 O1 结束后运行循环闭合检查；进入 LIR 前销毁循环闭合边界后只运行普通检查。

### 2.3 LIR verifier

入口：[`src/lir/verify.rs`](../../src/lir/verify.rs)。

它主要检查 entry、block target、vreg、frame object、global、symbol 和嵌套 place 引用有效。它当前不重建定义—使用关系，不检查定义支配使用、call 完整类型、reachability 或内存别名。

`--verify-lir` 在 SSA-to-LIR 后和整个 LIR cleanup 后各运行一次；没有逐 LIR pass verifier。

### 2.4 Machine verifier

入口：[`src/codegen/riscv/machine/verify.rs`](../../src/codegen/riscv/machine/verify.rs)。

它主要检查 opcode 对应的操作数数量/种类、寄存器类别、立即数范围、block/frame ID 和伪指令形状。它不是完整的寄存器分配冲突验证器，也不重算 use-before-def 或 dominance。

寄存器分配合法性主要由 `MachineAllocationMatrix` 的逐候选检查建立；残留虚拟寄存器最终由 emitter 拒绝。不能把 `verify-after-ra` 说成独立证明了完整分配正确性。

## 3. 单元测试地图

| 测试文件 | 核心范围 |
| --- | --- |
| `tests/basic.rs` | CLI/library 端到端汇编、基础调用、数组、浮点和全局数据 |
| `tests/hir.rs` | symbol、shadowing、cast、initializer、runtime 和 HIR 诊断 |
| `tests/mir.rs` | MIR lowering、verifier、pass manager、流水线顺序与缓存失效 |
| `tests/mir_analysis.rs` | CFG、支配、循环、alias、range、SCEV、affine、MemorySsaLite |
| `tests/mir_passes.rs` | 通用 MIR pass |
| `tests/mir_state_recurrence.rs`、`tests/mir_stencil_interior.rs`、`tests/mir_unroll_and_jam.rs` 等 | 各类循环、递归、内存和特殊 pass 的正负例 |
| `tests/ssa.rs` | SSA 构造、循环闭合、六个 cleanup pass 和 verifier |
| `tests/lir.rs` | out-of-SSA、LIR cleanup、明确禁止的旧地址提升行为 |
| `tests/machine_liveness.rs` | 两地址机器指令的活跃性 |
| `tests/mir_riscv.rs` | LIR-to-Machine、ABI、机器优化、GreedyRA、frame、emit |

完整本地基线：

```sh
cargo fmt --check
cargo test
```

改动只涉及某一层时，先运行最窄测试以缩短反馈：

```sh
cargo test --test mir_analysis
cargo test --test ssa
cargo test --test lir
cargo test --test mir_riscv
```

最终仍应回到全量 `cargo test`。定向测试通过只能证明局部，不能发现跨层接口回归。

## 4. 一个 pass 至少需要三类用例

### 4.1 正例

构造最小满足所有条件的输入，断言：

- pass counter 表明候选被应用；
- dump 中出现预期图/表达式；
- 被消除的动态工作确实不再存在；
- verifier 通过；
- 如可执行，输出正确。

### 4.2 拒绝例

每个关键合法性边界至少一个反例，例如：

- unknown alias；
- 循环中有 call 或额外 store；
- 多 latch、侧入口、非 dedicated exit；
- 非单位步长、可能溢出或未知 trip count；
- affine solver 返回 Unknown；
- live range/pressure 超过收益门；
- Machine CFG 两种后继模型不一致。

拒绝例不仅断言“输出仍正确”，还应断言优化没有发生或相应 reject counter 增加。否则 pass 即使错误地接受又碰巧得到相同小输入结果，测试也可能漏掉。

### 4.3 边界和压力例

覆盖硬上限和极值：

- `i32::MIN`、`-1`、0、正负除数；
- shift 0/31/32；
- 空循环、零次和一次迭代；
- 最大允许块、变量、约束、搜索节点；
- 刚好位于 12 位立即数内外的 offset；
- 跨 call 活跃值；
- 寄存器刚好够用和刚好溢出；
- 条件/跳转刚好位于长分支阈值内外。

数学变换还可在内部 test 中对完整小域或固定种子的随机域比较原公式和目标公式。例如动态除数 reciprocal 变换应覆盖除零、`INT_MIN / -1` 和随机 `i32`。

## 5. MIR pass 定位工具

### 5.1 前后 dump

```sh
target/debug/compiler input.sy --emit-mir -o /tmp/final.mir -O1 \
  --dump-before pass-name \
  --dump-after pass-name \
  --verify-mir-each
```

`pass-name` 与 `PassInfo.name` 匹配，也可匹配声明的 legacy name；`*` 匹配全部 pass。输出写 stderr，便于用重定向保存：

```sh
target/debug/compiler input.sy --emit-mir -o /tmp/final.mir -O1 \
  --dump-before '*' --dump-after '*' 2>/tmp/mir-trace.txt
```

大输入上全量 dump 很大，通常先用 stats 找到实际改动的 pass，再只 dump 该名称。

### 5.2 pass stats

```sh
target/debug/compiler input.sy --emit-mir -o /tmp/final.mir -O1 \
  --print-pass-stats --time-passes 2>/tmp/pass.stats
```

输出包括每次运行和该次新增 counter。常见 counter 可分为：

- `candidates_seen`、`loops_seen`：扫描到了什么；
- `rewrites`、`loads_removed` 等：实际机制；
- `rejected_*`：合法性、能力或收益拒绝；
- `rounds`：bounded fixed point 执行轮数。

counter 是代码路径证据，不是运行时性能。`rewrites=1` 只证明触发一次，不能说明热点执行次数或目标机收益。

### 5.3 顶层 pass 二分

`STARLIGHT_MIR_MAX_PASSES=N` 只运行 O1 顶层 pass vector 的前 `N` 项：

```sh
STARLIGHT_MIR_MAX_PASSES=12 \
  target/debug/compiler input.sy -S -o /tmp/prefix.s -O1 --verify-each
```

实现按 top-level `enumerate()` 截断，见 [`src/mir/pass_manager.rs:596`](../../src/mir/pass_manager.rs#L596)。`loop-optimizer` 和 `scalar-cleanup` 是嵌套 pipeline；一次顶层计数可能包含多个 child pass。因此二分找到 `loop-optimizer` 后，还需看 child stats、disable env 或源码顺序，不能把顶层索引当成每个 child 的编号。

### 5.4 单 pass 禁用

具有 `PassInfo::disabled_by` 的 pass 可通过对应 `STARLIGHT_DISABLE_*` 环境变量做 A/B。例：

```sh
target/debug/compiler input.sy -S -o /tmp/with.s -O1

STARLIGHT_DISABLE_LICM=1 \
  target/debug/compiler input.sy -S -o /tmp/without.s -O1
```

这种环境变量是诊断开关，不是备用生产流水线。比较时必须保证除该开关外编译器、输入、其他环境和工具链完全一致。

## 6. Machine 后端诊断

Machine 没有 CLI dump flag，但提供标准错误环境变量：

| 环境变量 | 观察内容 |
| --- | --- |
| `STARLIGHT_MACHINE_STAGE_STATS=1` | 每个后端阶段耗时和 IR 规模 |
| `STARLIGHT_MACHINE_COMBINE_STATS=1` | producer-copy、分支旋转、物理 combine |
| `STARLIGHT_MACHINE_LOOP_STATS=1` | 循环常量、动态除数、游标候选/拒绝/回滚 |
| `STARLIGHT_MACHINE_SCHEDULE_STATS=1` | pre/post-RA load scheduling |
| `STARLIGHT_MACHINE_GLOBAL_ANCHOR_STATS=1` | 全局地址候选、估算收益和 RA 回滚 |
| `STARLIGHT_MACHINE_GREEDY_TRACE=1` | GreedyRA 阶段耗时轨迹 |
| `STARLIGHT_MACHINE_GREEDY_DUMP=1` | 溢出重写后的 Machine IR 和最终映射 |
| `STARLIGHT_MACHINE_GREEDY_STATS=1` | 分配、spill/reload/store、改写轮和保存寄存器压缩 |

示例：

```sh
STARLIGHT_MACHINE_STAGE_STATS=1 \
STARLIGHT_MACHINE_LOOP_STATS=1 \
STARLIGHT_MACHINE_GREEDY_STATS=1 \
  target/debug/compiler input.sy -S -o /tmp/input.s -O1 2>/tmp/machine.stats
```

事务式机器优化可能先改写，随后因真实寄存器分配代价恢复 baseline。必须同时看 `candidate/rewrites` 和 `rolled_back`，不能看到匹配 counter 就断言最终汇编保留了变换。

## 7. 从 IR 机制追到最终汇编

一个合格的性能解释至少建立下面的因果链：

```text
源代码热点
  -> MIR/SSA 中的具体冗余或循环状态
  -> pass candidate 和合法性事实
  -> 图/表达式改写
  -> LIR/Machine 中减少或新增的工作
  -> GreedyRA 是否增加 spill、callee-saved 或 frame
  -> 最终 RV64GC 指令和对象 section
  -> BOOM v3 的重复运行结果
```

若链条在中间断开，应停止更强结论。例如：MIR 删除一条地址表达式，但 Machine 可能本来就能折成 load offset；这时不能把 MIR statement 减少直接换算成两条 RV64GC 指令收益。

常用静态检查：

```sh
source scripts/riscv-env.sh

"$RISCV_GCC" -B "$RISCV_BINUTILS_DIR/" \
  -c -march="$RISCV_MARCH" -mabi="$RISCV_MABI" \
  /tmp/input.s -o /tmp/input.o

"$RISCV_SIZE" -A /tmp/input.o
"$RISCV_NM" -S --size-sort /tmp/input.o
"$RISCV_OBJDUMP" -dr /tmp/input.o
```

对象文件比汇编文本更接近真实成本：一条 pseudo 可能展开成多条指令，也可能由 assembler 压缩编码。

## 8. 端到端功能验证

轻量 CLI smoke：

```sh
target/debug/compiler Test_Cases/functional/00_main.sy \
  -S -o /tmp/00_main.s -O1 --verify-each
```

Docker functional：

```sh
STARLIGHT_DOCKER_BUILD=0 \
  scripts/docker-test.sh functional \
  Test_Cases/functional \
  temp_result/docker-functional-impl

STARLIGHT_DOCKER_BUILD=0 \
  scripts/docker-test.sh functional \
  Test_Cases/h_functional \
  temp_result/docker-hfunctional-impl
```

这些脚本执行编译、链接、RISC-V 运行和输出比较。输出目录应使用新路径，避免覆盖旧证据。任何 compile/link/runtime/output mismatch 都是 correctness failure；性能再好也不能准入。

## 9. 优化准入报告

在写优化代码前记录八项：

1. **目标指标**：例如 BOOM v3 周期、某热点函数动态指令或某类 spill traffic；
2. **基线命令与结果**：编译器 SHA、dirty 状态、输入、工具链、重复次数、统计值；
3. **热路径证据**：profile、汇编计数或可解释的动态执行结构；
4. **成本模型**：原成本、候选成本、代码体积和寄存器压力；
5. **理论上限**：即使完全消除目标成本，整程序最多改善多少；
6. **正确性风险**：alias、overflow、FP、exit、call、ABI、pressure；
7. **benchmark protocol**：机器、输入、warmup、runs、汇总统计和置信区间；
8. **中止条件**：预期收益低于噪声、代码不在热点、功能失败或资源预算超限。

一个简单的上限估计：若热点占总时间比例为 \(p\)，局部部分最多加速 \(s\)，则整程序上界遵循 Amdahl 形式：

\[
Speedup_{total}\le\frac{1}{(1-p)+p/s}.
\]

当 \(p\) 很小时，即使局部完全消失也不值得承担复杂图改写风险。

仓库的 [`scripts/check-optimization-artifacts.py`](../../scripts/check-optimization-artifacts.py) 能检查 text/rodata、工作预算、spill 和实际机制；[`scripts/check-optimization-admission.py`](../../scripts/check-optimization-admission.py) 检查冻结证据和准入 ledger。这些脚本服务严肃性能验收，不替代 pass 单元测试。

## 10. 性能实验的最小纪律

### 10.1 冻结变量

记录并固定：

- source commit 和 dirty diff；
- compiler binary hash；
- input file hash；
- `rv64gc`/`lp64d` 和工具链 hash；
- 优化环境变量；
- 目标机 bitstream/频率/运行环境；
- warmup、run count、timeout 和汇总方法。

### 10.2 基线与候选对称

两者必须经历相同：

- instruction scheduling；
- verifier；
- GreedyRA；
- frame finalization；
- assembler/linker；
- 输入和运行次数。

机器级事务门正是遵循这条原则：candidate 与 baseline 在相同下游阶段比较。外部 benchmark 也必须如此。

### 10.3 噪声与结论

QEMU 时间适合快速发现数量级变化和错误，不是 BOOM v3 的最终裁决。若改善与重复运行波动同量级，应报告“无显著证据”而不是挑最好一次。

应同时记录点估计、spread 或置信区间。优化准入阈值必须在看到 candidate 结果前确定，避免事后移动标准。

## 11. 现场答辩的源码追踪模板

评委点名一个 pass 时，可以按以下顺序打开代码：

1. `PassInfo`：稳定名称和 disable env；
2. `pipeline.rs` 或 `loop_group.rs`：真实顺序；
3. `analysis_usage`：请求哪些缓存分析；
4. candidate matcher：结构和语义 guard；
5. reject enum/counter：能力与收益边界；
6. plan/descriptor：改写前保存了什么；
7. apply/rewrite：实际新增、删除、重定向；
8. `ChangeSet`：哪些事实失效；
9. tests：正例、负例、压力例；
10. dump/stats/final asm：机制证据。

回答结构建议：

```text
它在 [阶段] 运行，输入是 [图/IR]。
它识别 [形状]，依赖 [分析事实]，并在 [关键反例] 下拒绝。
数学上原区域计算 [F]，候选计算 [F']，在 [前置条件] 下相等。
实现把 [旧节点/边/语句] 改为 [新结构]，并报告 [ChangeSet]。
收益来自减少 [动态成本]，代价是 [代码/压力]，由 [收益门/RA回滚] 控制。
源码入口是 [path]，正例/拒绝例是 [test]，可用 [command] 复现。
```

## 12. 不应作出的过强表述

- “用了 Memory SSA，所以所有 load/store 都能安全重排。”错误；当前是 `MemorySsaLite`，具体 pass 仍需 alias 和 clobber guard。
- “SSA verifier 通过，所以内存语义正确。”错误；标量 SSA verifier 不证明 Memory SSA。
- “LIR 有地址提升。”错误；当前生产 cleanup 没有。
- “寄存器分配是图着色。”不准确；主流程是优先级贪心加 allocation matrix，只有保存寄存器压缩子问题使用 DSATUR。
- “没有 spill 就一定更快。”错误；callee-saved、frame、live range、调度和指令数仍可能回退。
- “汇编少一行就是少一条指令。”错误；pseudo、长偏移和 compressed encoding 会改变对应关系。
- “QEMU 快就是比赛机快。”错误；它只是迭代信号。
- “没触发的测试说明 pass 没问题。”错误；首先要证明测试实际到达候选与拒绝路径。

最可信的答辩不是声称编译器无所不能，而是能准确指出当前实现的证明能力、资源上限、保守拒绝和测试缺口。
