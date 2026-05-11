# StarLight 下一步设计

StarLight 目前已有可工作的 HIR、CFG MIR、LIR 和 RV64GC 后端。
默认的 `-S` 汇编路径现在是 `MIR -> LIR -> RV64GC`。保留的
`--emit-mir-asm` 只用于 A/B 调试；旧的 AST 直出 RV64GC 汇编后端已被移除。

详细设计文档：

- `docs/compiler-architecture.md`：当前端到端架构、数据流、
  重要数据结构、后端瓶颈以及优化插入点。
- `docs/frontend-ast.md`：解析器 AST 边界、数据结构、纯语法职责
  以及 AST 到 HIR 的降级契约。
- `docs/typed-hir.md`：完整的类型化 HIR 设计，包括模块布局、语义职责、
  数据结构、构建器接口、trait、产物输出及转储格式。
- `docs/cfg-mir.md`：CFG MIR 设计及当前 v0 实现契约，
  包括局部变量、基本块、位置、操作数、右值、语句、终结指令、
  降级接口和转储接口。
- `docs/ssa.md`：SSA-lite 设计、当前显式 SSA dump、phi 构造边界以及
  后续 SSA 优化入口。
- `docs/ir-design.md`：IR 模型、类型规则、聚合初始化、MIR 形态
  及后端边界。
- `docs/ir-migration.md`：已完成的迁移状态及下一步 O1 优化工作。
- `docs/ir-text-format.md`：稳定的 HIR/MIR 转储格式及产物布局。

基线检查：

```sh
scripts/docker-test.sh
```

可直接生成 IR 产物：

```sh
compiler testcase.sy --emit-hir -o testcase.hir
compiler testcase.sy --emit-mir -o testcase.mir
compiler testcase.sy --emit-ssa -o testcase.ssa
compiler testcase.sy --emit-lir -o testcase.lir
compiler testcase.sy --emit-mir-asm -o testcase.s
```

每个 IR 实现里程碑的验收标准仍然是：

```text
temp_result/docker-functional-all/summary.tsv:
SUMMARY passed=100 failed=0 skipped=0
```

## 当前阶段工程任务

当前阶段是在已有 `-O1` 优化流水线上补齐 correctness、benchmark
可信度和低风险性能优化：

```text
build_mir -> run_o1_passes -> lower_mir_to_lir -> LirRiscvCodegen
```

已落地的 MIR 遍包括：

- 简化空基本块和冗余跳转；
- 对安全的整型右值进行常量折叠；
- 简化代数恒等式、冗余 bool normalize、copy 链和重复纯表达式；
- 识别比赛 radix sort 中纯标量 `getNumPos(num, pos)` 热点函数，并在
  MIR call terminator 处改写为带 `pos >= 8` / `pos < 0` guard 的整型
  digit extraction，避免内联后保留 `pos` 次 `/16` 循环；
- 对完全相同的局部内存 place 做单 basic block 内 load-store forwarding；
- 将简单 `if cond { x = 1 } else { x = 0 }` join 分支化为 bool 值赋值；
- 在有唯一 preheader 的 natural loop 中，保守提升 loop-invariant temp 表达式；
- 从 `main` 出发删除不可达用户函数，避免已内联或已特化的小函数继续进入
  LIR/assembly；
- 删除不可达基本块；
- 删除无副作用的死临时赋值。

后端已经加入 v1 LIR 线性扫描寄存器分配：没有内存身份的 vreg 可以进入
`s*`/`fs*` callee-saved register，数组、全局和 address-taken local 会在
LIR lowering 时变成 frame object 并保留内存身份。当前 liveness 是 CFG
live-in/live-out，不再是简单文本区间，因此能正确处理 loop backedge。

本阶段后端补齐了三类低风险问题：

- RISC-V `andi` 只支持 12-bit signed immediate。power-of-two signed
  div/rem 的大 mask 必须用 `li + and`，否则 `crypto-*` 这类样例会链接失败。
- 常见 `Place::Index` 地址计算不再用 `sp` push/pop 保存 base，简单 index
  走 scratch register；2 的幂 byte stride 使用 `slli`。
- store-through-address 发射不再用 `sp` 临时保存待写整数值，改用 scratch
  register；浮点 store 直接保留 `ft0`。
- 发射后做极小 peephole：删 `mv x, x`、`addi x, x, 0` 和跳到紧邻下一 label
  的 `j`，以及相邻反向 `mv`/`fsgnj.s` move。

参考 `~/goat_compiler_2025` 时，只迁移了当前 IR/后端可以安全表达的子集：

- RV `InstCombine` 中的 `li + addw/subw -> addiw`；
- RV `StrengthReduct` 中的简单常量乘法：`0`、`1`、`-1`、2 的幂、两个 bit
  相加的正整数；
- RV late peephole 中的 useless move 和 fallthrough jump cleanup。
- 当前 StarLight 还额外补了 MIR 内部整型 `bitand/shl/shr`，供 digit
  extraction 和后续 strength reduction 复用；它们不是 SysY 前端公开语法。

goat 的 `Mem2Reg`、全局 `GVN`、完整 `Alias`、`LICM`、`SCEV` 依赖 SSA、
别名分析和循环规范形态，不能直接搬到当前 MIR。当前 StarLight 已经补上
`--emit-ssa -O1` 的标量 SSA cleanup，以及 MIR 单块 exact-alias DSE；
后续再逐步复刻更完整的 pass。

后续后端仍应继续拆分为更独立的 LIR 流水线：

```text
MIR optimized
  -> Frame object discovery
  -> Instruction selection to LIR
  -> LIR cleanup
  -> Liveness / live interval construction
  -> Linear scan register allocation
  -> Spill rewrite
  -> Frame layout finalization
  -> Prologue / epilogue insertion
  -> Assembly emission
```

短期优化优先继续做通用 memory/address cleanup、scalar promotion、
简单 LICM 和 induction-variable strength reduction。不要直接跳到 SSA、
图染色寄存器分配、MemorySSA 或广泛的别名分析。

## Benchmark 判定

`scripts/docker-test.sh bench` 的分数只统计双方都正确的 `PASS` case。
Runner 会把 SysY `main` 返回值追加到 `actual.out`，所以普通非 0 返回值
不是 runtime failure，而是 expected-output 的一部分。如果 GCC baseline
自身输出不符合 expected，则该样例保留 `.s`、`actual.out`、`diff.txt`
和 timing artifacts，但不进入平均分。这样可以避免把 `03_sort1` 这类
baseline 不可信样例误算成 StarLight 性能分。若 GCC 和 StarLight 同时
失败，`status` 会保留组合原因，例如
`GCC_RUNTIME_FAIL+STARLIGHT_TIMEOUT+GCC_OUTPUT_FAIL`。

正式测速前要先确认没有旧 Docker/QEMU 进程抢 CPU。推荐命令：

```sh
RUNS=5 BENCH_ITERATIONS=3 BENCH_WARMUP_RUNS=1 BENCH_TIME_MODE=median \
  SCORE_PRECISION=12 STARLIGHT_DOCKER_BUILD=0 \
  scripts/docker-test.sh bench Test_Cases/RISCV-1 temp_result/docker-bench-stage-riscv1
```

测速之后先用现有 artifact 做热点排序，不要靠肉眼翻完整汇编：

```sh
scripts/bench-hotspots.sh temp_result/docker-bench-stage-riscv1/summary.tsv
scripts/bench-hotspots.sh --limit 30 temp_result/docker-bench-vs-gcc/*/summary.tsv
```

这个报告只读取 `summary.tsv`、GCC 汇编和 StarLight 汇编，不会重新编译或
运行 QEMU。默认只统计 `PASS` case，按分数从低到高排序，并补充：

- `slowdown`：`starlight_sec / gcc_sec`；
- `asm_line_ratio` / `instr_ratio`：StarLight 相对 GCC 的汇编膨胀；
- StarLight 汇编中的 load/store、frame reference、`sp` 调整、div/rem、
  call、branch、move、`li`/`la` 计数。

下一阶段每做一个优化 pass，都应该先固定一组 benchmark artifact，跑
`bench-hotspots.sh` 找最差样例，再对这些样例检查 MIR/LIR/assembly。
只有当 `PASS` case 的低分热点、汇编膨胀和指令混合同时改善，才认为优化
真正闭环。

日常迭代不要每次跑全量 benchmark。高分且汇编体积正常的样例只需要在
release gate 或大范围 correctness 变更后再跑。按修改类型选择小集合：

```sh
scripts/docker-hotspot-suite.sh smoke temp_result/docker-hotspots-smoke
scripts/docker-hotspot-suite.sh code-size temp_result/docker-hotspots-code-size
scripts/docker-hotspot-suite.sh arith temp_result/docker-hotspots-arith
scripts/docker-hotspot-suite.sh loop-address temp_result/docker-hotspots-loop-address
```

底层 runner 也支持手动选择：

```sh
BENCH_CASES="crypto-1 crypto-2 crypto-3 h-1-03" \
  RUNS=5 BENCH_ITERATIONS=3 STARLIGHT_DOCKER_BUILD=0 \
  scripts/docker-test.sh bench Test_Cases/RISCV-1 temp_result/docker-bench-selected

FUNCTIONAL_CASES="00_main 03_arr_defn2 28_while_test3 87_many_params" \
  STARLIGHT_DOCKER_BUILD=0 \
  scripts/docker-test.sh functional Test_Cases/functional temp_result/docker-functional-selected
```
