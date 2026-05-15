# StarLight 下一步设计

StarLight 目前已有可工作的 AST、typed HIR、CFG MIR、SSA、LIR 和
RV64GC 后端。默认 `-S` 汇编路径是：

```text
source
  -> AST
  -> typed HIR
  -> CFG MIR
  -> optional MIR O1 passes
  -> direct LIR and optional SSA-LIR candidates
  -> per-function LIR selection
  -> RV64GC assembly
```

`--emit-mir-asm` 只用于 A/B 调试。旧的 AST 直出 RV64GC 汇编后端已经删除。

## 阅读入口

- `docs/compiler-architecture.md`：当前端到端架构、数据流、关键数据结构、
  后端瓶颈和优化插入点。
- `docs/frontend-ast.md`：解析器 AST 边界、纯语法职责和 AST 到 HIR 的
  降级契约。
- `docs/typed-hir.md`：类型化 HIR 的语义职责、数据结构、构建器接口和
  转储格式。
- `docs/cfg-mir.md`：CFG MIR 的局部变量、基本块、位置、操作数、右值、
  语句、终结指令、pass 接口和降级规则。
- `docs/ssa.md`：scalar SSA 构造、SSA cleanup、SSA-to-LIR 和选择边界。
- `docs/lir.md`：默认后端 IR、frame object/vreg 边界、LIR cleanup 和
  register allocation 边界。
- `docs/ir-design.md`：跨层 IR 职责划分。
- `docs/ir-migration.md`：已完成的迁移状态和当前验证关卡。
- `docs/ir-text-format.md`：HIR/MIR/SSA/LIR 文本产物和快照策略。

## 当前验证基线

宽口径 correctness gate：

```sh
cargo test --locked --offline
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/functional temp_result/docker-functional-impl
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/h_functional temp_result/docker-hfunctional-impl
```

RISCV-1 性能/正确性 gate：

```sh
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh bench Test_Cases/RISCV-1 temp_result/docker-bench-vs-gcc/riscv-1
```

2026-05-15 本地记录的状态：

- `functional`：`passed=100 failed=0 skipped=0`。
- `h_functional`：`passed=40 failed=0 skipped=0`。
- `RISCV-1`：`pass=57 fail=0 skip=2`，本地 QEMU 平均分约 `77.26-77.30`。

QEMU timing 是迭代信号，不是最终硬件分数。提交优化前看 pass/fail，
再看相同机器、相同 profile 下的热点变化。

## 已完成但要守住的边界

- AST 后端和 `STARLIGHT_BACKEND=ast` 已删除，不要恢复。
- 默认后端是 LIR；MIR emitter 只服务 `--emit-mir-asm`。
- `-O1` 已接入 MIR O1、SSA cleanup、SSA-to-LIR 候选、LIR cleanup 和
  后端 peephole。
- SSA-LIR phi copy 只能按 SSA value identity 合并，不能按 MIR source local
  合并。
- Benchmark 默认 oracle 是 `BENCH_OUTPUT_ORACLE=auto`：StarLight 匹配
  expected 时用 expected，否则用 GCC 输出做差分。严格 expected 模式必须
  显式设置 `BENCH_OUTPUT_ORACLE=expected`。

## 下一步任务

每个任务应独立提交。除纯文档提交外，代码改动至少跑 `cargo test` 和对应
热点子集；影响后端或 IR 选择的提交必须重新跑 functional/h_functional。

### P0 Correctness And Regression

目标：任何性能 pass 都不能重新引入 `STARLIGHT_OUTPUT_FAIL`。

- 为 SSA-to-LIR phi copy 增加回归样例，覆盖同一个 MIR source local 在不同
  SSA definition 下经过 loop/call 后回写的形态。
- 保持 `fft0/fft1/fft2` 在 RISCV-1 下为 `PASS`；如果失败，先查
  `src/lir/lower_ssa.rs` 的 phi copy、initial-zero 和 call destination
  降级，不把它当作普通性能问题。
- 给 benchmark oracle 的 `auto/expected/gcc` 行为补脚本级小测试或最小
  文档化 fixture，避免后续把 stale `.out` 再误判为 StarLight 错误。

验收：

```sh
cargo test --locked --offline
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/functional temp_result/docker-functional-impl
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/h_functional temp_result/docker-hfunctional-impl
BENCH_CASES="fft0 fft1 fft2" STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh bench Test_Cases/RISCV-1 temp_result/docker-bench-fft
```

### P1 Loop And Address Strength Reduction

目标：降低 `01_mm*`、`matmul*`、`transpose*`、Game of Life 的重复
`slli/add/mv` 和 frame traffic。

- 扩展 `LoopAddressStrengthReduce` 的适用范围，但仍要求唯一 preheader、
  可证明回边和可证明 IV 更新位置；不要为了覆盖 case 破坏 CFG 安全条件。
- 增加行基址加列指针递推：把 `base[i * C + j]` 的内层循环降为
  `row_base + j` 或列指针自增。
- 在 LIR 层保留可复用的邻接行指针，为 `gameoflife-oscillator` 和
  `gameoflife-p61glidergun` 的 8 邻域访问减少重复地址构造。
- 为每个新规则记录触发计数或在 dump 中可观察的形态，避免 silent no-op。

代表用例：

```sh
scripts/docker-hotspot-suite.sh loop-address temp_result/docker-hotspots-loop-address
BENCH_CASES="01_mm1 01_mm2 01_mm3 transpose2 matmul2 gameoflife-oscillator gameoflife-p61glidergun" \
  STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh bench Test_Cases/RISCV-1 temp_result/docker-bench-loop-address
```

验收：相关 case 的 StarLight assembly 中 `slli/add/mv` 和 frame reference
下降，且 score 不因额外 phi/copy 明显倒退。

### P2 Branch And Compare Lowering

目标：降低 `if-combine2/3` 的 `li`、`mv`、`slt` 和空跳转链。

- 扩展 LIR compare-branch fusion，使比较结果经过纯 copy/mv 链仍可直接融合。
- 对 `branch (cmp x, const)` 生成直接分支序列；零比较继续走 `beqz/bnez`
  或 `bltz/bgez` 等短路径。
- 在 MIR 层只做可证明等价的 CFG/branch canonicalization，不做数组批量赋值
  或语义更激进的 case 特化。

代表用例：

```sh
BENCH_CASES="if-combine1 if-combine2 if-combine3" \
  STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh bench Test_Cases/RISCV-1 temp_result/docker-bench-if-combine
```

验收：`if-combine3` 的 `mv`、`li`、比较指令数下降，functional/h_functional
保持 0 fail。

### P3 Crypto Idioms

目标：提升 `crypto-1/2/3`，但不引入有符号溢出或 `%` 语义错误。

- 先内联小型纯 bit helper：`_and`、`_xor`、`_or`、`_not`、小 `rotl*`
  包装函数。必须保持预算，禁止递归和大数组函数误内联。
- rotate idiom 只能在语义已证明时启用。`x * 2^k + x % 2^k` 不是无条件
  32-bit rotate-left，因为 SysY 整数是有符号语义，`%` 和溢出都需要证明。
- 在 MIR/SSA 中补 non-negative 或 bit-width facts 后，再考虑把 rotate
  发成 `shl/shr/or`。

代表用例：

```sh
scripts/docker-hotspot-suite.sh arith temp_result/docker-hotspots-arith
BENCH_CASES="crypto-1 crypto-2 crypto-3" \
  STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh bench Test_Cases/RISCV-1 temp_result/docker-bench-crypto
```

验收：`call`、`div/rem`、`mv` 指令数下降；输出仍与 oracle 一致。

### P4 SSA/LIR Selector And Diagnostics

目标：让 SSA-LIR 的收益和风险可观测。

- 输出或记录每个函数的直接 LIR cost、SSA-LIR cost、phi copy count、
  loop phi copy count 和最终选择。
- 对 selector 增加小测试：高 phi pressure 的循环应回退直接 LIR；简单
  scalar-heavy 函数应选择 SSA-LIR。
- 继续保持 source-local coalescing 禁止规则，除非有更强的 SSA 等价证明。

验收：调试信息能解释每个低分 case 为什么走或不走 SSA-LIR；`fft*` 和
loop-heavy case 不出现 correctness 回归。

### P5 Floating-Point Oracle Notes

目标：不要把 expected/GCC 的浮点一 ulp 差异误判成编译器错误。

- `h-10-02/03` 一类 case 需要区分 expected 与 GCC 的差异；GCC 可能发出
  fused floating instruction，产生一 ulp 差别。
- benchmark 文档和 runner 行为必须继续说明 `BENCH_OUTPUT_ORACLE=auto`
  的优先级。

验收：strict expected、auto 和 gcc 三种模式的行为都可解释，文档与脚本
一致。

## 验证节奏

窄改动：

```sh
cargo test --locked --offline
STARLIGHT_DOCKER_BUILD=0 scripts/docker-hotspot-suite.sh smoke temp_result/docker-hotspots-smoke
```

IR/后端改动：

```sh
cargo test --locked --offline
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/functional temp_result/docker-functional-impl
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/h_functional temp_result/docker-hfunctional-impl
```

性能提交：

```sh
scripts/bench-hotspots.sh --limit 30 temp_result/docker-bench-vs-gcc/riscv-1/summary.tsv
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh bench Test_Cases/RISCV-1 temp_result/docker-bench-vs-gcc/riscv-1
```

接受标准：

- functional/h_functional 全 PASS；
- RISCV-1 不再出现 `STARLIGHT_OUTPUT_FAIL`；
- 至少一个低分代表簇有可解释的 assembly 指标改善；
- 文档同步到对应 pass 的边界、验证命令和已知风险。
