# StarLight 两天上手手册

这份文档面向第一次接手 StarLight 的同学。目标不是把每个函数都背下来，而是在两天内建立一张可靠地图：知道编译器每层 IR 的职责、怎么跑测试、怎么读 dump、怎么定位一个优化问题，以及哪些地方不能随便改。

## 第 0 步：项目边界

StarLight 是一个 Rust 1.85 / Edition 2024 的 SysY2022 编译器，输出 RV64GC 汇编。它不是 LLVM frontend，也不是教学 toy pipeline；当前已经有完整的 frontend、typed HIR、CFG MIR、SSA、LIR、Machine RV64GC 后端和 GreedyRA。

当前默认 `-S` 路径是：

```text
source.sy
  -> frontend::lexer
  -> frontend::parser
  -> frontend::ast::Program
  -> hir::HirProgram
  -> mir::MirProgram
  -> required pre-SSA lowering, or optional MIR O1 passes with -O1
  -> mir::ssa::MirSsaProgram
  -> optional SSA cleanup with -O1
  -> lir::LirProgram
  -> optional LIR cleanup with -O1
  -> codegen::riscv::machine
  -> Machine GreedyRA
  -> frame finalization / Machine emitter
  -> RV64GC assembly
```

旧 AST 直出汇编后端已经删除。不要重新引入 `STARLIGHT_BACKEND=ast` 或 `--emit-ast-asm`。

## 第 1 天上午：跑起来

先确认工具链：

```sh
cargo --version
rustc --version
cargo fmt --check
cargo test
```

最小编译命令：

```sh
compiler Test_Cases/functional/00_main.sy -S -o /tmp/00_main.s
compiler Test_Cases/functional/00_main.sy -S -o /tmp/00_main.o1.s -O1
```

查看中间产物：

```sh
compiler testcase.sy --emit-hir -o testcase.hir
compiler testcase.sy --emit-mir -o testcase.mir
compiler testcase.sy --emit-ssa -o testcase.ssa -O1
compiler testcase.sy --emit-lir -o testcase.lir -O1
```

Docker 是主验证路径：

```sh
scripts/docker-test.sh
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/functional temp_result/docker-functional-all
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/h_functional temp_result/docker-hfunctional-all
```

性能迭代用小集合，避免每次跑全量：

```sh
BENCH_CASES="crypto-1 if-combine3 matmul2 sort_search" \
  STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh bench Test_Cases/performance temp_result/docker-bench-hot
```

## 第 1 天下午：按层读代码

推荐阅读顺序：

1. `src/main.rs`：CLI 只是参数解析和输出文件。
2. `src/lib.rs`：所有公开 API 和真实 pipeline。
3. `src/frontend/lexer.rs`、`src/frontend/parser.rs`、`src/frontend/ast.rs`：手写 lexer/parser 和纯语法 AST。
4. `src/hir/`：名字解析、类型检查、常量求值、initializer flatten。
5. `src/mir/`：CFG、局部变量、place/rvalue/terminator、优化 pass。
6. `src/mir/ssa/`：scalar SSA 构造、phi、SSA cleanup、SSA-to-LIR。
7. `src/lir/`：后端前的目标无关低层 IR。
8. `src/codegen/riscv/machine/`：Machine IR、liveness、GreedyRA、frame、emit。

读文档时按这个顺序：

- `docs/compiler-architecture.md`：主架构。
- `docs/optimization-principles.md`：优化的数学和硬件依据。
- `docs/compiler-comparison.md`：StarLight 与三个本地竞品编译器/GCC 的差距。
- `docs/maintainer-guide.md`：怎么加 pass、怎么验证、怎么拆代码。
- `docs/roadmap.md`：当前未来工作、非目标和验证门槛。
- 其他分层文档：`docs/frontend-ast.md`、`docs/typed-hir.md`、`docs/cfg-mir.md`、`docs/ssa.md`、`docs/lir.md`。

## 第 2 天上午：理解 IR 不变量

### AST

AST 保留源码语法，名字还是字符串，数组维度还是表达式。它不做类型检查，不决定 ABI，不降级 short-circuit。

### Typed HIR

HIR 是第一层语义 IR。它负责：

- 安装 SysY runtime 函数签名；
- 收集函数签名和全局符号；
- 处理 lexical scope 和 shadowing；
- 类型检查与显式 cast；
- 编译期常量求值；
- 数组维度求值；
- initializer flatten。

如果一个错误依赖“名字是什么类型”“数组有多大”“const 表达式是否可求”，通常先看 HIR。

### CFG MIR

MIR 是优化主战场。它用 basic block、statement、terminator 表示控制流：

```text
MirProgram
  functions[]
    locals: Arena<LocalDecl>
    blocks: Arena<BasicBlock>
      statements: Vec<Statement>
      terminator: Terminator
```

MIR pass 必须维护：

- block target 存在；
- entry block 可达；
- place type 与 rvalue type 一致；
- call destination 的类型正确；
- 如果重建 block/local，必须 remap ID。

MIR 里的分析底座现在包括 CFG/dominator/loop、RangeFacts、AliasFacts、
MemorySSA-lite 和 SCEV-lite。前三类服务通用数据流；
MemorySSA/SCEV 目前主要是 legality substrate，不代表已经启用复杂
load/store 重排或 aggressive loop transform。

MIR pass 共享工具在 `src/mir/core.rs`。常用边界是：CFG edge/successor 用
`core::cfg`，局部表达式 helper 用 `core::expr`，operand/place 遍历用
`core::visit`，clone/remap 用 `core::remap`，loop preheader 和 loop facts 用
`core::loop_shape` / `core::loop_facts`。新增 pass 前先复用这些 helper，避免在
pass 文件里重新写一份小型 CFG 或 remap 框架。

### SSA

SSA 只服务 scalar value，不是 MemorySSA。它适合做 copy cleanup、phi 合并、部分 value-level 优化，再降回 LIR。默认 `-S` 路径现在始终经由 SSA；旧 direct MIR-to-LIR fallback 已删除。

### LIR 和 Machine

LIR 已经接近 RV64GC，但仍是虚拟寄存器和 frame object。Machine 层才处理真实 RV64GC 指令约束、物理寄存器、liveness、spill rewrite、frame finalization 和最终汇编。

如果问题表现为多余 `mv`、多余栈访存、call 前后保存过重，通常在 LIR/Machine 后端。

## 第 2 天下午：定位优化问题

先分三类：

- 正确性失败：输出错、编译失败、链接失败、timeout。先修 correctness，不看分数。
- 慢但正确：看汇编、指令 mix、栈访问、branch/call。
- 本地 QEMU 噪声：小程序和极短 runtime 容易被进程启动成本淹没。

常用命令：

```sh
scripts/bench-hotspots.sh temp_result/docker-bench-vs-gcc/riscv-1/gcc-O2/summary.tsv
scripts/bench-hotspots.sh temp_result/docker-bench-vs-gcc/riscv-1/gcc-O3/summary.tsv
rg -n "call|div|rem|mv|lw|sw|sd|ld" temp_result/docker-bench-hot
```

读一个热点 case 的顺序：

1. `--emit-mir -O1`：看高层结构是否还保留循环、递归、分支梯子。
2. `--emit-ssa -O1`：看 phi/copy 是否膨胀。
3. `--emit-lir -O1`：看虚拟寄存器、load/store、call 边界。
4. 最终 `.s`：看 Machine lowering、RA、frame 和 cleanup。

低分点的常见根因：

- `if-combine*`：长 boolean ladder 没有被足够早地规整成紧凑 CFG/branch。
- `crypto-*`：源码 helper 函数模拟 bit op/rotate，需要靠通用 inline、range、
  scalar cleanup 和后端 strength reduction 逐步收敛。
- `matmul/mm/transpose/gameoflife`：地址计算和栈访存压过了 BOOM 的 LSU/issue 能力。
- `h-*`：递归、函数调用、浮点转换或循环归纳变量形态没有被简化。
- `fft*`：既要先排正确性，再看 call、normalization loop 和浮点/整数混合路径。

## 提交前自检

文档改动：

```sh
rg -n "STARLIGHT_BACKEND|emit-ast-asm|AST assembly|最近|今天|昨天" README.md docs AGENTS.md
```

代码改动：

```sh
cargo fmt --check
cargo test
```

后端或优化改动：

```sh
BENCH_CASES="crypto-1 if-combine3 matmul2 sort_search h-2-01" \
  STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh bench Test_Cases/performance temp_result/docker-bench-regression
```

如果是纯重构，应该证明行为不变：同一批样例的 HIR/MIR/SSA/LIR 或最终汇编没有实质差异。
