# StarLight IR 迁移状态

默认编译器路径的 AST 后端迁移已经完成。当前公开汇编流水线为：

```text
source
  -> AST
  -> typed HIR
  -> CFG MIR
  -> optional MIR O1 passes
  -> LIR candidate selection
  -> Machine GreedyRA
  -> RV64GC assembly
```

已移除的路径为：

```text
source -> AST -> direct RV64GC assembly
```

`src/codegen/riscv.rs`、`--emit-ast-asm` 和 `STARLIGHT_BACKEND=ast`
已不再属于本项目。旧 MIR-to-RISC-V 调试后端也已删除；MIR 只保留 IR dump 和优化输入职责。

## 当前入口

库入口在 `src/lib.rs`：

- `compile_to_asm`：默认公开汇编入口，调用 `build_lir` 后交给
  `codegen::riscv::emit_program`，也就是 Machine GreedyRA 后端。
- `build_typed_hir` / `compile_to_hir_dump`：语义 HIR 构建和转储。
- `build_mir` / `compile_to_mir_dump`：CFG MIR 构建和转储。
- `build_ssa_with_options` / `compile_to_ssa_dump_with_options`：可选 MIR O1
  后的 scalar SSA 构建、cleanup 和转储。
- `build_lir` / `compile_to_lir_dump`：默认 LIR 构建和转储。
- `build_lir_via_ssa` / `compile_to_lir_dump_via_ssa`：强制 SSA-to-LIR
  路径，用于调试默认 selector。

CLI 入口在 `src/main.rs`，当前输出模式为：

```sh
compiler testcase.sy -S -o testcase.s
compiler testcase.sy -S -o testcase.s -O1
compiler testcase.sy --emit-hir -o testcase.hir
compiler testcase.sy --emit-mir -o testcase.mir
compiler testcase.sy --emit-ssa -o testcase.ssa
compiler testcase.sy --emit-lir -o testcase.lir
```

## 已完成的里程碑

1. 类型化 HIR：
   `src/hir/` 负责语义检查、符号 ID、类型信息、显式转换、常量求值
   和规范化初始化。

2. CFG MIR：
   `src/mir/` 负责显式基本块、局部变量、位置、操作数、右值、语句和
   终结指令。结构化 HIR 控制流、短路逻辑、调用边界和局部数组初始化
   都在这里显式化。

3. LIR 后端边界：
   `src/lir/` 是默认后端 IR。直接 MIR-to-LIR 通过 `src/lir/lower.rs`
   分离 vreg 和 frame object；最终 `-S` 会继续降到
   `src/codegen/riscv/machine/` 发射。

4. MIR O1 pass 流水线：
   `src/mir/passes/lib.rs` 已提供 `MirPass` 和 `run_o1_passes`，当前包含
   CFG 简化、延迟零初始化、常量折叠、small inline、尾递归/加法型
   sibling 自递归消除、function DCE、inst simplify、copy propagation、SCCP-lite、局部 CSE、
   load/store forwarding、update-store 地址复用、单块 DSE、LICM-lite、
   loop address strength reduction、integer reduction expansion、scalar-only loop unroll、
   loop 变换后的 scalar cleanup、repeated-load materialization、rem/bit idiom、bool CFG canonicalize、
   bool branch simplify 和 dead temp cleanup。

5. SSA-LIR 候选路径：
   `src/ssa/` 构造 scalar SSA 并执行 trivial phi、copy、constant 和块内
   GVN cleanup。`src/lir/lower_ssa.rs` 将 SSA 降回 LIR，phi copy 只在
   incoming value 与 dst 是同一个 SSA value 时视作已合并，避免按 MIR
   source local 误合并不同 reaching definition。

6. 函数级 LIR 选择：
   `build_lir(..., -O1)` 会构造直接 LIR 与 SSA-LIR 两条候选，分别运行
   LIR cleanup，再用 phi copy 压力和最终 LIR 成本按函数选择。直接 LIR
   是始终保留的回退路径。

7. Benchmark oracle：
   `BENCH_OUTPUT_ORACLE=auto` 的规则是：如果存在 `.out` 且 StarLight
   完全匹配 expected，则用 expected；否则使用 GCC 输出做差分 oracle。
   `BENCH_OUTPUT_ORACLE=expected` 才是严格 expected-output 模式。Runner
   会把 SysY `main` 返回值追加到 `actual.out`，因此非零返回值应由输出
   diff 判定。

8. Machine GreedyRA 默认后端：
   `src/codegen/riscv/machine/` 已建立 RV64GC machine IR，包括 machine
   block/instruction/operand、virtual/physical register、frame index、
   RV64GC opcode/operand constraint、target register set、verifier、dump、
   GreedyRA、spill rewrite、frame finalization、RVC compression 和 Machine
   emitter。默认 `-S` 已切换到该后端，旧 LIR string emitter 已删除。

## 当前验证关卡

修改 IR 或默认后端行为前，至少保持以下关卡可复现：

```sh
cargo test --locked --offline
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/functional temp_result/docker-functional-impl
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/h_functional temp_result/docker-hfunctional-impl
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh bench Test_Cases/performance temp_result/docker-bench-vs-gcc/perf
```

2026-05-16 本地记录的状态：

- `Test_Cases/functional`：`passed=100 failed=0 skipped=0`。
- `Test_Cases/h_functional`：`passed=40 failed=0 skipped=0`。
- `Test_Cases/RISCV-1`：`pass=57 fail=0 skip=2`，本地 QEMU 平均分约
  `77.9`，具体分数会随 timing 抖动变化。

## 2026-05-16 优化改进

本轮优化聚焦于消除冗余 `mv` 指令和改进 LICM/loop address：

1. **emit_place_addr Index 优化**：当 base 是 Global/FrameObject 时，先计算
   index 再计算 base，消除 `mv t5, t0` save/restore。
2. **compare-branch copy chain fusion**：`fused_compare_branch` 追踪 copy
   chain，使 compare 结果经过 mv 链仍可融合为直接分支指令。
3. **LICM AddressOf hoisting**：允许 loop-invariant 的 AddressOf 表达式被
   提升到 preheader。
4. **LICM non-aliased load hoisting**：跟踪循环内写入的 global 集合，允许
   从未写入 global 的 load 被提升，即使循环有其他写操作。
5. **loop address loop-invariant base**：替换保守的 `place_address_uses_loop_defs`
   为 `base_is_loop_invariant`，允许 base 使用 loop-invariant 的 temp。
6. **Store emit 优化**：当 value 是 simple int operand 时，先计算 address
   再加载 value，消除 `mv t2,t0 / mv t0,t2` preserve/restore。
7. **Assign-to-Index 优化**：对 int/pointer 类型的 Assign 到 Index/Global/Deref
   place，当 rvalue 是 simple Use(vreg) 时，先计算地址再加载值。
8. **emit_place_addr_to 重构**：支持写入指定寄存器（如 t3），对 leaf place
   直接写入目标寄存器，消除 `mv t3, t0`。
9. **loop-aware spill heuristic**：寄存器分配 spill 选择考虑 loop-depth
   weighted use density，避免 spill 循环内高频使用的变量。

## 2026-05-18 loop-aware LIR allocation cost

LIR register allocator 在构造 live interval 时会从 LIR CFG 识别 natural loop
深度，并把 use count 加权为：

```text
depth 0 -> 1
depth 1 -> 8
depth 2 -> 32
depth >= 3 -> 128
```

spill 选择仍然是线性扫描中的局部选择，但 tie-break 从普通 use density 改为
weighted use density。数学上这对应把一次 loop body 内 use 近似看成多次动态
use；在 BOOM/RV64GC 上，避免热点 vreg spill 能减少与真实数组访存竞争的
`ld/sd`。该改动不改变 liveness、ABI 或寄存器类别约束；若寄存器不足，仍会
按现有策略保守地让部分 vreg 留在 frame slot。

## 2026-05-18 conservative MIR alias facts

`src/mir/analysis/alias.rs` 新增共享 `AliasFacts`，把 memory access 归一为
local、global、deref-local、constant-index 和 unknown。当前数学边界是：
不同 local/global object 为 `NoAlias`；完全相同的 precise key 为 `MustAlias`；
pointer param、deref-local、dynamic index 和 unknown 都是 `MayAlias`。

`DeadStoreElim`、`LoadStoreForward` 和 `LicmLite` 已改用该共享事实。DSE 和
load/store forwarding 在遇到写入时只清除 may-alias 的缓存/last-write，而
不再把无关 global/local/constant-index 全部清空。LICM 的 load hoist 只在
loop 内没有 may-alias write、load 地址 loop-invariant、且原有支配条件成立时
启用。该阶段不做 MemorySSA，也不跨 call 保留内存事实。

## 2026-05-18 loop address invariant prefix

`LoopAddressStrengthReduce` 现在除 `i`、`i+c` 外，还识别 flat index 里的
loop-invariant prefix：`base[row + j + c]` 会规范成
`Index(Index(base, row), j + c)` 后再创建递推 pointer。数学依据是行优先线性
地址：

```text
addr(base[(row + j + c) * stride])
== addr((base[row * stride])[(j + c) * stride])
```

该规则只接受 prefix 是 loop-invariant 的 copy place，且仍要求唯一 preheader、
受支持 latch、IV step 可证明。动态 prefix、loop-defined prefix、pointer deref
和无法证明的 base 仍保守跳过。

## 2026-05-18 loop unroll hardening and repeated-load materialization

`LoopUnroll` 仍同时识别 bottom-tested 和 header-tested 小循环。SysY 的
`while` 常降成：

```text
header(cond -> body | exit) -> body -> latch(goto header)
```

旧实现只接受 latch 上的条件分支，因此 `01_mm1` 的内层 `j` loop 虽然
body 很小，仍不会展开。当前 header-tested 规则只接受单 body/latch、唯一
preheader、无 call、step 为 `+1` 的 induction variable，以及可从 header
条件中提取的 loop-invariant bound。

对 `01_mm*`、`gameoflife` 这类 memory loop 的实测说明：通用 unroll 不能只用
body statement 数判断收益。和 origin/main 热点汇编相比，展开 memory loop
会减少一部分 `slli/add`，但同时显著增加静态 `lw/sw`、`mv`、栈帧和 spill；
BOOM v3 的 LSU 单发会让这些额外访存覆盖掉控制流收益。因此当前
`LoopUnroll` 对任何触碰 memory 的循环保守拒绝，只承担纯 scalar loop 的
小型展开。memory loop 后续必须使用专门的 memory-aware unroll 成本模型。
在 performance `optimization_scheduling*` 的 FPGA 结果中，纯 add/copy 标量
递推展开会把简单 header test 变成 pair condition 加 remainder path；本地
SysY 计时只有几十微秒、噪声较大，但汇编会多出 `slt`/`and`/额外分支。当前
cost model 因此额外拒绝只含 `i32` add/sub/copy 的 header-tested 标量递推，
用 `rejected_scalar_recurrence` counter 标识；含 shift/bit/mul 等非平凡标量
work 的小循环仍可展开，例如 crypto 中的 rotate-like loop。

`run_o1_passes` 也在 `ReductionExpand`/`LoopUnroll` 后重新执行 scalar cleanup：
`SimplifyCfg`、`InstSimplify`、`CopyProp`、`CseLocal` 和 `DeadTempElim`。loop
复制会制造新的 copy 和死 temp；如果直接进入 SSA/LIR，寄存器分配会看到
放大的 live range。memory/loop-address pass 不在这个阶段二次运行，避免在
变换后的 CFG 上重复外提 load 或改写内存地址。

## 2026-05-23 triangular loop bound scanner fix

`LoopEarlyExitBound` 的 candidate scanner 必须把“不匹配 triangular guard”的
header 当成普通拒绝并继续扫描，而不是提前终止整个 pass。`transpose2` 的
MIR 在真正的三角内层 loop 前还有其他 header-tested loop；早停会导致
`while (j < bound) { if (i < j) continue; ... }` 没有被收紧。修复后 pass 会把
`i < j` 的 true edge 改到 inner-loop exit，删掉 `j > i` 半区的空转迭代；
它仍保留有效元素前的 guard branch，没有把 header bound 改写成
`min(bound, i + 1)`。

`MaterializeRepeatedLoads` 保留为 loop 变换后的 memory cleanup：它在 MIR
层把同一 basic block 内重复且稳定的 scalar memory operand materialize 到
一个 temp：

```text
t = load A[i][k]
mul t, B[k][j]
...
mul t, B[k][j + 1]
```

数学边界是：对同一个 `MemoryKey k`，如果两次读取之间没有 may-alias write，
则内存状态在 `k` 上不变，第二次 `load(k)` 可替换为第一次的值。pass 按语句
顺序模拟候选，不跨 call，不跨 may-alias store，也会在地址依赖 local 被重写
时杀掉缓存。

为支持这个判断，`AliasFacts` 增加了 pointer-origin tracking：由
`AddressOf(Global/Local/Index/Deref)` 或 pointer copy 得到的 pointer local
会尽量追踪到 structured `MemoryBase`。不同 global/local base 仍为
`NoAlias`；未知来源、冲突来源和 call destination 仍保守退回 `MayAlias`。
因此它能证明 exact base 不冲突的重复读取，但不会把未知 pointer 参数
当成 no-alias，也不再作为通用 memory loop unroll 的补救手段。

## 2026-05-18 two-address emit 收敛

RISC-V integer binary lowering 现在对 simple i32 operands 使用 named-register
路径：lhs 直接进入 `t0`，rhs 直接进入 `t1`，再发 `op t0, t0, t1`。这替代了
旧路径中的 `lhs -> t0; mv t1, t0; rhs -> t0; op t0, t1, t0`，因此在两个操作数
都是 vreg/const 的常见路径上少发一条 `mv`，同时不改变非 simple operand 的
栈保存回退路径。

该规则只改变发射顺序，不改变 MIR/LIR 语义。非交换运算仍保持 lhs/rhs 顺序；
交换律只由已有 const-lhs/const-rhs 规则处理，避免把 move operand 或复杂 place
错误重排。

## 2026-05-18 integer reduction expansion

`ReductionExpand` 是一个保守 MIR pass，用于把单 accumulator 的 `i32` 加法
reduction 拆成两个独立 accumulator。当前只接受唯一 preheader、header 条件
退出、body 同时也是 latch 且回到 header、header 条件依赖 step=1 IV、无 call、
无 memory write 的自然循环。header 条件不能依赖其他 loop-defined 状态，
accumulator 除了 reduction update 之外不能在循环内被读取或重新定义。

转换后的数学不变量是：

```text
sum_before_loop + sum(iterations)
== acc0(partition 0) + acc1(partition 1)
```

其中两个 partition 分别处理相邻展开迭代，exit merge 再执行一次 `acc0 + acc1`。
该等价性依赖 `i32` 加法的二进制补码模 `2^32` 结合律；因此 pass 不处理 `f32`、
混合加减、`% mod` 链和 accumulator 参与地址计算的情况。浮点点积仍属于后续
FP emit/fast-math 策略问题，不能在这里改变 IEEE 754 求和顺序。

## 2026-05-18 LIR local load-use scheduling

LIR cleanup 新增一个局部 load-use scheduler，只在单 basic block 内把
`v = load(addr)` 向前移动，且只跨过纯 vreg 算术、copy、cast 或 `AddressOf`。
它不跨 store、call、terminator、其他 memory read，也不跨会定义 load 地址
依赖 vreg 或同一个 load destination vreg 的语句。

该规则不改变内存顺序，只是把独立 load 更早暴露给 BOOM 的 issue queue。
在 BOOM/RV64GC 上，load 地址越早 ready，LSU 单发瓶颈下越有机会隐藏
load-use latency；如果地址依赖或 memory side effect 无法证明独立，pass
保守跳过。

## 2026-05-18 header-tested while unroll

`LoopUnroll` 现在同时支持两种自然循环形态：

```text
bottom-tested: header -> body -> latch(SwitchBool -> header | exit)
header-tested: header(SwitchBool -> body | exit) -> body/latch(Goto header)
```

SysY 源码只有 `while`，内层循环通常是第二种形态。此前 `analyze_latch`
只接受 latch 上的 `SwitchBool`，导致 header-tested 小循环因为 latch 是
`Goto` 而完全无法展开。

新实现保留唯一 preheader、body statement 数上限、无 call、step 为 `+/-1`
的 IV 检查，以及上文的 memory-free guard。对 header-tested while，当前
实现不复制完整 header，而是在原 header 中构造成对执行的 guard：

```text
pair = (i < bound) & (i + 1 < bound)
if pair:
    body
    body'
    goto header
else:
    if i < bound:
        body_once
    goto exit
```

这样奇数尾迭代由 remainder header/body 处理。MIR local 是可变局部变量，
两份 body 复用原 local；额外 local 只用于 pair/remainder 条件。

语义依据是循环展开的标准分块等价：若单次迭代转移函数为 `F`、条件为 `C`，
则 `while C(s) { s = F(s) }` 可改写为每轮在 `C(s) && C(F(s))` 成立时执行
`F(F(s))`，否则执行至多一次 `F(s)` 后退出。`bound` 必须 loop-invariant，
否则无法在 header 中安全构造 `i + 1 < bound`。

## 2026-05-17 h-9 sibling 自递归优化

`TailRecursionElim` 现在除了直接自尾递归，还覆盖 RISCV-1 `h-9-01/02/03`
中的受限形态：

```text
return current_fn(lhs_args) + current_fn(rhs_args)
```

触发条件保持保守：两个 self call 和最终 `add + return` 必须是唯一前驱的
线性 CFG 链；第二个 call 前只能有 local assignment；返回类型必须是
`i32`。pass 在函数内部创建 `.tail.acc`，保持左支 call 不变，把右支改成
参数赋值后跳回入口。数学不变量是 `(args, acc) == acc + F(args)`；base
case 返回 `acc + base(args)`，recursive case 用模 `2^32` 加法结合律把
`acc + F(lhs) + F(rhs)` 变成 `(acc + F(lhs)) + F(rhs)`。

这不是通用 sibling-call 或 continuation pass。后续若要覆盖
`f(a) - f(b)`、乘法组合、浮点组合或共享 continuation，需要单独证明
代数性质和求值顺序。

## 2026-05-17 h-1 tail-loop 内联

`run_o1_passes` 现在在 `TailRecursionElim` 后再运行一轮 `InlineSmall`。
第一轮 `InlineSmall` 仍在尾递归消除前处理普通非递归小函数；第二轮只给
已经被尾递归消除变成 loop 的小函数一次进入 caller 的机会，然后
`FunctionDce` 删除不再可达的函数体。

代表效果是 RISCV-1 `h-1-01/02/03`：`fun` 内 self call 已由
`TailRecursionElim` 消除，第二轮内联后 `main` 中 `call fun` 从 1 变为 0，
`fun:` 标签也被 DCE 删除。普通小函数仍使用原来的递归拒绝、block 预算和
statement 预算，因此不会把仍递归的函数或大数组函数强行内联。

## 2026-05-23 tiny leaf helper 内联预算

`InlineSmall` 现在对 tiny leaf helper 有一条单独的成本模型：callee 必须是
单 basic block、无 call、无 load/store/zero-init、无本地聚合 object，所有
statement 都只能给 local 赋局部标量表达式，return 也只能返回常量或 local。
满足这些条件时，caller 的 block/statement 上限比普通小函数更高。

这个改动来自 performance `crypto-1/2/3`：`_xor`、`_or` 等 helper 被逐步内联
后，大 caller 中仍残留 `_and(a,b){ return a+b; }` 调用。原普通预算会因为
caller 已经较大而拒绝最后几处 `_and`，导致热循环里仍有用户函数 call、额外
保存恢复和 stack traffic。tiny leaf 规则等价于把
`call f(x) where f(p)=expr(p)` 替换成同一参数绑定下的 `expr(x)`；由于它拒绝
内存、call 和聚合 object，不引入新的 alias 或副作用顺序假设。

## 2026-05-23 bit-loop call 简化

`BitLoopCallSimplify` 现在位于 `DigitExtract` 之后、第一轮 `InlineSmall`
之前，并在紧随其后的 `SimplifyCfg` 后再运行一轮。它不是按 `_and` / `_xor`
函数名特化，而是识别具体 MIR 结构：两个 `i32` 参数、32 轮循环、每轮取两侧
`% 2`、用 `/ 2` 前进、按 low-bit 条件执行 `result = result + power`，
并在 latch 中 `power *= 2`、`len -= 1`。

and 模拟循环的重写只发生在 call 的一侧是正的低位连续 mask `2^k - 1` 时：

```text
loop_and(x, mask) = (x & mask) & -(x > 0)
```

证明边界是 SysY/C 风格有符号 `%` 和 `/`：如果 `x > 0`，循环逐位累加低
`k` 位，等价于 `x & mask`；如果 `x <= 0`，`x % 2` 只会是 `0` 或 `-1`，
永远不会等于 `1`，所以原循环结果是 `0`。因此重写必须保留 `x > 0`
guard，不能把任意 bit-loop helper 直接替换成硬件 `and`。

xor 模拟循环只在一侧实参已证明非负时重写。设 `x >= 0`，另一侧为任意
`i32 y`：

```text
loop_xor(x, y) =
  y >= 0 ? (x ^ y) : (x | (0 - y))
```

如果 `y >= 0`，两个 `% 2` 序列都是普通二进制低位，结果就是 `x ^ y`。
如果 `y < 0`，`y % 2` 的非零低位是 `-1`，与 `x` 的 `0/1` 低位比较时总是
触发置位；零低位则保留 `x` 的对应 bit，因此结果是 `x | abs_bits(y)`。
`0 - y` 使用当前 i32 wrapping 语义，覆盖 `i32::MIN`。实现中用
`mask = 0 - (y < 0)` 合并正负两条表达式，避免在 MIR 中引入新的控制流。

## 2026-05-18 indexed load/store immediate lowering

RV64GC 后端在 LIR/Machine lowering 中识别
`Index(Deref(simple_ptr), const, stride)`。当 `const * stride * 4` 落在
imm12 范围内时，load/store 直接发成 `lw/sw/flw/fsw imm(base)`，而不是先
`addi` 算出元素地址再访问 `0(addr)`。

该规则只处理 simple integer pointer operand，复杂 base、动态 index 和超出
imm12 的 offset 仍走原有地址计算路径。正确性边界是 RISC-V load/store
immediate 与显式 `base + offset` 访问同一地址；收益来自少一条地址生成指令，
并减少 memory-heavy loop 里与 BOOM 双发射前端竞争的 `mv/addi`。

## 2026-05-18 loop-address candidate pressure gate

`LoopAddressStrengthReduce` 的 candidate gate 现在是 pressure-aware：
如果 loop 内规范化地址候选数不超过 4 个，仍允许 single-use candidate 创建
`idx.ptr`，因为矩阵内层指针滚动通常能摊销 preheader init 和 latch update；
如果候选数更多，则要求同一规范化地址至少出现两次，避免为一批单次邻域访问
创建过多 live pointer。

该 gate 不改变地址等价证明，只改变收益边界：低 pressure loop 保留矩阵类
single-use 指针递推；高 pressure loop 只保留重复访问、邻接 offset 访问和
loop-invariant prefix 的多次访问。单个被过滤的 `base[i]` 保留原始 Index
形态，交给后端 indexed immediate / shift-add 路径。

## 2026-05-21 nested loop-address reentry guard

`LoopAddressStrengthReduce` 现在区分两类从 loop exit 再回到同一 loop 的路径：
如果回到 header 前必须经过唯一 preheader，preheader 会重新初始化 `idx.ptr`，
因此允许这种外层循环重新进入内层循环的形状；如果存在绕过 preheader 回到
loop block 的路径，仍然拒绝。

这个放宽专门覆盖 `sort_search` 中 bubble-sort 内层 loop 的
`A[j]` / `A[j + 1]` 条件 swap。验证汇编显示热路径从多组
`slli + add + lw/sw` 变成 `lw/sw 0(ptr)` 和 `lw/sw 4(ptr)` 加 latch 指针自增。

## 2026-05-21 strided nested single-use loop-address candidates

嵌套 reentry 场景下，single-use address recurrence 现在只在两个条件同时成立
时放行：规范化候选的递推步长大于 1，且 target place 不包含 `Deref`。前者
确保替换掉的是每轮大步长地址计算，而不是普通 stride-1 行扫描；后者避免把
函数形参数组或其他 pointer-derived base 拉成长 live pointer，防止 BOOMv3
热点循环里寄存器压力和 callee-saved 保存成本反噬。

这个规则来自 `matmul*` 和 `01_mm*` 的对比：`matmul*` 的全局二维数组
`a[j][i]` / `b[k][j]` 可用 `ptr += row_stride` 替代内层 shift/add 地址链；
而 `01_mm*` 内联后的形参数组循环虽然也能做 pointer recurrence，但会增加
多个 live pointer 和栈帧压力。最终 gate 保留前者，拒绝后者。

同时保留两个收益边界，避免在 BOOM v3 上因寄存器压力回退：

- loop 内含 `Call` 时拒绝创建递推指针，避免指针 live range 跨 call 后被迫占用
  callee-saved register；
- 对“exit 经过 preheader 再 reenter”的嵌套 loop，要求 candidate 至少出现两次。
  单次 prefixed load/store 仍交给普通地址计算，避免为一个访问额外引入 preheader
  init、latch update 和 live pointer。

## 2026-05-23 loop rotation for BOOM frontend

`LoopRotate` 在 loop-address、scalar-strength、reduction、unroll 和 call-hoist
之后运行，只改变最终 CFG 形态。它识别唯一 goto preheader、单 backedge、
单 loop entry、header 只含短 compare/copy temp 链的 top-tested loop，把
latch 的 `goto header` 改成复制 header 条件计算后的 `SwitchBool`。原 header
保留首次 zero-trip 检查，latch 负责后续迭代的 bottom-test。复制时会给 latch
条件链创建 fresh temp，避免同一个 compare vreg 同时被 header/latch 使用，从而
保持后端 compare-branch fusion。当前 pass 只面向纯标量热循环：含本地聚合
object 的函数直接跳过，loop body 中出现 load/store/call 也拒绝。crypto
performance 子集曾暴露过在大栈帧局部数组函数中旋转内存 loop 会产生错误输出，
因此这条限制是 correctness guard，不是性能启发式。

这个 pass 来自 performance FPGA `optimization_scheduling1/2`：本地 QEMU
几乎不回退，但 BOOMv3 FPGA 会放大每轮 `latch jump + header branch` 的前端
成本。后端 lowering 也配套处理 `true_target == current_block`，将这种自循环
降成“条件为真跳回当前 block，退出走 fallthrough jump”的方向，使布局和 asm
cleanup 能删除退出方向的无条件跳转，最终热循环只有一条条件回跳。

## 后续方向

迁移阶段已经结束。后续不再新增“临时后端”或恢复 AST 发射路径，重点是：

- 先维持 correctness gate，全量 functional/h_functional 必须为 0 fail；
- 用现有 benchmark artifact 和 `scripts/bench-hotspots.sh` 定位低分簇；
- 继续在 MIR/SSA/LIR 明确边界上补小 pass；
- 将复杂循环、MemorySSA、图染色寄存器分配和大范围 alias analysis 留到
  LIR/SSA 选择稳定且有 verifier/成本模型支撑之后。

更细的任务拆分见 `docs/next-design.md`。
