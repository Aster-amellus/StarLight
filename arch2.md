SysY2022 公开资料可以确认：SysY 是面向编译系统设计赛的 C 子集，支持全局变量、常量、函数，支持 int、float 及其多维数组；int 是 32 位有符号数，float 是 32 位单精度浮点数；I/O 通过运行时库完成而不是语言内建。 公开教学资料也把 Mem2Reg、寄存器分配、循环优化列为性能提升的主要方向，但这恰恰意味着这些已经是“标配”，不能作为差异化核心。

往届强队的信息很关键。SUSTech 2023 RISC-V 特等奖队伍 CMMC 公开分享提到，他们大量投入测试，使用 csmith 级别的随机测试和形式化验证，并做了微架构感知后端优化，研究了分支预测、预取、乱序执行、寄存器重命名、指令融合、延迟/吞吐、cache/TLB 等；他们还明确提到，由于规则限制，没能充分探索类似 AutoTVM 的超参数搜索/PGO。 这说明你要差异化，不能只做 mem2reg、GVN、LICM、unroll，而要把重点放到：验证体系、内存优化、后端调度、profile-free 预测、轻量 PGO/auto-tuning、向量预留接口。

目标机器 BOOM v3 是乱序 RISC-V 核；公开 BOOM 资料说明 BOOM 是开源 RV64GC 乱序核，SonicBOOM/BOOMv3 版本强调更高 IPC，包含 TAGE 分支预测、多级 BTB、改进 RAS、短前向分支内部谓词化、较强的 LSU 等特性。 对你而言，这意味着后端不能只按“顺序五级流水”优化；更重要的是减少长依赖链、改善分支布局、暴露 ILP、控制寄存器压力、改善内存局部性。

LLVM 的可借鉴点很明确：LLVM IR 是 SSA-based、类型安全、低层但灵活的中间表示，要求 def dominate use，并由 verifier 检查 IR 合法性；LLVM 优化通过 pass 实现，并区分 analysis、transform、utility pass；LLVM 后端把目标无关的代码生成算法和目标相关描述分离。 LLVM MIR 作为机器级 IR 的可读序列化格式，主要用于测试代码生成 pass，这对你非常值得借鉴：TIR/MIR 都必须可打印、可 round-trip、可做 golden test。

2. 总体架构：三层 IR，不做一层万能 IR

建议架构如下：

Source
  ↓
Lexer / Parser
  ↓
AST
  ↓ name/type/const eval
HIR  高层、保留语义，便于报错
  ↓ lower
TIR  Typed SSA IR，目标无关优化核心
  ↓ legalize + instruction selection
MIR  Machine SSA / RV64-like IR，后端优化核心
  ↓ regalloc + frame + post-RA
RV64GC Assembly

不要把 AST 直接降到 RISC-V，也不要把所有优化塞进一个“IR”。合理分层是：

HIR 负责语言语义、类型检查、常量表达式、数组初始化、运行时库声明。

TIR 负责所有目标无关优化：SSA、mem2reg、SROA、GVN、SCCP、LICM、loop transform、array scalar replacement、vector-ready lowering。

MIR 负责机器约束：RV64GC 指令选择、虚拟寄存器、调用约定、栈帧、寄存器分配、spill、指令调度、块布局、汇编打印。

这个设计接近 LLVM 的“IR + CodeGen/MIR”思想，但要比 LLVM 小很多。MLIR 的 dialect 思路可以借鉴，但不建议在比赛里完整复刻 MLIR；你可以只借鉴它的“方言隔离、canonicalize pattern、affine/vector/memref 抽象”。MLIR 的 affine/vector/memref dialect 和 canonicalizer 主要价值在于：把复杂循环/数组/向量问题变成局部可验证规则，而不是把 pass 写成互相踩状态的巨型函数。

不建议把全编译器做成 Sea-of-Nodes。V8 TurboFan 曾经是典型 Sea-of-Nodes 优化编译器，但 V8 近年公开说明正在离开 Sea-of-Nodes，原因包括开发、调试、维护复杂度。 你可以在 TIR 内部使用“局部表达式 DAG / e-graph / value numbering”，但主 IR 应该保持 CFG-SSA。

3. TIR 规范：Typed SSA + 显式内存 + 可验证 CFG

TIR 是你的中端核心。它应该是目标无关、强类型、SSA、CFG 显式、内存语义显式的 IR。建议采用 block argument 风格，而不是传统 phi 指令；打印时也可以显示为 phi。block argument 对 Rust 实现更干净，后续 phi elimination 也更自然。

3.1 TIR Module
module target = "rv64gc" datalayout = "little,riscv64"

global @g0 : i32 = 0, align 4
global @a  : [1024 x i32] = zeroinit, align 16

declare @getint() -> i32 [readonly=false, side_effect]
declare @putint(i32) -> void [side_effect]

func @main() -> i32 [export] {
  ...
}

顶层对象：

Module {
    target: TargetSpec,
    globals: IndexVec<GlobalId, Global>,
    funcs: IndexVec<FuncId, Function>,
    externs: IndexVec<ExternId, ExternFunc>,
}

核心 ID 全部用 newtype，不要裸 usize：

struct FuncId(u32);
struct BlockId(u32);
struct InstId(u32);
struct ValueId(u32);
struct GlobalId(u32);

这比到处传 usize 更适合 AI 协作，因为类型系统会阻止大量“拿 BlockId 当 ValueId”的低级错误。

3.2 TIR Type
type ::= void
       | i1
       | i32
       | f32
       | ptr
       | array<T, N>
       | vector<T, N>

建议 ptr 在 TIR 里先做 opaque pointer，不做 ptr<T>，但 gep 携带 element type。原因是数组降维、函数参数数组退化、全局数组地址传递时，typed pointer 很容易把前端类型污染到中端。LLVM 也已经转向 opaque pointer 路线；你这里可以更简单：内存访问指令带被访问类型。

%p = gep @a : ptr, indices [%i, %j], elem = i32, shape = [32, 32]
%x = load i32, ptr %p, align 4
store i32 %v, ptr %p, align 4
3.3 TIR Value 与 Instruction

TIR 指令分类：

Pure:
  iconst, fconst
  iadd, isub, imul, sdiv, srem
  fadd, fsub, fmul, fdiv
  icmp, fcmp
  and, or, xor, shl, lshr, ashr
  select
  sitofp, fptosi
  extract, insert, splat

Memory:
  alloca
  gep
  load
  store
  memcpy
  memset

Call:
  call

Terminator:
  br
  condbr
  switch       // 可选，不必第一版实现
  ret
  unreachable // 可选

整数语义建议这样定义：

i32 add/sub/mul 默认采用二补码 wrap 语义。
优化 pass 不得假设 signed overflow UB。
只有证明无溢出时，才能给指令附加 nsw/nuw 标记。
sdiv/srem 对除零为 UB-like trap；优化不得凭空制造除零。

这么做牺牲少量激进优化，但大幅降低误优化风险。比赛里错误答案比慢更致命。

浮点语义建议默认 IEEE754 严格语义，不默认 fast-math。可以提供内部属性：

fadd.fast
fmul.fast
contract   // 允许 a*b+c -> fmadd.s

但只有在你确认评测容忍误差或规则允许时再开。RV64GC 有 F/D 扩展，但 fmadd.s 改变一次舍入行为，严格语义下不总是等价。

3.4 TIR CFG

函数格式：

func @sum(%n: i32, %p: ptr) -> i32 {
^entry:
  br ^loop(%0: i32, %0: i32)

^loop(%i: i32, %acc: i32):
  %c = icmp slt %i, %n
  condbr %c, ^body, ^exit(%acc), prob [0.95, 0.05]

^body:
  %addr = gep %p, [%i], elem = i32
  %x = load i32, ptr %addr, align 4
  %acc2 = iadd %acc, %x
  %i2 = iadd %i, 1
  br ^loop(%i2, %acc2)

^exit(%r: i32):
  ret %r
}

TIR verifier 必须检查：

1. 每个 block 只有一个 terminator。
2. terminator 只能出现在 block 末尾。
3. SSA def dominates all uses。
4. block argument 数量、类型与 predecessor 传参一致。
5. load/store 类型、align 合法。
6. gep shape/index 合法。
7. function call 参数与声明匹配。
8. critical edge 在需要插入 copy/phi-lowering 前必须 split。
9. pass 后不能留下 unreachable value / dangling inst / broken CFG。

LLVM 文档明确强调 IR well-formedness 和 def-use dominance 由 verifier 保证；你应把这个机制作为架构核心，而不是 debug 辅助。

3.5 TIR Memory Model

内存对象分类：

StackObject: alloca 产生，函数内私有。
GlobalObject: 全局变量。
ParamObject: 函数参数传入的 ptr。
UnknownObject: 外部 call 可能触碰。

Alias 分析第一版不要复杂化，建议做分层：

MustAlias:
  同一个 alloca/global + 相同常量 offset。

NoAlias:
  不同 alloca。
  alloca 与 global。
  不同 global。
  标记 noalias 的局部对象。
  只读 runtime 函数不写内存。

MayAlias:
  参数指针之间。
  参数指针与 global，除非证明。
  复杂 gep。

在这个基础上实现 MemorySSA 或简化版 MemoryDef/MemoryUse 链：

store -> MemoryDef
load  -> MemoryUse
call  -> MemoryDef or MemoryUse depending attrs

MemorySSA 的收益很大：DSE、LICM、load forwarding、GVN across memory 都会变得清楚，而不是靠一堆临时 map 猜。

4. MIR 规范：Machine SSA，先虚拟寄存器，后物理寄存器

MIR 是后端核心。它不应该还是 LLVM-like TIR，也不应该一上来就是文本汇编。建议分两态：

MIR<PreRA>  : machine SSA + virtual registers + frame objects + pseudo ops
MIR<PostRA> : physical registers + stack offsets + resolved branches

LLVM MIR 的主要用途之一就是把机器 IR 序列化出来，方便测试后端 pass。你也应该把 MIR 打印作为一等功能：--emit-mir-before-ra、--emit-mir-after-ra。

4.1 MIR 基本结构
mfunc @foo(i32, f32) -> i32
  frame {
    fi0: size=16 align=16 kind=spill
    fi1: size=4  align=4  kind=local
  }

mbb0:
  livein a0:gpr, fa0:fpr
  %0:gpr = COPY a0
  %1:fpr = COPY fa0
  %2:gpr = ADDIW %0, 1
  BNE %2, x0, mbb1, mbb2 [prob=0.90]

mbb1:
  ...
  J mbb3

mbb2:
  ...
  J mbb3

mbb3:
  %r:gpr = PHI [mbb1: %a], [mbb2: %b]
  COPY a0, %r
  RET implicit a0
4.2 Register Class
GPR  : x0-x31, integer/pointer
FPR  : f0-f31, float
VREG : virtual register before RA

SysY 的 i32 放在 RV64 的 GPR 中。建议维护一个强不变量：

所有 i32 计算结果在 GPR 中保持合法 32-bit sign-extended 形式。

也就是说，能用 addiw/subw/mulw/divw/remw 就不要随意用 64 位 add/sub/mul。这样比较、返回、store i32 都更安全。

RISC-V psABI 规定整数参数寄存器为 a0-a7，其中 a0/a1 也用于返回值；浮点 ABI 下浮点参数使用 fa0-fa7。 你的后端要显式建模 calling convention，而不是在 asm printer 里临时拼。

4.3 MIR 指令集

MIR 先保留 pseudo，再逐步 legalize。

核心 pseudo：

COPY
PHI
CALL
RET
LOAD_STACK
STORE_STACK
ADJSP
SELECT_CC
BR_CC
LI
LA_GLOBAL

RV64GC lowered ops：

Integer:
  ADDI, ADDIW, ADD, ADDW, SUB, SUBW
  MULW, DIVW, REMW
  AND, OR, XOR
  SLLIW, SRLIW, SRAIW, SLL, SRL, SRA
  SLT, SLTU, SLTI, SLTIU

Memory:
  LW, SW
  LD, SD
  FLW, FSW
  FSW, FLW

Float:
  FADD.S, FSUB.S, FMUL.S, FDIV.S
  FEQ.S, FLT.S, FLE.S
  FCVT.W.S, FCVT.S.W
  FMV.W.X, FMV.X.W

Branch:
  BEQ, BNE, BLT, BGE, BLTU, BGEU
  JAL, JALR

决赛 SIMD/RVV 不要硬塞进普通标量后端。TIR 保留 vector<T,N>，MIR 加一个独立 VectorLowering trait。等官方 SIMD 文档公布后，只替换 vector legalizer 和 instruction selector，不动 scalar optimizer。

5. Pass 管线设计

你的 -O1 不应该只是一个 Vec<Box<dyn Pass>> 乱跑。要做一个小型 PassManager：

trait Pass {
    fn name(&self) -> &'static str;
    fn run(&mut self, f: &mut Function, am: &mut AnalysisManager)
        -> Result<PreservedAnalyses, CompileError>;
}

trait Analysis {
    type Output;
    fn compute(f: &Function) -> Self::Output;
}

每个 pass 声明：

requires:  DominatorTree, LoopInfo, AliasAnalysis
preserves: CFG | SSA | DomTree | LoopInfo | MemorySSA
invalidates: ...
precondition: Function is in SSA
postcondition: verifier passes

调试模式下每个 transform pass 后都跑 verifier。release 模式可以只在关键阶段跑，但比赛开发期必须“每 pass 验证”。

5.1 推荐 TIR O1 管线
TIRBuild
  -> Verify

CanonicalizeCFG
  -> SplitCriticalEdges
  -> Mem2Reg
  -> SROA
  -> InstCombine
  -> SCCP
  -> SimplifyCFG
  -> DCE / ADCE
  -> Verify

EarlyInline
  -> FunctionAttrs(pure/readonly/norecurse)
  -> GlobalOpt
  -> IPSCCP-lite
  -> Verify

LoopSimplify
  -> LCSSA-like form             // 可选，但做循环优化会舒服
  -> IndVarCanonicalize
  -> ScalarEvolution-lite
  -> LICM
  -> LoopStrengthReduce
  -> LoopUnswitch-lite
  -> LoopPeeling
  -> LoopUnroll
  -> LoopInterchange-simple
  -> LoopVectorize/SLP           // 决赛开
  -> Verify

MemorySSA
  -> GVN / PRE
  -> LoadForwarding
  -> DSE
  -> ArrayScalarReplacement
  -> Verify

LateInstCombine
  -> Reassociate-safe
  -> SimplifyCFG
  -> BranchProbabilityAnnotate
  -> FinalDCE
  -> Verify

LLVM 的 pass 文档明确把优化组织为 pass，并区分 analysis/transform；LLVM 自身也有大量标量、循环、向量、后端 pass 可参考。

5.2 推荐 MIR 管线
TIR -> LegalizeTypes
    -> InstructionSelect
    -> MIR Verify

PreRA:
    -> MachineCSE
    -> MachineLICM-lite
    -> Peephole
    -> BranchFold
    -> BlockLayout
    -> PreRAScheduler
    -> LiveIntervals
    -> RegisterAllocation
    -> SpillRewrite
    -> PhiElimination
    -> TwoAddress?       // RISC-V 基本不用，但 COPY coalescing 需要
    -> Verify

PostRA:
    -> PrologueEpilogueInsertion
    -> FrameIndexElimination
    -> PostRAPeephole
    -> PostRAScheduler-lite
    -> RelaxBranch
    -> AsmPrinter

LLVM 后端把寄存器分配、调度、栈帧等算法和目标描述分离，这个设计必须借鉴。

6. 重点优化：哪些是标配，哪些是差异化
6.1 标配但必须做扎实

这些往届基本都会做，但你不能不做：

Mem2Reg
SROA
Constant Folding
InstCombine
DCE / ADCE
SCCP
GVN / CSE
SimplifyCFG
Function Inline
LICM
Loop Unroll
Loop Strength Reduction
Register Allocation
Peephole

可参考 LLVM 源码位置：

llvm/lib/Transforms/Utils/Mem2Reg.cpp
llvm/lib/Transforms/Scalar/SROA.cpp
llvm/lib/Transforms/InstCombine/
llvm/lib/Transforms/Scalar/SCCP.cpp
llvm/lib/Transforms/Scalar/GVN.cpp
llvm/lib/Transforms/Scalar/NewGVN.cpp
llvm/lib/Transforms/Scalar/ADCE.cpp
llvm/lib/Transforms/Scalar/SimplifyCFGPass.cpp
llvm/lib/Transforms/Scalar/LICM.cpp
llvm/lib/Transforms/Scalar/LoopStrengthReduce.cpp
llvm/lib/Transforms/Scalar/IndVarSimplify.cpp
llvm/lib/Transforms/Scalar/LoopUnrollPass.cpp
6.2 真正值得做的差异化优化

第一，MemorySSA + 精准 DSE/load forwarding。很多学生编译器的 DSE 只会删同一 basic block 内的死 store。你应该做到跨 block、跨 loop preheader、结合 alias 的 DSE。数组和局部 alloca 很多时，这个收益明显。

第二，Array Scalar Replacement。SysY 性能样例常有小数组、局部数组、固定下标、多维数组。对如下模式：

int a[4];
a[0] = x;
a[1] = y;
return a[0] + a[1];

直接拆成 SSA scalar。更进一步，对小型固定大小数组做 partial scalarization：

a[0] -> %a0
a[1] -> %a1
unknown index 出现时才 materialize

第三，SCEV-lite。完整 Scalar Evolution 很复杂，但你只需要识别：

i = phi(init, i + step)
bound = constant / param / affine expression
trip_count = ceil((end - init) / step)
array index = base + i * stride + const

有了这个，LICM、LSR、unroll、interchange、bounds simplification、address strength reduction 都能变强。

第四，Loop Interchange / Tiling 的窄实现。不要做完整 polyhedral，但可以做 2 层完美循环嵌套：

for i
  for j
    A[i][j]

如果内层不是 stride-1，就交换。Polly 作为 LLVM 的 polyhedral/data-locality optimizer，会做 tiling、fusion、SIMD 暴露等，这个方向是成熟的，只是你应实现一个极小子集。

第五，后端 block layout。Profile 不可用时，用静态分支概率：

loop backedge: hot
loop exit: cold
null/error-like branch: cold
then block 小、else block 大：倾向小块 fallthrough，减少跳转
return early: cold unless in loop

目标是让 hot path fallthrough，减少 taken branch 和 I-cache 抖动。BOOM 有较强分支预测，但错误布局仍会导致 fetch/BTB 压力；BOOMv3 公开资料强调 TAGE、多级 BTB、RAS 等分支预测结构，因此布局优化仍有意义。

第六，后端调度和 ILP。BOOM 是乱序双发射/超标量，但不是无限乱序。对 reduction：

sum += a[i];

unroll 后用多累加器：

s0 += a[i]
s1 += a[i+1]
s2 += a[i+2]
s3 += a[i+3]
sum = s0+s1+s2+s3

这比单 accumulator 长依赖链更适合乱序核。BOOM 的 LSU 文档显示其 load/store 队列和内存执行结构相对复杂，因此把地址计算提前、减少 store-load alias 不确定性、暴露独立 load 都是有效方向。

第七，寄存器分配不要只做朴素 linear scan。第一版可以 linear scan，但最终建议实现：

SSA-based live interval
copy coalescing
rematerialization
spill weight = loop_depth_weight * use_count / interval_length
split around loop

可参考 LLVM RegAllocGreedy.cpp、LiveIntervals.cpp，也可参考 Cranelift/regalloc2。regalloc2 是 Rust 写的通用寄存器分配器，来源于 IonMonkey backtracking allocator，并带 fuzz/checker 思路；即使不用库，也值得抄设计。 SSA 形式下 interference graph 有 chordal 性质，存在更快的着色思路，但工程上 spill/coalescing 仍是难点。

7. 更“暴力”的优化：能做，但要控制风险
7.1 PGO / Auto-tuning

你说的难点是对的：编译器运行在 x86-64，目标程序跑在 RV64 BOOM FPGA 上。传统“在目标机跑 profile 再反馈编译”的 PGO 在比赛里不稳定，尤其隐藏测试不可 profile。

但可以做三种变体。

第一，public-perf PGO。对公开性能样例，你可以在本地生成 RV64 程序，在 QEMU、Spike、或真实板子上跑，收集函数热度、分支概率、loop trip count。然后生成一个 profile database：

hash(function normalized TIR) -> profile {
  branch_prob,
  loop_trip_count,
  hot_blocks,
  inline_decision,
  unroll_factor
}

隐藏测试匹配不到 profile 时自动退回静态启发式。

第二，source-level host instrumentation。把 SysY 降到一个 host interpreter 或 x86 instrumentation binary，收集“算法级 profile”：分支频率、loop trip count、数组访问 stride。虽然硬件不同，但 branch/trip count 与目标 ISA 无关。LLVM/Clang 生态也存在 sample profile / AutoFDO 这类用采样 profile 反馈优化的路线；甚至有讨论提到从一种架构收集的 sample profile 可以用于另一种架构，但目标相关收益需要谨慎评估。

第三，offline auto-tuning。对 pass pipeline 的参数做搜索：

inline_threshold
unroll_threshold
max_unroll_factor
lsr_aggressiveness
spill_weight_loop_multiplier
block_layout_threshold
vector_width/factor   // 决赛

SUSTech 2023 强队明确提到类似 AutoTVM 的超参数搜索/PGO 是他们受规则限制未充分探索的方向。 这是很好的差异化点。

7.2 BOLT-like 布局思想

LLVM BOLT 是 post-link optimizer，会利用 execution profile 做代码布局等优化。 你不需要实现 post-link BOLT，但可以借鉴思想，在 MIR 层做：

basic block reordering
hot/cold splitting
fallthrough maximization
branch inversion
function order by call graph hotness

因为你输出的是 assembly，不做链接后优化，所以在 MIR 里完成即可。

7.3 Equality Saturation / Superoptimizer

不要在线跑 SMT 求解器，会慢且风险高。正确做法是 offline 生成 peephole 规则。

可参考 Souper：它是面向 LLVM IR 的 superoptimizer，用 SMT 找缺失的 peephole。 可参考 egg：egg 是 Rust 的 e-graph/equality saturation 库，适合把大量等价表达式压缩在一个结构里搜索最优表达式。

工程落地方式：

offline:
  Souper/egg/Alive2 风格验证规则
  生成 rules.toml

compiler:
  只加载已验证 peephole
  pattern match TIR/MIR
  rewrite
  verifier

Alive2 可用于 LLVM 优化的 translation validation 思路，你不一定直接集成，但应该借鉴“每条变换规则要能验证”的精神。

7.4 MLGO-like 启发式

LLVM MLGO 用机器学习替换部分启发式，公开资料显示已用于 inlining-for-size 和 register allocation greedy eviction 等方向。 你不需要上复杂神经网络。更现实的是：

features:
  loop_depth
  block_freq_estimate
  inst_count
  callsite_arg_const_count
  callee_size
  live_range_length
  reg_pressure
  memory_op_count

model:
  small decision tree / linear model / table

用于：

inline or not
unroll factor
spill priority
block layout priority
vectorize or not

模型离线训练，编译器只读 JSON/静态表。

8. RISC-V / BOOM 后端具体策略
8.1 i32 选择 ADDIW/ADDW 系列

SysY int 是 32 位。RV64 上如果你用 64 位 add，高 32 位可能污染。建议：

i32 add  -> ADDW or ADDIW
i32 sub  -> SUBW
i32 mul  -> MULW
i32 div  -> DIVW
i32 rem  -> REMW
i32 load -> LW
i32 store-> SW

常量 materialization：

small imm12 -> ADDI/ADDIW x0, imm
large const -> LUI + ADDI(W)
symbol addr -> AUIPC + ADDI, or la pseudo
8.2 乘除常量优化

对 x * C：

C = power of two     -> shift
C = 2^k ± 1          -> shift + add/sub
small popcount const -> shift-add chain

对 unsigned/signed division by constant，可参考 Hacker’s Delight / LLVM：

llvm/lib/Transforms/Utils/IntegerDivision.cpp
llvm/lib/CodeGen/SelectionDAG/TargetLowering.cpp

但注意 signed negative、round toward zero。先做 positive constant 子集，别一口吃完整魔数除法。

8.3 地址强度削弱

TIR：

A[i * 4 + base]

MIR 不要每次 mul。循环里改成：

p = base
loop:
  load 0(p)
  p += 4

这是 Loop Strength Reduction 的后端收益点。LLVM 对应参考：

llvm/lib/Transforms/Scalar/LoopStrengthReduce.cpp
llvm/lib/CodeGen/CodeGenPrepare.cpp
8.4 分支与 select

RV64GC 没有通用条件移动。对短 diamond：

x = cond ? a : b;

有三种策略：

1. 保留 branch，布局 hot path fallthrough。
2. 对极短整数布尔表达式，用 slt/xor/and/or 合成 branchless。
3. 决赛如果 SIMD/扩展支持 predication，再下沉到向量/predicate。

不要盲目 branchless。BOOM 有强预测器，算术 branchless 可能增加依赖链。

8.5 浮点

实现基础：

f32 load/store -> FLW/FSW
f32 add/sub/mul/div -> FADD.S/FSUB.S/FMUL.S/FDIV.S
int -> float -> FCVT.S.W
float -> int -> FCVT.W.S

谨慎启用：

a*b+c -> FMADD.S

只有在允许 contraction 时开。否则可能错。

8.6 栈帧

栈帧模块独立，不要让每个后端 pass 自己算 offset：

FrameObject {
  id,
  size,
  align,
  kind: Spill | Local | OutgoingArg | SaveReg,
}

最终统一：

Prologue:
  addi sp, sp, -frame_size
  sd ra, offset(sp)
  sd s0, offset(sp)

Epilogue:
  ld ra, offset(sp)
  ld s0, offset(sp)
  addi sp, sp, frame_size
  ret

需要处理 frame size 超过 12-bit imm 的情况，用临时寄存器 materialize 大偏移。

9. AI-native 开发：让 AI 写局部 pass，不让 AI 破坏架构

你要的是“AI-native”，不是“让 AI 到处改”。设计原则是：接口窄、状态显式、错误可验证、文本 IR 稳定。

推荐 Rust 模块：

crates/
  compiler-driver/
  syntax/
  hir/
  tir/
  tir-opt/
  mir/
  backend-riscv/
  analysis/
  passmgr/
  diagnostics/
  testkit/

核心约束：

1. IR mutation 只能通过 Builder/Rewriter。
2. Pass 不允许直接改 CFG 边表和 def-use 表。
3. 每个 pass 有独立文件、独立测试、独立 verifier case。
4. TIR/MIR printer 输出稳定，作为 golden test。
5. AI 修改前先读 spec：docs/tir.md、docs/mir.md、docs/pass-contract.md。
6. 所有优化规则必须写成 pattern + precondition + replacement。

设计模式建议：

Entity Arena:
  Function/Block/Inst/Value 全部 ID 化，避免 Rc<RefCell<...>> 地狱。

Builder Pattern:
  TIRBuilder/MIRBuilder 负责构造合法 IR。

Typestate:
  Function<Raw>, Function<Ssa>, MachineFunction<PreRA>, MachineFunction<PostRA>。
  类型层面禁止在 PostRA 还出现 PHI/vreg。

Strategy:
  TargetLowering、CostModel、CallingConv、Legalizer 独立成 trait。

Command / Pipeline:
  Pass 是 command，PassManager 负责调度、统计、验证、dump。

Visitor:
  只用于只读遍历、printer、统计，不用于核心 mutation。

Rewrite Rule:
  InstCombine/Peephole 用声明式 pattern，不写巨型 match 嵌套。

不要滥用 GoF 设计模式。编译器最重要的模式其实是：IR 不变量 + pass contract + analysis invalidation + verifier。

10. 错误处理模型

分层处理：

Lexer/Parser:
  产生 Diagnostic，可恢复，尽量多报错。

Semantic:
  产生 DiagnosticBag，包含 span、expected、found、note。

HIR -> TIR:
  正常情况下 infallible。
  如果出现未支持语法，返回 UnsupportedFeature。

TIR/MIR Optimizer:
  不产生用户错误。
  只能产生 VerifyError 或 CompilerBug。

Backend:
  LegalizeError / UnsupportedTargetFeature / RegAllocError。

Driver:
  IoError / CliError / EmitError。

Rust 类型：

pub type CompileResult<T> = Result<T, CompileError>;

#[derive(Debug, thiserror::Error)]
pub enum CompileError {
    #[error("diagnostic errors")]
    Diagnostics(DiagnosticBag),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("unsupported feature: {feature}")]
    UnsupportedFeature {
        feature: &'static str,
        span: Option<Span>,
    },

    #[error("TIR verify failed after {pass}: {error}")]
    TirVerify {
        pass: &'static str,
        error: VerifyError,
        dump_path: Option<PathBuf>,
    },

    #[error("MIR verify failed after {pass}: {error}")]
    MirVerify {
        pass: &'static str,
        error: VerifyError,
        dump_path: Option<PathBuf>,
    },

    #[error("codegen error: {0}")]
    Codegen(CodegenError),

    #[error("internal compiler bug: {0}")]
    Internal(CompilerBug),
}

规则：

用户代码错误：Diagnostic，不 panic。
pass 写错：VerifyError / Internal。
不可恢复目标错误：CodegenError。
真正不可能状态：debug_assert!，但 release 不应无信息崩溃。

AI 协作时，VerifyError 要包含：

pass name
function name
broken invariant
value/block/inst id
pretty-printed TIR/MIR snippet

否则 AI 很难修。

11. 最后一个月如何适配决赛扩展

你的判断基本正确：如果只是文法扩展，多数是前端/HIR 问题；但如果加入向量类型和 SIMD，则会影响 TIR/MIR/backend。

预留接口：

TIR:
  vector<T, N>
  splat
  extract
  insert
  vector.add/mul/load/store
  mask/select

Analysis:
  LoopVectorizationPlan
  ScalarEvolution stride/trip-count

Backend:
  trait VectorLowering {
      fn legal_vector_types(&self) -> ...
      fn lower_vector_op(&self, op: VectorOp) -> ...
  }

初赛没有 SIMD 时：

vector<T,N> -> scalar expansion

决赛 SIMD 文档公布后：

vector<T,N> -> target vector instruction

LLVM 的 loop vectorizer 和 SLP vectorizer 是主要参考：loop vectorizer 处理循环，SLP 把多个相似 scalar op 合并成 vector op；LLVM loop vectorizer 还有 cost model、interleave、partial unroll、控制流 flatten 等能力。 RVV 方向可参考 LLVM RISC-V vector 文档和 RISCVInsertVSETVLI 一类后端逻辑。

12. 推荐源码/算法来源清单

中端：

LLVM:
  llvm/lib/Transforms/Utils/Mem2Reg.cpp
  llvm/lib/Transforms/Scalar/SROA.cpp
  llvm/lib/Transforms/InstCombine/
  llvm/lib/Transforms/Scalar/SCCP.cpp
  llvm/lib/Transforms/Scalar/GVN.cpp
  llvm/lib/Transforms/Scalar/NewGVN.cpp
  llvm/lib/Transforms/Scalar/LICM.cpp
  llvm/lib/Transforms/Scalar/LoopStrengthReduce.cpp
  llvm/lib/Transforms/Scalar/IndVarSimplify.cpp
  llvm/lib/Transforms/Scalar/LoopUnrollPass.cpp
  llvm/lib/Transforms/Scalar/LoopRotation.cpp
  llvm/lib/Transforms/Scalar/DeadStoreElimination.cpp

MLIR:
  mlir/lib/Dialect/Affine/
  mlir/lib/Dialect/Vector/
  mlir/lib/Dialect/MemRef/
  mlir/lib/Transforms/Canonicalizer.cpp

Polly:
  polly/lib/Transform/ScheduleOptimizer.cpp

后端：

LLVM:
  llvm/lib/CodeGen/SelectionDAG/
  llvm/lib/CodeGen/GlobalISel/
  llvm/lib/CodeGen/RegAllocGreedy.cpp
  llvm/lib/CodeGen/LiveIntervals.cpp
  llvm/lib/CodeGen/MachineScheduler.cpp
  llvm/lib/CodeGen/PeepholeOptimizer.cpp
  llvm/lib/CodeGen/PrologEpilogInserter.cpp
  llvm/lib/CodeGen/BranchFolding.cpp
  llvm/lib/CodeGen/MachineBlockPlacement.cpp

LLVM RISC-V:
  llvm/lib/Target/RISCV/RISCVISelLowering.cpp
  llvm/lib/Target/RISCV/RISCVInstrInfo.td
  llvm/lib/Target/RISCV/RISCVRegisterInfo.td
  llvm/lib/Target/RISCV/RISCVFrameLowering.cpp
  llvm/lib/Target/RISCV/RISCVExpandPseudoInsts.cpp
  llvm/lib/Target/RISCV/RISCVInsertVSETVLI.cpp
  llvm/lib/Target/RISCV/RISCVSchedule*.td

Rust/简洁后端：

Cranelift:
  cranelift-codegen 的 SSA IR、legalizer、isel、regalloc 接口。
  regalloc2 的 checker/fuzzing/backtracking allocator 思路。

Cranelift 的 IR 也是 SSA，要求 use 由 def dominate，这和你要做的 TIR verifier 思路一致。 Cranelift 本身定位为快速、安全、相对简单的后端，适合作为“不要过度 LLVM 化”的工程参考。

实验性优化：

Souper:
  offline superoptimizer，生成算术/bit peephole。

Alive2:
  优化规则 translation validation 思路。

egg:
  Rust e-graph/equality saturation，用于表达式重写搜索。

MLGO:
  inline/unroll/regalloc heuristic 的轻量模型化。

这些方向都有公开项目或论文基础，不是玄学。

13. 实施优先级

第一阶段，先做不会后悔的架构：

TIR SSA + verifier
MIR PreRA/PostRA + verifier
stable printer + golden tests
mem2reg + instcombine + DCE + CFG cleanup
朴素 RV64GC codegen

第二阶段，性能追平常规队伍：

SROA
SCCP
GVN
LICM
LSR
loop unroll
linear scan regalloc + coalescing
peephole
block layout

第三阶段，拉开差距：

MemorySSA
array scalar replacement
SCEV-lite
loop interchange / simple tiling
better regalloc with spill splitting/remat
BOOM-aware scheduling
public-perf profile database
offline auto-tuning

第四阶段，决赛扩展：

vector<T,N> TIR 全链路
scalar fallback
SIMD/RVV legalizer
SLP / loop vectorizer small subset

最终判断：你的核心竞争力不应是“多写几个 pass”，而是做一个可验证、可打印、可局部替换、后端微架构感知的编译器。往届常规优化大家都会做；你真正能拉开差距的是 MemorySSA、数组标量化、SCEV-lite、后端 block layout/调度、寄存器分配质量、以及 offline profile/auto-tuning。