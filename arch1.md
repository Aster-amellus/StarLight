可公开获取的必要信息
目前公开可确认的信息有三类。第一，近两届公开页面都显示编译系统实现赛包含 RISC-V 赛道，并且页面保留了“测试样例、运行时库与相关技术文档”等入口；同时，SysY2022 语言定义文档是公开可索引的。第二，往年技术方案明确写过“不允许直接使用 GCC、LLVM 等现有开源编译器及框架的源代码”；因此，你后面问到的“源代码来源”，在竞赛语境里更适合理解为算法、论文、公开文档、接口风格、测试思路与最小可复现原型，而不是直接搬运实现。第三，当前公开可检索的语言定义仍以 SysY2022 为主，这恰好进一步说明：语法变化必须被隔离在前端与 HIR→TIR lowering 层，否则决赛时会非常被动。

公开的 BOOM 文档与 SonicBOOM 论文给出的微架构画像也足够清楚：这是一个参数化的 RV64GC 乱序超标量核心，公开论文版本强调了 TAGE 分支预测器、支持多 load/cycle 的 LSU、以及明显的前端/缓存代价；论文还直接指出，L1 I-cache miss 至少会造成约 10 个周期的气泡，而更深层级 miss 很难完全被有限的乱序窗口隐藏。对这一类核来说，编译器最值钱的工作通常不是“多写几条 peephole”，而是让热路径更直、让分支更可预测、让内存独立性更显式、让代码和数据局部性更好。

RISC-V 官方 psABI 还给出了你后端必须遵守的硬约束：整数调用约定使用 a0-a7 传参与返回，s0-s11 是被调用者保存寄存器，栈在过程入口要保持 128-bit 边界对齐；如果未来决赛开放标准向量调用约定，官方文档也已经定义了向量寄存器的变体调用规范。与此同时，rdcycle 属于官方计数器扩展的一部分，这意味着你完全可以在目标机上构建真实硬件计数驱动的 profile/微基准测量链。

从已公开、可索引的队伍文档看，往届和近届选手的中后端路线确实高度收敛：中端一般采用 LLVM IR 或 LLVM-like SSA 思想，后端常见图着色/线性扫描寄存器分配，辅以常规中端 passes、块重排、栈重排、少量目标相关 peephole 和 ABI 修正。也就是说，你的差异化空间并不在“会不会做 SSA、GVN、图着色”，而是在于：你是否能把高层结构保留得更久、把 profile/layout/compressibility 引入成本模型、并且用更严格的 verifier/translation validation 把激进优化关在笼子里。

总体架构结论
现代做法并不是发明一个“万能 IR”，而是使用多层表示：LLVM 采用 SSA IR 与 Machine IR 分层，GCC 采用 GIMPLE 与 RTL 分层，而 RISC-V International 的官方规范则定义了 RV64GC、性能计数器与 psABI 约束。再加上 rustc 的 MIR 和 MLIR 的 multi-level IR 经验，最适合你这个比赛场景的并不是“一个 IR 打天下”，而是轻前端 HIR + 结构化 TIR + 机器 SSA 化 MIR + 文本汇编发射。这样做的直接收益是：语法变化主要停留在前端和 lowering；中端优化围绕 TIR；后端微架构感知围绕 MIR；两层通过明确契约连接，而不是彼此污染。

我不建议你上来就实现一个完整的 MLIR 方言系统，也不建议只做一个“几乎是汇编”的低级 IR。前者在竞赛周期里过重，后者又会过早丢失数组/循环/shape/纯度等高价值信息。最佳折中是“两层半”：AST/HIR 只负责语义正确；TIR 负责结构化优化；MIR 负责目标相关 lowering、调度、寄存器分配和汇编发射；必要时在 MIR 内部再区分 gMIR 与 sMIR 两个状态，分别对应“未选指令的机器级 SSA”和“已选指令的目标机器 SSA”。这和 LLVM 的 GlobalISel/gMIR→MIR 路线高度一致，但你可以把实现缩到比赛需要的最小集合。

在工程组织上，我建议用 Rust workspace 把边界写死，而不是留给人脑记忆。一个足够优雅也足够小的布局可以是：

text
Copy
compiler/
  crates/
    driver          // CLI、编译流水线编排、错误汇总、profile 入口
    source          // FileId、Span、SourceMap
    syntax          // lexer / parser / AST
    hir             // 名字解析、类型检查、常量表达式、内建函数
    tir             // TIR 数据结构、打印、解析、verifier
    tir_passes      // 中端 passes 与 analyses
    mir             // gMIR/sMIR 数据结构、打印、解析、verifier
    mir_passes      // 指令选择、调度、RA、peephole、frame lowering
    riscv           // ABI、寄存器类、指令描述、汇编发射
    diag            // 诊断结构与渲染
    profile         // 目标机 profile 格式、merge、热度摘要
    support         // arena、newtype index、smallvec、bitset、stats
这种布局不是为了“看上去很工程化”，而是为了让 AI 与人协作时始终能在小而稳定的接口面上工作。Rust API Guidelines 强调用类型承载语义、用 newtype 消除误用、用 builder 构造复杂对象，而 rustc/Salsa 体系则说明按需查询 + 不可变产物 + 精细缓存会让编译器代码更能长期维护。

我建议把 pass/analysis 关系设计成接近 LLVM New Pass Manager 的风格：analysis 独立缓存，pass 显式声明其前置条件与失效集合，任何能改 CFG 或改内存依赖关系的 pass 都必须在 debug 模式下强制跑 verifier。这样做的收益不是“更像 LLVM”，而是能把复杂度压到显式契约里：AI 生成一个 pass 时，必须同时写出 requires、preserves、verify_after 和 opt_remark，项目自然不容易变成屎山。

TIR 规范
我建议把 TIR 定义成结构化、类型化、CFG 形式、近 SSA 的中端 IR。它的核心目标不是再造一个小号 LLVM IR，而是故意比 LLVM IR 更高一点：保留多维数组对象身份、下标表达式、shape、纯度、只读/只写效果、循环规范化信息。MLIR 与 Polly 的经验都说明，只要中端仍然看得到“这是哪个数组”“这是哪一维”“这个循环 trip count 大致是什么”“这个访问能否写成 affine”，那么 tiling、fusion、scalar replacement、dependence testing、loop versioning、软件流水化前置分析、甚至数据布局推断都还做得动；一旦太早把它们打平成裸地址和裸 load/store，后面就只剩传统局部优化了。

在控制流上，我建议 TIR 统一进入一种规范化 loop form：每个自然循环都具备 dedicated preheader、header、single latch、显式 exits，且所有跨循环边界流出的值都在边界处“闭合”，理念上等价于 LLVM 的 LoopSimplify+LCSSA。这样做的价值非常直接：LICM、indvars、strength reduction、loop unswitch、loop versioning、trip-count 推理都会简单很多，SCEV 风格的分析也能稳定工作。

我建议 TIR 的对象模型固定为：Module 包含 GlobalObject 与 Function；Function 包含签名、效果摘要、CFG region、局部对象表与分析元数据；Value 用 SSA ValueId 表示；Block 用 BlockId；内存对象必须显式区分 global / stack / param / temp。最关键的一条规范是：任何数组参数在 TIR 中都必须先变成 memref 一类的高层引用对象，不能一进 TIR 就退化成 i64 原始地址。这条规范会直接决定你后面能不能做“依赖分析 + 布局/局部性优化 + 压缩感知地址生成”的组合拳。

类型系统建议最小化但要为决赛留门：基础类型为 i1 / i32 / i64 / f32 / index；复合类型为 memref<shape, elem, layout, storage>、vec<lanes, elem, kind> 和 tuple。其中 index 在 RV64 后端默认映射到 64-bit；vec 不能被写死成“当前不可用”，而要在中端先当成一等公民，即使初赛最终只把它们 scalarize。因为一旦决赛开放 SIMD，你只需要扩展 lowering 与 selector，而不需要重写整个 IR。psABI 已经证明“向量类值与向量寄存器/调用约定变体”是完全可以被正式建模的。

操作集合我建议分四类。其一是纯计算：const、icmp/fcmp、add/sub/mul/div/rem、min/max、bitcast、select、fma、cast。其二是结构化地址/内存：memref.subview、affine.apply、load、store、memcpy、fill、stack.alloc。其三是控制流：br、condbr、switch、ret、unreachable。其四是调用：call、call_pure、intrinsic。load/store/call 必须带效果标签，例如 readonly、writeonly、argmemonly、noalias_ret、norecurse、cold、hot、may_trap。其中一部分来自前端和内建库签名，一部分来自 IPA/summary 推导。

一个建议的最小文本规范如下：

text
Copy
module {
  global @A : memref<1024x1024xi32, global>

  func @sum_row(%a: memref<?x?xi32, param>, %n: i32, %row: i32) -> i32
    attrs { readonly_arg(0), nofree, nounwind } {
  bb0:
    %c0   = const.i32 0
    %idx0 = cast.index %c0
    br bb1(%idx0, %c0)

  bb1(%i: index, %acc: i32):
    %nidx = cast.index %n
    %cond = icmp.slt %i, %nidx
    condbr %cond, bb2, bb3

  bb2:
    %v    = load %a[%row, %i] : i32
    %acc2 = add %acc, %v
    %i2   = affine.apply (%i + 1)
    br bb1(%i2, %acc2)

  bb3:
    ret %acc
  }
}
这个格式最重要的地方不是“语法像不像某个现成 IR”，而是 load %a[%row, %i] 这样的结构化多维访问没有丢。你可以把 domination、LoopInfo、SCEV、MemorySSA、BlockFreq、AliasSummary、AffineAccessSummary 放在 side-table 里，而不是把所有分析结果硬塞到指令节点上；这样既便于 pass 编写，也更适合 AI 生成和 diff 审阅。

我建议 TIR 的 verifier 强制检查这些不变量：SSA 唯一定义；所有 memref 访问索引数量与 rank 匹配；call 的效果摘要与签名一致；循环必须满足 canonical form；不允许在 TIR 中出现未经标注的裸地址整数算术；任何可能改变求值顺序的 pass 都必须保持短路逻辑与浮点语义约束不变。你真正想要的是“TIR 可激进优化，但语义边界非常明确”，而不是“中端很灵活，但没人知道能不能变”。

MIR 规范
我建议把 MIR 定义成机器约束显式化但寄存器分配前仍保持 SSA 的 IR。这和“快接近汇编的三地址码”不是一回事。LLVM 的 CodeGen 与 GlobalISel 都表明，MachineInstr 在 RA 之前维持 SSA 非常有价值；Cranelift 的寄存器分配文档也明确把 live-range splitting、copy/spill/fill 建立在 SSA 值与 live range 的关系之上。对比赛实现来说，这意味着：你的后端优化、调度、压缩感知、寄存器压力估计，都应该尽可能发生在Machine SSA 阶段，而不是等 code 已经被 spill/copy 污染之后再亡羊补牢。

MIR 我建议分四个状态。gMIR：仍用通用 opcode，如 g_add、g_load、g_brcond，但值已经带低层类型与寄存器 bank。sMIR-SSA：已完成指令选择，变成目标 opcode 与 pseudo 的组合，仍是虚拟寄存器 SSA。sMIR-RA：完成寄存器分配、插入 spill/fill/copy、建立栈槽。sMIR-final：完成块重排、收缩包裹、prologue/epilogue、late peephole 与汇编发射前清洗。这个状态机与 LLVM 的 gMIR→MIR 路线一致，但你可以删掉比赛不需要的通用性。

MIR 的核心对象我建议固定为：MachineFunction、MachineBlock、VReg/PReg、StackSlot、Instr。每条指令除 opcode 和 operands 外，还必须携带一组后端元属性：may_load、may_store、has_side_effect、is_terminator、is_call、is_rematerializable、sched_class、latency、uops、register_bank_constraints、compressibility_mask。最后这一项非常重要：你不应该把“这条指令将来是否可能压缩”留给汇编器碰运气，而应该让 selector、RA 与 late peephole 都看见它。LLVM 关于 compressed ISA 的寄存器分配研究已经证明，把 compressibility 放进 RA 成本函数会实打实改善代码密度，而 RISC-V 工具链文档也确认 assembler 在启用 C 扩展时会尽可能自动压缩可压缩指令。

在 ABI 约束上，MIR 必须显式建模 lp64d 风格的调用约定：a0-a7 / fa0-fa7 入参返回，s0-s11 为 callee-saved，栈 16-byte 对齐，必要时建模返回值隐式地址参数。即使初赛阶段不使用 SIMD，我也建议现在就给 MIR 留出 GPR / FPR / VR 三类寄存器 bank，使向量 lowering 在决赛时仅成为 selector 与 ABI 层的局部修改，而不是全后端返工。

一个建议的 MIR 文本规范如下：

text
Copy
machine-func @sum_row abi(lp64d) frame(min-align=16) {
bb0(v0:gpr64, v1:gpr64, v2:gpr64):
  v3:gpr64 = LI 0
  v4:gpr64 = LI 0
  J bb1(v3, v4)

bb1(v5:gpr64, v6:gpr64):
  v7:gpr64 = BGE v5, v1 ? 0 : 1
  BNEZ v7, bb2
  J bb3

bb2:
  v8:gpr64 = SLLI v2, K_row_stride
  v9:gpr64 = SLLI v5, 2
  v10:gpr64 = ADD v0, v8
  v11:gpr64 = ADD v10, v9
  v12:gpr32 = LW v11
  v13:gpr32 = ADDW v6, v12
  v14:gpr64 = ADDI v5, 1
  J bb1(v14, v13)

bb3:
  RET v6
}
这个例子故意体现了两个设计点。第一，MIR 已经开始关心 LW/ADDW/SLLI 这样的目标相关 opcode 与寄存器 bank。第二，直到 RA 前它仍保留 SSA 参数化块入口，因此你可以在这个阶段做pre-RA scheduling、copy coalescing、compressibility-aware RA、shrink-wrap 准备、热块 trace 形成，而不是等寄存器和栈槽都固定之后再硬拧。

我建议 MIR verifiers 分阶段执行：gMIR verifier 检查 bank/LLT 一致性与伪指令合法性；sMIR-SSA verifier 检查目标 opcode、物理约束、call clobber 集；sMIR-RA verifier 检查 no-vreg、栈槽大小/对齐、callee-saved 保存恢复完整性；sMIR-final verifier 检查 CFG 终结、块顺序、分支可达性与汇编发射前约束。后端 bug 最可怕的地方恰恰在于“能跑过一些点但在少量 case 上 silently miscompile”，所以 verifier 不是锦上添花，而是使激进优化可持续的前提。

AI-native 开发与错误处理
如果目标是“架构优雅，且适合 AI 协作开发”，我最推荐的不是某个单独设计模式，而是一组互相咬合的约束。第一，用不可变 IR 节点 + arena/newtype ID，杜绝把“索引”“值”“块”“对象”“栈槽”混成同一种整数。第二，builder 只负责构造，analysis 只负责读，transform pass 只拿 &mut Function 与一组显式 analysis 句柄，严格践行 command-query separation。第三，把 pass 前置条件、后置不变量、失效分析都写成代码而不是写在脑子里。Rust API Guidelines 对 newtype、builder、以类型承载语义的强调，加上 rustc/Salsa 式按需查询，正好适合这种风格。

所谓 AI-native，我建议你把“面向 LLM 的可观察性”当成一等需求：每个 pass 自动导出输入 IR 快照、输出 IR 快照、verify 结果、变换计数、missed/performed optimization remarks。LLVM 的 remarks 文档已经证明，“优化成功了什么、为什么没做成”本身就是高价值接口；对你的项目来说，这些 artifact 既是调参依据，也是喂给 AI 的上下文。和让 AI 直接在大仓库里乱改相比，让它围绕“某个 pass 的前后快照 + verifier 报告 + missed remark”工作，成功率会高很多。

错误处理方面，我建议强行分成三类。第一类是用户错误：词法、语法、类型、未定义符号、常量折叠中的除零、非法数组使用等，这些都应该以 DiagnosticBundle 形式被收集，附带 Span、source snippet、修复建议，由 driver 统一渲染。第二类是环境错误：I/O、路径、profile 文件损坏、外部汇编/链接调用失败，这类错误应通过 Result<T, E> 返回到 driver，但不需要 span-rich 诊断。第三类是编译器内部错误：IR 不变量破坏、analysis 与 IR 不一致、selector 进入不可能状态，这类错误在 debug 下应 panic!/assert 以尽早暴露，在 release 下则包装成 IceError { phase, pass, function, dump_path }，由 driver 统一打印为内部编译器错误。Rust 关于 recoverable/unrecoverable errors 的区分、API Guidelines 对 “Errors/Panics” 文档化的要求，以及 rustc 对诊断与 lint 的分层，正是这里最值得借鉴的风格。

具体到接口语义，我建议写得比一般竞赛项目更严格。前端接口只返回语义级结果或 DiagnosticBundle；中端/后端 pass 不打印任何东西，只返回 PassOutcome 或 IceError；driver 是唯一负责渲染和退出码的人。这样你整个项目的错误传播路径会非常干净：

rust
Copy
fn parse(input: &SourceFile) -> Result<Ast, DiagnosticBundle>;
fn lower_hir(ast: Ast) -> Result<Hir, DiagnosticBundle>;
fn build_tir(hir: &Hir) -> Result<TirModule, IceError>;
fn run_tir_pipeline(m: TirModule, cfg: &OptConfig) -> Result<TirModule, IceError>;
fn lower_mir(m: &TirModule, tm: &TargetMachine) -> Result<MirModule, IceError>;
fn run_mir_pipeline(m: MirModule, cfg: &OptConfig) -> Result<MirModule, IceError>;
fn emit_asm(m: &MirModule, out: &mut dyn Write) -> Result<(), IoError>;
这套语义会直接阻止很多“屎山化”模式：某个库层突然自己 eprintln!，某个 pass 一边分析一边偷偷修 CFG，某个 selector 遇到异常静默降级，某个 verifier 失败仍继续编译。对 AI 而言，接口越窄、失败模式越类型化、日志越机器可读，越不容易写出一团缠绕逻辑。

最后，我会额外加一条团队规则：任何会改变 CFG、调用图、内存效果、寄存器 bank、栈帧布局的 patch，都必须同时提交 verifier 变更与测试。这条规则看似麻烦，但它恰恰是阻止“先把功能拼出来，以后再补规范”的关键；编译器项目一旦在 IR 契约上松动，后面所有分析都会一起烂掉。

优化策略与算法来源
公开可见的队伍方案已经把“常规标准套件”做得很像了，所以真正值得你投入的，是那些对 BOOM v3/RV64GC 特别有意义、但在公开队伍文档中并不常见地被明确提到的优化方向。下面按优先级给出我认为最值钱的一组。

结构化内存 TIR 与 Polly-lite 循环优化。 先做的不是更多 peephole，而是让 TIR 保留 memref + affine-ish index + canonical loop。算法骨架可以是 LoopSimplify/LCSSA + SCEV + MemorySSA + 对象级 alias summary，先覆盖最常见的“同 base、仿射下标、可证明不相交”的 case，再逐步加 loop versioning 与 runtime alias checks。实现上不必上完整 polyhedral 框架，但要保留足够结构，让 strip-mining、tiling、fusion、scalar replacement、load/store motion 仍有抓手。最值得读的公开材料是 Polly 架构文档、MLIR rationale，以及 LLVM 的 ScalarEvolution/LCSSA/MemorySSA 文档。

压缩感知寄存器分配。 这是我最建议你做、而且最像“比赛差异化杀手锏”的项目之一。算法上可以几乎照着 KIT 那篇 LLVM 论文的四点落地：优先分配潜在可压缩 use 多的虚拟寄存器；选物理寄存器时最大化可压缩指令数；spill 决策把 compressibility 纳入成本；允许为了获取更多 16-bit 指令而引入少量额外 copy。因为 BOOM 论文明确指出前端和 I-cache miss 很昂贵，而 RV64GC 的 assembler 又会在 C 扩展可用时自动压缩可压缩指令，所以代码密度并不只是“省空间”，它也是前端吞吐与指令局部性的优化。算法来源已经非常直接：压缩感知 RA 论文本身就是最佳起点。

目标机采集、主机消费的 PGO。 x86-64 编译、RV64 运行并不是 PGO 的根本障碍，因为 profile 反映的是程序路径热度，而不是 host ISA。实践上，我建议实现一个极简版本：给 TIR 或 early MIR 边插计数器；输出仪器化 RV64 汇编；在 BOOM 目标机上运行；把计数缓冲导回主机；离线 merge 成 profile；下一轮编译用它驱动 inlining、block layout、if-conversion、unroll 阈值、cold splitting 与 spill penalty。LLVM/Clang 的 instrumentation PGO 文档和 profile format 文档给出了完整的工作流；甚至 bare-metal/非正常退出环境下，官方讨论也明确给出用 __llvm_profile_write_buf() 一类 API 把 profile buffer 手工导出的办法。你完全可以照这个思想做自己的轻量 profile 格式。

代码布局、热冷分裂与“分支预测友好”的 CFG 变换。 对 BOOM 这种已有强分支预测器的核心，所谓“分支优化”首先应该理解为让真正的热路径成为 fallthrough，其次才是 branchless 化。算法上，直接借鉴 Pettis–Hansen 风格的块链合并和函数重排，再加 cold splitting、tail duplication、jump threading 与 trace formation；如果有 profile，就按边频做链路构造；没有 profile，则用 loop 深度、后支配关系和块大小做近似。BOLT 和 LLVM 的 basic-block-sections/function splitting 给了很好的方向，但比赛不能依赖后链接二进制重写器，所以你应该把这些思想放在 MIR→asm 发射之前实现。

函数特化而不是盲目放大全内联。 SysY 场景下，很多热点 helper 的参数实际上长期是常量、固定维度或简单布尔 flag。与其把 inline 阈值一味拉大，不如做一个可控的 Function Specialization：当形参可被常量/shape 绑定时克隆函数专门版本，再让 SCCP、GVN、LICM、DCE 自然吃掉残余分支和检查。LLVM 已有明确的 FunctionSpecializer 入口可以当作算法读物；它的优势在于收益常常接近“内联后常量传播”，但代码膨胀更可控。

机器调度、收缩包裹与 BOOM 实测成本模型。 不要直接照搬通用 RISC-V 的调度启发式，更不要在不知道真实延迟/资源冲突的情况下手写一堆 magic numbers。更好的路线是做一个小型“BOOM calibration harness”：在目标机上用 rdcycle 测常见整数/浮点/加载/分支模式的 latency、throughput 和 pairing 现象，把结果回填到 MIR 的 sched_class/latency/uops 表里，然后做 pre-RA list scheduling、load-early scheduling 和 post-RA peephole。与此同时，把 shrink-wrapping 做好，把 callee-saved 保存/恢复尽量缩到真正需要它们的路径上。LLVM 的 llvm-mca、Machine Scheduler、sched model 和 shrink-wrap 文档就是很好的算法入口。

更暴力的优化应放在“局部且可验证”的空间里。 真正适合比赛的激进优化，不应该首先是复杂全局变换，而应该是局部整数/位运算/比较链的超优化：例如 branchless min/max/abs、比较链折叠、乘除常数化、三地址重组、掩码传播、cmp+branch 转更优分支形态等。离线可借 Souper 找候选重写，或用 egg 式 equality saturation 在受限表达式图里搜索更优等价式；上线前则用 Alive2 式 refinement checking 验证每条规则，确保“更激进”不会变成“更容易 miscompile”。这套路线恰好很适合 AI：让 AI 生成候选 rewrite，再让 SMT/translation validation 做裁判。

把 AI 用在启发式调优，而不是直接改 CFG。 如果你真的想 AI-native，最该让 AI 做的是读 opt remarks、分析 profile、调节 cost model、提议 pass order、挖掘 missed opportunities，而不是直接放任它修改中后端 IR。LLVM 的 MLGO 已经证明，内联与寄存器分配中的局部启发式可以被学习模型替换；在比赛里你不需要上完整训练基础设施，也可以用 BOOM 实测数据对 inline_bonus、ifcvt_max_len、unswitch_limit、spill_penalty_hot、compressibility_bonus 做贝叶斯搜索或 bandit 调优。把优化解释性与可追溯性保留住，AI 才不会把项目推向不可维护的方向。

关于分支预测、内存重排与 if-conversion 的直接结论。 我会采用“layout first，unswitch second，if-conversion last”的次序。BOOM 已经有强分支预测器，只有极短、纯计算、高度不可预测的分支才值得真的做 branchless 化；否则额外指令会伤害压缩率与寄存器压力。至于内存“重排”，我建议只在 AliasAnalysis/MemorySSA/对象级 dependence proof 足够强时做 guarded load/store motion、loop versioning 和 load hoisting；不要为了“激进”而在语义边界不清楚时随意搬运 load/store。LLVM 的 AliasAnalysis/MemorySSA/JumpThreading/IfConversion 路线，给出的其实正是这种“有证据地激进”的方法论。

如果你要问“可以参考 LLVM 的哪些优化”，那我会把第一梯队列为：mem2reg/sroa 思想、instcombine 风格代数化简、simplifycfg、sccp/ipsccp、gvn、licm、jump-threading、loop-rotate、lcssa、indvars、loop unswitch、function specialization、shrink-wrapping、machine scheduling、basic-block placement。其中真正值得你额外实现、并最可能拉开差距的，是前面已经展开的四项：结构化内存 TIR、压缩感知 RA、目标机 PGO、代码布局/热冷分裂。