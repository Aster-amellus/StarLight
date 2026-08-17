# StarLight 后端 Lowering 与 Scheduling 完整实施计划

- 状态：传统 SMS 的 correctness-first 子集已在显式 tune model 下实现；默认代码生成保持关闭
- 工作分支：`feature/modulo-scheduler`
- 实现基线：`09a9486`
- 更新日期：2026-08-18

## 0. 当前已实现边界

当前实现不是“对任意循环都尝试发射”的宽松版本。它接受经过证明的单 preheader、
单 latch、零起点 i32 单位步长 counted natural loop；一次语义迭代可以跨越由无条件边
连接的多个 basic block。控制 IV 若被纯整数条件或数据计算读取，会作为正式的
loop-carried recurrence 进入 DDG，而不是在 expansion 时错误丢弃。MIR 已证明安全的
条件 reduction 先 if-convert 为掩码计算；Machine 层仍保留双后继的条件不猜测执行，
直接回退标量。循环定义的标量 live-out 会在 epilogue 完全排空后，从最后逻辑迭代
对应的旋转寄存器 bank 恢复。

多出口只在能消除控制语义时进入 SMS：循环入口的 `iv == 常量` break 必须和正常退出边
汇合到同一个最终出口，并被严格证明为 `min(原 bound, 常量)`，因此不投机任何循环体
副作用。任意 data-dependent break、带独立 cleanup 的出口、call、fixed/implicit register、
vector/mask bank、未知 opcode 和不能证明的 CFG 都 fail closed。

已实现的闭环包括：跨迭代 RAW DDG、阶段重命名后的 register anti/output dependence
消除、保守 unknown-memory 顺序、同一正步长指针递推的精确 byte-range dependence、
RecMII/ResMII、有限搜索预算的 modulo reservation table、schedule verifier、短循环
标量 guard、prologue/kernel/epilogue、旋转寄存器的 parallel copy、生成块 schedule lock，
live-out 最终值恢复，以及与标量 baseline 对称的 pre-RA scheduling 和 GreedyRA/frame
回退门。SSA→LIR→Machine 保留 frame/global/unknown memory-object 合同；只有两个已知且
不同的对象能消除 alias edge，unknown 始终保守。Swing placement 使用 SCC、ASAP/ALAP、
mobility、recurrence score 和双向放置；最多四个 verified schedule 在真实 GreedyRA/frame
之后按稳定代价元组选优，小 DAG 的 exact search 只作为 completeness fallback。

微架构参数与 ISA 分离。`RiscvModuloSchedulerConfig` 默认关闭；只有调用者显式给出
issue width、整数单元容量、load/store 单元容量和必要的 opcode timing 后才允许发射。
未校准 BOOM v3 参数前，不存在冒充真实硬件的内建 tune。

## 1. 结论先行

本计划采用以下架构决策：

1. 第一版生产调度器只实现一套：**目标模型驱动、寄存器压力感知的双向 List Scheduler**。普通单向 List Scheduling 作为它的 DAG、ready queue 和测试基座，不作为另一条长期生产路径。
2. 暂不分别实现 IMS 和 SMS。若基线证明热点来自可软件流水的循环，则实现 **SMS**；它本身就从 `MII` 开始迭代 `II` 并重试 placement，因此吸收 IMS 最有价值的机制，不再维护第二套 modulo scheduler。
3. 调度的**合法性**主要来自通用依赖、别名、内存语义、隐式寄存器和屏障；调度的**收益性**强依赖微架构的延迟、发射宽度、执行资源、吞吐和寄存器容量。ISA 与微架构必须分开配置。
4. 借鉴 LLVM GlobalISel 的是“同一份低层 Machine 表示上的分阶段 lowering 和逐阶段不变量”，不是照搬 LLVM 名字，也不是新建 SelectionDAG 后端。StarLight 的推荐路线是：

   ```text
   MIR SSA
     -> target-independent LIR
     -> generic Machine IR（whole-function）
     -> legalization
     -> register-bank selection
     -> target instruction selection
     -> selected Machine IR
     -> optional loop software pipelining
     -> phi/parallel-copy lowering
     -> pre-RA bidirectional list scheduling
     -> GreedyRA
     -> bounded post-RA hazard scheduling
     -> frame/emission
   ```

5. 第一版局部调度不依赖 unrolling。unrolling 可以暴露跨迭代 ILP，但也会增加代码尺寸和寄存器压力；SMS 直接表达跨迭代重叠，通常应从 rolled loop 出发。两者必须做候选竞争，不能默认叠加。
6. RVWMO 不是“允许编译器任意重排内存”的许可证。语言级可观察行为、alias、volatile/atomic、call 和 trap/side-effect 边界先决定合法性；RVWMO 只决定选中 RISC-V 指令后，哪些 `aq`/`rl`/`fence` 约束必须进入依赖图。当前普通 SysY 生产路径没有原子语义入口，所以近期收益应来自更精确的非别名证明和更好的 load latency hiding，而不是删 fence。
7. SIMD/RVV 不进入第一版发射，但 generic type、register bank、调度资源和隐式状态模型必须预留 scalable vector、LMUL、mask、`VL/VTYPE`，避免未来重写调度器。

这套选择的性能/复杂度平衡点是：先把当前局部 load-use 交换器升级成可验证的通用 DAG scheduler；只有热点、目标模型和 loop-carried dependence 三项证据齐全后，才支付 SMS 的 CFG 扩张与寄存器压力成本。

## 2. 具体问题与已证明的代码路径

### 2.1 当前真实流水线

公共汇编入口是 `src/lib.rs` 的 `compile_to_asm_with_debug`：

```text
source
  -> HIR
  -> MIR
  -> MIR SSA / SSA cleanup
  -> deconstruct_lcssa
  -> lower_mir_ssa_to_lir
  -> optional LIR cleanup
  -> codegen::riscv::emit_program
  -> lower_lir_function_to_machine
  -> Machine transforms
  -> schedule_machine_function（pre-RA）
  -> GreedyRA / spill rewrite
  -> schedule_machine_function（post-RA）
  -> physical combines / frame / emission
```

关键事实：

- `src/lir/lower_ssa.rs` 在 LIR 构造期间执行 `insert_phi_copies`，因此当前 LIR 已退出 SSA。
- `src/lir/tree.rs` 只有 `I32`、`F32`、pointer 等标量 `MirType`，没有通用低层类型、vector type 或 register bank。
- `src/codegen/riscv/machine/lower.rs` 同时承担 LIR 翻译、ABI/call lowering、合法化、立即数展开、地址选择、比较/分支融合、常量除法等职责，阶段不变量不显式。
- `MachineOpcode` 已经是 `RvOpcode` 或 pseudo；`MachineInst` 有显式 operand 和 `implicit_uses`/`implicit_defs`，但没有 memory operand、ordering、alias identity、size/alignment 或 scheduling class。
- `Rv64GcTarget` 目前只描述 frame pointer 和可分配/保留寄存器，没有 pipeline 或 superscalar resource model；`RegClass` 只有 `Int` 和 `Float`。

### 2.2 当前已经有 Scheduling，但不是通用 List Scheduler

`src/codegen/riscv/machine/schedule.rs` 当前做两类基本块内改写：

- 把 load 跨过白名单内的独立整数指令向前移动；
- 在 load 和第一个依赖 use 之间插入最多两个独立工作，并在 post-RA 有界向后寻找物理整数 filler。

它已经正确考虑显式/隐式寄存器的 RAW、WAR、WAW，并保守拒绝 memory、call、CSR/system、浮点状态、AUIPC 和 pre-RA fixed-register 边界。现有 `tests/mir_riscv.rs` 覆盖 load hoist、load-use gap、store/load 顺序、CSR、fence、ABI 参数捕获和物理寄存器 hazard。

但它没有：

- ScheduleDAG；
- top/bottom ready queue；
- opcode latency 和 operand latency；
- issue width、micro-op 或 execution-resource reservation；
- critical-path、register-pressure 或 lifetime priority；
- 可证明的非别名 memory 重排；
- loop-carried distance、MII 或 modulo reservation table。

其中 `MAX_LOAD_USE_GAP = 2` 被写成全目标常量，不能代表未知的 in-order、superscalar 或 OoO 微架构。当前函数又同时在 pre-RA 和 post-RA 调用，两个阶段的成本与合法性边界没有通过 API 区分。

### 2.3 当前循环分析不足以直接实现 SMS

已有能力：

- `MachineLoopInfo` 能构造 CFG、自然循环、header、latch、preheader 和 nesting depth；
- MIR 侧有 alias、SCEV、affine access 和 bounded `DependenceQuery`；
- MIR 已有 simple unroll、unroll-and-jam 和压力守卫，可以暴露部分 ILP。

缺口：

- 当前 `DependenceQuery` 回答的是某个有限 lane schedule template 是否存在 RAW/WAR/WAW 反例，只返回 `Empty`、`Counterexample` 或 `Unknown`；它不提供 SMS 所需的精确 dependence edge、iteration distance 和 latency。
- 当前 LIR 提前把 phi 变成边复制，Machine 层没有可靠的 loop-carried recurrence 身份。
- `MachineLoopInfo` 不证明单 latch、单 exit、canonical induction、trip count 或可安全复制的 loop region。
- 没有 modulo kernel 的 prologue/kernel/epilogue 构造器、寄存器重命名器和 verifier。

因此不能从当前 `schedule.rs` 直接“加一个 `% II`”得到正确的 modulo scheduler。

## 3. LLVM 概念在 StarLight 中的准确映射

### 3.1 GlobalISel 做什么

LLVM GlobalISel 的典型阶段是：

```text
LLVM IR
  -> IRTranslator：生成 generic Machine IR
  -> Legalizer：把 type/op 变成目标合法形式
  -> RegBankSelect：给 vreg 选择 register bank
  -> InstructionSelect：选择目标 Machine opcode
```

它的关键是 whole-function generic Machine IR 和每阶段可验证的 properties。LLVM 所称的 MIR 是 Machine IR，不能直接等同于 StarLight 的中层 MIR。

StarLight 不应把目标寄存器、RV opcode 和 pipeline latency 塞进当前 target-independent LIR。更合适的映射是：

| LLVM | StarLight 计划中的对应物 |
| --- | --- |
| LLVM IR | 优化后的 MIR SSA / target-independent LIR |
| generic MIR | 带 `GenericOpcode` 的 `MachineFunction` |
| Legalizer | target legalize stage |
| RegBankSelect | 独立的 bank assignment stage |
| InstructionSelect | generic opcode 到 RV64/RVV opcode 的 selector |
| MachineScheduler | selected Machine 上的 ScheduleDAG + strategy |

这样可以复用现有 Machine CFG、liveness、GreedyRA、frame 和 emitter，而不是维护第二套后端。

### 3.2 SelectionDAG 做什么

SelectionDAG 是 LLVM 的另一套指令选择框架：通常按基本块把 IR 变成带 chain/glue 的 DAG，在 DAG 上做 type/legalization、operation legalization、combine、instruction selection，最后把 DAG 排成线性 Machine 指令。

它与本计划的 ScheduleDAG 不同：

- SelectionDAG 是 instruction-selection IR；
- ScheduleDAG 是从已选 Machine 指令临时构造的依赖图；
- List/SMS 是在依赖图上选择合法次序的策略。

StarLight 已有 typed Machine IR、CFG、liveness 和 RA，重新引入 SelectionDAG 会复制大量表示、legalizer 和调试基础设施。本计划不采用它。

### 3.3 参考边界

实现时以以下上游资料核对概念，不逐行移植代码：

- [LLVM GlobalISel Pipeline](https://llvm.org/docs/GlobalISel/Pipeline.html)
- [LLVM GlobalISel Legalizer](https://llvm.org/docs/GlobalISel/Legalizer.html)
- [LLVM SelectionDAG instruction selection](https://llvm.org/docs/CodeGenerator.html#selectiondag-instruction-selection-process)
- [LLVM MachineScheduler interface](https://github.com/llvm/llvm-project/blob/main/llvm/include/llvm/CodeGen/MachineScheduler.h)
- [LLVM generic MachineScheduler strategy](https://github.com/llvm/llvm-project/blob/main/llvm/lib/CodeGen/MachineScheduler.cpp)
- [LLVM MachinePipeliner/SMS implementation](https://github.com/llvm/llvm-project/blob/main/llvm/lib/CodeGen/MachinePipeliner.cpp)
- [LLVM RISC-V scheduling model and tuning](https://llvm.org/docs/RISCVUsage.html#scheduling-model-and-tuning)
- [RISC-V RVWMO specification](https://docs.riscv.org/reference/isa/unpriv/rvwmo.html)

## 4. 目标架构边界

### 4.1 必须分开的三层

| 层 | 回答的问题 | 示例 |
| --- | --- | --- |
| language/IR semantics | 能不能重排 | alias、volatile、atomic ordering、call、trap、FP environment |
| ISA/ABI | 能选择什么、哪些状态可见 | RV64GC/RVV、`aq`/`rl`、`fence`、固定参数寄存器 |
| microarchitecture/tune | 哪个合法次序更快 | latency、issue width、execution ports、load queue、OoO window |

同一 RV64GC 汇编在单发射 in-order、双发射 in-order 和 BOOM OoO 上的最佳顺序可能不同。因此不能再让 `MAX_LOAD_USE_GAP` 代表整个 RV64GC。

### 4.2 目标接口

先增加数据驱动的目标配置，不先制造多个空后端：

```text
TargetConfig
  isa_features       # rv64gc；未来可含 V
  abi                # lp64d
  tune               # 明确的 microarchitecture/model id
  register_info
  instruction_info
  scheduling_model
```

`SchedulingModel` 至少提供：

```text
issue_width
micro_ops(opcode)
write_latency(opcode, def_operand)
read_advance(opcode, use_operand)       # 第一版可全为 0
resource_uses(opcode)                   # resource, start, duration, units
load_latency(address/form)
branch/serializing/position-dependent properties
register-pressure limits per bank/class
```

要求：

- ISA feature 和 tune model 分开；`rv64gc` 不暗含“二发射”或“OOO”。
- 未建模 opcode 必须成为 pinned scheduling boundary 或被 verifier 拒绝，不能猜 latency。
- 第一份非保守模型必须来自目标 BOOM v3 配置、文档或微基准；在此之前只允许行为保持的模型接线。
- in-order 与 OoO 复用同一 DAG 和 scheduler，区别放在模型和策略权重。OoO 仍受真依赖、前端带宽、资源冲突、寄存器压力和有限窗口影响，静态调度不是无效，只是收益更难由固定 stall slot 预测。

按目标已知程度决策：

| 已知信息 | 可以做什么 | 不能声称什么 |
| --- | --- | --- |
| ISA 和微架构都未知 | 建 generic IR、依赖 DAG、verifier；保持原序 | 某个顺序更快 |
| ISA 已知、微架构未知 | 完成 legalize/select；使用保守 no-regression model | 固定 load gap/issue width 代表该 ISA |
| ISA 和 tune model 均已校准 | 启用资源/延迟/压力 heuristic 并 benchmark | 一个 tune 的结果可泛化到所有 RISC-V 核 |

### 4.3 API 兼容性

当前很多调用点使用 `CompileOptions { optimize: true }`。不要直接给这个 public struct 增加必填字段。计划采用：

- 保留现有 `CompileOptions` 和现有公共 API 的默认行为；
- 新增独立 `CodegenOptions`/`TargetConfig` 以及显式 target-aware 汇编入口；
- 旧入口调用默认 target config；
- CLI 再增加 `--march`/`--mtune`，只接受真实支持的值并对未知值报错。

## 5. GlobalISel 风格 Lowering 设计

### 5.1 同一 Machine 容器，不建平行后端

给现有 `MachineFunction` 增加 generic opcode 和阶段 properties：

```text
MachineOpcode
  Generic(GenericOpcode)
  Rv(RvOpcode)
  Pseudo(PseudoOpcode)

MachineProperties
  is_ssa
  legalized
  reg_banks_selected
  instruction_selected
  no_virtual_registers
  frame_indices_eliminated
```

使用运行期 properties + verifier，而不是在所有 pass 类型上引入泛型 typestate；后者会让当前大量 clone/A-B/RA 接口产生不成比例的机械改动。

每个阶段必须满足：

| 阶段 | 输入不变量 | 输出不变量 |
| --- | --- | --- |
| translate | valid LIR CFG/types/effects | 只有 generic op/pseudo；无 RV opcode；保留 source mapping |
| legalize | generic Machine | 每个 generic type/op 对目标均为 Legal 或已显式 Lower；无 `Unsupported` |
| bank select | legalized | 每个 vreg 有 bank；跨 bank 使用有显式 copy |
| instruction select | bank-selected | 无 generic opcode；operand/profile/implicit effects 完整 |
| pre-RA scheduling | selected；phi/parallel-copy 已降低；modulo kernel 已锁定 | 依赖拓扑、schedule bundle 和 liveness 合法 |
| allocation | phi 已降低 | 无未分配 vreg，固定寄存器/ABI 约束成立 |
| emission | frame finalized | 无 generic op、未展开 pseudo 或 frame index |

### 5.2 低层类型与 register bank

不要继续把所有后端值限制为 `MirType`。引入最小但可扩展的 low-level type：

```text
LLT
  Scalar(bits)
  Pointer(address_space, bits)
  Vector { element_bits, lanes, scalable }
```

register bank 与 allocation class 分开：

```text
RegBank: Gpr | Fpr | Vector | Mask
RegClass: target-defined allocatable class / vector group constraints
```

第一阶段只实现当前 i32/f32/pointer 到 GPR/FPR 的等价映射。Vector/Mask 是可验证的数据模型，不在没有 RVV selector/emitter 时生成。

### 5.3 φ 与 SSA 的迁移策略

局部 bidirectional scheduler 不要求先重写 LIR SSA，因此第一阶段保留当前 phi-copy 行为。SMS 若获准实现，则先完成以下迁移：

1. `LirBlock` 显式保存 phi 或 block parameters；
2. LIR verifier 检查单定义、incoming predecessor、类型和 dominance；
3. generic Machine 使用 `G_PHI` 保留 loop-carried recurrence；
4. legalization、bank selection 和 selection 保留 phi cluster；
5. SMS 之后统一做 critical-edge splitting 和 parallel-copy lowering；
6. 稳态顺序是 SMS、phi lowering、普通 pre-RA scheduler；迁移期间若仍出现 phi cluster，scheduler 必须将其 pinned，降低后的 parallel-copy cluster 也不能被拆坏。

该迁移不能和第一版 scheduler 行为变化放在同一个补丁里。

### 5.4 拆分 `lower.rs`

按行为保持的顺序拆分，而不是一次重写：

- `lower.rs`：只做 stage orchestration 和映射上下文；
- `legalize.rs`：type/op legality 和 lower action；
- `reg_bank.rs`：bank constraints、assignment、跨 bank copy；
- `select.rs`：RV opcode pattern、immediate/address form；
- `abi.rs`：argument、return、call、fixed-register use/def；
- target-specific magic division、branch fusion等规则分别归到 legalize/selector/combine 的真实所有层。

每次移动一类规则，先锁定 Machine dump 和最终汇编等价；机械文件移动与语义变化分开。

## 6. Machine effect 与依赖图

### 6.1 显式 memory/effect 元数据

`MachineInst` 需要携带由 LIR lowering 产生、由每个 rewrite 维护的 memory operand：

```text
MachineMemOperand
  access: Read | Write | ReadWrite
  location: FrameObject | Global | BaseAndRange | Unknown
  offset/range
  size
  alignment
  volatile
  atomic_ordering: None | Relaxed | Acquire | Release | AcqRel | SeqCst
```

另有非普通内存 effect：

```text
MachineEffect
  Call
  Fence
  CsrOrSystem
  PositionDependent
  MayTrapOrUnknown
```

规则：

- frame object/global + 不相交 byte range 可以证明 `NoAlias`；
- base provenance 或 range 丢失时退化为 `Unknown`，与潜在写建立顺序边；
- 两个普通 read 在无 volatile/atomic/fence 时不需因内存建立边；
- call 使用已有 pure/readonly 摘要才可减弱 barrier，否则 clobber unknown memory 和 caller-saved regs；
- fence、volatile 和 atomic ordering 形成目标定义的边；
- spill/reload 使用精确 frame slot，但不得跨越会改变相关 physical register 或 stack/frame state 的指令。

任何 clone、fold、地址合并或 spill rewrite 若改变内存访问，都必须更新或重新构造 metadata；verifier 检查 opcode profile 与 metadata 一致。

### 6.2 ScheduleDAG

每个 scheduling region 构造临时 DAG：

```text
SchedNode
  stable node id
  original index
  MachineInst reference/index
  sched class
  top depth / bottom height
  predecessor/successor counts

SchedEdge
  source -> sink
  kind: Data | Anti | Output | Memory | Control | Barrier | Artificial
  latency
  iteration_distance = 0       # modulo DAG 才允许 > 0
  reason payload               # reg/memory/barrier identity，供 dump/test
```

建边规则：

- register RAW：producer 到 consumer，latency 来自 target model；
- WAR/WAW：保持语义次序，通常 latency 为 0；
- physical 和 implicit register 与 virtual register 使用同一 access collector；
- memory：只对 may-alias 且至少一方写、或 ordered access 建边；
- call/fence/system/position-dependent/terminator：按 effect 建 barrier/control 边；
- phi cluster、terminator bundle、inline-data/jump-table 等形成 region 边界。

DAG verifier 必须在任何重排前完成：

- graph acyclic（local distance-0 DAG）；
- 每条必要 register/memory/effect dependence 都存在；
- node 与原指令一一对应；
- dump 顺序和 edge reason 稳定。

第一份 DAG patch 只构图、dump、统计，不改变指令顺序。

## 7. 第一生产算法：压力感知的双向 List Scheduling

### 7.1 为什么选它

| 算法 | 收益 | 复杂度/风险 | 决策 |
| --- | --- | --- | --- |
| 单向 List | ready queue、critical path、latency hiding 的基础 | 容易过早拉长 live range | 作为内部基座和 reference tests |
| 双向 List | 同时照顾关键路径和 live-range/pressure，适合 pre-RA | 比单向多两套 boundary/resource 状态 | **第一生产实现** |
| IMS | 能做 loop software pipeline | 还需 loop DDG、MRT、eject/retry、CFG expansion | 不单独实现 |
| SMS | recurrence-aware ordering，placement 可前后摆放 | 前置分析和 correctness 成本最高 | 仅在第二次独立准入后实现 |

双向 List Scheduler 可以覆盖用户列出的前两项，并提供 SMS 共用的 DAG、ready set、resource table 和 deterministic candidate machinery。

### 7.2 Region 划分

第一版只在单个 Machine basic block 内调度：

- entry phi/parallel-copy cluster 之外；
- terminator/control bundle 之前；
- pinned/unknown-effect 指令把 block 切成多个 region；
- 不跨 basic block，不做 trace scheduling；
- 不改变 CFG 或 block layout。

不先写任意 region 长度阈值。若 profiling 证明某些大 block 造成编译时间问题，再以测量结果引入预算和 fail-closed 原序 fallback。

### 7.3 调度状态

对每个 region 维护：

```text
top_ready / bottom_ready
top_cycle / bottom_cycle
top_resource_state / bottom_resource_state
unscheduled predecessor/successor counts
live-in / live-out and current pressure per bank/class
scheduled prefix / suffix
```

每一步从 top 或 bottom ready candidates 中选择一个；两个方向最终相遇。候选合法性是硬约束，收益排序不能覆盖依赖或资源冲突。

### 7.4 确定性优先级

候选比较采用稳定、可诊断的分层理由，而不是不可解释的加权总分：

1. 不造成当前 cycle stall，或能覆盖最长 latency；
2. 不超过目标 register-pressure limit，超限时优先最大幅度降压；
3. top 方向优先较大 bottom height，bottom 方向优先较大 top depth；
4. 优先释放更多关键 successor/predecessor；
5. 优先缓解当前最拥塞的 execution resource；
6. 优先更小的 live-range 增量；
7. 以 original index 和 stable node id 打破平局。

每次选择记录一个 `CandidateReason`，统计和单元测试可以说明“为什么移动”，避免 heuristic 漂移不可审计。

### 7.5 寄存器压力

pre-RA 必须从现有 Machine liveness 派生 region live-in/live-out，并按 bank/class 维护压力变化：

- top scheduling：定义使值变 live，最后一次 use 使值 dead；
- bottom scheduling：反向使用对称规则；
- fixed/implicit physical registers 进入 hazard，但不当作普通可 spill vreg；
- pressure 是 profitability，超过硬件 bank 容量或当前 RA 可表达上限时才作为 hard guard；
- 调度后重新构造 liveness，不能增量事实和真实指令顺序不一致。

最终收益门仍使用真实 GreedyRA 结果：spill/reload、frame bytes、callee-save 和 copy 数不能被一个静态 pressure estimate 掩盖。

### 7.6 pre-RA 与 post-RA 分离

先把当前重名调用拆成两个显式入口，行为保持：

```text
schedule_pre_ra(function, target)
schedule_post_ra(function, target)
```

- 新 bidirectional scheduler 只替换 pre-RA 路径；
- 当前物理 load-use filler 暂时保留为 post-RA hazard scheduler；
- post-RA 只允许 exact physical RAW/WAR/WAW 和 target hazard repair，不再使用 virtual pressure heuristic；
- modulo kernel 使用 schedule-lock/bundle，post-RA 不得破坏其相对 slot；若 spill rewrite 进入 kernel，则候选回滚。

`src/codegen/riscv/lib.rs` 中所有 candidate/baseline clone 必须使用相同 target model 和相同 downstream scheduler，再由真实 GreedyRA 比较；不能让一侧走旧 scheduler、另一侧走新 scheduler。

### 7.7 LIR load scheduler 的处理

`src/lir/passes/load_use_schedule.rs` 与 Machine scheduler 有重叠，但不能在启用新 Machine scheduler 的同一补丁删除它：

1. 第一阶段保留并记录它改变了哪些最终 Machine regions；
2. 新 pre-RA scheduler 准入后，单独做一次 LIR scheduler on/off 消融；
3. 若 0 个最终汇编变化或新 scheduler 完全覆盖且编译时间更低，则删除；
4. 若仍有独立收益，明确它是 target-independent load exposure，而不是复制 Machine heuristic。

## 8. RVWMO 与内存调度

### 8.1 能利用的部分

在合法性已经证明后，可以：

- 让不同 frame object 或不同 global/range 的普通访问不建立伪 memory edge；
- 让普通 load 跨过无 alias 的 store/load；
- 根据 acquire/release/fence 的精确方向建立最小必要边，而不是把函数所有内存都全序列化；
- 为 target model 选择合适的 atomic/fence opcode 和 scheduling barrier。

### 8.2 不能做的部分

不能因为 RISC-V 是弱内存序就：

- 交换可能 alias 的 load/store；
- 把 ordinary store 移过 release、把 ordinary load 移到 acquire 之前；
- 穿越 `fence`、unknown call、volatile/IO 或 CSR/system 副作用；
- 删除语言或 ABI 所需的顺序；
- 把 OoO 硬件可能内部执行的重排当成编译器可观察重排许可。

当前 source language 没有原子入口时，atomic/fence 先作为 IR 完整性和手工 Machine test 的负例；不要宣称运行时收益来自 RVWMO。

## 9. SMS：有条件的第二阶段

### 9.1 准入前置条件

只有同时满足以下条件才开始行为实现：

- BOOM v3 或可解释的硬件 profile 证明热点循环受 recurrence/resource latency 限制；
- selected Machine target model 已校准；
- LIR/generic Machine 保留 phi/recurrence；
- 能为候选循环构造精确或保守的 loop-carried register/memory dependence distance；
- bidirectional scheduler、resource table 和 pressure estimator 已通过生产验证；
- 预估上界高于冻结 benchmark 噪声。

否则只允许添加 read-only eligibility/MII 统计，不改代码生成。

### 9.2 第一版 eligibility

从严格、小而可验证的集合开始：

- innermost natural loop；
- unique preheader、single latch、single normal exit；
- 接收单 block kernel，或可沿唯一内部后继线性化的多 block body；仍有双后继的条件
  必须先由 MIR 证明可 if-convert，否则回退标量；
- canonical induction 与可恢复 trip count/min-trip proof；
- 无 call、unknown side effect、volatile、atomic、fence、CSR/system、indirect branch；
- 所有 memory dependence 都有 `NoAlias` 或已知非负 iteration distance；
- 无不可展开 pseudo、不可复制 control operand 或异常边；
- 代码增长与估算 modulo pressure 在 target budget 内。

`Unknown` 不做 optimistic no-alias：必须保留同迭代和跨迭代保守 memory edge；若这些
edge 使 MII/placement 无收益，候选自然被拒绝。

### 9.3 Loop DDG

local ScheduleDAG 的 edge 扩展为 loop dependence：

```text
t(v) - t(u) >= latency(u, v) - II * distance(u, v)
```

- 同迭代 edge 的 `distance = 0`；
- loop-carried recurrence 的 `distance > 0`；
- register distance 从 header phi/backedge value 得出；
- memory distance 从受限 affine address 方程与 alias proof 得出；
- 当前 bounded `DependenceQuery` 不能冒充 distance analysis，应新增返回 source/sink/kind/distance/proof 的受限 API。

### 9.4 MII

先计算：

```text
RecMII = max over recurrence circuits
         ceil(sum(edge latency) / sum(edge distance))

ResMII = max(
  ceil(total micro-ops / issue width),
  each resource's ceil(total occupancy / resource units)
)

MII = max(RecMII, ResMII)
```

只对总 distance 为正的 recurrence circuit 计算 `RecMII`；distance-0 positive-latency cycle 是依赖图错误或不可调度候选。

### 9.5 SMS ordering 与 placement

实现顺序：

1. SCC/circuit discovery，标记 recurrence-critical nodes；
2. 计算 ASAP、ALAP、mobility、depth、height；
3. 构造 recurrence-aware node order；
4. 从 `II = MII` 开始建立 modulo reservation table；
5. 根据已放置 predecessor/successor 选择 forward 或 backward placement；
6. 验证 dependence inequality、resource slot 和 issue width；
7. placement 失败则增加 `II` 并完整重试；
8. `II` 搜索上限由准入时的 compile-time/benefit budget 决定，不先写拍脑袋常量。

第一版不实现任意 ejection。只有统计显示候选主要因局部冲突失败，且提高 `II` 明显损失收益时，再加入有界 eject/retry；这属于独立 admission。

### 9.6 生成 prologue/kernel/epilogue

成功 schedule 后：

- `stage(i) = floor(cycle(i) / II)`；
- 为各 stage 重命名 virtual values，不能假设硬件 rotating register；
- 生成 prologue 填充、steady-state kernel 和 epilogue 排空；
- 修复 header phi、backedge value、live-in/live-out、exit value 和 trip count；
- 对 zero/short trip 使用已证明的 guard/fallback，不能漏执行或多执行一次；
- kernel 标记固定 modulo slots，普通 scheduler 不重排；
- 对变换前函数保留 clone，候选经过 verifier、同一 GreedyRA 和 frame pipeline；出现 kernel spill、额外 call、错误 CFG 或超出 code-growth budget 时回滚。

必须有专用 verifier：每条原指令实例计数正确、每条 DDG inequality 成立、每个 modulo resource slot 不超容量、CFG 后继一致、所有 live-out 有唯一正确来源。

### 9.7 与 unroll 的关系

- 普通 list scheduling：只消费当前 block 已有 ILP；unroll 是可选的上游 ILP 暴露手段，不是正确性前提。
- SMS：通过 iteration distance 直接重叠不同迭代，不要求先 unroll。
- SIMD/vectorization：把多次 scalar operation 变成 vector operation；它与 SMS 是两种不同变换。
- 对同一循环应比较 `rolled + SMS`、`current unroll`、必要时 `vectorized` 三个候选；默认不做 `unroll + SMS + vectorize` 叠加。
- 若 current MIR unroll 已使 pressure 接近上限，SMS eligibility 应拒绝或从 unroll 前的 loop plan 竞争，而不是在膨胀后的 Machine loop 上继续流水。

## 10. SIMD/RVV 兼容路线

### 10.1 不依赖具体 SIMD ISA 的部分

以下基础设施应从第一天保持通用：

- `LLT::Vector { scalable }`；
- target-defined register bank/class；
- 每条 opcode 可以占多个 micro-op/resource/cycle；
- operand-specific latency；
- register pressure 按 bank/class 统计；
- instruction bundle 和 multi-register result；
- unknown target instruction fail-closed。

### 10.2 RVV 特有状态

真正启用 RVV 前至少还需：

- vector bank、mask bank/`v0` constraint；
- LMUL register groups 和重叠约束；
- scalable vector cost，不能用固定 lane 数冒充；
- `VL/VTYPE` 作为显式或隐式 Machine state use/def；
- `vsetvl(i)` 的状态依赖和合并规则；
- masked/tail policy、segment load/store 和 fault/ordering 语义；
- RVV execution resource、load/store bandwidth 和 latency model。

在这些事实缺失时，vector/state-changing instruction 作为 scheduling boundary。VPlan-like loop vectorization 属于 MIR/LIR 侧候选规划；selected vector instruction 最终仍由同一个 Machine scheduler 调度，不复制一套“SIMD scheduler”。

## 11. 分阶段补丁计划

每个编号都是可独立 review、可独立回滚的语义单元。任何行为补丁开始前，都要先完成第 12 节的 Optimization Admission Report。

### P0：冻结基线与证明热点，不改代码生成

目标：证明 scheduler 确实是目标热点，并冻结 positive/negative/pressure 三样本。

工作：

- 记录 commit、dirty diff、compiler/toolchain/runner hash；
- 用现有 Machine stage stats、最终汇编和目标 profile 找出 load-use、critical path、resource stall 或 loop recurrence；
- 测量 QEMU noise，只作为迭代信号；获取 BOOM v3 baseline 才能作最终结论；
- 记录 current scheduler on/off 的最终汇编、spill、frame、callee-save、code size 和 runtime；
- 若 final assembly 不变或热点不在 touched path，停止。

产物：填写完成的 admission report 和固定 artifact root。

### P1：显式区分 pre-RA/post-RA scheduling，行为保持

可能修改：

- `src/codegen/riscv/machine/schedule.rs`
- `src/codegen/riscv/machine.rs`
- `src/codegen/riscv/lib.rs`
- `tests/mir_riscv.rs`

工作：重命名/拆分入口、增加 stage assertion 和分别统计；调度前后汇编必须逐字节等价于基线。

验收：现有 scheduler tests 全过；60 个 performance 输入最终汇编和 schedule counters 与基线一致。

### P2：目标配置与 scheduling model 接线，行为保持

可能修改/新增：

- `src/lib.rs`、`src/main.rs`
- `src/codegen/riscv/lib.rs`
- `src/codegen/riscv/machine/target.rs`
- `src/codegen/riscv/machine/sched_model.rs`
- CLI/API tests

工作：新增不破坏 `CompileOptions` struct literal 的 target-aware API；建立保守默认 model；把现有 gap 常量从算法中移到 model compatibility 层。

验收：默认 API 汇编等价；未知 `march/mtune` 明确报错；model lookup 覆盖当前所有可调度 opcode。

### P3：Machine memory/effect metadata，行为保持

可能修改/新增：

- `src/codegen/riscv/machine/ir.rs`
- `src/codegen/riscv/machine/lower.rs`
- `src/codegen/riscv/machine/opcode.rs`
- 所有会 clone/fold/rewrite memory instruction 的 Machine pass
- `tests/mir_riscv.rs`

工作：从 LIR place/provenance 生成 metadata；spill、frame/global address rewrite 维护 metadata；verifier 检查一致性。此阶段 scheduler 仍按旧次序。

验收：frame/global/unknown alias、call/fence/CSR、spill slot 的正负测试；最终汇编等价。

### P4：ScheduleDAG、dump 和 verifier，行为保持

可能新增：

- `src/codegen/riscv/machine/sched_dag.rs`
- `src/codegen/riscv/machine/schedule/` 子模块
- focused unit tests

工作：region partition、register/memory/effect edges、depth/height、stable dump、统计。用小 DAG exhaustive tests 验证必要边和拓扑，不增加新测试依赖。

验收：DAG 构建不改 Machine 指令；现有负例都出现可解释 barrier/edge；重复构建 dump 一致。

### P5：单向 reference scheduler，仅用于测试和对照

工作：实现最小 top-down ready queue，验证 resource reservation、latency 和 deterministic tie-break。它通过 test-only strategy injection 调用，不增加环境变量或第二生产 pipeline。

验收：手工 DAG 的最优/已知顺序、随机小 DAG 拓扑/resource invariants、unknown opcode fail-closed。

### P6：pre-RA 双向 List Scheduler 行为补丁

可能修改：

- `sched_dag.rs`、`schedule/pre_ra.rs`、`sched_model.rs`
- `liveness.rs` 或只读 pressure adapter
- `src/codegen/riscv/lib.rs`
- `tests/mir_riscv.rs`、`tests/machine_liveness.rs`

工作：top/bottom ready queues、candidate reasons、pressure tracking、resource states；候选与 baseline 走相同 GreedyRA transaction gate；旧 heuristic 不再运行在 pre-RA。

验收：

- positive 样本缩短 modeled schedule/关键路径且最终汇编可见；
- negative 样本保持顺序；
- pressure 样本无新增 spill/reload/frame/callee-save 回归；
- deterministic compile；
- BOOM v3 结果高于预先冻结噪声门槛，否则回滚生产接线。

### P7：单独评估 LIR scheduler 与 post-RA scheduler

工作：分别做 on/off 消融。只删除无独立收益的重复逻辑；若 post-RA 有目标 hazard 价值，则改为明确的 target hook，而不是再跑完整 pre-RA 策略。

验收：删除路径需证明全部相关汇编无回归、编译时间不增；保留路径需有独立命中和收益证据。

### G1：Lowering stage properties 与 generic Machine translator

可能修改/新增：

- `src/codegen/riscv/machine/ir.rs`
- `src/codegen/riscv/machine/opcode.rs`
- `src/codegen/riscv/machine/lower.rs`
- `legalize.rs`、`reg_bank.rs`、`select.rs`、`abi.rs`
- Machine verifier/dump 和 `tests/mir_riscv.rs`

工作：先加入 properties/verifier，再逐类把现有 direct selection 移到 translate/legalize/bank/select；每一片保持最终汇编等价。

验收：每阶段 dump 可见；错误阶段调用被 verifier 拒绝；emitter 永远看不到 generic opcode。

### G2：低层类型与未来 Vector/Mask bank

工作：当前 scalar/pointer 类型无损映射到 `LLT`；新增 vector 类型的 verifier 和 synthetic unit test，但在 target feature 未启用时 legalizer 返回明确 unsupported，不生成 RVV 汇编。

验收：所有现有标量汇编等价；非法 bank/type 组合测试失败于正确阶段。

### M0a：SMS 结构与资源 census，只读

依赖：P6、G1。

工作：统计 hot loop 的 canonical shape、静态/动态权重、指令资源总量、`ResMII` 下界和结构拒绝原因；此阶段不声称已知 recurrence、不计算 `RecMII`、不改 Machine IR。

停止条件：没有热循环通过结构门，或仅由 resource 下界可见的理论改善低于噪声。只有 M0a 通过才支付保留 SSA phi 和 distance analysis 的成本。

### G3：为 SMS 保留 LIR/Machine SSA φ

可能修改：

- `src/lir/tree.rs`、`lower_ssa.rs`、`verify.rs`、LIR passes
- generic Machine translator/verifier
- `tests/lir.rs`、`tests/mir_riscv.rs`

工作：按第 5.3 节迁移；先保持 phi lowering 后的 Machine/ASM 等价，再让 M1 消费 recurrence。

### M1：受限 dependence-distance API、loop DDG 与完整只读 feasibility

可能修改/新增：

- `src/mir/analysis/affine.rs` 或独立 dependence 模块
- LIR/Machine memory provenance
- `src/codegen/riscv/machine/loop_info.rs`
- `tests/mir_analysis.rs`、Machine DAG tests

工作：只支持可证明的 affine 单 induction 距离；返回 proof/reject reason；`Unknown` 拒绝。构造完整 loop DDG，计算 `RecMII`、`ResMII`、估算 stage/pressure/code growth，但仍不改 Machine IR。不要复活已退役的通用 polyhedral scheduler。

停止条件：没有热循环通过完整 dependence gate，或 `max(RecMII, ResMII)` 与原循环吞吐的理论差不足以覆盖噪声和代码增长。

### M2：SMS ordering/placement，暂不改 CFG

工作：circuits、MII、node order、MRT、forward/backward placement、II retry 和 verifier；用 synthetic loops 产出 schedule plan，不修改生产 Machine IR。

验收：已知 recurrence/resource cases 的 II；失败原因稳定；compile-time budget 达标。

### M3：prologue/kernel/epilogue 与事务式准入

工作：CFG expansion、renaming、short-trip/live-out repair、schedule lock；candidate clone 经同一 verifier、phi elimination、GreedyRA、post-RA/frame pipeline。

验收：zero/one/small/large trip、recurrence、reduction、alias、exit、pressure 全覆盖；target runtime 超过冻结门槛后才接入默认 O1。

### V0：RVV/VPlan-like 工作，独立项目准入

G2 只保证架构可扩展；真正 vectorization、RVV selection、ABI、RA group 和 cost model 必须另写 admission report。它不是 P0-P7 或 M0a/M1-M3 的隐含交付物。

## 12. Optimization Admission Report

本次规划任务只新增文档，没有修改优化行为。以下报告状态为 **NOT ADMITTED**；P0 完成前不得开始 P6 或 M3。

1. **目标指标**

   主指标：BOOM v3 上冻结热点集合的周期/吞吐。
   次指标：modeled critical path、resource stalls、spill/reload、frame bytes、callee-save、dynamic/static instruction 和 `.text`。

2. **基线命令与结果**

   尚未执行；实现分支必须记录干净 baseline/candidate revision、binary hash、target model、工具链和 artifact root。建议起点：

   ```sh
   STARLIGHT_DOCKER_BUILD=0 \
     scripts/docker-hotspot-suite.sh loop-address \
     temp_result/backend-scheduling-baseline/loop-address
   ```

   最终 BOOM v3 runner 命令、bitstream/config、频率和输入必须另行冻结。

3. **热路径证据**

   当前只有机制证据：现有 scheduler 测试确实能改变 load-use 顺序，生产流水线 pre/post RA 均调用它。没有当前 revision 的动态热点证据，故未准入。

4. **成本模型**

   候选收益来自缩短真依赖关键路径、隐藏 load latency 和减小 execution-resource 冲突；成本是更长 live range、spill/copy/callee-save、代码尺寸、编译时间，以及错误 target model 对 OoO 的负优化。

5. **理论上限**

   未量化。P0 必须用热点占比与 stall/critical-path fraction 给出 Amdahl 上界；若上界不高于噪声，停止。

6. **正确性风险**

   RAW/WAR/WAW、implicit/fixed regs、alias、call、fence/atomic/volatile、CSR/FP state、position-dependent op、CFG/phi、ABI capture、spill/frame、short-trip/live-out、RVV state。

7. **Benchmark protocol**

   固定 positive、legality-negative、pressure 三样本；baseline/candidate 使用相同 target model、scheduler downstream、GreedyRA、assembler、runner、输入、warmup 和 repetitions。QEMU 只看趋势；最终结论用 BOOM v3，多次交替运行并报告 median 与 spread/置信区间。

8. **Abort condition**

   touched path 非热点、最终汇编不变、理论上界低于噪声、任一 correctness mismatch、未知依赖被当作合法、spill/frame/code-size/compile-time 超预算，或两个连续 focused iteration 未获得高于冻结噪声的收益，即停止并回滚生产接线。

## 13. 冻结样本与验证矩阵

具体样本在 P0 根据 profile 冻结，不能因 candidate 结果临时换样本。可优先评估：

| 角色 | 候选 | 要证明什么 |
| --- | --- | --- |
| positive | `01_mm2` 或现有双 load + multiply scheduler fixture | 有独立工作可覆盖 load/critical latency |
| legality-negative | may-alias store/load、unknown call、fence/CSR fixture | 必要内存/effect 顺序不变 |
| pressure/edge | `29_long_line` 或现有高 live-range Machine fixture | 不以 spill/frame/callee-save 换局部顺序 |

单元/集成覆盖：

- `tests/mir_riscv.rs`：Machine lowering、DAG、pre/post scheduling、ABI、memory/fence、最终 ASM；
- `tests/lir.rs`：phi/SSA、low-level type、LIR verifier、LIR scheduler 消融；
- `tests/mir_analysis.rs`：affine distance 的 Empty/known distance/Unknown；
- `tests/machine_liveness.rs`：top/bottom pressure delta、live-in/live-out；
- 模块内 tests：target model lookup、resource table、MII、MRT、SMS expansion verifier。

验证阶梯：

1. 一个 RED focused test，先证明缺失事实；
2. exact test 直到 GREEN；
3. 一份 Machine DAG/stage dump + 一份 final ASM，确认机制可见；
4. owning integration test binary；
5. 三个冻结样本 correctness/assembly/resource 对比；
6. `cargo fmt --all --check`；
7. `cargo clippy --workspace --all-targets --all-features -- -D warnings`；
8. `cargo test --workspace --all-features`；
9. Docker functional/h_functional；
10. targeted QEMU；
11. 全 performance correctness 与 compile-time/code-size gate；
12. BOOM v3 重复测量。

每一级只在上一级通过后扩大。若 final ASM 没有预期变化，不进入 runtime benchmark。

## 14. 统计、可诊断性与不变量

新增统计必须按通用机制计数，不匹配 benchmark/function 名：

```text
regions_seen / regions_scheduled / regions_pinned
nodes / edges_by_kind
critical_path_before / after
modeled_cycles_before / after
top_picks / bottom_picks / picks_by_reason
max_pressure_before / after by bank
unknown_sched_class / unknown_memory_identity
loops_seen / loops_eligible / reject_reason
rec_mii / res_mii / attempted_ii / placed_ii
sms_rejected_after_ra_spill / code_growth / verifier
```

核心 verifier 不变量：

- 指令不丢失、不重复，stable source identity 可追踪；
- local schedule 是 distance-0 DAG 的拓扑序；
- resource occupancy 不超过 model capacity；
- fixed/implicit register 和 ABI capture edge 完整；
- memory/effect edge 完整，`Unknown` fail-closed；
- schedule 前后 CFG successors 相同（SMS expansion 除外）；
- SMS expansion 的 CFG、trip count、live-out、DDG inequality 和 modulo slots 全部成立；
- RA 后无 vreg，emission 前无 generic op/未展开 pseudo/frame index。

## 15. 明确不做的事情

- 不实现 SelectionDAG 克隆；
- 不同时维护 List、Bidirectional、IMS、SMS 四条生产算法；
- 不做任意跨 basic-block/trace scheduling；只线性化已证明单入口、唯一内部后继的
  counted-loop 迭代区域；
- 不因为 RVWMO 放松语言 alias 或 atomic/fence 语义；
- 不在没有目标数据时猜 BOOM pipeline 参数；
- 不复活已退役的通用 polyhedral scheduler；
- 不在 SIMD/RVV 未合法化、未选指令、未建 RA group 和 state model 时发射 vector 指令；
- 不新增通过环境变量选择的平行后端；
- 不把 unrolling、vectorization 和 SMS 默认叠加；
- 不把 QEMU、静态指令数或 modeled cycles 单独写成 BOOM v3 性能结论。

## 16. 完成定义

### 局部 scheduler 完成

- 默认生产 pre-RA 路径只有一套 bidirectional list scheduler；
- target model、memory/effect metadata、ScheduleDAG 和 verifier 均落地；
- 所有现有 scheduler 正负测试保留，并新增 pressure/resource/determinism 覆盖；
- frozen correctness 全过，无未解释 spill/frame/code-size 回归；
- BOOM v3 指标超过事先冻结的噪声门槛；否则只保留行为保持的基础设施，撤回生产 heuristic。

### GlobalISel 风格 lowering 完成

- generic Machine、legalize、bank select、instruction select 有显式边界与 verifier；
- `lower.rs` 不再混合所有职责；
- 当前 scalar RV64GC 输出在迁移阶段保持等价；
- emitter 不接受 generic opcode；
- vector type/bank 可以被表示和拒绝，但不会在不支持时静默降错。

### SMS 完成

- 只读 M0a/M1 先证明有热且可调度的循环；
- recurrence/memory distance、MII、MRT、placement 和 expansion 均可独立验证；
- zero/short/normal trip、live-out、alias、call/fence、pressure 回归齐全；
- candidate 经过与 baseline 对称的 scheduler/GreedyRA/frame/emission；
- BOOM v3 收益超过门槛，否则 SMS 不进入默认 pipeline。

## 17. 第一轮执行建议

实际实现从 P0 开始；技术代码的第一个补丁是 P1，不是 SMS。推荐首轮顺序：

```text
P0 evidence
  -> P1 pre/post API split
  -> P2 target model plumbing
  -> P3 memory/effect metadata
  -> P4 ScheduleDAG + verifier
  -> P5 reference tests
  -> P6 bidirectional pre-RA scheduler
  -> P7 duplicate-scheduler ablation
  -> G1/G2 staged lowering migration
  -> M0a structural/resource census
  -> only then G3/M1/M2/M3
```

这个顺序让最早的行为变化建立在已验证的依赖图和真实 target model 上，也让 SMS 在投入 CFG expansion 之前先用只读统计证明值得做。
