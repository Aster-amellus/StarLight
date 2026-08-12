# RV64GC Machine 降级与指令选择

本章说明 StarLight 如何把 LIR 降到 RV64GC Machine IR，并最终输出汇编。这里的结论以当前源码为准，主要入口是 `src/codegen/riscv/lib.rs:34` 的 `emit_program`，Machine IR 定义在 `src/codegen/riscv/machine/ir.rs`，LIR 到 Machine 的降级在 `src/codegen/riscv/machine/lower.rs`。

## 1. 后端总路径

`emit_program` 对每个 LIR 函数执行同一条后端路径：

| 阶段 | 源码位置 | 作用 |
| --- | --- | --- |
| 全局地址布局 | `src/codegen/riscv/lib.rs:39`, `src/codegen/riscv/machine/global_anchor.rs:55` | 按 `.data`、`.rodata`、`.bss` 给编译器自有全局对象分区、对齐和分配局部标签。 |
| LIR 降到 Machine | `src/codegen/riscv/lib.rs:44`, `src/codegen/riscv/machine/lower.rs:122` | 把 LIR 值、块、终结符、调用、内存访问降成带虚拟寄存器的 RV64GC Machine 指令。 |
| 早期 Machine 改写 | `src/codegen/riscv/lib.rs:49` 起 | 先做生产者-拷贝合并和循环分支旋转；其中循环分支旋转不只在 `-O1` 下运行。 |
| `-O1` Machine 优化 | `src/codegen/riscv/lib.rs:75` 起 | 循环常量提升、循环除法强度削弱、循环控制归纳变量消除、全局地址共享等。 |
| 调度 | `src/codegen/riscv/lib.rs:218`, `src/codegen/riscv/machine/schedule.rs:23` | 在寄存器分配前填充 load-use 间隔，寄存器分配后再做一次物理寄存器调度和恒等式折叠。 |
| 寄存器分配 | `src/codegen/riscv/lib.rs:302` 起 | 使用 Machine 级贪心寄存器分配器，把虚拟寄存器映射到物理寄存器，必要时插入溢出和重载。 |
| 物理化、post-RA 优化与帧 operand 终结 | `src/codegen/riscv/lib.rs:461` 到 `src/codegen/riscv/lib.rs:489` | 应用物理寄存器分配结果，执行物理 copy 折叠和调度，并解析可直接编码的帧 operand。 |
| 后 RA 验证与汇编输出 | `src/codegen/riscv/lib.rs:516` 到 `src/codegen/riscv/lib.rs:521`，`src/codegen/riscv/machine/emit.rs:28` | 验证物理化 Machine IR，生成栈帧序言、尾声、块布局、长分支和最终汇编。 |

后端默认输出：

```asm
	.option norelax
	.text
```

见 `src/codegen/riscv/lib.rs:35` 到 `src/codegen/riscv/lib.rs:37`。`norelax` 的作用是避免汇编器和链接器把地址序列进一步松弛成另一种形式，保证编译器生成的地址意图更稳定。

## 2. Machine IR 的数学模型

Machine IR 把一个函数建模成控制流图：

```text
G = (B, E)
B: MachineBlock 集合
E: 块间控制流边
```

每个 `MachineBlock` 是一个带标签的指令序列，定义在 `src/codegen/riscv/machine/ir.rs:138`。每条 `MachineInst` 包含：

- `opcode`: 真实 RV 指令或后端伪指令。
- `operands`: 显式操作数。
- `implicit_uses`: 调用、返回、跳转表等指令隐含读取的寄存器。
- `implicit_defs`: 调用、跳转表等指令隐含写入的寄存器。

这些字段定义在 `src/codegen/riscv/machine/ir.rs:68` 到 `src/codegen/riscv/machine/ir.rs:74`。这意味着 Machine IR 的数据依赖不是只看文本操作数，还必须把隐式使用和隐式定义加入依赖图。

### 2.1 块边的两种视图

Machine IR 同时提供两种后继计算：

| 视图 | 源码 | 含义 |
| --- | --- | --- |
| 显式后继 | `MachineBlock::explicit_successors`, `src/codegen/riscv/machine/ir.rs:154` | 扫描块内所有显式分支、跳转和跳转表目标。 |
| 终结后继 | `MachineFunction::block_successors`, `src/codegen/riscv/machine/ir.rs:252` | 从块尾终结符束解释真实控制流。 |

Machine CFG 分析要求两者一致。`MachineCfgFacts::new` 会拒绝显式边和终结边不匹配的函数，见 `src/codegen/riscv/machine/cfg.rs:15` 到 `src/codegen/riscv/machine/cfg.rs:20`。这是后端优化的基础不变量：优化不能在块中留下额外跳转目标，也不能让块尾控制流遗漏目标。

### 2.2 指令合法性验证

`verify_machine_function` 在 `src/codegen/riscv/machine/verify.rs:6`。它检查：

- 入口块存在。
- 指令操作数符合 opcode profile。
- 伪指令的操作数形状合法，例如 `Copy` 的源和目的寄存器类型一致，`FrameAddress` 引用帧对象，`JumpTable` 的槽位格式正确。
- RV 立即数满足位宽约束，例如 12 位有符号立即数。
- FrameIndex 引用存在的帧对象。

后端很多改写都会在候选版本上先运行 verifier，再用真实寄存器分配成本作二次门禁。失败时回滚到原函数。

## 3. RV64GC 和 ABI 约定

StarLight 的目标是 RV64GC，采用 RISC-V ELF psABI 的 LP64D 风格调用约定。源码中的实现集中在 `src/codegen/riscv/machine/lower.rs`、`src/codegen/riscv/machine/target.rs`、`src/codegen/riscv/machine/frame.rs` 和 `src/codegen/riscv/machine/emit.rs`。

官方约定可对照：

- [RISC-V ABI 规范 1.0](https://docs.riscv.org/reference/abi/v1.0/index.html)
- [RV64I 指令集规范](https://docs.riscv.org/reference/isa/unpriv/rv64.html)
- [整数乘除法 M 扩展](https://docs.riscv.org/reference/isa/unpriv/m-st-ext.html)
- [压缩指令 C 扩展](https://docs.riscv.org/reference/isa/unpriv/c-st-ext.html)

这些链接指向 RISC-V International 的已批准规范库；本文整理时该库的非特权指令集正式版本是 20260120，ABI 文档是已批准的 1.0 版。

### 3.1 扩展名与当前实际使用边界

架构字符串中的 `RV64` 表示 64 位基础整数寄存器和地址宽度；`G` 是标准通用扩展集合的约定写法，覆盖基础整数、整数乘除、原子、单精度浮点、双精度浮点以及控制状态寄存器和指令流同步相关扩展；`C` 表示压缩指令扩展。

这只是目标架构允许的能力集合，不能据此声称当前 SysY lowering 会主动生成其中每一类指令。`RvExtension` 和 opcode profile 在 `src/codegen/riscv/machine/opcode.rs:4` 建模了 `I`、`M`、`A`、`F`、`D`、`Zicsr`、`Zifencei`，但当前普通 SysY 算术和控制流主要发射：

- 基础整数、分支、访存和地址指令；
- 整数乘除法扩展中的 `mulw`、`divw`、`remw` 等；
- 单精度浮点运算和 `flw`/`fsw`；
- 为遵守 LP64D 保存约定，对浮点被调用者保存寄存器使用的 `fld`/`fsd`。

原子、控制状态寄存器和 `fence.i` opcode 虽然在 Machine opcode 集中有类型和 operand profile，当前普通 SysY 生产 lowering 没有对应源语义入口。文本 emitter 也不主动输出 `c.*` 助记符；寄存器顺序只为后续汇编器可能采用压缩编码创造条件。因此答辩时应区分“目标架构允许”“Machine IR 已建模”“当前源语言生产路径实际会产生”这三层事实。

### 3.2 参数、返回值和调用

`AbiArgState::assign` 在 `src/codegen/riscv/machine/lower.rs:68` 到 `src/codegen/riscv/machine/lower.rs:90`：

| SysY 类型 | 优先位置 | 溢出位置 |
| --- | --- | --- |
| `float` | `fa0` 到 `fa7` | 整数参数寄存器或栈槽 |
| `int`、指针 | `a0` 到 `a7` | 栈槽 |
| `void` | 无 | 无 |

浮点参数如果落到整数寄存器中，降级时会用 `fmv.w.x` 恢复浮点位模式，见 `src/codegen/riscv/machine/lower.rs:220` 后的参数装载逻辑。返回值同理：`float` 返回到 `fa0`，整数和指针返回到 `a0`，见 `src/codegen/riscv/machine/lower.rs:360` 到 `src/codegen/riscv/machine/lower.rs:409`。

调用通过 `Pseudo(Call)` 表示。它的 implicit uses 只列本次调用实际使用的 ABI 参数寄存器；implicit defs 列 caller-clobbered 集合和返回寄存器。liveness 因而看见参数读取和调用破坏，而跨调用活跃区间不能放进 caller-saved 寄存器，还由 live interval 的 `crosses_call` 标记和 allocation matrix 约束共同保证，见 `src/codegen/riscv/machine/lower.rs:593`、`src/codegen/riscv/machine/lower.rs:2052` 和 `src/codegen/riscv/machine/matrix.rs:137`。

### 3.3 可分配寄存器

整数和浮点寄存器定义在 `src/codegen/riscv/machine/target.rs`。贪心分配器的整数优先顺序是：

```text
a0-a5, t0-t2, a6-a7, s1-s11, t3-t5
```

见 `src/codegen/riscv/machine/target.rs:79` 到 `src/codegen/riscv/machine/target.rs:90`。注释说明该顺序优先把热路径临时值放到 compact register bank，有利于之后汇编器压缩编码；但是当前文本发射仍输出常规助记符，测试也覆盖默认汇编不显式发射压缩指令。

保留寄存器包括 `zero`、`sp`、`gp`、`tp`、`t6`，以及启用帧指针时的 `s0`，见 `src/codegen/riscv/machine/target.rs:115` 到 `src/codegen/riscv/machine/target.rs:118`。`t6` 被后端保留给并行拷贝环拆解等 scratch 用途。

### 3.4 栈帧

栈帧布局在 `src/codegen/riscv/machine/frame.rs:56` 到 `src/codegen/riscv/machine/frame.rs:85`：

```text
frame_size = align16(
    base_save_area
  + saved_integer_register_area
  + saved_float_register_area
  + local_frame_objects
  + outgoing_argument_area
)
```

其中 `base_save_area` 预留 `ra` 和 `s0` 区域。后端启用帧指针，`MachineFramePlan` 会决定序言和尾声放在入口块还是 shrink wrapping 后的更深块，见 `src/codegen/riscv/machine/frame.rs:197` 到 `src/codegen/riscv/machine/frame.rs:257`。

shrink wrapping 的条件是保守的：

- 函数块数不超过上限。
- CFG 可构建且无间接出口。
- 所有需要栈帧的操作都被候选序言块支配。
- 进入 framed region 后，控制流不会绕过尾声非法离开。

不满足条件时，帧序言放回入口块。

## 4. LIR 到 Machine 的降级

`lower_lir_function_to_machine` 在 `src/codegen/riscv/machine/lower.rs:122` 到 `src/codegen/riscv/machine/lower.rs:177`。它先建立 `LowerContext`：

- LIR 虚拟寄存器映射到 Machine 虚拟寄存器。
- LIR 栈槽映射到 Machine frame object。
- LIR 块映射到 Machine 块标签。
- 参数根据 ABI 从物理寄存器或栈槽复制到函数内部虚拟寄存器。

然后按 LIR 块顺序降级语句和终结符。

### 4.1 寄存器类别

Machine 虚拟寄存器声明包含寄存器类别、值类型和调试名，见 `src/codegen/riscv/machine/ir.rs:30` 到 `src/codegen/riscv/machine/ir.rs:35`。主要类别是整数和浮点。这个类别决定：

- `Copy` 是否能合法连接源和目的。
- 贪心分配器从整数池还是浮点池取物理寄存器。
- 发射 `mv`、`fsgnj.s`、`lw`、`flw` 等哪类指令。

### 4.2 终结符降级

常见终结符降级如下：

| LIR 终结符 | Machine 形式 | 关键实现 |
| --- | --- | --- |
| 条件布尔分支 | 条件 branch 加无条件 jump | `src/codegen/riscv/machine/lower.rs:360` 附近 |
| 整数 switch | 跳转表或排序后的 `beq` 链 | `src/codegen/riscv/machine/lower.rs:413` |
| 调用 | 参数搬运、`Pseudo(Call)`、返回值搬运 | `src/codegen/riscv/machine/lower.rs` 中 `lower_call` |
| 返回 | 返回值复制到 `a0` 或 `fa0`，再 `Pseudo(Return)` | `src/codegen/riscv/machine/lower.rs:360` 到 `src/codegen/riscv/machine/lower.rs:409` |

条件比较会尽量直接转成 RISC-V 分支。`lower_compare_branch` 在 `src/codegen/riscv/machine/lower.rs:457` 到 `src/codegen/riscv/machine/lower.rs:502`，如果一侧是零，会使用 `zero` 寄存器，避免额外装载常量。

### 4.3 比较和分支融合

降级 `SwitchBool` 时，后端会尝试从布尔值反查它的生产者。`find_fused_compare_branch` 在 `src/codegen/riscv/machine/lower.rs:2163`：

```text
copy 链长度 <= 4
每个中间值只有一次使用
最终生产者是 i32 比较
```

满足条件时，后端不再生成“比较得到 0/1，再对 0/1 分支”的序列，而是直接生成比较分支。

数学模型是布尔值等价替换：

```text
b = (x cmp y)
if b then T else F
等价于
if x cmp y then T else F
```

限制 copy 链和单次使用的原因是避免删除仍被其他指令使用的布尔值。

### 4.4 余数分支融合

`fused_rem_pow2_zero_branch` 在 `src/codegen/riscv/machine/lower.rs:2257`。它识别：

```text
(x % 2^k) == 0
(x % 2^k) != 0
```

其中除数必须是正的 2 的幂，比较目标必须是零。改写为：

```text
(x & (2^k - 1)) == 0
```

对于除数为 2 且生产者形如乘法时，还会识别：

```text
(x * y) % 2 == 0
等价于
((x & y) & 1) == 0
```

实现分别在 `src/codegen/riscv/machine/lower.rs:504` 到 `src/codegen/riscv/machine/lower.rs:530`，以及 `src/codegen/riscv/machine/lower.rs:533` 到 `src/codegen/riscv/machine/lower.rs:557`。这里利用的是整数奇偶性：

```text
x * y 是偶数
当且仅当 x 是偶数或 y 是偶数
当且仅当 (x & y & 1) == 0
```

收益是避免 `remw`，用 `andi`、`and` 和分支完成判断。

### 4.5 switch 和跳转表

`lower_switch_int` 在 `src/codegen/riscv/machine/lower.rs:413` 到 `src/codegen/riscv/machine/lower.rs:455`。跳转表门槛定义在 `src/codegen/riscv/machine/lower.rs:49` 到 `src/codegen/riscv/machine/lower.rs:52`：

```text
case_count >= 4
span <= 256
case_count / span >= 2 / 5
```

如果满足门槛，Machine IR 生成 `Pseudo(JumpTable)`。否则按 case 值排序后生成 `beq` 链和 default jump。

跳转表发射在 `src/codegen/riscv/machine/emit.rs:484` 起。发射序列的模型是：

```text
idx = discr - min
if idx >= span: goto default
offset = table[idx]
target = table_base + offset
jalr zero, target, 0
```

实现使用 `t4` 和 `t5` 作为 scratch，并在 `Pseudo(JumpTable)` 上通过隐式寄存器记录这些破坏。

### 4.6 常量算术降级

常量右操作数算术入口是 `lower_i32_const_rhs_binary`，见 `src/codegen/riscv/machine/lower.rs:963`。后端会把部分昂贵指令改成更便宜的移位、加法、减法或 magic number 序列。

#### 乘以常量

`lower_i32_mul_const` 在 `src/codegen/riscv/machine/lower.rs:1129`。识别条件：

- 常量为 `0`、`1`、`-1`。
- 常量是 2 的幂。
- 常量可拆成不超过三个 2 的幂之和。
- 常量可表示为一个 2 的幂减另一个 2 的幂。

数学模型：

```text
x * 0 = 0
x * 1 = x
x * -1 = -x
x * 2^k = x << k
x * (2^a + 2^b + ...) = (x << a) + (x << b) + ...
x * (2^a - 2^b) = (x << a) - (x << b)
```

实现效果是用 `slliw`、`addw`、`subw` 等替换 `mulw`。

#### 除以 2 的幂

`lower_i32_div_pow2` 在 `src/codegen/riscv/machine/lower.rs:1362`，辅助函数 `signed_div_pow2_adjusted` 在 `src/codegen/riscv/machine/lower.rs:1481`。SysY 的整数除法遵循向零截断，不能直接对负数使用算术右移。模型是：

```text
q = trunc(x / 2^k)
如果 x < 0，先加 bias = 2^k - 1
q = (x + bias) >> k
```

因此后端会生成符号位、偏置和算术右移组合，保证负数行为和 `divw` 一致。

#### 对 2 的幂取余

`lower_i32_rem_pow2` 在 `src/codegen/riscv/machine/lower.rs:1382` 到 `src/codegen/riscv/machine/lower.rs:1446`，除数为 2 的特化在 `src/codegen/riscv/machine/lower.rs:1448` 到 `src/codegen/riscv/machine/lower.rs:1479`。

正数的模型是：

```text
x % 2^k = x & (2^k - 1)
```

有符号向零取余必须保留被除数符号，因此实现对负数路径做调整，不能简单对所有值使用按位与。

#### magic number 除法和取余

`lower_i32_div_magic` 在 `src/codegen/riscv/machine/lower.rs:1225`，`lower_i32_rem_magic` 在 `src/codegen/riscv/machine/lower.rs:1233`。它们只处理正的有符号常量除数。基本模型是用乘高位和修正代替除法：

```text
q = trunc(x / d)
q 可由 high_bits(x * magic(d))、移位和符号修正得到
r = x - q * d
```

这里的关键不是近似，而是对固定除数预先选择 magic number，使得所有 32 位输入都得到与 `divw`、`remw` 相同的结果。

### 4.7 地址降级

地址计算入口是 `place_address`，见 `src/codegen/riscv/machine/lower.rs:1703`。地址形式包括：

| LIR 地址 | Machine 形式 |
| --- | --- |
| 栈槽 | `Pseudo(FrameAddress)` |
| 全局对象 | `Pseudo(LoadAddress)` |
| 解引用已有指针 | 直接使用寄存器 |
| 基址加索引 | 先生成偏移，再 `add` 到基址 |

索引地址的数学模型：

```text
addr = base + index * element_size + constant_offset
```

实现策略：

- 常量偏移能放进 12 位立即数时，尽量折进 load/store。
- 大常量偏移用 `li` 再 `add`。
- `element_size` 是 2 的幂时用 `slli`。
- 正常数能被 `lower_i32_mul_const` 处理时用移位加法。
- 其他情况使用 `mulw`。

这保证常见数组访问不会无条件生成乘法。

## 5. 发射伪指令

Machine IR 中有一组后端伪指令，定义在 `src/codegen/riscv/machine/opcode.rs`。它们在寄存器分配、帧布局或块布局前还没有最终机器形态。

| 伪指令 | 发射位置 | 最终含义 |
| --- | --- | --- |
| `Copy` | `src/codegen/riscv/machine/emit.rs:359` 起 | 整数 `mv`，浮点 `fsgnj.s`，同寄存器可删除。 |
| `LoadImm` | `src/codegen/riscv/machine/emit.rs:359` 起 | `li` 或可折叠的立即数材料化。 |
| `LoadAddress` | `src/codegen/riscv/machine/emit.rs:359` 起 | 全局符号使用 `la`，编译器自有局部标签使用 `lla`。 |
| `FrameAddress` | `src/codegen/riscv/machine/frame.rs:87` 起 | 栈帧地址最终化为 `addi base, s0, offset`。 |
| `SpillLoad` / `SpillStore` | `src/codegen/riscv/machine/emit.rs:359` 起 | 寄存器分配器插入的重载和溢出。 |
| `Call` | `src/codegen/riscv/machine/emit.rs:359` 起 | `call symbol`。 |
| `Return` | `src/codegen/riscv/machine/emit.rs:359` 起 | `ret` 或跳到共享尾声。 |
| `ParallelCopy` | `src/codegen/riscv/machine/emit.rs:933` 起 | 顺序化多个同时发生的拷贝。 |
| `JumpTable` | `src/codegen/riscv/machine/emit.rs:484` 起 | bounds check、表读取、`jalr`。 |

### 5.1 ParallelCopy 的环拆解

并行拷贝的语义是“所有目的寄存器同时得到旧源值”。如果直接顺序发射，可能破坏源值：

```text
a <- b
b <- a
```

发射器在 `src/codegen/riscv/machine/emit.rs:933` 到 `src/codegen/riscv/machine/emit.rs:979` 用 scratch 寄存器拆环：

```text
tmp <- a
a <- b
b <- tmp
```

整数环使用 `t6`，浮点环使用 `ft11`。`t6` 在 `target.rs:115` 明确保留，不参与普通分配；`ft11` 的情况不同：当前 `target.rs:92` 仍把全部 32 个浮点寄存器列为可分配，`ParallelCopy` 也没有把 `ft11` 建模成 implicit def。因此源码目前没有编码“环拆解时 `ft11` 一定没有承载活跃值”的完整保证。

这是当前后端的真实正确性风险，而不是已经证明的 scratch 不变量。答辩时不能把 `ft11` 说成与 `t6` 一样的保留寄存器。后续代码修复应在“保留 `ft11`”或“把浮点 scratch 的 clobber 显式纳入 Machine IR、活跃性和分配约束”之间选择，并增加浮点 parallel-copy 环与跨环活跃值同时存在的回归测试；本 handbook 只记录现状，不用文档替代修复。

### 5.2 帧操作数最终化

寄存器分配后，frame object 的实际偏移才固定。`finalize_machine_frame_operands` 在 `src/codegen/riscv/machine/frame.rs:87` 到 `src/codegen/riscv/machine/frame.rs:120`，会把：

```text
FrameIndex(slot)
```

替换成以 `s0` 为基址的立即数偏移。若偏移不能放入对应指令的立即数字段，则保留或生成可发射的地址材料化形式，避免生成非法 RV 指令。

## 6. 块布局、短分支和长分支

`emit_machine_function` 在 `src/codegen/riscv/machine/emit.rs:28` 到 `src/codegen/riscv/machine/emit.rs:115`。发射前会选择块布局，并尽量删除落到下一个块的无条件跳转。`fallthrough_tail` 在 `src/codegen/riscv/machine/emit.rs:122` 到 `src/codegen/riscv/machine/emit.rs:157`：

- 如果无条件跳转目标就是下一个块，删除跳转。
- 如果条件分支目标是下一个块，可反转条件，让 fallthrough 走热路径。

分支距离由 `BranchRangePlan` 估算，见 `src/codegen/riscv/machine/emit.rs:645` 到 `src/codegen/riscv/machine/emit.rs:760`。保守上限包括：

| 指令类型 | 安全估计 |
| --- | --- |
| 条件分支 | 约 3500 字节 |
| `jal` | 约 900000 字节 |
| 长分支序列 | 16 字节 |
| `LoadImm` | 最多 32 字节 |
| 地址、spill、frame 序列 | 最多 40 字节 |
| 跳转表 | 最多 128 字节 |

如果目标超出短分支范围，发射器会生成等价长分支序列。数学上这是控制流边重写：

```text
if cond goto Far
fallthrough
```

改成：

```text
if !cond goto Near
j Far
Near:
fallthrough
```

这样保留了可达性和条件语义，只改变边的编码方式。

## 7. 需要答辩时重点说明的边界

1. Machine IR 不是纯文本汇编。它保留了虚拟寄存器、隐式寄存器、伪指令、帧对象和 CFG，因此后端优化能在结构化图上运行。
2. LIR 到 Machine 的降级已经做了一部分局部强度削弱，例如常量乘法、常量除法、余数分支和比较分支融合。这些不是独立 pass，而是 lowering 的选择。
3. CFG 优化必须同时维护显式后继和终结后继。`MachineCfgFacts::new` 会拒绝不一致的图。
4. 调用的实际参数寄存器通过 implicit uses 表达，caller-clobbered 与返回寄存器通过 implicit defs 表达；跨调用分配还必须尊重 `crosses_call` 和 allocation matrix。整数 `t6` 是保留 scratch，浮点 `ft11` 当前存在上述未编码完整保护的风险。
5. 帧布局和寄存器分配互相依赖：callee-saved 集合由最终使用的物理寄存器决定，frame object 偏移在最终帧计划中决定。
6. 后端不会把非法指令留给汇编器处理。立即数范围、伪指令形状、frame object 引用都由 verifier 和 frame finalization 检查。

## 8. 代码和测试索引

| 主题 | 源码 | 测试 |
| --- | --- | --- |
| 后端主路径 | `src/codegen/riscv/lib.rs` | `tests/mir_riscv.rs` |
| Machine IR | `src/codegen/riscv/machine/ir.rs` | `tests/machine_liveness.rs` |
| LIR 降级 | `src/codegen/riscv/machine/lower.rs` | `tests/mir_riscv.rs` |
| opcode 合法性 | `src/codegen/riscv/machine/opcode.rs`, `src/codegen/riscv/machine/verify.rs` | `cargo test --test mir_riscv` |
| 帧布局 | `src/codegen/riscv/machine/frame.rs` | `src/codegen/riscv/machine/emit.rs` 内单元测试 |
| 汇编发射 | `src/codegen/riscv/machine/emit.rs` | `tests/mir_riscv.rs` |
| LIR 清理边界 | `src/lir/passes/` | `tests/lir.rs` |

建议验证命令：

```sh
cargo test --test lir
cargo test --test mir_riscv
cargo test --test machine_liveness
```
