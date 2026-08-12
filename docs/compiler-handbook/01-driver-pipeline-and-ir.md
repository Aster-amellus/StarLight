# 驱动程序、真实流水线与中间表示边界

本章回答三个基础问题：一条命令怎样进入编译器、`-O0` 与 `-O1` 实际经过哪些阶段、同一个源程序对象在各层怎样改变身份。若不能先把这些边界说清楚，后面很容易把 MIR、标量静态单赋值、LIR 和 Machine IR 的优化混在一起。

## 1. 唯一生产汇编路径

当前生产路径只有一条：

```text
源文件
  -> 词法分析与递归下降语法分析
  -> 只表示语法的抽象语法树
  -> 完成名字解析、类型检查和初始化规范化的 HIR
  -> 基于基本块的 CFG MIR
  -> 必需的 pre-SSA lowering 或完整 MIR O1
  -> 标量 SSA，并在 O1 下做标量 SSA 清理
  -> 销毁循环闭合 SSA 边界，降低到 LIR
  -> O1 下的 LIR 清理
  -> RV64GC Machine IR
  -> 机器级变换、调度、GreedyRA、栈帧终结
  -> RV64GC 汇编与全局数据
```

代码锚点：

- 命令行入口：[`src/main.rs`](../../src/main.rs)
- 公共编译 API：[`src/lib.rs`](../../src/lib.rs)
- MIR O1 装配：[`src/mir/passes/pipeline.rs`](../../src/mir/passes/pipeline.rs)
- 标量 SSA：[`src/mir/ssa`](../../src/mir/ssa)
- LIR：[`src/lir`](../../src/lir)
- RISC-V 后端入口：[`src/codegen/riscv/lib.rs`](../../src/codegen/riscv/lib.rs)

仓库中没有旧 AST 汇编后端、MIR 直接到汇编的后端、MIR 直接到 LIR 的备用路径或环境变量控制的替代流水线。答辩时若被问到“失败后是否退回旧后端”，准确答案是：不会；错误沿 `Result<_, CompileError>` 返回，命令行报告失败。

## 2. `main.rs` 只负责进程边界

[`src/main.rs:31`](../../src/main.rs#L31) 的 `main` 不实现编译算法。它创建一个 64 MiB 栈的工作线程并运行 `run`。这样做是给深层递归下降、递归 IR 遍历和大型输入留出稳定栈空间；它没有创建并行编译任务。

`run` 的职责只有：

1. 解析命令行；
2. 读取一个输入文件；
3. 根据输出模式调用 `src/lib.rs` 的对应 API；
4. 把返回的完整字符串写到 `-o` 指定文件；
5. 将错误转为标准错误输出和非零退出码。

命令行形状保持为：

```text
compiler <input> -S -o <output> [-O1]
compiler <input> --emit-hir -o <output>
compiler <input> --emit-mir -o <output> [-O1]
compiler <input> --emit-ssa -o <output> [-O1]
compiler <input> --emit-lir -o <output> [-O1]
```

`-S`、`--emit-hir`、`--emit-mir`、`--emit-ssa`、`--emit-lir` 互斥，解析逻辑见 [`src/main.rs:93`](../../src/main.rs#L93)。诊断选项不会改变 `-o` 的内容契约：

| 选项 | 作用层 | 行为 |
| --- | --- | --- |
| `--verify-each` | MIR、标量 SSA、LIR | 打开三层验证 |
| `--verify-mir-each` | MIR | MIR 初始状态及各 pass 后验证 |
| `--verify-ssa-each` | 标量 SSA | 构造后、各 SSA pass 后及优化后验证循环闭合 SSA |
| `--verify-lir` | LIR | lowering 后和整个 cleanup 后验证 |
| `--dump-before <pass>` | MIR | 在命名 pass 前向标准错误打印 MIR |
| `--dump-after <pass>` | MIR | 在命名 pass 后向标准错误打印 MIR |
| `--print-pass-stats` | MIR、标量 SSA | 打印运行次数和 pass 自报计数 |
| `--time-passes` | MIR、标量 SSA | 打印阶段耗时 |

这些输出走标准错误，编译产物仍只写入 `-o`。

## 3. `lib.rs` 是真实流水线总线

### 3.1 源代码到 HIR

[`build_typed_hir`](../../src/lib.rs#L43) 执行：

```text
Parser::new(source)
  -> lexer tokenize
  -> parser parse_program
  -> hir::build_typed_hir
```

语法树在 parser 返回时仍只表达源语法。符号身份、调用签名、数组维度的常量合法性、表达式类型、必要 cast 和规范化初始化从 HIR builder 开始建立。

### 3.2 HIR 到 MIR

[`build_mir`](../../src/lib.rs#L54) 先调用 `build_typed_hir`，再调用 `mir::build_mir`。因此 MIR builder 的输入不是未检查 AST；它可以依赖 HIR 已经完成的类型与符号不变量。

### 3.3 MIR dump 的特殊边界

[`compile_to_mir_dump_with_debug`](../../src/lib.rs#L72) 的行为是：

```text
build_mir
  -> 可选初始 MIR verifier
  -> 若 -O1，运行 MIR O1
  -> dump
```

不开 `-O1` 的 MIR dump 是刚完成 lowering 的 MIR，不运行 `run_required_pre_ssa_lowering`。后者只在继续构造 SSA 的 O0 路径中运行。因此不能把一次 O0 `--emit-mir` dump 当成“送入 SSA 前的最终 O0 MIR”。

### 3.4 MIR 到标量 SSA

[`build_ssa_with_debug`](../../src/lib.rs#L99) 有两条前半路径：

```text
-O1:
  raw MIR -> complete MIR O1 -> scalar SSA -> SSA cleanup

不带 -O1:
  raw MIR -> required pre-SSA lowering -> scalar SSA
```

两条路径都会构造标量 SSA。O0 的必需 lowering 当前运行大型零初始化循环降低和循环规范化，入口见 [`src/mir/passes/lib.rs`](../../src/mir/passes/lib.rs)。它们不是可选性能优化，而是为了让后续表示和后端接受输入。

若启用 SSA 验证，构造后检查循环闭合 SSA；O1 的每个 child pass 后也检查，O1 结束后再检查一次。

### 3.5 标量 SSA 到 LIR

[`build_lir_with_debug`](../../src/lib.rs#L162) 的顺序不能交换：

1. 先取得仍满足循环闭合约束的标量 SSA；
2. `deconstruct_lcssa` 删除可平凡替代的循环出口 phi，并简化 SSA CFG；
3. 此时若验证，只要求普通 SSA，不再要求循环闭合；
4. 把剩余 phi 降为 CFG 边上的并行复制；
5. 根据需要拆边；
6. O1 下运行 LIR cleanup；
7. 可选 LIR verifier。

循环闭合 SSA 的销毁不是“删除所有 phi”。非平凡 merge phi 和 loop-exit phi 会继续存在到 out-of-SSA lowering，再变成边复制。

### 3.6 LIR 到汇编

[`compile_to_asm_with_debug`](../../src/lib.rs#L34) 先完整构建 LIR，再调用 `codegen::riscv::emit_program`。后者对每个函数完成 Machine lowering、机器优化、调度、寄存器分配、物理寄存器替换、栈帧和发射，最后追加全局数据。

Machine 后端中有两种不同的“始终运行”行为：

- 表示正确性或基础代码质量所需的动作，例如指令选择、生产者—复制合并、循环分支旋转、两次调度、寄存器分配、栈帧和长分支处理；
- 只在 `options.optimize` 为真时运行的机器级候选，例如循环不变量类变换、循环游标消除和全局地址共享。

因此不能笼统说“不开 `-O1` 就没有后端优化”。确切开关和顺序见机器后端章节。

## 4. O0 与 O1 的准确差异

| 阶段 | O0 | O1 |
| --- | --- | --- |
| lexer/parser/HIR | 完整运行 | 完整运行 |
| MIR 构建 | 完整运行 | 完整运行 |
| MIR pass | 只在进 SSA 前运行必需 lowering | 完整 O1，包括嵌套循环流水线 |
| 标量 SSA 构造 | 运行 | 运行 |
| 标量 SSA cleanup | 不运行 | 最多四轮的六 pass group |
| 循环闭合 SSA 销毁 | 运行 | 运行 |
| SSA 到 LIR | 运行 | 运行 |
| LIR cleanup | 不运行 | 运行到不再变化 |
| LIR 到 Machine 指令选择 | 运行 | 运行 |
| 基础机器 combine/rotation/schedule | 运行 | 运行 |
| 可选机器循环/地址优化 | 不运行 | 运行并可能由真实寄存器分配门禁回滚 |
| GreedyRA、frame、emit | 运行 | 运行 |

O0 的含义是“跳过可选优化”，不是“用一个简单后端”。前端语义、标量 SSA、out-of-SSA、Machine lowering、调用约定和寄存器分配在两种模式下都相同。

## 5. 六层身份不能互换

### 5.1 AST：语法身份

AST 节点保存声明、语句、表达式和源代码中的名字。`LValue` 仍用字符串名字，表达式还没有最终符号 ID 和插入后的 cast。AST 适合回答“源代码写了什么”，不适合回答两个访问是否指向同一个对象。

### 5.2 HIR：语义身份

HIR 将名字解析为 `SymbolId`，表达式带 `ValueType`，place 带 `PlaceType`，调用引用已验证的函数符号。数组初始化已经按对象形状规范化。HIR 适合回答“这个表达式是什么类型、引用哪个声明、初始化哪些元素”。

### 5.3 MIR：可变局部量与显式 CFG

MIR 使用：

- `LocalId` 表示参数、源局部量、临时量和编译器对象；
- `BasicBlockId` 表示控制流节点；
- `Place` 表示 local/global/deref/index 地址；
- `Operand`、`Rvalue`、`Statement` 表示块内计算和内存效果；
- `Terminator` 唯一决定块的控制转移。

一个 MIR local 可以被多次定义。MIR 优化若要知道某次读取来自哪个定义，需要数据流分析、形状证明或后续 SSA 转换。

### 5.4 标量 SSA：单定义值

可提升的 MIR scalar local 被拆成多个 SSA value。每个 value 只定义一次，join 通过 phi 合并。数组、一般解引用、全局对象和地址逃逸对象仍是 memory place。

一个源 local 可以对应多个 SSA value；反过来，不能仅凭 `source local` 元数据判定两个 SSA value 相等。

### 5.5 LIR：非 SSA 虚拟寄存器

每个 SSA value 首先映射到不同 `VRegId`，phi 再变成边上的复制。因此 LIR 不再是 SSA：同一个目标 vreg 可能在不同前驱边上有多个定义。LIR 保留结构化 place 和 frame object，但不绑定物理寄存器或最终栈偏移。

### 5.6 Machine IR：目标约束

Machine IR 引入：

- RV64GC opcode；
- integer/float register class；
- virtual/physical machine register；
- 固定物理参数、返回和调用破坏；
- 显式与隐式 use/def；
- frame index、符号、标签和机器伪指令。

LIR vreg 不会一对一保持为 Machine vreg：指令选择会为常量、地址、cast、魔数除法和调用搬运创建新的机器虚拟寄存器。

### 5.7 汇编：布局后的文本

最终汇编已经：

- 把虚拟寄存器替换为物理寄存器；
- 确定栈帧大小和对象偏移；
- 安排基本块布局并删除 fallthrough jump；
- 对大立即数、大偏移和长分支展开保留临时寄存器序列；
- 发射全局数据和跳转表。

汇编标签和物理寄存器是最终布局身份，不能再反向当成 MIR local 的稳定编号。

## 6. 各层的图与非图结构

| 层 | 持久结构 | 按需构造的图或关系 |
| --- | --- | --- |
| AST | 语法树 | 无 CFG |
| HIR | 带符号和类型的语法树 | 作用域栈、符号表 |
| MIR | basic block arena + terminator edges | CFG、支配树、支配边界、自然循环、循环嵌套、范围、别名、内存版本等 |
| 标量 SSA | SSA CFG + phi + value arena | SSA 支配树、定义—使用关系、自然循环 |
| LIR | block arena + terminator edges + vreg | cleanup 不建持久 CFG/支配/活跃图；phi lowering直接改边 |
| Machine IR | machine block + explicit/implicit register effects | bounded CFG、支配、自然循环、依赖、活跃区间、分配矩阵 |
| 汇编 | 排序文本、标签、section | 长分支清理使用最终文本距离 |

并非每个优化都会“得到一个图”。例如 LIR 块内复制传播只有局部等值环境；MIR 常量折叠主要扫描表达式；Machine load 调度临时计算两条指令的 use/def 依赖。文档后续会明确每个 pass 真正使用的数据结构。

## 7. 错误与 verifier 的传播

所有公共构建函数返回 `Result<_, CompileError>`。失败不会被忽略或换后端：

```text
lexer/parser/type/lowering/pass/verifier/backend error
  -> lib.rs 返回 CompileError
  -> main.rs 转成字符串
  -> stderr
  -> exit code 1
```

验证器的职责按层不同：

- MIR verifier 检查块、局部量、终结指令、place 和类型等结构不变量；
- 标量 SSA verifier 额外检查单定义、phi predecessor、定义支配使用和可选的循环闭合；
- LIR verifier 主要检查 ID、目标块、符号和嵌套 place 引用有效；
- Machine verifier 主要检查 opcode 形状、操作数类别、寄存器类别和索引有效。

后两者不是完整的数据流或语义证明器。pass 的合法性还依赖其分析、局部 guard 和测试。

## 8. 从一条命令复盘全链

先构建编译器：

```sh
cargo build
```

对同一输入保存各层结果：

```sh
target/debug/compiler Test_Cases/functional/00_main.sy \
  --emit-hir -o /tmp/00_main.hir

target/debug/compiler Test_Cases/functional/00_main.sy \
  --emit-mir -o /tmp/00_main.mir -O1 --verify-each \
  --print-pass-stats --time-passes

target/debug/compiler Test_Cases/functional/00_main.sy \
  --emit-ssa -o /tmp/00_main.ssa -O1 --verify-each

target/debug/compiler Test_Cases/functional/00_main.sy \
  --emit-lir -o /tmp/00_main.lir -O1 --verify-each

target/debug/compiler Test_Cases/functional/00_main.sy \
  -S -o /tmp/00_main.s -O1 --verify-each
```

对某个 MIR pass 做前后对照：

```sh
target/debug/compiler input.sy --emit-mir -o /tmp/output.mir -O1 \
  --dump-before <stable-pass-name> \
  --dump-after <stable-pass-name> \
  --print-pass-stats \
  --verify-mir-each
```

dump 输出在标准错误，最终 MIR 写入 `/tmp/output.mir`。pass 名称必须使用源码 `PassInfo` 的稳定名称；完整表见手册末尾索引。

## 9. 回答流水线问题时的检查清单

面对“某个优化在哪做”的问题，先回答：

1. 它处理哪一层的身份；
2. 入口函数是否真实被 `lib.rs` 或 `emit_program` 调用；
3. O0、O1 是否都运行；
4. 它操作 CFG、定义—使用、内存版本还是线性指令；
5. 变换后由哪个 verifier 或下一层消费者检查；
6. 最终收益是否还可能被 Machine combine、寄存器分配或栈帧抵消。

这六项能够避免最常见的答辩错误：把上游产生的结果归功于 LIR、把 Machine lowering 的指令选择叫作 MIR pass、把标量 SSA 当成 Memory SSA、或者把始终运行的后端规范化说成 `-O1` 专属。
