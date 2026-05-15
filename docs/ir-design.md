# StarLight IR 设计

StarLight 现在使用显式的 IR 流水线进行默认汇编生成：

```text
AST -> typed HIR -> CFG MIR -> LIR -> RISC-V lowering
```

这种划分的目的是首先保证正确性：名称解析、类型检查、
常量求值、聚合初始化和 ABI 降级应各自有明确的所有者，
而不是在最终的汇编发射器中推断。

## 当前基线

当前编译器已具备端到端正确性基线：

- 语言覆盖：SysY 整型和浮点型标量值、数组、常量、函数、
  调用、控制流、短路逻辑以及运行时 I/O 调用；
- 初始化：形状感知的聚合初始化和隐式零填充；
- 目标：RV64GC，hard-float ABI，由 GCC 13.3 针对竞赛 sysroot
  链接，使用 `/usr/bin/qemu-riscv64 -L <sysroot>` 运行；
- 回归测试套件：`scripts/docker-test.sh functional Test_Cases/functional
  temp_result/docker-functional-all` 当前所有功能测试用例通过，
  `passed=100 failed=0 skipped=0`。

此基线是后续 MIR 遍和后端工作的 oracle。任何优化器或降级变更
必须保持此结果为真，否则不予接受。

## 前端 AST 边界

解析器 AST 在 `docs/frontend-ast.md` 中描述。它是
`Parser::parse_program` 生成的直接结构化语法树，有意不执行语义降级。

AST 拥有源码形态：

- 声明、函数、块、语句、表达式和初始化列表；
- 以字符串形式保留的源码名称；
- 整型字面值和浮点字面量拼写；
- 解析器级语法验证。

AST 不拥有最终类型、名称解析、常量求值、转换插入、
初始化规范化、CFG 构建或后端降级。类型化 HIR 从此边界开始。

## 共享类型

在 HIR、MIR 和后端降级中使用同一个规范的类型模型：

```text
Type = Void | I32 | F32 | Ptr { pointee: ScalarType }
ScalarType = I32 | F32
```

从前端语法到类型的映射：

- `int` 降级为 `I32`。
- `float` 降级为 `F32`。
- `void` 仅作为函数返回类型有效。
- 数组对象在符号元数据中保留元素类型和维度。
- 数组参数降级为类指针值；第一维不是运行时长度，
  后续维度为编译时跨步。

使用统一的常量表示：

```text
ConstValue = I32(i32) | F32(u32)
```

规则：

- 整型常量具体化时截断为 `i32`；
- 浮点常量具体化为 IEEE-754 单精度位模式；
- 十六进制浮点字面量在 HIR 构建之前解析；
- 隐式转换在 HIR 类型检查后表示为显式转换。

## 类型化 HIR

类型化 HIR 是解析后 AST 的语义形式。它应保留结构化语法，
但将所有语义决策显式化。

HIR 拥有：

- 全局和局部名称解析；
- 词法作用域和遮蔽；
- 函数签名，包括运行时库签名；
- 常量标量求值；
- 表达式类型检查；
- 显式转换的插入；
- 数组维度求值；
- 聚合初始化规范化。

HIR 不得拥有：

- 寄存器分配；
- 栈布局；
- 目标 ABI 寄存器选择；
- 指令选择；
- CFG 级优化。

推荐的 HIR 形态：

```text
HirProgram {
  globals: Vec<HirGlobal>,
  functions: Vec<HirFunction>,
}

HirFunction {
  symbol: SymbolId,
  ret: HirType,
  params: Vec<HirParam>,
  body: HirBlock,
}

HirExpr {
  ty: ValueType,
  kind: HirExprKind,
}
```

重要的表达式种类：

- `Const(ConstValue)`
- `Place(HirPlace)`
- `Call { callee, args }`
- `Unary { op, expr }`
- `Binary { op, lhs, rhs }`
- `Cast { expr, to }`

HIR 位置应描述源码级内存位置：

```text
HirPlace { base: SymbolId, indices: Vec<HirExpr>, result: PlaceType }
```

HIR 构建器必须拒绝或诊断：

- 未定义的名称；
- 对 const 标量绑定赋值；
- 将 `void` 用作值；
- 函数参数数量错误；
- 非标量数组索引；
- 数组索引过多。

详细的初版类型化 HIR 规范见 `docs/typed-hir.md`。
HIR 现在已是默认汇编路径的一部分：

```text
parse -> AST -> typed HIR -> CFG MIR -> LIR -> RISC-V backend
```

CLI 可生成 HIR、MIR、SSA 和 LIR 旁路产物：

```sh
compiler testcase.sy --emit-hir -o testcase.hir
compiler testcase.sy --emit-mir -o testcase.mir
compiler testcase.sy --emit-ssa -o testcase.ssa
compiler testcase.sy --emit-lir -o testcase.lir
compiler testcase.sy --emit-mir-asm -o testcase.s
```

默认汇编后端在每次 MIR 变更后必须继续通过完整的功能测试套件。

## 聚合初始化

聚合初始化应在 MIR 之前规范化。

对于每个数组对象，HIR 应生成：

```text
NormalizedInit {
  element_ty: ScalarType,
  dims: Vec<usize>,
  elements: Vec<Option<HirExpr>>,
}
```

规则：

- `elements.len() == product(dims)`。
- `None` 表示隐式零填充。
- 嵌套大括号列表按子聚合大小前进。
- 标量条目前进一个元素。
- 空列表将所有条目设为 `None`。
- 常量全局初始化列表立即转换为 `Vec<ConstValue>`。
- 局部运行时初始化列表保留 `Option<HirExpr>`，以便 MIR
  在零填充后仅为显式的非零或动态值发出存储。

这使已修复的 SysY/C 初始化行为脱离后端。

## CFG MIR

MIR 是第一个控制流图形式。它比 HIR 更底层：

- 无嵌套表达式；
- 每个临时变量有具体类型；
- 每个函数是一组基本块；
- 每个基本块有若干语句和恰好一个终结指令。

推荐的 MIR 形态：

```text
MirFunction {
  symbol: SymbolId,
  sig: FunctionSig,
  locals: Arena<LocalDecl>,
  blocks: Arena<BasicBlock>,
  entry: BasicBlockId,
}

BasicBlock {
  statements: Vec<Statement>,
  terminator: Terminator,
}
```

核心 MIR 概念：

```text
Operand = Const(ConstValue) | Copy(Box<Place>) | Move(Box<Place>)
Place = Local(LocalId) | Global(SymbolId) | Deref(LocalId) | Index { base, index, stride }
Rvalue = Use(Operand) | Unary | Binary | Cast | AddressOf(Place) | Load(Place)
```

语句：

- `Assign { place, rvalue }`
- `Store { address, value, ty }`
- `ZeroInit { place, elements, element }`

终结指令：

- `Goto(BlockId)`
- `SwitchBool { discr, false_target, true_target }`
- `Call { callee, args, destination, target }`
- `Return(Option<Operand>)`
- `Unreachable`

`break`、`continue`、`if`、`while` 和短路运算符被降级为
显式的基本块边。函数调用是 MIR 终结指令，以便参数求值
和返回目标对后续遍历可见。

完整的 CFG MIR 设计契约见 `docs/cfg-mir.md`。该文档定义了
当前模块布局、ID、局部变量、位置、操作数、右值、语句、
终结指令、构建器接口、pass 接口、转储接口和降级规则。

## LIR 和后端边界

默认 RISC-V 降级消费 LIR，而非 HIR 或 AST。MIR 是目标无关 CFG 和
优化边界；LIR 是默认后端 IR，负责把可寄存器分配的 scalar vreg 与仍需
内存身份的 frame object 分开。`--emit-mir-asm` 保留为调试后端入口。

LIR/RISC-V 后端拥有：

- 将 MIR 类型映射到整型或浮点寄存器类；
- RV64GC hard-float ABI 参数和返回值分配；
- 栈帧布局；
- 局部溢出槽；
- 全局对象发射；
- 指令选择。

后端不得重做：

- 名称解析；
- 表达式类型推断；
- 隐式转换插入；
- 聚合初始化形状处理；
- 超出目标具体化范围的常量折叠。

旧的 AST 直出汇编发射器已删除。新的后端工作应面向 MIR pass、SSA/LIR
边界或目标特定的 LIR/RISC-V 发射，而不是恢复 AST 后端。

## 模块布局

保持单一 Cargo package。在 `src/` 下添加逻辑模块：

```text
src/hir/lib.rs
src/mir/lib.rs
src/ssa/lib.rs
src/lir/lib.rs
src/codegen/riscv/lib.rs
```

如果需要类型化 ID 或 Arena，添加到：

```text
src/collection.rs
```

首次 IR 迁移不要创建工作区 crate。

类型化 HIR 已组织为目录模块，以 `src/hir/lib.rs` 为入口点：

```text
src/hir/lib.rs
src/hir/types.rs
src/hir/symbol.rs
src/hir/tree.rs
src/hir/builder.rs
src/hir/dump.rs
```

不要使用 `mod.rs`。
