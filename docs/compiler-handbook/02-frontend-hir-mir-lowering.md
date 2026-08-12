# 前端、类型化 HIR 与 CFG MIR 构造

优化器不是从源代码字符串直接工作。前端先把字符变成语法树，HIR builder 再建立符号和类型语义，MIR builder 最后把结构化语句变成显式控制流图。本章沿真实调用链说明每一步建立了什么不变量，以及后续优化可以依赖什么、不能依赖什么。

## 1. 前端模块边界

| 阶段 | 入口 | 输入 | 输出 | 主要职责 |
| --- | --- | --- | --- | --- |
| lexer | [`Lexer::tokenize`](../../src/frontend/lexer.rs#L70) | UTF-8 source 的字节视图 | `Vec<Token>` | 词法分类、位置、注释和字面量边界 |
| parser | [`Parser::parse_program`](../../src/frontend/parser.rs#L21) | token 序列 | `ast::Program` | 递归下降、优先级、语句和初始化语法 |
| HIR builder | [`build_typed_hir`](../../src/hir/builder.rs#L14) | AST | `HirProgram` | runtime、作用域、符号、类型、cast、常量、初始化 |
| MIR builder | [`build_mir`](../../src/mir/builder.rs#L16) | typed HIR | `MirProgram` | basic block、terminator、临时量、place 和显式短路 CFG |

AST 是语法结果，不是语义事实库。两个同名 AST `LValue` 可能因遮蔽解析成不同 `SymbolId`；一个源数组表达式在 HIR 中可能变成 pointer value；一个结构化 `while` 在 MIR 中会变成多块控制流。

## 2. Lexer：字节扫描和源位置

[`Lexer`](../../src/frontend/lexer.rs#L51) 保存原字符串、字节切片、当前位置、行和列。`tokenize` 重复调用 `next_token`，直到把显式 `Eof` 也推入向量。

### 2.1 token 集合

`TokenKind` 覆盖：

- 标识符、整数、浮点文本和字符串；
- `const/int/float/void`；
- `if/else/while/break/continue/return`；
- 算术、逻辑、比较和赋值运算符；
- 逗号、分号、括号、花括号和方括号；
- 文件结束。

每个 token 带 `Span`。lexer 在读取 token 前记录 byte offset、line 和 column，错误可定位到非法字节、无效整数或未闭合字符串/注释。

### 2.2 数字字面量

[`lex_number`](../../src/frontend/lexer.rs#L157) 区分：

- 十进制整数；
- 前导零八进制整数；
- `0x`/`0X` 十六进制整数；
- 十进制小数和 `e/E` 指数；
- 十六进制小数和 `p/P` 二进制指数。

整数在 lexer 中先解析成 `i64`，HIR 再检查/转换到语言使用的 `i32` 常量。浮点 token 暂存原文本，以便 HIR builder 用十进制或自实现的十六进制浮点解析器产生准确的 `f32` bit pattern。

### 2.3 注释与字符串

[`skip_ws_and_comments`](../../src/frontend/lexer.rs#L255) 跳过空白、`//` 行注释和 `/* ... */` 块注释。块注释不做嵌套；到文件结束仍未见 `*/` 就返回错误。

[`lex_string`](../../src/frontend/lexer.rs#L224) 支持 `\n`、`\t`、`\"` 和 `\\`，其他反斜杠后字节按字符保留。字符串主要服务 SysY 计时相关语法/运行时接口；它不是一个通用 C 字符串类型系统。

### 2.4 这一层没有什么

lexer 不知道名字指向哪个声明，不检查函数参数，不计算数组维度，不区分 `-1` 是负字面量还是一元负号。负号始终是独立 token，语义由 parser 和 HIR 处理。

## 3. Parser：递归下降和优先级

[`Parser::new`](../../src/frontend/parser.rs#L14) 一次性取得全部 token，parser 只维护当前索引。`parse_program` 反复解析顶层声明或函数定义。

### 3.1 顶层判别

非 `const` 顶层项先读取类型和名字：若后面是 `(`，按函数解析；否则按变量声明解析。`void` 变量会在 parser 阶段拒绝。

函数签名在 AST 中仍保存字符串名字、源类型和参数数组维度表达式。parser 不要求被调用函数已经出现；全局收集和前向调用支持由 HIR 的分阶段构建完成。

### 3.2 表达式优先级

递归下降层级从低到高为：

```text
logical-or
  -> logical-and
  -> equality
  -> relational
  -> additive
  -> multiplicative
  -> unary
  -> primary
```

对应入口见 [`src/frontend/parser.rs:235`](../../src/frontend/parser.rs#L235)。每一层用循环构造左结合二元树；一元 `+ - !` 递归进入 unary。函数调用、括号、字面量和 lvalue 在 primary/unary 附近判别。

这个设计意味着 AST 已正确表达优先级，例如：

```text
a + b * c
```

得到 `Add(a, Mul(b,c))`，但仍未决定 `a/b/c` 的类型和是否插 cast。

### 3.3 数组与初始化语法

变量定义保存任意多个 `[...]` 维度表达式。函数数组参数的第一维写成空 `[]`，后续维度仍是表达式。初始化器递归解析为：

```text
Init::Expr(expr)
Init::List(Vec<Init>)
```

parser 只保留花括号嵌套，不把它展平成线性元素序列。按数组子对象边界补零和对齐由 HIR builder 完成。

### 3.4 结构化语句

AST 保留 block、empty、expression、assignment、if/else、while、break、continue 和 return。这里还没有基本块或跳转边。`break` 是否位于循环内也在 HIR builder 检查，而不是依赖 parser 栈。

## 4. AST：有意只保存语法

AST 定义见 [`src/frontend/ast.rs`](../../src/frontend/ast.rs)。关键边界是：

- 名字仍是 `String`；
- 表达式没有类型字段；
- 数组维度仍是表达式；
- initializer 仍按源花括号嵌套；
- `&&`、`||` 仍是表达式节点，尚未生成短路 CFG；
- `if` 和 `while` 仍是树结构；
- 没有 alias、range、dominance 或 loop facts。

因此任何依赖“这个名字是全局对象”“这个下标在范围内”“这个调用纯”的优化，都不能直接从 AST 形状得出。

## 5. HIR 的四阶段构建

[`HirBuilder::build`](../../src/hir/builder.rs#L39) 严格按以下顺序：

1. 安装 SysY runtime 函数；
2. 收集并构建全局声明；
3. 收集所有源码函数签名；
4. 构建函数参数和函数体。

分阶段的直接效果是函数体可以调用后文定义的函数。函数签名先进入全局 scope，构建 body 时再解析调用。

### 5.1 Runtime 函数

[`install_runtime_functions`](../../src/hir/builder.rs#L51) 安装 `getint/getch/getfloat/getarray/getfarray`、输出函数以及 `starttime/stoptime`。`getarray` 和 `getfarray` 还带 `returns_nonnegative` contract；这是一条显式函数契约，后续分析可以使用，不能把所有返回 `i32` 的 runtime 函数都假设非负。

### 5.2 符号表和作用域栈

`SymbolTable` 使用 arena 分配稳定 `SymbolId`，见 [`src/hir/symbol.rs:65`](../../src/hir/symbol.rs#L65)。`Symbol` 保存：

- name；
- `SymbolKind`；
- scalar/pointer type；
- 可选数组形状；
- const 属性和值；
- 可选函数签名。

`ScopeStack` 是 `Vec<BTreeMap<String, SymbolId>>`。声明只检查当前 scope 重复，解析从最内层向外查找。因此：

```text
int x;
{
    int x;
}
```

会产生两个不同 `SymbolId`；内层引用解析到内层 symbol。测试锚点是 [`tests/hir.rs:41`](../../tests/hir.rs#L41)。

### 5.3 类型层次

HIR 将类型分成三个相关概念：

| 类型 | 表示什么 |
| --- | --- |
| `ScalarType` | `I32` 或 `F32` |
| `HirType` | `Void`、scalar 或 pointer |
| `ValueType` | 表达式产生的 void/scalar/pointer value |

数组形状单独保存在 `ArrayType { element, dims }`，而数组表达式在需要作为值传递时退化为 pointer value。这样可以同时保留对象形状与调用参数的指针语义。

`ConstValue::F32` 保存 `u32` bits，而不是把 Rust `f32` 直接作为可哈希/可排序字段。这让 dump、相等和全局初始化使用稳定 bit pattern。

### 5.4 函数参数

标量参数保持标量类型。数组参数的第一维在调用约定中退化，HIR signature 保存 pointer type 和剩余的已求值维度。每个剩余维度必须是合法常量维度。

参数符号进入函数 scope，kind 为 `Param`。调用构建时会把实参数量、scalar/pointer 形状和必要的 scalar cast 与签名对齐。

## 6. HIR 类型检查与 cast 插入

每个 `HirExpr` 都有 `ValueType`，见 [`src/hir/tree.rs:89`](../../src/hir/tree.rs#L89)。表达式 kind 只包括已解析的 const/place/call/unary/binary/cast。

### 6.1 标量转换

[`build_expr_as`](../../src/hir/builder.rs#L450) 先构建表达式，再通过 `cast_expr` 转到目标 scalar type。赋值、return、函数实参和 initializer 都走这条路径。因此 MIR 不需要重新猜测 `int` 与 `float` 的隐式转换位置。

测试 [`tests/hir.rs:27`](../../tests/hir.rs#L27) 检查浮点 cast 已在 HIR 中显式存在。

### 6.2 二元表达式

HIR builder 根据两个 operand 的 value type 决定共同 scalar type：需要时把 `i32` 转为 `f32`。比较产生 `i32` truth value；算术产生共同 scalar type。余数只允许整数。

逻辑 `&&` 与 `||` 仍保留为 HIR binary kind，但 MIR builder 会把它们变成短路控制流，而不是 eager binary instruction。

### 6.3 条件

[`build_condition`](../../src/hir/builder.rs#L439) 只接受 scalar value，拒绝 void、array 或 pointer 直接作为条件。MIR 再显式生成 `value != zero(type)`，得到 `i32` discriminator。

### 6.4 place 与数组衰减

`HirPlace` 保存 base `SymbolId`、逐维 typed index 和最终 `PlaceType`。构建时检查：

- base 确实是对象/参数而非函数；
- 每个 index 是可转为 `i32` 的 scalar；
- 索引维数不超过对象维数；
- 完全索引得到 scalar；
- 部分索引得到子数组/pointer 形状。

当数组作为函数实参或表达式 value 使用时，HIR 表达为 pointer；当完全索引时仍是 scalar place。

## 7. 常量求值和初始化规范化

### 7.1 常量表达式

数组维度、const scalar 和全局 initializer 必须在 HIR 构建期求值。整数加减乘使用 `i32` wrapping 模型；除零和余数除零报错。十六进制浮点由 [`parse_hex_float_literal`](../../src/hir/builder.rs#L1091) 解析 significand 与二进制指数，再转为 `f32`。

常量求值只解析 const symbol 和支持的纯表达式；普通 local、call 或运行时值不能作为维度/全局常量。

### 7.2 全局初始化

全局对象最终只有：

```text
GlobalInit::Zero
GlobalInit::ConstWords(Vec<u32>)
```

每个 scalar 占一个 32-bit word；`i32` 保存补码 bits，`f32` 保存 IEEE single-precision bits。未显式初始化的全局是全零。

### 7.3 局部聚合初始化

`NormalizedInit` 保存 element type、dims 和长度等于元素总数的 `Vec<Option<HirExpr>>`。花括号层级按子数组边界对齐，缺失位置用 `None` 表示零。

MIR lowering 对局部聚合先发一条整体 `ZeroInit`，再只为 `Some(expr)` 的位置发显式赋值。这样：

- 语义上所有未列出元素为零；
- 中间表示不需要为每个零元素都创建一条源级表达式；
- 后续 `DeferZeroInit`、`LargeZeroInitLoop` 和 overwrite pass 能看到整体初始化意图。

初始化规范化测试见 [`tests/hir.rs:66`](../../tests/hir.rs#L66)，最终汇编形状测试见 [`tests/basic.rs:77`](../../tests/basic.rs#L77)。

## 8. HIR 语句的语义检查

[`build_stmt`](../../src/hir/builder.rs#L361) 处理：

- assignment：目标必须是 scalar place，const 对象不可写，右值 cast 到目标类型；
- if/while：condition 必须是 scalar；
- break/continue：`loop_depth` 为零时拒绝；
- return：根据当前函数返回类型检查是否有值并插 cast；SysY 源函数不返回 pointer；
- nested block：push/pop 新 scope。

HIR 没有生成 CFG，因此它用结构栈检查 break/continue；MIR builder 再用实际 `loop_stack` 把它们转为跳转目标。

## 9. MIR 数据模型

定义见 [`src/mir/tree.rs`](../../src/mir/tree.rs)。

### 9.1 Program 与 Function

`MirProgram` 保存共享 symbol table、global 和 function。`MirFunction` 保存函数 symbol/signature、local arena、basic-block arena 和 entry。

arena ID 是稳定索引，不是源代码序号。优化重建 arena 时必须显式生成 remap；不能假设 block/local raw ID 永远不变。

### 9.2 Local

`LocalKind` 区分：

- `Param`；
- `Source`；
- `Temp`；
- pass 创建的 `CompilerFrame`；
- `ReturnSlot`。

`LocalDecl` 带 `MirType`，数组等对象还带 `MirObjectType { element, dims }`。pointer value 的类型与 pointer 指向对象的身份是两件事。

### 9.3 Place

MIR place 是递归地址描述：

```text
Local(local)
Global(symbol)
Deref(pointer_local)
Index { base, index, stride, element }
```

多维索引通过嵌套 `Index` 表示。每一层 stride 是以 scalar element 为单位的行主序跨度；Machine lowering 再乘当前 scalar 的四字节宽度。

### 9.4 Operand、Rvalue 与 Statement

`Operand` 是 const、copy place 或 move place。`Rvalue` 是 use、unary、binary、cast、address-of 或显式 load。Statement 是 assign、store 或 zero-init。

需要区分：

- `Assign { place, rvalue }` 可以写 local/global/index 等 place；
- `Store { address, value, ty }` 表达已有 pointer operand 的间接写；
- `Load(place)` 是显式读；
- 某些 `Use(Copy(place))` 也可能在 lower 时产生读，分析必须使用统一 place visitor/内存效果逻辑，不能只看枚举名字。

### 9.5 Terminator

每个 basic block 恰有一个 terminator：

- `Goto`；
- `SwitchBool`；
- `SwitchInt`；
- `Call { ..., target }`；
- `Return`；
- `Unreachable`。

call 是 terminator，因为调用结果在控制转移边界定义，并且 call 的内存/控制效果天然切断块。这一点会影响 SSA 定义位置、phi edge copy 拆边和 Machine 调用隐式效果。

## 10. HIR 到 MIR 的函数构建

[`build_mir`](../../src/mir/builder.rs#L16) 复制 HIR symbols/globals，然后逐函数建立 MIR。`MirBuilder` 维护：

- HIR program 和当前 function；
- symbol 到 local 的映射；
- local/block arena；
- current block；
- break/continue 目标栈。

新块初始 terminator 为 `Unreachable`，表示“尚未封口”。`set_terminator` 后块关闭；`goto_if_open` 只给仍开放的路径补跳转。这防止 return/break 后又错误追加正常 fallthrough。

## 11. 结构化控制流怎样变成图

### 11.1 `if`

[`lower_if`](../../src/mir/builder.rs#L227) 固定创建 then、else、join 三块：

```text
current --condition--> then
        \------------> else

then --if open--> join
else --if open--> join
```

即使没有源 `else`，也创建空 else block 再跳到 join。后续 `simplify-cfg` 可删除冗余结构。

### 11.2 `while`

[`lower_while`](../../src/mir/builder.rs#L252) 创建 head、body、exit：

```text
current -> head
head --true--> body
head --false-> exit
body --if open--> head
```

进入 body 前将 `{ head, exit }` 压入 loop stack：`continue -> head`，`break -> exit`。嵌套循环自然使用栈顶目标。

初始 lowering 只产生自然结构，不保证后续高级 pass 所需的唯一 preheader、唯一 latch 和 dedicated exits；`loop-simplify` 专门建立这些规范形状。

### 11.3 短路条件

[`lower_condition`](../../src/mir/builder.rs#L484) 递归处理：

```text
a && b:
  a true  -> evaluate b
  a false -> false target

a || b:
  a true  -> true target
  a false -> evaluate b
```

因此 RHS 只在语言要求的路径执行。普通表达式 lowering 不会生成 eager MIR `And/Or` 来模拟短路。

### 11.4 短路表达式值

当 `a && b` 自身需要一个 `i32` value 时，[`lower_short_circuit_value`](../../src/mir/builder.rs#L437) 创建 true、false、join 和 RHS block；true path 给 result 写 1，false path 写 0，再在 join 读取 result。后续标量 SSA 会在 join 为 result 放 phi。

测试 [`tests/mir.rs:61`](../../tests/mir.rs#L61) 检查 MIR 没有 eager binary `and/or`。

### 11.5 Call

[`lower_call`](../../src/mir/builder.rs#L402) 先按源顺序降低全部参数；非 void call 新建 temp destination；再创建 continuation block，把当前块 terminator 设为 call，并把 current 移到 continuation。

```text
block:
  argument computations
  call callee(args) -> destination, continuation

continuation:
  uses of destination
```

这使 call 的结果定义点位于 terminator，而不是 continuation 的第一条 statement。SSA verifier 和 out-of-SSA 必须按这个位置模型处理。

## 12. 表达式与 place lowering

### 12.1 纯表达式

const 直接成为 operand。普通 unary/binary/cast 各创建一个 `Temp` local 和一条 `Assign`，返回对 temp 的 copy operand。这个三地址式形状让 MIR pass 可以逐 statement 匹配和替换。

### 12.2 标量 place

完全索引得到 scalar place，作为值时返回 `Copy(place)`。后续层会根据 place 类别决定它是寄存器 copy 还是 memory read。

### 12.3 数组和 pointer place

数组/部分索引表达式需要地址时，MIR 创建 temp 并赋 `AddressOf(place)`。pointer 参数完全未索引时直接复制 pointer local；索引 pointer 时 base 变为 `Deref(local)`，再叠加 `Index`。

[`lower_place`](../../src/mir/builder.rs#L541) 根据 HIR 已知 dims 计算每层 stride。若对象维度为 \([d_0,d_1,\ldots,d_{n-1}]\)，第 \(k\) 维 stride 为：

\[
s_k=\prod_{j=k+1}^{n-1} d_j.
\]

嵌套 place 最终表示行主序标量偏移：

\[
offset_{element}=\sum_k i_k s_k.
\]

此处尚未乘字节宽度，也未选择 `slli/add/mul`；这些属于 Machine lowering。

## 13. MIR 初始图的不变量与 verifier

MIR verifier 入口是 [`verify_mir_program`](../../src/mir/verify.rs)。它检查的核心包括：

- entry 和所有 target block 有效；
- local、global、symbol、place 引用有效；
- rvalue/operand/place 的类型匹配；
- return 与函数签名匹配；
- call 参数、destination 与 callee signature 匹配；
- index/address 结构合法；
- block 有合法 terminator。

测试锚点：

- 最小 MIR：[`tests/mir.rs:30`](../../tests/mir.rs#L30)
- 控制流 lowering：[`tests/mir.rs:38`](../../tests/mir.rs#L38)
- call 与数组初始化：[`tests/mir.rs:77`](../../tests/mir.rs#L77)
- 非法 target：[`tests/mir.rs:138`](../../tests/mir.rs#L138)
- return 类型错误：[`tests/mir.rs:156`](../../tests/mir.rs#L156)
- call 参数错误：[`tests/mir.rs:174`](../../tests/mir.rs#L174)

MIR verifier 不证明优化前后语义等价，不证明 alias/no-wrap/trip count，也不要求 local 单定义。具体 pass 的合法性由分析和匹配器承担。

## 14. 前端事实如何服务后续优化

| 前端/HIR 事实 | 后续用途 |
| --- | --- |
| 稳定 `SymbolId` 与 `SymbolKind` | 区分 local/global/function/runtime，不依赖名字猜测 |
| 显式 scalar/pointer type | cast、比较、寄存器类别和 ABI lowering |
| `ArrayType.dims` 与 MIR stride | 仿射地址、对象边界、initializer 和地址强度削弱 |
| `is_const` 与 `ConstValue` | HIR 常量替换、全局初值、MIR folding |
| runtime `FunctionContract` | 非负返回等受限范围事实 |
| 规范化 initializer | zero-init lowering、overwrite 分析、小对象值分析 |
| 短路 CFG | 正确副作用顺序和后续 CFG/SSA 分析 |
| call terminator | 函数效果、内存 clobber、SSA 定义点、机器调用约定 |

这些事实只提供语义基础。例如，两个 global 有不同 `SymbolId` 可以帮助别名分析区分对象根；但一个未知 pointer 仍可能指向它们，具体 load/store pass 仍必须查询 `AliasFacts`。

## 15. 复盘命令与答辩问题

查看 HIR 是否插入 cast、解析 symbol 和展平 initializer：

```sh
target/debug/compiler input.sy --emit-hir -o /tmp/input.hir
```

查看结构化语句怎样成为 CFG：

```sh
target/debug/compiler input.sy --emit-mir -o /tmp/input.raw.mir
```

建议能现场回答：

1. 为什么先收集函数签名再构建函数体；
2. 为什么 AST 名字不能作为别名证明；
3. 数组参数为何同时需要 pointer type 和剩余 dims；
4. 花括号 initializer 怎样变成整体清零加非零/动态元素写；
5. `&&`/`||` 为何必须产生控制流而非 eager binary；
6. 为什么 call 是 MIR terminator；
7. `Index.stride` 是元素跨度还是字节跨度；
8. 哪些正确性已由 HIR 保证，哪些仍必须由 MIR 分析证明。

如果能从一个源 `while` 画出 MIR head/body/exit，再指出 `loop-simplify` 将补出的 preheader、latch 和 dedicated exit，就已经把前端结构与后续循环图算法连了起来。
