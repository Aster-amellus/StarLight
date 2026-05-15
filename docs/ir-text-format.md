# StarLight IR 文本格式

IR 转储是调试和回归测试产物。它们应足够稳定以便进行基于 diff 的审查，
并应与生成的汇编和输出产物放在一起。

## 产物位置

对于功能测试用例：

```text
temp_result/docker-functional-all/<case>/<case>.hir
temp_result/docker-functional-all/<case>/<case>.mir
temp_result/docker-functional-all/<case>/<case>.s
temp_result/docker-functional-all/<case>/expected.out
temp_result/docker-functional-all/<case>/actual.out
temp_result/docker-functional-all/<case>/diff.txt
```

功能测试 runner 当前自动保存 HIR、MIR 和最终 assembly。SSA 和 LIR
转储目前已实现，但需要通过 CLI 显式生成：

```sh
compiler testcase.sy --emit-hir -o testcase.hir
compiler testcase.sy --emit-mir -o testcase.mir
compiler testcase.sy --emit-ssa -o testcase.ssa
compiler testcase.sy --emit-lir -o testcase.lir
compiler testcase.sy -S -o testcase.s
compiler testcase.sy --emit-mir-asm -o testcase.s
```

## 通用规则

- 使用 ASCII 文本。
- 使用两个空格缩进。
- 尽量输出源码名称。
- 使用确定性局部变量 ID：`%0, %1, %2`。
- 使用确定性基本块 ID：`bb0, bb1, bb2`。
- 在定义和转换处显式输出类型。
- 浮点常量输出为 `f32:0x<8位十六进制>` 以避免十进制偏差。
- 整型常量输出为有符号十进制 `i32:<值>`。
- 不要使用 Rust `Debug` 输出作为最终转储格式。
- 不要输出地址、指针值、哈希表顺序或主机相关路径。

## HIR 转储格式

推荐的 HIR 布局：

```text
hir module

global const PI: f32 = f32:0x40490fdb
global var arr: [i32; 4] = [i32:1, i32:2, zero, zero]

fn add(a: f32, b: f32) -> f32 {
  return (a + b): f32
}
```

约定：

- 表达式行末尾以 `:` 后跟最终类型；
- 转换是显式的：`cast<i32 -> f32>(x)`；
- 数组初始化列表以行优先顺序输出展平条目；
- 隐式零填充输出为 `zero`；
- 左值输出为 `name[index][index]`。

典型的 HIR 示例：

```text
let x: f32 = cast<i32 -> f32>(i32:2)
if x: f32 then structured-stmt
call putfloat(x: f32): i32
```

HIR 保持结构化，因此 `if` 和 `while` 可输出为嵌套语句。
真值转换由 MIR 降级处理，而非 HIR 中的布尔转换。

## MIR 转储格式

推荐的 MIR 布局：

```text
mir fn add(%0: f32, %1: f32) -> f32 {
  locals:
    %2: f32

  bb0:
    %2 = add.f32 copy %0, copy %1
    return copy %2
}
```

控制流：

```text
bb0:
  %2 = lt.i32 copy %0, i32:10
  switch copy %2 -> [0: bb2, otherwise: bb1]

bb1:
  goto bb0

bb2:
  return i32:0
```

内存操作：

```text
%3 = addr_of local %arr
zero_init %arr, elements=16
store.i32 place %arr[%i], copy %value
%4 = load.f32 place %matrix[%row, %col]
```

调用：

```text
call putfarray(copy %len, addr_of %arr) -> %ret then bb3
```

约定：

- 每条创建或写入局部变量的指令均声明目标；
- 在歧义重要的情况下，操作名带类型后缀，例如 `add.i32`、`add.f32`、
  `cast.i32.f32`；
- 分支仅指向基本块标签；
- 调用节点输出被调用者名称、带类型操作数、可选目标以及下一基本块。

## SSA 转储格式

SSA 转储布局与 MIR 类似，但可提升 scalar local 的读写会变成 `$<id>`
SSA value：

```text
ssa fn main() -> i32 {
  values:
    $0: i32 ; source %0 ; initial_zero

  bb0:
    $1 = add.i32 $0, i32:1
    goto bb1

  bb1:
    $2 = phi %0 [bb0: $1, bb2: $3]
    return $2
}
```

约定：

- `%<id>` 仍表示 MIR local 或内存 place；
- `$<id>` 表示 SSA value；
- `phi` 显式记录原始 local 和每条 predecessor edge 的 incoming value；
- array、global、address-taken local 和 store/load 仍以 place 形式输出。

`--emit-ssa -O1` 会先运行 MIR O1 pass，再构造 SSA 并执行 SSA cleanup。
默认 `-S -O1` 还会把 SSA 候选降到 LIR，但只在函数级成本模型认为收益
足够时采用该 SSA-LIR 候选。

## LIR 转储格式

LIR 是默认后端 IR。它保留 MIR 的 CFG 结构，但把没有内存身份的标量
降为 virtual register，把数组、聚合和 address-taken local 降为
frame object：

```text
lir fn main() -> i32 {
  vregs:
    v0: i32

  frame_objects:
    f0 arr: [i32; 4]

  bb0:
    v0 = add.i32 i32:1, i32:2
    return copy v0
}
```

`--emit-lir -O1` 使用与默认 assembly 相同的 `build_lir` 路径：
先运行 MIR O1，再构造直接 LIR 与 SSA-LIR 候选，清理后按函数选择。

## 快照策略

谨慎使用快照风格测试：

- 一个标量整型用例；
- 一个浮点转换/调用用例；
- 一个嵌套数组初始化用例；
- 一个带 break/continue 的循环用例；
- 一个多参数调用用例。

完整的功能测试套件仍然是最权威的行为测试。IR 快照用于捕获结构回归，
而非替代运行时验证。
