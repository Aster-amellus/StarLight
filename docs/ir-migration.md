# StarLight IR 迁移状态

默认编译器路径的 IR 迁移已经完成。当前的公开汇编流水线为：

```text
source -> AST -> typed HIR -> CFG MIR -> RV64GC assembly
```

已移除的路径为：

```text
source -> AST -> direct RV64GC assembly
```

`src/codegen/riscv.rs`、`--emit-ast-asm` 和 `STARLIGHT_BACKEND=ast`
已不再属于本项目。

## 已完成的里程碑

## 步骤 1：类型化 HIR 设计与数据结构

类型化 HIR 位于：

```text
src/hir/lib.rs
src/hir/types.rs
src/hir/symbol.rs
src/hir/tree.rs
src/hir/builder.rs
src/hir/dump.rs
```

它负责语义检查、符号 ID、类型信息、显式转换、常量求值
和规范化初始化。

## 步骤 2：AST 到类型化 HIR

`build_typed_hir(source)` 将源码解析为 AST 并构建 `HirProgram`。

构建器：

- 安装 SysY 运行时函数签名；
- 在降级函数体之前收集用户函数签名；
- 用词法作用域解析名称；
- 求值常量标量和数组维度；
- 插入显式标量转换；
- 规范化聚合初始化列表。

## 步骤 3：HIR 产物输出

CLI 可输出稳定的 HIR 文本：

```sh
compiler testcase.sy --emit-hir -o testcase.hir
```

功能性运行脚本在 `temp_result/` 下的生成汇编和实际输出产物旁边
写入 `<case>.hir`。

## 步骤 4：CFG MIR 设计与实现

CFG MIR 位于：

```text
src/mir/lib.rs
src/mir/tree.rs
src/mir/builder.rs
src/mir/dump.rs
```

MIR 拥有显式的基本块、局部变量、位置、操作数、右值、语句和终结指令。
它将结构化的 HIR 控制流——包括 `if`、`while`、`break`、`continue`
以及短路 `&&` / `||`——降级为基本块边。

## 步骤 5：MIR 产物输出

CLI 可输出稳定的 MIR 文本：

```sh
compiler testcase.sy --emit-mir -o testcase.mir
```

转储以确定性顺序列出全局变量、函数局部变量、基本块、语句和终结指令。

## 步骤 6：MIR 到 RV64GC 后端

默认汇编生成消费 MIR：

```sh
compiler testcase.sy -S -o testcase.s
```

调试别名同样消费 MIR：

```sh
compiler testcase.sy --emit-mir-asm -o testcase.s
```

两种模式均使用 `codegen::mir_riscv::MirRiscvCodegen`。

已完成的迁移验收标准：

- 生成的汇编可与竞赛 GCC 13.3 RV64GC sysroot 链接；
- `scripts/run-functional-all.sh` 报告 `passed=100 failed=0 skipped=0`；
- 旧的 AST 汇编后端入口点已从 CLI、脚本和代码中移除。

## 当前验证关卡

在修改 IR 或后端行为之前，运行：

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
scripts/run-functional-all.sh temp_result/functional-all
```

预期的功能测试汇总：

```text
SUMMARY passed=100 failed=0 skipped=0
```

## 下一阶段：O1 优化

下一阶段应添加真正的 MIR 遍流水线，而非再增加一层 IR。

推荐的首个模块：

```text
src/mir/passes.rs
```

推荐的公开入口：

```rust
pub trait MirPass {
    fn name(&self) -> &'static str;
    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError>;
}

pub fn run_o1_passes(program: &mut MirProgram) -> Result<(), CompileError>;
```

`CompileOptions.optimize` 应在 MIR 构建和 RISC-V 降级之间选择此遍流水线：

```text
build_mir -> run_o1_passes -> MirRiscvCodegen
```

首批低风险遍：

- 简化空基本块和冗余跳转；
- 常量折叠 MIR 整型右值；
- 删除不可达基本块；
- 删除无副作用的死临时赋值。

后端工作应是目标特定且局部的，例如立即数形式指令选择和减少
明显死临时变量的栈流量。

在 MIR 遍流水线和基准测试对比稳定之前，不要添加 SSA、全局寄存器分配、
MemorySSA 或广泛的别名分析。
