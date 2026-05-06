# StarLight 下一步设计

StarLight 目前已有可工作的 HIR、CFG MIR 和 MIR 到 RV64GC 后端。
默认的 `-S` 汇编路径现在通过 MIR 降级。旧的 AST 直出 RV64GC
汇编后端已被移除。

详细设计文档：

- `docs/compiler-architecture.md`：当前端到端架构、数据流、
  重要数据结构、后端瓶颈以及优化插入点。
- `docs/frontend-ast.md`：解析器 AST 边界、数据结构、纯语法职责
  以及 AST 到 HIR 的降级契约。
- `docs/typed-hir.md`：完整的类型化 HIR 设计，包括模块布局、语义职责、
  数据结构、构建器接口、trait、产物输出及转储格式。
- `docs/cfg-mir.md`：CFG MIR 设计及当前 v0 实现契约，
  包括局部变量、基本块、位置、操作数、右值、语句、终结指令、
  降级接口和转储接口。
- `docs/ir-design.md`：IR 模型、类型规则、聚合初始化、MIR 形态
  及后端边界。
- `docs/ir-migration.md`：已完成的迁移状态及下一步 O1 优化工作。
- `docs/ir-text-format.md`：稳定的 HIR/MIR 转储格式及产物布局。

基线检查：

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
scripts/run-functional-all.sh
```

可直接生成 IR 产物：

```sh
compiler testcase.sy --emit-hir -o testcase.hir
compiler testcase.sy --emit-mir -o testcase.mir
compiler testcase.sy --emit-mir-asm -o testcase.s
```

每个 IR 实现里程碑的验收标准仍然是：

```text
SUMMARY passed=100 failed=0 skipped=0
```

## 下一步工程任务

下一步实现是 `-O1` 优化流水线：

```text
build_mir -> run_o1_passes -> MirRiscvCodegen
```

从低风险 MIR 遍开始：

- 简化空基本块和冗余跳转；
- 对安全的整型右值进行常量折叠；
- 删除不可达基本块；
- 删除无副作用的死临时赋值。

后端窥孔优化仅用于目标特定的发射质量提升，例如立即数形式的
算术运算或避免为死临时变量分配栈槽。在 MIR 遍流水线验证通过之前，
不要添加 SSA、全局寄存器分配、MemorySSA 或广泛的别名分析。
