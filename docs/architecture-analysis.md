# StarLight 架构分析

此文件原本包含一个旧版编译器架构的函数级快照。该快照将 AST 直出 RV64GC
后端描述为默认路径，并引用了现已删除的 `src/codegen/riscv.rs`。

请改用当前的架构文档：

- `docs/compiler-architecture.md`

当前流水线为：

```text
source -> AST -> typed HIR -> CFG MIR -> RV64GC assembly
```

当前详细参考文档：

- `docs/frontend-ast.md` — 解析器 AST 边界。
- `docs/typed-hir.md` — 语义 HIR 设计。
- `docs/cfg-mir.md` — CFG MIR 设计。
- `docs/ir-design.md` — 跨层 IR 职责划分。
- `docs/ir-migration.md` — 已完成的迁移状态及下一步优化工作。
- `docs/ir-text-format.md` — HIR/MIR 转储产物。
