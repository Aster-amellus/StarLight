# StarLight Architecture Analysis

This file used to contain a generated function-level snapshot of an older
compiler architecture. That snapshot described the direct AST-to-RV64GC backend
as the default path and referenced `src/codegen/riscv.rs`, which has now been
removed.

Use the current architecture document instead:

- `docs/compiler-architecture.md`

The current pipeline is:

```text
source -> AST -> typed HIR -> CFG MIR -> RV64GC assembly
```

Current detailed references:

- `docs/frontend-ast.md` for parser AST boundaries.
- `docs/typed-hir.md` for semantic HIR design.
- `docs/cfg-mir.md` for CFG MIR design.
- `docs/ir-design.md` for cross-layer IR ownership.
- `docs/ir-migration.md` for completed migration status and next optimization
  work.
- `docs/ir-text-format.md` for HIR/MIR dump artifacts.
