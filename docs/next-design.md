# StarLight Next Design

StarLight currently has working HIR, CFG MIR, and a MIR-to-RV64GC backend. The
default `-S` assembly path now lowers through MIR. The old direct AST-to-RV64GC
assembly backend has been removed.

Detailed design documents:

- `docs/compiler-architecture.md`: current end-to-end architecture, data flow,
  important data structures, backend bottlenecks, and optimization placement.
- `docs/frontend-ast.md`: parser AST boundary, data structures, syntax-only
  ownership, and AST-to-HIR lowering contract.
- `docs/typed-hir.md`: complete typed HIR design, module layout, semantic
  ownership, data structures, builder interface, traits, artifact output, and
  dump format.
- `docs/cfg-mir.md`: CFG MIR design and current v0 implementation contract,
  including locals, blocks, places, operands, rvalues, statements, terminators,
  lowering interfaces, and dump interfaces.
- `docs/ir-design.md`: IR model, typing rules, aggregate initialization, MIR
  shape, and backend boundary.
- `docs/ir-migration.md`: completed migration status and next O1 optimization
  work.
- `docs/ir-text-format.md`: stable HIR/MIR dump format and artifact layout.

Baseline checks:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
scripts/run-functional-all.sh
```

IR artifacts can be generated directly:

```sh
compiler testcase.sy --emit-hir -o testcase.hir
compiler testcase.sy --emit-mir -o testcase.mir
compiler testcase.sy --emit-mir-asm -o testcase.s
```

Acceptance for each IR implementation milestone remains:

```text
SUMMARY passed=100 failed=0 skipped=0
```

## Next Engineering Step

The next implementation step is an `-O1` optimization pipeline:

```text
build_mir -> run_o1_passes -> MirRiscvCodegen
```

Start with low-risk MIR passes:

- simplify empty blocks and redundant gotos;
- constant fold safe integer rvalues;
- remove unreachable blocks;
- remove dead temporary assignments with no side effects.

Use backend peepholes only for target-specific emission quality, such as
immediate-form arithmetic or avoiding stack slots for dead temps. Do not add
SSA, global register allocation, MemorySSA, or broad alias analysis before the
MIR pass pipeline is validated.
