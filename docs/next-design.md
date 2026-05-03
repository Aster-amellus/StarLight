# StarLight Next Design

StarLight is currently a direct AST-to-RV64GC compiler with a working
correctness baseline. The next phase is to introduce typed IR layers without
breaking the `scripts/run-functional-all.sh` result.

Detailed design documents:

- `docs/typed-hir.md`: complete typed HIR design, module layout, semantic
  ownership, data structures, builder interface, traits, and dump format.
- `docs/ir-design.md`: IR model, typing rules, aggregate initialization, MIR
  shape, and backend boundary.
- `docs/ir-migration.md`: ordered migration plan from AST direct lowering to
  `AST -> typed HIR -> CFG MIR -> RISC-V`.
- `docs/ir-text-format.md`: stable HIR/MIR dump format and artifact layout.

Baseline checks:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
scripts/run-functional-all.sh
```

Acceptance for each IR implementation milestone remains:

```text
SUMMARY passed=99 failed=0 skipped=0
```
