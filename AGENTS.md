# StarLight Agent Notes

This repository is a single-package Rust SysY compiler targeting RV64GC.

## Project Rules

- Keep the Cargo shape simple: one package, `src/lib.rs` plus `src/*.rs` and
  directory modules. Do not introduce a workspace split or `mod.rs`.
- Rust MSRV is 1.85. Avoid syntax or library APIs newer than that.
- Do not add third-party crates unless the user explicitly asks for one.
- Preserve the contest CLI shape:
  `compiler <input> -S -o <output> [-O1]` and the HIR/MIR/SSA/LIR dump flags.
- The default assembly path is `AST -> typed HIR -> CFG MIR -> SSA -> LIR ->
  Machine RV64GC -> GreedyRA -> assembly`. The old AST assembly backend is gone.
- Treat `docs/onboarding.md` as the human handoff entry point and
  `docs/compiler-architecture.md` as the current architecture source of truth.

## Validation

Use lightweight local checks before expensive Docker or benchmark work:

```sh
cargo fmt --check
cargo test
```

For behavior-sensitive backend changes, also compare generated assembly for a
small representative subset before and after the change:

```sh
compiler Test_Cases/RISCV-1/crypto-1.sy -S -o /tmp/crypto-1.s -O1
compiler Test_Cases/RISCV-1/if-combine3.sy -S -o /tmp/if-combine3.s -O1
```

Docker is the authoritative correctness environment when available:

```sh
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/functional temp_result/docker-functional-impl
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/h_functional temp_result/docker-hfunctional-impl
```

## Optimization Discipline

- Split correctness bugs from slow-but-correct performance cases.
- Keep conservative and aggressive optimization work in separate commits.
- For conservative rewrites, state the algebraic or data-flow invariant that
  proves equivalence.
- Do not make alias assumptions from source names. Use MIR alias facts or stay
  conservative.
- BOOM v3 on FPGA is the contest performance target. QEMU timing is only an
  iteration signal.
