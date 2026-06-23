# StarLight Agent Notes

This repository is a single-package Rust SysY compiler targeting RV64GC.

## Project Rules

- Keep the Cargo shape simple: one package with a single-member workspace only
  for shared lints. Do not introduce additional packages, workspace members, or
  `mod.rs`.
- Rust MSRV is 1.85. Avoid syntax or library APIs newer than that.
- Do not add third-party crates unless the user explicitly asks for one.
- Preserve the contest CLI shape:
  `compiler <input> -S -o <output> [-O1]` plus `--emit-hir`, `--emit-mir`,
  `--emit-ssa`, and `--emit-lir`. Debug flags such as `--verify-each`,
  `--verify-mir-each`, `--verify-ssa-each`, `--verify-lir`, `--dump-before`,
  `--dump-after`, `--print-pass-stats`, and `--time-passes` must remain
  additive stderr diagnostics; they must not change the `-o` output contract.
- The default assembly path is `source -> lexer/parser AST -> typed HIR -> CFG
  MIR -> required pre-SSA lowering, or MIR O1 with -O1 -> scalar SSA ->
  optional SSA cleanup -> LIR -> optional LIR cleanup -> Machine RV64GC ->
  GreedyRA -> frame finalization / machine emit -> assembly`.
- The old AST assembly backend, direct MIR-to-LIR assembly route, MIR-to-RISC-V
  emitter, and LIR string emitter are gone. Do not reintroduce fallback backends
  or env-gated alternate pipelines unless explicitly requested.
- Treat `docs/compiler-architecture.md` as the current architecture source of
  truth. Use the layer docs under `docs/` for IR-specific details and
  `docs/superpowers/plans/2026-06-22-hotspot-optimization.md` for current
  optimization evidence.

## Source Map

- `src/main.rs` is a thin CLI wrapper. It parses flags, starts the 64 MiB worker
  thread, reads the input file, calls the library API, and writes `-o`.
- `src/lib.rs` owns the public API and real pipeline wiring:
  `build_typed_hir`, `build_mir`, `build_ssa_with_debug`,
  `build_lir_with_debug`, and `compile_to_asm_with_debug`.
- `src/frontend.rs` and `src/frontend/` contain the handwritten lexer, parser,
  and source-level AST. AST keeps syntax only; semantic decisions start in HIR.
- `src/hir/` performs SysY runtime installation, name resolution, type checking,
  constant evaluation, cast insertion, and initializer flattening.
- `src/mir/` is the CFG MIR layer and main optimization surface. Shared pass
  infrastructure lives in `src/mir/core.rs`, `src/mir/pass_manager.rs`,
  `src/mir/analysis/`, and `src/mir/passes/`.
- `src/mir/ssa/` implements scalar SSA construction, SSA verification, SSA
  cleanup, and SSA dumps. It is not MemorySSA.
- `src/lir/` is the target-independent low-level IR consumed by the backend.
  `src/lir/passes/` currently runs cleanup such as address hoisting, block
  cleanup, load-use scheduling, copy propagation, and dead vreg assignment
  removal.
- `src/codegen/riscv/machine/` owns LIR-to-Machine lowering, Machine IR
  verification, producer-copy/compare-branch combines, GreedyRA, physical
  register assignment, scheduling, frame finalization, and RV64GC emission.
- `tests/` covers layer-specific behavior for frontend basics, HIR, MIR,
  MIR analyses/passes, SSA, LIR, and MIR-to-RISC-V/backend behavior.

## Validation

Use lightweight local checks before expensive Docker or benchmark work:

```sh
cargo fmt --check
cargo test
```

For CLI, pipeline, pass, or backend changes, include at least one targeted dump
or assembly command that exercises the affected stage, for example:

```sh
compiler Test_Cases/functional/00_main.sy --emit-mir -o /tmp/00_main.mir -O1 --verify-each
compiler Test_Cases/functional/00_main.sy -S -o /tmp/00_main.s -O1
```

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
- Treat MemorySSA-lite and SCEV-lite as legality/analysis substrates unless the
  relevant pass proves a stronger invariant. Do not infer that their existence
  permits aggressive load/store reordering or complex loop transformation.
- MIR O1 is assembled in `src/mir/passes/pipeline.rs` and run through
  `src/mir/pass_manager.rs`. Preserve stable pass names and stderr debug
  behavior when changing pass order, pass stats, verifier hooks, or
  `STARLIGHT_MIR_MAX_PASSES` bisection behavior.
- SSA O1 is a fixed-point scalar cleanup pipeline in
  `src/mir/ssa/passes.rs`/`pass_manager.rs`. It should remain scalar-value SSA
  cleanup unless a task explicitly expands the analysis model.
- Machine/backend optimizations must account for RV64GC calling convention,
  physical register classes, frame objects, spill/reload correctness, and
  verifier expectations before and after register allocation.
- BOOM v3 on FPGA is the contest performance target. QEMU timing is only an
  iteration signal.

# Global Codex Working Rules

## Operating mode

- Default mode is diagnosis-first. Do not write code until the failure, bottleneck, or missing invariant has been localized.
- For nontrivial tasks, first inspect the repo, identify the relevant files, and state the smallest intended change.
- Prefer a minimal, targeted patch over broad refactors.
- Do not create demo-only, toy, "lite", "v2", "new", "tmp", or parallel replacement modules unless explicitly requested.
- If a feature is started, integrate it into the real execution path, add tests, and remove dead scaffolding.
- Do not add defensive fallback logic unless there is a concrete failure mode and a test or comment explaining it.
- Do not silently catch errors, ignore `Result`, add broad defaults, or mask invariants.
- Prefer explicit invariants and assertions over speculative defensive code.

## Evidence before implementation

Before implementing an optimization, produce:
1. the target symptom or missed opportunity;
2. the current code path responsible for it;
3. the semantic preconditions;
4. the expected performance or correctness effect;
5. the validation command.

If the evidence is weak, stop and report uncertainty instead of patching.

## Rust style

- Use idiomatic Rust, strong types, and clear ownership boundaries.
- Avoid `.clone()` to satisfy the borrow checker unless the cost is negligible or justified.
- Avoid `Arc<Mutex<_>>` as a default design escape hatch.
- Prefer domain-specific types over `String`, `usize`, or bool-heavy APIs when invariants matter.
- Public APIs and nontrivial invariants need comments or rustdoc.
- Obvious code does not need comments; subtle invariants do.

## Git rules

- Start by running `git status --short`.
- Never overwrite or revert user changes unless explicitly asked.
- Keep patches small and reviewable.
- Do not mix formatting-only changes with semantic changes.
- Do not commit unless explicitly asked.
- Before finishing, show `git diff --stat` and summarize changed files.

## Completion criteria

A task is not done until:
- the relevant tests/build/checks were run, or the reason they could not run is stated;
- the diff is reviewed for accidental broad changes;
- the final answer explains what changed, why, and how it was validated.
