# StarLight Optimization Project Map

## Contents

- Sources of truth
- Real compilation route
- Layer ownership
- Current optimization inventory
- Analysis and invalidation boundary
- Diagnostics
- Test ownership
- Evidence families
- Discovery checklist

## Sources of truth

Read current files instead of relying on memory:

1. `AGENTS.md`: repository policy and optimization gate.
2. `docs/compiler-architecture.md`: current pipeline and ownership.
3. `docs/optimization-pipeline.md`: canonical phase order, naming, compliance, and performance gate.
4. `docs/cfg-mir.md`, `docs/ssa.md`, `docs/lir.md`: layer semantics.
5. `docs/superpowers/plans/2026-06-22-hotspot-optimization.md`: historical hotspot evidence, not a current baseline.
6. `docs/superpowers/plans/2026-06-23-llvm-style-optimization-roadmap.md`: analysis-first route.
7. `docs/superpowers/plans/2026-06-24-loop-optimization-strictification.md`: strict loop-address and dependence design.

Plans contain historical measurements and incomplete tasks. Confirm every pass name, file, counter, and result against current source before acting.

## Real compilation route

```text
source
  -> lexer/parser AST
  -> typed HIR
  -> CFG MIR
  -> required pre-SSA lowering or MIR O1
  -> scalar SSA construction
  -> optional SSA fixed-point cleanup
  -> LIR lowering
  -> optional LIR cleanup
  -> RV64GC Machine lowering and combines
  -> GreedyRA, scheduling, frame finalization
  -> assembly emission
```

The assembly route always passes through SSA, LIR, and Machine IR. Do not reintroduce the removed AST assembly backend, direct MIR-to-LIR assembly route, MIR emitter, LIR string emitter, or an environment-selected alternate pipeline.

Public wiring lives in `src/lib.rs`; CLI parsing and output handling live in `src/main.rs`.

## Layer ownership

| Layer | Primary locations | Performance responsibility | Focused tests |
| --- | --- | --- | --- |
| HIR | `src/hir/` | semantic types, constants, casts, initializer flattening | `tests/hir.rs` |
| MIR | `src/mir/`, `src/mir/passes/` | CFG, IPO, scalar, memory, and loop transforms | `tests/mir.rs`, `tests/mir_passes.rs` |
| MIR analysis | `src/mir/analysis/`, `src/mir/pass_manager.rs` | CFG, dominance, loops, range, alias, affine/SCEV, loop access, dependence, MemorySSA | `tests/mir_analysis.rs` |
| Scalar SSA | `src/mir/ssa/` | promotion, phi handling, SCCP, scalar simplification, global CSE, DCE | `tests/ssa.rs` |
| LIR | `src/lir/`, `src/lir/passes/` | target-independent lowering cleanup, address/copy/load-use cleanup | `tests/lir.rs` |
| Machine/backend | `src/codegen/riscv/machine/` | RV64GC lowering, combines, liveness, RA, spills, scheduling, frame and emission | `tests/mir_riscv.rs` |

Start at the lowest layer that can express the needed invariant without losing generality. Move upward only when the optimization requires source-level type/shape information; move downward when IR improvements disappear during lowering or register allocation.

## Current optimization inventory

Verify this inventory in current source before extending it.

### MIR O1

`src/mir/passes/pipeline.rs` assembles six phases:

1. canonicalization prelude;
2. IPO cleanup;
3. scalar cleanup;
4. memory cleanup;
5. loop optimizer;
6. late cleanup.

Existing capabilities include CFG simplification, constant folding, scalar and boolean canonicalization, copy propagation, local CSE, pure-call CSE, small/self-recursive inlining, tail recursion, function DCE, load/store forwarding, DSE, store-address reuse, LICM, induction simplification, loop strength reduction, repeated-load materialization, redundant store-back elimination, if-chain lowering, and cleanup passes.

Before adding a new pass, search both public aliases and implementation modules:

```sh
rg -n "<concept>|<pass-name>|rejected_|candidates_" src/mir tests docs
```

### MIR analyses

`MirAnalysisManager` caches analysis results per function and invalidates dependencies recursively. Current analysis modules include:

- CFG and dominators;
- natural loops and loop nests;
- range facts;
- alias facts;
- affine expressions and scalar evolution;
- loop access summaries and dependence decisions;
- MemorySSA-lite.

Treat missing facts as rejection. MemorySSA-lite and SCEV are analysis substrates; their existence does not authorize statement/iteration reordering.

### Scalar SSA

The SSA pipeline is scalar-value SSA, not MemorySSA. It currently runs a bounded fixed point containing phi elimination, SCCP, instruction simplification, CFG cleanup, global dominated CSE, and DCE.

Do not place memory PRE, load motion, or alias-sensitive elimination here without adding the necessary memory model and verifying its lowering contract.

### LIR

LIR cleanup currently performs repeated index-base hoisting, block cleanup/copy propagation, load-use scheduling, and dead virtual-register assignment removal to a fixed point. It is a useful point for target-independent low-level canonicalization, but it must not duplicate target-specific RA or ABI reasoning.

### Machine/backend

Machine code owns explicit operands, physical-register constraints, call clobbers, liveness, GreedyRA, spills/reloads, scheduling, frame objects, branch layout, and RV64GC emission.

The existing `MachineSpillCostModel` is allocator-local. Do not expand it into a whole-compiler profitability model. Backend transforms must preserve register classes, fixed/implicit operands, calling convention, memory order, frame indices, and verifier expectations before and after RA.

## Analysis and invalidation boundary

For a MIR behavior change, inspect:

- the pass `info()` name and stable debug behavior;
- requested analyses and their dependencies;
- `PreservedAnalyses` returned after mutation;
- verifier compatibility after each child/top-level pass;
- rejection counters for unknown/unsupported facts;
- cleanup passes required to expose the result;
- `STARLIGHT_MIR_MAX_PASSES` ordering behavior.

If CFG edges, definitions, memory effects, loop shape, or symbols change, prove that every retained analysis is still valid. Prefer invalidation over a stale fact.

## Diagnostics

Build once before direct compiler commands:

```sh
cargo build
```

Useful additive diagnostics include:

```sh
target/debug/compiler CASE.sy --emit-mir -o /tmp/case.mir -O1 --verify-mir-each --print-pass-stats --time-passes
target/debug/compiler CASE.sy --emit-ssa -o /tmp/case.ssa -O1 --verify-ssa-each
target/debug/compiler CASE.sy --emit-lir -o /tmp/case.lir -O1 --verify-lir
target/debug/compiler CASE.sy -S -o /tmp/case.s -O1 --verify-each --print-pass-stats
```

Use `--dump-before <pass>` and `--dump-after <pass>` to isolate a transform. Use `STARLIGHT_MIR_MAX_PASSES=N` for MIR pipeline bisection without adding an alternate route. Diagnostics go to stderr and must not change `-o` output.

Backend-specific evidence can include `STARLIGHT_MACHINE_GREEDY_TRACE=1` and `STARLIGHT_MACHINE_STAGE_STATS=1`; confirm their current output and scope before relying on them.

## Test ownership

Prefer the narrowest test binary and exact name:

```sh
cargo test --test mir_analysis TEST_NAME -- --exact
cargo test --test mir_passes TEST_NAME -- --exact
cargo test --test ssa TEST_NAME -- --exact
cargo test --test lir TEST_NAME -- --exact
cargo test --test mir_riscv TEST_NAME -- --exact
```

Use `cargo test` only after the focused test and frozen samples pass. Docker functional and performance suites are integration gates described in `validation-ladder.md`.

## Evidence families

Example cases are diagnostic probes, never compiler predicates:

| Suspected shape | Useful probes |
| --- | --- |
| affine nested address work | `01_mm*`, `matmul*`, `many_mat_cal-*`, `conv2d-*`, `transpose*` |
| helper calls and constant exposure | `03_sort*`, `huffman-*` |
| recursion/call-frame pressure | `knapsack_naive-*` |
| scalar/boolean and RA pressure | `h_functional/29_long_line` |
| memory and arithmetic pressure | `crypto-*` |

Select at most one to three representatives per iteration and state the general IR feature they expose.

## Discovery checklist

Before proposing a patch, answer:

- Which public compilation entry reaches the code?
- Which pass or lowering step currently owns the missed opportunity?
- What does its nearest test already guarantee?
- Which counter/dump proves the candidate is seen or rejected?
- Which analysis fact is missing or too conservative?
- Which final assembly operations form the hot cost?
- Which downstream pass, RA effect, or code growth could erase the win?
- Why is strictifying an existing pass insufficient, if proposing a new pass?
