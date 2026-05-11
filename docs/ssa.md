# SSA-lite Design

SSA-lite is the scalar optimization layer being built between MIR and LIR. It
does not replace MIR as the source-of-truth IR yet. The current implementation
has two pieces:

- MIR analysis plus `SsaLitePlan`, used by LIR lowering for scalar promotion;
- an explicit scalar SSA dump path, built from MIR with phi placement and
  dominator-tree rename.

The default `-S` backend still lowers MIR to LIR directly. SSA exists now as a
reviewable architecture boundary for the next optimization passes, not as a
production codegen input.

## Scope

Promote only scalar locals that satisfy all of these rules:

- not an array or aggregate (`object == None`);
- type is `i32`, `f32`, or pointer;
- the local is never address-taken;

Everything else remains memory in MIR/LIR. Arrays, globals and address-taken
locals are intentionally out of scope for v1. Pointer parameters may still be
promoted as pointer values; the memory they point to is not promoted.

## Required Analysis

The implemented MIR analysis module is `src/mir/analysis/lib.rs`. It provides:

- predecessor/successor lists;
- dominators and immediate dominators;
- dominance frontier;
- natural loop discovery from backedges;
- `SsaLitePlan`, which identifies promotable scalar locals.

These analyses should live under MIR, not RISC-V codegen, because they are useful
for `SimplifyCfg`, future GVN, LICM-lite, and SSA construction.

## Current Lowering Contract

`src/lir/lower.rs` uses `SsaLitePlan` as the mem2reg-lite boundary:

- promotable scalar local -> `LirPlace::VReg`;
- array / aggregate / address-taken local -> `LirPlace::FrameObject`.

This is not full SSA yet: LIR vregs are mutable storage candidates after
out-of-SSA, not single-assignment values with phi nodes. The benefit is still
real: scalar values enter LIR register allocation directly, while memory objects
stay explicit frame objects.

## Current SSA Construction

`src/ssa/` defines a separate `SsaProgram` instead of mutating MIR in place:

```text
SsaValueId
SsaBlockId
SsaStatement
SsaPhi { dst, source, incomings }
SsaTerminator
```

It is available through:

```sh
compiler testcase.sy --emit-ssa -o testcase.ssa
```

For each promotable local, the builder:

1. collects all blocks with direct definitions;
2. inserts phi nodes at dominance frontiers;
3. walks the dominator tree with a per-local value stack;
4. rewrites reads to the current SSA value;
5. rewrites writes to new SSA values;
6. fills phi incoming values for each successor edge.

Uninitialized paths should use SysY's existing zero-initialization convention for
locals. This matches the current goat `Mem2Reg` fallback behavior and keeps
functional tests deterministic.

Optimized SSA dumps are available with `--emit-ssa -O1`. This path first runs
the normal MIR O1 pipeline, then builds SSA and applies scalar SSA cleanup. It is
still an architecture/inspection path, not the production `-S` lowering input.

## First Optimization Passes

The implemented SSA cleanup pass performs:

- trivial phi elimination;
- SSA copy propagation;
- sparse constant propagation for integer/floating constants;
- block-local GVN for pure unary/binary/cast expressions.

The explicit out-of-SSA lowering is still the next production-codegen step. It
should insert parallel copies on predecessor edges and split critical edges
before feeding LIR.

Do not add full MemorySSA, LICM, SCEV, or graph-coloring register allocation to
the SSA dump path itself; those belong in the MIR/LIR production pipeline.
