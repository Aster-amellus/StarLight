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

The explicit out-of-SSA lowering is not implemented yet. It will insert parallel
copies on predecessor edges and then feed LIR. If an edge is critical, split it
before inserting copies.

## First Optimization Passes

Implement only these after SSA construction is tested:

- trivial phi elimination;
- SSA copy propagation;
- sparse constant propagation for integer/floating constants;
- dominator-based local GVN for pure unary/binary/cast expressions.

Do not implement MemorySSA, full alias analysis, LICM, SCEV, or graph-coloring
register allocation in the first SSA milestone.
