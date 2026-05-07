# SSA-lite Design

SSA-lite is the scalar optimization layer between MIR and LIR. It does not
replace MIR as the source-of-truth IR yet. Its first implemented milestone
provides reusable CFG analysis and a scalar-promotion plan used by LIR lowering;
later milestones can add explicit phi construction, GVN, and loop optimizations
without introducing MemorySSA or broad alias analysis.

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

## Future Phi Construction

For each promotable local:

1. collect all blocks with direct definitions;
2. insert phi nodes at dominance frontiers;
3. walk the dominator tree with a per-local value stack;
4. rewrite reads to the current SSA value;
5. rewrite writes to new SSA values;
6. fill phi incoming values for each successor edge.

Uninitialized paths should use SysY's existing zero-initialization convention for
locals. This matches the current goat `Mem2Reg` fallback behavior and keeps
functional tests deterministic.

## Representation

First version can be a separate `SsaProgram` instead of mutating MIR in place:

```text
SsaValueId
SsaBlockId
SsaInst { dst: Option<SsaValueId>, kind }
SsaPhi { dst, incomings: Vec<(SsaBlockId, SsaValueId)> }
SsaTerminator
```

The explicit out-of-SSA lowering will insert parallel copies on predecessor
edges and then feed LIR. If an edge is critical, split it before inserting
copies.

## First Optimization Passes

Implement only these after SSA construction is tested:

- trivial phi elimination;
- SSA copy propagation;
- sparse constant propagation for integer/floating constants;
- dominator-based local GVN for pure unary/binary/cast expressions.

Do not implement MemorySSA, full alias analysis, LICM, SCEV, or graph-coloring
register allocation in the first SSA milestone.
