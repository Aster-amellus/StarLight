# SSA-lite Design

SSA-lite is the planned scalar optimization layer between MIR and LIR. It should
not replace MIR as the source-of-truth IR yet. Its first version exists to make
goat-style `Mem2Reg`, `GVN`, and simple loop optimizations possible without
introducing MemorySSA or broad alias analysis.

## Scope

Promote only scalar locals that satisfy all of these rules:

- not an array or aggregate (`object == None`);
- type is `i32`, `f32`, or pointer;
- the local is never address-taken;
- all definitions are direct `Assign { place: Local(local), ... }`;
- the local is not mutated through `Store`, `Deref`, or unknown pointer alias.

Everything else remains memory in MIR/LIR. Arrays, globals, pointer parameters,
and address-taken locals are intentionally out of scope for v1.

## Required Analysis

SSA-lite needs reusable CFG analysis:

- predecessor/successor lists;
- reverse postorder;
- dominators and immediate dominators;
- dominance frontier;
- critical-edge splitting for out-of-SSA copies.

These analyses should live under MIR, not RISC-V codegen, because they are useful
for `SimplifyCfg`, future GVN, LICM-lite, and SSA construction.

## Construction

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
