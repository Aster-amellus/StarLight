# Scalar SSA Design

Scalar SSA is the scalar optimization layer between MIR and LIR. It does not
replace MIR as the source-of-truth IR, but it is now the default codegen route.
The current implementation has three pieces:

- MIR CFG/dominator analysis plus an SSA-local promotion plan, used by SSA construction;
- an explicit scalar SSA dump path, built from MIR with phi placement and
  dominator-tree rename;
- SSA-to-LIR lowering, used by `build_lir(...)` and `compile_to_asm(...)`.

The old direct MIR-to-LIR candidate and selector have been removed. With `-O1`,
StarLight runs MIR O1, SSA cleanup, SSA-to-LIR, and LIR cleanup.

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
- natural loop discovery from backedges.

The promotion plan lives in `src/mir/ssa/promotion.rs`, because it is not a
general MIR analysis; it is the scalar-promotion boundary for SSA construction.

## Current Lowering Contract

`src/mir/ssa` uses the promotion plan as the scalar-promotion boundary:

- promotable scalar local -> `LirPlace::VReg`;
- array / aggregate / address-taken local -> SSA memory object, then
  `LirPlace::FrameObject` if it survives SSA cleanup.

This is not full SSA yet: LIR vregs are mutable storage candidates after
out-of-SSA, not single-assignment values with phi nodes. The benefit is still
real: scalar values enter LIR register allocation directly, while memory objects
stay explicit frame objects.

## Current SSA Construction

`src/mir/ssa/` defines `MirSsaProgram`, the SSA optimizer form inside the MIR
module:

```text
MirSsaValueId
MirSsaBlockId
MirSsaStatement
MirSsaPhi { dst, source, incomings }
MirSsaTerminator
MemoryObjectDecl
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
locals. This matches the goat `Mem2Reg` zero-value convention and keeps
functional tests deterministic.

Optimized SSA dumps are available with `--emit-ssa -O1`. This path first runs
the normal MIR O1 pipeline, then builds SSA and applies scalar SSA cleanup.

## First Optimization Passes

The implemented SSA cleanup pass performs:

- trivial phi elimination;
- SSA copy propagation;
- SCCP over SSA values and executable blocks for integer/floating
  constants;
- constant `SwitchBool` folding plus unreachable block removal;
- SSA DCE for pure SSA assignments and dead phi trees;
- block-local and dominator-scoped GVN for pure unary/binary/cast expressions;
- conservative load GVN only for readonly SSA functions.

The SCCP pass uses the usual three-point value lattice:

```text
Unknown < Const(c) < Overdefined
```

It only propagates constants through SSA scalar values and only follows branch
successors when the branch operand is known constant or overdefined. This lets
it ignore an unexecuted loop backedge when solving phi nodes. It does not track
memory values, pointer equality, ranges, loop unswitching, or MemorySSA.

The SSA DCE pass is a mark-and-sweep over SSA values. It starts from
side-effect roots: `return`, `switch` discriminants, call arguments, stores,
place assignments, zero-inits, and loads. It then walks defining phi/assign
edges backwards and deletes only unmarked pure assignments and dead phi nodes.
It deliberately keeps loads and all memory-writing statements unless a separate
memory analysis proves they are dead.

## SSA To LIR

`src/lir/lower_ssa.rs` lowers optimized SSA back to LIR:

- promotable SSA values become LIR vregs;
- arrays, globals, address-taken locals and memory effects remain as places;
- phi nodes become edge copies, with edge splitting when needed;
- SysY initial-zero values are materialized at function entry;
- phi copy coalescing is only allowed for identical SSA value IDs.

Do not coalesce by MIR source local alone. A source local can have multiple SSA
definitions in different control-flow regions, and treating them as identical
can reuse the wrong call result or loop-carried value.

There is no direct-LIR selector. Phi copy pressure must be controlled in SSA
cleanup, SSA-to-LIR lowering, LIR cleanup, or Machine coalescing rather than by
falling back to the deleted MIR-to-LIR route.

Do not add full MemorySSA, LICM, SCEV, or graph-coloring register allocation to
the SSA dump path itself; those belong in the MIR/LIR production pipeline.
