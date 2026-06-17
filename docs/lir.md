# LIR Design

LIR is the compiler's explicit backend IR. Its first job is to stop the RISC-V
emitter from growing into a second optimizer: MIR still owns language-level
semantics, while LIR owns machine-shaped values, frame objects, calls, branches,
and late cleanup.

## Pipeline Position

```text
HIR -> MIR -> required pre-SSA lowering or MIR O1 -> SSA -> optional SSA cleanup -> LIR -> optional LIR cleanup -> Machine IR -> GreedyRA -> RISC-V assembly
```

The default `compile_to_asm` path builds scalar SSA, lowers SSA to LIR, then
lowers LIR into the RV64GC Machine backend. The old MIR-to-RISC-V emitter, old
LIR string emitter, and direct MIR-to-LIR lowering have been removed, so MIR,
SSA, and LIR remain available as dumps and optimization boundaries rather than
alternate assembly backends.

## Data Model

`src/lir/lib.rs` exports the module. The concrete data lives in
`src/lir/tree.rs`.

- `LirProgram` contains cloned symbol/global metadata and lowered functions.
- `LirFunction` contains `vregs`, `frame_objects`, basic blocks, and entry.
- `VRegDecl` represents scalar locals/temps without memory identity.
- `FrameObject` represents arrays, aggregates, and address-taken locals.
- `LirPlace` removes MIR's generic local ambiguity by distinguishing
  `VReg`, `FrameObject`, `Global`, `Deref`, and `Index`.
- `LirOperand`, `LirRvalue`, `LirStatement`, and `LirTerminator` mirror MIR
  control/value structure while using LIR places.

LIR `VReg`s come from explicit SSA values and phi lowering, but LIR itself is
still the machine-shaped IR consumed by register allocation, not the
source-of-truth semantic IR.

## Lowering Rules

`src/lir/lower_ssa.rs` lowers `mir::ssa::MirSsaProgram` back to LIR:

- SSA memory objects become frame objects when they are still referenced;
- SSA values become vregs;
- phi nodes become edge copies, with critical edges split as needed;
- initial zero values are materialized at entry when SysY local initialization
  requires them;
- phi copies are treated as already coalesced only when the incoming SSA value
  is exactly the destination SSA value.

The last rule is deliberate: values that originated from the same MIR source
local may still represent different reaching definitions. Coalescing them by
source local can miscompile loops and call destinations.

## LIR Cleanup

Optimized builds now run a small LIR cleanup pass after SSA-to-LIR lowering,
before register allocation:

- block-local vreg copy propagation;
- conservative local load-use scheduling that moves independent loads earlier
  without crossing memory writes, calls, terminators, address dependencies, or
  an earlier assignment to the same destination vreg;
- removal of vreg assignments that become unused and whose rvalue has no memory
  read or other side effect.

Late target cleanup now happens in the Machine path plus final assembly cleanup:

- delete redundant `mv`/float moves;
- combine small immediates into `addiw`;
- strength-reduce simple constant multiplication;
- fold address `base + offset` into load/store offsets;
- remove jumps to the next block.

`src/codegen/riscv/machine/` is now the default backend. It models machine
blocks, virtual/physical registers, frame indexes, opcode operand constraints,
target register sets, verifier, dumps, SlotIndex numbering and machine live
intervals with holes. GreedyRA uses the allocation matrix, copy-affinity,
loop-depth priority and spill rewrite loop before frame finalization and
Machine emission.
