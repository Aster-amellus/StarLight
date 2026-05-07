# LIR Design

LIR is the compiler's explicit backend IR. Its first job is to stop the RISC-V
emitter from growing into a second optimizer: MIR still owns language-level
semantics, while LIR owns machine-shaped values, frame objects, calls, branches,
and late cleanup.

## Pipeline Position

```text
HIR -> MIR -> MIR O1 passes -> LIR -> LIR cleanup/regalloc -> RISC-V assembly
```

The current implementation is a transition step: `compile_to_asm` builds LIR
before assembly emission, but the final RISC-V emitter still reads MIR for the
remaining ABI and stack-frame details. The next backend refactor should move
instruction selection, liveness, register allocation, and assembly emission onto
LIR directly.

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

This is intentionally not SSA yet. A `VReg` is a machine-value storage candidate,
not a single-assignment value.

## Lowering Rules

`src/lir/lower.rs` performs frame object discovery and local binding:

- local with `object.is_some()` -> `FrameObject`;
- address-taken local -> `FrameObject`;
- all other scalar locals/temps -> `VReg`;
- global objects remain `Global`;
- pointer dereference becomes `Deref(copy place)`;
- array indexing becomes `Index { base, index, stride, element }`.

Address-taken analysis is conservative and only promotes locals when every use is
still value-like. This matches the current RISC-V register allocator's safety
boundary.

## Near-Term LIR Passes

The first LIR cleanup passes should move existing backend peepholes out of
`emit.rs`:

- delete redundant `mv`/float moves;
- combine small immediates into `addiw`;
- strength-reduce simple constant multiplication;
- fold address `base + offset` into load/store offsets;
- remove jumps to the next block.

After that, liveness and linear scan should operate over LIR vregs instead of
MIR locals, with explicit spill rewrite and frame layout finalization.
