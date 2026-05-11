# LIR Design

LIR is the compiler's explicit backend IR. Its first job is to stop the RISC-V
emitter from growing into a second optimizer: MIR still owns language-level
semantics, while LIR owns machine-shaped values, frame objects, calls, branches,
and late cleanup.

## Pipeline Position

```text
HIR -> MIR -> MIR O1 passes -> LIR -> LIR cleanup/regalloc -> RISC-V assembly
```

The default `compile_to_asm` path now emits assembly from LIR. The old MIR
emitter is still kept behind `--emit-mir-asm` for debugging and differential
inspection, but it is no longer the production `-S` path.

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

## LIR Cleanup

Optimized builds now run a small LIR cleanup pass after MIR-to-LIR lowering and
before register allocation:

- block-local vreg copy propagation;
- removal of vreg assignments that become unused and whose rvalue has no memory
  read or other side effect.

The remaining backend peepholes still live at assembly cleanup time:

- delete redundant `mv`/float moves;
- combine small immediates into `addiw`;
- strength-reduce simple constant multiplication;
- emit MIR-internal integer `bitand`, `shl`, and arithmetic `shr` without going
  back through memory temporaries;
- fold address `base + offset` into load/store offsets;
- remove jumps to the next block.

LIR liveness and linear scan already operate over LIR vregs. The remaining
backend work is to split explicit spill rewrite, frame layout finalization, and
more late peepholes into independent LIR passes instead of keeping them inside
the assembly emitter.
