# LIR Design

LIR is the compiler's explicit backend IR. Its first job is to stop the RISC-V
emitter from growing into a second optimizer: MIR still owns language-level
semantics, while LIR owns machine-shaped values, frame objects, calls, branches,
and late cleanup.

## Pipeline Position

```text
HIR -> MIR -> optional MIR O1 passes -> LIR candidates -> LIR cleanup/regalloc -> RISC-V assembly
```

The default `compile_to_asm` path emits assembly from LIR. The old MIR-to-RISC-V emitter has been removed, so MIR remains available as an IR dump rather than an assembly backend.

Without `-O1`, `build_lir` lowers MIR directly through `src/lir/lower.rs`.
With `-O1`, it builds two candidates:

- direct MIR-to-LIR after MIR O1 passes;
- SSA-to-LIR after the same MIR O1 passes plus scalar SSA cleanup.

Both candidates run LIR cleanup. The final `LirProgram` is selected per
function by `estimate_ssa_lir_profitability(...).should_lower_via_ssa_with_lir_cost(...)`,
so direct LIR remains the fallback when phi copies or LIR cost make SSA-LIR
unprofitable.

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

Direct MIR-to-LIR `VReg`s are mutable machine-value storage candidates. SSA-LIR
`VReg`s come from explicit SSA values and phi lowering, but LIR itself is still
the machine-shaped IR consumed by register allocation, not the source-of-truth
semantic IR.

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

`src/lir/lower_ssa.rs` lowers `SsaProgram` back to LIR:

- non-promotable MIR locals still become frame objects;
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

Optimized builds now run a small LIR cleanup pass after MIR-to-LIR lowering and
after SSA-to-LIR lowering, before register allocation:

- block-local vreg copy propagation;
- conservative local load-use scheduling that moves independent loads earlier
  without crossing memory writes, calls, terminators, address dependencies, or
  an earlier assignment to the same destination vreg;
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

LIR liveness and linear scan already operate over LIR vregs. A new RV64GC
Machine IR skeleton now exists under `src/codegen/riscv/machine/`; it models
machine blocks, virtual/physical registers, frame indexes, opcode operand
constraints, target register sets, verifier, dumps, SlotIndex numbering and
machine live intervals with holes. The same namespace also has the first
allocation matrix and GreedyRA skeleton with eviction/cascade and split-plan
bookkeeping for assignment experiments. A Machine spill rewrite pass can create
frame slots and insert `pseudo.spill.load/store` around spilled vregs. It is not
yet the default emitter input, but the GreedyRA driver now runs the
allocate/rewrite/reallocate loop internally and has an `allocate_in_place` path
for a later Machine emitter.

The remaining backend work is to lower LIR into this Machine IR, build
Machine lowering, then split frame layout finalization, RVC compression and late
peepholes out of the assembly emitter.
