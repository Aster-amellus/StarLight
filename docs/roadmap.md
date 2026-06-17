# StarLight Roadmap

This file is the current planning entry point. It records future work that is
consistent with the implementation in `src/`; current architecture facts belong
in `docs/compiler-architecture.md`, and optimization invariants belong in
`docs/optimization-principles.md`.

## Current Baseline

The default assembly path is:

```text
source
  -> frontend AST
  -> typed HIR
  -> CFG MIR
  -> required pre-SSA lowering, or MIR O1 passes with -O1
  -> scalar SSA
  -> optional SSA cleanup with -O1
  -> SSA-to-LIR lowering
  -> optional LIR cleanup with -O1
  -> RV64GC Machine IR
  -> GreedyRA
  -> frame finalization
  -> RV64GC assembly
```

The deleted paths stay deleted:

- AST-to-assembly backend;
- MIR-to-RISC-V debug emitter;
- direct MIR-to-LIR fallback and selector;
- old LIR string emitter.

The current CLI and library dumps are:

```sh
compiler input.sy -S -o output.s
compiler input.sy -S -o output.s -O1
compiler input.sy --emit-hir -o output.hir
compiler input.sy --emit-mir -o output.mir
compiler input.sy --emit-ssa -o output.ssa
compiler input.sy --emit-lir -o output.lir
```

## Non-Goals

- Do not add benchmark-name or source-name based optimizations.
- Do not assume no-alias from variable names or array names.
- Do not reintroduce a fallback backend as a correctness or performance escape
  hatch.
- Do not mix RVV/vector lowering into the scalar mainline. Treat vector work as
  a separate branch unless contest rules and validation explicitly allow it.
- Do not add third-party crates without an explicit project decision.

## Priority Work

1. **Reproducible performance evidence**

   Keep using `scripts/docker-test.sh bench`,
   `scripts/docker-hotspot-suite.sh`, `scripts/bench-hotspots.sh`, and
   `scripts/perf-dashboard.py` for performance changes. Reports should include
   pass/fail status, score changes, timing spread when relevant, and concrete
   assembly evidence for at least one representative changed case.

2. **SCEV and induction variables**

   Extend `src/mir/analysis/scev.rs` and loop address strength reduction toward
   multi-dimensional affine address forms, outer induction values used as inner
   loop invariants, delayed copy-chain updates, and cost-gated pointer
   recurrences. Keep overflow, preheader, latch, call, and reentry checks
   explicit.

3. **Memory and redundancy analysis**

   Strengthen `AliasFacts` and `MemorySsaLite` only where consumers can preserve
   failure evidence and prove dominance, reaching memory state, and side-effect
   boundaries. Candidate consumers are load/store forwarding, DSE, LICM,
   repeated-load materialization, and a future dominator-based GVN/PRE pass.

4. **Loop-nest transforms**

   Add loop transforms only after legality and cost gates are available.
   Peeling, versioning, interchange, unroll-and-jam, and fixed-window loop
   splitting must preserve zero-trip semantics, alias safety, register pressure,
   and code-size budgets.

5. **Specialization and SROA**

   Limit specialization to general, proved cases: non-escaping small local
   arrays, constant or range-proved indices, pure/readonly function summaries,
   and explicit code-size budgets. Do not encode individual benchmark idioms.

6. **Backend pressure reduction**

   Continue improving Machine scheduling, copy affinity, rematerialization,
   live-range splitting, spill cleanup, and post-RA cleanup. Legality remains in
   Machine verifier, allocation matrix, ABI constraints, and frame finalization.

## Validation

Use the smallest gate that proves the claim:

```sh
cargo fmt --check
cargo test
```

For backend or optimization changes, also compile a small representative set:

```sh
compiler Test_Cases/RISCV-1/crypto-1.sy -S -o /tmp/crypto-1.s -O1
compiler Test_Cases/RISCV-1/if-combine3.sy -S -o /tmp/if-combine3.s -O1
```

Docker remains the authoritative local correctness path when available:

```sh
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/functional temp_result/docker-functional-impl
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/h_functional temp_result/docker-hfunctional-impl
```

Performance reports should state whether QEMU timing is only an iteration
signal. BOOM v3 on FPGA remains the contest target.
