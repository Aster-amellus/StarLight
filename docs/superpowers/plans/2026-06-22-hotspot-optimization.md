# Hotspot Optimization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` to implement this plan task-by-task.

## Goal

Raise StarLight `-O1` performance on the current GCC-O3 hotspot families by reducing dynamic call, branch, memory, dependency, and register-pressure costs through general compiler optimizations.

This plan must not introduce benchmark-name special cases, source-name alias assumptions, new crates, workspace splits, or CLI changes.

## Current Evidence

Baseline artifacts used for this plan:

- `temp_result/docker-bench-vs-gcc/perf/gcc-O2/summary.tsv`
- `temp_result/docker-bench-vs-gcc/perf/gcc-O3/summary.tsv`
- `temp_result/docker-bench-vs-gcc/hfunc/gcc-O2/summary.tsv`
- `temp_result/docker-bench-vs-gcc/hfunc/gcc-O3/summary.tsv`

Current performance shape:

- Performance geomean: `101.36` vs GCC-O2, `93.63` vs GCC-O3.
- Worst GCC-O3 families: `03_sort` `75.47`, `huffman` `78.29`, `knapsack` `81.45`, `many_mat_cal` `85.35`, `crypto` `90.15`, `01_mm` `91.73`, `transpose` `94.20`.
- `h_functional/29_long_line` is an extreme backend/value-simplification case: score about `54`, with StarLight emitting about `1894` static instructions, `210` frame references, and `199` branches.
- StarLight already emits fewer total static instructions than GCC-O3 over the sampled performance set, but is slower. The next stage should optimize hot-path shape, dependencies, branches, calls, memory traffic, and register pressure instead of pursuing only instruction-count reduction.

Representative source patterns:

- `Test_Cases/performance/03_sort1.sy`: radix sort calls `getNumPos(num, bitround)` in nested loops, where helper arithmetic uses `/ base` and `% base` with `base = 16`.
- `Test_Cases/performance/huffman-01.sy`: helper bit operations are implemented with loops and branch ladders, causing call, branch, and literal-load pressure.
- `Test_Cases/performance/knapsack_naive-1.sy`: recursion and small helper calls stress call overhead, frame traffic, and register allocation.
- `Test_Cases/h_functional/29_long_line.sy`: generated bit/boolean arithmetic stresses scalar canonicalization, SSA cleanup, and register allocation.

## Reference Points

Use these as guidance, not as a mandate to clone LLVM complexity:

- LLVM groups passes to improve locality and optimization quality, and uses explicit analysis preservation and invalidation in the new pass manager: <https://llvm.org/docs/NewPassManager.html>.
- LLVM's documented scalar pipeline includes simplify-CFG, reassociation, SROA, SCCP, LICM, GVN, DCE, and loop transforms with cleanup passes around them: <https://llvm.org/docs/Passes.html>.
- Local LLVM pipeline references:
  - `/home/aster/llvm-project/llvm/lib/Passes/PassBuilderPipelines.cpp`
  - `/home/aster/llvm-project/llvm/lib/CodeGen/TargetPassConfig.cpp`
  - `/home/aster/llvm-project/llvm/lib/CodeGen/RegAllocGreedy.cpp`
  - `/home/aster/llvm-project/llvm/lib/CodeGen/MachineScheduler.cpp`
- BOOM v3 is out-of-order but still sensitive to branch shape, LSU pressure, unpipelined division, and dependency chains. BOOM docs identify one LSU in the example issue port mix and unpipelined divider behavior: <https://docs.boom-core.org/en/latest/sections/execution-stages.html>.

## Stage 0: Measurement Harness

**Purpose:** Make every aggressive optimization accountable before and after it lands.

- [ ] Add or document a reproducible hotspot baseline command that records:
  - runtime score by case and family,
  - static assembly mix,
  - calls, branches, loads, stores, moves, frame references, multiply/divide/remainder,
  - changed pass-level debug counters where available.
- [ ] Keep representative snapshots for:
  - `03_sort1`, `03_sort2`, `03_sort3`,
  - `huffman-01`, `huffman-02`, `huffman-03`,
  - `knapsack_naive-1`, `knapsack_naive-2`, `knapsack_naive-3`,
  - `crypto-1`, `crypto-2`, `crypto-3`,
  - `many_mat_cal-1`, `many_mat_cal-2`, `many_mat_cal-3`,
  - `01_mm1`, `01_mm2`, `01_mm3`,
  - `transpose-1`, `transpose-2`, `transpose-3`,
  - `h_functional/29_long_line`.
- [ ] Add a short `docs/` note or script help text that explains the hotspot suite and how to compare before/after summaries.

Validation:

```sh
cargo fmt --check
cargo test
scripts/perf-dashboard.py temp_result/docker-bench-vs-gcc/perf/gcc-O3/summary.tsv
scripts/bench-hotspots.sh --limit 30 temp_result/docker-bench-vs-gcc/perf/gcc-O3/summary.tsv
```

Stop condition:

- A single command sequence can regenerate the hotspot table.
- The plan has stable baseline numbers to compare each later stage against.

## Stage 1: Scalar, Boolean, and Bit Canonicalization

**Purpose:** Collapse generated arithmetic and boolean idioms before they inflate SSA, LIR, and register allocation.

Likely files:

- `src/mir/passes/scalar_canonicalization.rs`
- `src/mir/passes/bool_canonical.rs`
- `src/mir/passes/bool_branch.rs`
- `src/mir/ssa/passes.rs`
- `src/lir/passes/cleanup.rs`

Tasks:

- [ ] Audit existing simplification coverage for integer identity, boolean `0/1`, compare-to-zero, and branch-condition patterns.
- [ ] Add regression tests for current representative idioms before implementation.
- [ ] Add conservative rewrites for:
  - repeated `x == 0` / `x != 0` normalization,
  - boolean arithmetic where operands are proven `0/1`,
  - redundant sign/zero extension through known boolean values,
  - associative reassociation that exposes constants and common operands,
  - power-of-two modulo and division only where SysY signed semantics are preserved.
- [ ] Fold i32 rvalues to constants when `RangeFacts` prove an exact value at the use site.
- [ ] Run SCCP, CFG cleanup, DCE, and copy propagation after these rewrites where the current pipeline does not already expose the cleanup.
- [ ] Reject any rewrite that depends on source variable names or benchmark-specific helper names.

Correctness invariants:

- A boolean rewrite may only use operands proven to be exactly `0` or `1`.
- Signed division and remainder rewrites must preserve C/SysY truncation behavior for negative values, or require a non-negative proof from range analysis.
- Reassociation must not change observable overflow behavior if the IR semantics treat overflow as observable. If overflow is not modeled as undefined, keep rewrites to identities and proven-safe forms.
- Exact range folding may only replace an i32 rvalue when the current `RangeState` is a singleton range.

Validation:

```sh
cargo fmt --check
cargo test
compiler Test_Cases/h_functional/29_long_line.sy -S -o /tmp/29_long_line.s -O1
compiler Test_Cases/performance/huffman-01.sy -S -o /tmp/huffman-01.s -O1
```

Stop condition:

- `29_long_line` and `huffman-*` show reduced static branch/call/value-noise counters without correctness regressions.

## Stage 2: Inlining and Constant-Argument Specialization

**Purpose:** Remove hot helper-call overhead and expose constants in small functions without uncontrolled code growth.

Likely files:

- `src/mir/passes/ipo/inlining.rs`
- `src/mir/passes/ipo/constant_return_inlining.rs`
- `src/mir/passes/pure_call_cse.rs`
- `src/mir/passes/pipeline.rs`

Tasks:

- [ ] Measure current inliner decisions and missed opportunities for `03_sort`, `huffman`, and `knapsack`.
- [ ] Improve inline profitability using loop depth, call frequency proxy, callee size, recursion, and expected constant exposure.
- [ ] Add limited constant-argument specialization for small internal functions when:
  - the callee has a small body,
  - at least one argument is constant at the call site,
  - specialization exposes branches, division by constants, or array-index constants,
  - total clones per function and total cloned IR size stay under fixed budgets.
- [ ] Substitute constant call arguments during `InlineSmall` cloning for scalar parameters that are never reassigned and never used in address-sensitive places.
- [ ] Run scalar canonicalization, SCCP, simplify-CFG, DCE, and pure-call CSE immediately after specialization.
- [ ] Keep recursive cloning disabled except for an explicitly bounded existing recursion transform.

Correctness invariants:

- Specialization may only clone internal functions with no address-taken function value semantics.
- Parameter substitution must preserve call-by-value behavior.
- Inline-time constant substitution may only replace value uses of readonly scalar parameters; destination places, address-sensitive places, and reassigned parameters are barriers.
- Clone budgets must cap pathological branch ladders and recursive helpers.

Validation:

```sh
cargo fmt --check
cargo test
compiler Test_Cases/performance/03_sort1.sy -S -o /tmp/03_sort1.s -O1
compiler Test_Cases/performance/huffman-01.sy -S -o /tmp/huffman-01.s -O1
scripts/bench-hotspots.sh --limit 20 temp_result/docker-bench-vs-gcc/perf/gcc-O3/summary.tsv
```

Stop condition:

- `03_sort` and `huffman` reduce hot helper calls and branch ladders with no broad code-size explosion.

## Stage 3: SCEV and Address Strength Reduction

**Purpose:** Turn repeated hot-loop address arithmetic into affine induction updates and expose loop-invariant work.

Likely files:

- `src/mir/analysis/scev.rs`
- `src/mir/passes/loop_group.rs`
- `src/mir/passes/loop_address_strength_reduce.rs`
- `src/mir/passes/loop_scalar_strength_reduce.rs`
- `src/mir/passes/licm_lite.rs`
- `src/lir/passes/address_hoist.rs`

Tasks:

- [ ] Extend SCEV recognition beyond direct `i = i + c` patterns to simple affine temps already visible in loop bodies.
- [ ] Represent multi-dimensional array address forms as `base + invariant + iv * stride` when every component is proven loop-stable or an induction.
- [ ] Strength-reduce inner-loop address recomputation in matrix-like kernels.
- [ ] Hoist invariant global and local address components once per loop, not once per use.
- [ ] Preserve or update loop, dominator, alias, range, SCEV, and MemorySSA analyses precisely after each loop transform.

Correctness invariants:

- Do not transform loops unless loop header, latch, preheader, and exits are understood.
- Preserve zero-trip and one-trip behavior.
- Do not move loads across possible stores unless alias and MemorySSA facts prove safety.
- Avoid widening live ranges so far that register spills erase the win; use static frame-reference and spill counters as a guard.

Validation:

```sh
cargo fmt --check
cargo test
compiler Test_Cases/performance/many_mat_cal-1.sy -S -o /tmp/many_mat_cal-1.s -O1
compiler Test_Cases/performance/01_mm1.sy -S -o /tmp/01_mm1.s -O1
compiler Test_Cases/performance/transpose-1.sy -S -o /tmp/transpose-1.s -O1
```

Stop condition:

- Matrix-like cases reduce multiply/add/address instructions and frame references in hot loops without increasing spills enough to lose runtime.

## Stage 4: MemorySSA-Backed Redundancy Elimination

**Purpose:** Use existing alias and MemorySSA-lite facts for more global load/store cleanup while staying conservative.

Likely files:

- `src/mir/analysis/memory_ssa.rs`
- `src/mir/analysis/alias.rs`
- `src/mir/passes/load_store_forward.rs`
- `src/mir/passes/dead_store_elim.rs`
- `src/mir/passes/pipeline.rs`

Tasks:

- [ ] Audit where MemorySSA-lite is built but not consumed.
- [ ] Add dominator-scoped load CSE or load PRE only when the same memory key reaches both loads with no intervening may-alias def.
- [ ] Extend dead-store elimination for local arrays and exact global keys where MemorySSA proves the store is overwritten before any read.
- [ ] Add pass counters for eliminated loads, forwarded loads, removed stores, and skipped unknown-memory cases.
- [ ] Keep unknown calls, pointer-like locals, and uncertain array accesses as barriers.

Correctness invariants:

- `Unknown`, `DerefLocal`, and may-alias array keys are barriers.
- Calls with unknown effects define all memory.
- Volatile or externally visible semantics, if added later, must disable these transforms.

Validation:

```sh
cargo fmt --check
cargo test
compiler Test_Cases/performance/crypto-1.sy -S -o /tmp/crypto-1.s -O1
compiler Test_Cases/performance/many_mat_cal-1.sy -S -o /tmp/many_mat_cal-1.s -O1
```

Stop condition:

- Load/store counts improve on array-heavy and helper-heavy hotspots with no alias-related regressions.

## Stage 5: Correlated Branch and Range Cleanup

**Purpose:** Remove predictable control-flow overhead after inlining and scalar cleanup expose conditions.

Likely files:

- `src/mir/analysis/range.rs`
- `src/mir/passes/bool_branch.rs`
- `src/mir/passes/simplify_cfg.rs`
- `src/mir/passes/switch_simplify.rs`
- `src/mir/passes/pipeline.rs`

Tasks:

- [ ] Strengthen range facts for loop bounds, equality branches, and known small integers.
- [x] Add correlated branch propagation for dominated blocks where a predecessor condition proves a later comparison or branch discriminator.
- [ ] Add conservative jump threading for single-predecessor or low-fanout cases.
- [ ] Consider a strict-budget loop unswitch only after LICM has hoisted invariant conditions and only for small loop bodies.
- [ ] Follow every branch transform with simplify-CFG, phi cleanup, SCCP or constant folding, and DCE.

Correctness invariants:

- Threading may only duplicate blocks under a small instruction and predecessor budget.
- Range facts must be invalidated after transforms that change definitions, guards, or loop structure.
- Branch folding from range facts must invalidate CFG analyses.
- Loop unswitch must preserve side effects and must not duplicate large call-heavy bodies.

Validation:

```sh
cargo fmt --check
cargo test
compiler Test_Cases/RISCV-1/if-combine3.sy -S -o /tmp/if-combine3.s -O1
compiler Test_Cases/performance/huffman-01.sy -S -o /tmp/huffman-01.s -O1
```

Stop condition:

- Branch count and block count decrease in `if-combine*`, `huffman-*`, and post-specialization `03_sort*`.

## Stage 6: Backend Pressure and Scheduling

**Purpose:** Convert cleaner IR into BOOM-friendly machine code by reducing spills, copies, and avoidable dependency stalls.

Likely files:

- `src/codegen/riscv/machine/lower.rs`
- `src/codegen/riscv/machine/combine.rs`
- `src/codegen/riscv/machine/schedule.rs`
- `src/codegen/riscv/machine/regalloc.rs`
- `src/codegen/riscv/machine/spill.rs`

Tasks:

- [ ] Measure register-allocation trace data on `29_long_line`, `huffman`, `knapsack`, and matrix cases.
- [ ] Improve rematerialization for constants, addresses, and cheap derived values instead of spilling them.
- [ ] Strengthen copy coalescing and post-RA copy cleanup.
- [ ] Add a small pre-RA machine CSE/peephole pass for repeated constants, address materialization, and compare producers.
- [ ] Expand scheduling beyond load hoisting to separate independent ALU work from load-use chains while respecting calls, stores, branches, and implicit register effects.
- [ ] Add post-RA dead machine instruction cleanup after spill rewrite and branch fusion.
- [x] Shrink final asm long conditional-branch trampolines back to direct conditional branches when final label layout is within the safe branch range.

Correctness invariants:

- Machine passes must respect physical register clobbers, call ABI, memory side effects, and implicit operands.
- Scheduling must not cross calls, stores, branches, labels, or unknown side-effect instructions.
- Rematerialization must be cheaper than reload and must not duplicate side effects.

Validation:

```sh
cargo fmt --check
cargo test
STARLIGHT_MACHINE_GREEDY_TRACE=1 compiler Test_Cases/h_functional/29_long_line.sy -S -o /tmp/29_long_line.s -O1
compiler Test_Cases/performance/knapsack_naive-1.sy -S -o /tmp/knapsack_naive-1.s -O1
```

Stop condition:

- Frame references, moves, reloads, spill stores, and call-adjacent saves decrease on backend-heavy cases.
- Performance-folder static asm counts show fewer instructions or branches, with no offsetting increase in calls, loads, stores, frame references, or mul/div/rem.

## 2026-06-22 Implementation Review

- Reverted the trial RangeFacts exact-rvalue folding and InlineSmall constant-argument substitution because performance-folder assembly did not justify them: before backend cleanup they changed only `huffman-*`, adding `+6` static instructions and `+3` branches overall.
- Kept the outdated-doc cleanup and landed an asm-level backend shrink instead. Isolated against clean `HEAD`, the shrink removes `39` static instructions and `6` branches across `Test_Cases/performance/*.sy`, with no increases in calls, loads, stores, frame references, moves, or mul/div/rem.
- Current IR bottleneck evidence remains: `huffman-01` has many small helper inlines and branch ladders, but MIR-level scalar/range rewrites alone do not reduce final calls, loads, stores, or divide/remainder instructions. The next non-trivial IR work should target the report's SCEV2/LoopAccess/MemorySSA-backed row-base and memory cleanup path, not unmeasured local scalar folding.
- Performance-only MIR rejection evidence:
  - `huffman-01`: `IfToSwitch` converts 30 cases in 4 chains and `InlineSmall` inlines 24 calls, yet loop passes still see 28 loops with 12 call barriers for invariant-load/scalar-strength work and 8 non-innermost ASR rejects. This explains the remaining high branch count better than local scalar folding does.
  - `03_sort1`: ASR applies only 2 candidates out of 28 loops, with 16 no-candidate rejects and 8 non-innermost rejects; scalar strength has 22 no-candidate and 4 no-induction rejects. The hot radix/helper shape needs SCEV-derived address/value recurrences.
  - `conv2d-1`: LICM hoists 31 statements and global hoist finds 6 globals, but ASR still rejects 14 non-innermost loops and 3 no-induction loops. This points at LoopNest/LoopAccess gaps before tiling or boundary splitting.
  - `many_mat_cal-1`: ASR applies 9 candidates, but 16 loops remain rejected as non-innermost and repeated-load materialization/store-back cleanup do not fire. Matrix-like kernels need affine access summaries and MemorySSA-backed redundancy, not another local peephole.

## 2026-07-29 MemorySSA Region Query Refactor

Authoritative long-range baseline remains
`regional/main@8aa3a3e6197d3d39e5887b1af5116f14928f95bd`; the direct attribution
baseline for this tranche is
`9fe0bd5 refactor(mir): centralize use-point affine recovery`.

The admitted target was compiler infrastructure cost and production source
size, not a new runtime optimization. MemorySSA already retained block event
IDs, while repeated-load materialization rebuilt loop clobbers from MIR and
loop-global-promotion repeatedly filtered the full function access list. The
implemented sequence was:

- `31e4e4f`: fail-closed block access and MemorySSA-backed region summaries;
- `ad39900`: repeated-load loop-entry legality now consumes the shared clobber
  summary;
- `0d0f8a3`: global promotion builds one loop-local access view and uses direct
  block queries for preheader, exit, and activation checks;
- `d1b5ce1`: block events are exposed as contiguous slices rather than an
  ID-lookup iterator; the first representation caused a measured pass-time
  regression and was not accepted;
- `3ddccd5`: the bounded-analysis negative test was moved out of production
  source while retaining coverage through the public analysis entry point.

Correctness and performance evidence:

- `cargo fmt --check`, `cargo check`, and `cargo test` pass;
- Docker functional suites pass `100/100` and `37/37`; all performance samples
  execute correctly (`60/60`);
- all 60 final performance assemblies are byte-identical to the direct
  baseline artifacts, so this tranche preserves the previously measured perf
  runtime rather than claiming a new runtime win;
- three complete 60-case pass-stat runs total loop-global-promotion at
  `109432/107517/107349 us` (median `107517 us`) versus the frozen direct
  baseline `108374 us`; repeated-load materialization totals
  `26637/26474/26660 us` (median `26637 us`) versus `25764 us`, a `3.4%`
  pass-local increase below the `5%` abort threshold;
- final artifacts are under `temp_result/memory-region-3ddccd5/`; the direct
  baseline artifacts are under `temp_result/affine-resolver-bc9001a/`.

Production Rust under `src/` is `63276` physical lines, down `16` from the
direct baseline's `63292` and down `27150` from `regional/main`'s `90426`.
Reaching the `40000` target therefore still requires `23276` lines of justified
removal. This tranche does not merge dominated-load CSE with repeated-load
materialization, does not add classic scalar LCSSA, and does not introduce the
experimental polyhedral pipeline into the production branch.

## 2026-07-29 Loop-Closed Boundary Consolidation

The long-range baseline remains `regional/main@8aa3a3e`; the direct attribution
baseline for this stage is `6dca5d1 refactor(mir): canonicalize path induction
updates`.

`loop-overwrite-elimination` and `loop-repeat-overwrite-elimination` rebuilt the
set of loop-defined locals after `LoopValueContract` had already scanned the
same simplified region. The former also checked ordinary local liveness without
rejecting address-exposed loop state. The accepted change retains the complete,
sorted definition set in the loop-closed contract and makes both consumers
distinguish productive-body liveness from dedicated-exit observability. A
regression test exposes an otherwise dead loop output through a pointer and
requires the overwrite rewrite to reject it.

Admission and validation:

- target metric: remove duplicate loop-boundary scans and close the
  address-observability hole without losing an admitted perf rewrite;
- cost model: one contract scan and one function-local `LoopExitFacts` build
  replace a second definition scan per candidate; no generated-code change is
  expected for candidates that already satisfy the contract;
- abort condition: any lost perf rewrite, changed performance assembly without
  an explained legality improvement, or more than 5% compile-time regression;
- all 60 performance inputs pass MIR/SSA/LIR verification and produce assembly
  byte-identical to `6dca5d1`;
- three complete 60-case pass-stat runs total loop-overwrite at
  `5680/5605/5585 us` (median `5605 us`) versus `5519 us`, and
  repeat-overwrite at `7354/7408/7398 us` (median `7398 us`) versus `7280 us`;
  both deltas are below 2%;
- targeted LoopValueContract, loop-overwrite, and repeat-overwrite tests pass.

## 2026-07-29 Scalar Transfer Digit-Fold Refactor

The long-range baseline remains `regional/main@8aa3a3e`; the direct attribution
baseline for this stage is `5d7d2cd refactor(mir): share loop-defined value
contract`.

The 735-line bitwise digit pass encoded two quotient lanes as fourteen named
statement roles, enforced their pairwise order, and required six exact scratch
locals. Disabling it was not admissible: only `crc*` and `huffman-*` changed,
but `huffman-01` QEMU wall time regressed from `27.050 ms` to `88.347 ms`
(`3.27x` slower), with `+183` static instructions, `+12` branches, `+3` calls,
and `+3` loads.

The retained replacement adds a general `ScalarBlockTransfer` that symbolically
executes one straight-line block into an i32 expression DAG. Copies alias their
producer, while non-scalar memory effects, moves, casts, and potentially
trapping division/remainder reject. The digit fold now recognizes recurrence
equations over block-entry and block-exit values; dead total scalar expressions
and independent statement order no longer affect discovery. `LoopValueContract`
proves the two quotient inputs and power recurrence dead at exit, so the summary
uses them as storage instead of requiring six syntactic scratch temporaries.

Admission and validation:

- target metric: retain the measured huffman runtime mechanism while replacing
  statement-template recognition with reusable scalar-transfer infrastructure;
- positive/negative/pressure set: `crc1`, a zero-divisor dead-expression
  rejection, and `huffman-01`;
- all 60 performance inputs pass MIR/SSA/LIR verification, retain the same
  `21` collapsed loops and `672` eliminated iterations, and emit assembly
  byte-identical to `5d7d2cd`;
- three 60-case pass-stat runs total `1433/1440/1463 us` (median `1440 us`)
  versus `1393 us`, a `3.4%` pass-local increase below the 5% abort threshold;
- production Rust falls from `59902` to `59853` lines. The pass itself falls
  from `735` to `544` lines while the reusable transfer adds `140` lines.

## 2026-07-29 Modular Recurrence Transfer Validation

The long-range baseline remains `regional/main@8aa3a3e`; the direct attribution
baseline for this stage is `fc0c8a0 refactor(mir): summarize scalar loop
transfers`.

The modular-recurrence pass still had a private statement-index coverage set
and accepted unrelated statements only when `LocalAccessCounts` classified
them as dead copies. That policy tied legality to one syntactic spelling and
duplicated work already represented by `ScalarBlockTransfer` and
`LoopValueContract`.

The accepted change validates the entire single-block loop as a total scalar
transfer, then uses the loop-closed contract to reject every address-exposed
definition and every observable value outside the closed-form summary. This
admits dead total scalar expressions without admitting memory effects,
potentially trapping division/remainder, or silently dropping an extra
live-out. The obsolete modular-recurrence statement-index vector and private
dead-copy whitelist are removed.

Admission and validation:

- target metric: remove syntax-specific legality code without losing the three
  admitted `conv2d-*` recurrence collapses;
- cost model: one linear scalar-transfer walk replaces a function-wide local
  access count plus per-candidate statement-set construction;
- abort condition: a changed performance assembly, a changed admitted-hit set,
  or more than 5% pass-local compile-time regression;
- all 60 performance inputs pass MIR/SSA/LIR verification, retain exactly one
  collapsed loop in each of `conv2d-1/2/3`, and emit assembly byte-identical to
  `fc0c8a0`;
- three 60-case pass-stat runs total `8728/8904/8746 us` (median `8746 us`)
  versus `9147/9186/9089 us` (median `9147 us`), a `4.4%` reduction;
- production Rust falls from `59853` to `59844` lines. Targeted tests cover a
  dead total expression, a dead divide-by-zero expression, and an unmodeled
  live-out.

## 2026-07-29 Fail-Closed LCSSA Construction

The long-range baseline remains `regional/main@8aa3a3e`; the direct attribution
baseline for this stage is `c813862 refactor(mir): validate modular loop
transfers`.

`run_required_pre_ssa_lowering` and O1 both establish `LoopSimplifyForm`, and
the SSA builder already used `LoopValueContract` to force live loop outputs
through dedicated `LoopExit` phis. The remaining gap was at the consumption
boundary: if a natural loop was not simplified, the builder silently skipped
its exit-phi contract. That could construct non-loop-closed SSA whenever the
optional verifier was disabled.

SSA construction now fails with the unsimplified loop header instead of
continuing. A direct MIR regression test builds a loop whose exit is also
reachable from outside the loop; the old builder accepted it, while the new
builder rejects the missing unique preheader/dedicated-exit boundary.

Validation:

- all 60 performance inputs pass MIR/SSA/LIR verification and emit assembly
  byte-identical to `c813862`;
- all 28 SSA integration tests pass, including live loop-output insertion,
  dead output suppression, verifier rejection, optimizer preservation, and the
  new fail-closed boundary case;
- this is a correctness-invariant stage, not a runtime optimization; production
  Rust grows from `59844` to `59847` lines.

## 2026-07-29 Machine Loop-Cursor Driver Consolidation

The long-range baseline remains `regional/main@8aa3a3e`; the direct attribution
baseline for this stage is `d74efcd fix(ssa): require loop-simplify
boundaries`.

Machine loop-control elimination is retained because its isolated removal
regresses `many_mat_cal-2` by 95.8% and `many_mat_cal-3` by 31.8%. The
implementation nevertheless repeated the full candidate/statistics/pressure
transaction for the compact copy-latch loop and its regional branch-DAG
generalization, and duplicated the same synchronized-cursor selection policy
for self and split recurrences.

Both copy-latch shapes now produce one `SplitLoopShape` stream and share one
driver. That driver checks pressure over the complete shape region. A generic
cursor selector preserves the existing policy—prefer any same-stride group
over every singleton, then choose the lowest vreg—and guarded self-loop IV
removal now uses the same cross-block, reverse-index instruction-removal
transaction as the split rewrite. Dynamic-bound self-loop legality and
constant-bound split legality remain separate.

Admission and validation:

- target metric: remove duplicate Machine loop plumbing while retaining all
  control-IV eliminations and final code;
- abort condition: any changed performance assembly, changed loop-cursor
  boundary result, spill/frame growth, or more than 5% compile-time regression;
- all 23 focused loop-cursor tests pass, including self, compact split,
  regional DAG, live-out, side-entry, early-exit, call, address-step, and
  pressure cases;
- all 60 performance inputs pass verification and emit assembly byte-identical
  to `d74efcd`; diagnostics report 69 eliminated control IVs across 24 cases;
- three alternating 60-case compiler wall-time runs are
  `1.54/1.54/1.55 s` for `d74efcd` versus `1.53/1.55/1.53 s` for the
  candidate (median `1.54` versus `1.53 s`);
- production Rust falls from `59847` to `59788` lines.

## 2026-07-30 Affine Window Versioning Generalization

The long-range baseline remains `regional/main@8aa3a3e`; the direct attribution
baseline for this stage is `290319e refactor(machine): unify split loop cursor
driver`.

Stencil versioning is retained because its isolated removal regresses the
`conv2d` family by 5.65% to 38.3%. Its legality check, however, still required
the guarded action to look like an integer multiply-add reduction, required a
zero accumulator initializer, required one exact output-store latch, and
required an odd symmetric window. None of those facts proves that the four
coordinate guards are redundant.

The transform now relies on the existing `PerfectCountedLoopNest` control and
loop-closed value contract plus use-point affine coordinate recovery. For
`coordinate = outer + inner + offset` and `inner in [0, extent)`, it derives
`lower = -offset` and `upper = extent - 1 + offset`; nonnegative margins and
`N >= extent` prove the cloned interior domain. This accepts even and
asymmetric affine windows. The guarded action, its initializers, and the outer
latch are cloned or reused unchanged on mutually exclusive fast/slow paths,
so no operation, reduction, store, or local-name idiom participates in
legality.

Admission and validation:

- target metric: preserve the admitted branch-removal schedule while deleting
  sample-shaped body recognition and reducing production code;
- abort condition: any lost `conv2d` rewrite, changed performance assembly,
  verifier or functional failure, or more than 5% pass-time regression;
- ten focused tests pass, including 3x3/5x5 symmetric windows, an even
  asymmetric window, a non-MAC action with a nonzero accumulator seed, invalid
  affine offsets, incomplete guards, bound clobbers, stale affine definitions,
  code-growth pressure, and pass re-entry;
- all 60 performance inputs pass MIR/SSA/LIR verification and emit assembly
  byte-identical to `290319e`; only `conv2d-1/2/3` rewrite, once each;
- one complete 60-case timing snapshot decreases aggregate stencil-pass time
  from `7774 us` to `7492 us` (-3.6%);
- Docker functional and h_functional suites pass `100/100` and `40/40`;
- production Rust falls from `59788` to `59629` lines.

## 2026-07-30 Static Object and Base-Alias Facts

The long-range baseline remains `regional/main@8aa3a3e`; the direct attribution
baseline for this stage is `e14b1a1 refactor(mir): generalize affine window
versioning`.

`loop-repeat-overwrite-elimination` and `loop-branch-reduction-jam` separately
cloned global object-shape maps. Repeat-overwrite also copied the local/global
base-alias decision already owned by `AliasFacts`. `StaticObjectFacts` now
retains only aggregate type/dimensions and resolves them through the same
`MemoryBase` identity used by alias analysis; it never clones a global
initializer. Branch-jam deliberately keeps its old direct global/local-root
restriction, because provenance alone does not recover an interior pointer's
source-level offset.

Validation:

- all 20 branch-reduction-jam and 14 repeat-overwrite focused tests pass;
- the complete Rust test suite passes;
- all 60 performance inputs pass MIR/SSA/LIR verification and emit assembly
  byte-identical to `e14b1a1`;
- repeat-overwrite still rewrites only `h-10-01/02/03`, and branch-reduction
  jam still rewrites only `matmul1/2/3`;
- Docker functional and h_functional suites pass `100/100` and `40/40`;
- production Rust falls from `59629` to `59616` lines.

## 2026-07-30 Bounded Power Ladder Dataflow Recognition

The long-range baseline remains `regional/main@8aa3a3e`; the direct attribution
baseline for this stage is `d6ea99d refactor(mir): share static object facts`.

Bounded power ladder reduction is retained because it removes sixteen dependent
case branches from each of six hot `huffman` helpers. Its old legality check,
however, required every test block to contain exactly an equality plus one
boolean normalization and every return arm to contain exactly one arithmetic
assignment. Those statement-count and temporary-layout requirements described
the current frontend output, not the optimization invariant.

The pass now uses `ScalarBlockTransfer` to match the equations
`n == case`, `x * 2^case`, and `x / 2^case` at block outputs. Copies alias their
source expression and dead total scalar expressions are allowed; memory access,
moves, casts, potentially trapping division/remainder, parameter clobbers,
missing cases, mixed operations, and unaccounted CFG blocks remain rejected.
The complete consecutive `1..=K` coverage and power-of-two `K` restriction
still prove the range-guard rewrite.

Admission and validation:

- target metric: preserve all six admitted `huffman` rewrites and their
  assembly while removing MIR statement-shape specialization;
- expected upper bound: no runtime gain on the current samples, but fewer
  frontend/canonicalizer ordering dependencies and less production code;
- abort condition: any lost ladder, changed performance assembly, verifier or
  functional failure;
- ten focused tests pass, including a fixture whose test condition, selected
  value, and default value pass through copies and whose test block contains a
  dead total scalar expression;
- all 60 performance inputs pass MIR/SSA/LIR verification, retain two rewrites
  in each of `huffman-01/02/03`, and emit assembly byte-identical to `d6ea99d`;
- the complete Rust test suite passes;
- Docker functional and h_functional suites pass `100/100` and `40/40`;
- production Rust falls from `59616` to `59598` lines.

## 2026-07-30 SSA Dominance Before Loop-Closed Verification

The long-range baseline remains `regional/main@8aa3a3e`; the direct attribution
baseline for this stage is `84996ef refactor(mir): recognize power ladders by
dataflow`.

LoopSimplify already gives SSA construction unique preheaders, structural
latches, and dedicated exits, and the builder marks live loop outputs with
`LoopExit` phis. The verifier previously checked single-definition identity and
the loop boundary, but not the more fundamental SSA rule that a definition must
dominate every use. A branch-local value could therefore be wired directly into
a merge use, a statement could use a value defined later in the same block, or
a phi incoming could take a value from the wrong predecessor path without the
verifier rejecting it.

The verifier now records each value's exact definition class and position:
entry value, block-entry phi, statement index, or call terminator. Ordinary
uses are checked at their statement/terminator position and phi inputs are
checked on their predecessor edge. Call results are consequently available on
the outgoing call edge but not to the call's own arguments. LCSSA reuses this
same table to determine whether a value is loop-defined, replacing its separate
definition-block scan.

Validation:

- three adversarial SSA tests prove rejection of non-dominating branch uses,
  same-block use-before-def, and a phi value taken from the wrong incoming edge;
- all 31 focused SSA tests and the complete Rust test suite pass;
- all 60 performance inputs pass MIR/SSA/LIR verification and emit assembly
  byte-identical to `84996ef`;
- Docker functional and h_functional suites pass `100/100` and `40/40`;
- this correctness substrate costs 126 production Rust lines, increasing the
  total from `59598` to `59724`; subsequent refactoring must recover this cost
  without weakening the verifier.

## 2026-07-30 Batched LoopSimplify Boundaries

The long-range baseline remains `regional/main@8aa3a3e`; the direct attribution
baseline for this stage is `7c2816c fix(ssa): verify value dominance before
lcssa`.

The four top-level LoopSimplify placements are intentional: before overwrite
analysis, after the main IPO/loop optimizer, after late inlining and global
promotion, and immediately before SSA. The avoidable internal cost was rebuilding
CFG, dominators, and LoopInfo after every individual preheader, latch, or exit
insertion, while independently rescanning all terminators for each header edge
query.

LoopSimplify now builds one predecessor-edge index per analysis snapshot,
including the exact terminator edge slot needed for safe redirection. For one
selected natural loop it may establish a unique preheader, merge its backedges,
and split all non-dedicated exits before rebuilding analyses. These edits are
independent in the stale snapshot: preheader and latch consume disjoint external
and internal header inputs, while exit rewrites consume edges to distinct exit
targets. The pass stops before selecting another loop or attempting a
path-induction rewrite, so no later transform observes stale loop membership.

Optimization admission and validation:

- target metric: compiler time in LoopSimplify; abort below a 5% median
  improvement or on any output/trigger-count regression;
- three alternating 60-case baseline measurements were `31,892`, `32,003`, and
  `32,174` microseconds, with a `32,003` microsecond median;
- three current measurements were `24,844`, `24,695`, and `24,928`
  microseconds, with a `24,844` microsecond median: a `22.37%` reduction;
- both versions run LoopSimplify 258 times and report exactly 186 preheaders,
  24 latches, 183 dedicated exits, and 9 path-induction merges;
- a focused two-exit regression test proves that both non-dedicated exits of one
  loop are normalized in one pass snapshot;
- all 60 performance inputs pass MIR/SSA/LIR verification in all three current
  runs; all 180 generated assemblies are byte-identical to `7c2816c`;
- the complete Rust test suite passes;
- Docker functional and h_functional suites pass `100/100` and `40/40`;
- production Rust falls from `59724` to `59714` lines.

## 2026-07-30 Scalar Remainder for Factor-Four Jam

The long-range baseline remains `regional/main@8aa3a3e`; the direct attribution
baseline for this stage is `7a03ba4 refactor(mir): batch loop boundary
normalization`.

Both reduction and pointwise unroll-and-jam previously cloned a complete
factor-two inner loop after the factor-four main loop. That loop could execute
at most once and covered exactly two outer lanes; the preserved scalar loop was
already the correctness fallback and could cover all zero-to-three remaining
lanes. The separate pair path duplicated guard, preheader, inner header, body,
latch, initializers, remapping, and cursor state for bounded cold work.

The factor-four guards now branch directly to the original scalar loop when
fewer than four lanes remain. The reduction domain still proves `j + 3` safe
before forming the grouped lanes. The triangular pointwise form still evaluates
its `j + 1`, `j + 2`, and `j + 3` guards sequentially, so no signed addition is
speculated beyond a successful prior bound check. Boundary enumeration for
trip counts zero through seven proves that `4 * groups + scalar_tail` covers
each original iteration exactly once.

Optimization admission and validation:

- target metric: remove at least 150 physical production lines without more
  than 2% median regression on either actually rewritten candidate family;
- all 19 unroll-and-jam tests pass, including factor-four/scalar boundary CFG,
  nonzero triangular starts, cursor legality, dependence, and pressure rejects;
- all 60 performance inputs pass MIR/SSA/LIR verification; rewrite and rejection
  counters are identical to `7a03ba4`;
- only `h-10-01/02/03` and `many_mat_cal-1/2/3` change assembly; the former
  lose 41 static instructions each and the latter lose 48 each;
- five-batch, three-iteration QEMU SysY medians remain within noise for all six
  rewrites: candidate/baseline ratios range from `-0.45%` to `+0.05%`;
- the complete Rust test suite passes;
- Docker functional and h_functional suites pass `100/100` and `40/40`;
- production Rust falls by 168 physical lines and 144 `cloc` code lines, from
  `54213` to `54069` code lines.

## 2026-07-30 Dataflow Predicate Recognition

The long-range baseline remains `regional/main@8aa3a3e`; the direct attribution
baseline for this stage is `5056521 refactor(mir): reuse scalar jam remainder`.

Branch-reduction jam had a private statement walker for its predicate. It
required each operation to be a binary assignment, tracked temporary
availability itself, and required the comparison to be the final expression
apart from one optional copy. Those constraints described one frontend spelling
rather than the value computed at the branch.

`ScalarBlockTransfer` now has an explicit analysis-only mode that represents
exact memory operands as symbolic inputs. This mode carries no memory-motion
permission: branch-jam still separately proves affine roles, equal object
shape, exact alias separation, dominance, and safe speculation before replaying
the predicate. The branch condition is matched as a comparison at block exit,
so copy depth and dead total scalar suffixes no longer matter. The shared total
operation contract now also rejects dynamic or out-of-range shifts in addition
to unsafe division/remainder.

Validation:

- a new adversarial predicate test places a dead total expression after the
  comparison and still obtains one legal factor-four rewrite;
- all 21 branch-jam, 10 bitwise-digit, and 10 bounded-power focused tests pass;
- the complete Rust test suite passes;
- Docker functional and h_functional suites pass `100/100` and `40/40`;
- all 60 performance inputs pass MIR/SSA/LIR verification;
- pass statistics and every generated assembly are byte-identical to
  `5056521`;
- production Rust falls from `54069` to `54032` `cloc` code lines.

## 2026-07-30 Affine Unit-Offset Decomposition

The long-range baseline remains `regional/main@8aa3a3e`; the direct attribution
baseline for this stage is `4b2cca5 refactor(mir): match branch predicates by
dataflow`.

`LoopRepeatOverwriteElim` and `LoopUnrollAndJam` separately unpacked the same
affine expression shape: one unit-coefficient local plus a constant offset.
`AffineExpr::unit_local_with_offset` now owns that algebraic decomposition.
Repeat-overwrite still requires either zero or a nonnegative parent offset;
pointwise jam still requires exactly `parent + 1`. The shared query therefore
removes syntax-level duplication without granting either transform new
legality.

Validation:

- all 14 repeat-overwrite and 19 unroll-and-jam focused tests pass;
- the complete Rust test suite passes;
- Docker functional and h_functional suites pass `100/100` and `40/40`;
- all 60 performance inputs pass MIR/SSA/LIR verification;
- pass statistics and every generated assembly are byte-identical to
  `4b2cca5`;
- production Rust falls from `54032` to `54023` `cloc` code lines.

## 2026-07-30 Generalize Power-Ladder Operand Discovery

The long-range baseline remains `regional/main@8aa3a3e`; the direct attribution
baseline for this stage is `9490592 refactor(mir): share affine unit-offset
decomposition`.

A fixed-binary ablation first established that the power-ladder transform
cannot simply be deleted: with the pass absent, `huffman-01/02/03` take
`13.136/13.155/13.105ms`; the direct `9490592` binary takes
`3.243/3.222/3.211ms` under one warmup plus 5×3 QEMU SysY timing. The runner
must receive an explicit `COMPILER_BIN`; otherwise its automatic release build
invalidates an ablation by rebuilding from the current source tree.

The retained implementation now derives selector/value roles from
`ScalarBlockTransfer` over an arbitrary parameter list. It preserves unrelated
parameters and no longer requires exactly two i32 parameters or rejects a
function merely because its local table contains source/return/object entries.
The complete consecutive case coverage, all-block accounting, total scalar
equations, default identity, and exact range guard remain the legality proof.

Validation:

- a focused test reduces a three-parameter ladder whose selected operands are
  not the first two parameters;
- all 10 focused tests pass;
- the complete Rust test suite passes;
- Docker functional and h_functional suites pass `100/100` and `40/40`;
- all 60 performance inputs pass MIR/SSA/LIR verification and produce assembly
  byte-identical to `9490592`;
- production Rust falls from `54023` to `53973` `cloc` code lines.

## 2026-07-30 Shared Scalar DAG Queries

The long-range baseline remains `regional/main@8aa3a3e`; the direct attribution
baseline for this stage is `c815450 refactor(mir): generalize power ladder
operands`.

Bounded-power and bitwise-digit reduction each carried private helpers for
decoding input, constant, unary, and binary `ScalarValue` nodes. The bitwise
pass also prefiltered functions by counting two `Div` and two `Rem` statements
in one block, even though its real matcher already consumed value equations.

`ScalarBlockTransfer` now owns the four typed DAG queries. Both reductions use
them directly. Bitwise candidate prefiltering searches the accumulator equation
through the same transfer, and side-entry rejection relies on
`LoopSimplifyForm` instead of a second source-idiom scan.

Validation:

- all 10 bounded-power and 10 bitwise-digit focused tests pass;
- the complete Rust test suite passes;
- Docker functional and h_functional suites pass `100/100` and `40/40`;
- all 60 performance inputs pass MIR/SSA/LIR verification;
- pass statistics and every generated assembly are byte-identical to
  `c815450`;
- production Rust falls from `53973` to `53903` `cloc` code lines.

## 2026-07-30 Local-only MIR Remapping Surface

The long-range baseline remains `regional/main@8aa3a3e`; the direct attribution
baseline for this stage is `e5b18ff refactor(mir): share scalar transfer
queries`.

`mir::core::remap` exposed block maps, terminator/backedge remapping, keep-set
variants, and place/rvalue entry points that had no caller anywhere in the
compiler. The only production consumers are branch-reduction jam and
unroll-and-jam, and both clone operands or statements while remapping
lane-private locals.

The core surface now contains only `LocalMap`, `remap_operand`, and
`remap_statement`; recursive place and rvalue handling is private. This removes
dead CFG-cloning infrastructure without changing either retained transform's
candidate, legality, profitability, or rewrite.

Validation:

- all 21 branch-reduction-jam and 19 unroll-and-jam focused tests pass;
- the complete Rust test suite passes;
- Docker functional and h_functional suites pass `100/100` and `40/40`;
- all 60 performance inputs pass MIR/SSA/LIR verification;
- pass statistics and every generated assembly are byte-identical to
  `e5b18ff`;
- production Rust falls from `53903` to `53689` `cloc` code lines.

## 2026-07-30 Consumer-owned MIR Core Surface

The long-range baseline remains `regional/main@8aa3a3e`; the direct attribution
baseline for this stage is `955c07b refactor(mir): trim local remap surface`.

A repository-wide symbol audit found another set of public helpers with no
compiler or test consumer. Most importantly, the two statement-pattern latch
induction finders duplicated the SCEV `AddRec` plus on-demand `CountedLoop`
path now used by every retained loop transform. The old `loop_touches_memory`
query also owned a complete private statement/rvalue/operand/place walker after
its last consumer had migrated to alias and MemorySSA effects.

The stage removes those implementations together with unused CFG whole-target
replacement/unique-predecessor counting, expression matchers, address-only use
walkers, manual range seeding, and hard-register operand constructors. Public
CLI behavior, pass order, candidates, legality, and rewrites are unchanged.

Validation:

- all 63 MIR-analysis, 252 MIR-pass, and 134 MIR/backend focused tests pass;
- the complete Rust test suite passes;
- Docker functional and h_functional suites pass `100/100` and `40/40`;
- all 60 performance inputs pass MIR/SSA/LIR verification;
- pass statistics and every generated assembly are byte-identical to
  `955c07b`;
- production Rust falls from `53689` to `53311` `cloc` code lines.

## Scalar-global Promotion Retirement Admission

The long-range baseline remains `regional/main@8aa3a3e`; the direct attribution
baseline for this stage is `e9952aa refactor(mir): share jammed loop control`.

1. **Target metric.** Reduce stable compiler complexity without a measurable
   loss on the 60 performance cases. The concrete target is to remove the
   1,281-line scalar-global seed/guard/commit CFG rewriter if its isolated
   runtime contribution is below QEMU noise.
2. **Baseline command and result.** The current release compiler was run on all
   60 performance inputs with and without
   `STARLIGHT_DISABLE_LOOP_GLOBAL_PROMOTION=1`. Static ablation changed 15
   assemblies: the three `03_sort`, `conv2d`, `crypto`, `fft`, and `huffman`
   variants.
3. **Hot-path evidence.** Only those 15 changed inputs were admitted to timing.
   Each completed with the expected oracle in all measurement runs.
4. **Cost model.** Promotion removes loop loads and stores but extends a scalar
   live range across the loop, adds seed/writeback control, and can increase
   register pressure and static code. It also existed mainly as a shape
   producer for other transforms rather than as shared MemorySSA or loop-form
   infrastructure.
5. **Expected upper bound.** In baseline / disabled / baseline order, with one
   warmup and three QEMU samples per run, the disabled SysY median relative to
   the mean of the surrounding baselines ranged from `-0.86%` to `+0.38%`.
   No family showed a repeatable improvement attributable to promotion.
6. **Correctness risks.** Removing the pass can expose stale pipeline-order
   assumptions and removes an incidental path that first converted a global
   modular recurrence into a local one. The latter had no admitted benchmark
   benefit; the retained SCEV-based local recurrence transform and its legality
   tests remain unchanged.
7. **Benchmark protocol.** After deletion, all 60 performance inputs are
   compiled with MIR, SSA, and LIR verification. Their assemblies are compared
   byte-for-byte with the `e9952aa` compiler's explicit-disable outputs.
   Functional and h_functional Docker suites provide end-to-end oracles.
8. **Abort condition.** Restore the pass if deletion changes any assembly
   relative to the explicit-disable group, fails a verifier or oracle, or if a
   repeatable family-level loss emerges above benchmark noise.

The retirement passes its gate: all Rust tests pass, Docker functional and
h_functional pass `100/100` and `40/40`, all 60 verifier-enabled performance
compilations pass, and every assembly matches the explicit-disable group.
Production Rust falls from `52,287` to `51,157` `cloc` code lines.

## Typed Rejection Schema

The long-range baseline remains `regional/main@8aa3a3e`; the direct attribution
baseline is `730c6ae refactor(mir): retire unprofitable global promotion`.
Eleven retained passes previously repeated three representations of every
rejection reason: an enum, a capability/profitability match, and a stable-name
match. The shared declaration now generates those representations together.
This is diagnostic infrastructure only: it does not change analysis requests,
candidate discovery, legality, profitability, pass order, or rewrites.

The full Rust suite passes. All 60 performance inputs pass MIR/SSA/LIR
verification, and both their generated assemblies and complete pass-stat
outputs are byte-identical to `730c6ae`. Production Rust falls from `51,157`
to `50,981` `cloc` code lines.

## Modular Recurrence Retirement Admission

The long-range baseline remains `regional/main@8aa3a3e`; the direct attribution
baseline is `a80f447 refactor(mir): declare rejection schemas once`.

1. **Target metric.** Remove an inactive exact-idiom loop transform and its
   private analysis/test surface without changing current performance output.
2. **Baseline command and result.** The release compiler compiled all 60
   performance inputs with and without
   `STARLIGHT_DISABLE_LOOP_MODULAR_RECURRENCE_COLLAPSE=1`. The two groups
   produced identical final assembly for every input.
3. **Hot-path evidence.** Exact pass-section statistics reported zero
   `collapsed_loops` for this pass across all 60 inputs. Other similarly named
   collapse counters belong to independent bitwise transforms.
4. **Cost model.** The transform replaces repeated signed remainder operations
   with one bounded summary, but only after matching the exact
   `x = (x + C) % D` statement chain. Once scalar-global promotion stopped
   manufacturing that local shape, the stable pipeline had no candidate.
5. **Expected upper bound.** Explicit disable changes 0/60 assemblies, so the
   current-suite runtime upper bound is exactly the existing generated code;
   QEMU timing cannot distinguish identical binaries.
6. **Correctness risks.** Removing a named pass changes pass diagnostics and
   could expose tests or pipeline-order assumptions. General SCEV add
   recurrences, range analysis, loop form, and loop value contracts remain
   unchanged.
7. **Benchmark protocol.** Run the full Rust suite and both Docker functional
   suites. Recompile all 60 performance inputs with MIR/SSA/LIR verifiers,
   compare assembly to `a80f447`, and compare pass statistics after deleting
   only the retired empty pass section from the baseline output.
8. **Abort condition.** Restore the pass if any final assembly differs, any
   non-retired pass statistic changes, or a verifier or functional oracle
   fails.

The source deletion removes the pass, its private `ScevModRec` recognizer,
dedicated fixtures, and one now-unreferenced global-read visitor. Production
Rust falls from `50,981` to `50,430` `cloc` code lines.
The full Rust suite passes, Docker functional and h_functional pass `100/100`
and `40/40`, and all 60 verifier-enabled performance compilations reproduce
the `a80f447` assembly. All non-analysis pass statistics match after removing
the retired pass section. Aggregate analysis builds fall from 3,492 to 3,411,
and analysis cache-hit queries fall from 15,693 to 14,724.

## Shared MIR Read Traversal

The long-range baseline remains `regional/main@8aa3a3e`; the direct baseline
is `10fb489 refactor(mir): retire inactive modular recurrence`.

MemorySSA, DSE, and repeat-overwrite previously encoded the same recursive
Rvalue/Operand/Place read semantics three times. The shared traversal now
distinguishes an actual place value read from address formation, preserves
source order, and makes call effects and writes explicit client obligations.
This is analysis infrastructure only: it does not change a transform's
candidate, legality threshold, cost model, pass order, or rewrite.

The full Rust suite passes, including a new AddressOf/index boundary test.
Docker functional and h_functional pass `100/100` and `40/40`. All 60
performance inputs pass MIR/SSA/LIR verification; final assemblies and complete
pass-stat outputs are byte-identical to `10fb489`. Production Rust falls from
`50,430` to `50,329` `cloc` code lines.

## Redundant CFG Scheduling Audit

The long-range baseline remains `regional/main@8aa3a3e`; the direct baseline
is `10457ea refactor(mir): share read-place traversal`.

The O1 pipeline no longer runs `SimplifyCfg` immediately after
`DeferZeroInit`, because that pass only moves statements and cannot change a
terminator or CFG edge. Late cleanup likewise lets `ScalarCleanupPipeline`'s
first `SimplifyCfg` consume changes exposed by inlining instead of running an
identical top-level scan immediately before it. Across the 60 performance
inputs, the two removed scans ran 120 times and consumed 2.066 ms of
pass-internal time without an independent rewrite. The fourth
`InlineSmall` remains because it inlines three calls across the 140 functional
inputs; the second `PureCallCse` also remains because a zero current-suite hit
rate does not prove that inlining cannot expose a duplicate pure call.
The full Rust suite passes; Docker functional and h_functional pass `100/100`
and `40/40`. All 60 performance inputs pass MIR/SSA/LIR verification and
reproduce the `10457ea` assembly byte-for-byte. Every non-CFG pass run and
every pass counter is unchanged; aggregate `SimplifyCfg` runs fall from 780 to
660. Production Rust falls from `50,329` to `50,327` `cloc` code lines.

## Shared Copy-Load Traversal

The long-range baseline remains `regional/main@8aa3a3e`; the direct baseline
is `41191a4 refactor(mir): remove redundant cfg scheduling`.

`DominatedLoadCse` and `MaterializeRepeatedLoads` previously maintained
separate recursive discovery and rewrite walkers over statements, rvalues,
operands, places, and terminators. The shared traversal now gives each load
site a typed `OperandCopy` or `ExplicitLoad` kind, descends into address inputs only
when the complete load was not consumed, and never treats `Move`, `AddressOf`,
or a write target as a replaceable load. The two passes retain independent
dominance/loop-carried availability, alias, MemorySSA, and profitability
policies; this is an IR-semantics refactor rather than a merged cost model.

The complete Rust suite passes, including a new source-order and replacement
boundary test. Docker functional and h_functional pass `100/100` and `40/40`.
All 60 performance inputs pass MIR/SSA/LIR verification; complete pass stats
and final assembly are byte-identical to `41191a4`. Production Rust falls from
`50,327` to `50,201` `cloc` code lines.

## Affine Memory Stream Transition

The long-range baseline remains `regional/main@8aa3a3e`; the direct baseline
is `d2af9fc refactor(mir): share grouped lane replay`.

`LoopCarriedStoreForwarding` previously recognized only the literal i32 shape
`P[-1]`, `P[0] = value`, `P = &P[1]` and privately walked every rvalue and
operand. The shared transition analysis now derives a typed pointer AddRec and
proves the distance-one relation `read_offset + step = write_offset` over
flattened affine accesses. MemorySSA still rejects incomplete state and every
competing aliasing clobber; `LoopValueContract` now proves that the rotated
header condition is closed. A non-unit `step=2`, `read_offset=-2` regression
test prevents the old literal matcher from returning.

The same copy-load traversal removes duplicate update-store walkers, while the
readonly final-iteration rewrite keeps its existing runtime nonnegative
contract with less private bookkeeping. The complete Rust suite passes; Docker
functional and h_functional pass `100/100` and `40/40`. All 60 performance
inputs pass MIR/SSA/LIR verification and reproduce `d2af9fc` assembly
byte-for-byte. Thirty inputs now skip an unproductive CFG/SCEV/MemorySSA build
at the carried-forwarding prefilter; all admitted `sl*`, `crc*`, and `h-10-*`
rewrite counts remain unchanged. Production Rust falls from `50,132` to
`50,032` `cloc` code lines.

## Tail-exit Loop Boundary Contract

The long-range baseline remains `regional/main@8aa3a3e`; the direct baseline
is `a23e740 refactor(mir): model affine memory stream transitions`.

`LoopTailExit` previously combined a pass-local exit-liveness query with an
AliasFacts place-precision test to decide whether definitions skipped by the
shortened tail were observable. The retained rewrite now requires
`LoopSimplifyForm` and uses `LoopValueContract::is_observable_at`, whose loop
boundary owns both exit outputs and address-exposed definitions. Monotonicity,
the retained path, and the CFG rewrite are unchanged, while the pass no longer
requests AliasFacts.

All 12 tail-exit positive and negative tests and the complete Rust suite pass.
Docker functional and h_functional pass `100/100` and `40/40`. All 60
performance inputs pass MIR/SSA/LIR verification and reproduce `a23e740`
assembly byte-for-byte; `transpose0/1/2` each retain one rewrite. Production
Rust falls from `50,032` to `50,019` `cloc` code lines.

## Recursive-guard Retirement Ablation

`InlineRecursiveGuards` is narrow but not dead: across the 60 performance
inputs it changes only `03_sort1/2/3`. Disabling it removes five static
instructions and one call from each result, yet the required five-batch,
three-measurement median protocol regresses the family from
`73.95/74.00/73.89 ms` to `78.99/78.73/78.34 ms`, about `6.4%` overall.
Deletion therefore fails the optimization gate. The pass remains because the
measured dynamic benefit is real; its entry-guard proof must not be replaced by
function-name, source-string, or input-value dispatch.

## Grouped-loop Remainder Output Contract

The long-range baseline remains `regional/main@8aa3a3e`; the direct baseline
is `1560976 refactor(mir): close tail exits with loop contracts`.

`ScalarRemainderContract` was previously a zero-sized proof token that
`JammedLoopControl` accepted and discarded. It proved only that selected
lane-private values were not live out, so a grouped rewrite could still alter
an address-exposed loop definition or omit an unrelated dedicated-exit output.
The contract now rejects every address-exposed loop definition and carries the
complete output set for the selected exit. The shared control rewriter accepts
an output only when it is the grouped outer recurrence or is recomputed in the
mandatory original outer header before the scalar remainder or exit.

A new negative test takes the address of an outer-loop comparison result and
observes it after the loop; it rewrote before this change and is now rejected.
All branch-jam and unroll-and-jam tests and the complete Rust suite pass.
Docker functional and h_functional pass `100/100` and `40/40`. All 60
performance inputs pass MIR/SSA/LIR verification and reproduce `1560976`
assembly byte-for-byte. The existing three `matmul*`, three `many_mat_cal-*`,
and three `h-10-*` grouped rewrites remain admitted. This correctness stage
raises production Rust from `50,019` to `50,043` `cloc` code lines.

## Stencil Versioning Retirement Ablation

`LoopStencilInteriorVersioning` changes only `conv2d-1/2/3`, but disabling it
under the full five-batch, three-measurement wall-time protocol regresses
StarLight from `48.63/32.59/28.81 ms` to `67.27/37.77/30.46 ms`, or about
`38.3%/15.9%/5.7%`. Removing the pass therefore fails the optimization gate.
Its retained legality is the generic affine window equation and loop-domain
proof; fixed benchmark names, source strings, and runtime input dispatch remain
forbidden. A proposed variable-length redundant-guard matcher was also
rejected before commit because it added production code without exposing a
measured performance opportunity.

## Shared SSA Use Traversal

The direct baseline is `d0adaac refactor(mir): enforce grouped loop output
contracts`. SSA verification, DCE liveness, and value replacement previously
implemented three recursive enumerations over statements, rvalues, operands,
and nested places. SSA nodes now own one use-only immutable visitor and one
mutable operand visitor. Both exclude value definitions while preserving
address uses in call destination places, dereferences, and indices.

The complete Rust suite passes; Docker functional and h_functional pass
`100/100` and `40/40`. All 60 performance inputs pass MIR/SSA/LIR verification
and reproduce `d0adaac` assembly byte-for-byte. Production Rust falls from
`50,043` to `50,004` `cloc` code lines.

## Machine Split-Cursor Retirement

The long-range baseline remains `regional/main@8aa3a3e`; the direct baseline
is `219f472 refactor(ssa): share value use traversal`. The complete
loop-cursor pass cannot be retired because the guarded self-loop path retains
large `many_mat` and matrix-family gains. Static ablation, however, shows that
its split-copy-latch and regional branch-DAG paths now change only
`matmul1/2/3`.

Two complete, order-reversed perf protocols measured split enabled versus
disabled. The disabled deltas were `+0.40%/+0.95%/-1.83%` in the first round
and `+0.75%/+1.27%/-1.85%` in the second. No case has a stable 2% regression
and the family result is near neutral, so the separate CFG reconstruction,
constant-bound proof, regional pressure transaction, end-address cases, and
rewrite are below the admission threshold.

The stable pass now accepts only the zero-trip-guarded single-block self-loop.
All 11 retained cursor tests and the complete Rust suite pass. Docker
functional and h_functional pass `100/100` and `40/40`. All 60 performance
inputs pass MIR/SSA/LIR verification, and their assembly is byte-identical to
the measured split-disabled compiler. Production Rust falls from `50,004` to
`49,505` `cloc` code lines.

## Typed Machine Cleanup and Fallthrough Emission

The long-range baseline remains `regional/main@8aa3a3e`; the direct baseline
is `f98043a refactor(machine): retire neutral split cursor paths`.

Disabling the former textual assembly cleanup changed 57/60 performance
outputs: 2,184 jumps, 51 branch inversions, 39 address additions, 33 zero
stores, 27 producer moves, nine loads, and three final-distance long branches.
The first two groups are now derived directly from Machine block layout during
emission. Scheduling-exposed producer copies are handled by rerunning the
physical combiner, while zero stores and encodable address offsets use operand
profiles plus whole-CFG physical liveness. Frame references are resolved after
register allocation fixes the saved-register area. Only the three
`matmul1/2/3` final-distance relaxations remain textual.

The old cleanup's register-string parser, local deadness guess, move matcher,
and load/store parser are deleted. Focused tests cover fallthrough inversion,
the frame-address/zero-store fold chain, and rejection when an address register
remains live. The full Rust suite and Rust 1.85 Docker build pass; Docker
functional and h_functional pass `100/100` and `40/40`. All 60 performance
inputs pass verifier-enabled compilation. Relative to the direct baseline,
54 assemblies are byte-identical and `01_mm1/2/3` plus `crypto-1/2/3` only
remove dead zero materializations.

The affected six cases pass the full five-batch, three-measurement,
one-warmup median-wall protocol. Candidate deltas are
`-0.92%/-0.71%/-0.53%/+0.39%/+0.45%/+0.03%`; no regression reaches 1%.
Production Rust falls from `49,505` to `49,435` `cloc` code lines.

## Conditional Scalar Region Ownership

The long-range baseline remains `regional/main@8aa3a3e`; the direct baseline
is `1a1e3f0 refactor(machine): move assembly peepholes into machine ir`.

Branch-reduction jam still combined the CFG-only `ScalarConditionalRegion`
with a second `ScalarPredicateTransfer`, while branchless reduction consumed
`ScalarRegionTransfer` and then privately decoded the selected-add equation.
The CFG descriptor had no independent consumer after the migration.

`ScalarRegionTransfer` now owns the exact direct/short-circuit region shape,
predicate dataflow, and conditional-add equation. Its explicit memory-input
mode represents exact indexed reads only as symbolic leaves; it does not grant
speculation or reordering permission, so branch-jam still requires the existing
alias, affine-dependence, domain, LCSSA-like output, and pressure proofs. The
standalone conditional-region module and the branch-jam CFG/predicate matcher
are removed.

All 23 branch-jam and 14 branchless focused tests and the complete Rust suite
pass. All 60 performance inputs pass verifier-enabled compilation. Relative to
the direct baseline, all 60 final assemblies are byte-identical; the three
`matmul*` factor-four rewrites and the `crc*`/`huffman-*` branchless rewrites
remain admitted. Production Rust falls from `49,435` to `49,425` `cloc` code
lines.

## Machine Operand Role Ownership

The long-range baseline remains `regional/main@8aa3a3e`; the direct baseline
is `e947922 refactor(mir): unify conditional scalar regions`.

Machine liveness, spill rewriting, and the physical producer combiner each
carried a separate opcode-to-use/def table. Besides duplicating the target
contract, the spill copy allocated a role vector for every visited
instruction. `OperandProfile` and `PseudoOpcode` now own one indexed operand
role query, and `MachineInst` exposes it as an allocation-free iterator.
Implicit call effects remain explicit on each instruction, while producer
foldability remains a separate combiner policy.

The shared table also removes two conservative inconsistencies: CSR register
uses are attached to operand two rather than the CSR immediate, and physical
liveness/counting sees definitions from every valid RV operand profile rather
than only opcodes accepted by producer folding. Focused irregular-form tests,
the complete Rust suite, and verifier-enabled compilation of all 60 performance
inputs pass. Relative to the direct baseline, all 60 final assemblies are
byte-identical. Production Rust falls from `49,425` to `49,290` `cloc` code
lines.

## Machine Def/Use Fact Ownership

The long-range baseline remains `regional/main@8aa3a3e`; the direct baseline
is `f4bf5cc refactor(machine): centralize operand roles`.

Loop-cursor elimination and Machine LICM previously built identical virtual
register definition/use location tables, spill rewriting built a third
count-and-unique-definition variant, and producer-copy folding scanned the
function twice more for separate counts. Liveness now owns one location-based
summary. All four consumers derive counts, unique definitions, and instruction
lookups from that same fact. Loop-cursor discovery also consumes
`MachineCfgFacts`; its CFG-preserving rewrite reuses one predecessor map rather
than rebuilding it for every self-loop.

The complete Rust suite and verifier-enabled compilation of all 60 performance
inputs pass. Relative to the direct baseline, all 60 final assemblies are
byte-identical. Production Rust falls from `49,290` to `49,207` `cloc` code
lines.

## MIR Operand Traversal Ownership

The long-range baseline remains `regional/main@8aa3a3e`; the direct baseline
is `c00be8b refactor(machine): share virtual register facts`.

Load/store forwarding previously duplicated MIR recursion over rvalues,
projected places, call arguments, destinations, and return operands. It now
uses the evaluation-order-preserving mutable visitors in `mir::core::visit`;
the pass retains only its MemorySSA-keyed replacement rule and cache
invalidation policy.

The focused load/store-forwarding tests and complete Rust suite pass.
Verifier-enabled compilation of all 60 performance inputs also passes, and
all final assemblies are byte-identical to the direct baseline. Production
Rust falls from `49,207` to `49,165` `cloc` code lines.

## MIR Clone/Remap Ownership

The long-range baseline remains `regional/main@8aa3a3e`; the direct baseline
is `8619204 refactor(mir): share operand traversal`.

Inlining and tail-recursion elimination previously duplicated terminator and
local-remapping recursion around the existing shared place, operand, rvalue,
and statement remappers. `mir::core::remap` now owns complete terminator
cloning, including local references, call destinations, returns, and every CFG
target. Both transforms only provide their local/block mapping policies.

Focused inlining and tail-recursion tests and the complete Rust suite pass.
Verifier-enabled compilation of all 60 performance inputs also passes, and
all final assemblies are byte-identical to the direct baseline. Production
Rust falls from `49,165` to `49,113` `cloc` code lines.

## Retired Zero-Yield Spill Forwarding

The long-range baseline remains `regional/main@8aa3a3e`; the direct baseline
is `ebb4a68 refactor(mir): share terminator remapping`.

The post-allocation adjacent spill-store/reload forwarder ran a physical
liveness analysis and two instruction scans after every allocation. Aggregated
machine statistics across all 60 performance inputs reported zero forwarded
reloads and zero dead stores, so the pass had no performance-code effect on the
admission suite. The pass, its diagnostics, exports, and dedicated tests are
removed; spill rewriting, call-boundary splitting, and rematerialization remain
unchanged.

The complete Rust suite, Docker functional `100/100`, and Docker h_functional
`40/40` pass. Verifier-enabled compilation of all 60 performance inputs also
passes, and all final assemblies are byte-identical to the direct baseline.
Production Rust falls from `49,113` to `48,979` `cloc` code lines.

## Retired Unused Call-Boundary Splitting

The long-range baseline remains `regional/main@8aa3a3e`; the direct baseline
is `088184c refactor(machine): retire unused spill forwarding`.

Across all 60 performance inputs GreedyRA reports no spilled interval, rewrite
round, or call-split candidate. The speculative call-boundary splitter,
rollback transaction, reject taxonomy, and associated statistics therefore
had a measured performance-code upper bound of zero on the admission suite.
They are removed while the general spill rewrite remains intact: a real
allocation failure still receives frame slots and explicit reload/store
rewriting.

The complete Rust suite, Docker functional `100/100`, and Docker h_functional
`40/40` pass. Verifier-enabled compilation of all 60 performance inputs also
passes, and all final assemblies are byte-identical to the direct baseline.
Production Rust falls from `48,979` to `48,563` `cloc` code lines.

## Retired Unused Spill Rematerialization

The long-range baseline remains `regional/main@8aa3a3e`; the direct baseline
is `b95c6a5 refactor(machine): retire unused call splitting`.

GreedyRA reports no spilled interval, rewrite round, or rematerialized
instruction across all 60 performance inputs. The spill rewriter therefore no
longer builds whole-function def-use summaries to recognize constants,
addresses, and predicate expressions for rematerialization. Its general
correctness path remains intact: every actual spill receives a frame slot and
is rewritten with explicit reloads and stores.

The focused cross-block spill test and complete Rust suite pass, as do Docker
functional `100/100` and h_functional `40/40`. Verifier-enabled compilation of
all 60 performance inputs also passes, and all final assemblies are
byte-identical to the direct baseline. Production Rust falls from `48,563` to
`48,280` `cloc` code lines.

## Global Validation Matrix

Run these before claiming any stage complete:

```sh
cargo fmt --check
cargo test
```

For behavior-sensitive backend or loop changes, also run:

```sh
compiler Test_Cases/RISCV-1/crypto-1.sy -S -o /tmp/crypto-1.s -O1
compiler Test_Cases/RISCV-1/if-combine3.sy -S -o /tmp/if-combine3.s -O1
```

When Docker is available, use it as authoritative correctness:

```sh
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/functional temp_result/docker-functional-hotspot
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/h_functional temp_result/docker-hfunctional-hotspot
```

For performance stages, compare against the current GCC-O3 hotspot baseline and record both runtime score and static mix:

```sh
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh bench Test_Cases/performance temp_result/docker-bench-hotspot/perf
scripts/perf-dashboard.py temp_result/docker-bench-hotspot/perf/gcc-O3/summary.tsv
scripts/bench-hotspots.sh --limit 30 temp_result/docker-bench-hotspot/perf/gcc-O3/summary.tsv
```

## Milestone Targets

First milestone targets:

- GCC-O3 performance geomean improves from `93.63` to at least `98.00`.
- `03_sort` family improves from about `75.47` to at least `85`.
- `huffman` family improves from about `78.29` to at least `88`.
- `knapsack` family improves from about `81.45` to at least `88`.
- `h_functional/29_long_line` improves from about `54` to at least `70`.

Do not accept a stage only because one case improves. A stage is successful when correctness holds, family-level results improve or remain neutral, and any regressions are explained by concrete counters.

## Execution Order

- [ ] Stage 0: Measurement harness.
- [ ] Stage 1: Scalar, boolean, and bit canonicalization.
- [ ] Stage 2: Inlining and constant-argument specialization.
- [ ] Stage 3: SCEV and address strength reduction.
- [ ] Stage 4: MemorySSA-backed redundancy elimination.
- [ ] Stage 5: Correlated branch and range cleanup.
- [ ] Stage 6: Backend pressure and scheduling.

This order is intentional: earlier stages expose simpler IR and reduce noise; later loop, memory, branch, and backend passes then operate on a smaller and more analyzable program.
