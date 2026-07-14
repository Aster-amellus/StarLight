# BOOM v3 Aggressive Performance Optimization Program Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:executing-plans` to execute this plan task-by-task. Use `superpowers:subagent-driven-development` only when the user explicitly authorizes subagent work.

**Goal:** Raise StarLight `-O1` performance from the historical GCC-O3 score near 93 toward at least 110 by removing proven hot RV64GC work on BOOM v3, while preserving SysY semantics, the canonical compiler route, and bounded validation.

**Architecture:** Execute independent vertical optimization slices. Each slice starts with an Optimization Admission Report, freezes exactly three evidence samples, changes one causal mechanism, proves the final assembly effect, and either keeps or aborts the candidate before the next slice. Legality stays inside compiler analyses; project-wide profitability and BOOM v3 calibration stay outside the compiler.

**Tech Stack:** Rust 1.85, StarLight CFG MIR and scalar SSA, LIR, RV64GC Machine IR, GreedyRA, existing shell/Docker benchmark harness, BOOM v3 FPGA as the final performance target.

## Global Constraints

- Do not add a compiler-wide `cost_model.rs`.
- Do not make compiler behavior depend on benchmark, source file, source text, or ordinary function names.
- Do not add third-party crates, workspace members, alternate pipelines, or fallback backends.
- Preserve the public CLI and all additive diagnostic behavior.
- Every behavior-changing optimization gets exactly one positive, one legality-negative, and one pressure/edge sample.
- Unknown alias, effects, overflow, loop shape, dependence, ABI, or physical-register facts reject the transform.
- Every non-obvious rewrite gets a `// PERF:` comment naming saved hot work, added cost, and legality facts.
- Use QEMU/Docker only as an iteration signal. Use BOOM v3 measurements for the final performance claim.
- Do not run a full functional or performance set during the edit loop. Escalate once after focused evidence passes.
- Do not stage or commit without explicit user authorization.

---

## 1. Program Target and Checkpoints

The historical 60-case GCC-O3 geometric-mean score is approximately `93.02`. Reaching `110` requires the candidate runtime geometric mean to be no more than:

    93.02 / 110 = 0.8456

of the current runtime, a reduction of approximately `15.4%`. This is a program target, not an in-compiler model.

Historical hotspot probes nominate the work but are not valid admission baselines because `temp_result/` is currently empty:

| Probe | Historical score | Runtime reduction needed to reach 110 | Named hot cost |
| --- | ---: | ---: | --- |
| `03_sort1` | 71.75 | 34.8% | repeated helper work and missed constant exposure |
| `huffman-01` | 79.08 | 28.1% | global/address load-store traffic and call barriers |
| `knapsack_naive-1` | 79.58 | 27.7% | unconditional frame setup/save/restore on base cases |
| `many_mat_cal-2` | 83.63 | 24.0% | repeated nested-loop row-address construction |

Program checkpoints:

| Checkpoint | Included work | Required cumulative runtime factor | Approximate score if reached |
| --- | --- | ---: | ---: |
| A | correctness, early call CSE, constant-aware inlining, memory/global cleanup | at most 0.90 | 103.4 |
| B | nested address recurrence and shrink wrapping | at most 0.87 | 106.9 |
| C | scheduler/layout and admitted advanced loop transforms | at most 0.845 | 110.1 |

If a checkpoint is reached early, stop adding transformations and run the final integration gate. Do not continue merely to accumulate pass names.

## 2. Dependency Order

    P0 SSA verifier/SCCP correctness
      |
      +-- P1 early PureCallCse
      |     |
      |     +-- P2 constant-aware inlining
      |             |
      |             +-- optional bounded specialization
      |
      +-- P3 loop canonical form
      |     |
      |     +-- P4 shared function effects
      |     |      |
      |     |      +-- call-aware global/load motion
      |     |      +-- loop scalar memory promotion
      |     |
      |     +-- P5 nested row-base/address recurrence
      |
      +-- P6 Machine shrink wrapping
      |
      +-- P7 pre-RA scheduling and block placement
      |
      +-- P8 derived affine SCEV and direction dependence
             |
             +-- loop interchange
             +-- runtime alias versioning
             +-- unroll-and-jam
             +-- tiling

P1, P6, and the diagnostic part of P5 are independent after P0. P4 depends on P3 only for transforms that need dedicated exits. P8 must not start before the simpler P5 route is exhausted.

### 2.1 File responsibility map

| Responsibility | Existing owner | Planned focused addition |
| --- | --- | --- |
| MIR O1 phase order | `src/mir/passes/pipeline.rs` | early call-CSE placement only |
| MIR cloning/inlining | `src/mir/passes/ipo/inlining.rs` | constant-exposure candidate query; shared clone helper only if specialization is admitted |
| Scalar SSA SCCP | `src/mir/ssa/passes.rs` | repair the proven phi/definition invariant |
| Loop canonical form | `src/mir/passes/loop_simplify.rs` | unique latch and dedicated exits |
| Program call effects | private duplicated logic | new `src/mir/analysis/function_effects.rs` |
| Readonly global hoist | `src/mir/passes/loop_global.rs` | call-effect-aware strictification |
| Read-write loop scalar promotion | no current owner | new `src/mir/passes/loop/memory_promotion.rs` only after admission |
| Memory reaching definitions | `src/mir/analysis/memory_ssa.rs` | MemoryPhi identity only if required by the consumer |
| Loop address recurrence | existing LSR modules | strictify exactly one of LICM, LSR, or LIR address hoist after diagnosis |
| Machine frame layout/emission | `frame.rs` and `emit.rs` | explicit shrink-wrap plan |
| Machine scheduling | `schedule.rs` | pre-RA DAG scheduling; retain post-RA cleanup initially |
| Advanced affine/dependence | `scev.rs`, `loop_access.rs`, `dependence.rs` | derived affine facts and direction vectors before any loop permutation |

## 3. Standard Optimization Slice Protocol

Every P1-P8 behavior change follows the same protocol.

### Task 3.1: Preserve and identify the compiler

**Files:** no source changes.

- [ ] Run `git status --short --branch` and preserve unrelated changes.
- [ ] Record `git rev-parse HEAD`.
- [ ] Run `cargo build --release` once.
- [ ] Record `sha256sum target/release/compiler` in the experiment report.
- [ ] Select the exact phase artifact root from this table and create only that directory:

| Phase | Artifact root |
| --- | --- |
| P0 | `temp_result/boomv3-roadmap/p0-sccp/` |
| P1 | `temp_result/boomv3-roadmap/p1-early-call-cse/` |
| P2 | `temp_result/boomv3-roadmap/p2-constant-aware-inline/` |
| P3 | `temp_result/boomv3-roadmap/p3-loop-form/` |
| P4 | `temp_result/boomv3-roadmap/p4-loop-memory/` |
| P5 | `temp_result/boomv3-roadmap/p5-nested-address/` |
| P6 | `temp_result/boomv3-roadmap/p6-shrink-wrap/` |
| P7 | `temp_result/boomv3-roadmap/p7-machine-schedule/` |
| P8 | `temp_result/boomv3-roadmap/p8-loop-transform/` |

Expected result: revision, binary identity, flags, and artifact root are recorded before any behavior edit.

### Task 3.2: Freeze exactly three samples

- [ ] Record one positive sample that must change.
- [ ] Record one legality-negative sample that differs in one dangerous precondition.
- [ ] Record one pressure/edge sample that tests growth, live ranges, calls, aliases, or unusual exits.
- [ ] Record warmups, repetitions, runner, and baseline spread.
- [ ] Do not replace a frozen sample after seeing candidate results.

### Task 3.3: Complete the eight-field admission report

Write `admission.md` inside the exact phase artifact root selected in Task 3.1, with:

1. target metric;
2. exact baseline command/result;
3. hot-path evidence;
4. external final-assembly cost delta;
5. expected upper bound;
6. correctness risks and proof facts;
7. bounded benchmark protocol;
8. abort condition.

Admission is `ADMITTED` only if the final assembly contains the named cost, the responsible compiler path is proven, and the optimistic whole-program upper bound exceeds measured noise.

### Task 3.4: Execute one causal iteration

- [ ] Add the focused failing test first.
- [ ] Run only the exact test and confirm the intended RED result.
- [ ] Implement one analysis or transform mechanism.
- [ ] Run the exact test until GREEN.
- [ ] Compile the three frozen samples with the relevant verifier and pass stats.
- [ ] Confirm the final assembly removes the admitted cost without adding offsetting spills, frame references, calls, branches, or excessive code.
- [ ] Run the targeted runtime subset only after the assembly mechanism is visible.

### Task 3.5: Decide

- [ ] Keep when correctness passes, the assembly mechanism survives lowering/RA, and runtime exceeds noise.
- [ ] Revise once when one identified downstream cost offsets an otherwise visible mechanism.
- [ ] Abort after two focused iterations, unchanged final assembly, incomplete legality, pressure regression, or runtime within noise.

Suggested logical commit boundary: one analysis migration or one behavior-changing mechanism plus its focused tests. Do not create the commit unless the user authorizes it.

---

## 4. Phase P0 — Restore SSA Optimization Trust

**Outcome:** `huffman-01` passes `--verify-ssa-each`, and SCCP cannot remove a value definition still required by a phi incoming.

**Files:**

- Modify: `src/mir/ssa/passes.rs:270-288`
- Inspect: `src/mir/ssa/verify.rs`
- Inspect: `src/mir/ssa/analysis.rs`
- Test: `tests/ssa.rs`

**Frozen samples:**

- Positive: minimized phi/SCCP reproducer derived from `huffman-01`.
- Legality-negative: existing `optimized_ssa_sccp_ignores_unexecuted_loop_backedge_phi`.
- Edge: `Test_Cases/performance/huffman-01.sy` through the complete optimized route.

### Task P0.1: Reproduce and reduce

- [ ] Run:

      target/release/compiler Test_Cases/performance/huffman-01.sy \
        --emit-ssa -o temp_result/boomv3-roadmap/p0-sccp/huffman-01.ssa \
        -O1 --verify-ssa-each --print-pass-stats

- [ ] Confirm the failure occurs after `ssa-sccp` and record the function, block, missing value, defining instruction, and all phi incoming uses.
- [ ] Remove unrelated source functions/statements until the same verifier error remains.
- [ ] Encode the reduced shape as `optimized_ssa_sccp_preserves_phi_incoming_definition` in `tests/ssa.rs`.

Expected RED: the exact test fails with an undefined SSA value after SCCP, not during parsing or SSA construction.

### Task P0.2: Classify the defect before changing code

- [ ] If SCCP marks an executable edge incorrectly, fix solver edge executability.
- [ ] If CFG cleanup removes an edge but leaves its phi incoming, repair phi incoming removal at the CFG mutation.
- [ ] If replacement deletes a constant definition before all phi uses are rewritten, preserve the defining statement until phi rewriting completes or rewrite the phi incoming first.
- [ ] Do not weaken the verifier and do not accept undefined values in unreachable blocks.

### Task P0.3: Validate

- [ ] Run:

      cargo test --test ssa optimized_ssa_sccp_preserves_phi_incoming_definition -- --exact
      cargo test --test ssa optimized_ssa_sccp_ignores_unexecuted_loop_backedge_phi -- --exact

- [ ] Re-run the `huffman-01` command from P0.1 and require verifier success.
- [ ] Run `cargo test --test ssa`.

Acceptance: correctness only; no performance claim.

Abort: if the failure cannot be reduced or the responsible mutation is not proven.

---

## 5. Phase P1 — Run Pure-Call CSE Before Inlining

**Outcome:** repeated identical pure helper calls are removed before their bodies are cloned.

**Files:**

- Modify: `src/mir/passes/pipeline.rs:30-49`
- Inspect and modify only if proven necessary: `src/mir/passes/ipo/pure_call_cse.rs`
- Test: `tests/mir_passes.rs`

**Frozen samples:**

- Positive: `Test_Cases/performance/03_sort1.sy`.
- Legality-negative: existing `pure_call_cse_keeps_call_after_argument_redefinition`.
- Pressure/edge: `Test_Cases/performance/huffman-01.sy`.

### Task P1.1: Admission localization

- [ ] Emit `03_sort1` MIR before and after the existing `pure-call-cse`.
- [ ] Count identical `getNumPos`-shape calls before the first `small-function-inlining` pass.
- [ ] Use `STARLIGHT_MIR_MAX_PASSES` to prove that inlining expands the duplicate work before the current call CSE runs.
- [ ] Record final assembly calls, `divw/remw`, branches, static bytes, and RA spill/reload stats.

Admission requires at least one identical pure call that is still present before inlining and duplicated or expanded afterward.

### Task P1.2: Test pipeline order

- [ ] Add `o1_runs_pure_call_cse_before_first_small_function_inlining` to `tests/mir_passes.rs`.
- [ ] Assert that the first `pure-call-cse` index is less than the first `small-function-inlining` index and that a late `pure-call-cse` still exists.
- [ ] Run the exact test and confirm RED.

### Task P1.3: Minimal pipeline change

- [ ] Insert one `PureCallCse` at the start of `ipo_cleanup()`.
- [ ] Preserve the late call-CSE invocation and stable pass name.
- [ ] Do not change CSE candidate discovery in this iteration.
- [ ] Run the exact order test and both existing pure-call CSE tests.

### Task P1.4: Mechanism and performance gate

- [ ] Compile all three frozen samples with `--verify-each --print-pass-stats`.
- [ ] Require fewer expanded helper operations or calls in `03_sort1` final assembly.
- [ ] Require no code-size increase on `huffman-01`.
- [ ] Run only:

      BENCH_CASES="03_sort1 huffman-01" \
      RUNS=5 BENCH_ITERATIONS=3 BENCH_WARMUP_RUNS=1 \
      STARLIGHT_DOCKER_BUILD=0 \
      scripts/docker-test.sh bench Test_Cases/performance \
      temp_result/boomv3-roadmap/p1-early-call-cse/candidate

Acceptance target: `03_sort1` improves beyond its measured baseline spread; the transfer case does not regress beyond noise.

Abort: final assembly is unchanged, or the helper is not pure under current MIR semantics.

---

## 6. Phase P2 — Constant-Aware Inlining Before New Specialization

**Outcome:** constant call arguments expose existing CFG folding and RV64GC constant div/rem lowering without uncontrolled cloning.

**Files:**

- Modify first: `src/mir/passes/ipo/inlining.rs`
- Modify pipeline cleanup only if evidence requires it: `src/mir/passes/pipeline.rs`
- Optional new pass after a separate admission: `src/mir/passes/ipo/function_specialization.rs`
- Optional export: `src/mir/passes/lib.rs`
- Test: `tests/mir_passes.rs`
- Backend transfer test: `tests/mir_riscv.rs`

**Frozen samples:**

- Positive: `Test_Cases/performance/03_sort1.sy`.
- Legality-negative: new `constant_aware_inlining_rejects_recursive_large_callee`.
- Pressure/edge: `Test_Cases/performance/huffman-01.sy`.

### Task P2.1: Prove the remaining missed opportunity

- [ ] After P1, record residual call sites and final `divw/remw` in `03_sort1`.
- [ ] Confirm whether the callee is rejected by `inline_call_is_profitable` or is inlined but not simplified.
- [ ] If it is already inlined and the constant reaches Machine lowering, abort P2 and diagnose downstream cleanup instead.
- [ ] If constant arguments do not affect a branch, division, remainder, index, or loop bound, reject admission.

### Task P2.2: Strictify existing inlining

- [ ] Change inline profitability to inspect call arguments as well as caller/callee size.
- [ ] Recognize only scalar constants that reach a branch discriminator, constant divisor/remainder, index expression, or loop bound through bounded copy chains.
- [ ] Reuse the existing recursion detection and caller size budgets:
  - `MAX_INLINE_BLOCKS = 64`;
  - `MAX_INLINE_STATEMENTS = 640`;
  - `MAX_CALLER_BLOCKS_AFTER_INLINE = 128`;
  - `MAX_CALLER_STATEMENTS_AFTER_INLINE = 1600`.
- [ ] Do not increase these limits in the first iteration.
- [ ] Add counters for `constant_exposure_candidates`, `constant_exposure_inlined`, `rejected_recursive`, and `rejected_growth_budget`.

### Task P2.3: Cleanup ordering

- [ ] Verify that existing parameter assignments receive constants after `inline_call`.
- [ ] Run existing scalar canonicalization, constant folding, CFG simplification, and DCE; change order only if the dump proves a required cleanup runs too late.
- [ ] Do not add duplicate constant-div/rem lowering: `tests/mir_riscv.rs` already covers signed power-of-two lowering.

### Task P2.4: Optional bounded function specialization

Start this task only if constant-aware inlining remains blocked because the unspecialized callee exceeds the existing growth limit but a simplified specialization would fit.

- [ ] Create `FunctionSpecialization` as a distinct IPO pass.
- [ ] Key a specialization by callee symbol and the ordered vector of scalar constant arguments.
- [ ] Reject recursive call-graph members, external functions, array/object parameters, address-sensitive parameter uses, and more than two specializations per callee.
- [ ] Reuse existing MIR clone/remap logic; extract only the shared clone helper rather than introducing a second cloning implementation.
- [ ] Run simplification on the clone before deciding whether to inline it.
- [ ] Delete unreachable specialized clones through existing function DCE.

### Task P2.5: Validate

- [ ] Run focused inliner and signed div/rem tests.
- [ ] Require the positive sample to remove calls or `divw/remw` in final assembly.
- [ ] Require the pressure sample to stay within existing caller block/statement limits and add no spill/reload.
- [ ] Require family runtime improvement beyond noise.

Expected reach: `03_sort*` first, with a possible 1-3% global contribution.

Abort: constant exposure exists only in MIR but does not survive to final assembly, or code growth/pressure offsets the saved work.

---

## 7. Phase P3 — Canonical Loop Form Needed by Memory and Nest Transforms

**Outcome:** supported loops have one preheader, one latch, and dedicated exits; unsupported CFGs reject explicitly.

**Files:**

- Modify: `src/mir/passes/loop_simplify.rs`
- Modify helper only if shared: `src/mir/core/loop_shape.rs`
- Test: `tests/mir_passes.rs`
- Verify: `src/mir/verify.rs`

**Frozen samples:**

- Positive: new MIR test `loop_simplify_creates_unique_latch_and_dedicated_exits`.
- Legality-negative: new `loop_simplify_rejects_irreducible_reentry`.
- Pressure/edge: new `loop_simplify_splits_multiple_exits_without_changing_zero_trip_path`.

### Task P3.1: Unique latch

- [ ] Build a MIR function with two backedges to one loop header.
- [ ] Confirm current `LoopSimplify` leaves both backedges.
- [ ] Insert one latch block that all supported backedges target.
- [ ] Make the latch branch to the original header.
- [ ] Reject irreducible overlaps or edges whose phi/value semantics cannot be repaired at MIR.
- [ ] Invalidate CFG, dominator, loop, loop-nest, SCEV, loop-access, range, alias-dependent memory analyses conservatively.

### Task P3.2: Dedicated exits

- [ ] Build a loop exit whose target also has an outside predecessor.
- [ ] Split only loop-to-exit edges through dedicated blocks.
- [ ] Preserve zero-trip behavior and terminator operands.
- [ ] Recompute loop facts after each structural rewrite rather than mutating from stale loop information.

### Task P3.3: Verification and counters

- [ ] Add counters `created_preheaders`, `created_latches`, `split_exit_edges`, and `rejected_irreducible`.
- [ ] Add or extend a loop-form verifier helper used by consuming passes.
- [ ] Run exact tests, `cargo test --test mir_passes loop_simplify`, and one `--verify-mir-each` sample.

No standalone runtime claim is required, but this change is retained only if P4 or P5 consumes the form or an existing pass measurably benefits.

---

## 8. Phase P4 — Shared Function Effects and Loop Memory Promotion

**Outcome:** hot loop state remains in scalar locals/registers across iterations when exact memory and call effects prove it safe.

**Files:**

- Create: `src/mir/analysis/function_effects.rs`
- Modify: `src/mir/analysis/lib.rs`
- Modify/migrate: `src/mir/passes/ipo/pure_call_cse.rs`
- Modify/migrate: `src/mir/passes/loop_overwrite.rs`
- Modify: `src/mir/passes/loop_global.rs`
- Modify if admitted: `src/mir/analysis/memory_ssa.rs`
- Create if existing global-hoist invariant is insufficient: `src/mir/passes/loop/memory_promotion.rs`
- Modify export/order if a new pass is required: `src/mir/passes/lib.rs`, `src/mir/passes/loop_group.rs`
- Test: `tests/mir_analysis.rs`, `tests/mir_passes.rs`

**Frozen samples:**

- Positive: `Test_Cases/performance/huffman-01.sy`.
- Legality-negative: new `loop_memory_promotion_rejects_unknown_call_clobber`.
- Pressure/edge: new `loop_memory_promotion_repairs_all_dedicated_exits`.

### Task P4.1: Shared semantic effects analysis

Define a conservative effect lattice:

    NoAccess < Ref
    NoAccess < Mod
    Ref and Mod join to ModRef

Lock the initial interfaces as:

    pub enum MemoryEffect {
        NoAccess,
        Ref,
        Mod,
        ModRef,
    }

    pub struct FunctionEffects {
        pub globals: BTreeMap<SymbolId, MemoryEffect>,
        pub unknown: MemoryEffect,
        pub observable: bool,
        pub unknown_external_call: bool,
    }

    pub struct FunctionEffectSummary {
        by_function: BTreeMap<SymbolId, FunctionEffects>,
    }

`pub fn FunctionEffectSummary::analyze(program: &MirProgram) -> Self` computes the fixed point, and `pub fn effects(&self, symbol: SymbolId) -> Option<&FunctionEffects>` is the read-only consumer interface. `FunctionEffects` records:

- exact scalar globals read and written;
- whether unknown memory is read or written;
- whether externally observable I/O occurs;
- whether an unknown/external call occurs.

Implementation steps:

- [ ] Infer direct statement effects.
- [ ] Propagate internal call effects to a fixed point over the direct-call graph.
- [ ] Treat pointer/dereference writes as unknown writes until parameter effects are proven.
- [ ] Classify SysY runtime functions from their compiler-installed ABI semantics, not ordinary source function names.
- [ ] Unknown external functions become observable `ModRef`.
- [ ] Add tests for pure, readonly, exact-global-write, pointer-write, recursive fixed-point, and unknown external calls.

This is a legality analysis, not a profitability model.

### Task P4.2: Behavior-preserving migration

- [ ] Replace `pure_function_symbols` with queries over `FunctionEffects`.
- [ ] Replace the private coarse `FunctionEffects { may_write_or_observe }` in `loop_overwrite.rs`.
- [ ] Preserve existing positive and negative behavior before enabling new candidates.
- [ ] Keep this as a reviewable analysis/migration change separate from behavior-changing motion.

### Task P4.3: Call-aware strictification of existing loop passes

- [ ] Change `LoopGlobalValueHoist` and invariant-load materialization to reject only calls that may modify or observe the candidate memory key.
- [ ] Continue rejecting unknown effects.
- [ ] Add per-reason counters: `rejected_unknown_call`, `rejected_call_modifies_key`, `accepted_readonly_call`.
- [ ] Require a final-assembly load/address reduction before targeted runtime.

### Task P4.4: MemoryPhi precision

Start only if the positive loop still loses exact reaching definitions at the loop header.

- [ ] Add `pub struct MemoryPhiId(u32)` and a stable `ReachingMemoryDef::Phi(MemoryPhiId)` identity per supported `(block, MemoryKey)` join.
- [ ] Preserve separate unknown-memory and exact-key versions.
- [ ] Replace the existing test `memory_ssa_joins_distinct_reaching_defs_to_unknown` with assertions that exact-key joins produce a MemoryPhi while unknown aliases remain unknown.
- [ ] Add a clobber-walker query that follows exact defs and phis without assuming equality of different incoming values.
- [ ] Do not enable load PRE in this task.

### Task P4.5: Loop scalar memory promotion

Add a new pass only because read-write loop promotion has a distinct invariant from readonly global hoisting.

Candidate:

- exact scalar `MemoryKey`;
- one canonical loop;
- repeated reads/writes inside the loop;
- no unknown or may-alias clobber;
- all calls proven not to observe or modify the key;
- all exits dedicated.

Rewrite:

    preheader: temp = load key
    loop:      reads/writes of key become reads/writes of temp
    exit:      store temp to key when the loop may have written it

- [ ] Preserve zero-trip behavior by keeping the preheader load legal and only sinking stores from executed writes.
- [ ] Insert one write-back on every dedicated exit reached after a write.
- [ ] Reject early returns, reentry, address observation, or exit paths not represented by the canonical form.
- [ ] Cap promoted keys per loop at the smallest value supported by the pressure sample; begin with one key.
- [ ] Run copy propagation, DSE, and CFG cleanup after promotion.

### Task P4.6: Validate

- [ ] Require `huffman-01` hot loops to remove at least one repeated per-iteration `la/lw/sw` chain.
- [ ] Require no new spill/reload or extra loop branch.
- [ ] Run only `huffman-01` and one same-shape transfer case before any broad suite.
- [ ] Accept only above-noise runtime improvement.

Expected reach: 10-25% on the affected Huffman shape, approximately 2-4% global if the shape transfers.

---

## 9. Phase P5 — Nested Row-Base and Address Recurrences

**Outcome:** inner matrix loops update a pointer/offset recurrence instead of rebuilding a row address every iteration.

**Files selected by diagnosis, not all at once:**

- MIR LICM route: `src/mir/passes/licm.rs`
- MIR recurrence route: `src/mir/passes/loop/address_strength_reduction.rs` and its `candidate.rs`, `legality.rs`, `rewrite.rs`
- Analysis route: `src/mir/analysis/scev.rs`, `src/mir/analysis/loop_access.rs`
- LIR preservation route: `src/lir/passes/address_hoist.rs`
- Pipeline: `src/mir/passes/loop_group.rs`
- Test: `tests/mir_analysis.rs`, `tests/mir_passes.rs`, or `tests/lir.rs` according to the responsible layer

**Frozen samples:**

- Positive: `Test_Cases/performance/many_mat_cal-2.sy`.
- Legality-negative: new `loop_reduce_rejects_nested_may_alias_write`.
- Pressure/edge: `Test_Cases/performance/conv2d-1.sy`.

### Task P5.1: Choose exactly one responsible layer

- [ ] Dump optimized MIR, SSA, LIR, Machine, and final assembly for `many_mat_cal-2`.
- [ ] Mark the row-base expression and its recomputation point in each representation.
- [ ] Choose one route:
  - Route A: MIR has an invariant row base inside the inner loop; strictify LICM.
  - Route B: MIR keeps one affine multi-IV address; strictify LoopStrengthReduce.
  - Route C: MIR is good but LIR reconstructs the address; strictify LIR address hoisting.
- [ ] Reject admission if the same cost is not visible in final assembly.
- [ ] Do not modify two routes in one causal iteration.

### Task P5.2A: LICM route

- [ ] Recognize address-producing scalar statements whose operands are invariant in the current inner loop, including parent-loop IVs.
- [ ] Require the definition to dominate every use and the preheader insertion point.
- [ ] Hoist only pure address arithmetic; do not move memory operations.
- [ ] Verify live-out and zero-trip behavior.

### Task P5.2B: Hierarchical LSR route

Decompose:

    address = base
            + parent_iv * row_stride
            + current_iv * element_stride
            + constant

- [ ] Seed `base + parent_iv * row_stride + constant` in the inner preheader.
- [ ] Create one current-loop cursor.
- [ ] Increment it by `element_stride * current_iv_step` in the latch.
- [ ] Rewrite only accesses dominated by the seed and before unsupported IV updates.
- [ ] Preserve memory order; dependence facts prove legality only when a rewrite would share or reorder addresses.
- [ ] Remove the blanket non-innermost rejection only for candidates whose varying term belongs to the current loop and whose remaining terms are invariant in it.

### Task P5.2C: LIR route

- [ ] Extend the existing dominated row-base reuse, not a second address pass.
- [ ] Kill reuse on any base/index redefinition, call, unknown memory-sensitive operand change, or non-dominated path.
- [ ] Require at least two dynamic uses and no pressure increase in the edge sample.

### Task P5.3: Validate

- [ ] Require the positive inner loop to remove repeated row-base `la/slli/add` work.
- [ ] Require no new frame references or spill/reload.
- [ ] Check `loop-reduce` rejection counters; the positive must no longer be rejected solely as `non_innermost`.
- [ ] Run targeted `many_mat_cal-2` and `conv2d-1` runtime only after assembly changes.

Expected reach: 10-20% on affected matrix kernels, approximately 3-6% global.

Abort: pressure creates spill traffic, the address chain is outside the hot loop, or two routes are needed simultaneously to expose any final change.

---

## 10. Phase P6 — Machine Shrink Wrapping for Early Returns

**Outcome:** an unframed early-return path executes before stack allocation and callee-save stores; framed paths retain exact ABI behavior.

**Files:**

- Modify: `src/codegen/riscv/machine/frame.rs`
- Modify: `src/codegen/riscv/machine/ir.rs` only if frame-plan metadata must be retained
- Modify: `src/codegen/riscv/machine/emit.rs`
- Modify pipeline placement: `src/codegen/riscv/lib.rs`
- Modify verifier if metadata is stored: `src/codegen/riscv/machine/verify.rs`
- Export: `src/codegen/riscv/machine.rs`
- Test: `tests/mir_riscv.rs`

**Frozen samples:**

- Positive: `Test_Cases/performance/knapsack_naive-1.sy`.
- Legality-negative: new `machine_shrink_wrap_rejects_reconverging_frame_region`.
- Pressure/edge: new `machine_shrink_wrap_restores_large_frame_on_every_framed_return`.

### Task P6.1: Analyze frame-required sites after physical assignment

Define `MachineFramePlan`:

    pub enum MachineFramePlan {
        Entry,
        ShrinkWrapped {
            prologue_block: MachineBlockId,
            framed_blocks: BTreeSet<MachineBlockId>,
            direct_return_blocks: BTreeSet<MachineBlockId>,
        },
    }

`pub fn plan_machine_frame(function: &MachineFunction, saved_regs: &[PhysReg]) -> MachineFramePlan` is computed only after physical assignments are applied. The plan is passed explicitly to emission unless storing it in `MachineFunction` is proven to remove duplication without creating stale metadata.

- [ ] Treat calls, frame-object accesses, spill pseudos, outgoing stack arguments, frame-pointer use, and any callee-saved physical register access as frame-required.
- [ ] Compute Machine CFG and dominators after physical assignments.
- [ ] Find one block that dominates every frame-required site.
- [ ] Require that block not be the entry.
- [ ] Reject an edge from a framed block to an unframed block unless it is a classified direct return.
- [ ] Reject reentry, multiple incomparable frame regions, unknown implicit-register effects, and paths that touch `sp`/`s0` before the prologue.

### Task P6.2: Emit from the plan

- [ ] For `Entry`, preserve byte-for-byte current prologue/epilogue behavior.
- [ ] For `ShrinkWrapped`, emit the function and entry block before any prologue.
- [ ] Emit the prologue immediately after the `prologue_block` label.
- [ ] Emit direct `ret` in unframed return blocks.
- [ ] Route framed returns to the existing epilogue.
- [ ] Update branch-range accounting for relocated prologue bytes, direct returns, and the epilogue offset.

### Task P6.3: Verify ABI invariants

- [ ] Every path executing a call has saved `ra`.
- [ ] Every modified callee-saved register is saved before first modification and restored on every framed return.
- [ ] Every frame-object access is dominated by the prologue.
- [ ] No unframed return restores a frame that was never created.
- [ ] Large stack adjustments still avoid illegal immediate encodings.

### Task P6.4: Validate

- [ ] In `knapsack_naive-1`, require the base-case compare/branch and direct `ret` to precede `addi sp`/large stack adjustment and callee-save stores.
- [ ] Require recursive paths to retain balanced frame setup/teardown.
- [ ] Run existing call, large-frame, callee-save, and long-branch tests.
- [ ] Require family runtime improvement beyond noise.

Expected reach: 8-20% on base-case-heavy recursion, approximately 1-3% global.

Abort: the early predicate itself is allocated to a callee-saved register, no single frame region exists, or branch-range/ABI repair requires speculative control-flow surgery.

---

## 11. Phase P7 — Pressure-Aware Machine Scheduling and Block Placement

**Outcome:** expose load/multiply/divide latency to BOOM v3 without increasing peak live pressure or violating memory/call dependencies.

**Files:**

- Modify/split by responsibility: `src/codegen/riscv/machine/schedule.rs`
- Modify order: `src/codegen/riscv/lib.rs`
- Reuse: `src/codegen/riscv/machine/liveness.rs`
- Verify: `src/codegen/riscv/machine/verify.rs`
- Optional block-layout planner: `src/codegen/riscv/machine/emit.rs`
- Test: `tests/mir_riscv.rs`

**Frozen samples:**

- Positive: `Test_Cases/performance/many_mat_cal-2.sy`.
- Legality-negative: new `machine_scheduler_keeps_store_load_memory_order`.
- Pressure/edge: `Test_Cases/h_functional/29_long_line.sy`.

### Task P7.1: Pre-RA dependency DAG

- [ ] Run the new scheduler after virtual-register combines and before GreedyRA.
- [ ] Build per-block nodes from explicit and implicit uses/defs.
- [ ] Add true, anti, and output dependencies.
- [ ] Keep stores, atomics, fences, calls, and unknown memory accesses ordered.
- [ ] Permit load-load motion only when register dependencies allow it.
- [ ] Treat branch, return, parallel copy, call, and jump-table pseudos as barriers or terminators.

### Task P7.2: BOOM-oriented priority without a global cost model

Use stable ordinal classes, not invented exact cycle counts:

    highest: exposed div/rem dependency
    high:    load-to-use and address-to-load chain
    medium:  multiply and compare-to-branch chain
    normal:  independent ALU/copy work

- [ ] Compute bottom-up dependency height.
- [ ] Choose ready nodes by dependency height, then original order for determinism.
- [ ] Track live-value delta while constructing the schedule.
- [ ] In the first version, reject a schedule whose peak live count exceeds the original block peak.
- [ ] Keep the existing post-RA adjacent-load scheduler as a separate cleanup until evidence shows it redundant.

### Task P7.3: Block placement as a separate admission

- [ ] Inspect current fallthrough layout and final long-branch expansion first.
- [ ] Prefer loop-body/backedge locality and avoid unconditional jumps on the likely loop path using only CFG/loop shape.
- [ ] Perform branch inversion only when opcode inversion is exact and successor labels are updated.
- [ ] Do not combine block placement with DAG scheduling in one performance iteration.

### Task P7.4: Validate

- [ ] Require increased load-use distance or reduced admitted dependency height.
- [ ] Require no additional spill/reload/frame objects after GreedyRA.
- [ ] Require no memory-order change in the negative sample.
- [ ] Accept only an above-noise BOOM/Docker signal; BOOM v3 is out-of-order, so static rescheduling alone has a deliberately low priority.

Expected contribution: 1-4% global if it transfers. Abort quickly if BOOM hides the latency or RA pressure rises.

---

## 12. Phase P8 — Advanced Loop Optimization Stack

This phase contains separate admissions. Completing one analysis does not authorize all consumers.

### P8A: Derived affine SCEV

**Files:** `src/mir/analysis/scev.rs`, `tests/mir_analysis.rs`.

- [ ] Replace the current local-as-symbol fallback with bounded definition tracing for single-definition integer scalar temps.
- [ ] Accept constants, affine locals, add/sub, and multiplication by integer constants.
- [ ] Reject loads, calls, floats, comparisons, div/rem, unproven casts, shifts, multiple definitions, and overflow.
- [ ] Record overflow rather than wrapping proof arithmetic.
- [ ] Test nested `i * stride + j + constant` and every rejected expression class.

### P8B: Direction-aware dependence

**Files:** `src/mir/analysis/dependence.rs`, `src/mir/analysis/loop_access.rs`, `tests/mir_analysis.rs`.

- [ ] Add one-sided GCD no-intersection proof for affine same-base accesses.
- [ ] Add Banerjee interval rejection for bounded loops only when SCEV supplies sound bounds.
- [ ] Add `pub enum DependenceDirection { Less, Equal, Greater, Unknown }` and represent one direction per loop dimension.
- [ ] Keep `Unknown` as a legality rejection.
- [ ] Do not treat divisibility or overlapping intervals as independence.

### P8C: Two-level loop interchange

**Frozen samples:**

- Positive: `Test_Cases/performance/transpose2.sy`.
- Legality-negative: new `loop_interchange_rejects_loop_carried_write_dependence`.
- Pressure/edge: `Test_Cases/performance/conv2d-1.sy`.

**Files:**

- Create: `src/mir/passes/loop/interchange.rs`
- Modify: `src/mir/passes/lib.rs`, `src/mir/passes/loop_group.rs`
- Test: `tests/mir_passes.rs`

- [ ] Accept only perfect two-level nests with canonical preheaders/latches/exits.
- [ ] Require side-effect-free bounds and no unsupported calls or early exits.
- [ ] Require every read/write pair to have a direction vector legal under permutation.
- [ ] Reject unknown bases, unknown offsets, symbolic may-overlap, live-outs not repaired by the rewrite, and non-rectangular domains in the first version.
- [ ] Rewrite one nest and immediately rebuild CFG/loop analyses.
- [ ] Require improved innermost stride/reuse and no added spill/frame traffic.

### P8D: Runtime alias versioning

- [ ] Start only when interchange/LICM is blocked solely by two pointer bases that may alias.
- [ ] Compute exact byte ranges from affine bounds without overflow.
- [ ] Generate a non-overlap guard and two exhaustive paths: optimized and original.
- [ ] Cap duplicated blocks with the existing caller/CFG scale.
- [ ] Reject unknown bounds, zero-size ambiguity, wrapping range arithmetic, and observable calls.

### P8E: Unroll-and-jam

- [ ] Require a legal, normalized nest and proven cross-iteration independence.
- [ ] Begin with factor two.
- [ ] Generate an exact remainder path preserving zero/one-trip behavior.
- [ ] Reuse loads only when dependence and alias facts prove it.
- [ ] Reject if estimated peak live values or final RA spills increase.

### P8F: Tiling

- [ ] Start only after interchange and unroll-and-jam have stable dependence infrastructure.
- [ ] Use externally calibrated BOOM v3 cache/working-set evidence.
- [ ] Generate exact min-bound tile loops and preserve remainder domains.
- [ ] Keep tile sizes outside legality and encode only a small stable local set after target calibration.
- [ ] Treat code size, boundary branches, and pressure as first-class offsetting costs.

Each P8 consumer gets its own positive, negative, pressure samples and full admission report. Do not land P8C-P8F together.

---

## 13. Deferred Candidates

These remain research/admission candidates, not part of the initial execution order:

- scalar PRE after existing SSA global CSE is proven insufficient;
- memory PRE after MemoryPhi and precise call clobbers are stable;
- SROA for bounded non-escaping aggregates;
- partial inlining with a cold residual call;
- global section anchors after repeated same-section `la` survives existing address CSE;
- offline superoptimizer/e-graph rule discovery on a future dedicated research branch;
- polyhedral scheduling after affine domains and dependence are complete.

RVV emission remains disabled because the active target contract is RV64GC.

### 13.1 Approved Post-P8 Execution Order

After P8, admit and evaluate the remaining mechanisms in this order:

1. bounded SROA for small, non-escaping aggregates;
2. scalar GVN strictification, followed by scalar PRE only if the existing
   dominated global CSE is proven insufficient;
3. partial inlining with a cold residual call when helper-hot-path evidence is
   present;
4. global section anchors only after final linked assembly proves repeated
   same-section address materialization and the relocation/visibility contract
   is known;
5. MemoryPhi and precise clobber-query infrastructure before any memory PRE;
6. polyhedral scheduling only after affine domains and direction-aware
   dependence are complete and at least one simpler P8 loop consumer is stable;
7. RVV last, on its own target-contract branch.

Each numbered compiler mechanism requires its own Optimization Admission
Report, frozen positive/negative/pressure samples, final-assembly evidence, and
reviewable commit. A neutral or rejected mechanism does not authorize combining
the next mechanism into the same performance iteration.

### 13.2 Branch Policy

- P8 and the scalar, memory, Machine, inlining, anchor, and polyhedral work above
  continue on the original `main` branch. Admit, validate, and commit one
  mechanism at a time; do not create a separate integration branch for them.
- Offline e-graph/superoptimizer work is not part of the current execution
  sequence. When explicitly started, create `codex/offline-superoptimizer`
  from the then-stable `main`. That research branch may use a suitable external
  library to search for an optimal RV64GC sequence within an explicitly bounded
  instruction set, sequence length, live-in/live-out contract, and arithmetic
  semantics. Its production output is a proved and benchmarked ordinary rewrite;
  the search library and online search do not enter the main compiler pipeline.
- RVV work does not land on `main`. Once the non-vector route has a stable
  accepted baseline, create `codex/rvv` from that baseline.
- The RVV branch may begin only after the active BOOM configuration, contest
  rules, assembler/linker, ABI, and runner all establish an RV64GCV contract.
  Until then, RVV remains analysis/design work and emission stays disabled.

## 14. Validation Escalation

### Level 1 — Exact owning test

Run only the exact test belonging to the active phase until GREEN. The initial exact commands are:

    cargo test --test ssa optimized_ssa_sccp_preserves_phi_incoming_definition -- --exact
    cargo test --test mir_passes o1_runs_pure_call_cse_before_first_small_function_inlining -- --exact
    cargo test --test mir_passes constant_aware_inlining_rejects_recursive_large_callee -- --exact
    cargo test --test mir_passes loop_simplify_creates_unique_latch_and_dedicated_exits -- --exact
    cargo test --test mir_passes loop_memory_promotion_rejects_unknown_call_clobber -- --exact
    cargo test --test mir_passes loop_reduce_rejects_nested_may_alias_write -- --exact
    cargo test --test mir_riscv machine_shrink_wrap_rejects_reconverging_frame_region -- --exact
    cargo test --test mir_riscv machine_scheduler_keeps_store_load_memory_order -- --exact
    cargo test --test mir_passes loop_interchange_rejects_loop_carried_write_dependence -- --exact

Do not run an unfiltered test binary during the RED/GREEN loop.

### Level 2 — Frozen samples and final assembly

Use the exact positive end-to-end command belonging to the active phase:

    target/release/compiler Test_Cases/performance/03_sort1.sy \
      -S -o temp_result/boomv3-roadmap/p1-early-call-cse/03_sort1.s \
      -O1 --verify-each --print-pass-stats --time-passes

    target/release/compiler Test_Cases/performance/huffman-01.sy \
      -S -o temp_result/boomv3-roadmap/p4-loop-memory/huffman-01.s \
      -O1 --verify-each --print-pass-stats --time-passes

    target/release/compiler Test_Cases/performance/many_mat_cal-2.sy \
      -S -o temp_result/boomv3-roadmap/p5-nested-address/many_mat_cal-2.s \
      -O1 --verify-each --print-pass-stats --time-passes

    target/release/compiler Test_Cases/performance/knapsack_naive-1.sy \
      -S -o temp_result/boomv3-roadmap/p6-shrink-wrap/knapsack_naive-1.s \
      -O1 --verify-each --print-pass-stats --time-passes

Also emit the owning intermediate representation when needed. Stop before runtime if final assembly is unchanged.

### Level 3 — Targeted runtime

Use only the four initial admitted positive probes for the checkpoint baseline; a retained phase may narrow this list to its frozen positive and transfer case:

    BENCH_CASES="03_sort1 huffman-01 knapsack_naive-1 many_mat_cal-2" \
    RUNS=5 BENCH_ITERATIONS=3 BENCH_WARMUP_RUNS=1 \
    STARLIGHT_DOCKER_BUILD=0 \
    scripts/docker-test.sh bench Test_Cases/performance \
      temp_result/boomv3-roadmap/checkpoint-targeted

Before/after commands must use identical inputs, flags, runner, CPU allocation, warmups, and repetitions.

### Level 4 — Local integration, once per retained candidate

    cargo fmt --check
    cargo test
    target/release/compiler Test_Cases/functional/00_main.sy \
      -S -o /tmp/00_main.s -O1 --verify-each

### Level 5 — Broad correctness, once after a successful checkpoint

    STARLIGHT_DOCKER_BUILD=0 \
    scripts/docker-test.sh functional Test_Cases/functional \
      temp_result/boomv3-roadmap/final-functional

    STARLIGHT_DOCKER_BUILD=0 \
    scripts/docker-test.sh functional Test_Cases/h_functional \
      temp_result/boomv3-roadmap/final-hfunctional

### Level 6 — Full performance and BOOM v3

    STARLIGHT_DOCKER_BUILD=0 \
    scripts/docker-test.sh bench Test_Cases/performance \
      temp_result/boomv3-roadmap/final-performance

Compare the same PASS case set and report per-case spread. The final `>=110` claim requires repeated BOOM v3 results; Docker/QEMU results remain labeled local signals.

## 15. Program-Level Stop Conditions

Stop the whole optimization campaign and reassess when any is true:

- current comparable baseline no longer reproduces the historical hotspot ordering;
- two highest-upper-bound candidates both fail to change final assembly;
- retained candidates improve target families but regress global geomean outside noise;
- target BOOM v3 configuration differs materially from the assumed RV64GC contract;
- reaching 110 would require benchmark identity, unsafe alias assumptions, or unbounded code growth;
- correctness failures cannot be reduced to the owning layer;
- the required remaining runtime reduction exceeds the combined optimistic upper bounds of all admitted candidates.

## 16. Recommended Execution Batches

| Batch | Tasks | Review gate | Broad-suite policy |
| --- | --- | --- | --- |
| 0 | P0 | SSA verifier green | no broad performance |
| 1 | P1, then P2 if admitted | `03_sort1` final ASM and targeted runtime | one `cargo test` after retained patch |
| 2 | P3 + P4 | Huffman memory traffic and targeted runtime | broad correctness only if retained |
| 3 | P5 | matrix final ASM and targeted runtime | one local integration gate |
| 4 | P6 | ABI tests and knapsack runtime | broad correctness if retained |
| 5 | P7 | dependency/pressure evidence | abort quickly if neutral |
| 6 | P8A/P8B analyses, then one P8 consumer | separate admission per consumer | full correctness/performance at checkpoint C |

Approximate engineering effort, excluding BOOM queue time:

| Batch | Reviewable change units | Expected effort |
| --- | ---: | ---: |
| 0 | 1 | 0.5-1.5 days |
| 1 | 1-3 | 2-5 days |
| 2 | 4-6 | 6-10 days |
| 3 | 2-4 | 4-7 days |
| 4 | 2-3 | 4-7 days |
| 5 | 2-3 | 4-7 days |
| 6 | at least 6 | 2-4 weeks |

These durations are planning ranges, not acceptance criteria. A rejected admission should consume substantially less time than its full implementation range.

## 17. Final Handoff Requirements

For every retained mechanism, report:

- changed production files and their responsibility;
- exact positive, negative, and pressure tests;
- pass candidate/application/rejection counters;
- before/after final assembly features;
- spill/reload, frame, branch, call, memory, code-size, and dependency offsets;
- targeted runtime delta and spread;
- BOOM v3 result where available;
- commands actually run, distinct from recommended commands;
- remaining unsupported shapes and conservative rejection behavior;
- `git diff --stat` and final `git status --short --branch`.

The final status is one of `kept`, `aborted`, or `blocked by missing BOOM evidence`. “Cleaner IR” and “pass applied” are never performance outcomes.
