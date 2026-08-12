# Optimization Invariant Remediation Plan

Date: 2026-08-12

Status: correctness remediation complete; external RISCV-1/code-size coverage pending

## Objective

Make every enabled optimization covered by this audit reject candidates unless
its equivalence invariant is proved from compiler facts. Candidate shape may
select a proof attempt, but structural equality, benchmark resemblance, or an
unknown analysis result must never grant legality.

This is a correctness-remediation tranche. Its primary metric is zero semantic
divergences and zero verifier failures. Preserving the reach of already-proven
optimizations is a secondary constraint; no new optimization is admitted here.

## Worktree boundary

The worktree was already dirty when this tranche started:

- `AGENTS.md` and several historical `docs/superpowers/` plans/specs were
  deleted;
- `docs/compiler-architecture.md` was modified;
- `.playwright-mcp/` and `docs/compiler-handbook/` were untracked.

Those paths are user-owned and must not be restored, reformatted, or folded
into this work. This plan is a new file. Production changes are limited to the
owning pass/analysis files and focused tests listed below.

## Optimization admission report

### 1. Target metric

- Primary: every confirmed O0/O1 semantic divergence is eliminated by an
  explicit legality invariant.
- Secondary: existing positive candidates remain enabled when they satisfy the
  tightened invariant; unknown facts reject without changing diagnostics or
  the `-o` contract.
- Target runner: owning-layer verifier/tests first, Docker functional suites at
  the integration gate, and BOOM v3 only for any later performance claim.
- Noise definition: correctness has no noise allowance. Performance changes
  are reported as regressions/neutral signals, not as wins in this tranche.

### 2. Baseline commands and results

- Source identity: current `main` worktree at tranche start, preserving the
  dirty paths recorded above.
- Audit commands included focused MIR/SSA/LIR/Machine tests and 28 targeted
  O0/O1 compile-link-QEMU comparisons.
- Existing focused suites passed despite the newly isolated counterexamples,
  proving missing negative coverage rather than an already-failing baseline.
- Audit artifacts live under `/tmp/starlight-*`; they are diagnostic only and
  are not production inputs.

Confirmed baseline failures:

1. `LoopLinearStateRecurrence` summarizes a loop whose bound is changed by the
   loop. The source-level result changes from `13103` to `45550`; disabling
   `loop-state-recurrence` restores the original result.
2. `LoopBranchlessReduction` deletes a second conditional live-out update. A
   source-level case returns `5` without the rewrite and `2` with it; disabling
   `loop-branchless-reduction` restores `5`.
3. `LoadStoreForward` treats `i = a[i]` as retaining the same dynamic address.
   With input `1 5 2 7`, O0 returns `7` and O1 returns `2`.
4. `ReuseUpdateStoreAddress` can snapshot the pre-load address for
   `i = a[i]; a[i] = i`, although the source store uses the post-load index.
5. `PureCallCse` removes a second pure call after an indirect store changes an
   address-exposed scalar argument. A verifier-accepted MIR probe records one
   eliminated call where both calls must remain.
6. MIR, SSA, and LIR dead-code predicates classify every binary expression as
   removable. An unused dynamic integer `div/rem` is deleted despite the
   current IR contract treating it as potentially trapping.

### 3. Proven code paths

All affected code is on the production route:

```text
src/lib.rs
  -> src/mir/passes/pipeline.rs
  -> src/mir/passes/loop_group.rs
  -> src/mir/ssa/passes.rs
  -> src/lir/passes/*
  -> src/codegen/riscv/machine/*
```

The responsible pass dumps, counters, disable switches where available, and
source/MIR counterexamples isolate each behavior. No filename, function name,
or benchmark identity participates in any proposed fix.

### 4. Cost model

The fixes add constant-time legality checks or make existing cache/effect
predicates more conservative. They do not add work to generated programs.

- Saved hot work: none claimed; existing legal rewrites should remain.
- Added compiler work: set membership or recursive operand inspection local to
  a candidate, plus one exact-CFG construction before a post-RA combine.
- Code footprint: small pass-local predicates and regression tests.
- Register pressure/spills: unchanged for rejected candidates; retained
  candidates use the existing rewrite.
- Risk: a conservative gate may reduce optimization reach. Pass counters and
  representative final assembly will identify that effect.

### 5. Expected upper bound

Correctness bugs have an unbounded acceptance cost: any reachable wrong-code
case is disqualifying. Therefore the fixes are admitted independently of
benchmark noise. The permitted performance outcome is neutral or a documented
loss caused by rejecting an unproved candidate; recovering that loss requires
a separate admission report with a complete proof.

### 6. Correctness invariants

1. **Stable loop control:** a closed-form loop summary may use a bound only if
   the bound value is invariant throughout the summarized region and is not
   address-exposed to an unmodelled write.
2. **Complete region outputs:** replacing a scalar diamond must reproduce every
   selected output that remains observable, not merely one recognized
   reduction equation.
3. **Dynamic address stability:** structural `Place` equality implies the same
   runtime address only while every value and memory input used to form that
   address retains the same reaching definition/version.
4. **Scalar value-number stability:** a scalar call argument can be keyed by a
   reaching local value only if indirect writes cannot change that local, or
   those writes invalidate the key.
5. **Observable evaluation:** DCE may delete an unused expression only when its
   evaluation is total and does not cross a non-replaceable effect boundary.
   Ordinary `Copy` load sites are replaceable value reads; explicit
   `Rvalue::Load`/LIR `Load` and `AddressOf` expressions with memory-valued
   address operands are not deleted without a stronger proof.
6. **Exact Machine CFG:** physical liveness transforms must propagate across
   every explicit branch successor, including sparse branches separated from
   the trailing terminator bundle.
7. **Machine barriers and clobbers:** motion/folding must respect `Fence`, CSR,
   system/atomic effects, and all implicit operands of `JumpTable`.

In every item, unavailable proof means rejection.

### 7. Validation protocol

Each mechanism uses three frozen roles:

- positive: an existing test that must still rewrite;
- legality-negative: the isolated counterexample;
- edge: address escape, zero trip, signed boundary, sparse CFG, or pressure case
  selected from the owning test module.

Validation escalates once:

1. add one focused regression and confirm it fails for the intended reason;
2. implement the smallest proof gate and make the exact test pass;
3. run the owning test binary and a real `-O1 --verify-each` compilation;
4. after all batches, run formatting, all Rust tests, functional and
   h-functional Docker suites, then the bounded benchmark smoke/performance
   regression protocol.

### 8. Abort conditions

- Stop a rewrite if its invariant cannot be expressed with current analyses.
- Do not replace a proof with a statement-pattern exception.
- Do not weaken verifier or test assertions to preserve optimization reach.
- Stop and report if a required source file overlaps an unreviewable user edit.
- If a conservative fix causes a material performance loss, keep correctness
  and open a separate proof/performance tranche rather than weakening the gate.

Admission result: **ADMITTED** — every targeted change removes a demonstrated
wrong-code path or closes a concrete proof boundary; no speculative optimization
is included.

## Implementation batches

### Batch 1: loop-control and scalar-region contracts

#### 1A. Linear state recurrence stable bound

Status: **complete** — copied-local bounds now require no loop definition and
no address exposure; the exact source wrong-code regression, address-exposure
rejection, and the full owning test binary pass.

Files:

- `src/mir/passes/loop/state_recurrence.rs`
- `tests/mir_state_recurrence.rs`

Change:

- compute loop-local definitions for the linear candidate;
- reject a copied-local bound defined in the loop or address-exposed at the
  loop boundary;
- retain the existing constant-bound and stable-local positive paths;
- add a distinct rejection counter for unstable control.

Proof of completion:

- mutable-bound candidate leaves MIR unchanged and records no linear summary;
- existing linear-summary positive tests still report a summary;
- zero/negative/short-trip fallback tests remain unchanged.

#### 1B. Branchless reduction complete outputs

Status: **complete** — observable non-accumulator outputs now reject; private
compiler temps are retained only when every definition and read is wholly
inside the deleted region. The `sum + last` wrong-code regression and the full
owning test binary pass.

Files:

- `src/mir/core/scalar_transfer.rs` only if a small output query is needed;
- `src/mir/passes/loop/branchless_reduction.rs`
- `tests/mir_branchless_reduction.rs`

Change:

- require the conditional region's complete defined/output set to contain only
  the accumulator, unless every additional output is equivalently emitted;
- first implementation chooses conservative rejection rather than inventing a
  generic select rewriter;
- add an explicit rejection counter for extra selected outputs.

Proof of completion:

- the `sum` plus `last` case is rejected without mutation;
- direct and short-circuit single-accumulator positives still rewrite.

### Batch 2: MIR dynamic-address and call-value stability

#### 2A. Store-address reuse

Status: **complete** — the loaded value may not participate in the reused
address, intervening address-input definitions still reject, and the stable
positive paths pass. The pass now has an independent disable switch while
retaining its stable pass ID.

Files:

- `src/mir/passes/memory/store_address_reuse.rs`
- `tests/mir_passes.rs`

Change:

- reject when the initial load destination occurs in the reused store address;
- continue rejecting any intervening definition of an address operand;
- give the pass an independent disable switch while preserving its public ID.

Proof of completion:

- `i = a[i]; a[i] = i` is unchanged;
- a stable `x = a[i]; a[i] = f(x)` positive still snapshots and reuses the
  address.

#### 2B. Load/store forwarding

Status: **complete** — a load is not cached when its destination participates
in its own address, and dynamic fallback keys now require a locally stable
address expression. All ten owning forwarding tests, including stable dynamic
positive cases, pass.

Files:

- `src/mir/passes/memory/load_store_forwarding.rs`
- `tests/mir_passes.rs`

Change:

- never install a cached load whose destination is used to form its own source
  address;
- use only locally stable exact keys for dynamic places, unless the cache key
  also carries all address-input memory versions;
- preserve exact static/global and stable-local forwarding.

Proof of completion:

- same-root source and pass-level cases retain the required load/store;
- existing static and stable dynamic forwarding tests still pass.

#### 2C. Dominated load CSE dynamic key

Status: **complete** — dynamic fallback keys now require a locally stable
address expression. The new memory-valued global-index regression fails on the
old code, passes after the gate, and all sixteen owning materialization tests
pass.

Files:

- `src/mir/passes/memory/dominated_load_cse.rs`
- `tests/mir_passes.rs`

Change:

- require `locally_stable_exact_place_key` for dynamic indexed/deref loads;
- reject memory-valued indices, moves, address-taken scalar indices, or any
  address input whose stability is unknown.

Proof of completion:

- changing index storage prevents reuse;
- stable scalar-index dominated loads still CSE.

#### 2D. Pure-call CSE scalar argument validity

Status: **complete** — function-wide address-exposed locals cannot form scalar
call keys or launder their stale value number through a copy. Direct and copied
indirect-write regressions, ordinary scalar/memory positives, and all 247 MIR
pass tests pass; the pass now has an independent disable switch.

Files:

- `src/mir/passes/ipo/pure_call_cse.rs`
- `tests/mir_passes.rs`

Change:

- collect address-exposed caller locals;
- refuse scalar value-number keys for those locals unless a later, stronger
  memory-version proof is introduced;
- preserve memory-argument invalidation and ordinary by-value scalar CSE;
- give the pass an independent disable switch while preserving its public ID.

Proof of completion:

- indirect-write counterexample retains two calls;
- ordinary repeated pure scalar calls still collapse.

### Batch 3: total-expression and memory-read contract

#### 3A. Shared MIR totality predicate

Status: **complete** — MIR scalar replay, dead-temp elimination, and LICM now
consume one typed totality predicate. Dynamic/zero/negative-one integer
division/remainder and unproved shift amounts reject; invalid float/op pairs are
Unknown rather than falling through as total.

Files:

- `src/mir/core/expr.rs` or another existing MIR core module;
- `src/mir/passes/dead_temp.rs`
- affected scalar-transfer/LICM callers where duplication exists;
- `tests/mir_passes.rs`

Change:

- centralize the conservative i32 binary totality rule;
- dynamic/zero divisor and divisor `-1` remain potentially trapping unless a
  range proof excludes the signed overflow case;
- dynamic/out-of-range shifts remain non-total under the existing IR contract;
- dead-temp deletion consumes that predicate.

#### 3B. SSA and LIR DCE

Status: **complete** — SSA and LIR extract their own typed constant operands
but consume the same IR-independent totality core. Positive constant divisors
and in-range shifts remain removable; dynamic and boundary cases remain roots.

Files:

- `src/mir/ssa/passes.rs`
- `src/lir/passes/dead_code_elim.rs`
- `tests/ssa.rs`
- `tests/lir.rs`

Change:

- mirror the same typed binary totality rule at SSA and LIR;
- keep potentially trapping unused expressions as liveness roots;
- retain removal of proven-total scalar expressions.

#### 3C. MIR, SSA, and LIR address-formation effects

Status: **complete** — all three layers distinguish replaceable value reads
from non-replaceable address/effect boundaries. A nested memory-valued base or
index prevents deletion of `AddressOf` and prevents LIR load scheduling across
the expression. Ordinary `Copy`/`CopyPlace` load sites remain discardable when
their result is dead, preserving the existing scalar-load IR contract.

Files:

- `src/mir/core/visit.rs`
- `src/mir/passes/dead_temp.rs`
- `src/mir/passes/loop/simple_unroll.rs` through the shared helper;
- `src/mir/ssa/passes.rs`
- `src/lir/passes/dead_code_elim.rs`
- `src/lir/passes/load_use_schedule.rs`
- `tests/mir_passes.rs`
- `tests/ssa.rs`
- `tests/lir.rs`

Change:

- recursively classify whether forming an address reads memory through its
  base/index operands at each IR layer;
- preserve explicit loads and memory-valued `AddressOf` address evaluation;
- do not delete such an `AddressOf`, discard it while unrolling, or move a load
  across it;
- split LIR DCE and load-scheduling predicates so each consumer states the
  proof it needs.

Proof of completion for Batch 3:

- dynamic `div/rem` remains at MIR, SSA, and LIR;
- safe positive-constant forms remain removable;
- nested memory-valued address formation is retained at MIR/SSA/LIR and acts as
  a LIR scheduling barrier, while dead ordinary `Copy` loads may still be
  removed;
- MIR dead-temp, full SSA, and full LIR owning tests pass.

### Batch 4: Machine proof boundaries

#### 4A. Physical producer-copy exact CFG liveness

Status: **complete** — the physical-liveness consumer now scans every explicit
successor rather than the bounded trailing terminator bundle. The sparse-edge
source-live-out regression fails on the old path and passes without disabling
the fold for otherwise valid large CFGs. The existing two-loop global-address
performance contract also passes.

Files:

- `src/codegen/riscv/machine/combine.rs`
- `tests/machine_liveness.rs` or `tests/mir_riscv.rs`

Change:

- build physical block liveness from `MachineBlock::explicit_successors()`;
- require the old physical destination to be dead on every explicit edge;
- retain safe physical producer folds instead of rejecting the whole function
  when only another bounded CFG consumer lacks a sparse edge.

#### 4B. System barriers

Status: **complete** — a single typed Machine effect-boundary predicate covers
branches/calls, `Fence`/`FenceI`, environment transfer, CSR, and atomic
instructions. Sink scans, producer-copy scans, and redundant-expression facts
all stop at the boundary. Independent arithmetic positives remain covered.

Files:

- `src/codegen/riscv/machine/combine.rs`
- relevant Machine tests

Change:

- terminate post-schedule sink scans at `Fence`, CSR, system, and atomic
  instructions according to typed opcode effects.

#### 4C. Jump-table implicit clobbers and verifier

Status: **complete** — the verifier now requires no implicit uses and exact
`[T4, T5]` implicit definitions for `JumpTable`, matching lowering and emission.
Direct lowerer tests cover dense ranges at both signed i32 extremes and reject a
wide range that could only look dense after wrapping; emission tests cover both
extremes without host/integer negation overflow.

Files:

- `src/codegen/riscv/machine/verify.rs` or current verifier owner;
- `src/codegen/riscv/machine/lower.rs`/constructors only if needed;
- `tests/mir_riscv.rs`

Change:

- verify that every `JumpTable` carries the T4/T5 implicit definitions used by
  emission;
- preserve the existing correct lowering constructor;
- add signed `i32::MIN`/`i32::MAX` dense-switch coverage.

Full sparse-CFG unification is out of scope unless the conservative exact-CFG
gate proves insufficient. Replacing every bounded CFG consumer in one tranche
would be a broader backend redesign without a demonstrated need.

### Batch 5: complete enabled loop/idiom disposition

Status: **complete disposition** — every enabled
loop-affecting transform in `src/mir/passes/pipeline.rs` and
`src/mir/passes/loop_group.rs`, plus the enabled recursion rewrites, has an
explicit disposition below. Passing a shape matcher is candidate discovery
only; legality must come from the named compiler facts, and Unknown rejects at
the candidate boundary.

Coverage terms:

- address: runtime address equivalence and address-input stability;
- alias: no unmodelled clobber or observation;
- dependence: execution/order/live-out equivalence, including loop-carried
  dependencies;
- totality: replayed or skipped scalar evaluation is known non-trapping.

| Enabled transform | Candidate discovery file | Legality invariant and Unknown boundary | Key coverage | Tests | Final state |
| --- | --- | --- | --- | --- | --- |
| `LargeZeroInitLoop` | `src/mir/passes/memory/large_zero_init_lowering.rs:first_large_zero_init` | One `ZeroInit` of a statically sized object is replaced in place by a counted store loop only when the element count is representable as `i32`; otherwise no candidate is formed. | address: one `AddressOf` seed plus monotone element cursor; alias/dependence: no statement is reordered across the split; totality: constant positive count only. | positive `large_zero_init_loop_lowers_large_zero_mem_to_counted_store_loop`; negative small `zero_init` remains visible in MIR/SSA zero-init tests. | compliant |
| `LoopSimplify` | `src/mir/passes/loop_simplify.rs:LoopSimplifyForm` and preheader/latch/exit insertion | CFG normalization may split/merge only path-equivalent loop edges and must preserve predecessor, successor, induction, and exit value flow; irreducible or non-equivalent edge facts leave the loop unchanged. | address/alias: no memory rewrite; dependence: exact CFG/value-flow preservation; totality: no expression replay. | positive `loop_simplify_inserts_unique_preheader_for_conditional_loop_entry`; negative `loop_simplify_merges_only_path_equivalent_induction_updates`. | compliant |
| `LoopOverwriteElim` | `src/mir/passes/loop_overwrite.rs` overwrite-region and readonly-callee matcher | Only the last iteration may be kept when overwritten locations are complete, loop control is proven, skipped statements are total/effect-free, readonly callees terminate, and live-outs are reproduced; Unknown call totality, memory-valued argument, partial overwrite, or loop-carried scalar rejects. | address: exact overwritten place coverage; alias: readonly/effect proof for calls; dependence: last-iteration/live-out equivalence; totality: repaired DAG and skipped-statement gate. | positive `loop_overwrite_elim_keeps_only_final_readonly_call_iteration`; negative `loop_overwrite_elim_rejects_readonly_call_without_totality_proof`. | repaired |
| `LoopRepeatOverwriteElim` | `src/mir/passes/loop/repeat_overwrite.rs:plan_rewrite` | A repeat loop may collapse only after an exact multi-trip canonical loop, complete rectangular reset, bounded runtime guards, no target read before reset, no extra object write, no call, and no observable scalar/live-out state; any missing affine/object/effect fact rejects. | address: row-major exact reset footprint; alias: `StaticObjectFacts` plus footprint effects; dependence: reset dominates later reads and outer IV is control-only; totality: no skipped calls/effectful scalar state. | positive `collapses_complete_dynamic_2d_reset_before_update`; negative `rejects_target_read_before_reset_without_mutating_mir`. | compliant |
| `LoopGlobalValueHoist` | `src/mir/passes/loop_global.rs` readonly-global loop scan | A global read may hoist only when every loop path sees the same global version and no direct, indirect, pointer-loaded, or unknown call/store may clobber it; Unknown pointer base rejects. | address: pointer-base tracking for indirect stores; alias: same/known-nonalias global proof; dependence: loop backedges preserve value; totality: load replay only. | positive `loop_global_value_hoist_reuses_readonly_scalar_global_in_loop`; negative `loop_global_value_hoist_rejects_unknown_indirect_store_base`. | compliant |
| `LoopInvariantCodeMotion` | `src/mir/passes/licm.rs` invariant statement/load classifier | A statement may move to the preheader only if operands dominate, values are loop-invariant, MemorySSA/alias facts prove no clobber, and the expression is total; Unknown address exposure, call clobber, memory write, or trapping arithmetic rejects. | address: address-exposed operands reject; alias: load/call/write clobber checks; dependence: dominance and must-execute/live-out handling; totality: repaired binary `div/rem` and shift predicate. | positive `licm_hoists_nontrapping_constant_i32_div_rem`; negative `licm_keeps_potentially_trapping_or_float_div_rem_in_loop`. | repaired |
| `LoopLinearStateRecurrence` | `src/mir/passes/loop/state_recurrence.rs` linear-transition recognizer | A closed-form scalar recurrence needs stable loop control, no loop-defined or address-exposed copied bound, linear transition matrix, complete scalar outputs, and safe live-out repair; Unknown bound stability or nonlinear transition rejects. | address: address-exposed bound rejects; alias: address-exposed control cannot be summarized; dependence: complete scalar transition/output; totality: transition arithmetic follows MIR wrapping contract. | positive `summarizes_sequential_and_simultaneous_four_state_loops`; negative `rejects_source_linear_recurrence_with_mutated_trip_bound`. | repaired |
| `LoopMemoryStateRecurrence` | `src/mir/passes/loop/state_recurrence.rs` memory-transition recognizer | A memory recurrence needs one exact global/object transition, stable control/bound, no second memory effect, no address-exposed bound, and complete outputs; Unknown memory state or short/unprofitable loop rejects. | address: exact global/object address and bound stability; alias: second global/effect rejects; dependence: one transition over the loop-carried state; totality: transition expression modeled before summary. | positive `collapses_global_modular_recurrence_by_equation`; negative `rejects_memory_summary_with_address_exposed_bound`. | repaired |
| `LoopTailExit` | `src/mir/passes/loop_tail_exit.rs` counted-tail matcher | Tail redirection may remove only unobservable, total skipped work around a counted guard while preserving zero-trip, reentry, bound, induction, and live-out behavior; Unknown skipped effect, memory-valued address, wrapping multi-step, or changed bound rejects. | address: memory-valued skipped `AddressOf` rejects; alias: effectful bridge rejects; dependence: guard/reentry/live-out equivalence; totality: skipped scalar work must be discardable. | positive `loop_tail_exit_ignores_unobservable_scalar_work_around_comparisons`; negative `loop_tail_exit_rejects_unobservable_address_with_memory_input`. | repaired |
| `EarlyLoopDomainPartition` | `src/mir/passes/loop/domain_partition.rs:run_domain_partition_pass(..., false)` | Early value/tail partitioning requires exact monotone domains, in-bounds small-object facts, MemorySSA initializer reachability, stable thresholds/bounds, and complete entry/exit values; Unknown range, clobber, incomplete init, early exit, or changed threshold rejects. | address: exact object/index range; alias: MemorySSA and call clobber checks; dependence: split coverage and replayed control values; totality: scalar replay policy for materialized values. | positive `domain_partition_materializes_piecewise_small_object_values_on_edges`; negative `domain_partition_rejects_small_object_after_unknown_call_clobber`. | compliant |
| `LateLoopDomainPartition` | `src/mir/passes/loop/domain_partition.rs:optimize_late_control_function` | Late recursive-phase peeling is admitted only after recursive guard inlining exposes a proven first phase with exact loop iterations and replayable control; Unknown phase threshold, non-first phase, non-unit loop, or unprotected recursion rejects. | address/alias: no new memory proof beyond preserved loop facts; dependence: first-phase and guard coverage; totality: replayed guard/control only. | positive `domain_partition_preserves_recursive_guard_inlining_when_peeling`; negative `domain_partition_rejects_nonfirst_phase_threshold`. | compliant |
| `FinalLoopDomainPhasePartition` | `src/mir/passes/loop/domain_partition.rs:optimize_phase_control_function` | Final phase cloning needs an adjacent monotone guarded loop, SCEV-proven threshold/bound, bounded region, and exact lower/upper coverage; Unknown dynamic threshold, changed boundary, nonlocal boundary, early exit, or pressure rejects. | address: carried object facts only when materializing values; alias: MemorySSA for value materialization; dependence: phase split covers all iterations once; totality: scalar cleanup verifies replayed guard computations. | positive `domain_partition_splits_loop_at_invariant_monotone_guard`; negative `domain_partition_rejects_phase_threshold_changed_in_loop`. | compliant |
| `LoopStencilInteriorVersioning` | `src/mir/passes/loop/stencil_interior_versioning.rs:find_candidate` | Stencil versioning needs a four-level canonical nest, affine guarded window, stable bound, complete nonempty fast domain, observable guard locals contained in the skipped guard, and bounded copied statements/pressure; Unknown affine dependency, bound clobber, side effect, or same-block coordinate redefinition rejects. | address: affine window coordinates; alias: stable bound and no side-effect prefix; dependence: fast/slow domains are exhaustive and guard locals private; totality: guard prefix must be scalar calculation only. | positive `versions_symmetric_affine_windows_and_builds_a_bounds_free_fast_loop`; negative `rejects_incomplete_guard_and_bound_clobber`. | compliant |
| `LoopBranchReductionJam` | `src/mir/passes/loop/branch_reduction_jam.rs` crossed-reduction matcher | Branch-jam requires a canonical counted nested reduction, pure/total predicate, exact lane schedule/remainder, no output-input alias, no address-exposed control or private observable local, and pressure within reserve; Unknown dependence, predicate, shape, or pressure rejects. | address: lane object roots cannot alias outputs or be pointer locals; alias/dependence: crossed-lane dependence and output checks; totality: predicate cannot trap or side-effect. | positive `branch_jam_quads_large_constant_crossed_reduction_with_scalar_tail`; negative `branch_jam_rejects_output_that_can_alias_an_input`. | compliant |
| `LoopUnrollAndJam` | `src/mir/passes/loop/unroll_and_jam.rs` pointwise/reduction lane matcher | Unroll-and-jam needs exact nest/control, affine flattened accesses, lane/remainder replay, disjoint output/input dependence, no lane-private live-out, and pressure/growth within budget; Unknown alias, transposed lane input, triangular mismatch, or non-unit replay rejects. | address: affine lane cursors and row stride; alias/dependence: cross-lane/output checks; totality: replayed scalar body only. | positive `unroll_and_jam_groups_eight_exact_affine_lanes_and_keeps_scalar_tail`; negative `unroll_and_jam_rejects_cross_lane_memory_dependence`. | compliant |
| `LoopBranchlessReduction` | `src/mir/passes/loop/branchless_reduction.rs` scalar diamond matcher | If-conversion may replace only a must-execute scalar diamond whose selected outputs are complete and whose RHS/predicate replay is total and side-effect-free; Unknown extra live-out, load, division, address-taken accumulator, multi-latch, or pressure rejects. | address: RHS loads and address-taken accumulator reject; alias: no memory effect in selected region; dependence: complete selected outputs; totality: repaired replay predicate. | positive `converts_single_diamond_to_masked_add`; negative `rejects_region_with_non_accumulator_output_without_mutating_mir`. | repaired |
| `LoopStrengthReduce` | `src/mir/passes/loop/address_strength_reduction.rs` and `address_strength_reduction/{candidate,rewrite,affine_index}.rs` | Address recurrence lowering needs induction/counted-loop proof, invariant base/stride/prefix, use-count or cowalk profitability, address-input stability at both candidate and related-place rewrite boundaries, live-out validity, and no post-update use or call crossing; Unknown affine/SCEV, address-taken or hidden affine-prefix input, memory-valued stride, stale SCEV, or pressure rejects. | address: central proof target, including related-place coalescing; alias: no call/may-clobber across pointer recurrence; dependence: no post-update stream or cursor output reuse; totality: affine construction uses typed i32 constants/strides. | positive `loop_address_strength_reduces_repeated_zero_offset_index`; negatives `loop_address_strength_does_not_rewrite_address_exposed_prefix_neighbor`, `loop_address_strength_rejects_hidden_address_exposed_affine_prefix`, and `loop_address_strength_rejects_memory_valued_runtime_stride_scale`. | repaired |
| `SimpleLoopUnroll` | `src/mir/passes/loop/simple_unroll.rs:optimize_function` | Full unroll needs exact constant trip count, bounded cloned statements, closed live-outs, discardable skipped effects, and no call/unknown binary/address noise in removed single-trip scaffolding; Unknown dynamic bound, address-exposed preheader bound, trapping binary, memory-valued address, or observable guard rejects. | address: address-exposed bound and memory-indexed `AddressOf` reject; alias: calls reject; dependence: cloned CFG/value closure and zero-trip outputs; totality: repaired binary/discardable-effect gate. | positive `simple_loop_unroll_fully_unrolls_exact_five_trip_loop_and_restores_live_outs`; negative `simple_loop_unroll_rejects_address_taken_preheader_constant_bound`. | repaired |
| `LoopCarriedStoreForwarding` | `src/mir/passes/loop/carried_store_forwarding.rs` affine stream-distance matcher | A previous-iteration store may forward only for the exact loop-carried address stream with proven distance, no intervening may-alias write, and pressure under the local cap; Unknown affine stream or alias clobber rejects. | address: exact affine stream distance; alias: may-alias write rejects; dependence: one-iteration carried value only; totality: no expression speculation. | positive `loop_carried_store_forwarding_carries_previous_store_value`; negative `loop_carried_store_forwarding_rejects_may_alias_write`. | compliant |
| `LoopPureCallCse` | `src/mir/passes/loop/pure_call_cse.rs` loop call-key matcher | A repeated loop pure call may be reused only when purity holds, arguments are loop-stable, result is not address-taken, no second function-wide definition changes the key, and memory invalidation is complete; Unknown loop variant, address-exposed argument/result, indexed discriminator growth, or trapping header math rejects. | address: address-exposed args/results reject; alias: memory invalidation and function purity; dependence: first call remains outside steady loop; totality: header math must be non-trapping. | positive `loop_pure_call_cse_keeps_first_call_outside_the_steady_loop`; negative `loop_pure_call_cse_rejects_address_exposed_argument`. | repaired |
| `LoopBitwiseDigitReduction` | `src/mir/passes/loop/bitwise_digit_reduction.rs` quotient/digit recurrence matcher | A digit/quotient loop collapses only for a closed mathematical recurrence with supported signed i32 edge behavior, positive bounded round count, dominating preheader, no address-exposed state, no live loop-carried input on exit, and no potentially trapping noise; Unknown divisor, round count, live-out, preheader, or side entry rejects. | address: address-exposed dynamic state rejects; alias: no memory side effect admitted; dependence: closed recurrence/live-out proof; totality: rejects trapping dead noise. | positive `collapses_fixed_trip_and_or_reductions`; negative `rejects_digit_reduction_with_potentially_trapping_noise`. | compliant |
| `BoundedPowerLadderReduction` | `src/mir/passes/ipo/bounded_power_ladder.rs:discover_ladder` | A whole function ladder may reduce only when every block belongs to a complete consecutive power ladder, cases are `1..=K`, count is profitable and power-of-two, default return is exact, parameter roles are stable, and signed divide edge behavior is modeled; Unknown CFG, case sequence, return arm, default, or parameter alias rejects. | address/alias: no memory/effectful ladder arms; dependence: all exits/effects covered by whole-function scalar transfer; totality: dead total expressions allowed, effectful malformed ladders reject. | positive `consecutive_multiply_ladder_becomes_one_bounded_shift`; negative `malformed_or_effectful_ladders_are_rejected`. | compliant |
| `TailRecursionElim` | `src/mir/passes/ipo/tail_recursion.rs:RecursiveRegionSummary::analyze` | Tail recursion lowers to a loop only when each tail self-call has matching arity and its destination write is discardable plain scalar storage whose address is not taken; Unknown/nonlocal destination rejects. | address: address-taken destination rejects; alias: no object/global/deref/index destination discard; dependence: parameter staging preserves call-by-value order; totality: no skipped expression beyond tail call rewrite. | positive `tail_recursion_elim_uses_loop_locals_not_entry_params`; negative `tail_recursion_elim_rejects_observable_tail_destination`. | compliant |
| `StructuralRecursionElim` | `src/mir/passes/ipo/structural_recursion.rs:analyze_function` | Structural recursion lowers only for one pure self-recursive region with stable params, no mutual reentry, dividing rank, nonzero termination guard, plain result destination, bounded frame state, and profitable frequency; Unknown effect, reentry, ranking, termination, state, or pressure rejects. | address: params/result must be stable plain locals; alias: function purity rejects readonly/memory environment; dependence: call frame save/load models recursion state; totality: nonzero guard proves finite descent. | positive `structural_recursion_elim_lowers_single_dividing_self_call`; negative `structural_recursion_elim_rejects_readonly_memory_environment`. | compliant |
| `InlineSelfRecursiveOnce` | `src/mir/passes/ipo/inlining.rs:inline_self_recursive_bounded` | Bounded self-recursive inlining is limited by recursive seed shape, site count, no local object or memory write, no non-self call, and block/statement growth; Unknown or over-budget recursion remains as a call for later recursion passes. | address/alias: memory-writing or object-backed seeds reject; dependence: call-by-value remap and return destination preservation; totality: no skipped evaluation. | positive `inline_self_recursive_once_expands_bounded_current_levels`; negative `inline_self_recursive_once_rejects_memory_writing_seed`. | compliant |
| `InlineRecursiveGuards` | `src/mir/passes/ipo/inlining.rs:recursive_guard_plan` | Guard partial inlining needs a two-block cheap guard, proven repeated loop call sites, SCEV/loop proof of at least two iterations, bounded argument materialization/growth, and every non-base path flowing to the loop; Unknown guard cost, materialized constant, side-effecting prefix, non-loop path, addressed induction, or growth rejects. | address: addressed induction start rejects; alias: side-effecting prefix rejects; dependence: guard target and repeated-call coverage; totality: cheap entry guard only. | positive `inline_recursive_guards_bypasses_direct_base_returns`; negative `inline_recursive_guards_requires_two_proven_loop_iterations`. | compliant |
| `RegionScalarPromotion` | `src/mir/passes/memory/region_scalar_promotion.rs:promote_loop_region` | Promotion requires a complete global/object region, exact entry load and exit flush/reload placement, call/recursion invalidation, non-address-exposed object, bounded loop trip/use and pressure, and no observation by call; Unknown clobber, preheader write, short loop, address exposure, or pressure rejects. | address: address-exposed global rejects; alias: source-call write/reload and loop-observed-by-call checks; dependence: entry/exit stores and recursive reentry flush; totality: no scalar expression speculation. | positive `region_scalar_promotion_promotes_one_read_one_write_loop_region`; negative `region_scalar_promotion_rejects_loop_observed_by_call`. | compliant |

Explicit non-production dispositions:

- **bulk-memory optimization pass**: no enabled production pass exists. Existing
  DSE comments reject dynamic bulk-range equivalence because exact range keys
  cannot prove coverage. Status: **no production pass**.
- **matmul-specific pass**: no enabled production pass exists. Matrix-shaped
  sources are tests/probes for affine access and allocation-matrix behavior,
  not compiler predicates. Status: **no production pass**.
- **transpose-specific pass**: no enabled production pass exists. Transpose
  appears only as a benchmark/probe/comment family for general address and
  Machine cursor work. Status: **no production pass**.
- **loop interchange pass**: no enabled production pass exists. Current
  unroll/jam and domain passes use bounded templates; they do not permute loop
  order without a direction-vector dependence proof. Status: **no production
  pass**.
- **loop fusion pass**: no enabled production pass exists. No default pipeline
  pass fuses independent loop regions. Status: **no production pass**.

If current SCEV, range, `LoopValueContract`, alias/MemorySSA, dependence, or
Machine facts cannot express a proof, the enabled sub-form rejects at its
candidate boundary. No benchmark/function-name exception or broader matcher is
allowed in this tranche.

## Validation matrix

Targeted tests to add or strengthen:

- `tests/mir_state_recurrence.rs`: mutable bound rejection.
- `tests/mir_branchless_reduction.rs`: additional live-out rejection.
- `tests/mir_passes.rs`: same-root address, memory-valued index, address-exposed
  normal and loop pure-call arguments, address-exposed preheader unroll bound,
  loop-overwrite totality, and MIR trapping DCE.
- `tests/ssa.rs`: unused dynamic and zero-divisor `div/rem` retention plus safe
  constant removal.
- `tests/lir.rs`: the same totality boundary and nested-memory `AddressOf`.
- `tests/machine_liveness.rs` / `tests/mir_riscv.rs`: sparse CFG combine guard,
  barriers, jump-table implicit defs, and signed switch extremes.

Owning suites:

```sh
cargo test --test mir_state_recurrence
cargo test --test mir_branchless_reduction
cargo test --test mir_passes
cargo test --test ssa
cargo test --test lir
cargo test --test machine_liveness
cargo test --test mir_riscv
```

Result on 2026-08-12: all owning suites passed on the final remediation
worktree, including `mir_state_recurrence` 11/11,
`mir_branchless_reduction` 15/15, `mir_passes` 266/266, `ssa` 35/35,
`lir` 31/31, `machine_liveness` 1/1, and `mir_riscv` 166/166.

Specialized loop/idiom test binaries passed as part of the final full Rust run:

- `mir_repeat_overwrite`: 14/14.
- `mir_bitwise_digit_reduction`: 16/16.
- `mir_bounded_power_ladder`: 10/10.
- `mir_branch_reduction_jam`: 24/24.
- `mir_unroll_and_jam`: 33/33.
- `mir_region_scalar_promotion`: 14/14.
- `mir_value_specialization`: 27/27.
- `mir_stencil_interior`: 13/13.

Integration gate:

```sh
cargo fmt --check
cargo test
target/debug/compiler Test_Cases/functional/00_main.sy -S \
  -o /tmp/optimization-remediation-00_main.s -O1 --verify-each
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional \
  Test_Cases/functional temp_result/optimization-remediation-functional
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional \
  Test_Cases/h_functional temp_result/optimization-remediation-hfunctional
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh bench \
  Test_Cases/RISCV-1 temp_result/optimization-remediation-riscv1
```

Final performance regression gate, after all correctness gates pass:

```sh
STARLIGHT_DOCKER_BUILD=0 scripts/docker-hotspot-suite.sh code-size \
  temp_result/optimization-remediation-code-size
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh bench \
  Test_Cases/performance temp_result/optimization-remediation-performance
```

No BOOM v3 speedup will be claimed without BOOM v3 measurements. Any QEMU
result is an iteration/regression signal only.

Final worktree result on 2026-08-12:

- `cargo fmt --check`: passed.
- `cargo build`: passed.
- `cargo test`: passed.
- `target/debug/compiler Test_Cases/functional/00_main.sy --emit-mir -o /tmp/optimization-remediation-00_main-final.mir -O1 --verify-each`: passed.
- `target/debug/compiler Test_Cases/functional/00_main.sy -S -o /tmp/optimization-remediation-00_main-final.s -O1 --verify-each`: passed.
- `STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/functional temp_result/optimization-remediation-functional-final`: 100/100 passed.
- `STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/h_functional temp_result/optimization-remediation-hfunctional-final`: 40/40 passed.
- `STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh bench Test_Cases/RISCV-1 temp_result/optimization-remediation-riscv1`: not run to completion because the local checkout has no `.sy` cases under `Test_Cases/RISCV-1`.
- `STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh bench Test_Cases/performance temp_result/optimization-remediation-performance-final`: GCC-O2 60/60 passed, GCC-O3 60/60 passed. QEMU timing is reported only as a regression signal.
- `STARLIGHT_DOCKER_BUILD=0 scripts/docker-hotspot-suite.sh code-size temp_result/optimization-remediation-code-size-final`: the available h-functional subset passed 2/2 for GCC-O2 and 2/2 for GCC-O3, but the command exited 2 because the required RISCV-1 inputs are absent. The full code-size gate is therefore incomplete.
- BOOM v3 gate: not run; no BOOM performance claim is made.
- Independent final code review: approve/no blockers.
- Independent simplification review: no blockers; adopted the safe shared-predicate and wrapper cleanups.
- `git diff --check`: passed; no staging or commit was performed.

## Completion checklist

- [x] Batch 1: loop-control and complete-output invariants
- [x] Batch 2: address/value stability
- [x] Batch 3: total-expression/effect contract
- [x] Batch 4: Machine proof boundaries
- [x] Batch 5: specialized idiom disposition
- [x] focused and owning-layer tests
- [x] formatting and complete Rust tests
- [x] real CLI verifier command
- [x] functional and h-functional Docker suites
- [ ] RISCV-1 benchmark gate with actual `.sy` cases
- [ ] code-size regression gate for the final dirty worktree
- [x] full QEMU performance semantic/timeout regression gate for the final dirty worktree
- [ ] BOOM v3 performance gate if any speedup claim is later requested
- [x] independent code review and simplification review
- [x] final diff/stat/status and remaining-risk report
